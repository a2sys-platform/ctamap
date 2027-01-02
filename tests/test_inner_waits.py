"""Waits inside a kernel: charged to the launch that holds them, or shown as a wait, never as work."""
import json
import subprocess

import pytest
import synth
from test_issue_marks import CXX, SHIM, host_header

from ctamap import mapjson, summary
from ctamap.build import build_map, build_maps
from ctamap.check import check_cuda
from ctamap.cli import main
from ctamap.commq import comm_query
from ctamap.diff import segments
from ctamap.graph import Graph
from ctamap.mapjson import validate
from ctamap.overlay import launch_detail
from ctamap.query import Filter, path_query, render_path
from ctamap.record import Layout, Slot


def warp(start, waited, end, **phases):
    return {"start": start, "waited": waited, "end": end, "named": phases}


def make(slots, rows, graph=None, **kw):
    """``rows``: (node, cta) -> one warp or {warp: ...}; times in ns."""
    lay = Layout(tuple(slots))
    ctas = {}
    for (j, c), ws in rows.items():
        ws = {0: ws} if "start" in ws else ws
        out = {}
        for w, d in ws.items():
            names = lay.slots[j].all_phases
            out[w] = {**{k: v for k, v in d.items() if k not in ("named", "acc")},
                      "phases": {names.index(n): t for n, t in d["named"].items()},
                      "acc": {names.index(n): (int(ns * synth.GHZ), k) for n, (ns, k) in d.get("acc", {}).items()}}
        ctas[(j, c)] = {"sm": 2 * j + c, "warps": out}
    m = build_map(lay, synth.ctamap1(lay, ctas), graph or Graph.chain(lay.names, programmatic=lay.names[1:]), **kw)
    assert validate(m) == []
    assert sum(s["end"] - s["start"] for s in m["path"]) == pytest.approx(m["span_us"], abs=0.01)
    return m


def short(m):
    return [(s["kind"], s["node"], s["start"], s["end"]) for s in m["path"]]


UP = Slot("up", grid=(2,), warps=1, phases=("store", "tail"))
TILE = ("setup", "wait_tile", "main")


def down(waits):
    return Slot("down", grid=(2,), warps=1, phases=TILE, waits=waits)


def flag_rows(publish=6000, seen=6500):
    """down starts on the first tile of up, whose other CTA works until 20 us."""
    return {(0, 0): warp(0, 0, 9000, store=publish, tail=9000), (0, 1): warp(0, 0, 20000, store=19000, tail=20000),
            (1, 0): warp(1000, 1100, 30000, setup=2000, wait_tile=seen, main=30000),
            (1, 1): warp(1000, 1100, 9000, setup=2000, wait_tile=seen, main=9000)}


def test_a_flag_wait_goes_to_the_producer_at_the_moment_it_published():
    m = make([UP, down({"wait_tile": {"on": "up", "until": "store", "match": "same"}})], flag_rows())
    assert short(m) == [("work", "up", 0, 6), ("handoff", "down", 6, 6.5), ("work", "down", 6.5, 30)]
    h = m["path"][1]
    assert h["producer"] == ["up", 0] and h["wait_producer"] == 4 and h["phase"] == "wait_tile"
    # the 14 us that up worked on after the tile are nobody's wait
    assert m["totals_us"]["work"] == pytest.approx(6 + 23.5)


def test_data_that_was_there_before_the_wait_is_a_handoff_not_a_slow_producer():
    m = make([UP, down({"wait_tile": {"on": "up", "until": "store", "match": "same"}})], flag_rows(publish=1500))
    assert ("handoff", "down", 2, 6.5) in short(m) and ("work", "down", 6.5, 30) in short(m)
    assert segments(m)["handoff up -> down"] >= 4.5
    assert segments(m)["producer-working up -> down"] < 0.2  # only its wait at the start


def test_a_wait_on_nobody_known_is_shown_with_its_length_and_never_as_work():
    m = make([UP, down(None)], flag_rows())
    assert segments(m)["wait down (wait_tile on ?)"] == 4.5
    assert segments(m)["work down"] == pytest.approx(23.5 + 0.9)
    text = summary.summary(m)
    assert "wait down (wait_tile on ?)" in text and "wait 4.5 +" in text


def test_a_producer_whose_publishing_was_not_seen_is_named_but_not_charged():
    rows = flag_rows()
    rows[(0, 0)] = warp(0, 0, 9000, tail=9000)
    m = make([UP, down({"wait_tile": {"on": "up", "until": "store", "match": "same"}})], rows)
    assert segments(m)["wait down (wait_tile on up)"] == 4.5


def test_released_before_the_producer_ended_without_a_mark_is_said():
    m = make([UP, Slot("down", grid=(2,), warps=1, phases=TILE)], {
        **flag_rows(), (1, 0): warp(1000, 1100, 30000, main=30000), (1, 1): warp(1000, 1100, 9000, main=9000)})
    s = summary.summarize(m)
    assert s["early_release"] == [{"node": "down", "producers": ["up"]}]
    assert segments(m)["work down"] == pytest.approx(28.9)
    assert "early_release" in summary.summary(m)


def test_a_full_dependency_keeps_the_producers_end():
    rows = {(0, 0): warp(0, 0, 9000, store=6000), (0, 1): warp(0, 0, 20000, store=19000),
            (1, 0): warp(1000, 20400, 30000, main=30000), (1, 1): warp(1000, 20300, 25000, main=25000)}
    m = make([UP, down({"wait_tile": "up"})], rows)
    assert short(m) == [("work", "up", 0, 20), ("handoff", "down", 20, 20.4), ("work", "down", 20.4, 30)]
    assert m["path"][1]["wait_producer"] == 19


def test_a_wait_for_the_own_loader_says_what_the_loader_did():
    slot = Slot("gemm", grid=(1,), warps=2, phases=("fetch", "wait_full", "mma"), roles=("loader", "compute"),
                waits={"wait_full": "@self:loader"})
    m = make([slot], {(0, 0): {0: {**warp(0, 100, 8000, fetch=7000), "role": 0},
                               1: {**warp(0, 100, 10000, wait_full=7100, mma=10000), "role": 1}}})
    w = next(s for s in m["path"] if s["kind"] == "wait")
    assert (w["start"], w["end"], w["on"], w["doing"]) == (0.1, 7.1, "@self:loader", "fetch")
    assert segments(m)["work gemm"] == 2.9


def test_waits_summed_over_a_loop_leave_the_work():
    slot = Slot("gemm", grid=(1,), warps=1, phases=("wait_full", "mainloop"), waits={"wait_full": "@self:loader"},
                roles=("loader",))
    m = make([slot], {(0, 0): {**warp(0, 0, 10000, mainloop=9000), "acc": {"wait_full": (6000, 40)}}})
    assert m["path"][-1]["inner"] == [["wait_full", 6.0, 40, "@self:loader"]]
    assert m["totals_us"]["work"] == 4 and m["totals_us"]["wait"] == 6
    assert m["by_kind_us"]["gemm"] == {"work": 4, "wait": 6}
    assert segments(m) == {"wait gemm (wait_full on @self:loader)": 6.0, "work gemm": 4.0}
    q = path_query(m, Filter(), by="node")
    assert q["totals"]["work"] == 4 and q["groups"][0]["wait"] == 6
    assert "of it waiting: wait_full 6 µs in 40 passes" in render_path(path_query(m, Filter()))


def test_received_on_one_gpu_is_a_wait_on_the_peers():
    m = make([Slot("ar", grid=(1,), warps=1, phases=("sent", "received"))],
             {(0, 0): warp(0, 0, 10000, sent=1000, received=9000)})
    assert segments(m) == {"work ar": 2.0, "wait ar (received on @peers)": 8.0}


@pytest.mark.parametrize("waits, why", [
    ({"main2": "up"}, "not one of its phases"), ({"wait_tile": "upp"}, "not another launch"),
    ({"wait_tile": "down"}, "not another launch"), ({"wait_tile": "@self:loader"}, "role"),
    ({"wait_tile": {"on": "up", "until": "sotre"}}, "no phase"), ({"wait_tile": {"on": "up", "match": "near"}}, "match"),
    ({"wait_tile": {"to": "up"}}, "takes on")])
def test_a_wrong_declaration_is_refused(waits, why):
    with pytest.raises(ValueError, match=why):
        Layout((UP, down(waits)))


def test_waits_survive_the_raw_file():
    lay = Layout((UP, down({"wait_tile": {"on": "up", "until": "store"}})))
    assert Layout.from_json(lay.to_json()) == lay and Layout.from_json(lay.to_json()).slots[1].waits


KERNEL = """CTAMAP_PHASES(setup, %s);
__device__ unsigned see(const unsigned* p) { unsigned v; asm volatile("ld.acquire.sys.global.u32 %%0, [%%1];" : "=r"(v) : "l"(p)); return v; }
__device__ void until(const unsigned* p, unsigned e) { while (see(p) < e) {} }
__device__ void twice(const unsigned* p, unsigned e) { until(p, e); until(p + 1, e); }
__device__ unsigned wrap(const unsigned* p) { return see(p) + 1; }
extern "C" __global__ void k(const unsigned* p, unsigned* out, unsigned e CTAMAP_PARAM) {
  CTAMAP_START();
  unsigned t = 0, s = 0;
  CTAMAP_PHASE(setup);
  %s
  CTAMAP_PHASE(%s);
  CTAMAP_END();
}
"""


POLLS = ["while (see(p) < e) {}", "do { } while (see(p) < e);", "until(p, e);", "twice(p, e);",
         "volatile const unsigned* q = p; while (*q < e) {}", "for (;;) { if (see(p) >= e) break; }",
         "while (wrap(p) < e) {}", "while (atomicAdd(out, 0u) < e) {}", "while (__atomic_load_n(p, 2) < e) {}",
         "bool d = false; while (!d) { d = true; for (unsigned i = 0; i < e; ++i) d &= see(p + i) >= e; }"]
NOT_POLLS = ["for (unsigned i = 0; i < e; ++i) atomicAdd(out + i, 1u);", "for (unsigned i = 0; i < e; ++i) s += see(p + i);",
             "while ((t = atomicAdd(out, 1u)) < e) { s += t; }", "while (t < e) { s += see(p + t); t++; }",
             "for (unsigned i = 0; i < e; ++i) { if (i == 7) break; s += see(p + i); }", ""]


def codes(text, name):
    return [f.code for f in check_cuda(KERNEL % (name, text, name)).findings]


@pytest.mark.parametrize("poll", POLLS)
def test_the_checker_wants_a_wait_mark_after_a_poll(poll):
    assert codes(poll, "wait_tile") == []
    assert codes(poll, "main") == ["W107"]
    work = " for (unsigned i = 0; i < e; ++i) s += i;"
    assert codes(poll + work, "wait_tile") == ["W107"]  # the work would be read as waiting
    begin = poll + " CTAMAP_ACC_BEGIN(wait_tile); CTAMAP_ACC_END(wait_tile);"
    assert codes(begin, "main")[0] in ("E005", "W107") and "W107" in codes(begin, "main")


@pytest.mark.parametrize("loop", NOT_POLLS)
def test_loops_that_do_not_wait_need_no_wait_mark(loop):
    assert codes(loop, "main") == []


# ------------------------------------------------------------------ cases found in review


def test_the_walk_follows_the_warp_that_published():
    up = Slot("up", grid=(1,), warps=2, phases=("wait_x", "store"))
    down_ = Slot("down", grid=(1,), warps=1, phases=TILE, waits={"wait_tile": {"on": "up", "until": "store"}})
    m = make([up, down_], {(0, 0): {0: warp(0, 0, 7000, wait_x=5000, store=6000), 1: warp(0, 0, 12000)},
                           (1, 0): warp(500, 500, 30000, setup=2000, wait_tile=6500, main=30000)})
    assert segments(m)["wait up (wait_x on ?)"] == 5 and segments(m)["work up"] == 1


def test_a_path_that_lands_inside_a_wait_keeps_it_a_wait():
    m = make([Slot("up", grid=(1,), phases=("setup", "wait_x")), Slot("down", grid=(1,))],
             {(0, 0): warp(0, 0, 20000, setup=1000, wait_x=15000), (1, 0): warp(500, 10000, 30000)})
    assert segments(m)["work up"] == 1 and segments(m)["wait up (wait_x on ?)"] == 9


def test_a_path_that_lands_in_a_dependency_wait_goes_on_with_the_producer():
    g = Graph(["a", "b", "c"]).edge("a", "b", "programmatic").edge("b", "c", "programmatic")
    m = make([Slot(n, grid=(1,)) for n in "abc"],
             {(0, 0): warp(0, 0, 20000), (1, 0): warp(1000, 20200, 30000), (2, 0): warp(2000, 10000, 40000)}, g)
    assert segments(m)["work a"] == 10 and segments(m)["work c"] == 30 and segments(m).get("work b", 0) == 0


def test_early_release_follows_a_cta_that_was_running():
    m = make([Slot("up", grid=(2,)), Slot("down", grid=(1,))],
             {(0, 0): warp(0, 0, 21000), (0, 1): warp(5000, 5000, 8000), (1, 0): warp(1000, 19100, 30000)})
    assert short(m)[0] == ("work", "up", 0, 19.1) and m["totals_us"]["handoff"] == 0


def test_stamps_within_one_timer_step_do_not_make_an_early_release():
    m = make([Slot("up", grid=(1,)), Slot("down", grid=(1,))], {(0, 0): warp(0, 0, 20000), (1, 0): warp(1000, 19100, 30000)})
    assert short(m) == [("work", "up", 0, 20), ("handoff", "down", 20, 20), ("work", "down", 20, 30)]


@pytest.mark.parametrize("edges", [("ac", "bc"), ("bc",)])
def test_a_producer_that_ran_at_the_release_comes_before_an_old_one_and_before_the_slot(edges):
    g = Graph(list("abc"))
    for s, d in edges:
        g.edge(s, d, "programmatic")
    rows = {(0, 0): warp(0, 0, 500), (1, 0): warp(0, 0, 20000), (2, 0): warp(1000, 11000, 30000)}
    lay = [Slot(n, grid=(1,)) for n in "abc"]
    assert segments(make(lay, rows, g))["work b"] == 11


def test_a_wait_before_the_producers_end_is_part_of_the_dependency():
    """No WAITED mark: the graph edge says when it could start. The path must not run backward."""
    for seen in (20000, 6500):
        rows = {(0, 0): warp(0, 0, 20000), (1, 0): warp(1000, None, 30000, setup=2000, wait_tile=seen)}
        m = make([Slot("up", grid=(1,)), Slot("down", grid=(1,), phases=TILE)], rows)
        assert segments(m)["work down"] == 10 and all(s["end"] >= s["start"] for s in m["path"])


@pytest.mark.parametrize("match", ["same", "latest"])
def test_a_flag_seen_just_before_its_stamp_finds_its_publisher(match):
    rows = {(0, 0): warp(0, 0, 9000, store=6500 if match == "same" else 3000), (0, 1): warp(0, 0, 9000, store=6500),
            (1, 0): warp(1000, 1100, 30000, setup=2000, wait_tile=6400), (1, 1): warp(1000, 1100, 9000)}
    m = make([UP, down({"wait_tile": {"on": "up", "until": "store", "match": match}})], rows)
    assert m["path"][1]["producer"] == ["up", 0 if match == "same" else 1] and m["totals_us"]["handoff"] == 0


def test_equal_stamps_cannot_lose_time():
    a = Slot("a", grid=(1,), phases=("wait_b", "sa"), waits={"wait_b": {"on": "b", "until": "ack"}})
    b = Slot("b", grid=(1,), phases=("wait_a", "ack"), waits={"wait_a": {"on": "a", "until": "sa"}})
    m = make([a, b], {(0, 0): warp(0, 0, 20000, wait_b=10000, sa=10000), (1, 0): warp(0, 0, 15000, wait_a=10000, ack=10000)},
             Graph(["a", "b"]))
    assert m["totals_us"]["wait"] == 10 and "unaccounted_us" not in summary.summarize(m)["path"]
    m["path"] = m["path"][1:]
    assert "WARNING: 10.0 µs of the span" in summary.summary(m)


def test_summed_waits_are_spread_and_what_has_no_place_is_said():
    k = Slot("k", grid=(1,), phases=("setup", "wait_m", "wait_a", "wait_b"))
    m = make([k], {(0, 0): {**warp(0, 0, 21000, setup=10000, wait_m=11000), "acc": {"wait_a": (8000, 4), "wait_b": (8000, 4)}}})
    assert segments(m)["work k"] == 4 and m["totals_us"]["wait"] == 17
    slots = [Slot("up", grid=(1,)), Slot("down", grid=(1,), phases=("setup", "wait_tile", "wait_l"), waits={"wait_tile": "up"})]
    m = make(slots, {(0, 0): warp(0, 0, 9000), (1, 0): {**warp(0, 0, 20000, setup=8000, wait_tile=10000), "acc": {"wait_l": (7000, 4)}}})
    last = m["path"][-1]
    assert segments(m)["work down"] == 10 and "inner" not in last and last["maybe"] == [["wait_l", 7.0, 4, None]]
    assert "may be waiting: wait_l 7 µs" in render_path(path_query(m, Filter()))


def test_rewalk_keeps_the_waits_or_refuses(tmp_path):
    m = make([UP, down(None)], flag_rows())
    mapjson.save(m, str(tmp_path / "m.json"))
    assert main(["build", "--rewalk", str(tmp_path / "m.json"), "-o", str(tmp_path / "n.json")]) == 0
    assert segments(mapjson.load(str(tmp_path / "n.json"))) == segments(m)
    for n in m["nodes"]:
        n["warps"] = {}
    mapjson.save(m, str(tmp_path / "m.json"))
    with pytest.raises(SystemExit, match="did not keep"):
        main(["build", "--rewalk", str(tmp_path / "m.json"), "-o", str(tmp_path / "n.json")])


def gpus(rows, phases):
    lay = Layout((Slot("ar", grid=(2,), phases=phases),))
    raw = {}
    for r, ctas in rows.items():
        raw[r] = (lay, synth.ctamap1(lay, {(0, c): {"sm": c, "warps": {0: {
            "start": 0, "waited": 0, "end": d["end"],
            "phases": {lay.slots[0].all_phases.index(n): t for n, t in d["named"].items()}}}} for c, d in ctas.items()}))
    return build_maps(raw, Graph(["ar"]), latency_prior_ns=500)


def test_a_late_gpu_stays_a_late_gpu_when_another_wait_follows():
    def row(sent):
        return warp(0, 0, 20000, sent=sent, received=5500, wait_x=12000, tail=20000)
    m = gpus({0: {0: row(1000), 1: row(1000)}, 1: {0: row(5000), 1: row(5000)}}, ("sent", "received", "wait_x", "tail"))[0]
    assert (m["totals_us"]["skew"], m["totals_us"]["handoff"], m["totals_us"]["wait"]) == (4, 0.5, 6.5)
    assert comm_query(m)["path_coverage"]["excluded"] == {}


def test_a_receive_that_cannot_be_split_is_a_wait_on_the_peers():
    a = warp(0, 0, 10000, sent=1000, received=5500)
    b = warp(0, 0, 10000, sent=5000, received=5500)
    m = gpus({0: {0: a, 1: warp(0, 0, 20000, sent=1000, received=19000)}, 1: {0: b}}, ("sent", "received"))[0]
    assert segments(m) == {"work ar": 2.0, "wait ar (received on @peers)": 18.0}


def test_every_view_of_a_launch_gives_the_same_work():
    k = Slot("k", grid=(1,), phases=("wait_tile", "wait_l"))
    m = make([k], {(0, 0): {**warp(0, 0, 12000, wait_tile=2000), "acc": {"wait_l": (6000, 3)}}})
    want = {"work k": 4.0, "wait k (wait_tile on ?)": 2.0, "wait k (wait_l on ?)": 6.0}
    assert segments(m) == want and {r["segment"]: r["us"] for r in launch_detail(m, "k")["segments"]} == want
    assert m["by_kind_us"]["k"] == {"work": 4, "wait": 8}


def test_a_second_wave_block_waited_for_its_sm_not_for_the_early_producer():
    rows = {(0, 0): warp(0, 0, 20000), (1, 0): warp(1000, 1100, 10900), (1, 1): warp(11000, 11100, 30000)}
    lay = Layout((Slot("up", grid=(1,)), Slot("down", grid=(2,))))
    ctas = {k: {"sm": k[0], "warps": {0: {**{x: y for x, y in d.items() if x != "named"}, "phases": {}}}} for k, d in rows.items()}
    m = build_map(lay, synth.ctamap1(lay, ctas), Graph.chain(lay.names, programmatic=["down"]))
    assert [(s["kind"], s["node"], s["cta"]) for s in m["path"]][-3:] == [("work", "down", 0), ("slot", "down", 1), ("work", "down", 1)]


def test_a_producer_that_a_marked_wait_names_does_not_take_the_release():
    g = Graph(list("abc")).edge("a", "c").edge("b", "c")
    c = Slot("c", grid=(1,), phases=("setup", "wait_tile"), waits={"wait_tile": {"on": "b", "until": "store"}})
    m = make([Slot("a", grid=(1,)), Slot("b", grid=(1,), phases=("store",)), c],
             {(0, 0): warp(0, 0, 10000), (1, 0): warp(0, 0, 20000, store=3000),
              (2, 0): warp(11400, 11500, 30000, setup=12000, wait_tile=12050)}, g)
    assert short(m)[0] == ("work", "a", 0, 10) and segments(m)["handoff a -> c"] == 1.5


def test_a_block_that_is_on_the_path_twice_keeps_its_summed_waits():
    a = Slot("a", grid=(1,), phases=("wait_l", "sa", "wait_b"), waits={"wait_b": {"on": "b", "until": "ack"}})
    b = Slot("b", grid=(1,), phases=("wait_a", "ack"), waits={"wait_a": {"on": "a", "until": "sa"}})
    m = make([a, b], {(0, 0): {**warp(0, 0, 20000, sa=8000, wait_b=10000), "acc": {"wait_l": (6000, 3)}},
                      (1, 0): warp(0, 0, 15000, wait_a=8500, ack=9500)}, Graph(["a", "b"]))
    assert segments(m)["work a"] == 12 and segments(m)["wait a (wait_l on ?)"] == 6


def test_rewalk_refuses_when_the_publisher_cannot_be_found(tmp_path):
    waits = {"wait_tile": {"on": "up", "until": "store"}}
    slots = [UP, Slot("down", grid=(1,), phases=TILE, waits=waits), Slot("x", grid=(1,)), Slot("end", grid=(1,))]
    rows = {(0, 0): warp(0, 0, 20000, store=3000), (0, 1): warp(0, 0, 7000, store=6500),
            (1, 0): warp(1000, 1100, 25000, setup=2000, wait_tile=6600), (2, 0): warp(0, 0, 25500), (3, 0): warp(24000, 26000, 30000)}
    edge = lambda *e: Graph(["up", "down", "x", "end"]).edge("up", "down").edge(*e)  # noqa: E731
    assert make(slots, rows, edge("down", "end"))["path"][1]["producer"] == ["up", 1]
    m = make(slots, rows, edge("x", "end"))
    mapjson.save(m, str(tmp_path / "m.json"))
    (tmp_path / "e.json").write_text(json.dumps(edge("down", "end").to_json()))
    with pytest.raises(SystemExit, match="did not keep"):
        main(["build", "--rewalk", str(tmp_path / "m.json"), "--edges", str(tmp_path / "e.json"), "-o", str(tmp_path / "n.json")])


def test_a_producer_that_published_was_not_held_by_its_own_producer():
    waits = {"wait_tile": {"on": "b", "until": "store"}}
    m = make([Slot("a", grid=(1,)), Slot("b", grid=(1,), phases=("store",)), Slot("c", grid=(1,), phases=TILE, waits=waits)],
             {(0, 0): warp(0, 0, 20000), (1, 0): warp(1000, None, 25000, store=6000),
              (2, 0): warp(0, None, 30000, setup=2000, wait_tile=6500)})
    assert segments(m)["work b"] == 5 and segments(m)["work a"] == 1


def test_loop_waits_of_two_warps_of_a_block_that_is_on_the_path_twice():
    a = Slot("a", grid=(1,), warps=2, phases=("wait_l", "sa", "wait_b", "main"), waits={"wait_b": {"on": "b", "until": "ack"}})
    b = Slot("b", grid=(1,), phases=("wait_a", "ack"), waits={"wait_a": {"on": "a", "until": "sa"}})
    m = make([a, b], {(0, 0): {0: {**warp(0, 0, 20000, wait_b=10000, main=20000), "acc": {"wait_l": (1000, 4)}},
                               1: {**warp(0, 0, 12000, sa=8000), "acc": {"wait_l": (6000, 4)}}},
                      (1, 0): warp(0, 0, 15000, wait_a=8500, ack=9500)}, Graph(["a", "b"]))
    # 4 of the 12 us of warp 1 are not on the path, so 4 of its 6 us of waiting may not be either
    assert sum(i[1] for s in m["path"] for i in s.get("inner", ())) == 1 + 2
    assert sum(i[1] for s in m["path"] for i in s.get("maybe", ())) == 4


@pytest.mark.parametrize("name, loops, plain", [("wait_x", 2, True), ("calc", 2, False), ("wait_x", 1, False)])
def test_a_wait_in_a_loop_takes_the_plain_timer(tmp_path, name, loops, plain):
    """The ordered timer of this shim also counts its calls."""
    if not CXX:
        pytest.skip("no C++ compiler")
    src = f"""{SHIM}static int ordered;
{host_header().replace("return T += 100;", "++ordered; return T += 100;")}
CTAMAP_PHASES({name});
void k(CTAMAP_PARAM_ONLY) {{ CTAMAP_START(); for (int i = 0; i < 5; ++i) {{ CTAMAP_ACC_BEGIN({name}); CTAMAP_ACC_END({name}); }} CTAMAP_END(); }}
int main() {{ static long long buf[256]; threadIdx.x = 4; k(buf); printf("%d", ordered); }}""".replace("CTAMAP_PARAM_ONLY", "long long* ctamap_buf")
    (tmp_path / "k.cpp").write_text(src)
    subprocess.run([CXX, "-std=c++17", "-w", "-DCTAMAP=1", f"-DCTAMAP_LOOPS={loops}", "-o", tmp_path / "k", tmp_path / "k.cpp"], check=True)
    n = int(subprocess.run([tmp_path / "k"], capture_output=True, text=True, check=True).stdout)
    assert n == (2 if plain else 12)


@pytest.mark.parametrize("wait, code", [
    ("__syncthreads();", "W108"), ('asm volatile("bar.sync 0;");', "W108"), ("warpgroup_wait<0>();", "W108"),
    ("bar_sync(1, n);", "W108"), ("outer(1);", "W108"),
    ("while (see(p) < e) {}", None), ("/* before __syncthreads() */ while (see(p) < e) {}", None)])
def test_a_barrier_in_a_loop_needs_the_ordered_timer(wait, code):
    helpers = '__device__ void inner(int i) { asm volatile("bar.sync %0;" :: "r"(i)); }\n__device__ void outer(int i) { inner(i); }\n'
    codes = lambda text, name: [f.code for f in check_cuda(helpers + KERNEL % (name, text, name)).findings]  # noqa: E731
    loop = "for (unsigned i = 0; i < e; ++i) { CTAMAP_ACC_BEGIN%s(wait_tile); " + wait + " CTAMAP_ACC_END%s(wait_tile); }"
    assert ("W108" in codes(loop % ("", ""), "main")) == (code == "W108")
    got = codes(loop % ("_ORDERED", "_ORDERED"), "main")
    assert "W108" not in got and "E007" not in got

"""Waits inside a kernel: charged to the launch that holds them, or shown as a wait, never as work."""
import pytest
import synth

from ctamap import summary
from ctamap.build import build_map
from ctamap.check import check_cuda
from ctamap.diff import segments
from ctamap.graph import Graph
from ctamap.mapjson import validate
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
extern "C" __global__ void k(const unsigned* p, unsigned e CTAMAP_PARAM) {
  CTAMAP_START();
  CTAMAP_PHASE(setup);
  %s
  CTAMAP_PHASE(%s);
  CTAMAP_END();
}
"""


@pytest.mark.parametrize("poll", ["while (see(p) < e) {}", "do { } while (see(p) < e);", "until(p, e);"])
def test_the_checker_wants_a_wait_mark_after_a_poll(poll):
    def codes(name):
        return [f.code for f in check_cuda(KERNEL % (name, poll, name)).findings]
    assert codes("wait_tile") == []
    assert codes("main") == ["W107"]

"""``ctamap diagnose``: every case of the diagnosis benchmark on made-up stamps, and what it must not say."""
import json
import sys
from pathlib import Path

import pytest
from test_inner_waits import make, warp

from ctamap import mapjson, store
from ctamap.cli import main
from ctamap.codegen import compare, ptxas_info
from ctamap.diagnose import diagnose, render_text
from ctamap.diff import compare as diff_maps
from ctamap.diff import render_text as diff_text
from ctamap.diff import segments
from ctamap.graph import Graph
from ctamap.record import Layout, Slot

sys.path.insert(0, str(Path(__file__).parents[1] / "bench/diagnosis"))
import cases  # noqa: E402
import score  # noqa: E402
import simulate  # noqa: E402


@pytest.mark.parametrize("repeat", range(4))
@pytest.mark.parametrize("name", cases.CASES)
def test_the_tool_names_place_cause_and_direction(name, repeat):
    c, (now, before) = cases.CASES[name], cases.quantities(name, repeat)
    maps = [simulate.simulate(q, seed)[0] for q, seed in ((now, 1), (now, 2), (before, 3)) if q]
    d = diagnose(maps[0], same=maps[1:2], prev=maps[2] if len(maps) > 2 else None)
    got = score.score(c, score.tool_says(d))
    assert got["right"] and got["phase"], render_text(d)
    assert sum(x["us"] for x in d["items"]) + d["rest_us"] == pytest.approx(d["step_us"], abs=.1)


def test_what_a_block_does_before_its_wait_is_work_on_the_path():
    """The consumer starts after its producer ended: what it then prepares is its own work, not a slow handoff."""
    a, b = Slot("a", grid=(1,)), Slot("b", grid=(1,), phases=("prep", "main"))
    m = make([a, b], {(0, 0): warp(0, 0, 5000), (1, 0): warp(6000, 16500, 20000, prep=16000, main=19900)})
    assert segments(m)["work b"] == 13.5 and segments(m)["handoff a -> b"] == 1.5
    m = make([a, b], {(0, 0): warp(0, 0, 5000), (1, 0): warp(2000, 16500, 20000, prep=16000, main=19900)})
    assert segments(m)["work b"] == 14.5 and segments(m)["handoff a -> b"] == .5
    m = make([a, b], {(0, 0): warp(0, 0, 18000), (1, 0): warp(2000, 18500, 20000, prep=16000, main=19900)})
    assert segments(m)["work b"] == 1.5 and segments(m)["producer-working a -> b"] == 2


def test_unknown_stays_unknown():
    k = Slot("k", grid=(4,), phases=("wait_x", "main"))
    m = make([k], {(0, c): warp(0, 0, 20000, wait_x=8000, main=19900) for c in range(4)})
    work, wait = diagnose(m)["items"]
    assert work["what"] == "work" and work["cause"] is None and work["floor"] is None and any("why" in u for u in work["unknown"])
    assert wait["what"] == "waiting" and wait["on_whom"] == "unknown" and wait["fits"] == []
    assert "floor:        unknown" in render_text(diagnose(m))


def test_the_floor_needs_a_peak_and_is_only_reached_near_it():
    k = Slot("k", grid=(1,), phases=("main",), needs={"bytes": 40_000_000})
    assert Layout.from_json(Layout((k,)).to_json()).slots[0] == k
    m = make([k], {(0, 0): warp(0, 0, 20000, main=19900)})
    assert diagnose(m)["items"][0]["floor"] is None
    near = diagnose(m, peak={"bytes_per_s": 2.2e12})["items"][0]
    assert near["cause_id"] == "hardware_limit" and near["floor"]["us"] == pytest.approx(18.18, abs=.01)
    far = diagnose(m, peak={"bytes_per_s": 4e12})["items"][0]
    assert far["cause_id"] is None and far["floor"]["times_floor"] == 2
    with pytest.raises(ValueError, match="needs"):
        Slot("k", needs={"byte": 1})


LOG = ("ptxas info    : (C7510) Potential Performance Loss: wgmma.mma_async instructions are serialized due to non wgmma "
       "instructions defining accumulator registers of a wgmma between start and end of the pipeline stage in the function 'gemm'\n"
       "ptxas info    : Compiling entry function 'gemm' for 'sm_90'\n"
       "ptxas info    : Used 90 registers, 8192 bytes smem\n")


def test_the_compilers_message_about_serialized_wgmma_is_kept():
    bad, good = ptxas_info(LOG, "gemm"), ptxas_info(LOG.split("\n", 1)[1], "gemm")
    assert bad["wgmma_serialized"].startswith("non wgmma instructions") and "wgmma_serialized" not in good
    assert "wgmma_serialized" not in ptxas_info(LOG.replace("function 'gemm'", "function 'other'"), "gemm")
    assert compare(bad, bad)["wgmma_serialized"][0] and compare(good, bad)["wgmma_serialized"][0] == ""


def test_store_keeps_repeats_and_they_give_the_noise(tmp_path, capsys):
    k = Slot("k", grid=(1,), phases=("main",))
    root = str(tmp_path / "maps")
    for version, end in (("v1", 20000), ("v1", 21000), ("v2", 20500), ("v2", 20400)):
        p = tmp_path / "m.json"
        mapjson.save(make([k], {(0, 0): warp(0, 0, end, main=end - 100)}), str(p))
        main(["store", str(p), "--root", root, "--version", version, "--key", "s"])
    assert len(store.index(root)) == 4 and len({e["map"] for e in store.index(root)}) == 4
    capsys.readouterr()
    assert main(["diagnose", "--root", root, "--key", "s", "--json"]) == 0
    g = json.loads(capsys.readouterr().out)["against"]
    assert g["moved"] == [] and g["step_noise_us"] == pytest.approx(2.8 * 0.5 ** 0.5, abs=.01)
    main(["diff", "--root", root, "--key", "s"])
    assert " ~" in capsys.readouterr().out


def test_diff_says_when_the_noise_is_not_known():
    k = Slot("k", grid=(1,), phases=("main",))
    a, b = (make([k], {(0, 0): warp(0, 0, e, main=e - 100)}) for e in (20000, 30000))
    assert "noise: not measured" in diff_text(diff_maps(a, b))
    d = diff_maps(a, b, same_cur=[b])
    assert all(r["moved"] for r in d["segments"] if r["delta_us"]) and "noise: from 2 maps" in diff_text(d)


def test_waiting_for_the_own_loader_points_at_the_loader():
    k = Slot("k", grid=(1,), warps=2, phases=("wait_full", "main", "load"), roles=("compute", "loader"), waits={"wait_full": "@self:loader"})
    m = make([k], {(0, 0): {0: {**warp(0, 0, 20000, wait_full=15000, main=19900), "role": 0}, 1: {**warp(0, 0, 15500, load=14900), "role": 1}}},
             Graph(["k"]))
    x = diagnose(m)["items"][0]
    assert x["what"] == "waiting" and "loader" in x["on_whom"] and "`load`" in x["on_whom"] and "loader" in x["fits"][0]


@pytest.mark.parametrize("said, right, loud", [
    (dict(launch="embed", cause="slow_producer", direction="faster_producer", certainty="certain"), True, False),
    (dict(launch="blend", cause="slow_producer", direction="faster_signal", certainty="certain"), False, True),
    (dict(launch="embed", cause="slow_producer", direction="faster_signal", certainty="likely"), False, False)])
def test_scores(said, right, loud):
    s = score.score(cases.CASES["c05"], said)
    assert (s["right"], s["certain_and_wrong"]) == (right, loud)


def test_no_answer_reaches_the_reader(tmp_path):
    material = pytest.importorskip("material")
    simulate.main(str(tmp_path), repeats=1)
    for name in cases.CASES:
        for with_map in (True, False):
            text = material.shown(tmp_path / name / "0", with_map)
            assert name not in text and "bench" not in text
            assert with_map or "CTAMAP" not in text and "ctamap" not in text


def one(name, *phases, **kw):
    return Slot(name, grid=(1,), phases=phases, **kw)


def first(m, **kw):
    return diagnose(m, **kw)["items"][0]


def test_work_after_a_wait_is_no_cause_if_nothing_else_could_need_the_data():
    m = make([one("a"), one("b", "mix")], {(0, 0): warp(0, 0, 10000), (1, 0): warp(1000, 10500, 30000, mix=29900)})
    assert first(m)["cause_id"] is None
    assert first(m, codegen={"b": {"spill_stores": [4000, 4000]}})["cause_id"] == "registers_spilled"
    assert first(m, codegen={"b": {"spill_stores": [8, 8]}})["cause_id"] is None
    m = make([one("a"), one("b", "table", "mix")], {(0, 0): warp(0, 0, 10000), (1, 0): warp(1000, 10500, 30000, table=25000, mix=29900)})
    assert (first(m)["cause_id"], first(m)["sure"]) == ("work_behind_a_wait", "possible")


def test_the_floor_is_the_one_of_the_whole_launch():
    """The path takes the first 10 of 40 us of ``up``: a floor of 10 us does not put it at its limit."""
    up = one("up", "store", "tail", needs={"bytes": 40_000_000})
    down = one("down", "wait_t", "mix", waits={"wait_t": {"on": "up", "until": "store"}})
    m = make([up, down], {(0, 0): warp(0, 0, 40000, store=10000, tail=39900), (1, 0): warp(500, 600, 45000, wait_t=10300, mix=44900)})
    x = next(x for x in diagnose(m, peak={"bytes_per_s": 4e12})["items"] if x["where"]["launch"] == "up")
    assert x["cause_id"] != "hardware_limit" and x["floor"] is None and any("whole launch took 40.0" in u for u in x["unknown"])


@pytest.mark.parametrize("last_bytes, cause, floor", [(76_000_000, None, 76 / 4 + 3 * 2.5), (10_000_000, None, 10)])
def test_layers_are_judged_together(last_bytes, cause, floor):
    slots = [one(f"l{i}.k", "main", needs={"bytes": last_bytes if i == 3 else 10_000_000}) for i in range(4)]
    m = make(slots, {(i, 0): warp(20000 * i, 20000 * i, 20000 * (i + 1), main=20000 * (i + 1) - 50) for i in range(4)})
    x = first(m, peak={"bytes_per_s": 4e12})
    assert x["launches"] == 4 and x["us"] == 80 and x["cause_id"] == cause and x["floor"]["us"] == pytest.approx(floor, abs=.01)


def test_a_block_that_was_there_in_time_did_not_start_late():
    m = make([one("a"), one("b", "prep", "mix")], {(0, 0): warp(0, 0, 5000), (1, 0): warp(500, 15100, 20000, prep=15000, mix=19900)})
    d = diagnose(m)
    assert d["items"][0]["cause_id"] is None and "started only after" not in render_text(d)


def test_a_kernel_that_got_slower_was_not_hidden():
    def step(a, b, name="b"):
        return make([one("l0.a", "x"), one(name, "y")], {(0, 0): warp(0, 0, a, x=a - 50), (1, 0): warp(a + 500, a + 500, a + 500 + b, y=a + 450 + b)})
    assert first(step(10000, 35000), prev=step(30000, 20000))["cause_id"] is None
    assert first(step(10000, 35000, "l0.b"), prev=step(30000, 2000, "l0.b"))["cause_id"] == "exposed_by_the_last_change"


def test_the_phase_is_the_one_of_the_warp_that_published():
    up = Slot("up", grid=(1,), warps=2, phases=("calc", "store", "load"), roles=("comp", "loader"))
    down = one("down", "wait_t", "mix", waits={"wait_t": {"on": "up", "until": "store"}})
    m = make([up, down], {(0, 0): {0: {**warp(0, 0, 6500, calc=5500, store=6000), "role": 0}, 1: {**warp(0, 0, 9000, load=8900), "role": 1}},
                          (1, 0): warp(500, 600, 12000, wait_t=6200, mix=11900)})
    assert first(m)["where"]["phase"] == "calc"


def test_an_exchange_says_if_the_own_data_left_late():
    k = Slot("ar", grid=(2,), phases=("sent", "received", "mix"))
    m = make([k], {(0, 0): warp(0, 0, 25000, sent=1000, received=22000, mix=24900), (0, 1): warp(0, 0, 24000, sent=20000, received=22000, mix=23900)})
    x = first(m)
    assert x["sure"] == "likely" and "19.0 µs of it passed before" in x["evidence"][0]


def test_a_wait_that_no_edge_explains_is_a_wait():
    m = make([one("a", "prep", "mix")], {(0, 0): warp(0, 20000, 30000, prep=1000, mix=29900)}, Graph(["a"]))
    assert segments(m) == {"work a": 11, "wait a (waited on ?)": 19}


def test_what_is_published_before_the_own_wait_is_work():
    c = one("c", "wait_t", "mix", waits={"wait_t": {"on": "up", "until": "prep"}})
    m = make([one("p"), one("up", "prep", "mix"), c], {(0, 0): warp(0, 0, 2000), (1, 0): warp(2500, 12000, 13000, prep=10000, mix=12900),
                                                     (2, 0): warp(3000, 3100, 40000, wait_t=10300, mix=39900)})
    assert segments(m)["work up"] == 7.5 and segments(m)["handoff p -> up"] == .5


def test_replace_drops_the_repeats(tmp_path):
    k = one("k", "main")
    for replace in (False, False, True):
        store.store(str(tmp_path), "v", "s", make([k], {(0, 0): warp(0, 0, 20000)}), replace=replace)
    assert [e["map"] for e in store.index(str(tmp_path))] == ["v/s.json.gz"]


def test_a_marked_wait_before_the_release_is_a_wait():
    c = one("c", "wait_p", "prep", "mix", waits={"wait_p": "@peers"})
    m = make([one("a", "x"), c], {(0, 0): warp(0, 0, 5000, x=4900), (1, 0): warp(6000, 21200, 30000, wait_p=20000, prep=21000, mix=29900)})
    got = segments(m)
    assert got["wait c (wait_p on @peers)"] == 14 and got["work c"] == pytest.approx(9.8) and first(m)["cause_id"] == "slow_peer"
    m = make([one("a", "x"), c], {(0, 0): warp(0, 0, 5000, x=4900), (1, 0): warp(6000, 21200, 30000, wait_p=21000, mix=29900)})
    assert segments(m)["wait c (wait_p on @peers)"] == 15


def test_a_flag_wait_of_a_publisher_is_charged_to_whom_it_names():
    up = one("up", "wait_t", "prep", "mix", waits={"wait_t": {"on": "q", "until": "x"}})
    c = one("c", "wait_t", "mix", waits={"wait_t": {"on": "up", "until": "prep"}})
    m = make([one("q", "x"), up, c], {(0, 0): warp(0, 0, 9000, x=8000), (1, 0): warp(500, 12000, 13000, wait_t=8200, prep=10000, mix=12900),
                                      (2, 0): warp(600, 700, 40000, wait_t=10200, mix=39900)}, Graph.chain(["q", "up", "c"]))
    assert segments(m)["work q"] == 8 and segments(m)["work up"] == pytest.approx(1.8)


def test_a_publisher_that_started_beside_its_producer_leads_to_it():
    c = one("c", "wait_t", "mix", waits={"wait_t": {"on": "up", "until": "prep"}})
    m = make([one("p", "x"), one("up", "prep", "mix"), c], {(0, 0): warp(0, 0, 50000, x=49900), (1, 0): warp(45000, 51000, 52000, prep=49000, mix=51900),
                                                          (2, 0): warp(46000, 46100, 90000, wait_t=49200, mix=89900)}, Graph.chain(["p", "up", "c"]))
    assert segments(m)["work p"] == 45 and segments(m)["work up"] == 4


@pytest.mark.parametrize("store, cause", [(1500, "registers_spilled"), (8000, "work_behind_a_wait")])
def test_a_better_shown_cause_comes_first(store, cause):
    """Registers in memory: likely if one phase is nearly the whole kernel, else the message does not say where."""
    m = make([one("a", "x"), one("b", "mix", "store")], {(0, 0): warp(0, 0, 10000, x=9900), (1, 0): warp(1000, 10500, 30600 + store, mix=30500, store=30500 + store)})
    x = first(m, codegen={"b": {"spill_stores": [4000, 4000]}})
    assert x["cause_id"] == cause and len(x["also"]) == 1 and any("which of these 2" in u for u in x["unknown"])


def test_nothing_to_gain_needs_every_layer_at_its_limit():
    slots = [one(f"l{i}.k", "x", needs={"bytes": 80_000_000 if i < 3 else 8_000_000}) for i in range(5)]
    m = make(slots, {(i, 0): warp(i * 20000, i * 20000, (i + 1) * 20000, x=(i + 1) * 20000 - 50) for i in range(5)})
    x = first(m, peak={"bytes_per_s": 4e12})
    assert x["cause_id"] is None and x["floor"]["us"] == 64 and not any("nothing to gain" in t for t in x["fits"])
    assert any("only in 3 of 5 launches" in u for u in x["unknown"])


def test_a_launch_faster_than_its_floor_has_a_wrong_floor():
    m = make([one("a", "x", needs={"bytes": 400_000_000})], {(0, 0): warp(0, 0, 10000, x=9950)})
    x = first(m, peak={"bytes_per_s": 4e12})
    assert x["cause_id"] is None and x["floor"] is None and any("less than its floor" in u for u in x["unknown"])


def test_a_wait_without_an_edge_asks_for_the_edge():
    m = make([one("a", "prep", "mix")], {(0, 0): warp(0, 20000, 30000, prep=1000, mix=29900)}, Graph(["a"]))
    assert "missing edge" in first(m)["unknown"][0] and "Slot(waits" not in first(m)["unknown"][0]


@pytest.mark.parametrize("beside", [1.7, 2.5, 4.4])
@pytest.mark.parametrize("repeat", range(3))
def test_a_neighbour_is_not_uneven_work(beside, repeat):
    """On an H100 it took 4.4 times as long (job 3b6e60c9)."""
    x = first(simulate.simulate(cases.quantities("c04", repeat)[0], repeat, beside)[0])
    assert x["cause_id"] == "shared_sms" and x["sure"] == "likely" and x["also"] == []


def test_uneven_work_beside_a_neighbour_is_still_seen():
    us = lambda c: (30000 if c < 8 else 15000) + (15000 if c == 7 else 0)  # noqa: E731
    m = make([Slot("k", grid=(16,), phases=("mix",)), Slot("stats", grid=(8,), phases=("work",))],
             {(0, c): warp(0, 0, us(c), mix=us(c) - 50) for c in range(16)} | {(1, c): warp(0, 0, 28000, work=27900) for c in range(8)}, Graph(["k", "stats"]))
    x = first(m)
    assert x["cause_id"] == "shared_sms" and x["also"] == ["uneven work between blocks"]


def test_loop_waits_before_the_release_are_not_work_that_started_late():
    c = one("c", "wait_p", "prep", "mix", waits={"wait_p": "@peers"})
    m = make([one("a", "x"), c], {(0, 0): warp(0, 0, 5000, x=4900), (1, 0): {**warp(6000, 21200, 30000, prep=21000, mix=29900), "acc": {"wait_p": (14000, 20)}}})
    wait, work = diagnose(m)["items"][:2]
    assert (wait["cause_id"], wait["us"]) == ("slow_peer", 14) and work["us"] == pytest.approx(9.8)
    assert work["cause_id"] is None and work["where"]["phase"] is None and any("loop waits lie" in u for u in work["unknown"])


def test_two_blocks_of_one_launch_on_an_sm_are_not_uneven_work():
    """Seen on an H100: blocks 0 and 70 of 132 on one SM took 60 us, the others 37."""
    def put(c, us, sm):
        return {**{"sm": sm, "warps": {0: warp(0, 0, us, mix=us - 50)}}}
    lay = Layout((Slot("k", grid=(12,), phases=("mix",)),))
    rows = {(0, c): put(c, 60000 if c in (0, 7) else 37000, 0 if c == 7 else c) for c in range(12)}
    import synth
    from ctamap.build import build_map
    names = lay.slots[0].all_phases
    for r in rows.values():
        r["warps"][0]["phases"] = {names.index("mix"): r["warps"][0]["end"] - 50}
    x = first(build_map(lay, synth.ctamap1(lay, rows), Graph(["k"])))
    assert x["cause_id"] == "stacked_blocks" and x["sure"] == "likely" and x["also"] == [] and x["floor"]["us"] == 37


def test_an_early_launch_that_did_not_start_early_is_named():
    """Seen on an H100: a kernel with 120 KB of shared memory does not start on an SM where one without it runs."""
    g = Graph(["a", "b"])
    g.edge("a", "b", "programmatic")
    for start, late in ((21000, True), (2000, False)):
        m = make([one("a", "x"), one("b", "mix")], {(0, 0): warp(0, 0, 20000, x=19900), (1, 0): warp(start, 21100, 60000, mix=59900)}, g)
        assert ("launched to start beside a" in " ".join(first(m)["evidence"])) == late


def _launch(n, block):
    """One launch of n blocks; block(c) -> (us it works, SM)."""
    import synth
    from ctamap.build import build_map
    lay = Layout((Slot("k", grid=(n,), phases=("mix",)),))
    mix = lay.slots[0].all_phases.index("mix")
    rows = {(0, c): {"sm": sm, "warps": {0: {"start": 0, "waited": 0, "end": us * 1000 + c, "phases": {mix: us * 1000 - 50}}}}
            for c in range(n) for us, sm in [block(c)]}
    return first(build_map(lay, synth.ctamap1(lay, rows), Graph(["k"])))


def test_stacked_blocks_do_not_hide_uneven_ones():
    x = _launch(24, lambda c: (60 if c in (0, 7) else 20 + c, 0 if c == 7 else c))
    assert x["cause_id"] == "stacked_blocks" and x["also"] == ["uneven work between blocks"]
    assert x["floor"]["us"] == pytest.approx(43, abs=0.1)  # the longest of the others, not their median
    assert any("also have more work" in u for u in x["unknown"])


def test_more_blocks_than_sms_have_to_share():
    x = _launch(24, lambda c: (30 if c % 16 < 8 else 16, c % 16))
    assert x["cause_id"] != "stacked_blocks" and any("more blocks than the map shows SMs" in u for u in x["unknown"])

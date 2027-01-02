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
    assert g["moved"] == [] and g["step_noise_us"] == 1.0
    main(["diff", "--root", root, "--key", "s"])
    assert " ~" in capsys.readouterr().out


def test_diff_says_when_the_noise_is_not_known():
    k = Slot("k", grid=(1,), phases=("main",))
    a, b = (make([k], {(0, 0): warp(0, 0, e, main=e - 100)}) for e in (20000, 30000))
    assert "noise: not measured" in diff_text(diff_maps(a, b))
    d = diff_maps(a, b, same_cur=[b])
    assert all(r["moved"] for r in d["segments"] if r["delta_us"]) and "noise: two maps" in diff_text(d)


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

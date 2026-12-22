import json
from pathlib import Path

import pytest
from ctamap import flow, mapjson, summary, view
from ctamap.record import Layout, Slot, WarpStamp, CtaStamp

PHASES = ("issue", "pre", "ready", "result", "more")


def test_observed_overlap_counts_and_dependency_limits():
    w = dict(issue="issue", wait_begin="pre", wait_end="ready", work_begin="ready", work_end="result")
    spec = {"series": {"steps": ["pre", "result"]}, "overflow": {"steps": "more"},
            "windows": [w, dict(w, movable=True), dict(w, work_begin="issue", work_end="pre")]}
    slot = Slot("copy", phases=PHASES, flow=spec)
    slot = Layout.from_json(json.loads(json.dumps(Layout((slot,)).to_json()))).slots[0]
    rows = tuple(WarpStamp(i, 0, (0, 0, None, 11000, 1000, 4000, end, 9000, more))
                 for i, end, more in [(0, 7000, None), (1, 7000, 10000), (2, 3000, None), (3, None, None)])
    ctas = [CtaStamp(0, 3, 0, 0, 0, None, 11000, rows)]
    report = flow.measure(slot, ctas)
    assert report["counts"][1] == {"phase": "steps", "source": "lower_bound", "warps_by_count": {"2": 1}}
    unknown, independent, covered = report["windows"]
    assert unknown["median_us"]["candidate_cap"] is None
    assert independent["observed"] == 2 and independent["invalid"] == 1
    assert independent["median_us"] == dict(wait=3., work_before_wait=0., candidate_cap=2.)
    assert covered["median_us"]["work_before_wait"] == 3.
    lines = list(flow.evidence_lines(report))
    assert "mobility unknown" in lines[0] and "2.0 µs (not a speedup)" in lines[1]
    slot.flow["requires"] = [["ready", "result"]]
    assert flow.measure(slot, ctas)["windows"][1]["median_us"]["candidate_cap"] == 0
    with pytest.raises(ValueError, match="cyclic"):
        flow.validate({"requires": [["pre", "ready"], ["ready", "pre"]]}, PHASES)


def test_archived_warp_specialized_map():
    m = mapjson.load(str(Path(__file__).parents[1]/"examples/data/example1_map.json.gz"))
    n = next(n for n in m["nodes"] if n.get("acc"))
    flow.annotate(n, {"parallel": [[["loader", "waited", "end"], ["consumer", "first_full", "mainloop"]]]})
    f = summary.summarize(m)["phase_flow"][n["name"]]
    text = summary.render_text(summary.summarize(m))
    assert "retained map warps only" in text and "[acc_mod_32768]: 8 × 4" in text
    assert f["retained_ctas"] == 1 and f["map_ctas"] == len(n["ctas"]) > 1
    assert f"1/{len(n['ctas'])} map CTAs" in text
    assert f["counts"][0]["warps_by_count"] == {"8": 4}
    assert f["counts"][1]["warps_by_count"] == {"8": 1}
    assert f["parallel"][0]["overlap_us"] == [[34.786, 59.956]]
    assert f["parallel"][0]["median_overlap_us"] == pytest.approx(25.170)
    row = next(r for r in view.view_model(m)["nodes"] if r["flow"])
    assert row["flow"] == f
    assert "25.17 µs median observed overlap" in row["flow_lines"][0]
    del n["phase_flow"]["counts"]
    assert row["flow_lines"][0] in summary.render_text(summary.summarize(m))


def test_dependency_to_work_start_blocks_overlap_even_when_end_unconstrained():
    window = dict(issue="issue", wait_begin="pre", wait_end="ready",
                  work_begin="start_op", work_end="result", movable=True)
    spec = {"windows": [window], "requires": [["gate", "start_op"], ["ready", "gate"]]}
    slot = Slot("op", phases=("issue", "pre", "ready", "gate", "start_op", "result"), flow=spec)
    warp = WarpStamp(0, 0, (0, 0, None, 11000, 1000, 3000, 5000, 6000, 7000, 10000))
    rows = [CtaStamp(0, 3, 0, 0, 0, None, 11000, (warp,))]
    w = flow.measure(slot, rows)["windows"][0]
    assert w["blocked_by_dependency"] and w["median_us"]["candidate_cap"] == 0
    spec["requires"].pop()
    assert flow.measure(slot, rows)["windows"][0]["median_us"]["candidate_cap"] == 2


def test_presence_only_is_not_a_loop_count():
    m = mapjson.load(str(Path(__file__).parents[1]/"examples/data/example1_map.json.gz"))
    node = next(n for n in m["nodes"] if len(n.get("phases", [])) > 4)
    node["phase_flow"] = dict(population="retained map warps only", counts=[
        dict(phase="prepare", source="phase_presence", warps_by_count={"1": 2, "0": 3})])
    result = summary.summarize(m)
    assert result["map"]["phase_coverage"]["nodes_with_any_counts"] == 0
    assert "2 marked, 3 unmarked warps" in summary.render_text(result)


def test_overlap_keeps_zero_and_distinguishes_incomplete_observations():
    pair = [["reader", "pre", "ready"], ["writer", "pre", "ready"]]
    slot = Slot("op", phases=PHASES, roles=("reader", "writer"), flow={"parallel": [pair]})

    def cta(i, *intervals):
        rows = tuple(WarpStamp(w, min(w, 1), (0, 0, None, 9000, 0, a, b, None, None))
                     for w, (a, b) in enumerate(intervals))
        return CtaStamp(0, i, 0, 0, 0, None, 9000, rows)

    read = (1000, 7000)
    rows = [cta(0, read, (2000, 6000), (5000, None)), cta(1, read, (3000, 3000)),
            cta(2, read, (5000, 2000)), cta(3, read)]
    f = flow.measure(slot, iter(rows))
    r = f["parallel"][0]
    assert r["median_overlap_us"] == 2 and r["max_overlap_cta"] == 0
    assert r["observed_ctas"] == 2 and r["recorded_ctas"] == 4 and r["partial_ctas"] == 1
    assert r["missing_intervals"] == r["reversed_intervals"] == 1
    assert "2/4 CTAs" in next(flow.evidence_lines(f))
    missing = flow.measure(slot, rows[2:])
    assert "median_overlap_us" not in missing["parallel"][0]
    assert "overlap not recorded" in next(flow.evidence_lines(missing))

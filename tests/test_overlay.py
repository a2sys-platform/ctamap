"""Counter overlay in `summary` (per segment, per kind, per phase, HBM idle) and `summary --launch`: a synthetic map
with known counters, and a slice of a measured 8-GPU decode step map (tests/data/dsv_slice_w13.json.gz)."""
import json
import os

import pytest
from common import small_map

from ctamap import mapjson, overlay, summary
from ctamap.cli import main

HERE = os.path.dirname(os.path.abspath(__file__))
SLICE = os.path.join(HERE, "data", "dsv_slice_w13.json.gz")
LABELS = ["dram_read_pct", "sm_active_pct", "tensor_pct"]


def counters(dram_hi=50.0, dram_lo=5.0):
    """10 µs samples over [0, 1000): DRAM read high before 300 µs, low after; SM busy before 520; tensor = t / 10."""
    rows = []
    for t in range(0, 1000, 10):
        rows.append([float(t), float(t + 10), dram_hi if t < 300 else dram_lo, 100.0 if t < 520 else 0.0, t / 10.0])
    return {"labels": list(LABELS), "metrics": list(LABELS), "interval_ns": 10000, "samples": rows}


def synth():
    m = small_map()
    m["counters"] = counters()
    m["rank_counters"] = {"0": counters(), "1": counters(dram_hi=30.0, dram_lo=1.0)}
    return m


def test_strips_mean_min_and_partial_samples():
    st = overlay.Strips(counters())
    s = st.stats([(10.0, 310.0)])
    assert s["dram_read_pct"]["mean"] == pytest.approx((290 * 50 + 10 * 5) / 300, abs=0.05)
    assert s["dram_read_pct"]["min"] == 5.0 and s["sm_active_pct"] == {"mean": 100.0, "min": 100.0}
    # an interval inside one sample reads that sample
    assert st.stats([(302.0, 304.0)])["dram_read_pct"] == {"mean": 5.0, "min": 5.0}
    # several intervals: time-weighted mean, min = lowest per-interval mean
    s2 = st.stats([(0.0, 100.0), (500.0, 600.0)])
    assert s2["dram_read_pct"]["mean"] == pytest.approx(27.5) and s2["dram_read_pct"]["min"] == 5.0
    assert s2["tensor_pct"]["min"] == pytest.approx(4.5)  # mean of 0.5 + 1.5 + ... over [0, 100)
    assert st.stats([(2000.0, 2100.0)]) is None and st.stats([]) is None


def test_summary_overlay_synthetic():
    s = summary.summarize(synth(), top=5)
    ov = s["overlay"]
    assert list(s)[-1] == "overlay" and ov["labels"] == LABELS and ov["gpus"] == 2
    seg = {r["segment"]: r for r in ov["top_segments"]}
    g = seg["work l0.gemm"]
    assert g["counters"]["dram_read_pct"]["mean"] == pytest.approx(48.5, abs=0.05)
    assert g["ranks"]["dram_read_pct"]["lo_rank"] == 1 and g["ranks"]["dram_read_pct"]["hi"] == g["counters"][
        "dram_read_pct"]["mean"]
    assert seg["handoff l0.ar -> l0.small"]["counters"]["sm_active_pct"]["mean"] == 0.0
    kind = {r["kind"]: r for r in ov["by_kind"]}
    assert kind["big_gemm"]["work_us"] == 550.0 and kind["big_gemm"]["segments"] == 2
    assert kind["big_gemm"]["counters"]["dram_read_pct"]["mean"] == pytest.approx(
        (290 * 50 + 10 * 5 + 250 * 5) / 550, abs=0.1)
    ph = {k["kind"]: k for k in ov["phases"]}
    assert set(ph) == {"big_gemm", "attn"}
    # l1.gemm is timed on the path but has no warp marks.
    gemm = ph["big_gemm"]
    assert gemm["launches"] == gemm["ctas"] == 1
    assert gemm["path_launches"] == gemm["path_ctas"] == 2
    assert "1/2 launches, 1/2 CTAs" in summary.render_text(s)
    rows = {(r["lane"], r["phase"]): r for r in ph["big_gemm"]["rows"]}
    assert rows[("compute", "main")]["us"] == 40.0 and rows[("loader", "end")]["us"] == 180.0
    assert rows[("compute", "main")]["counters"]["dram_read_pct"]["mean"] == 50.0
    arows = [r["phase"] for r in ph["attn"]["rows"]]
    assert arows == ["waited", "pages", "combine", "end"]
    pages = ph["attn"]["rows"][1]
    assert pages["us"] == 80.0 and pages["counters"]["dram_read_pct"]["mean"] == 5.0
    h = ov["hbm_idle"]
    # DRAM low from 300 µs; no compute [310,320], [520,700], [740,750]; path waits [310,320], [630,700]
    assert h["us"] == 200.0 and h["no_compute_us"] == 200.0 and h["path_wait_us"] == 80.0
    big = h["largest"][0]
    assert (big["start"], big["end"]) == (520.0, 700.0) and big["during"][0] == "no compute"
    assert big["during"][1] == "handoff l0.ar -> l0.small" and big["before"] == "l0.attn" and big["after"] == "l0.small"
    assert big["ranks"]["hi"] == 5.0
    t = summary.render_text(s)
    for key in ("overlay:", "overlay_top_segments:", "overlay_by_kind", "overlay_phases", "hbm_idle_on_waits:",
                "dram_low (whole step"):
        assert key in t
    assert "dram_rd" in t and "48/5" in t
    json.loads(summary.summary(synth(), fmt="json"))
    # a higher threshold counts more idle time
    assert summary.summarize(synth(), hbm_low=60.0)["overlay"]["hbm_idle"]["us"] > 200.0


def test_dram_low_is_the_whole_step_figure():
    """hbm_idle counts only no-compute / path-wait time (200 µs here); dram_low counts every µs of the step with DRAM
    read below the threshold, whatever ran (700 µs: DRAM read is low from 300 µs on)."""
    ov = summary.summarize(synth())["overlay"]
    d = ov["dram_low"]
    assert d["read"] == {"us": 700.0, "pct_of_step": 70.0} and d["covered_us"] == 1000.0 and d["step_us"] == 1000.0
    assert "write" not in d and "read_and_write" not in d  # no DRAM write strip in this map
    assert ov["hbm_idle"]["us"] == 200.0 and ov["hbm_idle"]["scope"].startswith("no-compute or path-wait")
    seg = {r["segment"]: r["dram_read_low_pct"] for r in ov["top_segments"]}
    assert seg["work l0.gemm"] == pytest.approx(3.3) and seg["work l0.attn"] == 100.0
    assert {r["kind"]: r["dram_read_low_pct"] for r in ov["by_kind"]}["big_gemm"] == pytest.approx(47.3)
    t = summary.render_text(summary.summarize(synth()))
    assert "DRAM read < 10% for 700.0 µs = 70.0% of the 1000.0 µs step" in t and "rd<10%" in t
    m = synth()
    m["counters"]["labels"].append("dram_write_pct")
    for r in m["counters"]["samples"]:
        r.append(2.0 if r[0] < 500 else 50.0)
    d = summary.summarize(m)["overlay"]["dram_low"]
    assert d["write"]["us"] == 500.0 and d["read_and_write"] == {"us": 200.0, "pct_of_step": 20.0}


def test_summary_without_counters_has_no_overlay():
    s = summary.summarize(small_map())
    assert s["overlay"] is None and "overlay" not in summary.render_text(s)


def test_launch_detail_synthetic(capsys):
    d = overlay.launch_detail(synth(), "attn")
    assert d["schema"] == "ctamap.launch/1" and d["node"] == "l0.attn" and d["us"] == 220.0
    assert d["before"] == "work l0.gemm" and d["after"] == "work l0.ar"
    segs = {s["segment"] for s in d["segments"]}
    assert {"work l0.attn", "handoff l0.gemm -> l0.attn", "producer-working l0.gemm -> l0.attn"} <= segs
    j = d["jobs"][0]
    assert j["n"] == 1 and j["path_ctas"] == [0]
    assert [r["phase"] for r in j["lanes"][0]["rows"]] == ["waited", "pages", "combine", "end"]
    with pytest.raises(KeyError):
        overlay.launch_detail(synth(), "nope")


def test_real_slice_summary_and_launch(capsys):
    m = mapjson.load(SLICE)
    assert not mapjson.validate(m)
    s = summary.summarize(m, top=6)
    ov = s["overlay"]
    assert ov["gpus"] == 8 and ov["interval_ns"] == 2000 and "dram_read_pct" in ov["labels"]
    w13 = next(r for r in ov["top_segments"] if r["segment"] == "work layers.12.ffn.moe.w13")
    dr = w13["counters"]["dram_read_pct"]
    assert 30.0 < dr["mean"] < 60.0 and dr["min"] <= dr["mean"]
    assert w13["ranks"]["dram_read_pct"]["n"] == 8
    assert w13["ranks"]["dram_read_pct"]["lo"] <= w13["ranks"]["dram_read_pct"]["hi"]
    ph = {k["kind"]: k for k in ov["phases"]}
    rows = {(r["lane"], r["phase"]): r for r in ph["cu_moe_w13"]["rows"]}
    assert ph["cu_moe_w13"]["ctas"] == 3  # the slot chain: three CTAs of the launch on the path
    w2 = next(r for r in s["by_kind"] if r["kind"] == "cu_moe_w2")
    detail = w2["slot_detail"]
    assert detail["segments"] == detail["same_launch"] == 3
    assert detail["before_start_us"] == 1.696 and detail["resident_us"] == 3.52
    assert detail["before_start_us"] + detail["resident_us"] == pytest.approx(w2["slot"])
    mma = rows[("compute", "mma")]
    assert mma["path_work_overlap_us"] == pytest.approx(24.802)
    assert rows[("compute", "waited")]["path_work_overlap_us"] < rows[("compute", "waited")]["us"]
    assert mma["us"] > 5.0 and mma["counters"]["dram_read_pct"]["mean"] > rows[("compute", "waited")]["counters"][
        "dram_read_pct"]["mean"]
    assert ov["hbm_idle"]["us"] >= 0.0
    t = summary.render_text(s)
    tail = t.split("overlay:", 1)[1].splitlines()
    assert len(tail) < 120 and max(len(x) for x in tail) < 200  # compact, read by language models
    # CLI: --launch prints one launch with its row groups and phases
    assert main(["summary", SLICE, "--launch", "layers.12.ffn.moe.w13"]) == 0
    out = capsys.readouterr().out
    assert "schema: ctamap.launch/1" in out and "job compute+epilogue" in out and "mma" in out
    assert main(["summary", SLICE, "--launch", "moe_w13:0", "--json"]) == 0
    d = json.loads(capsys.readouterr().out)
    assert d["node"] == "layers.12.ffn.moe.w13" and d["ctas"] == 1404 and d["overlay"]["gpus"] == 8
    unrec = next(j for j in d["jobs"] if j["job"] == "unrecorded")
    assert unrec["n"] == 1401 and {r["phase"] for r in unrec["cta_spans"]} == {"wait", "work", "tail"}
    assert main(["summary", SLICE, "--hbm-low", "20"]) == 0 and "DRAM read < 20%" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["summary", SLICE, "--launch", "no_such_kernel"])


def test_write_busy_wait_and_subsample_phase():
    m = synth()
    assert summary.summarize(m)["overlay"]["hbm_idle"]["basis"] == "read_only_proxy"
    m["counters"]["labels"].append("dram_write_pct")
    for row in m["counters"]["samples"]:
        row.append(92)
    h = summary.summarize(m)["overlay"]["hbm_idle"]
    assert h["basis"] == "read_and_write" and h["us"] == 0
    row = overlay.Overlay(m).over([(0, 2), (1500, 1502)])
    assert row["subsample_intervals"] == 2
    assert row["counters"]["dram_write_pct"]["coverage_pct"] == 50


def test_full_bins_require_containment_after_clock_margin():
    c = {"labels": ["dram_read_pct"], "interval_ns": 2000,
         "samples": [[0, 2, 80], [2, 4, 60], [4, 6, None], [6, 7, 10]]}
    ov = overlay.Overlay({"counters": c})
    row = ov.over([(0.9, 3.1)])
    assert row["counters"]["dram_read_pct"]["coverage_pct"] == 100
    assert row["subsample_intervals"] == 0 and row["intervals_without_full_sample"] == 1
    assert ov.over([(0, 2), (4, 6), (6, 7)])["intervals_without_full_sample"] == 1
    c["meta"] = {"alignment": {"stamp_clock": {"consistent": True, "error_bound_ns": 400}}}
    ov = overlay.Overlay({"counters": c})
    assert ov.meta()["sample_margin_ns"] == 400
    assert ov.over([(1.6, 4.4)])["intervals_without_full_sample"] == 0
    assert ov.over([(1.601, 4.4)])["intervals_without_full_sample"] == 1


def test_view_and_launch_use_the_same_phase_sample_windows():
    from ctamap import view

    m = synth()
    m["nodes"][0]["warps"]["0"][1][-2] = 16.0  # loader [5, 16] straddles two 10 us bins
    lanes = overlay.launch_detail(m, "l0.gemm")["jobs"][0]["lanes"]
    missing = {lane["lane"]: [r["phase"] for r in lane["rows"]
                              if r.get("intervals_without_full_sample")]
               for lane in lanes}
    assert missing == {"compute": [], "loader": ["waited", "main"]}
    assert view.view_model(m)["nodes"][0]["jobs"][0]["reps"][0]["no_full_sample"] == missing


def test_full_bin_time_is_per_metric_and_matches_view():
    from ctamap import view
    m = synth()
    m["counters"] = {"labels": ["tensor_pct", "dram_read_pct"], "interval_ns": 2000,
                     "samples": [[-1, 1, 50, 50], [1, 3, 60, None], [3, 5, 80, 90]],
                     "meta": {"alignment": {"stamp_clock": {"consistent": True, "error_bound_ns": 400}}}}
    ov = overlay.Overlay(m)
    c = ov.over([(0, 5)])["counters"]
    assert c["tensor_pct"]["coverage_pct"] == 100
    assert c["tensor_pct"]["full_bin_pct"] == 40
    assert c["dram_read_pct"]["coverage_pct"] == 60
    assert c["dram_read_pct"]["full_bin_pct"] == 0
    full, means = [], []
    view.counter_means(m["counters"], 0, 5, full=full, full_mean=means)
    assert means == [c[label]["full_bin_mean"] for label in m["counters"]["labels"]] == [60, None]
    assert c["tensor_pct"]["mean"] == 66
    assert full == [40, 0]
    assert ov.over([(0, 5), (6, 11)])["counters"]["tensor_pct"]["full_bin_pct"] == 20


def test_full_sample_for_one_metric_does_not_certify_another():
    from ctamap import view

    m = synth()
    for sample in m["counters"]["samples"]:
        sample[-1] = None
    rep = view.view_model(m)["nodes"][0]["jobs"][0]["reps"][0]
    assert "main" not in rep["no_full_sample"]["compute"]
    assert rep["missing_metrics"]["compute"]["main"] == ["tensor_pct"]
    lanes = overlay.launch_detail(m, "l0.gemm")["jobs"][0]["lanes"]
    main = next(r for lane in lanes if lane["lane"] == "compute" for r in lane["rows"] if r["phase"] == "main")
    assert "tensor_pct" not in main["counters"]
    assert main["counters"]["dram_read_pct"]["full_bin_mean"] is not None


def test_overlapping_warps_share_bins_but_cannot_join_partial_samples():
    c = {"labels": ["tensor_pct", "dram_read_pct"],
         "samples": [[0, 1, 10, None], [1, 3, 70, 80], [3, 5, 100, 100]]}
    ov = overlay.Overlay({"counters": c})
    # The last two intervals together cover the last bin, but neither contains it.
    rows = ov.over([(1, 3), (0, 3), (1, 3), (3, 4), (4, 5)])["counters"]
    partial = ov.over([(0, 1), (1, 3), (1, 3), (4, 5), (5, 5)])
    assert partial["positive_intervals"] == 4 and overlay._phase_support(partial) == "3/4"
    assert partial["counters"]["tensor_pct"]["intervals_with_full_bin"] == 3
    assert partial["counters"]["dram_read_pct"]["intervals_with_full_bin"] == 2
    assert rows["tensor_pct"]["full_bin_count"] == 2
    assert rows["tensor_pct"]["full_bin_mean"] == 50
    assert rows["tensor_pct"]["full_bin_pct"] == 77.778
    assert rows["dram_read_pct"]["full_bin_count"] == 1
    assert rows["dram_read_pct"]["full_bin_mean"] == 80


def test_hbm_wait_rejects_straddling_bins_and_applies_clock_bound():
    m = synth()
    m["counters"] = {"labels": ["dram_read_pct", "dram_write_pct"],
                     "samples": [[309, 321, 1, 2], [520, 525, 1, 2], [525, 531, 2, 3]]}
    m["counters"]["meta"] = {"alignment": {"stamp_clock": {"consistent": True, "error_bound_ns": 400}}}
    h = overlay.hbm_idle(m, overlay.Overlay(m))
    assert h["overlap_low_us"] == 21 and h["full_bin_us"] == h["us"] == 6
    assert h["path_wait_us"] == 0
    m["counters"]["samples"].pop()
    report = summary.summarize(m)
    assert report["overlay"]["hbm_idle"]["has_full_sample"] is False
    assert "hbm_idle_on_waits: unknown" in summary.render_text(report)


def test_median_lane_cannot_create_a_pm_sample_between_two_warps():
    from ctamap import view
    m = synth()
    m["nodes"][0]["warps"]["0"] = [[0, "wg0", 0, 11, 21, 310], [1, "wg0", 0, 29, 39, 310]]
    # Display median [20,30] fits one bin. Neither recorded warp contains it.
    lane = overlay.launch_detail(m, "l0.gemm")["jobs"][0]["lanes"][0]
    row = next(r for r in lane["rows"] if r["phase"] == "main")
    assert row["start"] == 20 and row["us"] == 10
    assert row["warp_intervals"] == row["intervals_without_full_sample"] == 2
    assert row["counters"]["tensor_pct"]["full_bin_mean"] is None
    rep = view.view_model(m)["nodes"][0]["jobs"][0]["reps"][0]
    assert rep["pm_support"]["compute"]["main"] == [0, 2]
    assert "main" in rep["no_full_sample"]["compute"]
    rows = overlay.kind_phases(m, overlay.Overlay(m), ["big_gemm"])[0]["rows"]
    assert next(r for r in rows if r["phase"] == "main")["intervals_without_full_sample"] == 2


def test_kind_counts_distinct_path_ctas_with_disjoint_lane_roles():
    m = synth()
    m["nodes"][-1]["warps"] = {"0": [[4, "tma_load", 740, 750, 810, 1000]]}
    m["nodes"][0]["warps"]["0"].pop()
    group = overlay.kind_phases(m, overlay.Overlay(m), ["big_gemm"])[0]
    assert group["ctas"] == group["launches"] == 2
    assert all(r["ctas"] == 1 for r in group["rows"])


def test_item_requires_joint_read_write_support_and_excludes_edges():
    m = synth()
    m["counters"] = {"labels": ["dram_read_pct", "dram_write_pct"],
                     "samples": [[0, 20, 1, 1], [20, 30, 1, 80], [30, 40, 1, None], [40, 60, 1, 1]]}
    rows = summary.summarize(m)["overlay"]["top_segments"]
    bins = {r["segment"]: r["dram_full_bins"] for r in rows}
    assert bins["work l0.gemm"] == {"basis": "read_and_write", "covered_us": 30, "low_us": 20}
    assert bins["work l0.attn"]["low_us"] is None


def test_local_pm_requires_explicit_rank_not_matching_device_ordinal():
    from ctamap import perfetto, view
    m = synth()
    m.pop("counters")
    m["meta"] = {}
    assert not overlay.Overlay(m)
    m["meta"]["device"] = 0
    assert not overlay.Overlay(m) and not summary.summarize(m)["counters"]
    assert not view.view_model(m)["counters"]
    events = perfetto.to_trace(m)["traceEvents"]
    assert {e["pid"] for e in events if e["ph"] == "C"}.isdisjoint(
        e["pid"] for e in events if e["ph"] == "X")
    m["meta"]["rank"] = "1"
    m["rank_counters"] = {int(k): v for k, v in m["rank_counters"].items()}
    assert overlay.Overlay(m).over([(0, 10)])["counters"]["dram_read_pct"]["mean"] == 30
    assert view.view_model(m)["counters"]["samples"][0][2] == 30
    assert summary.summarize(m)["counters"]["step_mean_pct"]["dram_read_pct"] == 9.7
    m["counters"] = dict(counters(), meta={"device": 1})
    for consumer in (overlay.Overlay, summary.summarize, view.view_model, perfetto.to_trace):
        with pytest.raises(ValueError, match="counter device mismatch"):
            consumer(m)


def test_rank_range_does_not_compare_partial_bins_or_different_intervals():
    m = synth()
    other = m["rank_counters"]["1"]
    other["samples"][1][2] = None
    ov = overlay.Overlay(m)
    row = ov.over([(0, 10), (10, 20)])["ranks"]
    assert row["dram_read_pct"]["n"] == 2 and row["dram_read_pct"]["full_rank_count"] == 1
    assert row["dram_read_pct"]["full_bins"] is None
    assert overlay._rk(row["dram_read_pct"]) == "-"
    assert row["tensor_pct"]["full_bins"]["n"] == 2
    partial = ov.over([(2, 6)])["ranks"]["tensor_pct"]
    assert partial["full_rank_count"] == 0 and partial["full_bins"] is None
    assert overlay._rk(ov.over([(0, 10)])["ranks"]["dram_read_pct"]) == "30-50"


def test_exclude_bad_rank_without_losing_other_rank_ranges():
    m = synth()
    m["rank_counters"]["2"] = dict(counters(99), meta={"pass": "separate"})
    m["rank_counters"]["3"] = dict(counters(98), overflow=True)
    m["rank_counters"]["4"] = dict(counters(97), alignment={"stamp_clock": {"consistent": False}})
    ov = overlay.Overlay(m)
    assert set(ov.meta()["excluded_ranks"]) == {"2", "3", "4"}
    assert ov.meta()["unverified_ranks"] == ["0", "1"]
    spread = ov.over([(0, 10)])["ranks"]["dram_read_pct"]
    assert spread["hi"] == spread["full_bins"]["hi"] == 50
    assert spread["n"] == 2


def test_rank_range_requires_same_underlying_metric_and_scope():
    from ctamap import view
    m = synth()
    other = m["rank_counters"]["1"]
    other["metrics"][2] = "sm__pipe_tensor_op_hmma_cycles_active"
    ov = overlay.Overlay(m)
    row = ov.over([(0, 10)])
    assert "tensor_pct" in row["counters"] and "tensor_pct" not in row["ranks"]
    assert row["ranks"]["dram_read_pct"]["n"] == 2
    for e in (ov.meta(), summary.summarize(m)["counters"], view.view_model(m)["counters"]["evidence"]):
        assert e["incompatible_rank_metrics"]["tensor_pct"]["1"]["metric"] == other["metrics"][2]
        assert any("Rank ranges omitted" in warning for warning in e["warnings"])
    other["metrics"] = []
    assert not overlay.Overlay(m).over([(0, 10)])["ranks"]
    other.update(metrics=list(LABELS), meta={"scope": "sm"})
    assert not overlay.Overlay(m).over([(0, 10)])["ranks"]


def test_local_strip_and_rank_range_cannot_disagree_on_device():
    m = synth()
    m["meta"] = {"rank": 0, "device": 2}
    m["capture_axis"] = {"device": None}
    m["rank_counters"]["0"]["meta"] = {"device": 3}
    with pytest.raises(ValueError, match="counter device mismatch"):
        overlay.Overlay(m)
    m["rank_counters"]["0"]["meta"]["device"] = "2"
    assert overlay.Overlay(m).device == 2
    m["capture_axis"]["device"] = 0
    with pytest.raises(ValueError, match="map device mismatch"):
        overlay.Overlay(m)
    m["capture_axis"]["device"] = 2
    m["rank_counters"][0] = counters(99)
    with pytest.raises(ValueError, match="duplicate counter rank"):
        overlay.Overlay(m)

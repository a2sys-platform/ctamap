"""Viewer (self-contained, offline), Perfetto export, PNG export."""
import json
import os

import pytest

from common import small_map

from ctamap import perfetto, view


def test_viewer_is_self_contained():
    m = small_map()
    m["perturbation"] = {"threshold_pct": 5.0, "flagged": ["attn"], "step": {"unstamped_us": 9.0, "stamped_us": 10.0,
                                                                              "delta_pct": 11.1}, "kernels": {}}
    h = view.render_html(m, title="t</script>", window=(0.0, 400.0))
    assert h.startswith("<!DOCTYPE html>") and "<canvas" in h
    for bad in ("http://", "https://", "<script src", "<link"):
        assert bad not in h
    assert "t&lt;/script&gt;" in h and "<\\/script>" not in h.split("const D=")[0]
    vm = view.view_model(m)
    assert vm["nodes"][1]["flag"] and vm["nodes"][0]["opaque"] and vm["path"][1]["k"] == "handoff"
    assert vm["path"][1]["p"] == 0 and vm["nodes"][1]["preds"] == [0]
    assert vm["warps"] and vm["gaps"][0] == [0.0, 10.0]


def test_launch_lanes_preserve_stream_zero_and_process_scope():
    m = small_map()
    m["capture_axis"] = {"device": 5, "pid": 12}
    for n, stream in zip(m["nodes"], [0, 7, 0, 0, 0]):
        n["stream"] = stream
    m["nodes"][3]["pid"] = 13
    m["nodes"][4]["device"] = 6
    vm = view.view_model(m)
    assert [n["lane"] for n in vm["nodes"]] == [0, 1, 0, 2, 3]
    assert [(l["device"], l["pid"], l["stream"]) for l in vm["lanes"]] == [
        (5, 12, 0), (5, 12, 7), (5, 13, 0), (6, 12, 0)]


def test_only_unique_focused_launch_inherits_invocation_stream():
    m = {"capture_axis": {"device": 0, "pid": 4, "target": "kernel", "invocation": {"stream": 7}},
         "nodes": [{"name": "a"}]}
    assert view.launch_lanes(m)[0][0]["stream"] == 7
    m["nodes"].append({"name": "b"})
    assert view.launch_lanes(m)[0][0]["stream"] is None
    assert view.launch_lanes({"meta": {"rank": 2}, "nodes": m["nodes"]})[0][0]["device"] is None


def test_role_rows_keep_each_critical_cta_on_its_own_job():
    m = small_map()
    node = m["nodes"][4]
    node["jobs"] = {f"task{i}": str(i) for i in range(8)}
    node["ctas"] = [[i, 5, 740.0, 750.0, None, 760.0 + i] for i in range(8)]
    m["path"].append({"kind": "work", "node": node["name"], "cta": 7, "start": 760., "end": 767.})
    jobs = view.view_model(m)["nodes"][4]["jobs"]
    assert len(jobs) == 8
    assert {j["role"]: j["path_ctas"] for j in jobs if j["path_ctas"]} == {"task0": [0], "task7": [7]}


def test_launch_and_view_keep_path_jobs_beyond_display_limit():
    from ctamap.overlay import launch_detail
    m = small_map()
    node = m["nodes"][0]
    node["jobs"] = {f"task{i}": str(i) for i in range(10)}
    node["ctas"] = [[i, 5, 0., 10., 50., 310.] for i in range(10)]
    for seg in m["path"]:
        if seg["node"] == node["name"]:
            seg["cta"] = 9
    assert len(launch_detail(m, node["name"])["jobs"]) == 10
    detail = launch_detail(m, node["name"], max_jobs=2)
    assert detail["omitted_jobs"] == 7
    for jobs in (detail["jobs"], view.view_model(m, max_jobs=2)["nodes"][0]["jobs"]):
        assert [(j["job"], j["path_ctas"]) for j in jobs] == [("task0", []), ("task1", []), ("task9", [9])]


def test_perfetto_trace():
    t = perfetto.to_trace(small_map())
    ev = t["traceEvents"]
    names = {e["args"]["name"] for e in ev if e.get("name") == "thread_name"}
    assert {"critical path", "big_gemm [tma_load] compute lane", "big_gemm [tma_load] loader lane", "attn compute lane"} <= names
    assert any(x.startswith("no compute") for x in names)
    path = [e for e in ev if e.get("cat") == "path" and e["ph"] == "X"]
    assert len(path) == 7 and path[0]["dur"] == 300.0 and path[0]["name"] == "work l0.gemm 300.00 µs"
    # handoffs are named as the CLI names them (summary, path, diff, propose)
    ho = [e["name"] for e in path if e["args"]["segment_kind"] == "handoff"]
    assert ho and all(" -> " in x for x in ho) and "handoff l0.gemm -> l0.attn 10.00 µs" in ho
    assert sum(1 for e in ev if e["ph"] in "sf") == 2 * 4  # gemm -> attn -> ar -> small -> l1.gemm
    c = perfetto.check(t)
    assert c["processes"] == 1 and c["flows"] == 4
    json.dumps(t)


def test_png_matplotlib(tmp_path):
    from ctamap.png import matplotlib_png

    p = matplotlib_png(small_map(), str(tmp_path / "m.png"), window=(0, 500))
    assert open(p, "rb").read(8) == b"\x89PNG\r\n\x1a\n"


def test_viewer_escapes_every_field_and_draws_all_path_ctas():
    m = small_map()
    m["timer_resolution_ns"] = "<img src=x onerror=alert(1)>"
    m["nodes"][0]["name"] = "__TRACKS__<!--<script>"
    for s in m["path"]:
        if s["node"] == "l0.gemm":
            s["node"] = m["nodes"][0]["name"]
    h = view.render_html(m)
    data = h.split("const D=", 1)[1].split("\n", 1)[0]
    assert "<" not in data and ">" not in data
    assert "esc(D.res)" in h
    # a slot chain on more CTAs than the viewer draws as representatives: every path CTA still gets a row
    n = m["nodes"][4]
    n["ctas"] = [[c, 5, 740.0 + c, 750.0 + c, None, 760.0 + c] for c in range(8)]
    m["path"] += [{"kind": "work", "node": "l1.gemm", "cta": c, "start": 750.0 + c, "end": 760.0 + c}
                  for c in range(1, 8)]
    vm = view.view_model(m)
    pcs = [c for j in vm["nodes"][4]["jobs"] for c in j["path_ctas"]]
    assert sorted(pcs) == list(range(8))
    assert sorted(r["cta"] for j in vm["nodes"][4]["jobs"] for r in j["reps"]) == list(range(8))


def test_viewer_rows_strips_and_phases():
    import os

    from ctamap import mapjson

    m = mapjson.load(os.path.join(os.path.dirname(__file__), "data", "dsv_slice_w13.json.gz"))
    vm = view.view_model(m)
    w13 = next(n for n in vm["nodes"] if n["name"] == "layers.12.ffn.moe.w13")
    # Sparse legacy map: never extrapolate three recorded role sets to 1,401 unknown CTAs.
    from ctamap.overlay import launch_detail
    unknown, recorded = w13["jobs"]
    assert unknown["job"] == "unrecorded" and unknown["n"] == 1401 and not unknown["path_ctas"]
    assert "role unknown" in unknown["role"] and not unknown["reps"][0]["ph"]
    assert recorded["role"] == "compute + epilogue"
    assert recorded["ctaLabel"] == "CTAs 449,616,1093 · n=3"
    assert sorted(recorded["path_ctas"]) == [449, 616, 1093]
    detail = launch_detail(m, w13["name"])
    assert [(j["job"], j["ctas"]) for j in detail["jobs"]] == [(j["job"], j["ctas"]) for j in w13["jobs"]]
    rep = recorded["reps"][0]
    assert [p[0] for p in rep["ph"]["compute"]][:3] == ["waited", "plan", "mma"]
    assert vm["counters"]["labels"][0] == "dram_read_pct" and len(vm["rank_counters"]) == 8
    c0, c1 = m["counters"], vm["counters"]
    k = c0["labels"].index("sm_active_pct")
    assert [r[2 + k] for r in c0["samples"]] == [r[2 + c1["labels"].index("sm_active_pct")] for r in c1["samples"]]
    h = view.render_html(m)
    assert 'id="c-gpus"' in h and "function spot(" in h and "critical path" in h
    for bad in ("http://", "https://", "<script src", "<link"):
        assert bad not in h
    # a node with two recorded role sets keeps both rows
    n = {"name": "x", "kind": "k", "phases": ["start", "waited", "main", "end"], "roles": ["a", "b"],
         "ctas": [[0, 0, 0.0, 1.0, None, 2.0], [1, 1, 0.0, 1.0, None, 2.0], [2, 2, 0.0, 1.0, None, 2.0]],
         "warps": {"0": [[0, "a", 0.0, 1.0, None, 2.0]], "1": [[0, "b", 0.0, 1.0, None, 2.0]]}}
    from ctamap import info

    assert len(info.cta_jobs(n)) == 3


def test_perfetto_real_slice_layout_and_window(tmp_path):
    """The layer-10 slice of a measured decode step: one process per GPU with counters (rank 0 = this map, rank 5 =
    counters only), named and sorted tracks, nested slices, path arrows, a window export that keeps one launch."""
    from ctamap import mapjson

    m = mapjson.load(os.path.join(os.path.dirname(__file__), "data", "dsv_spec_layer10.json.gz"))
    t = perfetto.to_trace(m)
    c = perfetto.check(t)
    assert set(c["counter_tracks"]) == {1, 6} and c["counter_tracks"][1][0] == "1. DRAM read"
    assert all(v == c["counter_tracks"][1] for v in c["counter_tracks"].values())
    ev = t["traceEvents"]
    assert all(e["args"] and list(e["args"]) == ["% of peak"] for e in ev if e["ph"] == "C")
    th = {(e["pid"], e["tid"]): e["args"]["name"] for e in ev if e.get("name") == "thread_name"}
    so = {(e["pid"], e["tid"]): e["args"]["sort_index"] for e in ev if e.get("name") == "thread_sort_index"}
    order = [th[k] for k in sorted(th, key=lambda k: so[k])]
    assert order[0] == "critical path" and order[1].startswith("no compute")
    assert "cu_moe_w13 [compute+epilogue] compute lane" in order and c["flows"] >= 10
    # phases of the path CTA sit inside its launch slice on the lane track
    lane = next(k for k, v in th.items() if v == "cu_moe_w13 [compute+epilogue] compute lane")
    xs = [e for e in ev if e["ph"] == "X" and (e["pid"], e["tid"]) == lane]
    assert {e["name"] for e in xs} >= {"layers.10.ffn.moe.w13", "mma"}
    w13 = [e for e in ev if e["ph"] == "X" and e["name"] == "layers.10.ffn.moe.w13"]  # one slice per CTA job
    assert len(w13) == 2 and min(e["ts"] for e in w13) == 2577.984  # the map's axis, as `ctamap launches` prints
    tw = perfetto.to_trace(m, window=(2577.0, 2607.0))
    cw = perfetto.check(tw)
    names = {e["name"] for e in tw["traceEvents"] if e["ph"] == "X" and e["cat"] not in ("path", "gap")}
    assert "layers.10.ffn.moe.w13" in names and "l10.wqkv_a" not in names and cw["slices"] < c["slices"]
    assert tw["metadata"]["window_us"] == [2577.0, 2607.0]
    s = perfetto.save(m, str(tmp_path / "t.json"))
    assert json.load(open(tmp_path / "t.json"))["traceEvents"] and s["processes"] == 2


def test_perfetto_check_rejects_partial_overlap():
    t = perfetto.to_trace(small_map())
    lane = next(e for e in t["traceEvents"] if e["ph"] == "X" and e["cat"] == "phase.compute")
    t["traceEvents"].append({**lane, "name": "bad", "ts": lane["ts"] + lane["dur"] / 2, "dur": 1e4})
    with pytest.raises(ValueError, match="without nesting"):
        perfetto.check(t)


def test_perfetto_window_keeps_path_launch_off_its_segment(tmp_path, capsys):
    """Review: a path launch whose CTAs overlap the window but whose work segment does not stays on its kernel track,
    never under "other launches"; the CLI prints the bare output path first."""
    from ctamap.cli import main

    m = small_map()  # l0.gemm: CTAs [0, 310], work segment [10, 310]
    t = perfetto.to_trace(m, window=(1.0, 5.0))  # before its work segment starts (10)
    perfetto.check(t)
    th = {(e["pid"], e["tid"]): e["args"]["name"] for e in t["traceEvents"] if e.get("name") == "thread_name"}
    on = {th[(e["pid"], e["tid"])] for e in t["traceEvents"] if e["ph"] == "X" and e["name"] == "l0.gemm"}
    assert on and not any(x.startswith("other launches") for x in on)
    p = tmp_path / "m.json"
    from ctamap import mapjson

    mapjson.save(m, str(p))
    out = str(tmp_path / "t.json")
    assert main(["export", str(p), "--perfetto", out, "--window", "0:100"]) == 0
    assert capsys.readouterr().out.splitlines()[0] == out


def test_example1_cupti_only_kernel_is_marked_everywhere(capsys, tmp_path):
    """Example 1's scale_kernel runs its normal build (CUPTI interval only, 52 % of a 67 µs path): the opaque hint is
    relative to the path, top segments say "opaque, CUPTI only", and every output shows its grid, not "1 CTAs" / -1."""
    from ctamap import info, mapjson, query, summary
    from ctamap.cli import main
    from ctamap.png import matplotlib_png
    from ctamap.view import view_model

    ex = os.path.join(os.path.dirname(__file__), "..", "examples", "data", "example1_map.json.gz")
    m = mapjson.load(ex)
    s = summary.summarize(m)
    top = s["top_segments"][0]
    assert top["segment"] == "work scale" and top["source"] == "cupti" and top["opaque"]
    assert [(o["kernel"], o["cupti"]) for o in s["opaque"]] == [("elementwise", True)] and s["opaque"][0]["opaque_us"] < 50
    t = summary.render_text(s)
    assert "work scale (opaque, CUPTI only)" in t and "hbm_idle_on_waits:" in t and "dram_low (whole step" in t
    assert s["overlay"]["dram_low"]["read"]["pct_of_step"] > 80 and s["overlay"]["hbm_idle"]["us"] < 2
    vm = view_model(m)
    sc = next(n for n in vm["nodes"] if n["name"] == "scale")
    assert sc["nt"] == "264 CTAs, CUPTI only" and sc["opaque"] and sc["source"] == "cupti"
    rows = {r["name"]: r for r in query.launches(m, query.Filter())["rows"]}
    assert rows["scale"]["ctas"] == 264 and rows["scale"]["source"] == "cupti"
    assert main(["path", ex]) == 0
    out = capsys.readouterr().out
    assert f"map: {ex}" in out and " -1 " not in out
    assert info.named_phases(next(n for n in m["nodes"] if n["name"] == "pc")) == ["load", "compute", "first_full",
                                                                                      "mainloop"]
    p = matplotlib_png(m, str(tmp_path / "ex1.png"), title="example 1")
    assert os.path.getsize(p) > 20000


def test_viewer_model_kinds_cta_stats_counters():
    """Detail-panel data (CTA timing, counters during a launch), per-kind table rows and kind colors that a window of
    the map keeps."""
    from ctamap import info

    m = small_map()
    m["counters"] = {"labels": ["sm_active_pct", "dram_read_pct"], "interval_ns": 100000,
                     "samples": [[0.0, 100.0, 50.0, 10.0], [100.0, 200.0, 100.0, None], [200.0, 400.0, 0.0, 30.0]]}
    vm = view.view_model(m)
    # kinds: by walked-path time, each with its palette color, launch count and path split
    ks = {k["kind"]: k for k in vm["kinds"]}
    assert set(ks) == {"big_gemm", "attn", "allreduce_x", "small"}
    assert ks["big_gemm"]["color"] == view.KIND_PALETTE[0] and ks["attn"]["color"] == view.KIND_PALETTE[1]
    assert ks["big_gemm"]["launches"] == 2 and ks["small"]["handoff"] == 70.0 and ks["attn"]["wait_producer"] == 10.0
    assert all(n["color"] == ks[n["kind"]]["color"] for n in vm["nodes"])
    w = info.window(m, 290.0, 560.0)
    vw = view.view_model(w, whole=m)
    assert {n["kind"]: n["color"] for n in vw["nodes"]} == {n["kind"]: n["color"] for n in vm["nodes"]
                                                            if n["kind"] in {x["kind"] for x in vw["nodes"]}}
    # CTA timing of l0.gemm: 2 CTAs on 2 SMs, wait 10, work 290 / 300
    st = vm["nodes"][0]["cta"]
    assert st["n"] == 2 and st["sms"] == 2 and st["wait"][2] == 10.0 and st["work"] == [290.0, 291.0, 295.0, 299.0, 300.0]
    assert sum(st["h_work"]["c"]) == 2 and st["start"][0] == 0.0
    # counters during l0.gemm (0..310): time-weighted mean, max; DRAM read skips the sample without a value
    sm, dr = vm["nodes"][0]["ctr"][vm["counters"]["labels"].index("sm_active_pct")], \
        vm["nodes"][0]["ctr"][vm["counters"]["labels"].index("dram_read_pct")]
    assert sm == [round((50 * 100 + 100 * 100 + 0 * 110) / 310, 1), 100.0] and dr == [round((10 * 100 + 30 * 110) / 210, 1), 30.0]
    assert view.counter_means(m["counters"], 500.0, 600.0) is None
    # a CUPTI-only launch has no CTA records: no timing, opaque path share counted
    m2 = small_map()
    m2["nodes"][3]["ctas"] = [[-1, -1, 700.0, 700.0, None, 740.0]]
    m2["nodes"][3]["source"] = "cupti"
    v2 = view.view_model(m2)
    assert v2["nodes"][3]["cta"] is None and v2["opaque_cupti_us"] == 40.0 and v2["opaque_us"] >= 40.0


def test_viewer_page_controls():
    """The page carries the nsys/ncu-style controls (overview, sticky axis, detail panel, themes, hash hooks) and
    stays offline."""
    h = view.render_html(small_map(), title="x")
    for s in ('id="mini"', 'id="axis"', 'id="panel"', 'id="b-theme"', 'id="b-info"', 'id="q"', 'id="tracks"',
              'id="c-warps"', 'id="b-png"', "prefers-color-scheme", "function panel(", "function hashOpts(",
              "function spot("):
        assert s in h, s
    assert "@import" not in h and "url(" not in h and "src=" not in h.split("const D=")[0]


def test_viewer_nests_few_launches_under_rank_and_worker_rows():
    """With few launches in view the step view draws rank -> worker -> CTA rows; each worker row folds on its own."""
    h = view.render_html(small_map(), title="x")
    for s in ("function drawRank(", "function drawWorker(", "const hier=!one", 'foldKey=r=>"w:"', 'group:"launches"'):
        assert s in h, s
    assert '"worker"' in h  # every launch carries its worker label (or its own name)


def test_occupancy_and_own_time_flags_without_paired_step():
    from ctamap import perturb, summary

    m = small_map()
    m["perturbation"] = perturb.compare(
        {"attn": [1000], "ff": [1200]}, {"attn": [1000], "ff": [1200]},
        codegen={"attn": {"occupancy_changed": True}, "ff": {"occupancy_changed": True}},
        own_unstamped={"ff": [500]}, own_stamped={"ff": [600]})
    report = summary.summarize(m)
    reasons = report["perturbation"]["flag_reasons"]
    assert reasons == {"attn": ["occupancy_changed"], "ff": ["own_delta_pct", "occupancy_changed"]}
    assert view.view_model(m)["pert"]["kernels"]["attn"]["flag_reasons"] == reasons["attn"]
    text = summary.render_text(report)
    assert "not measured" in text and "attn (occupancy_changed)" in text and "None µs" not in text


def test_missing_or_invalid_samples_do_not_imply_a_timing_delta():
    from ctamap import perturb, summary

    m = small_map()
    p = m["perturbation"] = perturb.compare(
        {"a": [1000, 2000], "b": [1000, None], "c": [1000]},
        {"a": [2100], "b": [2000, float("nan")], "c": [2000]},
        [5000, 6000], [5500], own_unstamped={"c": [300]})
    json.dumps(p, allow_nan=False)
    assert not p["flagged"] and "delta_us" not in p["step"]
    assert "unequal counts" in summary.render_text(summary.summarize(m))
    rows = view.view_model(m)["pert"]["kernels"]
    assert rows["a"]["unstamped_us"] == 1.5 and "delta_pct" not in rows["a"]
    assert rows["b"]["n"] == [1, 1] and "delta_pct" not in rows["b"]
    assert rows["c"]["own_sample_issue"] == "missing pass"


def test_consumer_overhead_needs_matched_producer_and_nonzero_own_reference():
    from ctamap import cupti, perturb, summary

    steps = [{"a": (0, 10), "c": (1, 30)}, {"a": (0, 5), "b": (1, 15), "c": (2, 30)}]
    own = cupti.own_durations(steps, ["a", "b", "c"])
    assert own["c"] == [None, 15]
    p = perturb.compare(
        dict(c=[29, 28], x=[12, 12], y=[15]), dict(c=[40, 40], x=[22, 22], y=[45]),
        own_unstamped=dict(c=own["c"], x=[10], y=[0]), own_stamped=dict(c=[15, 15], x=[20], y=[10]))
    assert not p["flagged"]
    for row in p["kernels"].values():
        assert row["own_sample_issue"] and "own_delta_pct" not in row
    assert p["kernels"]["y"]["own_delta_us"] == .01
    report = summary.summarize(dict(small_map(), perturbation=p))
    assert set(report["perturbation"]["sample_issues"]) == {"c", "x", "y"}
    assert "own: zero baseline" in summary.render_text(report)


def test_step_comparison_preserves_outlier_and_matches_by_id():
    from ctamap import perturb, query, summary

    control = {"a": [10, 10, 10], "b": [20, 20, 20]}
    measured = {"b": [20, 20, 20], "a": [10, 10, 100]}
    row = perturb.paired_steps(control, measured, measured_first={"a": True, "b": False})
    assert row["by_order"]["measured"] == {"n": 1, "median_pair_pct": 0, "median_pair_ns": 0, "pooled_pct": 300}
    assert row["by_order"]["control"]["pooled_pct"] == 0
    assert row["median_pair_pct"] == 0 and row["pooled_pct"] == 100
    assert row["omit_one_pair_pooled_pct"] == [0, 300]
    m = small_map()
    m["perturbation"] = {"step_comparisons": {"PM": row}}
    report = summary.summarize(m)
    assert report["perturbation"]["step_comparisons"]["PM"] == row
    line, = view.view_model(m)["comparison_lines"]
    text = summary.render_text(report)
    assert "measured first +0.000% (+0.000 µs) (n=1) total +300.000%" in line
    assert "+100.000%" in line and line in text and "not measured for both" not in text
    assert "no complete" not in query.caveat(m) and "step_comparisons" in query.caveat(m)
    for bad in [dict(a=[1]), dict(measured, b=[20]), dict(measured, b=[20, 0, 20])]:
        with pytest.raises(ValueError):
            perturb.paired_steps(control, bad)


def test_execution_order_uses_pair_ids_and_does_not_invent_a_reverse_group():
    from ctamap import perturb, query

    a = {"one": [100], "two": [100]}
    b = {"two": [90], "one": [110]}
    row = perturb.paired_steps(a, b, measured_first={"two": True, "one": False})
    assert row["by_order"]["control"]["median_pair_pct"] == pytest.approx(10)
    assert row["by_order"]["measured"]["median_pair_pct"] == pytest.approx(-10)
    one = perturb.paired_steps(a, b, measured_first=dict.fromkeys(a, False))
    assert set(one["by_order"]) == {"control"}
    assert "by_order" not in perturb.paired_steps(a, b)
    for order in [{"one": True}, {"one": False, "two": "False"}]:
        with pytest.raises(ValueError):
            perturb.paired_steps(a, b, measured_first=order)
    m = small_map()
    p = m["perturbation"] = perturb.compare({}, {}, [100], [])
    p["step_comparisons"] = {"PM": one}
    assert "only one order observed" in view.view_model(m)["comparison_lines"][0]
    note = query.caveat(m)
    assert "None µs" not in note and "missing pass" in note and "step_comparisons" in note


def test_condition_names_and_repeat_ids_survive_browser_and_summary():
    from ctamap import perturb, summary

    durations = {str(2**53 + 1): [10], "retry": [20]}
    row = perturb.paired_steps(durations, durations, control_name="marks", measured_name="marks + PM",
                               measured_first={"retry": False, str(2**53 + 1): True})
    m = small_map()
    m["perturbation"] = {"step_comparisons": {"cost": row}}
    vm, _ = json.JSONDecoder().raw_decode(view.render_html(m).split("const D=", 1)[1])
    assert vm["pert"]["step_comparisons"] == summary.summarize(m)["perturbation"]["step_comparisons"]
    assert vm["pert"]["step_comparisons"]["cost"]["pairs"][0]["id"] == str(2**53 + 1)
    line, = vm["comparison_lines"]
    assert "marks → marks + PM" in line and "marks + PM first" in line
    for key in (2**53 + 1, True, "", (1, 2)):
        with pytest.raises(ValueError):
            perturb.paired_steps({key: [1]}, {key: [2]})
    with pytest.raises(ValueError):
        perturb.paired_steps(durations, durations, control_name="PM", measured_name="PM")


def test_matched_launch_timings_do_not_leak_to_another_layer():
    from ctamap import perturb, summary

    m = small_map()
    row = perturb.paired_steps({"a": [1000, 3000]}, {"a": [1000, 2000]},
                               control_name="marks", measured_name="marks + PM",
                               timing_source="CUPTI replay")
    m["perturbation"] = {"kernel_comparisons": {"l0.gemm": {"PM": row}}}
    report = summary.summarize(m)
    assert report["perturbation"]["kernel_comparisons"]["l0.gemm"]["PM"] == row
    nodes = {n["name"]: n for n in view.view_model(m)["nodes"]}
    line, = nodes["l0.gemm"]["timings"]
    assert "[CUPTI replay]" in line and row["timing_source"] == "CUPTI replay"
    assert "2 observations per condition" in line
    assert "mean 2.000 → 1.500 µs" in line and "-25.000%" in line
    assert line in summary.render_text(report) and "timings" not in nodes["l1.gemm"]


def test_timing_identity_agrees_for_symbol_and_per_launch_override():
    from ctamap import perturb, query, summary

    m = small_map()
    for n in m["nodes"]:
        if n["name"] in ("l0.gemm", "l1.gemm"):
            n["kind"] = "cu_shared"
    m["perturbation"] = perturb.compare({"shared": [1000], "l1.gemm": [1000]},
                                        {"shared": [1000], "l1.gemm": [1000]},
                                        codegen={"shared": {"occupancy_changed": True}})
    result = query.launches(m, query.Filter())
    rows = {r["name"]: r for r in result["rows"]}
    nodes = {n["name"]: n for n in view.view_model(m)["nodes"]}
    for name, key, flag in [("l0.gemm", "shared", True), ("l1.gemm", "l1.gemm", False)]:
        assert nodes[name]["timing_key"] == rows[name]["timing_key"] == key
        assert nodes[name]["flag"] == bool(rows[name]["perturbed"]) == flag
    assert rows["l0.gemm"]["timing"]["flag_reasons"] == ["occupancy_changed"]
    assert summary.summarize(m)["perturbation"]["flagged_nodes"] == 1
    assert "occupancy change" in query.render_launches(result)


def test_resource_comparison_survives_summary_and_drilldown():
    from ctamap import codegen, summary

    before = dict(regs=62, local_bytes=0, static_smem=8, dynamic_smem=4096, occupancy=3)
    cg = codegen.compare(before, dict(before, local_bytes=32, dynamic_smem=8192, occupancy=2))
    assert cg["smem_changed"] and cg["local_bytes_delta"] == 32 and "spills_added" not in cg
    m = small_map()
    m["perturbation"] = {"kernels": {"l0.gemm": {"codegen": cg, "stamped": True}}}
    s = summary.summarize(m)
    assert s["perturbation"]["codegen"]["l0.gemm"] == cg
    nodes = {n["name"]: n for n in view.view_model(m)["nodes"]}
    line = nodes["l0.gemm"]["resources"]
    assert "max CTAs/SM 3 → 2" in line and "dynamic shared B/CTA 4096 → 8192" in line
    assert line in summary.render_text(s) and "resources" not in nodes["l1.gemm"]


def test_absolute_cost_uses_each_pair_baseline():
    from ctamap import perturb

    row = perturb.paired_steps({1: [10000], 2: [100000]}, {1: [11000], 2: [90000]},
                               measured_first={1: False, 2: True})
    assert row["median_pair_ns"] == -4500
    assert row["by_order"]["measured"]["median_pair_ns"] == -10000
    line, = perturb.paired_lines({"PM": row})
    assert "(-4.500 µs)" in line and "(-10.000 µs)" in line and "(+1.000 µs)" in line


@pytest.mark.parametrize("missing", [0, 1, 2])
def test_cta_panel_matches_agent_quantiles_without_imputing_release(missing):
    from ctamap import query

    m = small_map()
    node = m["nodes"][0]
    for c in node["ctas"][:missing]:
        c[1] = c[3] = None
    panel = view.view_model(m)["nodes"][0]["cta"]
    group, = query.ctas_query(m, query.Filter(), launch=node["name"], group_by="none")["groups"]
    assert panel["sms"] == group["sms"]
    assert panel["released"] == group["wait"]["n"] == 2 - missing
    for key in ("start", "wait", "work"):
        assert panel[key][1:] == [group[key][q] for q in ("p10", "p50", "p90", "max")]
    assert (panel["h_work"] is None) == (missing == 2)

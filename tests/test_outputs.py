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


def test_perfetto_trace():
    t = perfetto.to_trace(small_map())
    ev = t["traceEvents"]
    names = {e["args"]["name"] for e in ev if e.get("name") == "thread_name"}
    assert {"critical path", "big_gemm [tma_load] compute lane", "big_gemm [tma_load] loader lane", "attn compute lane"} <= names
    assert any(x.startswith("no compute") for x in names)
    path = [e for e in ev if e.get("cat") == "path" and e["ph"] == "X"]
    assert len(path) == 7 and path[0]["dur"] == 300.0 and path[0]["name"] == "work l0.gemm 300.00 µs"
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


def test_viewer_rows_strips_and_phases():
    import os

    from ctamap import mapjson

    m = mapjson.load(os.path.join(os.path.dirname(__file__), "data", "dsv_slice_w13.json.gz"))
    vm = view.view_model(m)
    w13 = next(n for n in vm["nodes"] if n["name"] == "layers.12.ffn.moe.w13")
    # 3 CTAs with warp records (one role set) + 1401 without: one row, as Figure 13 draws it
    assert len(w13["jobs"]) == 1 and w13["jobs"][0]["n"] == 1404 and "warp records" in w13["jobs"][0]["note"]
    assert sorted(w13["jobs"][0]["path_ctas"]) == [449, 616, 1093]
    rep = w13["jobs"][0]["reps"][0]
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

    assert len(view._merge_unrecorded(n, info.cta_jobs(n))) == 3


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

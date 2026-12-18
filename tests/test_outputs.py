"""Viewer (self-contained, offline), Perfetto export, PNG export."""
import json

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
    assert {"critical path", "no compute", "l0.gemm"} <= names
    path = [e for e in ev if e.get("cat") == "path" and e["ph"] == "X"]
    assert len(path) == 7 and path[0]["dur"] == 300.0
    assert sum(1 for e in ev if e["ph"] in "sf") == 2 * 6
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

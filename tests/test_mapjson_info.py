"""Map document (schema, round trip, legacy upgrade) and what info / summary read from it."""
import json

import pytest
from common import small_map

from ctamap import info as MI
from ctamap import mapjson, summary


def test_phase_lanes_match_role_words_not_substrings():
    from ctamap import overlay, query

    m = small_map()
    n = m["nodes"][0]
    for compute, loader in [("softmax_reduce", "TmaLoader"), ("payload", "loadKV"),
                            ("SoftMax", "TMA0"), ("postmath", "kv_prefetcher_1")]:
        n["warps"]["0"][0][1], n["warps"]["0"][1][1] = compute, loader
        lanes = MI.lanes(n, 0)
        assert lanes["compute"]["roles"] == [compute] and lanes["loader"]["roles"] == [loader]
        assert set(overlay.phase_spans(n, 0)) == {"compute", "loader"}
        rows = query.phase_table(m, query.Filter())["rows"]
        assert {(r["role"], r["lane"]) for r in rows if r["group"] == "big_gemm"} == {
            (compute, "compute"), (loader, "loader")}


def test_roundtrip_and_validate(tmp_path):
    m = small_map()
    for name in ("m.json", "m.json.gz"):
        p = str(tmp_path / name)
        mapjson.save(m, p)
        assert mapjson.load(p) == m
    assert mapjson.validate(m) == []
    bad = small_map()
    bad["path"][0]["kind"] = "nap"
    bad["nodes"][0]["ctas"][0] = [0, 0, 5.0, 4.0, None]
    bad["edges"].append(["nope", "l0.attn", "completion"])
    errs = mapjson.validate(bad)
    assert any("kind" in e for e in errs) and any("columns" in e for e in errs) and any("unknown node" in e
                                                                                          for e in errs)
    assert mapjson.validate({"schema": "x"})[0].startswith("missing")


def test_legacy_upgrade_and_unknown_schema():
    m = small_map()
    del m["schema"]
    m["nodes"][3]["cupti"] = True
    u = mapjson.upgrade(m)
    assert u["schema"] == mapjson.SCHEMA and u["nodes"][3]["source"] == "cupti" and u["nodes"][0]["source"] == "stamp"
    with pytest.raises(ValueError):
        mapjson.upgrade({"schema": "ctamap.map/99"})


def test_compute_gaps_comm_not_compute():
    g = MI.compute_gaps(small_map())
    assert g["gaps"] == [[0.0, 10.0], [310.0, 320.0], [520.0, 700.0], [740.0, 750.0]]
    assert g["no_compute_us"] == 210.0 and g["pct"] == 21.0
    m = small_map()
    m["nodes"][2]["comm"] = False  # an explicit flag wins over the name
    assert MI.compute_gaps(m)["no_compute_us"] == 110.0


def test_opaque_jobs_lanes_window():
    o = MI.opaque(small_map())
    assert [h["kernel"] for h in o["hints"]] == ["big_gemm"]  # attn / ar have named phases, small is < 5 % of the path
    assert [b["kernel"] for b in o["below"]] == ["small"]
    n = small_map()["nodes"][0]
    assert [j["job"] for j in MI.cta_jobs(n)] == ["tma_load", "unrecorded"]
    ln = MI.lanes(n, 0)
    assert ln["loader"]["roles"] == ["tma_load"] and ln["compute"]["start"] == 10.0
    w = MI.window(small_map(), 300.0, 520.0)
    assert w["span_us"] == 220.0 and {x["name"] for x in w["nodes"]} == {"l0.gemm", "l0.attn", "l0.ar"}
    assert MI.find_launch(small_map(), "big_gemm") == (0.0, 310.0, "l0.gemm")


def test_summary_text_and_json_stable():
    m = small_map()
    m["perturbation"] = {"threshold_pct": 5.0, "flagged": ["big_gemm"],
                         "step": {"unstamped_us": 950.0, "stamped_us": 1000.0, "delta_pct": 5.26}}
    s = summary.summarize(m)
    assert s["schema"] == "ctamap.summary/1"
    assert list(s) == ["schema", "map", "path", "top_segments", "overlapped_waits", "by_kind", "no_compute", "opaque",
                       "opaque_below", "clock", "warp_clock", "perturbation", "counters", "decision_rule", "communication", "overlay"]
    assert s["top_segments"][0] == {"segment": "work l0.gemm", "kind": "work", "us": 300.0, "pct_of_path": 30.0,
                                    "fix": "no named phases in l0.gemm: internal work and stalls are unresolved",
                                    "source": "stamp", "opaque": True}
    assert "work l0.gemm (opaque, no named phases)" in summary.render_text(s)
    assert s["path"]["producer_working_us"] == 10.0 and s["no_compute"]["us"] == 210.0
    assert s["perturbation"]["flagged_nodes"] == 2 and "950.0" in s["decision_rule"]
    t = summary.render_text(s)
    for key in ("path_us:", "perturbation:", "decision:", "top_segments", "no_compute:", "opaque", "clock:"):
        assert key in t
    json.loads(summary.summary(m, fmt="json"))


def test_not_a_map_is_refused():
    with pytest.raises(ValueError, match="not a map"):
        mapjson.upgrade({"map": {}, "edges": []})


def test_small_opaque_segment_does_not_become_observed_below_hint_threshold():
    m = small_map()
    s = summary.summarize(m, top=100)
    for row in s["top_segments"]:
        if row["kind"] != "work":
            continue
        name = row["segment"].removeprefix("work ")
        node = next(n for n in m["nodes"] if n["name"] == name)
        if MI.is_opaque(node) or MI.is_cupti_only(node):
            assert row["opaque"], row
            assert "unresolved" in row["fix"], row
    assert any(row["opaque"] and row["pct_of_path"] < 5 for row in s["top_segments"])
    text = summary.render_text(s)
    assert "faster code" not in text
    assert "low occupancy" not in text


def test_cta_jobs_independent_of_warp_roles():
    from ctamap.record import Layout, Slot, CtaStamp, WarpStamp, StampSet
    from ctamap.walk import Path
    from ctamap.view import view_model

    with pytest.raises(ValueError, match="cta_jobs"):
        Layout((Slot("fused", grid=(4,), cta_jobs=("query",)),))
    slot = Slot("fused", grid=(4,), worker="h8", roles=("compute", "loader"),
                cta_jobs=("input+query", "input+query", "query", "query"))
    layout = Layout.from_json(Layout((slot,)).to_json())
    cs = [CtaStamp(0, i, i, 0, 10, None, 100 + i,
                   tuple(WarpStamp(w, w, (0, 10, None, 100 + i)) for w in (0, 1))) for i in range(4)]
    st = StampSet(layout, [cs], 0, [], 1, phase_clocks=["globaltimer"])
    doc = mapjson.build_map(None, st, Path(103, []))
    assert doc["nodes"][0]["phase_clock"] == "globaltimer"
    assert set(doc["nodes"][0]["warps"]) == {"1", "3"}
    assert doc["nodes"][0]["worker"] == view_model(doc)["nodes"][0]["worker"] == "h8"
    jobs = view_model(doc)["nodes"][0]["jobs"]
    assert [(j["role"], j["ctas"]) for j in jobs] == [("input+query", "0-1"), ("query", "2-3")]
    assert all(set(j["reps"][0]["ph"]) == {"compute", "loader"} for j in jobs)


def test_loader_only_tail_and_pruned_compute_warp_intervals():
    from ctamap.record import Layout, Slot, CtaStamp, WarpStamp, StampSet
    from ctamap.walk import Path
    from ctamap.view import view_model

    slot = Slot("fused", grid=(2,), warps=2, roles=("softmax", "loader"))
    cs = [CtaStamp(0, i, i, 0, 0, None, 10000+i,
                   (WarpStamp(0, 0, (0, a, None, b)), WarpStamp(1, 1, (0, 0, None, 10000+i))))
          for i, (a, b) in enumerate([(1000, 3000), (4000, 7000)])]
    st = StampSet(Layout((slot,)), [cs], 0, [], 1, phase_clocks=["globaltimer_ordered"])
    doc = mapjson.build_map(None, st, Path(10001, []))
    assert set(doc["nodes"][0]["warps"]) == {"1"}
    vm = view_model(doc)
    assert vm["gaps"] == [[0, 1], [3, 4], [7, 10.001]]
    assert MI.compute_gaps(MI.window(doc, 2, 5))["gaps"] == [[1, 2]]
    assert vm["nc_scope"]["warp_nodes"] == 1
    st.phase_clocks[0] = "mixed"
    fallback = mapjson.build_map(None, st, Path(10001, []))
    assert MI.compute_gaps(fallback)["gaps"] == []


def test_window_rebases_phase_evidence_but_not_durations_or_absolute_invocations():
    m = small_map()
    origin = 1_700_000_000_000_000_000
    m["capture_axis"] = {"origin_ns": origin, "invocation": {"start": origin + 4000}}
    m["axis"] = {"shift_us": -2.5}
    flow = m["nodes"][0]["phase_flow"] = {
        "parallel": [{"overlap_us": [[8, 12]], "median_overlap_us": 4}],
        "windows": [{"work_before_longest_wait_us": [7, 10], "median_us": {"wait": 6},
                     "longest_wait": {"times_us": {"wait_begin": 10, "wait_end": 16}}}]}
    w = MI.window(m, 9.001, 60)
    cut = w["nodes"][0]["phase_flow"]
    assert cut["parallel"] == [{"overlap_us": [[-1.001, 2.999]], "median_overlap_us": 4}]
    assert cut["windows"][0]["longest_wait"]["times_us"] == {"wait_begin": .999, "wait_end": 6.999}
    assert cut["windows"][0]["work_before_longest_wait_us"] == [-2.001, .999]
    assert cut["windows"][0]["median_us"]["wait"] == 6
    assert w["capture_axis"]["origin_ns"] == origin + 9001
    assert w["capture_axis"]["invocation"]["start"] == origin + 4000
    assert w["axis"]["shift_us"] == 6.501 and flow["parallel"][0]["overlap_us"] == [[8, 12]]

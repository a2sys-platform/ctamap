"""The question commands (`launches`, `path`, `ctas`, `phases`, `summary --kernel`, `diff --by`): the synthetic map of
common.py with hand-computed answers, and a slice of a measured 8-GPU decode step (tests/data/dsv_spec_layer10.json.gz:
layer 10 of the i0-cd09ed1 spec_B1 rank-0 map: its 15 launches, their path segments, the skew of its two all-reduces,
the counter strips over it; the expected numbers were read off the full map)."""
import copy
import json
import os

import pytest
from common import small_map

from ctamap import diff, mapjson, query as Q, summary
from ctamap.cli import main

HERE = os.path.dirname(os.path.abspath(__file__))
L10 = os.path.join(HERE, "data", "dsv_spec_layer10.json.gz")


def test_layer_and_op_from_names():
    for name, layer, op in (("l10.wo_a", 10, "l*.wo_a"), ("layers.10.ffn.moe.w13", 10, "layers.*.ffn.moe.w13"),
                            ("mtp.0.ffn.moe.gate", "mtp0", "mtp.*.ffn.moe.gate"),
                            ("mhc.mtp2.attn", "mtp2", "mhc.mtp*.attn"), ("mtp1.wo_a", "mtp1", "mtp*.wo_a"),
                            ("mhc.l7.ffn", 7, "mhc.l*.ffn"), ("dspark.rows", None, "dspark.rows"),
                            ("x0.l", None, "x0.l")):
        assert Q.layer_of(name) == layer and Q.op_of(name) == op
    assert Q.parse_layers("0,2,5-7") == {0, 2, 5, 6, 7} and Q.parse_layers(None) is None
    assert Q.parse_layers("0,mtp0-1") == {0, "mtp0", "mtp1"} and Q.parse_layers("mtp") == {"mtp"}


def test_mtp_stages_are_not_main_layers():
    """Review HIGH 1: draft (MTP) nodes are their own layer groups; --layer 0 selects only main layer 0."""
    m = small_map()
    m["nodes"] += [{"name": "mtp0.gemm", "kind": "big_gemm", "grid": [1, 1, 1], "ctas": [[0, 7, 1000.0, 1001.0, None,
                                                                                             1010.0]]},
                   {"name": "mtp.1.ffn.moe.w13", "kind": "w13", "grid": [1, 1, 1],
                    "ctas": [[0, 8, 1010.0, 1011.0, None, 1020.0]]}]
    l0 = [r["name"] for r in Q.launches(m, Q.Filter(layers="0"))["rows"]]
    assert l0 == ["l0.gemm", "l0.attn", "l0.ar", "l0.small"]
    assert [r["name"] for r in Q.launches(m, Q.Filter(layers="mtp0"))["rows"]] == ["mtp0.gemm"]
    assert [r["name"] for r in Q.launches(m, Q.Filter(layers="mtp"))["rows"]] == ["mtp0.gemm", "mtp.1.ffn.moe.w13"]
    g = Q.launches(m, Q.Filter(), by="layer", sort="name")["groups"]  # review MEDIUM 3: mixed keys sort
    assert [x["key"] for x in g] == [0, 1, "mtp0", "mtp1"] and g[0]["launches"] == 4
    p = Q.path_query(m, Q.Filter(), by="layer", sort="name")["groups"]
    assert [x["key"] for x in p] == [0, 1]
    real = Q.launches(mapjson.load(L10), Q.Filter(), by="layer", sort="name")["groups"]
    assert [x["key"] for x in real] == [10]


def test_refused_combinations_and_sorts():
    m = small_map()
    for call in (lambda: Q.path_query(m, Q.Filter(kernel="gemm"), around="l0.ar"),
                 lambda: Q.ctas_query(m, Q.Filter(name="l0"), launch="l0.gemm"),
                 lambda: Q.phase_table(m, Q.Filter(layers="0"), launch="l0.gemm"),
                 lambda: Q.launches(m, Q.Filter(), by="kind", sort="start"),
                 lambda: Q.launches(m, Q.Filter(), sort="launches"),
                 lambda: Q.path_query(m, Q.Filter(), sort="name"),
                 lambda: Q.path_query(m, Q.Filter(), by="op", sort="start")):
        with pytest.raises(ValueError):
            call()
    assert Q.path_query(m, Q.Filter(), sort="prodw")["rows"][0]["node"] == "l0.attn"
    n = copy.deepcopy(m)
    del n["nodes"][4]["grid"]
    d = Q.ctas_query(n, Q.Filter(), launch="l1.gemm", group_by="gx", late=1)
    assert d["late"][0]["x"] is None and d["groups"][0]["group"] == "-"
    assert " - " in Q.render_ctas(d).splitlines()[-1]
    assert Q.phase_table(m, Q.Filter())["source"] == {"warps": 2}  # launches with warp rows


def test_launches_synthetic():
    m = small_map()
    d = Q.launches(m, Q.Filter())
    r = {x["name"]: x for x in d["rows"]}
    g = r["l0.gemm"]
    assert (g["start"], g["waited_first"], g["end"], g["us"], g["released_us"]) == (0.0, 10.0, 310.0, 310.0, 300.0)
    assert g["on_path_us"] == 300.0 and g["after_prev_us"] is None and g["layer"] == 0 and g["n"] == 0
    a = r["l0.attn"]
    assert a["after_prev_us"] == 10.0 and a["prev"] == "l0.gemm"  # released at 320, gemm ended at 310
    assert a["path"]["handoff"] == 10.0 and a["path"]["producer_working"] == 10.0 and a["on_path_us"] == 210.0
    assert r["l1.gemm"]["n"] == 1 and r["l1.gemm"]["layer"] == 1
    k = Q.launches(m, Q.Filter(), by="kind")["groups"]
    bg = next(x for x in k if x["key"] == "big_gemm")
    assert bg["launches"] == 2 and bg["us_sum"] == 570.0 and bg["on_path_us"] == 550.0
    assert [x["name"] for x in Q.launches(m, Q.Filter(kernel="gemm", layers="1"))["rows"]] == ["l1.gemm"]
    assert [x["name"] for x in Q.launches(m, Q.Filter(window=(600, 720)))["rows"]] == ["l0.ar", "l0.small"]
    txt = Q.render_launches(d)
    assert "units: µs" in txt and "stamped build" in txt and "l0.attn" in txt


def test_launches_real_slice():
    m = mapjson.load(L10)
    d = Q.launches(m, Q.Filter(name="w13"), counters=True)
    (w13,) = d["rows"]
    assert (w13["start"], w13["end"], w13["ctas"], w13["grid"]) == (2577.984, 2606.272, 1404, [1404, 1, 1])
    assert w13["prev"] == "layers.10.ffn.moe.topk" and w13["on_path_us"] == pytest.approx(24.48, abs=0.01)
    assert set(w13["counters"]) >= {"dram_read_pct", "sm_active_pct"}
    ar = Q.launches(m, Q.Filter(name="_ar$"))["rows"]
    assert [x["name"] for x in ar] == ["l10.attn_ar", "layers.10.moe_ar"]
    assert all(x["skew"]["spread_us"] > 0 and x["skew"]["last_rank"] is not None for x in ar)
    g = Q.launches(m, Q.Filter(name="_ar$"), by="kind")["groups"][0]
    assert g["key"] == "cu_ar_lam" and g["skew"]["n"] == 2 and sum(g["skew"]["last_rank_counts"].values()) == 2
    du = Q.launches(m, Q.Filter(), during="layers.10.ffn.moe.w13")
    assert [x["name"] for x in du["rows"]] == ["layers.10.ffn.moe.topk"]
    assert du["rows"][0]["overlap"]["overlap_us"] == pytest.approx(3.81, abs=0.01)
    t = Q.render_launches(Q.launches(m, Q.Filter(), by="op", counters=True))
    assert "layers.*.ffn.moe.w13" in t and "dram_rd" in t


def test_path_synthetic():
    m = small_map()
    k = {g["key"]: g for g in Q.path_query(m, Q.Filter(), by="kind")["groups"]}
    for kind, d in m["by_kind_us"].items():  # the aggregation agrees with the map's own by_kind_us
        for cat, v in d.items():
            assert k[kind]["producer_working" if cat == "wait_producer" else cat] == v
    a = Q.path_query(m, Q.Filter(), around="l0.ar:1")["rows"]
    assert [r["i"] for r in a] == [2, 3, 4]
    h = Q.path_query(m, Q.Filter(), seg=["handoff"])
    assert [r["node"] for r in h["rows"]] == ["l0.attn", "l0.small"] and h["totals"]["handoff"] == 80.0
    w = Q.path_query(m, Q.Filter(window=(500, 640)))["rows"]
    assert [r["node"] for r in w] == ["l0.attn", "l0.ar", "l0.small"]
    p = {g["key"]: g for g in Q.path_query(m, Q.Filter(), by="pair")["groups"]}
    assert p["handoff l*.ar -> l*.small"]["handoff"] == 70.0 and p["work l*.gemm"]["launches"] == 2
    with pytest.raises(KeyError):
        Q.path_query(m, Q.Filter(), around="nope")


def test_path_real_slice_sums():
    m = mapjson.load(L10)
    d = Q.path_query(m, Q.Filter(), by="op", top=0)
    assert sum(g["on_span_us"] for g in d["groups"]) == pytest.approx(d["totals"]["on_span_us"], abs=0.01)
    pr = {g["key"]: g for g in Q.path_query(m, Q.Filter(), by="pair", top=0)["groups"]}
    assert "handoff layers.*.ffn.moe.w13 -> layers.*.ffn.moe.w2" in pr
    assert "work l*.wo_a" in Q.render_path(Q.path_query(m, Q.Filter(), by="pair"))


def _late_map():
    m = small_map()
    m["nodes"].append({"name": "l1.late", "kind": "late", "grid": [2, 1, 1], "phases": ["start", "waited", "main", "end"],
                       "ctas": [[0, 9, 300.0, 301.0, None, 330.0], [1, 0, 312.0, 313.0, None, 340.0]]})
    return m


def test_ctas_late_and_slot_holder():
    d = Q.ctas_query(_late_map(), Q.Filter(), launch="l1.late", group_by="none", late=2)
    assert d["ctas"] == 2 and d["groups"][0]["ctas"] == 2
    first = d["late"][0]
    assert first["cta"] == 1 and first["end"] == 40.0 and first["start"] == 12.0
    assert first["slot_holder"] == {"node": "l0.gemm", "cta": 0, "ended_before_us": 2.0}
    assert first["reason"].startswith("started late (SM 0 slot: l0.gemm cta 0")
    g = Q.ctas_query(small_map(), Q.Filter(kernel="big_gemm"), group_by="node", late=0)
    assert [x["group"] for x in g["groups"]] == ["l0.gemm", "l1.gemm"] and g["n_launches"] == 2
    with pytest.raises(ValueError):
        Q.ctas_query(small_map(), Q.Filter(kernel="gemm"), group_by="bogus")


def test_ctas_real_slice():
    m = mapjson.load(L10)
    d = Q.ctas_query(m, Q.Filter(), launch="layers.10.ffn.moe.w13", late=3)
    assert d["ctas"] == 1404 and d["median"]["end"] == pytest.approx(20.096, abs=0.01)
    top = d["late"][0]
    assert top["cta"] == 714 and top["on_path"] and top["end"] == pytest.approx(28.29, abs=0.01)
    assert top["reason"] == "longer release-to-end interval"
    q = Q.ctas_query(m, Q.Filter(), launch="layers.10.ffn.moe.w13", group_by="mod:4", late=0)
    assert [g["ctas"] for g in q["groups"]] == [351, 351, 351, 351]
    assert "x,y,z" in Q.render_ctas(d)


def test_phases_synthetic_and_vs():
    m = small_map()
    d = Q.phase_table(m, Q.Filter())
    r = {(x["group"], x["role"], x["phase"]): x for x in d["rows"]}
    assert r[("big_gemm", "wg0", "main")]["us_med"] == 40.0 and r[("big_gemm", "wg0", "end")]["us_med"] == 260.0
    assert r[("big_gemm", "tma_load", "end")]["us_med"] == 180.0 and r[("big_gemm", "tma_load", "end")]["lane"] == \
        "loader"
    assert r[("attn", "wg0", "pages")]["us_med"] == 80.0 and r[("attn", "wg0", "combine")]["us_med"] == 100.0
    assert r[("attn", "wg0", "combine")]["at_med"] == 200.0
    assert d["ctas_with_warps"] == 2 and d["ctas_all"] == 6
    m2 = copy.deepcopy(m)
    m2["nodes"][1]["warps"]["0"][0][7] = 480.0  # combine mark 20 µs earlier
    c = Q.compare_phases(Q.phase_table(m2, Q.Filter()), d)
    cr = {(x["group"], x["role"], x["phase"]): x for x in c["rows"]}
    assert cr[("attn", "wg0", "combine")]["delta_us_med"] == -20.0 and cr[("big_gemm", "wg0", "main")][
        "delta_us_med"] == 0.0
    assert "vs_med" in Q.render_phases(c)


def test_path_phases_exclude_launch_wide_summary():
    m = small_map()
    n = m["nodes"][0]
    n.pop("warps")
    n["warp_summary"] = {"wg0": {"start": 0, "main": 91, "warps": 16}}
    assert Q.phase_table(m, Q.Filter())["source"]["warp_summary"] == 1
    d = Q.phase_table(m, Q.Filter(on_path=True))
    assert "warp_summary" not in d["source"]
    assert all(r["group"] != "big_gemm" for r in d["rows"])
    assert d["ctas_all"] == sum(len(v["ctas"]) for v in Q.path_by_node(m).values())


def test_phases_real_slice_by_op():
    m = mapjson.load(L10)
    d = Q.phase_table(m, Q.Filter(name="mhc"), by="op")
    ph = {(x["group"], x["phase"]) for x in d["rows"]}
    assert {("mhc.l*.attn", "mix"), ("mhc.l*.ffn", "nrm")} <= ph
    assert all(x["us_med"] is not None and x["us_med"] >= 0 for x in d["rows"])


def test_summary_kernel_filter_keeps_schema():
    m = small_map()
    s = summary.summarize(m, 10)
    assert "filter" not in s  # unchanged without --kernel
    f = summary.summarize(m, 10, kernel="gemm")
    assert [r["kind"] for r in f["by_kind"]] == ["big_gemm"]
    assert all("gemm" in r["segment"] for r in f["top_segments"]) and f["filter"]["kinds"] == 1
    assert list(f)[:len(s)] == list(s)  # same keys, same order; filter added last
    assert "filter: --kernel gemm" in summary.render_text(f)


def test_diff_by_kind_and_kernel():
    a, b = small_map(), small_map()
    b["path"][0]["end"] = 250.0  # l0.gemm work 300 -> 240
    g = {r["key"]: r for r in diff.compare_groups(a, b, "kind")["rows"]}
    assert g["big_gemm"]["delta_us"] == -60.0 and g["attn"]["delta_us"] == 0.0
    o = diff.compare_groups(a, b, "op", kernel="gemm")
    assert [r["key"] for r in o["rows"]] == ["l*.gemm"] and o["rows"][0]["prev_launches"] == 2
    # review MEDIUM 2: the regex matches node names and kinds for every --by, not the group key
    k = diff.compare_groups(a, b, "op", kernel="big_gemm")
    assert [r["key"] for r in k["rows"]] == ["l*.gemm"] and k["rows"][0]["delta_us"] == -60.0
    assert [r["key"] for r in diff.compare_groups(a, b, "layer", kernel="attn")["rows"]] == [0]
    n = diff.compare_groups(a, b, "node", kernel="^l1")
    assert [r["key"] for r in n["rows"]] == ["l1.gemm"]
    d = diff.compare(a, b, kernel="attn")
    assert {r["segment"] for r in d["segments"]} == {"work l0.attn", "handoff l0.gemm -> l0.attn",
                                                     "producer-working l0.gemm -> l0.attn"}


def test_cli_query_commands(tmp_path, capsys):
    p = str(tmp_path / "m.json.gz")
    mapjson.save(_late_map(), p)
    q = str(tmp_path / "q.json.gz")
    mapjson.save(small_map(), q)
    for argv, schema in ((["launches", p, "--by", "op"], "ctamap.launches/1"),
                         (["launches", p, "--during", "l0.gemm"], "ctamap.launches/1"),
                         (["path", p, "--around", "l0.ar:2"], "ctamap.path/1"),
                         (["path", p, "--by", "pair", "--seg", "handoff"], "ctamap.path/1"),
                         (["ctas", p, "--launch", "l1.late"], "ctamap.ctas/1"),
                         (["phases", p, "--kernel", "gemm|attn", "--vs", q], "ctamap.phases/1")):
        assert main(argv) == 0
        txt = capsys.readouterr().out
        assert txt.startswith(f"schema: {schema}") and "µs" in txt
        assert main(argv + ["--json"]) == 0
        assert json.loads(capsys.readouterr().out)["schema"] == schema
    assert main(["summary", p, "--kernel", "gemm", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["filter"]["kernel"] == "gemm"
    assert main(["diff", q, p, "--by", "kind", "--json", str(tmp_path / "d.json")]) == 0
    assert "by kind" in capsys.readouterr().out
    assert json.load(open(tmp_path / "d.json"))["groups"]["by"] == "kind"
    with pytest.raises(SystemExit, match="ctas: give --launch"):
        main(["ctas", p])
    with pytest.raises(SystemExit, match="no node named nope"):
        main(["launches", p, "--during", "nope"])


def test_counter_queries_keep_partial_bin_evidence():
    m = small_map()
    m["counters"] = {"labels": ["dram_write_pct", "fma_pct"], "interval_ns": 30000,
                     "samples": [[0, 30, 60, 20], [30, 60, 80, 40]]}
    phases = Q.phase_table(m, Q.Filter(), counters=True)
    row = next(r for r in phases["rows"] if r["role"] == "wg0" and r["phase"] == "main")
    assert row["counters"]["fma_pct"]["coverage_pct"] == 100
    assert row["intervals_without_full_sample"] == 1 and row["subsample_intervals"] == 0
    assert "dram_wr" in Q.render_phases(phases)
    m["counters"].update(interval_ns=2_000_000, samples=[[0, 2000, 10, 20]])
    launches = Q.launches(m, Q.Filter(), by="kind", counters=True)
    rows = Q.launches(m, Q.Filter(), counters=True)["rows"]
    assert rows and all(r["intervals_without_full_sample"] == 1 for r in rows)
    assert sum(g["intervals_without_full_sample"] for g in launches["groups"]) == len(rows)
    assert "~*" in Q.render_launches(launches)
    assert "10/0/-" in Q.render_launches(launches)


def test_device_counts_have_their_own_cta_population():
    m = small_map()
    node = m["nodes"][0]
    node["warp_iterations"] = {"0": {"0": 0, "4": 3}, "1": {"0": 7}}
    all_rows = Q.phase_table(m, Q.Filter(), launch=node["name"])
    assert all_rows["ctas_with_warps"] == 1
    assert all_rows["device_iterations"][0]["warps_by_count"] == {"0": 1, "3": 1, "7": 1}
    assert "7×: 1" in Q.render_phases(all_rows)
    path = Q.phase_table(m, Q.Filter(on_path=True))
    assert path["device_iterations"][0]["warps_by_count"] == {"0": 1, "3": 1}


def test_role_medians_are_not_path_samples_and_allow_dotted_names():
    m = small_map()
    node = m["nodes"][0]
    node.pop("warps")
    node["warp_summary"] = {"group": {"start": 0, "copy.ready": 1, "work.acc_us": 2, "work.count": 3}}
    result = Q.phase_table(m, Q.Filter(), launch=node["name"])
    assert [r["phase"] for r in result["rows"]] == ["copy.ready"]
    assert not Q.phase_table(m, Q.Filter(on_path=True, name="l0.gemm"))["rows"]


def test_phase_comparison_retains_counts_when_instrumentation_changes():
    m = small_map()
    node = m["nodes"][0]
    node["warp_iterations"] = {"0": {"0": 0, "1": 9}}
    node["acc"] = {"0": [[0, "loop", 10, 0]]}
    old = Q.phase_table(m, Q.Filter())
    del node["warp_iterations"]
    node["acc"]["0"][0][3] = 3
    cur = Q.phase_table(m, Q.Filter())
    comparison = Q.compare_phases(cur, old)
    assert comparison["vs"]["device_iterations"] == old["device_iterations"]
    row = next(r for r in comparison["rows"] if "count_med" in r)
    assert row["prev_count_med"] == 0 and row["count_med"] == 3
    assert row["prev_count_source"] == row["count_source"] == "acc_mod_32768"
    text = Q.render_phases(comparison)
    assert "device iterations: not recorded" in text and "vs device iterations → warps" in text
    assert "modulo 32768" in text and "3.0 vs 0.0" in text


def test_counter_text_keeps_clock_and_compute_evidence():
    m = small_map()
    m["counters"] = {"labels": ["sm_active_pct", "fmalite_pct"], "interval_ns": 2000,
                     "samples": [[0, 2, 99, 42], [2, 4, 98, None]],
                     "meta": {"pass": "same", "alignment": {"stamp_clock":
                              {"consistent": True, "error_bound_ns": 400}}}}
    for text in (Q.render_phases(Q.phase_table(m, Q.Filter(), counters=True)),
                 Q.render_launches(Q.launches(m, Q.Filter(), counters=True))):
        assert "fmalite" in text and "sm_act" in text and "not compute throughput" in text
        assert "±400 ns" in text and "PM sampling latency" in text
        assert "42/0" in text
    result = summary.summarize(m)
    assert result["counters"]["full_bin_pct"]["fmalite_pct"] == 0
    assert result["counters"]["full_bin_mean"]["fmalite_pct"] is None
    assert "time in full bins" in summary.render_text(result)


def test_phase_cli_compares_counter_sources_and_keeps_previous_only_rows(tmp_path, capsys):
    from ctamap import counters, mapjson
    from ctamap.cli import main

    old, new = tmp_path / "old.json", tmp_path / "new.json"
    m = small_map()
    tensor = dict(counters.STRIPS)["tensor_pct"]
    m["counters"] = {"labels": ["tensor_pct"], "metrics": [tensor[0]], "interval_ns": 2000,
                     "samples": [[12, 14, 77]]}
    mapjson.save(m, str(old))
    m["counters"]["metrics"] = [tensor[1]]
    del m["nodes"][0]["warps"]
    mapjson.save(m, str(new))
    args = ["phases", str(new), "--vs", str(old), "--counters"]
    assert main(args + ["--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["vs"]["different_metrics"] == ["tensor_pct"]
    row = next(r for r in result["rows"] if r["group"] == "big_gemm" and r["phase"] == "main")
    assert row["samples"] == 0 and row["prev_pm"]["counters"]["tensor_pct"]["full_bin_mean"] == 77
    assert main(args) == 0
    text = capsys.readouterr().out
    assert "different metrics for same label: tensor_pct" in text and "vs counters:" in text


def test_phase_comparison_distinguishes_missing_zero_and_subpercent():
    m = small_map()
    m["counters"] = {"labels": ["tensor_pct", "dram_read_pct", "dram_write_pct"],
                     "samples": [[12, 14, .3, 0, None]]}
    old = Q.phase_table(m, Q.Filter(), counters=True)
    m["counters"]["samples"] = [[9, 11, 0, None, None]]
    comparison = Q.compare_phases(Q.phase_table(m, Q.Filter(), counters=True), old)
    lines = Q.render_phases(comparison).splitlines()
    i = next(i for i, line in enumerate(lines) if "big_gemm" in line and "compute main" in line)
    assert "0/1" in lines[i] and "0/0/-" in lines[i]
    assert lines[i+1].split()[-5:] == ["1/1", "0/5/0×1", "-", "<1/5/<1×1", "?"]


def test_pm_comparison_keeps_zero_margin_distinct_from_unknown():
    m = small_map()
    m["counters"] = {"labels": ["tensor_pct"], "metrics": ["tensor"], "samples": [[12, 14, 0]],
                     "interval_ns": 2000, "meta": {"scope": "sm", "pass": "separate"}}
    old = Q.phase_table(m, Q.Filter(), counters=True)
    m["counters"].update(interval_ns=4000, meta={"scope": "device", "pass": "same",
                         "alignment": {"verified": False, "stamp_clock": {"consistent": True, "error_bound_ns": 0}}})
    current = Q.phase_table(m, Q.Filter(), counters=True)
    comparison = Q.compare_phases(current, old)
    diff = comparison["vs"]["counter_differences"]
    assert diff["sample_margin_ns"] == {"current": 0, "previous": None}
    assert diff["alignment_verified"] == {"current": False, "previous": None}
    assert diff["interval_ns"] == {"current": 4000, "previous": 2000}
    text = Q.render_phases(comparison)
    assert "PM scope: device vs sm" in text and "PM pass: same vs separate" in text
    assert "PM sample_margin_ns: 0 vs unknown" in text
    assert not Q.compare_phases(current, current)["vs"]["counter_differences"]


def test_grouped_timing_counts_are_filtered_before_top_and_not_zero_overhead():
    from ctamap import perturb

    m = small_map()
    m["perturbation"] = perturb.compare(
        {"l0.gemm": [1000], "l1.gemm": [2000]}, {"l0.gemm": [1100]},
        codegen={"l1.gemm": {"occupancy_changed": True}})
    grouped = Q.launches(m, Q.Filter(), by="kind", top=1)
    g, = grouped["groups"]
    assert g["key"] == "big_gemm" and (g["timed_launches"], g["flagged_launches"]) == (1, 2)
    assert "timed flags" in Q.render_launches(grouped)
    filtered = Q.launches(m, Q.Filter(layers="1"), by="layer")
    assert filtered["totals"]["timed_launches"] == 0 and filtered["totals"]["flagged_launches"] == 1
    m["perturbation"] = {"kernel_comparisons": {"l0.attn": {"PM": perturb.paired_steps({0: [1]}, {0: [2]})}}}
    grouped = Q.launches(m, Q.Filter(), by="kind", top=1)
    assert grouped["totals"]["timed_launches"] == 1 and grouped["groups"][0]["timed_launches"] == 0


def test_missing_cta_release_is_not_zero_wait_or_full_work():
    m = _late_map()
    for n in (1, 2):
        m["nodes"][-1]["ctas"][-n][3] = None
        d = Q.ctas_query(m, Q.Filter(), launch="l1.late")
        assert d["late"][0]["work"] is d["late"][0]["wait"] is None
        assert d["groups"][0]["work"]["n"] == 2 - n
        assert d["median"]["work"] == (29 if n == 1 else None)
        assert "Missing release" in Q.render_ctas(d)
        assert len(Q.ctas_query(m, Q.Filter(), launch="l1.late", late_by="wait")["late"]) == 2 - n


@pytest.mark.parametrize("cupti", [False, True])
def test_launch_without_release_keeps_duration_only(cupti):
    from ctamap import overlay

    m = small_map()
    node = m["nodes"][0]
    node.pop("warps", None)
    if cupti:
        node["source"] = "cupti"
        node["ctas"] = [[-1, -1, 0., 0., None, 310.]]
    else:
        for c in node["ctas"]:
            c[3] = None
    d = Q.launches(m, Q.Filter())
    row = d["rows"][0]
    assert row["us"] == 310 and row["cta_work_n"] == 0
    assert row["cta_work_med_us"] is row["released_us"] is row["waited_first"] is None
    assert node["name"] in Q.render_launches(d)
    detail = overlay.launch_detail(m, node["name"])
    if cupti:
        assert not detail["jobs"] and row["tail_us"] is None
        del node["grid"]
        detail = overlay.launch_detail(m, node["name"])
        assert detail["ctas"] is None and "grid unknown" in overlay.render_launch(detail)
        assert Q.launches(m, Q.Filter())["rows"][0]["ctas"] is None
        return
    job = detail["jobs"][0]
    assert job["first_waited"] is None
    assert not any(r["phase"] == "work" for r in job["cta_spans"])


@pytest.mark.parametrize("ref_sm, other_sm, expected", [
    (2, 2, (1, 1, 1)), (1, 2, (1, 0, 1)), (None, 2, (1, None, 1)),
    (2, -1, (1, None, None)), (2, None, (None, None, None)), (None, None, (None, None, None)),
])
def test_during_distinguishes_launch_overlap_from_shared_residency(ref_sm, other_sm, expected):
    m = small_map()
    a, b = m["nodes"][:2]
    m["nodes"] = [a, b]
    for n, sm, start in [(a, ref_sm, 5), (b, other_sm, 2)]:
        n["ctas"] = ([[0, sm, start, start, None, start + 10]] if sm is not None
                     else [[-1, -1, start, start, None, start + 10]])
        if sm is None:
            n["source"] = "cupti"
    d = Q.launches(m, Q.Filter(), during=a["name"])
    row, = d["rows"]
    o = row["overlap"]
    assert o["overlap_us"] == 7
    assert (o["live_at_start"], o["shared_sms"], o["sms"]) == expected
    assert "7.00" in Q.render_launches(d)


@pytest.mark.parametrize("unknown", [None, -1])
def test_partial_sm_evidence_keeps_ctas_but_does_not_invent_an_sm(unknown):
    m = _late_map()
    node = next(n for n in m["nodes"] if n["name"] == "l1.late")
    node["ctas"][1][1] = unknown
    d = Q.ctas_query(m, Q.Filter(), launch="l1.late", group_by="none")
    assert d["ctas"] == 2 and not d["ctas_per_sm"]
    assert d["groups"][0]["sms"] is None
    assert d["late"][0]["sm"] is None and d["late"][0]["slot_holder"] is None
    assert "SM unknown" in Q.render_ctas(d)

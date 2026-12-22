"""Communication waits from marks outside poll loops (ctamap.comm): clock fit from sent / received alone, the wait split
into skew (a late rank) and handoff (transit + poll), the path split, and the clock-free checks."""
import numpy as np
import pytest

from ctamap import comm as CC

R = 8
LAT = 1500.0
POLL = 300.0


def synth(n=1500, late_rank=None, late_ns=0.0, jitter=250.0, seed=3, k=None, lat=LAT, poll=POLL, wait_gap=0.0,
          every=2):
    """Per event: every rank sends at t + jitter (+ late_ns on late_rank); a receiver completes when the last other
    rank's data has landed (transit lat, then the next poll pass: uniform [0, poll)), or one poll after its own wait
    when it was the last. Raw clocks: reference + k[r]. Returns (cols, origins, truth)."""
    rng = np.random.default_rng(seed)
    k = k if k is not None else {r: float(rng.integers(-5 * 10 ** 10, 5 * 10 ** 10)) for r in range(R)}
    k[0] = 0.0
    t = np.cumsum(rng.uniform(5000, 9000, n))
    S = t[:, None] + rng.normal(0, jitter, (n, R))
    if late_rank is not None:  # late in every `every`-th call (as an injected delay in front of every other op)
        S[::every, late_rank] += late_ns
    Wt = S + wait_gap
    G = np.empty_like(S)
    for b in range(R):
        others = np.delete(S, b, axis=1).max(axis=1)
        G[:, b] = np.maximum(others + lat, Wt[:, b]) + rng.uniform(0, poll, n)
    E = G + 200.0
    cols, origins = {}, {}
    for r in range(R):
        raw_s, raw_g, raw_w, raw_e = S[:, r] + k[r], G[:, r] + k[r], Wt[:, r] + k[r], E[:, r] + k[r]
        o = int(np.floor(raw_s.min()))
        origins[r] = o
        keys = np.arange(n) * 3 + 1
        cols[r] = (keys, raw_s - o, None if wait_gap == 0 else raw_w - o, raw_g - o, raw_e - o)
    return cols, origins, {"k": k, "S": S, "G": G}


def test_fit_recovers_offsets_and_latency():
    cols, origins, tr = synth()
    ev = CC.events("ar0", cols, origins)
    f = CC.fit_last_sender([ev])
    assert f["latency_ns"] == pytest.approx(LAT + POLL / 2, abs=40)
    for r in range(R):
        assert f["offset_ns"][str(r)] == pytest.approx(-tr["k"][r], abs=60)
    assert f["residual_mad_ns"] < POLL and f["recv_before_send"] == 0
    assert f["last_rank_agree"] > 0.8 and f["flips"][-1] == 0


def test_split_charges_a_late_rank_as_skew():
    cols, origins, tr = synth(late_rank=5, late_ns=2000.0)
    ev = CC.events("ar0", cols, origins)
    f = CC.fit_last_sender([ev])
    for r in range(R):
        assert f["offset_ns"][str(r)] == pytest.approx(-tr["k"][r], abs=80)
    even = CC.Events("ar0", ev.ranks, ev.keys[::2], ev.S[::2], ev.W[::2], ev.G[::2], ev.E[::2])  # the delayed calls
    nf = CC.node_facts(even, f["offset_ns"], f["latency_ns"])
    assert nf["late_rank"] == 5 and nf["late_us"] == pytest.approx(2.0, abs=0.15)
    assert nf["last_sender_counts"]["5"] > 0.95 * nf["events"]
    for r in range(R):
        pr = nf["per_rank"][str(r)]
        if r == 5:
            assert pr["skew_us"] == pytest.approx(0.0, abs=0.05)  # the late rank waits for nobody
            assert pr["wait_us"] < LAT / 1000.0
        else:
            assert pr["skew_us"] == pytest.approx(2.0, abs=0.3)
            assert pr["handoff_us"] == pytest.approx((LAT + POLL / 2) / 1000.0, abs=0.15)
    assert nf["floor"]["transit_poll_us"] == pytest.approx((LAT + POLL / 2) / 1000.0, abs=0.05)


def test_no_delay_is_mostly_handoff():
    cols, origins, _ = synth(jitter=100.0)
    ev = CC.events("ar0", cols, origins)
    f = CC.fit_last_sender([ev])
    nf = CC.node_facts(ev, f["offset_ns"], f["latency_ns"])
    for r in range(R):
        pr = nf["per_rank"][str(r)]
        assert pr["handoff_us"] > 4 * (pr["skew_us"] or 0.0)
    assert nf["late_us"] < 0.2


def test_wait_mark_and_missing_keys():
    cols, origins, _ = synth(wait_gap=50.0)
    keys, s, w, g, e = cols[3]
    cols[3] = (keys[5:], s[5:], w[5:], g[5:], e[5:])  # rank 3 lacks the first five events
    ev = CC.events("ar0", cols, origins)
    assert len(ev) == 1500 - 5
    f = CC.fit_last_sender([ev])
    assert f["latency_ns"] == pytest.approx(LAT + POLL / 2 - 50.0, abs=60)


def test_split_half_and_compare():
    cols, origins, _ = synth(n=3000)
    ev = CC.events("ar0", cols, origins)
    sh = CC.split_half([ev])
    assert sh["max_ns"] < 60
    assert CC.compare_offsets({"0": 0.0, "1": 10.0}, {"0": 0.0, "1": 4.0})["max_ns"] == 6.0


def test_empty_and_two_ranks():
    assert CC.fit_last_sender([])["latency_ns"] is None
    rng = np.random.default_rng(1)
    n = 400
    S = rng.uniform(0, 1e6, n)
    cols = {0: (np.arange(n), S, None, S + 900 + 1000.0, None), 1: (np.arange(n), S + 50, None, S + 900 + 950, None)}
    f = CC.fit_last_sender([CC.events("x", cols, {0: 0, 1: 1000})])
    assert f["latency_ns"] is not None


def test_always_last_needs_a_prior():
    cols, origins, tr = synth(late_rank=5, late_ns=2000.0, every=1)
    ev = CC.events("ar0", cols, origins)
    f = CC.fit_last_sender([ev])
    assert f["latency_ns"] is None and f["why"] == "underdetermined"
    f = CC.fit_last_sender([ev], latency_prior_ns=LAT + POLL / 2)
    assert f["latency_from_prior"] is True
    for r in range(R):
        assert f["offset_ns"][str(r)] == pytest.approx(-tr["k"][r], abs=80)


def test_invalid_receive_keeps_unsplit_work_unknown():
    from ctamap import commq
    work = dict(kind="work", node="ar", cta=0, start=1., end=2.)
    doc = {"nodes": [{"name": "ar"}], "path": [work.copy()],
           "skew": [{"node": "ar", "skew_us": 0., "handoff_us": 1.}]}
    assert CC.split_path(doc, "ar", {0: dict(end_minus_received=-10.)}) == 0
    assert doc["path"] == [work]
    result = commq.comm_query(doc)
    assert result["totals"]["send"] is None
    assert result["path_coverage"]["excluded"] == {"ar": "unsplit"}
    assert "unknown" in commq.render(result)


def test_cta_split_and_path_split():
    cols, origins, _ = synth(n=200, late_rank=2, late_ns=1500.0, every=1)
    ev = CC.events("ar0", cols, origins)
    f = CC.fit_last_sender([ev], latency_prior_ns=LAT + POLL / 2)
    rows = CC.cta_split(ev, f["offset_ns"], 0, lambda keys: np.asarray(keys) // 3)
    c = sorted(rows)[0]
    r = rows[c]
    assert r["late_rank"] == 2 and r["end_minus_received"] == pytest.approx(200.0, abs=1)
    end = 100.0
    doc = {"nodes": [{"name": "ar0", "kind": "cu_ar"}, {"name": "mm", "kind": "gemm"}],
           "path": [{"kind": "work", "node": "mm", "cta": 0, "start": 80.0, "end": 90.0},
                    {"kind": "handoff", "node": "ar0", "cta": c, "start": 90.0, "end": 91.0},
                    {"kind": "work", "node": "ar0", "cta": c, "start": 91.0, "end": end}]}
    assert CC.split_path(doc, "ar0", rows) == 1
    CC.retotal(doc)
    kinds = [s["kind"] for s in doc["path"]]
    assert kinds[:2] == ["work", "handoff"] and "skew" in kinds and kinds[-1] == "work"
    sk = next(s for s in doc["path"] if s["kind"] == "skew")
    assert sk["producer_rank"] == 2 and sk["end"] - sk["start"] == pytest.approx(r["skew"] / 1000.0, abs=0.002)
    tr = next(s for s in doc["path"] if s.get("transit"))
    assert tr["end"] == pytest.approx(end - 0.2, abs=0.002)
    assert sum(doc["totals_us"].values()) == pytest.approx(20.0, abs=0.01)
    assert doc["by_kind_us"]["cu_ar"]["skew"] > 0


def test_poll_loop_stamps_bias_the_old_fit():
    """A receive stamp that serialises the poll (per-peer stamps in peer order, each ~delta) shifts later peers'
    arrivals: the per-pair latencies rise with the peer index, which the last-sender fit (one mark after the loop)
    does not see."""
    cols, origins, tr = synth(n=2000)
    ev = CC.events("ar0", cols, origins)
    f = CC.fit_last_sender([ev])
    for r in range(R):
        assert abs(f["offset_ns"][str(r)] + tr["k"][r]) < 60


def test_build_maps_comm_marks_split_the_path():
    """Three GPUs, mm0 -> ar0 -> mm1 -> ar1; ar0 waits for GPU 2 (late by 2 µs), ar1 for GPU 1 (late by 1 µs): the
    clocks come from sent / received alone and every map's all-reduce work splits into work / skew / handoff."""
    import synth
    from ctamap.build import build_maps
    from ctamap.graph import Graph
    from ctamap.record import Layout, Slot

    lay = Layout((Slot("mm0", "mm", (4,), 2), Slot("ar0", "ar", (4,), 2, ("sent", "received")),
                  Slot("mm1", "mm", (4,), 2), Slot("ar1", "ar", (4,), 2, ("sent", "received"))))
    k = {0: 0, 1: 3_000_000, 2: 7_000_000}
    # Integer ns: adding a float to the synthetic epoch quantizes stamps to 256 ns.
    late = {"ar0": {2: 2000}, "ar1": {1: 1000}}
    L = 1200
    t0 = {r: 1000 + 37 * r for r in k}
    ctas = {r: {} for r in k}
    ends = {r: t0[r] for r in k}
    for j, sl in enumerate(lay.slots):
        if sl.name.startswith("mm"):
            for r in k:
                for c in range(4):
                    st, en = ends[r] + 100, ends[r] + 3000 + 50 * c + 20 * r
                    ctas[r][(j, c)] = dict(sm=c, warps={w: dict(start=k[r] + st, waited=k[r] + st, end=k[r] + en)
                                                        for w in range(2)})
                ends[r] = max(ends[r] + 3000 + 50 * 3 + 20 * r, 0)
            continue
        sent = {r: {(c, w): ends[r] + 300 + 10 * c + 3 * w + late[sl.name].get(r, 0) for c in range(4)
                    for w in range(2)} for r in k}
        new_end = {}
        for r in k:
            e_max = 0
            for c in range(4):
                ws = {}
                for w in range(2):
                    other = max(sent[a][(c, w)] for a in k if a != r)
                    recv = max(other + L + 50 * ((c + w + r) % 3), sent[r][(c, w)] + 80)
                    ws[w] = dict(start=k[r] + ends[r] - 500, waited=k[r] + ends[r], end=k[r] + recv + 150,
                                 phases={4: k[r] + sent[r][(c, w)], 5: k[r] + recv})
                    e_max = max(e_max, recv + 150)
                ctas[r][(j, c)] = dict(sm=4 + c, warps=ws)
            new_end[r] = e_max
        ends = new_end
    per_rank = {r: (lay, synth.ctamap1(lay, ctas[r])) for r in k}
    maps = build_maps(per_rank, Graph.chain(["mm0", "ar0", "mm1", "ar1"]))
    m0 = maps[0]
    assert m0["clock"]["latency_ns"] == pytest.approx(L + 50, abs=80)
    assert m0["clock"]["offset_ns"]["2"] == pytest.approx(-k[2], abs=100)
    kinds = [(s["kind"], s["node"]) for s in m0["path"]]
    assert ("skew", "ar1") in kinds and ("skew", "ar0") in kinds
    sk = {s["node"]: s for s in m0["path"] if s["kind"] == "skew"}
    assert sk["ar1"]["producer_rank"] == 1 and sk["ar1"]["end"] - sk["ar1"]["start"] == pytest.approx(1.0, abs=0.25)
    assert sk["ar0"]["producer_rank"] == 2 and sk["ar0"]["end"] - sk["ar0"]["start"] == pytest.approx(2.0, abs=0.25)
    tr = [s for s in m0["path"] if s.get("transit")]
    assert tr and all(s["end"] - s["start"] == pytest.approx((L + 50) / 1000, abs=0.2) for s in tr)
    assert m0["totals_us"]["skew"] == pytest.approx(3.0, abs=0.4)
    assert sum(v for kk, v in m0["totals_us"].items() if kk != "wait_producer") == pytest.approx(m0["span_us"], abs=0.01)
    late_ = {x["node"]: x for x in m0["skew"]}
    assert late_["ar0"]["late_rank"] == 2 and late_["ar1"]["late_rank"] == 1
    # GPU 2 waits for nobody at ar0: no skew there on its own map
    m2 = maps[2]
    assert not any(s["kind"] == "skew" and s["node"] == "ar0" for s in m2["path"])
    from ctamap.mapjson import validate
    assert validate(m0) == []
    from ctamap import commq
    q = commq.comm_query(m0)
    assert q["totals"]["launches_on_path"] == 2 and q["totals"]["skew"] == pytest.approx(3.0, abs=0.4)
    assert q["totals"]["late_rank_counts_on_path"] == {"1": 1, "2": 1}
    r1 = next(r for r in q["rows"] if r["name"] == "ar1")
    assert r1["late"] == 1 and r1["transit"] == pytest.approx((L + 50) / 1000, abs=0.2) and r1["send"] > 0
    from ctamap.view import view_model
    vm = view_model(m0)
    assert vm["comm_coverage"] == q["path_coverage"]
    from ctamap import query
    path = query.path_query(m0, query.Filter(), top=0)
    for row in path["rows"]:
        displayed = vm["path"][row["i"]]
        assert displayed.get("phase_label") == row.get("phase_label")
        assert displayed.get("producer_rank") == row.get("producer_rank")
    text = query.render_path(path)
    assert "transit + poll (last sender: rank 1)" in text and "after receive" in text
    assert f"+ skew {path['totals']['skew']}" in text
    grouped = query.render_path(query.path_query(m0, query.Filter(), by="kind"))
    assert any("skew" in line and "segs" in line for line in grouped.splitlines())
    detail = next(n for n in vm["nodes"] if n["name"] == "ar1")
    assert detail["comm_split"] == {k: r1[k] for k in ("send", "skew", "transit", "after", "handoff_in")}
    assert r1["floor_transit_poll_us"] == pytest.approx((L + 50) / 1000, abs=0.1)
    txt = commq.render(q)
    assert "skew" in txt and "transit+poll estimate" in txt
    g = commq.comm_query(m0, by="late")
    assert {x["key"] for x in g["groups"]} == {"1", "2"}
    from ctamap import summary
    st = summary.render_text(summary.summarize(m0))
    assert "skew 3." in st or "skew 2." in st
    assert "transit + poll after the last peer sent" in st
    report = summary.summarize(m0)["communication"]
    totals = report["path_us"]
    for group in report["boundaries_us"]:
        assert 0 <= group["no_compute"] <= group["boundary"] + .001
        assert group["producer_cta_tail_median"] == pytest.approx(.075, abs=.002)
        assert group["consumer_resident_before_completion"] == 0
    assert report["boundary_cost_us"] == pytest.approx(totals["send"] + totals["after"] + totals["handoff_in"] + report["handoff_out_us"], abs=.002)
    assert "not a guaranteed speedup" in report["interpretation"]
    assert "different population" in report["aggregation"]["row_med_us"]


def test_legacy_lean_headers_parse():
    """The legacy engine's comm records (stamp2) whose header has no %globaltimer at P1 (G1_FROM_CLOCK) or only one
    anchor (CLK_ANCHORED): placed from %clock64 with the clock fitted on the other CTAs."""
    from ctamap.record import CLK_ANCHORED, G1_FROM_CLOCK, STAMP2_MAGIC, Layout, Slot, parse

    lay = Layout((Slot("mm", grid=(1,), warps=0, fmt="cta1"),
                  Slot("ar", grid=(2,), warps=2, phases=("sent", "received"), fmt="stamp2")), 1)
    raw = [0] * lay.words
    G, Cc, ghz = 1_700_000_000_000_000_000, 10 ** 12, 2.0
    raw[0:16] = [G, G + 1000, 0, G + 50_000, Cc, Cc + 2000, 0, Cc + 100_000, 3, 0, 0, 0, 0, 0, 0, 0]
    tc = lambda t: Cc + int(t * ghz)  # noqa: E731
    o = lay.offsets[1]
    R = lay.slots[1].rec_words
    ga = 60_000
    raw[o:o + 16] = [G + ga, G + ga, 0, G + ga, tc(55_000), tc(56_000), 0, tc(64_000), 5, 0, 2, 7, STAMP2_MAGIC,
                     CLK_ANCHORED, tc(ga), 0]
    raw[o + 16 + 1 + 4] = tc(ga)
    raw[o + 16 + 1 + 5] = tc(ga + 2500)
    b = o + R
    raw[b:b + 16] = [G + 54_000, G + 54_000, 0, G + 63_000, tc(54_000), tc(56_500), 0, tc(63_000), 6, 1, 2, 7,
                     STAMP2_MAGIC, G1_FROM_CLOCK, 0, 0]
    st = parse(raw, lay)
    a0, a1 = st.ctas[1]
    assert (a0.s, a0.w, a0.e) == pytest.approx((55_000, 56_000, 64_000), abs=2)
    assert a0.warps[0].t[4] == pytest.approx(ga, abs=2) and a0.warps[0].t[5] == pytest.approx(ga + 2500, abs=2)
    assert a1.w == pytest.approx(56_500, abs=2) and a1.e == pytest.approx(63_000, abs=2)


def test_build_engine_dump(tmp_path):
    """An engine's stamp dump (stamp2 records, its own layout JSON, .npy words) of two GPUs -> ctamap maps with the
    comm split (``ctamap build --engine-dump``)."""
    import json as _json

    import numpy as np

    from ctamap.cli import build_engine_dump
    from ctamap.record import STAMP2_MAGIC

    G, Cc, ghz = 1_700_000_000_000_000_000, 10 ** 12, 2.0
    ph = ("start", "waited", "main", "end", "sent", "received")
    k = {0: 0, 1: 4_000_000}
    L = 1500.0
    names = ["mm0", "ar0", "mm1", "ar1"]
    late = {"ar0": {1: 2000.0}, "ar1": {0: 1000.0}}
    for r in (0, 1):
        recs, nodes = [], []
        t = 1000.0
        sends = {}
        for nm in names:
            if nm.startswith("mm"):
                st, en = t + 100, t + 3000
                rec = [G + k[r] + int(st), G + k[r] + int(st), 0, G + k[r] + int(en), Cc + int(st * ghz),
                       Cc + int(st * ghz), 0, Cc + int(en * ghz), 1, 0, 0, 0, 0, 0, 0, 0]
                recs.append(rec)
                nodes.append((nm, 16, (), 0))
                t = en
            else:
                ww = 1 + len(ph)
                rec = [0] * (16 + 1 * ww)
                s_me = t + 300 + late[nm].get(r, 0.0)
                s_other = t + 300 + late[nm].get(1 - r, 0.0)
                recv = max(s_other + L, s_me + 50)
                en = recv + 200
                rec[:16] = [G + k[r] + int(t), G + k[r] + int(t + 10), 0, G + k[r] + int(en), Cc + int(t * ghz),
                            Cc + int((t + 10) * ghz), 0, Cc + int(en * ghz), 2, 0, 1, ww, STAMP2_MAGIC, 0, 0, 0]
                w = rec[16:]
                w[1 + 4] = Cc + int(s_me * ghz)
                w[1 + 5] = Cc + int(recv * ghz)
                w[1] = Cc + int(t * ghz)
                rec[16:] = w
                recs.append(rec)
                nodes.append((nm, 16 + ww, ph, 1))
                t = max(en, s_other + L + 200)
        words = np.concatenate([np.asarray(x, dtype=np.int64) for x in recs])
        lay = {"nodes": names, "offsets": [0, 1, 2, 3], "ctas": [1, 1, 1, 1], "grids": [[1, 1, 1]] * 4,
               "rec_words": [n[1] for n in nodes], "phases": [list(n[2]) for n in nodes], "roles": [[]] * 4,
               "warps": [n[3] for n in nodes], "align_words": 1}
        (tmp_path / f"s_rank{r}_spec1.layout.json").write_text(_json.dumps(lay))
        np.save(tmp_path / f"s_rank{r}_spec1.npy", words)
    (tmp_path / "spec1.graph.json").write_text(_json.dumps({"nodes": names, "kernels": ["mm__a", "cu_ar_lam__x",
                                                                                         "mm__a", "cu_ar_lam__x"],
                                                            "edges": [[0, 1], [1, 2], [2, 3]]}))
    res = build_engine_dump(str(tmp_path), "spec1", str(tmp_path / "maps"))
    assert set(res["ranks"]) == {0, 1}
    from ctamap import mapjson
    m0 = mapjson.load(res["ranks"][0]["map"])
    assert m0["nodes"][1]["kind"] == "cu_ar_lam"
    assert any(s["kind"] == "skew" and s["node"] == "ar0" for s in m0["path"])


def test_audit_prefill_empty_comm_envelope_is_unknown_not_zero():
    from common import small_map
    from ctamap import commq, summary
    m = small_map()
    m['skew'] = []
    m['comm'] = {'model': 'received = last sent + latency',
                 'clock': {'latency_ns': None, 'pairs': None, 'events': None}, 'split_segments': 0}
    m['path'] = [s for s in m['path'] if s['kind'] != 'skew' and not s.get('transit')]
    assert commq.comm_query(m)['has_comm_marks'] is False
    from ctamap import query
    d = query.path_query(m, query.Filter(), by="pair", seg=["skew"])
    assert "unknown" in d["note"] and not d["groups"]
    evidence = summary.summarize(m)['communication']
    assert 'unknown' in evidence['interpretation']
    assert 'boundary_cost_us' not in evidence


def test_unmeasured_comm_json_and_text_never_report_zero_cost():
    from common import small_map
    from ctamap.commq import comm_query, render
    m = small_map()
    m['comm'] = {'clock': None}
    result = comm_query(m)
    assert not result['has_comm_marks']
    assert all(value is None for value in result['totals'].values())
    text = render(result)
    assert 'unknown' in text and 'totals:' not in text


def test_audit_path_counts_only_complete_observed_splits():
    import gzip
    import json
    from pathlib import Path
    from ctamap.summary import summarize, render_text
    # Real old-build audit path, re-split with the current comm module. Its poll-loop
    # transit is biased: this is a cost-accounting regression, not a transport floor.
    with gzip.open(Path(__file__).parent/'data/audit_comm_path.json.gz') as f:
        m = json.load(f)
    result = summarize(m)
    c = result['communication']
    from collections import Counter
    coverage = c['path_coverage']
    from ctamap import query, view
    vm = view.view_model(m)
    # This archive retained the path, but has no launch intervals or CTA records.
    missing = next(n for n in vm["nodes"] if not n["n"] and n["comm_split"])
    assert missing["s"] is missing["e"] is None
    assert "no CTA records" in missing["nt"] and missing["source"] != "cupti"
    rows = query.path_rows(m, query.Filter())
    for row in rows:
        seg = vm['path'][row['i']]
        reason = coverage['excluded'].get(row['node'])
        assert seg.get('comm_excluded') == row.get('comm_excluded') == reason
        if reason:
            assert 'unknown: ' + reason in seg['phase_label'] == row['phase_label']
    grouped = query.path_query(m, query.Filter(), by="node", top=0)
    assert grouped["map_comm_coverage"] == coverage
    assert grouped["totals"]["inverted_segments"] == vm["inverted_segments"] == 16
    assert grouped["totals"]["inverted_us"] == pytest.approx(-0.827)
    assert sum(g["inverted_segments"] for g in grouped["groups"]) == 16
    assert query.path_query(m, query.Filter(), seg=["handoff"])["totals"]["inverted_segments"] == 0
    assert sum(g["comm_excluded_launches"] for g in grouped["groups"]) == 21
    assert "62/83" in query.render_path(grouped) and "incomplete=1" in query.render_path(grouped)
    assert coverage['candidates'] == 83
    assert Counter(coverage['excluded'].values()) == {'inverted': 16, 'unsplit': 5}
    assert c['path_us']['launches_on_path'] == 62
    assert all('no_compute' not in g for g in c['boundaries_us'])
    assert c['path_us']['send'] == pytest.approx(75.182, abs=.001)
    assert c['path_us']['skew'] == pytest.approx(36.785, abs=.001)
    assert c['path_us']['transit'] == pytest.approx(303.266, abs=.001)
    assert c['boundary_cost_us'] == pytest.approx(170.957, abs=.001)
    assert c['boundary_cost_us'] > 4*c['path_us']['skew']
    assert sum(g['launches'] for g in c['boundaries_us']) == 62
    assert sum(g['boundary'] for g in c['boundaries_us']) == pytest.approx(c['boundary_cost_us'], abs=.001)
    assert 'fusion' not in c['interpretation']
    assert 'not a guaranteed speedup' in c['interpretation']
    assert 'not evidence of unstamped rank imbalance' in c['aggregation']['late_rank']
    assert 'not proven physical limits' in c['aggregation']['floor_fields']
    from ctamap.view import view_model
    vm = view_model(m)
    assert vm["comm_coverage"] == coverage
    excluded = [n for n in vm["nodes"] if n["comm_excluded"]]
    assert len(excluded) == 21 and all(n["comm_split"] is None for n in excluded)
    assert result['perturbation'] is None
    assert 'perturbation: not measured' in render_text(result)


@pytest.mark.parametrize("fault", ["gap", "duplicate", "other_cta", "nonfinite"])
def test_partial_wait_is_not_measured_zero_or_an_outgoing_handoff(fault):
    from ctamap import commq, summary

    def seg(name, kind, a, b, **kw):
        return dict(node=name, cta=0, kind=kind, start=a, end=b, **kw)

    path = [seg("a", "work", 0, 1, part="send"),
            seg("a", "work", 1, 2, part="after_receive"),  # zero wait is valid
            seg("b", "handoff", 2, 3, producer=["a", 0]),
            seg("b", "work", 3, 4, part="send"),
            seg("b", "handoff", 4, 5, transit=True),
            seg("b", "work", 5, 6, part="after_receive")]
    if fault == "gap":
        del path[4]
    elif fault == "duplicate":
        path.insert(4, path[3].copy())
    elif fault == "other_cta":
        path[4]["cta"] = 1
    else:
        path[4]["end"] = float("nan")
    m = dict(nodes=[{"name": "a"}, {"name": "b"}], path=path, span_us=6)
    q = commq.comm_query(m)
    assert q["path_coverage"]["complete"] == 1
    assert list(q["path_coverage"]["excluded"]) == ["b"]
    assert q["totals"]["transit"] == 0
    groups = summary._boundaries(m, q["rows"], [], q["path_coverage"]["excluded"])
    assert groups[0]["handoff_out"] == 0 and groups[0]["boundary"] == 2

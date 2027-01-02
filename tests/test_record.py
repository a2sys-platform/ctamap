"""Record layout (kernel header <-> parser constants) and parsing of the three record formats."""
import os
import re

import pytest
import synth

from ctamap import record as R
from ctamap.record import Layout, Slot, parse

HDR = os.path.join(os.path.dirname(__file__), "..", "src", "ctamap", "include", "ctamap", "ctamap.cuh")


def test_header_constants_match_parser():
    s = open(HDR).read()
    get = lambda n: int(re.search(rf"#define {n} (\w+)", s).group(1).rstrip("L"), 0)  # noqa: E731
    assert get("CTAMAP_MAGIC") == R.MAGIC and get("CTAMAP_WARP_MAGIC") == R.WARP_MAGIC
    assert get("CTAMAP_HDR_WORDS") == R.HDR_WORDS and get("CTAMAP_WARP_WORDS") == R.WARP_WORDS
    assert get("CTAMAP_MAX_NAMED") == R.MAX_NAMED
    assert (get("CTAMAP_LANE_GT_START"), get("CTAMAP_LANE_GT_WAITED"), get("CTAMAP_LANE_GT_END")) == \
        (R.LANE_GT_START, R.LANE_GT_WAITED, R.LANE_GT_END)
    from ctamap import cute
    assert cute.MAGIC == R.MAGIC and cute.WARP_MAGIC == R.WARP_MAGIC and cute.HDR == R.HDR_WORDS and cute.WW == R.WARP_WORDS
    assert cute.GT_LANE == {"start": R.LANE_GT_START, "waited": R.LANE_GT_WAITED, "end": R.LANE_GT_END}


def test_layout_offsets_alignment_and_json():
    lay = Layout((Slot("a", grid=(3,), warps=2), Slot("b", grid=(1,), warps=4, stamped=False), Slot("c", grid=(2,), fmt="cta1")))
    assert [s.rec_words for s in lay.slots] == [16 + 64, 16 + 4 * 32, 16] and lay.slots[1].ctas == 0
    assert lay.offsets == [0, 240, 240] and lay.words == 240 + 32
    assert all(o % 16 == 0 for o in lay.offsets)
    assert Layout.from_json(lay.to_json()) == lay
    with pytest.raises(ValueError):
        Layout((Slot("a"), Slot("a")))
    with pytest.raises(ValueError):
        Layout((Slot("a", phases=tuple(f"p{i}" for i in range(25))),))
    fixed = Layout((Slot("a", grid=(2,), fmt="cta1"),), 1, (8,))
    assert fixed.offsets == [8] and fixed.words == 8 + 32


def W(s, w, e, **k):
    return dict(start=s, waited=w, end=e, **k)


@pytest.mark.parametrize("header", [True, False])
def test_parse_ctamap1_warps_phases_roles_acc(header):
    lay = Layout((Slot("k", grid=(2,), warps=2, phases=("ld", "mma"), roles=("loader", "compute")),))
    raw = synth.ctamap1(lay, header=header, ctas={
        (0, 0): dict(sm=3, warps={0: W(100, 150, 2000, role=1, main=900, phases={5: 1500}, acc={4: (3000, 9)}),
                                  1: W(90, 160, 1800, role=0, phases={4: 400})}),
        (0, 1): dict(sm=4, warps={0: W(120, 170, 2500), 1: W(120, 175, 2600)})})
    st = parse(raw, lay)
    assert st.missing == [] and st.clock_ghz == pytest.approx(2.0)
    a, b = st.ctas[0]
    assert st.origin_ns == synth.BASE + 90
    assert (a.s, a.w, a.e, a.sm) == (0.0, 60.0, 1910.0, 3)  # s/e from every warp, waited = earliest warp
    assert a.m == pytest.approx(810.0)
    w0, w1 = a.warps
    assert w0.role == 1 and w1.role == 0
    assert w0.t[5] == pytest.approx(1410.0) and w0.t[4] is None and w0.acc == ((4, 1500.0, 9),)
    assert w1.t[4] == pytest.approx(310.0)
    assert (b.s, b.e) == (30.0, 2510.0)


def test_parse_uint64_words_and_stale_values():
    lay = Layout((Slot("k", grid=(1,), warps=1, phases=("x",)),))
    raw = synth.ctamap1(lay, {(0, 0): dict(sm=0, warps={0: W(0, 10, 1000, phases={4: 500})})})
    u = [x & ((1 << 64) - 1) for x in raw]  # a uint64 view of the same buffer
    assert parse(u, lay).ctas[0][0].warps[0].t[4] == pytest.approx(500.0)
    b = lay.offsets[0] + R.HDR_WORDS + 1 + 4
    raw[b] = synth.ctamap1(lay, {(0, 0): dict(sm=0, warps={0: W(0, 10, 1000, phases={4: -900_000})})})[b]
    assert parse(raw, lay).ctas[0][0].warps[0].t[4] is None  # outside the warp's window: an older replay's value


def test_parse_missing_records_and_short_buffer():
    lay = Layout((Slot("k", grid=(3,), warps=1),))
    raw = synth.ctamap1(lay, {(0, 0): dict(sm=0, warps={0: W(0, 1, 5)}), (0, 2): dict(sm=1, warps={0: W(2, 3, 9)})})
    st = parse(raw, lay)
    assert st.missing == [("k", 1)] and [c.cta for c in st.ctas[0]] == [0, 2]
    with pytest.raises(ValueError, match="layout needs"):
        parse(raw[:5], lay)


def test_parse_cta1_and_offsets():
    lay = Layout((Slot("a", grid=(2,), fmt="cta1"), Slot("b", grid=(1,), fmt="cta1")))
    rows = {(0, 0): (0, 100, 100, 500, 900), (0, 1): (1, 120, 120, 0, 1000), (1, 0): (0, 1100, 1132, 1500, 2000)}
    st = parse(synth.cta1(lay, rows), lay)
    a0, a1 = st.ctas[0]
    assert (a0.s, a0.m, a0.e) == (0.0, 400.0, 800.0) and a1.m is None
    assert st.resolution_ns == 20
    st2 = parse(synth.cta1(lay, rows), lay, node_offsets_ns=[0, -1000])
    assert st2.ctas[1][0].s == 0.0


def test_parse_stamp2_legacy_warps():
    lay = Layout((Slot("a", grid=(1,), warps=2, phases=("p",), roles=("r",), fmt="stamp2"),))
    rows = {(0, 0): (0, 100, 110, 0, 900)}
    raw = synth.stamp2(lay, rows, {(0, 0): {0: (0, [100, 110, None, 900, 500]), 1: (-1, [100, 120, None, 800, None])}})
    st = parse(raw, lay)
    w0, w1 = st.ctas[0][0].warps
    assert w0.role == 0 and w0.t[4] == pytest.approx(400.0) and w1.role == -1 and w1.t[4] is None


def test_cupti_fill():
    lay = Layout((Slot("a", grid=(1,), fmt="cta1"), Slot("u", stamped=False)))
    st = parse(synth.cta1(lay, {(0, 0): (0, 0, 0, 0, 1000)}), lay)
    off, mad, n = R.cupti_offset(st, {0: (5000, 6000)})
    assert n == 1 and mad == 0
    assert R.fill_unstamped(st, {1: (7000, 7500)}, off) == [1]
    u = st.ctas[1][0]
    assert (u.cta, u.sm, u.s, u.e) == (-1, -1, 2000.0, 2500.0) and st.sources[1] == "cupti"


def test_rebase_after_cupti_fill_puts_the_first_kernel_at_zero():
    lay = Layout((Slot("u", stamped=False), Slot("a", grid=(1,), fmt="cta1")))
    st = parse(synth.cta1(lay, {(1, 0): (0, 1000, 1000, 0, 2000)}), lay)
    o0 = st.origin_ns
    R.fill_unstamped(st, {0: (5000, 5800)}, R.cupti_offset(st, {1: (6000, 7000)})[0])
    assert st.ctas[0][0].s == -1000.0
    assert R.rebase(st) == 1000.0 and st.origin_ns == o0 - 1000
    assert (st.ctas[0][0].s, st.ctas[0][0].e, st.ctas[1][0].s) == (0.0, 800.0, 1000.0)
    assert R.rebase(st) == 0.0


def test_timer_start_only_records():
    """CTAMAP_TIMER=1: %globaltimer at each warp's start only; waited / end from %clock64 at a rate fitted per SM."""
    lay = Layout((Slot("k", grid=(3,), warps=1),))
    raw = synth.ctamap1(lay, {(0, 0): dict(sm=7, warps={0: W(0, 100, 3000)}),
                              (0, 1): dict(sm=7, warps={0: W(5000, 5100, 9000)}),
                              (0, 2): dict(sm=8, warps={0: W(10, 50, 4000)})})
    for c in range(3):  # drop the waited / end timer lanes, as the kernel does with CTAMAP_TIMER=1
        b = lay.offsets[0] + c * lay.slots[0].rec_words + R.HDR_WORDS
        raw[b + R.LANE_GT_WAITED] = raw[b + R.LANE_GT_END] = 0
    st = parse(raw, lay)
    assert st.missing == [] and st.clock_ghz == pytest.approx(2.0)
    assert [(c.s, c.w, c.e) for c in st.ctas[0]] == [(0.0, 100.0, 3000.0), (5000.0, 5100.0, 9000.0),
                                                       (10.0, 50.0, 4000.0)]


@pytest.mark.parametrize("header", [True, False])
def test_stale_warp_record_is_dropped(header):
    lay = Layout((Slot("k", grid=(1,), warps=2),))
    raw = synth.ctamap1(lay, {(0, 0): dict(sm=0, warps={0: W(1_000_000, 1_000_100, 1_002_000),
                                                       1: W(0, 50, 900)})},  # warp 1: an older replay's record
                        header=header)
    st = parse(raw, lay)
    (c,) = st.ctas[0]
    assert [w.warp for w in c.warps] == [0] and c.e - c.s == pytest.approx(2000.0)


def test_header_less_record_identity_checks():
    """Header-less records: a warp is read only if word 0 carries the magic and this CTA's id (mod 2^16); %smid comes
    from word 0; main from the lowest warp that passed it."""
    lay = Layout((Slot("k", grid=(2,), warps=2, roles=("a", "b")),))
    raw = synth.ctamap1(lay, {(0, 0): dict(sm=5, warps={0: W(0, 10, 1000, role=1), 1: W(5, 20, 900, main=600)}),
                              (0, 1): dict(sm=6, warps={0: W(0, 10, 800)})}, header=False)
    st = parse(raw, lay)
    a, b = st.ctas[0]
    assert (a.sm, b.sm) == (5, 6) and a.m == pytest.approx(600.0) and b.m is None
    assert [w.role for w in a.warps] == [1, -1]
    b1 = lay.offsets[0] + lay.slots[0].rec_words + R.HDR_WORDS  # CTA 1, warp 0: claims to be CTA 0
    raw[b1] = raw[lay.offsets[0] + R.HDR_WORDS]
    assert parse(raw, lay).missing == [("k", 1)]


@pytest.mark.parametrize('clock_ghz', [0.5, 2.0, 3.0])
def test_globaltimer_phases_ignore_frequency_and_preserve_integer_precision(clock_ghz):
    lay = Layout((Slot('k', grid=(1,), warps=1, phases=('phase', 'sum'), roles=('worker',)),))
    raw = synth.ctamap1(lay, {(0, 0): dict(sm=7, warps={0: W(0, 101, 5000, role=0)})}, header=False)
    b = R.HDR_WORDS
    raw[b] = synth._s64((R.WARP_MAGIC << 48) | (7 << 16) | 1)
    raw[b + 3] = synth.BASE + 201
    raw[b + 5] = synth.BASE + 2003
    raw[b + 6] = synth._s64(R.ACC_BIT | (9 << 48) | 1007)
    st = parse(raw, lay, clock_ghz=clock_ghz)
    c = st.ctas[0][0]
    w = c.warps[0]
    assert st.phase_clocks == ["globaltimer_ordered"]
    assert w.t == (0.0, 101.0, 201.0, 5000.0, 2003.0, None)
    assert w.acc == ((5, 1007.0, 9),)
    assert w.role == 0 and c.sm == 7 and c.m == 201.0
    raw[b + 5] = synth.BASE - 900_000
    assert parse(raw, lay).ctas[0][0].warps[0].t[4] is None


def test_legacy_phase_clock_evidence():
    from ctamap.info import phase_clock_evidence
    lay = Layout((Slot('k', grid=(1,), warps=1),))
    st = parse(synth.ctamap1(lay, {(0, 0): dict(sm=0, warps={0: W(0, 1, 5000)})}, header=False), lay)
    assert st.phase_clocks == ['clock64_average_frequency']
    m = {'nodes': [{'name': 'k', 'warps': {'0': [1]}, 'phase_clock': st.phase_clocks[0]}]}
    assert 'DVFS' in phase_clock_evidence(m)['warnings'][0]
    m['nodes'][0]['phase_clock'] = 'globaltimer_ordered'
    assert phase_clock_evidence(m)['warnings'] == []
    del m['nodes'][0]['phase_clock']
    assert 'unknown' in phase_clock_evidence(m)['warnings'][0]


def test_direct_globaltimer_records_remain_readable_but_warn_about_barriers():
    from ctamap.info import phase_clock_evidence
    lay = Layout((Slot('k', grid=(1,), warps=1, phases=('p',)),))
    raw = synth.ctamap1(lay, {(0,0): dict(sm=0, warps={0: W(0, 1, 5000)})}, header=False)
    raw[R.HDR_WORDS] = synth._s64(R.DIRECT_GLOBALTIMER_MAGIC << 48)
    raw[R.HDR_WORDS+5] = synth.BASE + 1234
    st = parse(raw, lay)
    assert st.ctas[0][0].warps[0].t[4] == 1234
    assert st.phase_clocks == ['globaltimer']
    evidence = phase_clock_evidence({'nodes':[{'name':'k','warps':{'0':[1]},'phase_clock':'globaltimer'}]})
    assert 'deferred barriers' in evidence['warnings'][0]


def test_packed_marks_wrap_and_missing_halves():
    lay = Layout((Slot("k", warps=1, phases=tuple(f"p{i}" for i in range(48)), fmt="ctamap1-packed"),))
    raw = synth.ctamap1(lay, {(0, 0): dict(sm=7, warps={0: W(0, 1, 500)})}, header=False)
    b = R.HDR_WORDS
    raw[b] = synth._s64((R.PACKED_MAGIC << 48) | (7 << 16))
    start = (1 << 54) - 100
    for lane, delta in [(29, 0), (30, 1), (31, 500)]:
        raw[b + lane] = start + delta
    raw[b + 5] = synth._s64((0x80000000 << 32) | 0xfffffff0)
    raw[b + 28] = synth._s64(0x80000040 << 32)
    st = parse(raw, Layout.from_json(lay.to_json()))
    w = st.ctas[0][0].warps[0]
    assert not w.acc and st.phase_clocks == ["globaltimer_ordered"]
    assert [(i, t) for i, t in enumerate(w.t[4:]) if t is not None] == [(0, 84), (24, 100), (47, 164)]
    raw[b + 31] = start + (1 << 31)
    with pytest.raises(ValueError, match="ambiguous"):
        parse(raw, lay)


@pytest.mark.parametrize("n", [0, 1, 14, 15, 99])
def test_counted_loop_and_schema_drift(n):
    from ctamap.loop import Loop
    from ctamap.flow import measure
    source = """/*CTAMAP_LOOP
    {"before": [], "each": [["fetch","skip"], "add"], "after": ["store"],
     "jobs":{"worker":"sum"}, "requires":[["fetch","add"]], "windows":[]}
    */"""
    loop = Loop(source)
    slot = loop.slot("sum", warps=1)
    lay = Layout.from_json(Layout((slot,)).to_json())
    raw = synth.ctamap1(lay, {(0, 0): dict(sm=7, warps={0: W(0, 1, 500)})}, header=False)
    b = R.HDR_WORDS
    raw[b] = synth._s64((R.LOOP_MAGIC << 48) | 1)
    raw[b + 27], raw[b + 28] = synth._s64(loop.tag << 32), n << 32
    assert loop.capacity == 14
    for i, name in enumerate(slot.phases):
        if name == "loop_tail" and n <= loop.capacity:
            continue
        if name.startswith("skip") or (i < 42 and i // 3 >= n):
            continue
        bank, lane = divmod(i, 24)
        k = b + 5 + lane
        raw[k] = synth._s64(raw[k] | (((synth.BASE + i + 2) & 0x7fffffff | 0x80000000) << (32 * bank)))
    rows = parse(raw, lay).ctas[0]
    assert rows[0].warps[0].iterations == n
    assert measure(slot, rows)["counts"][0]["warps_by_count"] == {str(n): 1}
    assert loop.named_slot(slot, raw).cta_jobs == ("sum",)
    from ctamap.build import build_map
    from ctamap.view import view_model
    doc = build_map(lay, raw)
    assert doc["nodes"][0]["warp_iterations"] == {"0": {"0": n}}
    assert view_model(doc)["warps"][0]["iterations"] == {"0": n}
    if n == 1:
        # Same phase set as warp 0, but fetch now finishes after add.
        two = Layout((loop.slot("sum", warps=2),))
        pair = raw + raw[b:b + R.WARP_WORDS]
        pair[b + R.WARP_WORDS + 5] += 10
        with pytest.raises(ValueError, match="out-of-order"):
            parse(pair, two)
    stale = Loop(source + "// changed kernel").slot("sum", warps=1)
    with pytest.raises(ValueError, match="stale"):
        parse(raw, Layout((stale,)))
    raw[b+5] ^= ((synth.BASE + 2) & 0x7fffffff | 0x80000000)
    with pytest.raises(ValueError, match="conflicting"):
        parse(raw, lay)


def test_a_sum_by_the_plain_timer_says_so():
    """Bit 47 of an accumulated phase (ctamap.cuh acc_end_plain): the label, not a part of the sum."""
    from ctamap.build import build_map
    from ctamap.graph import Graph
    lay = Layout((Slot("k", grid=(1,), phases=("wait_a", "wait_b")),))
    k = lay.slots[0].all_phases.index("wait_a")
    warp = {"start": 0, "waited": 0, "end": 9000, "acc": {k: (1500 | R.ACC_PLAIN_BIT, 3), k + 1: (700, 2)}}
    raw = synth.ctamap1(lay, {(0, 0): {"sm": 0, "warps": {0: warp}}}, header=False)
    raw[R.HDR_WORDS] = synth._s64((raw[R.HDR_WORDS] & ((1 << 48) - 1)) | R.WARP_MAGIC << 48)  # the current writer
    st = parse(raw, lay)
    assert st.plain_acc == [["wait_a"]]
    node = build_map(lay, raw, Graph(["k"]))["nodes"][0]
    assert node["plain_timer_acc"] == ["wait_a"]
    assert [r[1:] for r in node["acc"]["0"]] == [["wait_a", 1.5, 3], ["wait_b", 0.7, 2]]
    assert "s.r | (1ull << 47)" in open(HDR).read() and R.ACC_PLAIN_BIT == 1 << 47

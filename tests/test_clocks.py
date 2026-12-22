"""Clock alignment across GPUs: one latency + one offset per GPU from matched sends / receives."""
import random

import pytest
import synth

from ctamap import clocks as C
from ctamap.build import build_maps
from ctamap.graph import Graph
from ctamap.record import Layout, Slot


def test_fit_clock_offset():
    ab = [(t, t + 1000 + 300) for t in (0, 5000, 9000)]
    ba = [(t + 300, t + 1000) for t in (100, 4000)]
    off, lat = C.fit_clock_offset(ab, ba)
    assert off == pytest.approx(300) and lat == pytest.approx(1000)
    with pytest.raises(ValueError):
        C.fit_clock_offset(ab, [])


def _pairs(k, lat=2000.0, n=50, jitter=100.0, seed=1):
    rnd = random.Random(seed)
    out = {}
    for a in k:
        for b in k:
            if a != b:
                out[(a, b)] = []
                for _ in range(n):
                    t = rnd.uniform(0, 1e6)  # reference time of the send
                    out[(a, b)].append((int(t + k[a]), int(t + lat + rnd.uniform(0, jitter) + k[b])))
    return out


def test_fit_one_latency_recovers_offsets():
    k = {0: 0.0, 1: 28_607_163_501.0, 2: -931_889.0}  # raw clock of r = reference + k_r
    f = C.fit_one_latency(_pairs(k))
    assert f["latency_ns"] == pytest.approx(2050, abs=30)
    for r in k:
        assert f["offset_ns"][str(r)] == pytest.approx(-k[r], abs=30)
    assert f["residual_mad_ns"] < 60 and f["recv_before_send"] == 0
    pw = C.fit_rank_offsets(_pairs(k))
    assert pw["offset_ns"]["1"] == pytest.approx(-k[1], abs=30)


def test_fit_one_latency_disconnected_and_empty():
    p = {(0, 1): [(0, 100)], (1, 0): [(0, 100)], (2, 3): [(0, 100)], (3, 2): [(0, 100)]}
    assert C.fit_one_latency(p)["latency_ns"] is None
    assert C.fit_one_latency({})["latency_ns"] is None


def test_pairs_from_phases_and_build_maps_two_gpus():
    """Two GPUs, GPU 1's clock 5 s ahead; each warp stamps 'sent' then the arrival of the peer's message."""
    lay = Layout((Slot("x", grid=(2,), warps=2, phases=("sent", "arrive0", "arrive1")),))
    k = {0: 0, 1: 5_000_000_000}
    lat = 1500
    sends = {(r, c, w): 1000 + 37 * c + 11 * w + (400 if r == 1 else 0) for r in (0, 1) for c in (0, 1) for w in (0, 1)}
    per_rank = {}
    for r in (0, 1):
        p = 1 - r
        ctas = {}
        for c in (0, 1):
            ws = {}
            for w in (0, 1):
                s = sends[(r, c, w)]
                arr = sends[(p, c, w)] + lat
                ws[w] = dict(start=k[r], waited=k[r] + 10, end=k[r] + 4000,
                             phases={4: k[r] + s, (5 if p == 0 else 6): k[r] + arr})
            ctas[(0, c)] = dict(sm=c, warps=ws)
        per_rank[r] = (lay, synth.ctamap1(lay, ctas))
    maps = build_maps(per_rank, Graph(["x"]), send_phase="sent", recv_phase="arrive{src}", comm=["x"])
    c = maps[0]["clock"]
    assert c["latency_ns"] == pytest.approx(lat, abs=2) and c["pairs"] == 8 and c["recv_before_send"] == 0
    assert c["offset_ns"]["1"] == pytest.approx(-k[1], abs=2)
    assert maps[0]["axis"]["shift_us"] == pytest.approx(maps[1]["axis"]["shift_us"], abs=0.01)
    sk = maps[0]["skew"][0]
    assert sk["last_rank"] == 1 and sk["spread_us"] == pytest.approx(0.4, abs=0.01)
    assert set(maps[0]["ranks"]) == {"0", "1"} and maps[0]["nodes"][0]["comm"] is True


def test_axis_shift_integer_precision():
    o = {0: 1_700_000_000_000_000_123, 1: 1_700_000_000_000_000_623}
    assert C.axis_shift_us(o, {}, 1) - C.axis_shift_us(o, {}, 0) == pytest.approx(0.5)


def test_axis_uses_the_origin_after_cupti_rebase():
    """Two GPUs with identical clocks; GPU 1 has an unstamped kernel 10 µs before its first stamped CTA."""
    lay = Layout((Slot("u", stamped=False), Slot("x", grid=(1,), warps=1, phases=("sent", "arrive0", "arrive1"))))
    per_rank, cupti = {}, {}
    for r in (0, 1):
        p = 1 - r
        ws = {0: dict(start=0, waited=10, end=5000, phases={4: 100, (5 if p == 0 else 6): 1600})}
        per_rank[r] = (lay, synth.ctamap1(lay, {(1, 0): dict(sm=0, warps=ws)}))
        cupti[r] = {"x": (1_000_000, 1_005_000)} if r == 0 else {"u": (990_000, 995_000), "x": (1_000_000, 1_005_000)}
    maps = build_maps(per_rank, Graph(["u", "x"]), cupti=cupti)
    xs = {r: maps[r]["nodes"][1]["ctas"][0][2] + maps[r]["axis"]["shift_us"] for r in maps}
    assert xs[0] == pytest.approx(xs[1], abs=0.01)


def test_enclosing_clock_bounds_keep_integer_precision_and_refuse_inconsistency():
    from ctamap.clocks import bound_stamp_offset
    base = 1_700_000_000_000_000_000
    result = bound_stamp_offset([(1000, base+900, base+1300), (2000, base+1950, base+2100)])
    assert result['lower_ns'] == base-50 and result['upper_ns'] == base+100
    assert result['offset_ns'] == base+25 and result['error_bound_ns'] == 75
    bad = bound_stamp_offset([(1000, base, base+100), (2000, base+3000, base+3100)])
    assert not bad['consistent'] and bad['offset_ns'] is None

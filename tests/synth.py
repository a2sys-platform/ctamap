"""Synthetic stamp buffers in the three record formats, written exactly as the kernel-side code writes them."""
from __future__ import annotations

from ctamap.record import (HDR_WORDS, LANE_GT_END, LANE_GT_START, LANE_GT_WAITED, MAGIC, STAMP2_MAGIC, LEGACY_WARP_MAGIC as WARP_MAGIC,
                           WARP_WORDS, Layout)

BASE = 1_700_000_000_000_000_000  # a realistic %globaltimer value (ns): float64 has a 256 ns step here
GHZ = 2.0  # cycles per ns in the synthetic records


def _s64(v: int) -> int:
    return v - (1 << 64) if v >= (1 << 63) else v


def ctamap1(layout: Layout, ctas: dict, clk0: int = 10_000_000, header: bool = True) -> list:
    """ctas: {(node, cta): {"sm": int, "warps": {w: {"role": r or -1, "start": ns, "waited": ns or None,
    "end": ns, "phases": {k: ns}, "acc": {k: (cycles, count)}, "main": ns}}}} - times are ns after BASE; clocks run at
    GHZ from clk0 at BASE (the same on every SM here). ``header=True``: as older ctamap.cuh wrote it (CTA header from
    warp 0, word 0 = role + 1); ``False``: legacy 0xC7A2 header-less writer (word 0 = magic | cta | smid | role + 1)."""
    raw = [0] * layout.words
    for j, (sl, off) in enumerate(zip(layout.slots, layout.offsets)):
        for c in range(sl.ctas):
            d = ctas.get((j, c))
            if d is None:
                continue
            b = off + c * sl.rec_words
            clk = lambda t: clk0 + int(round(t * GHZ))  # noqa: E731
            for w, wd in d["warps"].items():
                q = [0] * WARP_WORDS
                q[0] = wd.get("role", -1) + 1
                if not header:
                    q[0] = _s64(q[0] | (d["sm"] << 16) | ((c & 0xFFFF) << 32) | (WARP_MAGIC << 48))
                q[1] = clk(wd["start"])
                q[LANE_GT_START] = BASE + wd["start"]
                if wd.get("waited") is not None:
                    q[2] = clk(wd["waited"])
                    q[LANE_GT_WAITED] = BASE + wd["waited"]
                if wd.get("main") is not None:
                    q[3] = clk(wd["main"])
                q[4] = clk(wd["end"])
                q[LANE_GT_END] = BASE + wd["end"]
                for k, t in wd.get("phases", {}).items():
                    q[1 + k] = clk(t)
                for k, (cyc, n) in wd.get("acc", {}).items():
                    q[1 + k] = _s64((1 << 63) | ((n & 0x7FFF) << 48) | cyc)
                for i, v in enumerate(q):
                    raw[b + HDR_WORDS + w * WARP_WORDS + i] = v
                if w == 0 and header:
                    h = [q[LANE_GT_START], q[LANE_GT_WAITED], 0, q[LANE_GT_END], q[1], q[2], q[3], q[4], d["sm"], c,
                         sl.warps, WARP_WORDS, _s64(MAGIC), 0, 0, 0]
                    raw[b:b + HDR_WORDS] = h
    return raw


def cta1(layout: Layout, rows: dict) -> list:
    """rows: {(node, cta): (sm, start, waited, main or 0, end)} ns after BASE."""
    raw = [0] * layout.words
    for j, (sl, off) in enumerate(zip(layout.slots, layout.offsets)):
        for c in range(sl.ctas):
            if (j, c) not in rows:
                continue
            sm, s, w, mm, e = rows[(j, c)]
            b = off + c * sl.rec_words
            g = lambda t: BASE + t  # noqa: E731
            raw[b:b + 10] = [g(s), g(w), g(mm) if mm else 0, g(e), int(s * GHZ), int(w * GHZ),
                             int(mm * GHZ) if mm else 0, int(e * GHZ), sm, c]
    return raw


def stamp2(layout: Layout, rows: dict, warps: dict) -> list:
    """Legacy per-warp layout: cta1 header + slots 10..12, warp words = role + 1, clocks per phase."""
    raw = cta1(layout, rows)
    for j, (sl, off) in enumerate(zip(layout.slots, layout.offsets)):
        nph = len(sl.all_phases)
        for c in range(sl.ctas):
            if (j, c) not in rows:
                continue
            b = off + c * sl.rec_words
            raw[b + 10], raw[b + 11], raw[b + 12] = sl.warps, 1 + nph, STAMP2_MAGIC
            for w, (role, ts) in warps.get((j, c), {}).items():
                q = [role + 1] + [int(t * GHZ) if t is not None else 0 for t in ts]
                raw[b + HDR_WORDS + w * (1 + nph):b + HDR_WORDS + (w + 1) * (1 + nph)] = q
    return raw

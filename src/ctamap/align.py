"""Putting separate passes on the map's one time axis.

Tools stack their costs when they run together (stamps + CUPTI tracing + PM sampling). ``collecting.md`` recommends
separate passes over the same step:

  pass U  unstamped normal build, CUPTI kernel tracing      -> the decision numbers and per-kernel durations
  pass C  unstamped normal build, PM sampling (+ CUPTI)     -> the counter strips, undisturbed by stamps
  pass S  stamped build (only the kernels under study)      -> the map

The map's axis is pass S's %globaltimer. A pass whose kernel intervals are known (CUPTI) is put on it by
``kernel_warp``: a piecewise-linear map through the matched kernel boundaries (kernel i's start in pass C -> its first
CTA start in pass S, its end -> its last CTA end), so every kernel lines up even when the stamped kernels are slower.
The PM samples of pass C are on CUPTI's PM clock; ``pm_to_kernels`` first finds that clock's offset to the CUPTI
activity clock by correlating the SM-active strip with the kernels' occupancy.

Errors are reported, never hidden: ``kernel_warp`` returns the spread of the per-kernel offsets (how far a single
offset would be off) and the stretch (pass S span / pass C span); ``pm_to_kernels`` returns the correlation and the
second-best correlation more than 20 µs away (a close second means the offset is ambiguous).
"""
from __future__ import annotations

from bisect import bisect_right
from statistics import median
from typing import Mapping, Sequence


def kernel_warp(src: Mapping[str, tuple], dst: Mapping[str, tuple]) -> dict:
    """``src``/``dst``: kernel name -> (start, end) in each pass's own time unit (ns). Returns {"points": [(src_t,
    dst_t), ...] monotonic, "matched", "offset_median_ns", "offset_mad_ns", "stretch"}. Use ``apply`` to map times."""
    common = [k for k in src if k in dst]
    if not common:
        raise ValueError("no kernel in both passes")
    pts = []
    for k in common:
        (a0, a1), (b0, b1) = src[k], dst[k]
        pts.append((float(a0), float(b0)))
        pts.append((float(a1), float(b1)))
    pts.sort()
    mono = []
    for s, d in pts:  # keep the map monotonic: drop points that would run backward
        if mono and (s <= mono[-1][0] or d < mono[-1][1]):
            continue
        mono.append((s, d))
    offs = [dst[k][0] - src[k][0] for k in common]
    m = median(offs)
    sspan = max(src[k][1] for k in common) - min(src[k][0] for k in common)
    dspan = max(dst[k][1] for k in common) - min(dst[k][0] for k in common)
    return {"points": mono, "matched": len(common), "offset_median_ns": float(m),
            "offset_mad_ns": float(median(abs(x - m) for x in offs)), "stretch": dspan / sspan if sspan > 0 else None}


def apply(warp: Mapping, t: float) -> float:
    """Map one src time through ``kernel_warp``'s points (linear between points, constant offset outside)."""
    pts = warp["points"]
    xs = [p[0] for p in pts]
    i = bisect_right(xs, t)
    if i == 0:
        return t + (pts[0][1] - pts[0][0])
    if i == len(pts):
        return t + (pts[-1][1] - pts[-1][0])
    (x0, y0), (x1, y1) = pts[i - 1], pts[i]
    return y0 + (t - x0) * (y1 - y0) / (x1 - x0) if x1 > x0 else y0


def pm_to_kernels(tl, intervals: Sequence[tuple], label: str = "sm_active_pct", base_ns: int = 0) -> dict:
    """Offset (ns, PM sample clock -> the clock of ``intervals``) by correlating the ``label`` strip with the
    occupancy of the kernel intervals (each kernel counts as a full GPU while it runs). ``intervals`` relative to
    ``base_ns``. Returns {"offset_ns", "corr", "second_corr", "shifts"}."""
    from .counters import align_to_stamps

    return align_to_stamps(tl, intervals, label=label, sms=1, base_ns=base_ns)


def strips_on_map(tl, warp: Mapping, src_base_ns: int, span_ns: float, pm_offset_ns: float = 0.0,
                  pad_ns: float = 5000.0) -> dict:
    """The counter strips of pass C on the map's axis. Keep float64 precision by working relative: build ``warp`` from
    pass C intervals relative to ``src_base_ns`` (an int on the CUPTI clock) and pass S intervals relative to the map
    origin (``CtaStamp.s/e``). Each sample [t0, t1] (PM clock) + ``pm_offset_ns`` -> CUPTI clock - ``src_base_ns`` ->
    ``kernel_warp`` -> ns from the map origin -> µs."""
    from .counters import sample_values
    rows = []
    for a, b, v in zip(tl.t0, tl.t1, tl.values):
        a2 = apply(warp, float(int(a) - src_base_ns) + pm_offset_ns)
        b2 = apply(warp, float(int(b) - src_base_ns) + pm_offset_ns)
        if b2 <= -pad_ns or a2 >= span_ns + pad_ns or b2 <= a2:
            continue
        rows.append([round(a2 / 1000.0, 3), round(b2 / 1000.0, 3)] + sample_values(v))
    return {"labels": list(tl.labels), "metrics": list(tl.metrics), "interval_ns": tl.interval_ns,
            "offset_ns": pm_offset_ns, "pass": "separate", "samples": rows,
            "overflow": tl.overflow, "meta": dict(tl.meta),
            "alignment": {"method": "piecewise kernel-boundary warp", "warp": dict(warp),
                          "pm_offset_ns": pm_offset_ns, "error_ns": None,
                          "note": "Matched boundaries do not establish within-kernel alignment accuracy."}}

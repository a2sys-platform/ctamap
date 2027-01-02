"""The counter overlay in text (µSmith App. H, Figure 5): what the hardware (HBM, SMs, tensor pipes, NVLink) was doing
while each kernel, path segment and phase ran, read from the map's counter strips (CUPTI PM sampling, device-wide,
one sample every ``interval_ns``).

- ``Strips``: one GPU's samples; ``stats(intervals)`` = per counter the time-weighted **mean** over the intervals and
  the **min**: for one interval the lowest sample whose midpoint falls inside it (the sample holding the interval
  when none does), for several intervals (the launches of a kind, a phase over launches) the lowest per-interval mean.
- ``Overlay(m)``: this map's strips and, when the map has ``rank_counters``, every GPU's (already on this map's axis).
  ``over(intervals)`` gives this GPU's mean / min and the spread of the per-GPU means (``lo``..``hi`` and which ranks).
- ``phase_spans(node, cta)``: the named phases of one CTA per lane (compute warps / loader warps, Figure 13's thick and
  thin lanes). A phase's interval runs from the previous mark the warp passed to its own mark (``waited`` = resident,
  not yet released); per lane the median over its warps.
- ``dram_low(m, ov)``: the plain step-level figure: how much of the step (µs and %) DRAM read, DRAM write, and both were
  below ``HBM_LOW_PCT`` on this GPU, whatever ran then. ``low_share(ivs, low)`` gives the same share for one item
  (a path segment, a kernel kind's work), the ``rd<X%`` column of the text tables.
- ``hbm_idle(m, ov)``: a narrower question (JSON key kept for compatibility; text ``hbm_idle_on_waits``): only the
  times when no recorded compute span (amber) or the path waits (handoff / slot / launch segments), and of
  those the part with both measured directions below ``HBM_LOW_PCT``: total, the two parts, the largest intervals with the path work
  before and after them. Time when a kernel computes with DRAM nearly idle is not in it (see ``dram_low``).
- ``launch_detail(m, kernel, nth)``: one launch: its path segments, its counters, per CTA row group (job) the CTA-level
  wait / work / tail and, for CTAs with warp records, every phase per lane, each with counters.

Counters are sampled every ``interval_ns``: a phase shorter than one sample reads its
neighbours too. The overlay is device-wide: a counter during a phase is what the whole GPU did then, not that CTA.
"""
from __future__ import annotations

from bisect import bisect_left
from math import isfinite
from statistics import median
from typing import Iterable, Mapping, Optional, Sequence

import numpy as np

from . import info as MI
from .diff import segments, wait_name

HBM_LOW_PCT = 10.0  # DRAM read below this % of peak counts as "HBM idle"
SHORT = {"dram_read_pct": "dram_rd", "dram_write_pct": "dram_wr", "sm_active_pct": "sm_act", "sm_throughput_pct": "sm_tput", "tensor_pct": "tensor",
         "warps_active_pct": "warps", "l2_pct": "l2", "nvlink_rx_pct": "nvl_rx", "nvlink_tx_pct": "nvl_tx"}
# counters whose spread across GPUs the text shows (all of them are in the JSON)
RANK_TEXT = ("dram_read_pct", "sm_active_pct")


def short(label: str) -> str:
    return SHORT.get(label, label.replace("_pct", ""))


class SampleWindows:
    """Whole PM bins inside a phase, allowing for the reported stamp offset uncertainty only."""

    def __init__(self, counters):
        meta = counters.get("meta") or {}
        alignment = counters.get("alignment", meta.get("alignment"))
        stamp = alignment.get("stamp_clock") if isinstance(alignment, Mapping) else None
        bound = stamp.get("error_bound_ns") if isinstance(stamp, Mapping) and stamp.get("consistent") else None
        self.bound_ns = bound if type(bound) in (float, int) and isfinite(bound) and bound >= 0 else None
        width = len(counters.get("labels", []))
        bins = sorted((r[0], r[1]) for r in counters.get("samples", [])
                      if r[0] is not None and r[1] is not None and r[1] > r[0]
                      and any(v is not None and isfinite(v) for v in r[2:2 + width]))
        self.starts = [a for a, _ in bins]
        self.ends = [b for _, b in bins]
        for i in range(len(bins) - 2, -1, -1):
            self.ends[i] = min(self.ends[i], self.ends[i + 1])

    def interior(self, start, end):
        margin = (self.bound_ns or 0) / 1000
        return start + margin - 1e-9, end - margin + 1e-9

    def contains_bin(self, start, end):
        lo, hi = self.interior(start, end)
        i = bisect_left(self.starts, lo)
        return i < len(self.ends) and self.ends[i] <= hi

    def support(self, intervals):
        """Count positive spans and those containing a complete device sample."""
        n = full = 0
        for a, b in intervals:
            if b > a:
                n += 1
                full += self.contains_bin(a, b)
        return full, n


class Strips:
    """One GPU's counter samples (``counters`` block of a map: ``labels``, ``samples`` [[t0, t1, v...], ...] µs)."""

    def __init__(self, c: Mapping):
        self.labels = list(c.get("labels", []))
        s = [r for r in c.get("samples", []) if r[1] is not None and r[0] is not None and r[1] > r[0]]
        s.sort(key=lambda r: r[0])
        n, k = len(s), len(self.labels)
        a = np.full((n, 2 + k), np.nan)
        for i, r in enumerate(s):
            a[i, :len(r)] = [np.nan if v is None else float(v) for v in r[:2 + k]]
        self.t0, self.t1 = a[:, 0], a[:, 1]
        self.v = a[:, 2:]
        self.ok = np.isfinite(self.v)
        self.mid = (self.t0 + self.t1) / 2
        w = (self.t1 - self.t0)[:, None]
        vz = np.where(self.ok, self.v, 0.0)
        self.cum = np.vstack([np.zeros((1, k)), np.cumsum(vz * w, axis=0)])
        self.cumw = np.vstack([np.zeros((1, k)), np.cumsum(self.ok * w, axis=0)])
        self.valid_count = np.vstack([np.zeros((1, k), dtype=np.int64), np.cumsum(self.ok, axis=0)])
        self.vmin = np.where(self.ok, self.v, np.inf)
        self.interval_ns = c.get("interval_ns")
        self.windows = SampleWindows(c)

    def __len__(self) -> int:
        return len(self.t0)

    def full_ranges(self, a, b):
        lo, hi = self.windows.interior(a, b)
        first = np.searchsorted(self.t0, lo, "left")
        return first, np.maximum(first, np.searchsorted(self.t1, hi, "right"))

    @staticmethod
    def distinct_ranges(first, last):
        if len(first) > 1:
            order = np.argsort(first)
            first, last = first[order], last[order]
            first[1:] = np.maximum(first[1:], np.maximum.accumulate(last[:-1]))
            first = np.minimum(first, last)
        return first, last

    def stats(self, ivs: Sequence[tuple], *, coverage=False) -> Optional[dict]:
        """{label: {"mean", "min"}} over the intervals (µs), or None when no sample covers them. ``mean``: time-weighted
        over all intervals; ``min``: for one interval the lowest sample inside it, for several (launches) the lowest
        per-interval mean."""
        ivs = [(float(a), float(b)) for a, b in ivs if a is not None and b is not None and b > a]
        if not ivs or not len(self):
            return None
        A = np.array([x[0] for x in ivs])
        B = np.array([x[1] for x in ivs])
        i0 = np.searchsorted(self.t1, A, "right")  # first sample ending after a
        i1 = np.searchsorted(self.t0, B, "left")  # samples [i0, i1) start before b
        requested = (B - A).sum()
        if coverage:
            # Per-metric coverage from bins wholly inside the clock margin.
            first, last = self.full_ranges(A, B)
            per_interval = self.cumw[last] - self.cumw[first]
            full = per_interval.sum(axis=0)
            supported = np.count_nonzero(per_interval > 0, axis=0)
            # Coverage is per warp interval. Device measurements are shared: count a bin
            # once, and only after testing containment in each individual interval.
            first, last = self.distinct_ranges(first, last)
            unique = (self.cumw[last] - self.cumw[first]).sum(axis=0)
            full_sum = (self.cum[last] - self.cum[first]).sum(axis=0)
            count = (self.valid_count[last] - self.valid_count[first]).sum(axis=0)
        keep = i1 > i0
        if not keep.any():
            return None
        A, B, i0, i1 = A[keep], B[keep], i0[keep], i1[keep]
        tot = self.cum[i1] - self.cum[i0]
        cov = self.cumw[i1] - self.cumw[i0]
        cut0 = np.clip(A - self.t0[i0], 0, None)[:, None]  # part of the first sample before a
        cut1 = np.clip(self.t1[i1 - 1] - B, 0, None)[:, None]  # part of the last sample after b
        v0, v1 = np.where(self.ok[i0], self.v[i0], 0.0), np.where(self.ok[i1 - 1], self.v[i1 - 1], 0.0)
        tot = tot - v0 * cut0 - v1 * cut1
        cov = cov - self.ok[i0] * cut0 - self.ok[i1 - 1] * cut1
        T, C = tot.sum(axis=0), cov.sum(axis=0)
        if len(A) > 1:  # several intervals (launches): the lowest per-interval mean
            with np.errstate(invalid="ignore", divide="ignore"):
                per = np.where(cov > 0, tot / np.where(cov > 0, cov, 1.0), np.inf)
            mins = per.min(axis=0)
        else:  # one interval: the lowest sample inside it (midpoint inside; else the sample holding it)
            a, b = np.searchsorted(self.mid, A[0], "left"), np.searchsorted(self.mid, B[0], "right")
            lo, hi = (a, b) if b > a else (i0[0], i1[0])
            mins = self.vmin[lo:hi].min(axis=0)
        out = {}
        for k, lab in enumerate(self.labels):
            if C[k] <= 0:
                continue
            mean = float(T[k] / C[k])  # a sliver of a neighbouring sample can pull the mean below the min: clamp
            out[lab] = {"mean": round(mean, 1),
                        "min": round(min(float(mins[k]), mean), 1) if np.isfinite(mins[k]) else None}
            if coverage:
                out[lab]["coverage_pct"] = round(100 * float(C[k] / requested), 3)
                out[lab]["full_bin_count"] = int(count[k])
                out[lab]["intervals_with_full_bin"] = int(supported[k])
                out[lab]["full_bin_mean"] = round(float(full_sum[k] / unique[k]), 1) if count[k] else None
                out[lab]["full_bin_pct"] = round(100 * float(full[k] / requested), 3)
        return out or None


class Overlay:
    """This map's strips and every GPU's (``rank_counters``), for counters over the same intervals on all GPUs."""

    def __init__(self, m: Mapping):
        c = MI.local_counters(m) or {}
        from .counters import evidence
        self.evidence = evidence(c, m.get("span_us"), ranks=m.get("rank_counters"))
        self.me = Strips(c) if c.get("samples") else None
        self.labels = self.me.labels if self.me else []
        self.interval_ns = c.get("interval_ns")
        identity = MI.gpu_identity(m)
        self.device = identity["device"]
        self.rank = str(identity["rank"]) if identity["rank"] is not None else None
        self.ranks: dict = {}
        for r, rc in (m.get("rank_counters") or {}).items():
            if rc.get("samples"):
                self.ranks[str(r)] = Strips(rc)

    def __bool__(self) -> bool:
        return self.me is not None

    def over(self, ivs: Sequence[tuple]) -> dict:
        """{"counters": {label: {"mean", "min"}} (this GPU), "ranks": {label: {"lo", "hi", "lo_rank", "hi_rank"}}
        (per-GPU means; only with rank_counters)}."""
        ivs = [(a, b) for a, b in ivs if a is not None and b is not None and b > a]
        out = {"counters": (self.me.stats(ivs, coverage=True) if self.me else None) or {}}
        if self.me:
            full, n = self.me.windows.support(ivs)
            out["positive_intervals"] = n
            if n:
                out["intervals_without_full_sample"] = n - full
        if self.interval_ns:
            out["subsample_intervals"] = sum(0 < (b - a) * 1000 < self.interval_ns for a, b in ivs)
        if len(self.ranks) > 1:
            per = {r: s.stats(ivs, coverage=True) or {} for r, s in self.ranks.items()
                   if r not in self.evidence["excluded_ranks"]}

            def spread(values):
                lo, hi = min(values), max(values)
                return {"lo": lo[0], "hi": hi[0], "lo_rank": int(lo[1]), "hi_rank": int(hi[1]),
                        "n": len(values)}

            rk = {}
            for lab in self.labels:
                if lab in self.evidence["incompatible_rank_metrics"]:
                    continue
                vals = [(v[lab]["mean"], r) for r, v in per.items() if lab in v]
                if len(vals) >= 2:
                    # Keep overlap means for compatibility. The stricter range compares
                    # only ranks with a full bin for this metric in every interval.
                    full = [(v[lab]["full_bin_mean"], r) for r, v in per.items()
                            if lab in v and v[lab]["intervals_with_full_bin"] == len(ivs)]
                    rk[lab] = dict(spread(vals), full_rank_count=len(full),
                                   full_bins=spread(full) if len(full) >= 2 else None)
            out["ranks"] = rk
        return out

    def meta(self) -> dict:
        return {"labels": self.labels, "short": {lab: short(lab) for lab in self.labels},
                "interval_ns": self.interval_ns, "gpus": len(self.ranks) or (1 if self.me else 0),
                "rank_range_basis": ("lo/hi include partial samples. full_bins compares device means only across "
                                     "ranks with a complete sample of that metric in every positive interval. "
                                     "Null when fewer than two ranks qualify.") if len(self.ranks) > 1 else None,
                "sample_margin_ns": self.me.windows.bound_ns if self.me else None,
                "rank": self.rank, "device": self.device, **self.evidence}


# ------------------------------------------------------------------------------------------- intervals


def _union(ivs: Iterable[tuple]) -> list:
    return [list(x) for x in MI._union([(float(a), float(b)) for a, b in ivs])]


def _intersect(xs: Sequence, ys: Sequence) -> list:
    out, i, j = [], 0, 0
    while i < len(xs) and j < len(ys):
        a, b = max(xs[i][0], ys[j][0]), min(xs[i][1], ys[j][1])
        if b > a:
            out.append([a, b])
        if xs[i][1] < ys[j][1]:
            i += 1
        else:
            j += 1
    return out


def _len(ivs: Sequence) -> float:
    return sum(b - a for a, b in ivs)


def segment_intervals(m: Mapping) -> dict:
    """Segment name (as ``diff.segments`` names it) -> its intervals on the path (µs). ``producer-working``: the time
    the consumer CTA was resident before its producer finished."""
    out: dict = {}
    for s in m.get("path", []):
        a, b, node = float(s["start"] or 0.0), float(s["end"] or 0.0), s["node"]
        prod = (s.get("producer") or ["?"])[0]
        if s["kind"] == "work":
            name = f"work {node}"
        elif s["kind"] == "handoff":
            name = f"handoff {prod} -> {node}"
        elif s["kind"] == "wait":
            name = wait_name(node, s.get("phase"), s.get("on"))
        else:
            name = f"{s['kind']} {node}"
        out.setdefault(name, []).append((min(a, b), max(a, b)))
        if s.get("wait_producer"):
            out.setdefault(f"producer-working {prod} -> {node}", []).append((a - float(s["wait_producer"]), a))
    return out


def kind_work_intervals(m: Mapping) -> dict:
    """Kernel kind -> the intervals of its work segments on the path."""
    kinds = {n["name"]: n.get("kind", n["name"]) for n in m.get("nodes", [])}
    out: dict = {}
    for s in m.get("path", []):
        if s["kind"] == "work" and s["end"] is not None and s["start"] is not None:
            out.setdefault(kinds.get(s["node"], s["node"]), []).append(
                (min(s["start"], s["end"]), max(s["start"], s["end"])))
    return out


# ------------------------------------------------------------------------------------------- phases


def warp_spans(phases: Sequence[str], row: Sequence) -> list:
    """(phase, t0, t1) of one warp row [warp, role, t per phase...]: each mark's interval from the previous mark."""
    pts = sorted((t, k) for k, t in enumerate(row[2:]) if t is not None and k < len(phases))
    return [(phases[kb], ta, tb) for (ta, _), (tb, kb) in zip(pts, pts[1:])]


def phase_spans(node: Mapping, cta: int) -> dict:
    """Per lane ("compute" / "loader") of one CTA with warp records: {"warps": n, "roles": [...], "spans":
    [(phase, t0, t1), ...] in time order (median over the lane's warps)}."""
    rows = (node.get("warps") or {}).get(str(cta))
    if not rows:
        return {}
    phases = node.get("phases", [])
    acc: dict = {}
    for r in rows:
        lane = "loader" if MI.is_loader(MI.role_of(r)) else "compute"
        d = acc.setdefault(lane, {"warps": 0, "roles": set(), "p": {}})
        d["warps"] += 1
        d["roles"].add(MI.role_of(r))
        for ph, a, b in warp_spans(phases, r):
            d["p"].setdefault(ph, []).append((a, b))
    out = {}
    for lane, d in acc.items():
        spans = [(ph, median(x[0] for x in v), median(x[1] for x in v)) for ph, v in d["p"].items()]
        spans.sort(key=lambda x: (x[1], x[2]))
        out[lane] = {"warps": d["warps"], "roles": sorted(d["roles"]), "spans": spans, "warp_intervals": d["p"]}
    return out


def _cta_work(m: Mapping) -> dict:
    """Path work windows by (launch, CTA), in path order."""
    work = {}
    for seg in m.get("path", []):
        if seg["kind"] == "work":
            work.setdefault((seg["node"], seg["cta"]), []).append((seg["start"], seg["end"]))
    return work


def path_ctas(m: Mapping) -> list:
    return list(_cta_work(m))


def _merge(kinds: set) -> Optional[str]:
    """issue_kind over several launches: one answer only if they all agree."""
    return next(iter(kinds)) if len(kinds) == 1 else "some"


def kind_phases(m: Mapping, ov: Overlay, kinds: Sequence[str]) -> list:
    """Per kernel kind: the phases of its CTAs on the path, per lane, with mean µs per recorded CTA, summed overlap with that CTA's path work, and counters
    during each phase over all its launches on the path."""
    nodes = {n["name"]: n for n in m.get("nodes", [])}
    work = _cta_work(m)
    out = []
    for kind in kinds:
        agg: dict = {}
        launches, lanes, recorded = set(), {}, set()
        path_launches, path_count = set(), 0
        intervals, issue = {}, {}
        for (name, cta), windows in work.items():
            n = nodes.get(name)
            if n is None or n.get("kind", n["name"]) != kind:
                continue
            path_launches.add(name)
            path_count += 1
            ps = phase_spans(n, cta)
            if not ps:
                continue
            for lane, d in ps.items():
                ln = lanes.setdefault(lane, {"warps": 0, "roles": set()})
                ln["warps"] = max(ln["warps"], d["warps"])
                ln["roles"] |= set(d["roles"])
                if not d["spans"]:  # a lane with warp records but no closed phase interval
                    continue
                c0 = min(x[1] for x in d["spans"])
                for ph, a, b in d["spans"]:
                    launches.add(name)
                    recorded.add((name, cta))
                    issue.setdefault((lane, ph), set()).add(MI.issue_kind(n, ph))
                    intervals.setdefault((lane, ph), []).extend(d["warp_intervals"][ph])
                    on_path = _len(_intersect([(a, b)], windows))
                    agg.setdefault((lane, ph), []).append((a, b, a - c0, on_path))
        if not agg:
            continue
        rows = []
        for (lane, ph), v in agg.items():
            ivs = intervals[lane, ph]
            o = ov.over(ivs) if ov else {"counters": {}}
            rows.append({"lane": lane, "phase": ph, "issue": _merge(issue[lane, ph]), "ctas": len(v), "warp_intervals": len(ivs),
                         "us": round(sum(b - a for a, b, _, _ in v) / len(v), 3),
                         "path_work_overlap_us": round(sum(t for _, _, _, t in v), 3),
                         "at_us": round(sum(x for _, _, x, _ in v) / len(v), 3), **o})
        rows.sort(key=lambda r: (r["lane"] != "compute", r["at_us"]))
        out.append({"kind": kind, "launches": len(launches), "ctas": len(recorded),
                    "path_launches": len(path_launches), "path_ctas": path_count,
                    "lanes": {k: {"warps": v["warps"], "roles": sorted(v["roles"])} for k, v in lanes.items()},
                    "rows": rows})
    return out


# ------------------------------------------------------------------------------------------- HBM idle


def low_intervals(st: Strips, label: str, thr: float) -> list:
    if label not in st.labels:
        return []
    k = st.labels.index(label)
    ivs = [(a, b) for a, b, v, ok in zip(st.t0, st.t1, st.v[:, k], st.ok[:, k]) if ok and v < thr]
    return _union(ivs)


def low_share(ivs: Sequence, low: Sequence) -> Optional[float]:
    """% of the union of ``ivs`` covered by the ``low`` intervals (None for an empty item)."""
    u = _union(tuple(x) for x in ivs)
    tot = _len(u)
    return round(100.0 * _len(_intersect(u, low)) / tot, 1) if tot > 0 else None


def dram_low(m: Mapping, ov: Overlay, thr: float = HBM_LOW_PCT) -> Optional[dict]:
    """Step-level: the time in [0, span] with DRAM read / write / both below ``thr`` % on this GPU (µs and % of the
    step), and ``covered_us``: the part of the step the counter samples cover."""
    if not ov or not ov.me or not len(ov.me):
        return None
    st = ov.me
    span = float(m.get("span_us") or 0.0)
    step = [[0.0, span]]
    out = {"threshold_pct": thr, "step_us": round(span, 3),
           "covered_us": round(_len(_intersect(_union(zip(st.t0, st.t1)), step)), 3)}
    lows, observed = {}, {}
    for lab, key in (("dram_read_pct", "read"), ("dram_write_pct", "write")):
        if lab in st.labels:
            valid = st.ok[:, st.labels.index(lab)]
            observed[key] = _intersect(_union(zip(st.t0[valid], st.t1[valid])), step)
            if not observed[key]:
                continue
            lows[key] = _intersect(low_intervals(st, lab, thr), step)
            out[key] = {"us": round(_len(lows[key]), 3),
                        "pct_of_step": round(100.0 * _len(lows[key]) / span, 1) if span else None}
    if len(lows) == 2:
        observed["read_and_write"] = _intersect(observed["read"], observed["write"])
    if observed.get("read_and_write"):
        both = _intersect(lows["read"], lows["write"])
        out["read_and_write"] = {"us": round(_len(both), 3),
                                 "pct_of_step": round(100.0 * _len(both) / span, 1) if span else None}
    out["covered_us_by_metric"] = {key: round(_len(ivs), 3) for key, ivs in observed.items()}
    return out if lows else None


def hbm_idle(m: Mapping, ov: Overlay, thr: float = HBM_LOW_PCT, top: int = 5) -> Optional[dict]:
    """Of the times when no compute span is recorded (amber) or the path waits, the part with low reads and writes.
    When writes are absent, report only a labelled read proxy. Not the
    step's DRAM-idle time: a kernel computing with DRAM nearly idle is not counted (``dram_low`` counts it)."""
    if not ov or "dram_read_pct" not in ov.labels:
        return None
    span = float(m.get("span_us") or 0.0)
    low = _intersect(low_intervals(ov.me, "dram_read_pct", thr), [[0.0, span]])
    writes = "dram_write_pct" in ov.labels
    valid = ov.me.ok[:, ov.labels.index("dram_read_pct")].copy()
    if writes:
        valid &= ov.me.ok[:, ov.labels.index("dram_write_pct")]
        low = _intersect(low, low_intervals(ov.me, "dram_write_pct", thr))
    nc = _union(tuple(g) for g in MI.compute_gaps(m)["gaps"])
    waits_by = [(float(s["start"]), float(s["end"]), s) for s in m.get("path", [])
                if s["kind"] in ("handoff", "slot", "launch", "skew", "wait") and s["end"] > s["start"]]
    waits = _union((a, b) for a, b, _ in waits_by)
    eligible = _union(nc + waits)
    covered = _intersect(eligible, _union(zip(ov.me.t0[valid], ov.me.t1[valid])))
    if eligible and not covered:
        return None
    # Never splice adjacent waits into a longer interval to qualify a boundary sample.
    def contained(intervals):
        if not intervals:
            return []
        a, b = np.asarray(intervals).T
        first, last = ov.me.full_ranges(a, b)
        mask = np.zeros_like(valid)
        for i, j in zip(first, last):
            mask[i:j] = True
        mask &= valid
        return _union(zip(ov.me.t0[mask], ov.me.t1[mask]))

    nc_bins = contained(nc)
    wait_bins = contained([(a, b) for a, b, _ in waits_by])
    full = _union(nc_bins + wait_bins)
    idle = _intersect(low, full)
    nc_part, w_part = _intersect(low, nc_bins), _intersect(low, wait_bins)
    works = sorted((float(s["start"]), float(s["end"]), s["node"]) for s in m.get("path", []) if s["kind"] == "work")
    rows = []
    for a, b in sorted(idle, key=lambda x: x[0] - x[1])[:top]:
        why = ["no compute"] if _intersect([[a, b]], nc_part) else []
        ws = [s for wa, wb, s in waits_by if wb > a and wa < b and _intersect([[wa, wb]], w_part)]
        for s in ws[:1]:
            prod = (s.get("producer") or ["?"])[0]
            why.append(f"{s['kind']} {prod} -> {s['node']}" if s["kind"] == "handoff" else f"{s['kind']} {s['node']}")
        if len(ws) > 1:
            why.append(f"{len(ws) - 1} more wait segment{'s' if len(ws) > 2 else ''}")
        before = [w for w in works if w[1] <= a + 0.5]
        after = [w for w in works if w[0] >= b - 0.5]
        r = {"start": round(a, 3), "end": round(b, 3), "us": round(b - a, 3), "during": why[:3],
             "before": before[-1][2] if before else None, "after": after[0][2] if after else None}
        if len(ov.ranks) > 1:
            r["ranks"] = ov.over([(a, b)]).get("ranks", {}).get("dram_read_pct")
        rows.append(r)
    return {"threshold_pct": thr, "scope": "no-compute or path-wait times only (whole step: dram_low)",
            "eligible_us": round(_len(eligible), 3), "covered_us": round(_len(covered), 3),
            "has_full_sample": bool(full), "full_bin_us": round(_len(full), 3), "overlap_low_us": round(_len(_intersect(low, eligible)), 3),
            "basis": "read_and_write" if writes else "read_only_proxy",
            "us": round(_len(idle), 3), "pct_of_path": round(100 * _len(idle) / span, 2)
            if span else None, "no_compute_us": round(_len(nc_part), 3), "path_wait_us": round(_len(w_part), 3),
            "intervals": len(idle), "largest": rows}


# ------------------------------------------------------------------------------------------- summary block


def summary_block(m: Mapping, top_segments: Sequence[Mapping], by_kind: Sequence[Mapping], top: int,
                  hbm_low: float = HBM_LOW_PCT) -> Optional[dict]:
    """The ``overlay`` block of ``ctamap summary``: counters during the top segments, per kind, per phase, HBM idle."""
    ov = Overlay(m)
    if not ov:
        return None
    segs = segment_intervals(m)
    kw = kind_work_intervals(m)
    span = float(m.get("span_us") or 0.0)
    rd_low = _intersect(low_intervals(ov.me, "dram_read_pct", hbm_low), [[0.0, span]]) if ov.me else []
    has_rd = "dram_read_pct" in ov.labels
    channels = [ov.labels.index(k) for k in ("dram_read_pct", "dram_write_pct") if k in ov.labels]
    if has_rd:
        valid = ov.me.ok[:, channels].all(axis=1)
        low = valid & (ov.me.v[:, channels] < hbm_low).all(axis=1)
        widths = (ov.me.t1 - ov.me.t0)[:, None]
        times = np.vstack([np.zeros((1, 2)), np.cumsum(np.column_stack((valid, low)) * widths, axis=0)])

    def item(ivs):
        row = ov.over(ivs)
        read = row["counters"].get("dram_read_pct", {})
        row["dram_read_low_pct"] = low_share(ivs, rd_low) if read.get("coverage_pct") == 100 else None
        if has_rd and ivs:
            # Require both metrics in the same sample, not two averages across different times.
            a, b = np.asarray(ivs).T
            first, last = ov.me.distinct_ranges(*ov.me.full_ranges(a, b))
            covered, low_us = (times[last] - times[first]).sum(axis=0)
            row["dram_full_bins"] = {"basis": "read_and_write" if len(channels) == 2 else "read_only_proxy",
                                     "covered_us": round(float(covered), 3),
                                     "low_us": round(float(low_us), 3) if covered else None}
        return row

    seg_rows = [{"segment": r["segment"], "us": r["us"], **item(segs.get(r["segment"], []))}
                for r in top_segments]
    kind_rows = []
    for r in by_kind:
        ivs = kw.get(r["kind"], [])
        kind_rows.append({"kind": r["kind"], "work_us": round(_len(ivs), 3), "segments": len(ivs), **item(ivs)})
    nph = min(top, 5)
    phased = []
    nodes = {n["name"]: n for n in m.get("nodes", [])}
    has_warps = {nodes[n].get("kind", n) for n, c in path_ctas(m) if n in nodes
                 and str(c) in (nodes[n].get("warps") or {})}
    for r in by_kind:
        if r["kind"] in has_warps and len(phased) < nph:
            phased.append(r["kind"])
    return {**ov.meta(), "low_threshold_pct": hbm_low, "top_segments": seg_rows, "by_kind": kind_rows,
            "phase_scope": "Only recorded CTAs on path work segments; us is mean per recorded CTA; path_work_overlap_us sums overlap with that CTA's path work. "
                           "Lanes may overlap. Means include partial device-wide bins. A full sample needs at least one "
                           "valid metric and both edges inside the phase after any stamp margin. No PM lag correction.",
            "phases": kind_phases(m, ov, phased), "hbm_idle": hbm_idle(m, ov, hbm_low, top=max(3, min(top, 8))),
            "dram_low": dram_low(m, ov, hbm_low)}


# ------------------------------------------------------------------------------------------- text


def counter_pct(value):
    if value is None:
        return "-"
    return "<1" if 0 < value < 1 else f"{value:.0f}"


def _cell(c: Optional[Mapping]) -> str:
    if not c:
        return "    -   "
    return f"{counter_pct(c['mean']):>4}/{counter_pct(c.get('min')):<3}"


def _cut(s: str, n: int) -> str:
    return s if len(s) <= n else s[:n - 3] + "..."


def _width(names: Sequence[str], lo: int, hi: int) -> int:
    return max(lo, min(hi, max((len(x) for x in names), default=lo) + 2))


def _rk(r: Optional[Mapping]) -> str:
    if r and "full_bins" in r:
        r = r["full_bins"]
    return f"{counter_pct(r['lo'])}-{counter_pct(r['hi'])}" if r else "-"


def table_header(ov: Mapping, first: str, width: int, extra: str = "") -> str:
    cols = "".join(f"{short(lab):>8}" for lab in ov["labels"])
    rk = "".join(f"  {short(lab):>7}" for lab in RANK_TEXT if lab in ov["labels"]) if ov.get("gpus", 0) > 1 else ""
    return f"  {first:<{width}}{extra}{cols}{'  | GPUs' if rk else ''}{rk}"


def _phase_support(row):
    n = row.get("positive_intervals")
    if not n:
        return "—"
    return f"{n - row['intervals_without_full_sample']}/{n}"


def sample_flags(row, labels):
    c = row.get("counters") or {}
    incomplete = any(c.get(label, {}).get("coverage_pct", 0) < 100 for label in labels)
    return (("?" if incomplete else "") + ("~" if row.get("subsample_intervals") else "")
            + ("*" if row.get("intervals_without_full_sample") else ""))


def table_row(ov: Mapping, first: str, width: int, o: Mapping, extra: str = "") -> str:
    c = o.get("counters") or {}
    cells = "".join(f"{_cell(c.get(lab)):>8}" for lab in ov["labels"])
    rk = ""
    if ov.get("gpus", 0) > 1:
        r = o.get("ranks") or {}
        rk = "  |     " + "".join(f"  {_rk(r.get(lab)):>7}" for lab in RANK_TEXT if lab in ov["labels"])
    first = sample_flags(o, ov["labels"]) + first
    name = first if len(first) <= width else first[:width - 2] + ".."
    return f"  {name:<{width}}{extra}{cells}{rk}"


SAMPLE_LEGEND = (
    "  ~ includes intervals shorter than one sample. ? incomplete metric coverage. Means use measured time only.",
    "  * at least one interval lacks a full counter sample after any stamp-clock margin.",
    "  full/n = retained positive warp intervals containing a full device sample (any metric) / total. "
    "Means include partial bins, not warp utilization.",
)


def sample_notes(meta):
    notes = list(SAMPLE_LEGEND)
    notes.extend(f"  {short(label)} = {meaning}." for label, meaning in meta.get("compute_metrics", {}).items())
    if meta.get("gpus", 0) > 1:
        notes.append("  GPUs: full-bin range requires this metric in every interval on at least two ranks.")
    notes.extend("  counter evidence: " + warning for warning in meta.get("warnings", []))
    return notes


def render_text(ov: Mapping) -> list:
    gp = ov.get("gpus", 0)
    iv = ov.get("interval_ns")
    head = [f"overlay: hardware counters during each item, % of peak; mean/min on this GPU ({MI.gpu_label(ov)})"
            + (f", one sample per {iv / 1000:.1f} µs, device-wide" if iv else ""),
            "  min = lowest sample inside the interval, or the lowest per-interval mean when the item spans several"
            + ("; GPUs = range of full-bin means for ranks with this metric in every interval (at least two)" if gp > 1 else "")]
    L = list(head)
    L.extend(SAMPLE_LEGEND)
    thr = ov.get("low_threshold_pct", HBM_LOW_PCT)
    lowcol = "dram_read_low_pct" in (ov["top_segments"][0] if ov["top_segments"] else {}) and "dram_read_pct" in \
        ov["labels"]
    strict = any("dram_full_bins" in r for r in ov["top_segments"] + ov["by_kind"])
    lh = ("  low/seen µs" if strict else f"{f'rd<{thr:g}%':>8}") if lowcol else ""

    def lc(r: Mapping) -> str:
        if not lowcol:
            return ""
        if strict:
            bins = r.get("dram_full_bins", {})
            low = bins.get("low_us")
            cell = "-" if low is None else f"{low:.1f}/{bins['covered_us']:.1f}"
            return f"{cell:>{len(lh)}}"
        v = r.get("dram_read_low_pct")
        return f"{'-' if v is None else f'{v:.0f}%':>8}"

    dl = ov.get("dram_low")
    if dl:
        parts = [f"DRAM read < {thr:g}% for {dl['read']['us']:.1f} µs = {dl['read']['pct_of_step']:.1f}% of the "
                 f"{dl['step_us']:.1f} µs step"] if dl.get("read") else []
        if dl.get("write"):
            parts.append(f"DRAM write < {thr:g}% {dl['write']['us']:.1f} µs ({dl['write']['pct_of_step']:.1f}%)")
        if dl.get("read_and_write"):
            parts.append(f"both {dl['read_and_write']['us']:.1f} µs ({dl['read_and_write']['pct_of_step']:.1f}%)")
        partial = [f"{k} {t:g} µs" for k, t in dl.get("covered_us_by_metric", {}).items() if t < dl["step_us"]]
        cov = "; partial coverage: " + ", ".join(partial) if partial else ""
        L.append(f"dram_low (whole step, this GPU, whatever ran): {'; '.join(parts)}{cov}")
        if lowcol and strict:
            basis = "read and write each" if "dram_write_pct" in ov["labels"] else "writes unknown; rd"
            L.append(f"  low/seen µs: {basis}<{thr:g}% / valid complete bins inside each item; - means no full sample.")
        elif lowcol:
            L.append(f"  per item: column rd<{thr:g}% below = share of the item's time with DRAM read < {thr:g}%")
    W = _width([r["segment"] for r in ov["top_segments"]] + [r["kind"] for r in ov["by_kind"]], 24, 56)
    L.append("overlay_top_segments:")
    L.append(table_header(ov, "segment", W, f"{'µs':>9}{lh}"))
    for r in ov["top_segments"]:
        L.append(table_row(ov, r["segment"], W, r, f"{r['us']:9.1f}{lc(r)}"))
    L.append("overlay_by_kind (during the kind's work segments on the path):")
    L.append(table_header(ov, "kind", W, f"{'µs':>9}{lh}"))
    for r in ov["by_kind"]:
        L.append(table_row(ov, r["kind"], W, r, f"{r['work_us']:9.1f}{lc(r)}"))
    if ov.get("phases"):
        L.append("overlay_phases (CTAs on the path; a phase runs from the previous mark to its own; µs = mean over "
                 "path CTA lane medians; PM uses actual warp spans; waited = resident before release):")
        for k in ov["phases"]:
            lanes = ", ".join(f"{ln} {d['warps']} warps ({'+'.join(d['roles'])})" for ln, d in k["lanes"].items())
            L.append(f"  {k['kind']}: phases recorded in {k['launches']}/{k.get('path_launches', k['launches'])} "
                     f"launches, {k['ctas']}/{k.get('path_ctas', k['ctas'])} CTAs on the path; {lanes}")
            if any(r.get("issue") for r in k["rows"]):
                L.append("  " + MI.ISSUE_NOTE)
            width = 13 + _width([r["phase"] + MI.issue_mark(r) for r in k["rows"]], 10, 32)
            L.append(table_header(ov, "  lane    phase", width, f"{'µs':>9}{'full/n':>11}"))
            for r in k["rows"]:
                L.append(table_row(ov, f"  {r['lane']:<7} {r['phase']}{MI.issue_mark(r)}", width, r, f"{r['us']:9.2f}{_phase_support(r):>11}"))
    h = ov.get("hbm_idle")
    if h:
        if h.get("has_full_sample") is False and h.get("eligible_us"):
            L.append("hbm_idle_on_waits: unknown; no complete device sample inside a gap or individual wait.")
            return L
        channels = "read and write" if h.get("basis") == "read_and_write" else "read only (writes unknown)"
        L.append(f"hbm_idle_on_waits: {h['us']:.1f} µs ({h['pct_of_path'] or 0:.1f}% of path) with DRAM {channels} < "
                 f"{h['threshold_pct']:g}% while no compute span is recorded or the path waits, in {h['intervals']} intervals")
        if "full_bin_us" in h:
            L.append(f"  {h['full_bin_us']:.3f} µs in full bins after stamp margin; partial bins excluded.")
        if "covered_us" in h:
            L.append(f"  measured {h['covered_us']:.3f} of {h['eligible_us']:.3f} µs eligible. Low reads alone cannot establish HBM idle.")
        L.append(f"  of it no compute {h['no_compute_us']:.1f} µs, path waits {h['path_wait_us']:.1f} µs (both counted "
                 f"once); largest, with the path work before .. after:")
        for r in h["largest"]:
            rk = f"; GPUs dram_rd {_rk(r['ranks'])}" if r.get("ranks") else ""
            around = f"{r['before'] or '-'} .. {r['after'] or '-'}"
            dur = ["handoff" if x == f"handoff {r['before']} -> {r['after']}" else x for x in r["during"]]
            L.append(f"  {r['us']:8.1f} µs [{r['start']:.1f}, {r['end']:.1f}] {'; '.join(dur) or '-'}; {around}{rk}")
    return L


# ------------------------------------------------------------------------------------------- one launch


def launch_detail(m: Mapping, kernel: str, nth: Optional[int] = None, max_jobs: Optional[int] = None) -> dict:
    """One launch of ``kernel`` (kind without ``cu_``, or a node name) on the path (the longest, or the ``nth`` in
    path order): its path segments, counters over it, and per CTA row group (job) the CTA-level spans and, for CTAs
    with warp records, the phases per lane, each with counters (schema ``ctamap.launch/1``)."""
    w = MI.find_launch(m, kernel, nth)
    if w is None:
        raise KeyError(f"no launch of {kernel} on the path")
    t0, t1, name = w
    node = next(n for n in m["nodes"] if n["name"] == name)
    ov = Overlay(m)
    over = (lambda ivs: ov.over(ivs)) if ov else (lambda ivs: {"counters": {}})
    kof = {n["name"]: MI.kernel_of(n) for n in m["nodes"]}
    order = list(dict.fromkeys(s["node"] for s in m.get("path", []) if s["kind"] == "work"
                               and kof.get(s["node"]) == kof[name]))
    segs = []
    lengths = segments(m)  # waits summed over a loop are in here under their own name, and not in the work
    spans_of = segment_intervals(m)
    for name_s, ivs in {**spans_of, **{k: [] for k in lengths if k not in spans_of}}.items():
        parts = (name_s.rpartition(" (")[0] if name_s.startswith("wait ") else name_s).split(" ")
        if parts[-1] == name or (parts[0] == "handoff" and parts[1] == name) or (
                parts[0] == "producer-working" and parts[1] == name):
            segs.append({"segment": name_s, "us": lengths.get(name_s, round(_len(ivs), 3)), **over(ivs)})
    path = m.get("path", [])
    idx = [k for k, s in enumerate(path) if s["node"] == name]
    prev_s = next((path[k] for k in range(min(idx) - 1, -1, -1) if path[k]["node"] != name), None) if idx else None
    next_s = next((path[k] for k in range(max(idx) + 1, len(path)) if path[k]["node"] != name), None) if idx else None
    on_path = {s["cta"] for s in path if s["node"] == name}
    jobs = []
    cupti = MI.is_cupti_only(node)
    groups = [] if cupti else sorted(MI.cta_jobs(node), key=lambda j: min(j["ids"]))
    for index, j in enumerate(groups):
        ids = set(j["ids"])
        if max_jobs and index >= max_jobs and ids.isdisjoint(on_path):
            continue
        cs = [c for c in node.get("ctas", []) if c[0] in ids]
        spans = {"wait": [(c[2], c[3]) for c in cs if c[3] is not None and c[3] > c[2]],
                 "work": [(c[3], c[4] if c[4] is not None else c[5]) for c in cs],
                 "tail": [(c[4], c[5]) for c in cs if c[4] is not None and c[5] > c[4]]}
        cta_rows = []
        for ph, ivs in spans.items():
            ivs = [(a, b) for a, b in ivs if b is not None and a is not None and b >= a]
            if not ivs:
                continue
            ds = sorted(b - a for a, b in ivs)
            cta_rows.append({"phase": ph, "ctas": len(ivs), "us_median": round(median(ds), 3),
                             "us_max": round(ds[-1], 3), **over(ivs)})
        warp_ctas = [c for c in sorted(ids, key=lambda c: (c not in on_path, c)) if str(c) in (node.get("warps") or {})]
        lanes = []
        for index, c in enumerate(warp_ctas):
            if index >= 3 and c not in on_path:
                break
            for lane, d in phase_spans(node, c).items():
                lanes.append({"cta": c, "on_path": c in on_path, "lane": lane, "warps": d["warps"],
                              "roles": d["roles"],
                              "rows": [{"phase": ph, "issue": MI.issue_kind(node, ph), "start": round(a, 3), "us": round(b - a, 3),
                                        "warp_intervals": len(d["warp_intervals"][ph]), **over(d["warp_intervals"][ph])}
                                       for ph, a, b in d["spans"]]})
        jobs.append({"job": j["job"], "ctas": j["ctas"], "n": j["n"], "first_start": round(j["first_start"], 3),
                     "first_waited": None if j["first_waited"] is None else round(j["first_waited"], 3), "last_end": round(j["last_end"], 3),
                     "path_ctas": sorted(ids & on_path), "cta_spans": cta_rows, "warp_ctas": len(warp_ctas),
                     "lanes": lanes})
    sname = lambda s: None if s is None else f"{s['kind']} {s['node']}"  # noqa: E731
    return {"schema": "ctamap.launch/1", "node": name, "kind": node.get("kind", name), "grid": node.get("grid"),
            "ctas": MI.grid_ctas(node) if cupti else len(node.get("ctas", [])),
            "source": "cupti" if cupti else "stamp", "start": round(t0, 3), "end": round(t1, 3), "us": round(t1 - t0, 3),
            "launch_index": order.index(name) if name in order else None, "launches_on_path": len(order),
            "phase_flow": node.get("phase_flow"), "phase_clock": node.get("phase_clock"),
            "issue_phases": node.get("issue_phases"),
            "phases": node.get("phases", []), "roles": node.get("roles", []),
            "before": sname(prev_s), "after": sname(next_s), "segments": segs,
            "overlay": {**(ov.meta() if ov else {"labels": [], "gpus": 0}), "launch": over([(t0, t1)])},
            "jobs": jobs, "omitted_jobs": len(groups) - len(jobs)}


def render_launch(d: Mapping) -> str:
    ov = d["overlay"]
    grid = f"grid {d['grid']}, {d['ctas']} CTAs" if d["ctas"] is not None else "grid unknown"
    L = [f"schema: {d['schema']}",
         f"launch: {d['node']} ({d['kind']}), {grid}"
         f"{' (CUPTI interval only: no stamps, no CTA records; waits inside count as work)' if d.get('source') == 'cupti' else ''}"
         f", [{d['start']:.2f}, {d['end']:.2f}] "
         f"µs = {d['us']:.2f} µs; launch {d['launch_index']} of {d['launches_on_path']} of this kernel on the path",
         f"path around it: before {d['before'] or '-'}; after {d['after'] or '-'}",
         f"phases: {', '.join(d['phases'])}; roles: {', '.join(d['roles']) or '-'}"]
    if d.get("issue_phases"):
        L.append(f"phases stamped at submission: {MI.issue_text(d['issue_phases'])}; {MI.ISSUE_NOTE}")
    if not ov.get("labels"):
        L.append("counters: none in this map")
    else:
        L.extend(sample_notes(ov))
    W = _width([s["segment"] for s in d["segments"]] + ["whole launch (first start..last end)"], 30, 64)
    L.append("segments of this launch on the path (+ counters during them):")
    L.append(table_header(ov, "segment", W, f"{'µs':>9}"))
    for s in d["segments"]:
        L.append(table_row(ov, s["segment"], W, s, f"{s['us']:9.2f}"))
    L.append(table_row(ov, "whole launch (first start..last end)", W, ov.get("launch", {}), f"{d['us']:9.2f}"))
    if d.get("source") == "cupti":
        L.append("No CTA rows; stamp the kernel at Level 1 to see them.")
        return "\n".join(L)
    if d.get("omitted_jobs"):
        L.append(f"omitted {d['omitted_jobs']} non-path jobs by request")
    L.append("row groups (declared CTA jobs or recorded warp roles); CTA spans: wait = start..waited, work = "
             "waited..main (or end), tail = main..end; µs median [max] over the CTAs; counters over all of them:")
    for j in d["jobs"]:
        pc = f"; on the path: CTA {','.join(map(str, j['path_ctas']))}" if j["path_ctas"] else ""
        jn = j["job"] + (" (CTAs without warp records)" if j["job"] == "unrecorded" else "")
        release = "-" if j["first_waited"] is None else f"{j['first_waited']:.2f}"
        L.append(f"  job {jn} [CTAs {_cut(j['ctas'], 60)}] ({j['n']}): first start {j['first_start']:.2f}, first released "
                 f"{release}, last end {j['last_end']:.2f}{pc}")
        L.append(table_header(ov, "  cta span", 28, f"{'µs':>15}"))
        for r in j["cta_spans"]:
            L.append(table_row(ov, f"  {r['phase']} ({r['ctas']} CTAs)", 28, r,
                               f"{r['us_median']:7.2f} [{r['us_max']:5.2f}]"))
        for ln in j["lanes"]:
            L.append(f"    CTA {ln['cta']}{' (on the path)' if ln['on_path'] else ''} {ln['lane']} lane, "
                     f"{ln['warps']} warps ({'+'.join(ln['roles'])}); phase = previous mark .. its mark:")
            L.append(table_header(ov, "    phase      start", 28, f"{'µs':>9}{'full/n':>11}"))
            for r in ln["rows"]:
                L.append(table_row(ov, f"    {r['phase'] + MI.issue_mark(r):<10} {r['start']:.2f}", 28, r, f"{r['us']:9.2f}{_phase_support(r):>11}"))
    return "\n".join(L)

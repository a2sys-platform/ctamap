"""Clocks of several GPUs on one axis (µSmith Appendix H: "the map aligns them by fitting one latency to the matched
sends and receives").

Every GPU has its own %globaltimer. A matched pair is (send time on GPU a, receive time on GPU b), both raw ns on their
own clocks, of the same message. With one latency L for every pair and an offset k_r per GPU (raw clock of r =
reference + k_r), median(recv - send) over the pairs a -> b = L + k_b - k_a. ``fit_one_latency`` solves that by least
squares over all directed GPU pairs (k_ref = 0) and reports the median |residual| over every pair: the alignment error.

Where the pairs come from:

- ``pairs_from_phases``: a communication kernel stamps a phase right before it sends (``send_phase``) and, on the
  receiver, a phase when the data from GPU a arrived (``recv_phase.format(src=a)``, e.g. ``arrive0``); pairs are matched
  by (cta, warp) of the same node on both GPUs (the thread that sends chunk i on a is the thread that waits for chunk
  i on b). This is how the bundled all-reduce / send-recv examples do it.
- ``add_pairs``-style: any list of (send_ns, recv_ns) per ordered GPU pair you measured yourself.
"""
from __future__ import annotations

from statistics import median
from typing import Mapping, Optional, Sequence


def bound_stamp_offset(samples: Sequence[tuple]) -> dict:
    """Bound target-clock minus stamp-clock from stamps inside known target-clock intervals.

    Each tuple is (stamp_ns, kernel_start_ns, kernel_end_ns) for the same execution.
    A constant offset must satisfy every interval; an empty intersection is a failed
    calibration, not permission to choose a convenient least-squares offset.
    """
    if not samples or any(end < start for _, start, end in samples):
        raise ValueError("clock calibration needs valid enclosing intervals")
    lower = max(int(start) - int(stamp) for stamp, start, _ in samples)
    upper = min(int(end) - int(stamp) for stamp, _, end in samples)
    valid = lower <= upper
    offset = lower + (upper - lower) // 2 if valid else None
    return {"method": "stamp enclosed by same-execution kernel activity", "samples": len(samples),
            "lower_ns": lower, "upper_ns": upper, "offset_ns": offset,
            "error_bound_ns": max(offset - lower, upper - offset) if valid else None,
            "consistent": valid,
            "scope": "constant offset over calibration window; excludes CUPTI timestamp systematic error"}


def fit_clock_offset(a_to_b: Sequence[tuple], b_to_a: Sequence[tuple]) -> tuple:
    """(offset D of b's clock vs a's, one-way latency L) from matched (send, recv) pairs both ways:
    recv_b - send_a = L + D, recv_a - send_b = L - D (medians). Add -D to b's times to put them on a's clock."""
    if not a_to_b or not b_to_a:
        raise ValueError("pairs in both directions are needed")
    d1 = median(r - s for s, r in a_to_b)
    d2 = median(r - s for s, r in b_to_a)
    return (d1 - d2) / 2.0, (d1 + d2) / 2.0


def _reach(keys, ref) -> set:
    reach, changed = {ref}, True
    while changed:
        changed = False
        for a, b in keys:
            if (a in reach) != (b in reach):
                reach |= {a, b}
                changed = True
    return reach


def fit_one_latency(pairs: Mapping[tuple, Sequence[tuple]], ref: int = 0) -> dict:
    """One latency for every pair and one offset per GPU, least squares over the directed pairs' medians.
    Returns {"offset_ns": {rank: ns to ADD to that rank's raw times}, "latency_ns", "residual_mad_ns" (median |residual|
    over every pair after the fit), "pairs", "directed"}; ``latency_ns`` None when underdetermined or disconnected."""
    import numpy as np

    keys = [k for k, v in pairs.items() if v]
    ranks = sorted({a for a, _ in keys} | {b for _, b in keys} | {ref})
    idx = {r: i for i, r in enumerate(x for x in ranks if x != ref)}
    empty = {"offset_ns": {str(ref): 0.0}, "latency_ns": None, "residual_mad_ns": None, "pairs": 0,
             "directed": len(keys)}
    if not keys or not idx:
        return empty
    A = np.zeros((len(keys), len(idx) + 1))
    y = np.zeros(len(keys))
    for i, (a, b) in enumerate(keys):
        A[i, -1] = 1.0
        if b in idx:
            A[i, idx[b]] += 1.0
        if a in idx:
            A[i, idx[a]] -= 1.0
        y[i] = median(r_ - s_ for s_, r_ in pairs[(a, b)])
    reach = _reach(keys, ref)
    if np.linalg.matrix_rank(A) < A.shape[1] or reach != set(ranks):
        return {**empty, "why": "underdetermined" if reach == set(ranks) else "disconnected"}
    c, *_ = np.linalg.lstsq(A, y, rcond=None)
    lat = float(c[-1])
    k = {ref: 0.0, **{r: float(c[i]) for r, i in idx.items()}}
    res = [abs((r_ - s_) - (lat + k[b] - k[a])) for (a, b) in keys for s_, r_ in pairs[(a, b)]]
    bad = sum(1 for (a, b) in keys for s_, r_ in pairs[(a, b)] if (r_ - k[b]) < (s_ - k[a]))
    return {"offset_ns": {str(r): round(-v, 1) + 0.0 for r, v in sorted(k.items())}, "latency_ns": round(lat, 1),
            "residual_mad_ns": round(median(res), 1) if res else None, "pairs": len(res), "directed": len(keys),
            "recv_before_send": bad}


def fit_rank_offsets(pairs: Mapping[tuple, Sequence[tuple]], ref: int = 0) -> dict:
    """Pairwise variant: each GPU pair's offset from two-way pairs (one-way pairs use the median latency of the two-way
    fits), then least squares over all pairs. ``triangle_ns``: each pair's residual. Reported next to
    ``fit_one_latency`` as a check of the one-latency model."""
    import numpy as np

    ranks = sorted({a for a, _ in pairs} | {b for _, b in pairs})
    D, L, how = {}, {}, {}
    for a in ranks:
        for b in ranks:
            if a < b and pairs.get((a, b)) and pairs.get((b, a)):
                D[(a, b)], L[(a, b)] = fit_clock_offset(pairs[(a, b)], pairs[(b, a)])
                how[(a, b)] = "both"
    lat = median(L.values()) if L else None
    if lat is not None:
        for a in ranks:
            for b in ranks:
                if a < b and (a, b) not in D:
                    if pairs.get((a, b)):
                        D[(a, b)] = median(r - s for s, r in pairs[(a, b)]) - lat
                        how[(a, b)] = "a->b"
                    elif pairs.get((b, a)):
                        D[(a, b)] = lat - median(r - s for s, r in pairs[(b, a)])
                        how[(a, b)] = "b->a"
    idx = {r: i for i, r in enumerate(x for x in ranks if x != ref)}
    off = {ref: 0.0}
    if D and idx:
        A = np.zeros((len(D), len(idx)))
        y = np.zeros(len(D))
        for k, ((a, b), d) in enumerate(D.items()):
            if b in idx:
                A[k, idx[b]] += 1.0
            if a in idx:
                A[k, idx[a]] -= 1.0
            y[k] = d
        c, *_ = np.linalg.lstsq(A, y, rcond=None)
        reach = _reach(list(D), ref)
        for r, i in idx.items():
            if r in reach:
                off[r] = -float(c[i])
    tri = {f"{a}-{b}": round(d - (off[a] - off[b]), 1) for (a, b), d in D.items() if a in off and b in off}
    return {"offset_ns": {str(r): round(v, 1) for r, v in sorted(off.items())},
            "latency_ns": {f"{a}-{b}": round(v, 1) for (a, b), v in L.items()},
            "latency_median_ns": None if lat is None else round(lat, 1),
            "pair_fit": {f"{a}-{b}": h for (a, b), h in how.items()},
            "triangle_ns": tri, "triangle_max_abs_ns": max((abs(v) for v in tri.values()), default=None),
            "pairs": {f"{a}-{b}": len(v) for (a, b), v in pairs.items()}}


def pairs_from_phases(sets: Mapping[int, object], send_phase: str = "sent", recv_phase: str = "arrive{src}",
                      nodes: Optional[Sequence[str]] = None) -> dict:
    """Matched (send, recv) raw ns per ordered rank pair (a, b) from stamped communication kernels. ``sets``: rank ->
    ``record.StampSet`` of the same launches (same node names), parsed WITHOUT offsets. On rank a the warp stamps
    ``send_phase`` before it sends; on rank b the same (cta, warp) of the same node stamps ``recv_phase`` with
    ``{src}`` = a when a's data arrived."""
    ranks = sorted(sets)
    ref = sets[ranks[0]]
    want = set(nodes) if nodes is not None else None
    out: dict = {}
    for r in ranks:
        if [s.name for s in sets[r].layout.slots] != [s.name for s in ref.layout.slots]:
            raise ValueError(f"rank {r}: its launches differ from rank {ranks[0]}'s (same step, same layout needed)")
    for j, sl in enumerate(ref.layout.slots):
        if want is not None and sl.name not in want:
            continue
        phases = sl.all_phases
        if send_phase not in phases:
            continue
        ks = phases.index(send_phase)
        idx = {}
        for r in ranks:
            st = sets[r]
            if st.layout.slots[j].name != sl.name:
                raise ValueError(f"rank {r}: node {j} is {st.layout.slots[j].name}, rank {ranks[0]} has {sl.name}")
            idx[r] = {(x.cta, w.warp): w for x in st.ctas[j] for w in x.warps}
        for a in ranks:
            name = recv_phase.format(src=a)
            if name not in phases:
                continue
            kr = phases.index(name)
            for b in ranks:
                if a == b:
                    continue
                for key, wa in idx[a].items():
                    wb = idx[b].get(key)
                    if wb is None:
                        continue
                    ts, tr = wa.t[ks], wb.t[kr]
                    if ts is None or tr is None:
                        continue
                    out.setdefault((a, b), []).append((int(round(ts)) + sets[a].origin_ns,
                                                       int(round(tr)) + sets[b].origin_ns))
    return out


def axis_shift_us(origins_ns: Mapping[int, int], offsets_ns: Mapping[int, float], rank: int) -> float:
    """µs to add to rank ``rank``'s map times (relative to its own origin) to put them on the shared axis whose 0 is
    the median rank's origin after the offsets."""
    o0 = min(int(o) for o in origins_ns.values())  # integer differences first (raw clocks are ~1e18 ns)
    al = {r: float(int(o) - o0) + float(offsets_ns.get(r, 0.0)) for r, o in origins_ns.items()}
    ref = median(al.values())
    return round((al[rank] - ref) / 1000.0, 3)


def arrival_skew(sets: Mapping[int, object], offsets_ns: Mapping[int, float], phase: str = "sent") -> list:
    """Per stamped communication node: each rank's arrival (median over its warps of ``phase``) on the reference clock,
    the last and first rank, and the spread (µs): a late rank holds every rank."""
    ranks = sorted(sets)
    ref = sets[ranks[0]]
    out = []
    for j, sl in enumerate(ref.layout.slots):
        if phase not in sl.all_phases:
            continue
        k = sl.all_phases.index(phase)
        arr = {}
        for r in ranks:
            st = sets[r]
            base = float(st.origin_ns - ref.origin_ns) + offsets_ns.get(r, 0.0)
            ts = [w.t[k] + base for x in st.ctas[j] for w in x.warps if w.t[k] is not None]
            if ts:
                arr[r] = median(ts)
        if len(arr) < 2:
            continue
        last, first = max(arr, key=arr.get), min(arr, key=arr.get)
        out.append({"node": sl.name, "last_rank": last, "first_rank": first,
                    "spread_us": round((arr[last] - arr[first]) / 1000.0, 3),
                    "arrive_us": {str(r): round(v / 1000.0, 3) for r, v in sorted(arr.items())}})
    return out

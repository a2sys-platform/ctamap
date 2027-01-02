"""Communication waits from marks outside poll loops (docs/instrumenting-kernels.md, "Communication kernels").

A communication kernel's warp stamps, never inside a spin or poll loop:

- ``sent``      its data is out: after the warp issued its last store to the peers (in a chunk loop: the last one);
- ``wait``      optional: right before its first poll (default: ``sent``, for a kernel that polls right after sending);
- ``received``  everything it waits for has arrived: right after the poll loop exits for all peers (chunk loop: the
                last one).

Matching: warp (cta, w) of a node on GPU b waits for the data that warp (cta, w) of the same node sends on every other
GPU (striped one-shot all-reduce / all-gather). One such (node, cta, warp) is an *event*; every GPU has its sent,
wait and received time for it.

Model: a receiver completes when the LAST peer's data has landed, so on the common axis
``received_b = max over a != b of sent_a + L + poll``, L the one-way transit, poll the time until the next pass of the
receiver's poll loop sees it. ``fit_last_sender`` fits one latency (transit + poll) and one clock offset per GPU to
that, iterating the choice of the last sender to a fixed point (µSmith Appendix H fits one latency to matched sends and
receives; here the receive side is the end of the gather, not a per-peer stamp inside the poll loop, which slowed the
polling it measured). ``split`` then cuts each receiver's wait [wait, received] into

- **skew**: [wait, sent of the last peer] while the last peer had not yet sent: real lateness of that GPU;
- **handoff**: [max(wait, last peer's sent), received]: transit + poll after the last peer sent.

The floor of the handoff is the fitted L (median over receivers that waited); a clock-free bound is the smallest
``received - wait`` over the GPUs on their own clocks (the last sender itself waits at most L).

This module depends on numpy only and works on plain arrays, so a runtime with its own record format can vendor it.
"""
from __future__ import annotations

from statistics import median
from typing import Mapping, Optional, Sequence

import numpy as np

MODEL = "received = last peer's sent + one latency (transit + poll); offsets per GPU (marks outside poll loops)"
PHASES = ("sent", "wait", "received")


class Events:
    """One node's matched events. ``keys`` [n]; ``S``, ``W``, ``G`` float64 [n, R]: sent / wait / received in ns
    relative to the reference GPU's origin (own clock: ``origin_r - origin_ref + t``), NaN where not stamped;
    ``ranks`` the R GPUs in column order; ``E`` [n, R] the event's CTA end (own clock, same units) or NaN."""

    def __init__(self, name: str, ranks: Sequence[int], keys, S, W, G, E=None):
        self.name, self.ranks, self.keys = name, list(ranks), np.asarray(keys)
        self.S, self.W, self.G = (np.asarray(x, dtype=np.float64) for x in (S, W, G))
        self.E = np.full_like(self.S, np.nan) if E is None else np.asarray(E, dtype=np.float64)

    def __len__(self) -> int:
        return len(self.keys)


def events(name: str, cols: Mapping[int, tuple], origins: Mapping[int, int], ref: Optional[int] = None) -> Events:
    """``cols``: rank -> (keys int [m], sent [m], wait [m] or None, received [m][, cta end [m]]), times in ns from that
    rank's own origin (NaN: not stamped); ``origins``: rank -> raw ns of that origin. Keeps the keys every rank has."""
    ranks = sorted(cols)
    ref = ranks[0] if ref is None else ref
    common = None
    for r in ranks:
        k = np.asarray(cols[r][0])
        common = np.unique(k) if common is None else np.intersect1d(common, k)
    n, R = len(common), len(ranks)
    S, W, G, E = (np.full((n, R), np.nan) for _ in range(4))
    for i, r in enumerate(ranks):
        c = cols[r]
        k = np.asarray(c[0])
        o = np.argsort(k, kind="stable")
        pos = o[np.searchsorted(k[o], common)]
        base = float(int(origins[r]) - int(origins[ref]))
        S[:, i] = base + np.asarray(c[1], dtype=np.float64)[pos]
        G[:, i] = base + np.asarray(c[3], dtype=np.float64)[pos]
        W[:, i] = S[:, i] if c[2] is None else base + np.asarray(c[2], dtype=np.float64)[pos]
        if len(c) > 4 and c[4] is not None:
            E[:, i] = base + np.asarray(c[4], dtype=np.float64)[pos]
    W = np.where(np.isnan(W), S, W)
    return Events(name, ranks, common, S, W, G, E)


def _complete(ev: Events) -> np.ndarray:
    return np.all(np.isfinite(ev.S) & np.isfinite(ev.G), axis=1)


def _last_other(A: np.ndarray):
    """Per row and column b: (max over a != b of A[:, a], its column)."""
    n, R = A.shape
    o = np.argsort(-A, axis=1, kind="stable")
    t1, t2 = o[:, 0], o[:, 1]
    rows = np.arange(n)
    a1, a2 = A[rows, t1], A[rows, t2]
    cols = np.arange(R)[None, :]
    star = np.where(cols == t1[:, None], t2[:, None], t1[:, None])
    val = np.where(cols == t1[:, None], a2[:, None], a1[:, None])
    return val, star


def _lstsq(d_med: Mapping[tuple, float], ranks: Sequence[int], ref: int, prior: Optional[float] = None):
    """d_ab = L + k'_b - k'_a (k'_r: raw clock of r minus the reference), least squares with k'_ref = 0. When the
    pairs do not determine L and every offset (e.g. one GPU is the last sender of every call: its offset and L are
    confounded), ``prior`` (ns) adds the equation L = prior; without it (None, None)."""
    keys = sorted(d_med)
    others = [r for r in ranks if r != ref]
    idx = {r: i for i, r in enumerate(others)}
    A = np.zeros((len(keys), len(others) + 1))
    y = np.zeros(len(keys))
    for i, (a, b) in enumerate(keys):
        A[i, -1] = 1.0
        if b in idx:
            A[i, idx[b]] += 1.0
        if a in idx:
            A[i, idx[a]] -= 1.0
        y[i] = d_med[(a, b)]
    if np.linalg.matrix_rank(A) < A.shape[1]:
        if prior is None:
            return None, None
        A = np.vstack([A, np.eye(1, A.shape[1], A.shape[1] - 1)])
        y = np.append(y, float(prior))
        if np.linalg.matrix_rank(A) < A.shape[1]:
            return None, None
    c, *_ = np.linalg.lstsq(A, y, rcond=None)
    return float(c[-1]), {ref: 0.0, **{r: float(c[i]) for r, i in idx.items()}}


def fit_last_sender(evs: Sequence[Events], ref: Optional[int] = None, max_iter: int = 12,
                    wait_frac: float = 0.5, latency_prior_ns: Optional[float] = None) -> dict:
    """One latency + one offset per GPU from ``sent`` / ``received`` alone (see the module docstring).

    Each round: put every GPU on the common axis with the current offsets, take per event and receiver b the last
    sender a* among the others, keep the receivers that started waiting before a*'s data could land (``wait_b <
    sent_a* + wait_frac * L``: a receiver that came later measures its own poll, not the transit), and fit
    ``received_b - sent_a* = L + k'_b - k'_a*`` by least squares over the directed pairs' medians. Start: offsets from
    the medians of ``received_r - received_ref`` (all receivers finish within about one L of each other). Stop when
    no a* changes. Returns {"offset_ns": {rank: ns to ADD to that rank's raw times}, "latency_ns", "residual_mad_ns",
    "pairs", "directed", "iterations", "flips" (a* changes per round), "kept_frac", "last_rank_agree" (share of events
    where the GPU with the smallest received - wait on its own clock is the last sender on the aligned axis),
    "recv_before_send"}. When one GPU is the last sender of every call its offset and L are not separable:
    ``latency_prior_ns`` (e.g. a measured transit + poll floor) then fixes L ("latency_from_prior": True); without it
    the fit returns ``latency_ns`` None with "why": "underdetermined"."""
    evs = [e for e in evs if len(e)]
    if not evs:
        return {"model": MODEL, "latency_ns": None, "offset_ns": {}, "why": "no events"}
    ranks = evs[0].ranks
    if any(e.ranks != ranks for e in evs):
        raise ValueError("events of different GPU sets")
    ref = ranks[0] if ref is None else ref
    S = np.concatenate([e.S for e in evs])
    W = np.concatenate([e.W for e in evs])
    G = np.concatenate([e.G for e in evs])
    ok = np.all(np.isfinite(S) & np.isfinite(G), axis=1)
    S, W, G = S[ok], W[ok], G[ok]
    n, R = S.shape
    if n == 0 or R < 2:
        return {"model": MODEL, "latency_ns": None, "offset_ns": {}, "why": "no complete events"}
    iref = ranks.index(ref)
    k = -np.median(G - G[:, [iref]], axis=0)  # ns to add per column
    L = None
    prev = None
    flips = []
    from_prior = False
    it = 0
    rk = np.asarray(ranks)
    for it in range(1, max_iter + 1):
        A = S + k[None, :]
        last, star = _last_other(A)
        Gc = G + k[None, :]
        if L is None:
            L = float(np.median(Gc - last))
        keep = (W + k[None, :]) < last + wait_frac * L
        if prev is not None:
            flips.append(int(np.sum(star != prev)))
        if prev is not None and flips[-1] == 0:
            break
        prev = star
        d = G - S[np.arange(n)[:, None], star]  # raw-unit difference received_b - sent_a*
        dm = {}
        for b in range(R):
            sel = keep[:, b]
            if not sel.any():
                continue
            sa, db = star[sel, b], d[sel, b]
            for a in np.unique(sa):
                dm[(int(rk[a]), int(rk[b]))] = float(np.median(db[sa == a]))
        L_new, kp = _lstsq(dm, ranks, ref)
        if L_new is None and latency_prior_ns is not None:
            L_new, kp = _lstsq(dm, ranks, ref, latency_prior_ns)
            from_prior = L_new is not None
        if L_new is None:
            return {"model": MODEL, "latency_ns": None, "offset_ns": {}, "why": "underdetermined",
                    "iterations": it}
        L = L_new
        k = -np.asarray([kp[r] for r in ranks])
    A = S + k[None, :]
    last, star = _last_other(A)
    keep = (W + k[None, :]) < last + wait_frac * L
    Gc = G + k[None, :]
    res = np.abs((Gc - last) - L)[keep]
    bad = int(np.sum((Gc - last)[keep] < 0))
    own = G - W
    clockfree_last = np.argmin(own, axis=1)
    aligned_last = np.argmax(A, axis=1)
    dirs = {(int(rk[star[i, b]]), int(rk[b])) for i, b in zip(*np.nonzero(keep))}
    return {"model": MODEL, "offset_ns": {str(r): round(float(v), 1) + 0.0 for r, v in zip(ranks, k)},
            "latency_ns": round(float(L), 1), "residual_mad_ns": round(float(np.median(res)), 1) if len(res) else None,
            "pairs": int(keep.sum()), "directed": len(dirs), "events": int(n), "iterations": it, "flips": flips,
            "kept_frac": round(float(keep.mean()), 4), "recv_before_send": bad,
            "last_rank_agree": round(float(np.mean(clockfree_last == aligned_last)), 4),
            **({"latency_from_prior": True} if from_prior else {}),
            "clockfree_min_wait_ns": round(float(np.median(np.min(own, axis=1))), 1)}


def offsets_array(ev: Events, offset_ns: Mapping) -> np.ndarray:
    return np.asarray([float(offset_ns.get(str(r), offset_ns.get(r, 0.0))) for r in ev.ranks])


def split(ev: Events, offset_ns: Mapping) -> dict:
    """Per event (rows) and GPU (columns), ns: ``skew`` (waiting while the last peer had not sent), ``handoff``
    (transit + poll after it sent), ``wait`` (received - wait, own clock), ``late`` (the last peer's GPU), ``lateness``
    (sent_r minus the median GPU's sent: how late GPU r sent)."""
    k = offsets_array(ev, offset_ns)
    A, Wc, Gc = ev.S + k, ev.W + k, ev.G + k
    last, star = _last_other(A)
    wait = ev.G - ev.W
    skew = np.clip(last - Wc, 0.0, None)
    skew = np.minimum(skew, np.clip(wait, 0.0, None))
    handoff = np.clip(wait, 0.0, None) - skew
    lateness = A - np.median(A, axis=1, keepdims=True)
    return {"skew": skew, "handoff": handoff, "wait": wait, "late": np.asarray(ev.ranks)[star],
            "lateness": lateness}


def _r(x, nd=3):
    return None if x is None or x != x else round(float(x), nd)


def node_facts(ev: Events, offset_ns: Mapping, latency_ns: Optional[float] = None) -> dict:
    """Facts of one communication node, in µs: per GPU the median wait split (skew / handoff), how late it sent
    (median over events, vs the median GPU), how often it was the last sender; the latest GPU; the floors."""
    ok = _complete(ev)
    if not ok.any():
        return {"node": ev.name, "events": 0}
    sp = split(ev, offset_ns)
    out = {"node": ev.name, "events": int(ok.sum()), "per_rank": {}}
    late_counts = {}
    k = offsets_array(ev, offset_ns)
    A = (ev.S + k)[ok]
    last_sender = np.asarray(ev.ranks)[np.argmax(A, axis=1)]
    for i, r in enumerate(ev.ranks):
        late_counts[str(r)] = int(np.sum(last_sender == r))
        out["per_rank"][str(r)] = {
            "wait_us": _r(np.median(sp["wait"][ok, i]) / 1000.0),
            "skew_us": _r(np.median(sp["skew"][ok, i]) / 1000.0),
            "handoff_us": _r(np.median(sp["handoff"][ok, i]) / 1000.0),
            "lateness_us": _r(np.median(sp["lateness"][ok, i]) / 1000.0)}
    lat = {r: v["lateness_us"] for r, v in out["per_rank"].items()}
    late_rank = max(lat, key=lambda r: lat[r])
    out["late_rank"] = int(late_rank)
    out["late_us"] = lat[late_rank]  # how much later than the median GPU it sent (median over events)
    out["last_sender_counts"] = late_counts
    out["spread_us"] = _r(float(np.median(A.max(axis=1) - A.min(axis=1))) / 1000.0)
    out["floor"] = {"transit_poll_us": _r(None if latency_ns is None else latency_ns / 1000.0),
                    "clockfree_min_wait_us": _r(float(np.median(np.min(sp["wait"][ok], axis=1))) / 1000.0)}
    return out


def cta_split(ev: Events, offset_ns: Mapping, rank: int, cta_of_key) -> dict:
    """For GPU ``rank``: per CTA (``cta_of_key(keys)`` -> cta ids) the split of its last-receiving warp, ns:
    {cta: {"skew", "handoff", "end_minus_received", "received_minus_wait", "late_rank"}} (own-clock deltas, so a map
    with another origin can place them from the CTA's end). Needs ``E`` (CTA end) for ``end_minus_received``."""
    i = ev.ranks.index(rank)
    sp = split(ev, offset_ns)
    ctas = np.asarray(cta_of_key(ev.keys))
    out = {}
    g = ev.G[:, i]
    for c in np.unique(ctas):
        rows = np.nonzero((ctas == c) & np.isfinite(g))[0]
        if not len(rows):
            continue
        j = rows[np.argmax(g[rows])]
        e = ev.E[j, i]
        out[int(c)] = {"skew": float(sp["skew"][j, i]), "handoff": float(sp["handoff"][j, i]),
                       "received_minus_wait": float(sp["wait"][j, i]),
                       "end_minus_received": None if e != e else float(e - g[j]),
                       "late_rank": int(sp["late"][j, i])}
    return out


def can_split(c: Mapping) -> bool:
    return c.get("end_minus_received") is not None and c["end_minus_received"] >= 0


def split_path(doc: dict, node: str, ctas: Mapping[int, Mapping]) -> int:
    """Cut the path's ``work`` on ``node`` (µs, forward order) into work (send) / skew / handoff / work (after the gather),
    from ``cta_split`` rows of this GPU. The times are counted back from the CTA's own end: its work can be in several
    pieces, with marked waits between them. Returns how many CTAs were cut; recompute the totals with ``retotal``."""
    path = doc.get("path", [])
    ends = {(nd["name"], c[0]): c[5] for nd in doc.get("nodes", []) if nd.get("name") == node for c in nd.get("ctas", [])}
    out, done = [], set()
    for s in path:
        key = int(s.get("cta", -1))
        c = ctas.get(key) if s.get("node") == node and s.get("kind") == "work" else None
        # Keep the measured interval, not an impossible receive after its end.
        if c is None or not can_split(c) or float(s["end"]) < float(s["start"]):
            out.append(s)
            continue
        e, ws = float(s["end"]), float(s["start"])
        recv = float(ends.get((node, key)) or max(float(x["end"]) for x in path if x.get("node") == node
                                                  and x.get("cta") == s["cta"])) - c["end_minus_received"] / 1000.0
        w0 = recv - c["received_minus_wait"] / 1000.0
        sk = w0 + min(c["skew"] / 1000.0, recv - w0)
        w0, sk, recv = (min(max(x, ws), e) for x in (w0, sk, recv))
        base = {"node": s["node"], "cta": s["cta"]}
        prod = [node, key]
        send = dict(base, kind="work", start=round(ws, 3), end=round(w0, 3), part="send")
        after = dict(base, kind="work", start=round(recv, 3), end=round(e, 3), part="after_receive")
        waits = [dict(base, kind="skew", start=round(w0, 3), end=round(sk, 3), producer=prod,
                      producer_rank=c["late_rank"]),
                 dict(base, kind="handoff", start=round(sk, 3), end=round(recv, 3), producer=prod,
                      producer_rank=c["late_rank"], transit=True)]
        waits = [x for x in waits if x["end"] > x["start"]]
        if not waits and w0 >= e:
            segs = [send]
        elif not waits and recv <= ws:
            segs = [after]
        else:
            segs = [send, *waits, after]
        for k in ("wait_producer", "early"):
            if k in s:
                segs[0][k] = s[k]
        for k in ("inner", "maybe"):  # never more than the parts have: the rest was in the skew and the handoff
            rest = [list(x) for x in s.get(k, ())]
            for part in sorted({id(x): x for x in (send, after) if x in segs}.values(),
                               key=lambda x: x["start"] - x["end"]):
                room = part["end"] - part["start"] - sum(x[1] for x in part.get("inner", ()))
                for x in rest:
                    us = round(min(x[1], room), 3)
                    if us > 0:
                        part.setdefault(k, []).append([x[0], us, *x[2:]])
                        x[1] -= us
                        room -= us
        out.extend(segs)
        done.add(key)
    doc["path"] = out
    return len(done)


def retotal(doc: dict) -> None:
    """Recompute ``totals_us`` and ``by_kind_us`` of a map from its path list."""
    kinds = {nd["name"]: nd.get("kind", nd["name"]) for nd in doc.get("nodes", [])}
    tot, by = {}, {}
    for s in doc.get("path", []):
        d = by.setdefault(kinds.get(s["node"], s["node"]), {})
        waited = sum(float(i[1]) for i in s.get("inner", ()))  # waits summed over a loop: inside a work segment
        for k, dur in ((s["kind"], float(s["end"]) - float(s["start"]) - waited), ("wait", waited)):
            if k != "wait" or dur or s["kind"] == "wait":
                tot[k] = tot.get(k, 0.0) + dur
                d[k] = d.get(k, 0.0) + dur
        if s.get("wait_producer"):
            tot["wait_producer"] = tot.get("wait_producer", 0.0) + float(s["wait_producer"])
            d["wait_producer"] = d.get("wait_producer", 0.0) + float(s["wait_producer"])
    doc["totals_us"] = {k: round(v, 3) for k, v in tot.items()}
    doc["by_kind_us"] = {k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in
                         sorted(by.items(), key=lambda kv: -sum(x for kk, x in kv[1].items() if kk != "wait_producer"))}


def compare_offsets(a: Mapping, b: Mapping) -> dict:
    """Per GPU |a - b| of two offset dicts (ns), and the max."""
    d = {r: round(abs(float(a[r]) - float(b[r])), 1) for r in a if r in b}
    return {"per_rank_ns": d, "max_ns": max(d.values()) if d else None}


def split_half(evs: Sequence[Events], fit=fit_last_sender, **kw) -> dict:
    """Stability: the fit on even vs odd events (per node), per GPU |offset difference| (ns)."""
    ev0 = [Events(e.name, e.ranks, e.keys[0::2], e.S[0::2], e.W[0::2], e.G[0::2], e.E[0::2]) for e in evs]
    ev1 = [Events(e.name, e.ranks, e.keys[1::2], e.S[1::2], e.W[1::2], e.G[1::2], e.E[1::2]) for e in evs]
    f0, f1 = fit(ev0, **kw), fit(ev1, **kw)
    return {"halves": [f0.get("offset_ns"), f1.get("offset_ns")], **compare_offsets(f0.get("offset_ns") or {},
                                                                                     f1.get("offset_ns") or {})}


__all__ = ["Events", "events", "fit_last_sender", "split", "node_facts", "cta_split", "split_path", "can_split", "retotal",
           "compare_offsets", "split_half", "median"]

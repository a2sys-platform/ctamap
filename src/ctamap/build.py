"""From collected data to map documents (CPU only). ``Session.build`` and ``ctamap build`` call these.

One GPU::

    m = build_map(layout, raw, graph=Graph.chain(layout.names), cupti={"scale": (t0, t1)}, ...)

Several GPUs (clocks aligned by one latency fitted to matched sends / receives)::

    maps = build_maps({0: (layout, raw0), 1: (layout, raw1)}, graph)

Communication kernels that stamp ``sent`` / ``received`` (docs/instrumenting-kernels.md "Communication kernels")
align the clocks from those marks alone (``comm.fit_last_sender``) and get their path work split into work / skew
(waiting for a late GPU) / handoff (transit + poll); maps of kernels that stamp per-peer ``arrive<src>`` (older
instrumentation) still align from the per-peer pairs (``send_phase`` / ``recv_phase``).
"""
from __future__ import annotations

from typing import Mapping, Optional, Sequence

import numpy as np

from . import clocks as C
from . import comm as CC
from . import info as MI
from .graph import Graph, infer
from .mapjson import build_map as _doc
from .record import Layout, cupti_offset, fill_unstamped, parse, rebase
from .walk import walk


def _cupti_fill(st, layout: Layout, cupti: Optional[Mapping]) -> Optional[dict]:
    if not cupti:
        return None
    nt = {layout.index(k): (int(a), int(b)) for k, (a, b) in cupti.items() if k in layout.names}
    try:
        off, mad, n = cupti_offset(st, nt)
    except ValueError:
        return {"error": "no stamped launch has a CUPTI interval: cannot place the unstamped ones"}
    filled = fill_unstamped(st, nt, off)
    shift = rebase(st)  # a CUPTI-only kernel before the first stamped CTA becomes the step start
    return {"offset_ns": round(off, 1), "mad_ns": round(mad, 1), "matched": n, "filled": len(filled),
            "rebased_ns": shift}


def build_map(layout: Layout, raw: Sequence[int], graph: Optional[Graph] = None, kinds: Optional[Sequence] = None,
              meta: Optional[Mapping] = None, cupti: Optional[Mapping] = None, counters: Optional[Mapping] = None,
              perturbation: Optional[Mapping] = None, comm: Sequence[str] = (), offset_ns: float = 0.0,
              slot_gap_ns: float = 2000.0, warp_ctas: str = "path", extra: Optional[Mapping] = None,
              comm_split: Optional[Mapping] = None) -> dict:
    """``raw``: the stamp buffer words of one replay. ``cupti``: node -> (start, end) ns of the SAME replay on CUPTI's
    clock (places unstamped launches; Level 0). ``counters``: ``counters.Timeline.strips(...)`` output or
    ``align.strips_on_map`` output. ``perturbation``: ``perturb.compare`` output. ``comm``: names of communication
    launches (not compute for the no-compute bands). ``comm_split``: launch -> its CTAs
    whose peer waits are split later, from the records of every GPU (``build_maps``)."""
    st = parse(raw, layout, offset_ns=offset_ns)
    cinfo = _cupti_fill(st, layout, cupti)
    g = graph if graph is not None else infer(layout.names)
    if list(g.names) != list(layout.names):
        raise ValueError("graph nodes must match the stamp layout in order")
    p = walk(g, st.ctas, slot_gap_ns=slot_gap_ns, slots=layout.slots,
             comm={layout.index(n): set(c) for n, c in (comm_split or {}).items()})
    ext = dict(extra or {})
    if perturbation:
        ext["perturbation"] = dict(perturbation)
    if cinfo:
        ext["cupti"] = cinfo
    m = _doc(g, st, p, kinds=kinds, meta=meta, counters=counters, warp_ctas=warp_ctas, extra=ext)
    cs = set(comm)
    for n in m["nodes"]:
        if n["name"] in cs:
            n["comm"] = True
    m["_origin_ns"] = st.origin_ns  # raw %globaltimer of the map's 0 (dropped by save if you like; used by builders)
    return m


WARP_KEYS = 4096  # an event is (CTA, warp): more than any block has warps


def comm_slots(layout: Layout) -> list:
    """Indices of the launches that stamp both ``sent`` and ``received``."""
    return [j for j, sl in enumerate(layout.slots) if "sent" in sl.phases and "received" in sl.phases]


def comm_events(sets: Mapping[int, object]) -> list:
    """One ``comm.Events`` per launch with sent / received marks, keyed by (cta, warp) across GPUs."""
    ranks = sorted(sets)
    ref = sets[ranks[0]]
    out = []
    for j in comm_slots(ref.layout):
        sl = ref.layout.slots[j]
        ph = sl.all_phases
        ks, kr = ph.index("sent"), ph.index("received")
        kw = ph.index("wait") if "wait" in ph else None
        cols = {}
        for r in ranks:
            st = sets[r]
            keys, S, Wt, G, E = [], [], [], [], []
            for x in st.ctas[j]:
                for w in x.warps:
                    if w.t[ks] is None or w.t[kr] is None:
                        continue
                    keys.append(x.cta * WARP_KEYS + w.warp)
                    S.append(w.t[ks])
                    G.append(w.t[kr])
                    Wt.append(w.t[kw] if kw is not None and w.t[kw] is not None else w.t[ks])
                    E.append(x.e)
            cols[r] = (np.asarray(keys, dtype=np.int64), np.asarray(S, dtype=float), np.asarray(Wt, dtype=float),
                       np.asarray(G, dtype=float), np.asarray(E, dtype=float))
        ev = CC.events(sl.name, cols, {r: sets[r].origin_ns for r in ranks}, ref=ranks[0])
        ev.warps = WARP_KEYS - 1
        if len(ev):
            out.append(ev)
    return out


def comm_docs(evs: list, ranks, latency_prior_ns: Optional[float] = None) -> tuple:
    """(fit, per-rank docs) of the comm analysis: the clock fit from the marks, per launch the facts, per rank the
    CTA rows that split its path (``comm.split_path``) and its ``skew`` list."""
    fit = CC.fit_last_sender(evs, latency_prior_ns=latency_prior_ns)
    offs = fit.get("offset_ns") or {}
    if fit.get("latency_ns") is None:
        return fit, {}
    facts = {e.name: CC.node_facts(e, offs, fit["latency_ns"]) for e in evs}
    docs = {}
    for r in ranks:
        rows, skew = {}, []
        for e in evs:
            rows[e.name] = CC.cta_split(e, offs, r, lambda k, nw=e.warps: np.asarray(k) // (nw + 1))
            f = facts[e.name]
            if not f.get("events"):
                continue
            pr = f["per_rank"].get(str(r), {})
            skew.append({"node": e.name, "late_rank": f["late_rank"], "late_us": f["late_us"],
                         "spread_us": f["spread_us"], "last_rank": f["late_rank"],
                         "skew_us": pr.get("skew_us"), "handoff_us": pr.get("handoff_us"), "wait_us": pr.get("wait_us"),
                         "lateness_us": pr.get("lateness_us"), "floor": f["floor"],
                         "last_sender_counts": f["last_sender_counts"]})
        docs[r] = {"rows": rows, "skew": skew}
    return fit, docs


def apply_comm(m: dict, doc: Mapping, clock: Mapping) -> int:
    """Split one GPU's map: each comm launch's path work into work / skew / handoff (transit + poll); totals
    recomputed; ``m["skew"]`` = per comm launch this GPU's wait split and the late GPU; ``m["comm"]`` = the model."""
    n = 0
    for name, rows in doc.get("rows", {}).items():
        n += CC.split_path(m, name, rows)
    CC.retotal(m)
    m["skew"] = list(doc.get("skew", []))
    m["comm"] = {"model": CC.MODEL, "split_segments": n,
                 "clock": {k: clock.get(k) for k in ("latency_ns", "residual_mad_ns", "pairs", "events", "iterations",
                                                     "last_rank_agree", "clockfree_min_wait_ns", "latency_from_prior")
                           if clock.get(k) is not None},
                 "kinds": "work = push / reduce; skew = waiting while the last peer had not sent (real lateness of "
                          "that GPU); handoff (transit) = transit + poll after the last peer sent; floor = "
                          "clock.latency_ns"}
    return n


def build_maps(per_rank: Mapping[int, tuple], graph: Optional[Graph] = None, send_phase: str = "sent",
               recv_phase: str = "arrive{src}", pairs: Optional[Mapping] = None, comm: Sequence[str] = (),
               meta: Optional[Mapping] = None, cupti: Optional[Mapping[int, Mapping]] = None,
               counters: Optional[Mapping[int, Mapping]] = None, perturbation: Optional[Mapping[int, Mapping]] = None,
               ref: int = 0, latency_prior_ns: Optional[float] = None) -> dict:
    """Maps of the same step on several GPUs on one time axis. ``per_rank``: rank -> (layout, raw words).
    ``pairs``: explicit matched (send_ns, recv_ns) per (src rank, dst rank), raw %globaltimer; default: from the
    stamped ``send_phase`` / ``recv_phase`` marks (``clocks.pairs_from_phases``)."""
    sets = {r: parse(raw, lay) for r, (lay, raw) in per_rank.items()}
    evs = comm_events(sets) if pairs is None and len(sets) > 1 else []
    if evs:  # comm marks outside the poll loops: clocks and wait split from sent / received alone
        fit, docs = comm_docs(evs, sorted(sets), latency_prior_ns)
        offs = {int(k): v for k, v in (fit.get("offset_ns") or {}).items()}
        clock = {**fit, "model": CC.MODEL}
        aligned = len(offs) == len(sets) and fit.get("latency_ns") is not None
        names = set(comm) | {e.name for e in evs}
        maps = {}
        for r, (lay, raw) in per_rank.items():
            mt = {**dict(meta or {}), "rank": r}
            maps[r] = build_map(lay, raw, graph, meta=mt, cupti=(cupti or {}).get(r),
                                counters=(counters or {}).get(r), perturbation=(perturbation or {}).get(r),
                                comm=sorted(names), extra={"clock": clock},
                                comm_split={n: [c for c, d in rows.items() if CC.can_split(d)]
                                            for n, rows in docs[r]["rows"].items()} if aligned and r in docs else None)
            if aligned and r in docs:
                apply_comm(maps[r], docs[r], fit)
        if aligned:
            origins = {r: m["_origin_ns"] for r, m in maps.items()}
            for r, m in maps.items():
                m["axis"] = {"ref": "the median GPU", "shift_us": C.axis_shift_us(origins, offs, r)}
        ranks = MI.ranks_summary(maps)
        for m in maps.values():
            m["ranks"] = ranks
        return maps
    if pairs is None:
        pairs = C.pairs_from_phases(sets, send_phase, recv_phase)
    one = C.fit_one_latency(pairs, ref=ref) if pairs else {"latency_ns": None, "offset_ns": {str(ref): 0.0}}
    pw = C.fit_rank_offsets(pairs, ref=ref) if pairs else {}
    offs = {int(k): v for k, v in (one.get("offset_ns") or {}).items()}
    if one.get("latency_ns") is not None and pw.get("offset_ns"):
        one["max_diff_vs_pairwise_ns"] = round(max(abs(offs.get(int(k), 0.0) - v)
                                                   for k, v in pw["offset_ns"].items()), 1)
    clock = {"model": "one latency for every matched send/receive (µSmith App. H)", **one,
             "pairwise": {k: pw.get(k) for k in ("offset_ns", "triangle_max_abs_ns", "latency_median_ns")}}
    aligned = len(offs) == len(sets)
    skew = C.arrival_skew(sets, offs, send_phase) if aligned else []
    maps = {}
    for r, (lay, raw) in per_rank.items():
        mt = {**dict(meta or {}), "rank": r}
        ext = {"clock": clock}
        if skew:
            ext["skew"] = skew
        maps[r] = build_map(lay, raw, graph, meta=mt, cupti=(cupti or {}).get(r), counters=(counters or {}).get(r),
                            perturbation=(perturbation or {}).get(r), comm=comm, extra=ext)
    if aligned:  # each map's origin after its own CUPTI placement / rebase
        origins = {r: m["_origin_ns"] for r, m in maps.items()}
        for r, m in maps.items():
            m["axis"] = {"ref": "the median GPU", "shift_us": C.axis_shift_us(origins, offs, r)}
    ranks = MI.ranks_summary(maps)
    for m in maps.values():
        m["ranks"] = ranks
    return maps


def strip_private(m: dict) -> dict:
    """The map without builder-only fields (``_origin_ns``) - what is saved."""
    return {k: v for k, v in m.items() if not k.startswith("_")}

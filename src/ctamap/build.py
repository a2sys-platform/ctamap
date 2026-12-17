"""From collected data to map documents (CPU only). ``Session.build`` and ``ctamap build`` call these.

One GPU::

    m = build_map(layout, raw, graph=Graph.chain(layout.names), cupti={"scale": (t0, t1)}, ...)

Several GPUs (clocks aligned by one latency fitted to matched sends / receives)::

    maps = build_maps({0: (layout, raw0), 1: (layout, raw1)}, graph, send_phase="sent", recv_phase="arrive{src}")
"""
from __future__ import annotations

from typing import Mapping, Optional, Sequence

from . import clocks as C
from . import info as MI
from .graph import Graph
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
              slot_gap_ns: float = 2000.0, warp_ctas: str = "path", extra: Optional[Mapping] = None) -> dict:
    """``raw``: the stamp buffer words of one replay. ``cupti``: node -> (start, end) ns of the SAME replay on CUPTI's
    clock (places unstamped launches; Level 0). ``counters``: ``counters.Timeline.strips(...)`` output or
    ``align.strips_on_map`` output. ``perturbation``: ``perturb.compare`` output. ``comm``: names of communication
    launches (not compute for the no-compute bands)."""
    st = parse(raw, layout, offset_ns=offset_ns)
    cinfo = _cupti_fill(st, layout, cupti)
    g = graph or Graph.chain(layout.names)
    p = walk(g, st.ctas, slot_gap_ns=slot_gap_ns)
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


def build_maps(per_rank: Mapping[int, tuple], graph: Optional[Graph] = None, send_phase: str = "sent",
               recv_phase: str = "arrive{src}", pairs: Optional[Mapping] = None, comm: Sequence[str] = (),
               meta: Optional[Mapping] = None, cupti: Optional[Mapping[int, Mapping]] = None,
               counters: Optional[Mapping[int, Mapping]] = None, perturbation: Optional[Mapping[int, Mapping]] = None,
               ref: int = 0) -> dict:
    """Maps of the same step on several GPUs on one time axis. ``per_rank``: rank -> (layout, raw words).
    ``pairs``: explicit matched (send_ns, recv_ns) per (src rank, dst rank), raw %globaltimer; default: from the
    stamped ``send_phase`` / ``recv_phase`` marks (``clocks.pairs_from_phases``)."""
    sets = {r: parse(raw, lay) for r, (lay, raw) in per_rank.items()}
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

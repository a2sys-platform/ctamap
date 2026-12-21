"""The critical path of one step, walked backward from CTA to CTA (µSmith Appendix H).

Start at the CTA that ends last. At CTA x of node c:

- the binding producer y is the last-ending CTA over c's predecessor nodes (a dependency wait releases only when every
  CTA of every producer grid has finished), R = end(y);
- x's **work** is [max(waited(x), R), end(x)];
- if x was already resident at R (it started early, e.g. through PDL), its wait before R is charged to **producer still
  working** (``wait_producer``: it overlaps y's work, which the walk visits next, so it is reported, not added) and
  [R, waited(x)] to the **handoff** (producer finished, data / release still on the way);
- if x started after R, either an SM slot was the reason (another CTA z on x's SM ended in (R, start(x)], within
  ``slot_gap_ns`` of start(x)): **slot** [end(z), waited(x)], walk on to z; or it was the launch / dependency handoff:
  **handoff** [R, waited(x)];
- a node without predecessors: **launch** [step start, waited(x)].

Segments are contiguous, so they sum to the step span (first CTA start to last CTA end). "slot" is an addition to the
paper's two wait classes, for grids larger than one wave.

Stamps perturb timing: the map explains a step, the unstamped measurement decides.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

from .record import CtaStamp

WORK, HANDOFF, SLOT, LAUNCH, WAIT_PRODUCER = "work", "handoff", "slot", "launch", "wait_producer"
SKEW = "skew"  # a comm launch's wait for a late GPU (comm.split_path; not produced by the walk itself)
KINDS = (WORK, HANDOFF, SLOT, LAUNCH)


@dataclass(frozen=True)
class Segment:
    kind: str
    node: int
    cta: int
    start: float  # ns
    end: float
    producer: Optional[tuple] = None  # (node, cta) the segment waited on
    wait_producer: float = 0.0  # ns waited, resident, while the producer still worked (not part of the span)


@dataclass
class Path:
    span: float
    segments: list
    totals: dict = field(default_factory=dict)


def walk(graph, ctas: Sequence[Sequence[CtaStamp]], slot_gap_ns: float = 2000.0) -> Path:
    """``graph``: anything with ``n`` and ``preds(j)`` -> edges with ``src``; ``ctas``: per node its CTAs (ns)."""
    if len(ctas) != graph.n:
        raise ValueError(f"{len(ctas)} nodes of stamps, the graph has {graph.n}")
    last = [max(cs, key=lambda x: (x.e, x.cta)) if cs else None for cs in ctas]
    by_sm: dict = {}
    for cs in ctas:
        for x in cs:
            if x.sm >= 0:  # synthetic CTAs (CUPTI intervals, sm -1) never wait for an SM slot
                by_sm.setdefault(x.sm, []).append(x)
    for v in by_sm.values():
        v.sort(key=lambda x: x.e)
    allc = [x for cs in ctas for x in cs]
    if not allc:
        return Path(0.0, [], {})
    step_start = min(x.s for x in allc)
    cur = max(allc, key=lambda x: (x.e, x.node, x.cta))
    span = cur.e - step_start
    segs: list = []
    seen = set()
    while cur is not None and (cur.node, cur.cta) not in seen:
        seen.add((cur.node, cur.cta))
        x = cur
        preds = [last[e.src] for e in graph.preds(x.node) if last[e.src] is not None]
        y = max(preds, key=lambda p: (p.e, p.node)) if preds else None
        R = y.e if y is not None else None
        ws = max(x.w, R) if R is not None else x.w
        segs.append(Segment(WORK, x.node, x.cta, ws, x.e))
        if R is not None and x.s <= R:  # resident before the producer finished
            segs.append(Segment(HANDOFF, x.node, x.cta, R, ws, (y.node, y.cta), wait_producer=R - x.s))
            cur = y
            continue
        lo = R if R is not None else -float("inf")
        z = None
        for c in reversed(by_sm.get(x.sm, [])):  # latest end first
            if c.e > x.s:
                continue
            if c.e <= lo:
                break
            if c is not x and (c.node, c.cta) not in seen:
                z = c
                break
        if z is not None and x.s - z.e <= slot_gap_ns:
            segs.append(Segment(SLOT, x.node, x.cta, z.e, ws, (z.node, z.cta)))
            cur = z
            continue
        if y is None:
            segs.append(Segment(LAUNCH, x.node, x.cta, step_start, ws))
            break
        segs.append(Segment(HANDOFF, x.node, x.cta, R, ws, (y.node, y.cta)))
        cur = y
    segs.reverse()
    segs = [s for s in segs if s.end > s.start or s.kind == WORK or s.wait_producer]
    totals: dict = {}
    for s in segs:
        totals[s.kind] = totals.get(s.kind, 0.0) + (s.end - s.start)
        if s.wait_producer:
            totals[WAIT_PRODUCER] = totals.get(WAIT_PRODUCER, 0.0) + s.wait_producer
    return Path(span, segs, totals)


def ctas_from_map(m) -> list:
    """Per node CtaStamp objects (ns) from a map's CTA rows (µs), for re-walking a stored map."""
    out = []
    for j, n in enumerate(m.get("nodes", [])):
        cs = []
        for r in n.get("ctas", []):
            c, sm, s, w, mm, e = r[:6]
            if s is None or e is None:
                continue
            cs.append(CtaStamp(j, int(c), int(sm), s * 1000.0, (w if w is not None else s) * 1000.0,
                               None if mm is None else mm * 1000.0, e * 1000.0))
        out.append(cs)
    return out

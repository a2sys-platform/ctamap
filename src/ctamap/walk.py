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

Waits inside a kernel (``Slot.waits``; a phase whose name begins with ``wait_``, or ``received``) cut the work of the CTA
that is on the path. The warp that ended last decides. From the end backward, each such wait [a, b] is charged:

- to the producer launch it names: R is the last time, not after b, at which that launch published what is waited for
  (the end of the CTA, or of the phase the slot names). If R is after a, the producer was still working: [R, b] is
  **handoff** and the walk goes on in the producer *at R*, so a consumer that starts on part of the producer's output is
  not charged with the whole producer. If R is before a, the data was there already: all of [a, b] is handoff, and the
  walk stays in the consumer;
- else it stays a **wait** segment that says on whom: ``@self:<role>`` (other warps of the same CTA), ``@peers`` (other
  GPUs; ``comm.split_path`` splits these when all GPUs were recorded), a launch whose publishing was not seen, or
  nobody (``on`` None: a wait the map cannot charge). It is never counted as work.

A wait phase summed over the passes of a loop (ACC) has a length but no place: the work segment carries it in ``inner``,
and every total counts it as wait.

A launch that was released (its ``waited`` mark) before its producer ended did not wait for all of that producer. Such an
edge does not bind: what the consumer did before the producer's end stays on the path.

Segments are contiguous, so they sum to the step span (first CTA start to last CTA end). "slot" is an addition to the
paper's two wait classes, for grids larger than one wave.

Stamps perturb timing: the map explains a step, the unstamped measurement decides.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Optional, Sequence

from .record import CtaStamp

WORK, HANDOFF, SLOT, LAUNCH, WAIT_PRODUCER = "work", "handoff", "slot", "launch", "wait_producer"
WAIT = "wait"  # inside a kernel, charged to no producer launch (``Segment.on`` says what is known)
SELF, PEERS = "@self:", "@peers"
SKEW = "skew"  # a comm launch's wait for a late GPU (comm.split_path; not produced by the walk itself)
KINDS = (WORK, HANDOFF, SLOT, LAUNCH, WAIT)
EARLY_NS = 500.0  # released this long before the producer's end: it did not wait for all of it (timers step ~1 us at worst)


@dataclass(frozen=True)
class Segment:
    kind: str
    node: int
    cta: int
    start: float  # ns
    end: float
    producer: Optional[tuple] = None  # (node, cta) the segment waited on
    wait_producer: float = 0.0  # ns waited, resident, while the producer still worked (not part of the span)
    phase: Optional[str] = None  # the wait phase, for a wait inside the kernel
    on: Optional[str] = None  # wait segments: what it waited for, None: not known
    doing: Optional[str] = None  # wait on @self: the phase that role was in for most of the wait
    inner: tuple = ()  # work segments: (phase, ns, passes, on) of waits summed over a loop
    early: tuple = ()  # work segments: producers that still worked and that no marked wait names


@dataclass
class Path:
    span: float
    segments: list
    totals: dict = field(default_factory=dict)


def waits_of(slot) -> dict:
    """Wait phases of a slot -> {"on", "until", "match"}: the declared ones, every ``wait_*`` phase, ``received``, and the
    older ``arrive<peer>``."""
    out = {}
    for name in slot.phases:
        d = (slot.waits or {}).get(name)
        if d is None and (name == "received" or name.startswith("arrive") and name[6:].isdigit()):
            d = {"on": PEERS}
        elif d is None and name.startswith("wait_"):
            d = {"on": None}
        if d is not None:
            out[name] = {"on": d} if isinstance(d, str) else dict(d)
    return out


def _last_warp(x: CtaStamp):
    return max((w for w in x.warps if len(w.t) > 3 and w.t[3] is not None), key=lambda w: w.t[3], default=None)


def _inner(x: CtaStamp, slot, waits: dict) -> tuple:
    """([(begin, end, phase)] in time order, [(phase, ns, passes, on)] summed) of the warp that ended last."""
    w = _last_warp(x)
    if w is None or not waits:
        return [], []
    names = slot.all_phases
    marks = sorted((t, k) for k, t in enumerate(w.t) if t is not None and k != 3)
    out = []
    for i, (t, k) in enumerate(marks):
        if names[k] in waits and i:
            a, b = max(marks[i - 1][0], x.w), min(t, x.e)
            if b > a:
                out.append((a, b, names[k]))
    return out, [(names[k], ns, n, waits[names[k]].get("on")) for k, ns, n in w.acc if names[k] in waits]


def _published(y: CtaStamp, slot, until: Optional[str]) -> Optional[float]:
    if until is None:
        return y.e
    k = slot.all_phases.index(until)
    ts = [w.t[k] for w in y.warps if k < len(w.t) and w.t[k] is not None]
    return max(ts) if ts else None


def _doing(x: CtaStamp, slot, role: str, a: float, b: float) -> Optional[str]:
    """The phase the warps of ``role`` spent most of [a, b] in."""
    names, spent = slot.all_phases, {}
    for w in x.warps:
        if not 0 <= w.role < len(slot.roles) or slot.roles[w.role] != role:
            continue
        marks = sorted((t, k) for k, t in enumerate(w.t) if t is not None)
        for (t0, _), (t1, k) in zip(marks, marks[1:]):
            d = min(t1, b) - max(t0, a)
            if d > 0:
                spent[names[k]] = spent.get(names[k], 0.0) + d
    return max(spent, key=spent.get) if spent else None


def walk(graph, ctas: Sequence[Sequence[CtaStamp]], slot_gap_ns: float = 2000.0, slots: Sequence = (),
         comm: Sequence[int] = ()) -> Path:
    """``graph``: anything with ``n`` and ``preds(j)`` -> edges with ``src``; ``ctas``: per node its CTAs (ns).
    ``slots``: the nodes' ``Slot`` (names and wait phases); without them waits inside kernels are not seen. ``comm``: nodes
    whose ``received`` wait another step splits (``comm.split_path``)."""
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
    declared = [waits_of(s) for s in slots] if slots else [{} for _ in ctas]
    for j in comm:
        declared[j].pop("received", None)
    index = {s.name: j for j, s in enumerate(slots)}
    step_start = min(x.s for x in allc)
    cur = max(allc, key=lambda x: (x.e, x.node, x.cta))
    t = cur.e  # the walk is at time t inside cur
    span = cur.e - step_start
    segs: list = []
    seen, been = set(), set()
    while cur is not None and (cur.node, cur.cta, t) not in been:
        been.add((cur.node, cur.cta, t))
        seen.add((cur.node, cur.cta))
        x = cur
        slot = slots[x.node] if slots else None
        waits = declared[x.node]
        inner, summed = _inner(x, slot, waits) if waits else ([], [])
        mine = len(segs)
        jump = None
        for a, b, phase in reversed(inner):
            if b > t:
                continue
            segs.append(Segment(WORK, x.node, x.cta, b, t))
            t = b
            d = waits[phase]
            on = d.get("on")
            y, when = None, None
            if on in index and index[on] != x.node:
                j = index[on]
                for c in ctas[j]:
                    if d.get("match") == "same" and c.cta != x.cta:
                        continue
                    r = _published(c, slots[j], d.get("until"))
                    if r is not None and r <= b and (when is None or r > when):
                        y, when = c, r
            if y is None:
                role = on[len(SELF):] if on and on.startswith(SELF) else None
                segs.append(Segment(WAIT, x.node, x.cta, a, b, phase=phase, on=on,
                                    doing=_doing(x, slot, role, a, b) if role else None))
                t = a
            elif when <= a:  # it was there before the wait began: seeing it took all of the wait
                segs.append(Segment(HANDOFF, x.node, x.cta, a, b, (y.node, y.cta), phase=phase))
                t = a
            else:
                segs.append(Segment(HANDOFF, x.node, x.cta, when, b, (y.node, y.cta), wait_producer=when - a, phase=phase))
                jump = (y, when)
                break
        named = {index.get(d.get("on")) for d in waits.values()}
        preds = [last[e.src] for e in graph.preds(x.node) if last[e.src] is not None]
        early = [p for p in preds if p.e - x.w > EARLY_NS and (x.w > x.s or p.node in named)]
        if summed:
            _attach(segs, mine, summed)
        if jump:
            cur, t = jump
            continue
        preds = [p for p in preds if p not in early]
        y = max(preds, key=lambda p: (p.e, p.node)) if preds else None
        R = y.e if y is not None else None
        ws = max(x.w, R) if R is not None else x.w
        segs.append(Segment(WORK, x.node, x.cta, ws, t, early=tuple(p.node for p in early if p.node not in named)))
        if summed and mine == len(segs) - 1:
            _attach(segs, mine, summed)
        if R is not None and x.s <= R:  # resident before the producer finished
            segs.append(Segment(HANDOFF, x.node, x.cta, R, ws, (y.node, y.cta), wait_producer=R - x.s))
            cur, t = y, y.e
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
            cur, t = z, z.e
            continue
        if y is None and early:  # released while every producer still worked: follow the one that was running then
            running = [c for p in early for c in ctas[p.node] if c.s < ws]
            z = max(running, key=lambda c: (c.s, c.e), default=None)
            if z is not None:
                r = min(z.e, ws)
                segs.append(Segment(HANDOFF, x.node, x.cta, r, ws, (z.node, z.cta), wait_producer=max(0.0, r - x.s)))
                cur, t = z, r
                continue
        if y is None:
            segs.append(Segment(LAUNCH, x.node, x.cta, step_start, ws))
            break
        segs.append(Segment(HANDOFF, x.node, x.cta, R, ws, (y.node, y.cta)))
        cur, t = y, y.e
    segs.reverse()
    segs = [s for s in segs if s.end > s.start or s.kind == WORK or s.wait_producer]
    totals: dict = {}
    for s in segs:
        waited = sum(i[1] for i in s.inner)
        totals[s.kind] = totals.get(s.kind, 0.0) + (s.end - s.start) - waited
        if waited:
            totals[WAIT] = totals.get(WAIT, 0.0) + waited
        if s.wait_producer:
            totals[WAIT_PRODUCER] = totals.get(WAIT_PRODUCER, 0.0) + s.wait_producer
    return Path(span, segs, totals)


def _attach(segs: list, first: int, summed: list) -> None:
    """Give the summed waits of a CTA to its longest work segment, where its loop is, and never more than its length."""
    at = max((i for i in range(first, len(segs)) if segs[i].kind == WORK),
             key=lambda i: segs[i].end - segs[i].start, default=None)
    if at is None:
        return
    room, out = segs[at].end - segs[at].start, []
    for phase, ns, n, on in summed:
        ns = min(ns, room)
        room -= ns
        if ns > 0:
            out.append((phase, ns, n, on))
    segs[at] = replace(segs[at], inner=tuple(out))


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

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

A wait phase summed over the passes of a loop (ACC) has a length but no place: the CTA's work segments carry it in
``inner``, and every total counts it as wait. If only a part of the CTA's work is on the path, ``inner`` has what must be in
that part and ``maybe`` what can be.

A launch that was released (its ``waited`` mark) before its producer ended did not wait for all of that producer. Such an
edge does not bind: what the consumer did before the producer's end stays on the path, which then goes on in a CTA of the
producer that was running at the release (``early``: nothing says what the release waited for).

The dependency wait comes first: a marked wait that ended before the binding producer did is part of it.

Segments are contiguous, so they sum to the step span (first CTA start to last CTA end). "slot" is an addition to the
paper's two wait classes, for grids larger than one wave.

Stamps perturb timing: the map explains a step, the unstamped measurement decides.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Optional, Sequence

from .record import BASE_PHASES, CtaStamp, WarpStamp

WORK, HANDOFF, SLOT, LAUNCH, WAIT_PRODUCER = "work", "handoff", "slot", "launch", "wait_producer"
WAIT = "wait"  # inside a kernel, charged to no producer launch (``Segment.on`` says what is known)
SELF, PEERS = "@self:", "@peers"
SKEW = "skew"  # a comm launch's wait for a late GPU (comm.split_path; not produced by the walk itself)
KINDS = (WORK, HANDOFF, SLOT, LAUNCH, WAIT)
TICK_NS = 1000.0  # %globaltimer steps by up to this much: two stamps closer than this have no certain order
SEEN_NS = 200.0  # a flag can be seen this long before the publisher stamps that it was set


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
    maybe: tuple = ()  # the same, for the part of the sum that may lie in work of this CTA that is not on the path
    warp: Optional[int] = None  # work segments: the warp the path went through, if it is not the one that ended last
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


def _inner(x: CtaStamp, w, slot, waits: dict) -> tuple:
    """([(begin, end, phase)] in time order, [(phase, ns, passes, on)] summed over loops) of warp ``w``."""
    if w is None or not waits:
        return [], []
    names = slot.all_phases
    marks = sorted((t, k) for k, t in enumerate(w.t) if t is not None and k != 3)
    out = [(a, b, names[k]) for (a, _), (b, k) in zip(marks, marks[1:]) if names[k] in waits and b > a]
    return out, [(names[k], ns, n, waits[names[k]].get("on")) for k, ns, n in w.acc if names[k] in waits]


def marked_wait(x: CtaStamp, slot, waits: dict) -> float:
    """ns that the warp of ``x`` that ended last spent in marked waits after its release."""
    plain, summed = _inner(x, _last_warp(x), slot, waits)
    return sum(max(0.0, b - max(a, x.w)) for a, b, _ in plain) + sum(s[1] for s in summed)


def _prepared(w, slot, waits: dict, until: float) -> float:
    """When warp ``w`` had done what it does before its dependency wait: its last named phase mark up to ``until``."""
    names = slot.all_phases if slot is not None else ()
    marks = [t for k, t in enumerate(w.t) if k >= len(BASE_PHASES) and t is not None and t <= until
             and k < len(names) and names[k] not in waits] if w is not None else []
    return max(marks, default=-float("inf"))


def _published(y: CtaStamp, slot, until: Optional[str]) -> tuple:
    """(when the CTA had published, the warp that did it last; None: its last warp)."""
    if until is None:
        return y.e, None
    k = slot.all_phases.index(until)
    return max(((w.t[k], w) for w in y.warps if k < len(w.t) and w.t[k] is not None), key=lambda p: p[0],
               default=(None, None))


def _running(cs: Sequence[CtaStamp], t: float) -> Optional[CtaStamp]:
    """Of the CTAs that ran at ``t`` the one that ends last; without one, the last to have ended."""
    now = [c for c in cs if c.s < t <= c.e]
    return max(now or [c for c in cs if c.e < t], key=lambda c: (c.e, c.cta), default=None)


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
         comm: Optional[dict] = None) -> Path:
    """``graph``: anything with ``n`` and ``preds(j)`` -> edges with ``src``; ``ctas``: per node its CTAs (ns).
    ``slots``: the nodes' ``Slot`` (names and wait phases); without them waits inside kernels are not seen. ``comm``:
    node -> the CTAs whose ``received`` wait is split later from the records of every GPU (``comm.split_path``)."""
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
    index = {s.name: j for j, s in enumerate(slots)}
    step_start = min(x.s for x in allc)
    x = max(allc, key=lambda x: (x.e, x.node, x.cta))
    span = x.e - step_start
    t, warp = x.e, None  # the walk is at time t in warp ``warp`` of x (None: the warp that ended last)
    segs: list = []
    seen, been, sums = set(), set(), {}
    did = False  # the walk came into x at a phase mark: x was working then, not waiting

    def cut(lo: float, t: float) -> tuple:
        """Charge the marked waits of x in [lo, t], from the end backward; work lies between them. (time reached, None), or the
        place where the walk goes on in another launch: (time, (CTA, time, warp))."""
        for a, b, phase in reversed(inner):
            a, whole, b = max(a, lo), b <= t, min(b, t)
            if b <= a:
                continue
            segs.append(Segment(WORK, x.node, x.cta, b, t, warp=by_warp))
            t = b
            d = waits[phase]
            on = d.get("on")
            z, when, by = None, None, None
            if whole and on in index and index[on] != x.node:
                j, same = index[on], d.get("match") == "same"
                for c in ctas[j]:
                    if same and c.cta != x.cta:
                        continue
                    r, who = _published(c, slots[j], d.get("until"))
                    if r is not None and r <= b + (TICK_NS if same else SEEN_NS) and (when is None or r > when):
                        z, when, by = c, r, who
            if z is None:
                role = on[len(SELF):] if on and on.startswith(SELF) else None
                segs.append(Segment(WAIT, x.node, x.cta, a, b, phase=phase, on=on,
                                    doing=_doing(x, slot, role, a, b) if role else None))
                t = a
            elif when <= a:  # it was there before the wait began: seeing it took all of the wait
                segs.append(Segment(HANDOFF, x.node, x.cta, a, b, (z.node, z.cta), phase=phase))
                t = a
            else:
                when = min(when, b)
                segs.append(Segment(HANDOFF, x.node, x.cta, when, b, (z.node, z.cta), wait_producer=when - a,
                                    phase=phase))
                return when, (z, when, by)
        return t, None

    while True:
        if (x.node, x.cta, t) in been:  # stamps of one timer step point at each other: the order is lost
            segs.append(Segment(WAIT, x.node, x.cta, step_start, t))
            break
        been.add((x.node, x.cta, t))
        seen.add((x.node, x.cta))
        slot = slots[x.node] if slots else None
        waits = declared[x.node]
        if comm and x.cta in comm.get(x.node, ()):
            waits = {k: v for k, v in waits.items() if k != "received"}
        w = warp or _last_warp(x)
        inner, summed = _inner(x, w, slot, waits)
        # what released x: producers that had ended; one that still worked at the release did not hold it back
        named = {index.get(d.get("on")) for d in waits.values()}
        preds = [last[e.src] for e in graph.preds(x.node) if last[e.src] is not None]
        early = [p for p in preds if p.e - x.w > TICK_NS and (x.w > x.s or p.node in named or did and p.e > t)]
        ended = [p for p in preds if p not in early]
        y = max(ended, key=lambda p: (p.e, p.node)) if ended else None
        R = y.e if y is not None else None
        ws = max(x.w, R) if R is not None else x.w
        made = _prepared(w, slot, waits, t) if did and t < ws else None
        if made is not None and made > x.s and t - made <= SEEN_NS:  # x published before its own dependency wait: it was working
            first, by_warp = len(segs), w.warp if w is not _last_warp(x) else None
            t, jump = cut(x.s, t)
            if jump is None:
                segs.append(Segment(WORK, x.node, x.cta, x.s, t, warp=by_warp))
            if summed:  # before or after this point: not known
                sums[x.node, x.cta, id(w), t] = (summed, float("inf"), [k for k in range(first, len(segs)) if segs[k].kind == WORK])
            if jump:
                x, t, warp = jump
                did = warp is not None
                continue
            beside = _running([c for p in preds if p.e > x.s for c in ctas[p.node] if c.s < x.s <= c.e], x.s)
            if beside is not None:  # it was started while its producer worked: that one leads here
                x, t, warp, did = beside, x.s, None, False
                continue
            ended = [p for p in ended if p.e <= x.s]  # what came later did not hold that work back
            y = max(ended, key=lambda p: (p.e, p.node)) if ended else None
            R, ws, t, inner, summed, early = y.e if y is not None else None, x.s, x.s, [], [], []
        elif t < ws and t < x.e:  # the path came into x while x itself still waited: go on with what it waited for
            held = [p for p in preds if p.e > t]
            z = _running([c for p in held for c in ctas[p.node]], t) if held else y
            if z is None:
                segs.append(Segment(LAUNCH, x.node, x.cta, step_start, t))
                break
            r = min(z.e, t)
            segs.append(Segment(HANDOFF, x.node, x.cta, r, t, (z.node, z.cta), wait_producer=max(0.0, r - x.s)))
            x, t, warp, did = z, r, None, False
            continue
        first = len(segs)
        by_warp = w.warp if warp is not None and w is not _last_warp(x) else None
        t, jump = cut(ws, t)
        if jump is None and (t > ws or made is None):
            segs.append(Segment(WORK, x.node, x.cta, ws, t, warp=by_warp,
                                early=tuple(p.node for p in early if p.node not in named)))
        done = _prepared(w, slot, waits, ws)
        ready = max([done, *(b for _, b, _ in inner if b <= ws)])
        pieces = []
        if summed:  # the loop can be before the release or after it
            parts = ((x.s, ready), (ws, w.t[3]))
            work = sum(max(0.0, hi - lo) - sum(max(0.0, min(b, hi) - max(a, lo)) for a, b, _ in inner) for lo, hi in parts)
            pieces = sums.setdefault((x.node, x.cta, id(w)), (summed, work, []))[2]
            pieces += [i for i in range(first, len(segs)) if segs[i].kind == WORK and segs[i].end > segs[i].start]
        if jump:
            x, t, warp = jump
            did = warp is not None
            continue
        warp, did = None, False
        z = next((c for c in reversed(by_sm.get(x.sm, [])) if c.e <= x.s and c is not x), None)
        waited_for_sm = z is not None and x.s - z.e <= slot_gap_ns
        unnamed = [p for p in early if p.node not in named]
        # no end explains the release of a CTA that had been waiting: what ran then led to it
        if early and (unnamed and x.w - max(x.s, R if R is not None else x.s) > TICK_NS
                      or R is None and not waited_for_sm):
            z = _running([c for p in early for c in ctas[p.node]], ws)
            if z is not None:
                r = min(z.e, ws)
                segs.append(Segment(HANDOFF, x.node, x.cta, r, ws, (z.node, z.cta), wait_producer=max(0.0, r - x.s)))
                x, t = z, r
                continue
        # what x did before its wait is work: it is on the path as far as no producer worked beside it
        if ready > x.s:
            lo = max(x.s, R if R is not None else x.s)
            if ready > lo:
                if y is not None:
                    segs.append(Segment(HANDOFF, x.node, x.cta, ready, ws, (y.node, y.cta)))
                elif ws - ready > SEEN_NS:  # it waited, and no edge says for whom
                    segs.append(Segment(WAIT, x.node, x.cta, ready, ws, phase="waited"))
                else:
                    ready = ws
                first = len(segs)
                t, jump = cut(lo, ready)
                if jump is None:
                    segs.append(Segment(WORK, x.node, x.cta, lo, t, warp=by_warp))
                pieces += [i for i in range(first, len(segs)) if segs[i].kind == WORK and segs[i].end > segs[i].start]
                if jump:
                    x, t, warp = jump
                    did = warp is not None
                    continue
                ws = lo
        if R is not None and x.s <= R:  # resident before the producer finished
            segs.append(Segment(HANDOFF, x.node, x.cta, R, ws, (y.node, y.cta), wait_producer=max(0.0, R - max(x.s, done))))
            x, t = y, y.e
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
            x, t = z, z.e
            continue
        if y is None:
            segs.append(Segment(LAUNCH, x.node, x.cta, step_start, ws))
            break
        segs.append(Segment(HANDOFF, x.node, x.cta, R, ws, (y.node, y.cta)))
        x, t = y, y.e
    for summed, work, pieces in sums.values():  # per warp, over all visits: a CTA can be on the path twice
        _place(segs, pieces, summed, max(0.0, work - sum(segs[i].end - segs[i].start for i in pieces)))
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


def _place(segs: list, pieces: list, summed: list, off: float) -> None:
    """Spread the summed waits of a CTA over its work on the path. ``off``: ns of its work that are not on the path: that
    much of the sum may be there instead."""
    room = {i: segs[i].end - segs[i].start for i in pieces}
    sure, may = {i: [] for i in pieces}, {i: [] for i in pieces}

    def put(into, ns, row):
        for i in sorted(pieces, key=lambda i: -room[i]):
            part = min(ns, room[i])
            if part > 0:
                into[i].append((row[0], part, *row[2:]))
                room[i] -= part
                ns -= part

    here = []
    for row in summed:
        lost = min(off, row[1])
        off -= lost
        put(sure, row[1] - lost, row)
        here.append((lost, row))
    for lost, row in here:
        put(may, lost, row)
    for i in pieces:
        segs[i] = replace(segs[i], inner=tuple(sure[i]), maybe=tuple(may[i]))


def slots_from_map(m) -> list:
    """The ``Slot`` of every node of a stored map, as far as the walk needs it."""
    from .record import Slot
    return [Slot(n["name"], str(n.get("kind", "")), tuple(n.get("grid") or (1,)), phases=tuple(n.get("phases", ())[4:]),
                 roles=tuple(n.get("roles", ())), waits=n.get("waits")) for n in m.get("nodes", [])]


def ctas_from_map(m) -> list:
    """Per node CtaStamp objects (ns) from a map's CTA rows (µs), for re-walking a stored map. Warp records are there only
    for the CTAs the map kept (``unseen_waits``)."""
    ns = lambda v: None if v is None else v * 1000.0  # noqa: E731
    out = []
    for j, n in enumerate(m.get("nodes", [])):
        cs, phases, roles = [], list(n.get("phases", [])), list(n.get("roles", []))
        for r in n.get("ctas", []):
            c, sm, s, w, mm, e = r[:6]
            if s is None or e is None:
                continue
            acc: dict = {}
            for warp, phase, us, count in (n.get("acc") or {}).get(str(c), ()):
                acc.setdefault(warp, []).append((phases.index(phase), us * 1000.0, count))
            warps = tuple(WarpStamp(warp, roles.index(role) if role in roles else -1, tuple(map(ns, times)),
                                    tuple(acc.get(warp, ())))
                          for warp, role, *times in (n.get("warps") or {}).get(str(c), ()))
            cs.append(CtaStamp(j, int(c), int(sm), s * 1000.0, (w if w is not None else s) * 1000.0, ns(mm), e * 1000.0,
                               warps))
        out.append(cs)
    return out


def unseen_waits(path: Path, slots: Sequence, ctas: Sequence[Sequence[CtaStamp]]) -> list:
    """(node, CTA) whose warp records the map did not keep and that the walk needed: one on the path whose kernel marks
    waits (they would read as work), or one of a launch whose phase mark a wait on the path looks for (another CTA would be
    taken for the publisher)."""
    kept = {(x.node, x.cta) for cs in ctas for x in cs if x.warps}
    index = {s.name: j for j, s in enumerate(slots)}
    need = {(s.node, s.cta) for s in path.segments if s.kind == WORK and s.cta >= 0 and waits_of(slots[s.node])}
    for node in {s.node for s in path.segments}:
        for d in waits_of(slots[node]).values():
            j = index.get(d.get("on"))
            if j is not None and d.get("until"):
                need |= {(j, x.cta) for x in ctas[j] if x.cta >= 0}
    return sorted((slots[j].name, c) for j, c in need - kept)

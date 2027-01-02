"""``ctamap diagnose``: short answers for whoever has to choose the next change (schema ``ctamap.diagnose/1``).

For each of the largest pieces of the critical path: where it is, whether it is work or waiting, on whom, how short it can
get, and what kind of change fits. Every answer comes from a rule below and carries its evidence. What no rule can tell is
listed as unknown, with what would tell it. Times are from the marked build: they rank, the unmarked build decides.

Rules:

- work: the phase of the writer that holds most of it. Its cause is known only if something shows it: the compiler's own
  messages (registers in memory, serialized wgmma), blocks with more work than the others, blocks that are slower where
  another launch shares their SM, a duration at the memory or arithmetic limit (``Slot.needs`` and a peak rate).
- waiting: on the producer launch, on the handoff after it had ended or published, on warps of the same block, on another
  GPU, on an SM. Never on "something": then it is unknown.
- floor: bytes or operations over the peak rate; for uneven blocks their mean; for a handoff the shortest one of the same
  kind in this map. Without these it is unknown, not zero.
"""

from __future__ import annotations

from statistics import median
from types import SimpleNamespace
from typing import Mapping, Optional, Sequence

from . import info
from .diff import noise_of, segments
from .query import op_of
from .walk import waits_of

SCHEMA = "ctamap.diagnose/1"
AT_FLOOR = 1.15  # up to this much over the floor: at it
SLOWER = 1.15  # blocks that share an SM against blocks that do not
UNEVEN = 1.3  # the block on the path against the median block
ENOUGH = 4  # blocks per group for a comparison
SPILLED = 64  # bytes per thread
UNDER_FLOOR = 0.9  # a launch that took less than this much of its floor: the floor is wrong
NEARLY_ALL = 0.9  # of a kernel's work in one phase: what holds for the kernel holds for that phase
# of several causes that are equally well shown the first one here: what the times of the blocks show comes before what the compiler said about the kernel
CAUSE_ORDER = (
    "hardware_limit",
    "stacked_blocks",
    "shared_sms",
    "uneven_blocks",
    "work_behind_a_wait",
    "started_late",
    "wgmma_serialized",
    "registers_spilled",
    "slow_producer",
)
SURE_ORDER = ("shown", "likely", "possible")  # a better shown cause comes first
SELF, PEERS = "@self:", "@peers"


def _r(v, n=2):
    return None if v is None else round(float(v), n)


def _work_us(node: Mapping, c: Sequence) -> float:
    """Released to end, without the waits that the block's writer marked."""
    return c[5] - (c[3] if c[3] is not None else c[2]) - float((node.get("cta_wait_us") or {}).get(str(c[0]), 0.0))


def _wait_names(node: Mapping) -> dict:
    return waits_of(SimpleNamespace(phases=info.named_phases(node), waits=node.get("waits")))


def _phases(node: Mapping, cta: int, spans: Sequence[tuple]) -> dict:
    """phase -> µs of ``spans`` [(begin, end, warp or None)] (work on the path). None as warp: the one that ended last. None as
    phase: no named phase covers it."""
    rows = [r for r in (node.get("warps") or {}).get(str(cta)) or [] if len(r) > 5 and r[5] is not None]
    names = node.get("phases") or []
    out: dict = {}
    for x, y, warp in spans:
        row = next((r for r in rows if r[0] == warp), None) or max(rows, key=lambda r: r[5], default=None)
        if row is None or not info.named_phases(node):
            out[None] = out.get(None, 0.0) + y - x
            continue
        marks = sorted((t, k) for k, t in enumerate(row[2:]) if t is not None)
        for (a, _), (b, k) in zip(marks, marks[1:]):
            d = min(b, y) - max(a, x)
            if d > 0:
                name = names[k] if names[k] not in info.BASE_PHASES else None
                out[name] = out.get(name, 0.0) + d
    return out or {None: 0.0}


def _neighbours(m: Mapping, node: Mapping) -> Optional[dict]:
    """Do this launch's blocks take longer where blocks of another launch sit on their SM?"""
    mine = [c for c in node.get("ctas", []) if c[1] is not None and c[1] >= 0]
    work = lambda cs: median(_work_us(node, c) for c in cs)  # noqa: E731
    best = None
    for other in m["nodes"]:
        if other is node:
            continue
        on: dict = {}
        for c in other.get("ctas", []):
            if c[1] is not None and c[1] >= 0:
                on.setdefault(c[1], []).append(c)
        if not on:
            continue
        beside, alone = [], []
        for c in mine:
            a, b = c[3] if c[3] is not None else c[2], c[5]
            # only what the other one worked: a block that waits beside it takes nothing from it
            over = sum(
                min(max(0.0, min(b, o[5]) - max(a, o[3] if o[3] is not None else o[2])), _work_us(other, o))
                for o in on.get(c[1], [])
            )
            (beside if b > a and over >= 0.5 * (b - a) else alone).append(c)
        if not beside:
            continue
        row = {"launch": other["name"], "blocks_beside": len(beside), "blocks_alone": len(alone)}
        if len(beside) >= ENOUGH and len(alone) >= ENOUGH and work(alone) > 0:
            row["slower"] = _r(work(beside) / work(alone))
            row["alone_us"] = _r(work(alone))
            row["groups"] = [{c[0] for c in beside}, {c[0] for c in alone}]
        if best is None or (row.get("slower") or 0) > (best.get("slower") or 0):
            best = row
    return best


def _stacked(node: Mapping, sms: int) -> Optional[dict]:
    """Do blocks of this launch that share an SM with another block of the same launch take longer than the others?
    ``sms``: how many SMs the GPU has, as far as the map tells. A launch with more blocks than that has to share."""
    by_sm: dict = {}
    for c in node.get("ctas", []):
        if c[1] is not None and c[1] >= 0:
            by_sm.setdefault(c[1], []).append(c)
    beside, alone = [], []
    for cs in by_sm.values():
        for c in cs:
            a, b = c[3] if c[3] is not None else c[2], c[5]
            over = sum(max(0.0, min(b, o[5]) - max(a, o[3] if o[3] is not None else o[2])) for o in cs if o is not c)
            (beside if b > a and over >= 0.5 * (b - a) else alone).append(c)
    if len(beside) < 2 or len(alone) < ENOUGH:
        return None
    slow, fast = (median(_work_us(node, c) for c in cs) for cs in (beside, alone))
    if fast <= 0 or slow < SLOWER * fast:
        return None
    return {
        "slower": _r(slow / fast),
        "longest_alone_us": _r(max(_work_us(node, c) for c in alone)),
        "beside": {c[0] for c in beside},
        "alone": len(alone),
        "forced": len(node["ctas"]) > sms,
    }


def _floor(node: Mapping, peak: Mapping) -> Optional[dict]:
    """The time that the whole launch cannot go below, and how long it took from its first release to its last end."""
    need, rows = node.get("needs") or {}, []
    for what, rate, unit, scale in (("bytes", "bytes_per_s", "MB", 1e6), ("flops", "flops_per_s", "GFLOP", 1e9)):
        if need.get(what) and peak.get(rate):
            per_s = f"{peak[rate] / 1e12:.3g} {'TB/s' if what == 'bytes' else 'TFLOP/s'}"
            why = f"{need[what] / scale:.4g} {unit} at the {peak.get('source', 'given')} peak of {per_s}"
            limit = "memory bandwidth" if what == "bytes" else "arithmetic"
            rows.append({"us": need[what] / peak[rate] * 1e6, "why": why, "limit": limit})
    best = max(rows, key=lambda r: r["us"], default=None)
    if best:
        cs = node["ctas"]
        best["took"] = max(c[5] for c in cs) - min(c[3] if c[3] is not None else c[2] for c in cs)
    return best


def _codegen(m: Mapping, node: Mapping, given: Mapping) -> dict:
    kernels = (m.get("perturbation") or {}).get("kernels") or {}
    for key in (node["name"], str(node.get("kind", "")), info.kernel_of(node)):
        row = given.get(key) or (kernels.get(key) or {}).get("codegen")
        if row:
            return row
    return {}


class _Found:
    """What one launch of a piece shows: causes, each with how well it is shown, its evidence, the change and the floor."""

    def __init__(self):
        self.causes, self.evidence, self.unknown, self.floor = {}, [], [], None

    def add(self, key, text, evidence, fit, sure="shown", floor=None):
        self.causes[key] = {"text": text, "evidence": evidence, "fit": fit, "sure": sure, "floor": floor}


def _look(m: Mapping, node: Mapping, by_cta: Mapping, peak: Mapping, cg: Mapping) -> _Found:
    """The rules for the work of one launch on the path. ``by_cta``: block -> its spans."""
    f, name = _Found(), node["name"]
    cta = max(by_cta, key=lambda c: sum(y - x for x, y, _ in by_cta[c]))
    spans = by_cta[cta]
    here, us = (sum(y - x for x, y, _ in v) for v in (spans, [x for v in by_cta.values() for x in v]))
    phases = _phases(node, cta, spans)
    normal = lambda k: (cg.get(k) or [None])[0]  # noqa: E731
    # the limit of the hardware, for the launch as a whole: its path piece can be a part of it
    floor = _floor(node, peak)
    if floor and floor["took"] < UNDER_FLOOR * floor["us"]:
        f.unknown.append(
            f"the floor of this piece: the launch took {floor['took']:.1f} µs, less than its floor of {floor['us']:.1f} µs ({floor['why']}). "
            "Slot(needs=...) or the peak is wrong, or a part of the bytes came from the cache"
        )
    elif floor:
        if us >= 0.8 * floor["took"]:
            f.floor = {k: floor[k] for k in ("us", "why", "limit")}
        else:
            f.unknown.append(
                f"the floor of this piece: the whole launch took {floor['took']:.1f} µs, its floor is {floor['us']:.1f} µs "
                f"({floor['why']}), and only {us:.1f} µs of it are on the path"
            )
        if floor["took"] <= AT_FLOOR * floor["us"]:
            what = "bytes" if floor["limit"] == "memory bandwidth" else "operations"
            f.add(
                "hardware_limit",
                f"{floor['limit']} limit",
                f"the launch took {floor['took']:.1f} µs, {floor['took'] / floor['us']:.2f} times its floor",
                f"nothing to gain from faster code: it runs at the {floor['limit']} limit. Only fewer {what} help, or other work beside it",
            )
    # the blocks against each other
    whole = "cta_wait_us" in node or not _wait_names(node)  # older maps do not say how long the other blocks waited
    times = {c[0]: _work_us(node, c) for c in node["ctas"]} if whole else {}
    near = _neighbours(m, node) if whole else None
    sms = 1 + max((c[1] for n in m["nodes"] for c in n.get("ctas", []) if c[1] is not None), default=-1)
    pile = _stacked(node, sms) if whole else None
    forced = pile if pile and pile["forced"] else None
    if forced:
        pile = None
        if cta in forced["beside"]:
            f.unknown.append(
                f"{name} has more blocks than the map shows SMs, so {len(forced['beside'])} of them share one. Those take {forced['slower']} "
                "times as long as the others: whether one block per SM would be faster is not known"
            )
    if pile and cta in pile["beside"]:
        f.add(
            "stacked_blocks",
            "two blocks of this launch on one SM",
            f"{len(pile['beside'])} of its blocks share an SM with another block of {name} and take {pile['slower']} times as long as the "
            f"{pile['alone']} others",
            f"one block of {name} per SM: start it when every SM has room, or make its blocks so large that two do not fit",
            sure="likely",
            floor={
                "us": min(pile["longest_alone_us"], times[cta]),
                "why": "the longest of its blocks that have an SM without another one",
                "limit": "one per SM",
            },
        )
        f.unknown.append("whether the blocks that share an SM also have more work: a run with one block per SM tells")
        others = {c: t for c, t in times.items() if c not in pile["beside"]}
        worst, mid = max(others, key=others.get), median(others.values())
        if mid > 0 and others[worst] >= UNEVEN * mid:
            f.add(
                "uneven_blocks",
                "uneven work between blocks",
                f"of the blocks with an SM of their own, block {worst} worked {others[worst]:.1f} µs, the median {mid:.1f} µs",
                "share the work evenly between the blocks",
                sure="likely",
            )
    if pile:  # what the sharing explains is not uneven work
        times = {c: t for c, t in times.items() if (c in pile["beside"]) == (cta in pile["beside"])}
    if near and near.get("slower", 0) >= SLOWER:
        other = near["launch"]
        f.add(
            "shared_sms",
            f"blocks of {other} on the same SMs",
            f"its blocks take {near['slower']} times as long where a block of {other} runs on their SM ({near['blocks_beside']} beside, "
            f"{near['blocks_alone']} alone)",
            f"start {other} later, or keep it off these SMs, if nothing on the path needs it yet",
            sure="likely",
            floor={"us": near["alone_us"], "why": f"its blocks without {other} beside them", "limit": "no neighbour"},
        )
        f.unknown.append(f"whether the blocks beside {other} simply have more work: a run without {other} tells")
    elif near and near["blocks_beside"] >= ENOUGH and "slower" not in near:
        f.unknown.append(
            f"{near['blocks_beside']} of its blocks shared their SM with {near['launch']}, and too few ran alone to compare: "
            "whether that slows it is not known. Measure it without that launch, or started later"
        )
    if "shared_sms" in f.causes:
        # a neighbour explains the difference between the groups: uneven work has to show inside one of them
        group = next((g for g in near["groups"] if cta in g), set())
        times = {c: t for c, t in times.items() if c in group}
    if len(times) >= ENOUGH:
        mean, mid = sum(times.values()) / len(times), median(times.values())
        if mid > 0 and times[cta] >= UNEVEN * mid and times[cta] - mean >= 0.1 * here and mean < here:
            slow = sum(1 for v in times.values() if v >= UNEVEN * mid)
            f.add(
                "uneven_blocks",
                "uneven work between blocks",
                f"block {cta} worked {times[cta]:.1f} µs, the median block {mid:.1f} µs; {slow} of {len(times)} blocks are more than "
                f"{100 * (UNEVEN - 1):.0f} % over the median",
                "share the work evenly between the blocks",
                sure="likely",
                floor={
                    "us": mean,
                    "why": "the mean of its blocks: what even shares would take",
                    "limit": "even shares",
                },
            )
            f.unknown.append(
                "whether the slow blocks have more work or run slower where they are: the times do not say it"
            )
    # work right after a wait in which the block stood ready, if other work follows that may be what needs the data
    order = [k for k in phases if k and k not in _wait_names(node)]
    for s in m["path"]:
        if (s["node"], s["cta"], s["kind"]) != (name, cta, "handoff") or not s.get("wait_producer"):
            continue
        nxt, prod, stood = (
            next(iter(_phases(node, cta, [(s["end"], s["end"] + 1e-3, None)])), None),
            s["producer"][0],
            s["wait_producer"],
        )
        later = sum(phases[k] for k in order[order.index(nxt) + 1 :]) if nxt in order else 0.0
        if later >= max(0.5, 0.05 * us) and phases[nxt] >= 0.5 * us:
            f.add(
                "work_behind_a_wait",
                f"`{nxt}` runs only after the wait, if it does not need the data of {prod} (see the source)",
                f"the block stood idle for {stood:.1f} µs until {prod} let it go on; `{nxt}` ({phases[nxt]:.1f} µs) runs right after that",
                f"if `{nxt}` does not need the data of {prod}, do it before the wait: up to {min(stood, phases[nxt]):.1f} µs less",
                sure="possible",
            )
    # work before the dependency wait that is on the path; waits summed over a loop may all lie in it
    loops = sum(
        i[1]
        for s in m["path"]
        if (s["node"], s["cta"]) == (name, cta)
        for i in (*s.get("inner", ()), *s.get("maybe", ()))
    )
    c = next(c for c in node["ctas"] if c[0] == cta)
    before = [(x, min(y, c[3]), w) for x, y, w in spans if c[3] is not None and x < c[3]]
    pre = {k: v for k, v in _phases(node, cta, before).items() if k} if before else {}
    prod = next(
        (s["producer"][0] for s in m["path"] if s["node"] == name and s["cta"] == cta and s.get("producer")), None
    )
    ran = next((n["ctas"] for n in m["nodes"] if n["name"] == prod), [])
    if sum(pre.values()) - loops >= 0.5 * us and ran:
        t, names = sum(pre.values()) - loops, ", ".join(f"`{k}`" for k in pre)
        end, took = max(x[5] for x in ran), max(x[5] for x in ran) - min(x[2] for x in ran)
        if c[2] >= end:
            f.add(
                "started_late",
                f"{name} started too late: {names} could have run beside {prod}",
                f"{names} ({t:.1f} µs) runs before the wait for {prod}, but this block started only after {prod} had ended",
                f"start {name} while {prod} still works (programmatic dependent launch): {names} then runs beside it, up to "
                f"{min(t, took):.1f} µs less",
            )
        else:
            f.evidence.append(f"{names} runs before the wait for {prod} and was still not done when {prod} had ended")
    for src, dst, *kind in m.get("edges", []):
        made = next((n["ctas"] for n in m["nodes"] if n["name"] == src), [])
        if dst == name and kind == ["programmatic"] and made:
            if median(x[2] for x in node["ctas"]) >= median(x[5] for x in made):
                f.evidence.append(
                    f"{name} was launched to start beside {src}, and most of its blocks started after those of {src} had ended"
                )
                f.unknown.append(
                    f"why it could not start beside {src}: {src} let it go late, or the SMs had no room (registers, shared memory, or "
                    "another division between shared memory and cache)"
                )
    # what the compiler said
    if normal("wgmma_serialized"):
        f.add(
            "wgmma_serialized",
            "serialized tensor-core instructions",
            f"compiler: wgmma instructions are serialized ({normal('wgmma_serialized')})",
            "faster code: let the compiler run the wgmma instructions overlapped",
            sure="likely",
        )
    spill = max(normal("spill_stores") or 0, normal("spill_loads") or 0)
    whole_kernel = max(phases.values()) >= NEARLY_ALL * sum(phases.values())
    if spill >= SPILLED:
        f.add(
            "registers_spilled",
            "registers in memory",
            f"compiler: {spill} bytes of registers per thread are kept in memory (spilled)"
            + ("" if whole_kernel else "; it does not say in which phase"),
            "faster code: fewer live values per thread, so that nothing is spilled",
            sure="likely" if whole_kernel else "possible",
        )
    elif spill:
        f.evidence.append(f"compiler: {spill} bytes of registers per thread are spilled; so few seldom matter")
    return f


def _work(m, name, group, peak, codegen, waiting_on) -> dict:
    nodes = {n["name"]: n for n in m["nodes"]}
    by: dict = {}
    for s in group:
        by.setdefault(s["node"], {}).setdefault(s["cta"], []).append((s["start"], s["end"], s.get("warp")))
    size = {n: sum(y - x for v in b.values() for x, y, _ in v) for n, b in by.items()}
    phases: dict = {}
    for n, ctas in by.items():
        for c, spans in ctas.items():
            for k, v in _phases(nodes[n], c, spans).items():
                phases[k] = phases.get(k, 0.0) + v
    us = sum(size.values()) - sum(i[1] for s in group for i in s.get("inner", ()))
    loops = sum(i[1] for s in group for i in s.get("inner", ()))
    phase, *others = sorted(phases, key=phases.get, reverse=True)
    if others and phases[phase] - loops < phases[others[0]]:  # without its loop waits it may not be the longest
        phase = None
    shown = {str(k or "(not marked)"): _r(v) for k, v in sorted(phases.items(), key=lambda kv: -kv[1])}
    d = {
        "where": {"launch": name, "phase": phase, "phases_us": shown},
        "us": us,
        "what": "work",
        "on_whom": None,
        "cause_id": None,
        "cause": None,
        "sure": None,
        "also": [],
        "floor": None,
        "evidence": [],
        "fits": [],
        "unknown": [],
    }
    idle = waiting_on.get(name)
    if idle and idle[0] >= 0.2 * us:
        d["evidence"].append(
            f"{idle[1]} stood ready and waited for it for {idle[0]:.1f} µs: {idle[1]} is not what is slow"
        )
    blind = [n for n in by if info.is_cupti_only(nodes[n]) or not nodes[n].get("ctas")]
    if blind:
        d["what"], d["cause_id"] = "unknown: work or waiting", "cannot_tell"
        d["unknown"].append(
            "the kernel has no marks: its bar is its whole interval, waits included. Mark it before calling it slow code"
        )
        d["fits"].append("none can be named yet: mark this kernel, or profile it on its own, first")
        return d
    early = sorted({p for s in group for p in s.get("early", ())})
    if early:
        d["unknown"].append(
            f"it was released while {', '.join(early)} still worked, and no mark says what it waits for from there: a part of this "
            "may be waiting"
        )
    if loops:
        d["unknown"].append(
            f"in which phase its loop waits lie: {loops:.1f} µs, not in the time above, still in the phases"
        )
    may = sum(i[1] for s in group for i in s.get("maybe", ()))
    if may:
        d["unknown"].append(f"up to {may:.1f} µs of this may be marked waits of a loop whose place is not known")
    looks = {
        n: _look(m, nodes[n], by[n], peak, _codegen(m, nodes[n], codegen))
        for n in sorted(by, key=size.get, reverse=True)
    }
    total, floors, kept = sum(size.values()), {}, []
    for key in CAUSE_ORDER:
        has = [n for n, f in looks.items() if key in f.causes]
        if not has:
            continue
        row, part = looks[has[0]].causes[key], sum(size[n] for n in has)
        where = f" (in {len(has)} of {len(looks)} launches; numbers of {has[0]})" if len(looks) > 1 else ""
        # true for some layers and not for the piece; "nothing to gain" has to hold for all of it
        if part < (NEARLY_ALL if key == "hardware_limit" else 0.5) * total:
            d["unknown"].append(
                f"only in {len(has)} of {len(looks)} launches, {part:.1f} of {total:.1f} µs: {row['text']} ({row['evidence']})"
            )
            continue
        kept.append((key, {**row, "evidence": row["evidence"] + where}))
    kept.sort(key=lambda kr: SURE_ORDER.index(kr[1]["sure"]))
    d["evidence"] += [row["evidence"] for _, row in kept]
    d["fits"] += [row["fit"] for _, row in kept]
    if len(kept) > 1 and kept[0][1]["sure"] != "shown":
        d["unknown"].append(
            f"which of these {len(kept)} causes holds most of the time: read "
            + (f"`{phase}` in the source" if phase else "the source")
        )
    if kept and kept[0][0] == "hardware_limit":
        d["fits"] = d["fits"][:1]
    for n, f in looks.items():
        own = [x for x in (f.floor, *(r["floor"] for k, r in f.causes.items() if k in dict(kept))) if x]
        if own:
            floors[n] = max(own, key=lambda x: x["us"])
    first = looks[next(iter(looks))]
    d["evidence"] += first.evidence
    d["unknown"] += first.unknown
    if len(floors) == len(looks):
        t, one = sum(x["us"] for x in floors.values()), floors[next(iter(looks))]
        many = f"sum over {len(looks)} launches; the first: " if len(looks) > 1 else ""
        d["floor"] = {
            "us": _r(t),
            "why": many + one["why"],
            "limit": one["limit"],
            "times_floor": _r(total / t) if t else None,
        }
    elif not any("floor of this piece" in u for u in d["unknown"]):
        d["unknown"].append(
            "how short it can get: declare the bytes or operations it cannot avoid, Slot(needs={'bytes': ...})"
        )
    if kept:
        (key, row), rest = kept[0], kept[1:]
        d["cause_id"], d["cause"], d["sure"], d["also"] = (
            key,
            row["text"],
            row["sure"],
            [r["text"] for _, r in rest],
        )
    else:
        if idle and idle[0] >= 0.5 * us:
            d["cause_id"], d["cause"], d["sure"] = (
                "slow_producer",
                f"slow producer: its own work, and {idle[1]} waits for it",
                "shown",
            )
        where = f"`{phase}`" if phase else "the kernel"
        cg = any(_codegen(m, nodes[n], codegen) for n in by)
        d["unknown"].append(
            f"why {where} takes this long: the map shows where, not why. Read its source"
            + ("" if cg else ", and run `check-kernel --build` for the compiler's messages")
        )
        d["fits"].insert(0, f"faster code in {where}")
    return d


def _wait(m, kind, name, producer, phase, group) -> dict:
    us = sum(s["end"] - s["start"] for s in group) if kind != "loop" else sum(i[1] for s, i in group)
    d = {
        "where": {"launch": name, "phase": phase},
        "us": us,
        "what": "waiting",
        "evidence": [],
        "fits": [],
        "unknown": [],
        "cause": None,
        "cause_id": None,
        "sure": None,
        "floor": None,
    }
    segs = group if kind != "loop" else [s for s, _ in group]
    if kind == "handoff":
        d["on_whom"] = f"{producer}, which had already {'published' if phase else 'ended'}"
        d["cause"], d["cause_id"] = "slow handoff", "slow_handoff"
        d["fits"].append(
            f"another way to tell {name} that {producer} is done; faster code in either kernel does not help"
        )
        others = [
            s["end"] - s["start"]
            for s in m["path"]
            if s["kind"] == "handoff"
            and not s.get("transit")
            and bool(s.get("phase")) == bool(phase)
            and s not in segs
            and s["end"] > s["start"]
        ]
        if others:
            d["floor"] = {"us": _r(min(others) * len(segs)), "why": "the shortest handoff of this kind in this map"}
        else:
            d["unknown"].append("how short it can get: this map has no other handoff of this kind to compare with")
        blocks = {n["name"]: n["ctas"] for n in m["nodes"]}
        ends = {s["producer"][0]: max((c[5] for c in blocks[s["producer"][0]]), default=0.0) for s in segs}
        late = [s for s in segs if any(c[0] == s["cta"] and c[2] >= ends[s["producer"][0]] for c in blocks[s["node"]])]
        if late and not phase:
            d["evidence"].append(f"{name} started only after {producer} had ended")
            d["fits"].append(f"start {name} while {producer} still runs, so that it stands ready when {producer} ends")
    elif kind == "transit":
        d["on_whom"] = "the link to the other GPUs: their data was sent and not seen yet"
        d["cause"], d["cause_id"] = "transfer between GPUs", "slow_transfer"
        d["fits"].append("fewer bytes or fewer steps between the GPUs")
        lat = ((m.get("comm") or {}).get("clock") or {}).get("clockfree_min_wait_ns")
        d["floor"] = (
            {"us": _r(lat / 1000 * len(segs)), "why": "the shortest receive of any GPU on its own clock"}
            if lat
            else None
        )
    elif kind == "skew":
        ranks = sorted({s.get("producer_rank") for s in segs if s.get("producer_rank") is not None})
        d["on_whom"] = (
            f"GPU {', '.join(map(str, ranks))}, which had not sent yet"
            if ranks
            else "another GPU that had not sent yet"
        )
        d["cause"], d["cause_id"] = "another GPU is late", "slow_peer"
        d["floor"] = {"us": 0.0, "why": "all GPUs send at the same time"}
        d["fits"].append(
            "look at what that GPU did before it sent (its own map). A change in this kernel does not help"
        )
    elif kind == "slot":
        d["on_whom"] = f"an SM: {producer} was on it" if producer else "an SM that was taken"
        own = producer == name
        d["cause"] = "more blocks than fit at once" if own else f"{producer} still held the SM"
        d["cause_id"] = "no_free_slot"
        d["fits"].append(
            "fewer or smaller blocks, so that all fit at once"
            if own
            else f"let {producer} leave its SMs earlier or start later, or make the blocks of both small enough to fit together"
        )
        d["unknown"].append("how short it can get")
    elif kind == "launch":
        d["on_whom"] = None
        d["unknown"].append("what happened before the first release: the map begins here")
    else:  # wait or loop: marked inside the kernel, no producer launch explains it
        on = segs[0].get("on") if kind == "wait" else group[0][1][3]
        if on == PEERS:
            d["on_whom"] = "another GPU"
            d["cause"], d["cause_id"] = "another GPU is late, or the transfer is slow", "slow_peer"
            d["fits"].append(
                "look at the other GPU first. A change in this kernel helps only if the other GPU waits for what this one sends"
            )
            sent = {n["name"]: n.get("last_sent_us") or 0.0 for n in m["nodes"]}
            held = (
                sum(min(s["end"], sent[s["node"]]) - s["start"] for s in segs if s["start"] < sent[s["node"]])
                if kind == "wait"
                else 0
            )
            if held > 0.1 * us:
                d["evidence"].append(
                    f"{held:.1f} µs of it passed before the last block of this launch had sent its own data"
                )
                d["unknown"].append(
                    "whether the other GPU needs that data before it answers. If so, this launch was late, not the other GPU"
                )
            d["unknown"].append(
                "whether the other GPU sent late or the data was long on its way: map all GPUs of the step"
            )
        elif on and on.startswith(SELF):
            doing = sorted({s["doing"] for s in segs if s.get("doing")})
            d["on_whom"] = f"the {on[len(SELF) :]} warps of its own block" + (
                f", which were in `{'`, `'.join(doing)}`" if doing else ""
            )
            d["cause"], d["cause_id"] = f"the {on[len(SELF) :]} warps are slower", "slow_role"
            d["fits"].append(
                f"make the {on[len(SELF) :]} warps faster or start them earlier; faster code in the waiting warps does not help"
            )
        elif on:
            d["on_whom"] = on
            d["unknown"].append(f"whether {on} was slow or had long published: its marks do not show when it published")
        else:
            d["on_whom"] = "unknown"
            d["unknown"].append(
                f"what {name} waited for before its release: no launch on an edge to it explains it. Add the missing edge to the graph"
                if phase == "waited"
                else f"what `{phase}` waits for: declare it, Slot(waits={{'{phase}': ...}})"
            )
        if d["floor"] is None:
            d["unknown"].append("how short it can get")
    if d["cause"]:
        d["sure"] = "likely" if any("whether the other GPU needs" in u for u in d["unknown"]) else "shown"
    return d


def diagnose(
    m: Mapping,
    top: int = 5,
    peak: Optional[Mapping] = None,
    prev: Optional[Mapping] = None,
    same: Sequence[Mapping] = (),
    codegen: Optional[Mapping] = None,
    same_prev: Sequence[Mapping] = (),
) -> dict:
    """``peak``: {"bytes_per_s", "flops_per_s", "source"} (default ``meta.peak``). ``prev``: the version before. ``same``:
    more maps of this version, for the noise. ``codegen``: kernel -> ``check-kernel --build`` resources."""
    span = float(m.get("span_us") or 0.0)
    peak = dict(peak or (m.get("meta") or {}).get("peak") or {})
    groups: dict = {}
    waiting_on: dict = {}
    for s in m.get("path", []):
        op, prod = op_of(s["node"]), (s.get("producer") or [None])[0]
        prod = op_of(prod) if prod else None
        if s.get("wait_producer") and prod:
            w = waiting_on.setdefault(prod, [0.0, op])
            w[0] += s["wait_producer"]
        for i in s.get("inner", ()):
            groups.setdefault(("loop", op, None, i[0]), []).append((s, i))
        kind = "transit" if s.get("transit") else s["kind"]
        groups.setdefault(
            (kind, op, prod if kind in ("handoff", "slot") else None, s.get("phase") if kind != "work" else None), []
        ).append(s)
    items = []
    for (kind, op, prod, phase), g in groups.items():
        d = _work(m, op, g, peak, codegen or {}, waiting_on) if kind == "work" else _wait(m, kind, op, prod, phase, g)
        if d["us"] <= 0:
            continue
        n = len({s["node"] for s in (g if kind != "loop" else [s for s, _ in g])})
        items.append({**d, "us": _r(d["us"]), "pct": _r(100 * d["us"] / span, 1) if span else None, "launches": n})
    items.sort(key=lambda d: -d["us"])
    step = ((m.get("perturbation") or {}).get("step") or {}).get("unstamped_us")
    out = {
        "schema": SCHEMA,
        "step_us": _r(span),
        "unmarked_step_us": step,
        "items": items[:top],
        "rest_us": _r(sum(d["us"] for d in items[top:])),
        "n_items": len(items),
    }
    lost = span - sum(s["end"] - s["start"] for s in m.get("path", []))
    if abs(lost) > 0.05 + 0.002 * len(m.get("path", [])):
        out["warning"] = f"{lost:.1f} µs of the step are on no path segment: do not use this map"
    if prev is not None:
        g = out["against"] = against(prev, m, same, same_prev)
        back = next((r for r in g["moved"] if r["delta_us"] > 0), None) if g.get("verdict") else None
        for d in items if back else ():
            hidden = (back["prev_us"] or 0.0) <= 0.3 * back["cur_us"]
            if hidden and d["what"] == "work" and back["segment"] == f"work {d['where']['launch']}":
                d["also"] = [x for x in (d["cause"], *d["also"]) if x]
                d["cause_id"], d["sure"] = "exposed_by_the_last_change", "shown"
                d["cause"] = "the last change brought this work, hidden before, onto the path"
                d["evidence"].insert(
                    0, f"on the path: {back['prev_us'] or 0} µs before the last change, {back['cur_us']} µs now"
                )
    return out


def _by_op(m: Mapping) -> dict:
    """The map with the path's launches named without their layer, so that layers add up; ``launch`` keeps the name."""
    path = []
    for s in m.get("path", []):
        prod = s.get("producer")
        path.append(
            {
                **s,
                "launch": s["node"],
                "node": op_of(s["node"]),
                **({"producer": [op_of(prod[0]), *prod[1:]]} if prod else {}),
            }
        )
    return {**m, "path": path}


def against(prev: Mapping, cur: Mapping, same: Sequence[Mapping] = (), same_prev: Sequence[Mapping] = ()) -> dict:
    """What moved since the version before, and what came back elsewhere."""
    prev, cur, *more = (_by_op(x) for x in (prev, cur, *same, *same_prev))
    a, b = segments(prev), segments(cur)
    noise = noise_of([cur, *more[: len(same)]], [prev, *more[len(same) :]])
    limit = lambda k: noise["segments"].get(k, noise["any"]) if noise else None  # noqa: E731
    rows = []
    for k in {*a, *b}:
        d = b.get(k, 0.0) - a.get(k, 0.0)
        rows.append(
            {"segment": k, "prev_us": _r(a.get(k)), "cur_us": _r(b.get(k)), "delta_us": _r(d), "noise_us": _r(limit(k))}
        )
    moved = [
        r
        for r in rows
        if abs(r["delta_us"]) > (r["noise_us"] if r["noise_us"] is not None else 0.02 * (prev.get("span_us") or 0))
        and not r["segment"].startswith("producer-working")
    ]
    moved.sort(key=lambda r: -abs(r["delta_us"]))
    saved = -sum(r["delta_us"] for r in moved if r["delta_us"] < 0)
    lost = sum(r["delta_us"] for r in moved if r["delta_us"] > 0)
    out = {
        "prev_us": _r(prev.get("span_us")),
        "cur_us": _r(cur.get("span_us")),
        "delta_us": _r((cur.get("span_us") or 0) - (prev.get("span_us") or 0)),
        "saved_us": _r(saved),
        "lost_us": _r(lost),
        "noise": "measured" if noise else "not measured",
        "step_noise_us": noise["span"] if noise else None,
        "moved": moved[:8],
    }
    grown = [r for r in moved if r["delta_us"] > 0 and r["segment"].startswith("work ")]
    nodes = [{n["name"]: n for n in x["nodes"]} for x in (prev, cur)]
    for r in grown[:3]:
        ph = []
        for x, by in zip((prev, cur), nodes):
            t: dict = {}
            for s in x["path"]:
                if s["kind"] == "work" and s["node"] == r["segment"][5:]:
                    for k, us in _phases(by[s["launch"]], s["cta"], [(s["start"], s["end"], s.get("warp"))]).items():
                        t[k or "(not marked)"] = t.get(k or "(not marked)", 0.0) + us
            ph.append(t)
        d = {k: ph[1].get(k, 0.0) - ph[0].get(k, 0.0) for k in {*ph[0], *ph[1]}}
        if d:
            k = max(d, key=d.get)
            r["phase"], r["phase_delta_us"] = k, _r(d[k])
    if lost >= 0.5 * saved > 0:
        big = next((r for r in moved if r["delta_us"] > 0), None)
        out["verdict"] = (
            f"{saved:.1f} µs were saved and {lost:.1f} µs came back elsewhere, most in `{big['segment']}`"
            + (f", phase `{big['phase']}`" if big.get("phase") else "")
            + ": the change moved the time"
        )
    return out


def render_text(d: Mapping) -> str:
    L = [
        f"schema: {d['schema']}",
        f"step: {d['step_us']} µs in the marked build"
        + (
            f", {d['unmarked_step_us']} µs without marks (this number decides)"
            if d.get("unmarked_step_us")
            else ". The time without marks decides; it is not in this map"
        ),
    ]
    if d.get("warning"):
        L.append("WARNING: " + d["warning"])
    for i, x in enumerate(d["items"], 1):
        w = x["where"]
        L.append("")
        L.append(
            f"{i}. {w['launch']}"
            + (f", phase `{w['phase']}`" if w.get("phase") else "")
            + f": {x['us']} µs, {x['pct']} % of the step"
            + (f", {x['launches']} launches" if x["launches"] > 1 else "")
        )
        if len(w.get("phases_us") or {}) > 1:
            L.append("   phases:       " + ", ".join(f"{k} {v}" for k, v in w["phases_us"].items()))
        L.append(f"   work or wait: {x['what']}" + (f", on {x['on_whom']}" if x.get("on_whom") else ""))
        L.append(
            "   cause:        "
            + (f"{x['sure']}: " if x["sure"] in ("likely", "possible") else "")
            + (x["cause"] or "unknown")
            + "".join(f"; also: {c}" for c in x.get("also", ()))
        )
        f = x.get("floor")
        L.append("   floor:        " + (f"{f['us']} µs ({f['why']})" if f else "unknown"))
        L.extend("   evidence:     " + e for e in x["evidence"])
        L.extend("   change:       " + c for c in x["fits"] or ["unknown"])
        L.extend("   not known:    " + u for u in x["unknown"])
    if d["rest_us"]:
        L += ["", f"the other {d['n_items'] - len(d['items'])} pieces: {d['rest_us']} µs together"]
    if g := d.get("against"):
        L += [
            "",
            f"against the version before: {g['prev_us']} -> {g['cur_us']} µs ({g['delta_us']:+.1f}), noise of one version "
            + (
                f"{g['step_noise_us']} µs" if g["step_noise_us"] is not None else "not measured: map this version twice"
            ),
        ]
        for r in g["moved"]:
            L.append(
                f"   {r['delta_us']:+8.1f} µs  {r['segment']}  ({r['prev_us'] or 0} -> {r['cur_us'] or 0})"
                + (f", phase `{r['phase']}` {r['phase_delta_us']:+.1f}" if r.get("phase") else "")
            )
        if g.get("verdict"):
            L.append("   " + g["verdict"])
    return "\n".join(L)

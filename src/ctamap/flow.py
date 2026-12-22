"""Per-warp phase flow. Declarations describe the kernel; timestamps only measure it."""
from collections import Counter, defaultdict
from statistics import median

from .info import _union
from .overlay import _intersect, _len


def validate(spec, phases, roles=()):
    if not isinstance(spec, dict) or set(spec) - {"series", "overflow", "requires", "windows", "parallel", "loop"}:
        raise ValueError("invalid phase flow")
    names = set(phases)
    refs = []
    for label, marks in spec.get("series", {}).items():
        if not label or not isinstance(marks, (list, tuple)) or not marks or len(set(marks)) != len(marks):
            raise ValueError("series needs distinct per-iteration marks")
        refs.extend(marks)
    if not set(spec.get("overflow", {})) <= set(spec.get("series", {})):
        raise ValueError("unknown overflow series")
    refs.extend(spec.get("overflow", {}).values())
    if "loop" in spec:
        loop = spec["loop"]
        groups, cap = loop["groups"], loop["capacity"]
        labels = [x for g in groups for x in g]
        if (not groups or not all(groups) or len(labels) != len(set(labels)) or not 0 < cap <= 46
                or len(phases) > 50 or "loop_tail" not in names
                or spec.get("series") != {x: [x + str(i) for i in range(cap)] for x in labels}):
            raise ValueError("invalid counted loop")
    parents = defaultdict(set)
    for src, dst in spec.get("requires", []):
        parents[dst].add(src)
        refs.extend((src, dst))
    for w in spec.get("windows", []):
        if set(w) - {"movable"} != {"issue", "wait_begin", "wait_end", "work_begin", "work_end"}:
            raise ValueError("window requires issue, wait_begin, wait_end, work_begin, work_end")
        refs.extend(v for k, v in w.items() if k != "movable")
    for pair in spec.get("parallel", []):
        if len(pair) != 2:
            raise ValueError("parallel needs two (role, begin, end) intervals")
        for role, a, b in pair:
            if role not in roles:
                raise ValueError(f"unknown warp role: {role}")
            refs.extend((a, b))
    if set(refs) - names:
        raise ValueError(f"unknown phase marks: {set(refs) - names}")
    for dst in parents:
        seen, todo = set(), list(parents[dst])
        while todo:
            src = todo.pop()
            if src == dst:
                raise ValueError("cyclic phase dependency; use distinct iteration marks")
            if src not in seen:
                seen.add(src)
                todo.extend(parents.get(src, ()))


def check_loop(slot, times, count, checked_shapes):
    loop = slot.flow["loop"]
    cap = loop["capacity"]
    t = {k: v for k, v in zip(slot.all_phases[4:], times[4:]) if v is not None}
    if ("loop_tail" in t) != (count > cap):
        raise ValueError(f"{slot.name}: loop tail disagrees with count")
    if list(t.values()) != sorted(t.values()):
        raise ValueError(f"{slot.name}: out-of-order loop stamps")
    # Only the presence test is shared within one slot. Check timing on every warp.
    shape = (count, tuple(t))
    if shape not in checked_shapes:
        for i in range(cap):
            for group in loop["groups"]:
                if sum(x + str(i) in t for x in group) != int(i < count):
                    raise ValueError(f"{slot.name}: missing or conflicting {group} at iteration {i}")
        if len(checked_shapes) < 64:
            checked_shapes.add(shape)
    for src, dst in slot.flow.get("requires", []):
        if src in t and dst in t and t[src] > t[dst]:
            raise ValueError(f"{slot.name}: reversed dependency {src} -> {dst}")


def _blocked(spec, window):
    # A declared wait result cannot be consumed before that wait finishes.
    downstream = {window["wait_end"]}
    for _ in spec.get("requires", []):
        downstream.update(b for a, b in spec["requires"] if a in downstream)
    # A shared boundary timestamp alone is not a dependency. A declared
    # edge to the start of work (even through intermediate marks) is.
    return window["work_end"] in downstream or (
        window["work_begin"] != window["wait_end"] and window["work_begin"] in downstream)


def annotate(node, spec):
    """Replay only retained rows when the full raw capture is unavailable."""
    from dataclasses import replace
    from .record import Slot, WarpStamp
    from .walk import ctas_from_map
    phases = node.get("phases", [])
    roles = sorted({r[1] for rows in node.get("warps", {}).values() for r in rows})
    validate(spec, phases, roles)
    slot = Slot(node["name"], phases=tuple(phases[4:]), roles=tuple(roles), flow=spec)
    ctas = ctas_from_map({"nodes": [node]})[0]

    def retained():
        for cta in ctas:
            key = str(cta.cta)
            acc = defaultdict(list)
            for w, phase, us, count in node.get("acc", {}).get(key, []):
                acc[w].append((phases.index(phase), us * 1000, count))
            rows = node.get("warps", {}).get(key, [])
            counts = node.get("warp_iterations", {}).get(key, {})
            if rows:
                yield replace(cta, warps=tuple(
                    WarpStamp(w, roles.index(role), tuple(None if v is None else v * 1000 for v in times), tuple(acc[w]),
                              counts.get(str(w)))
                    for w, role, *times in rows))
    result = measure(slot, retained())
    if not result:
        raise ValueError("no retained warp measurements")
    kept = sum(bool(node["warps"].get(str(c.cta))) for c in ctas)
    result["retained_ctas"] = kept
    result["map_ctas"] = len(node["ctas"])
    result["population"] = f"retained map warps only: {kept}/{result['map_ctas']} map CTAs"
    node["phase_flow"] = result


def measure(slot, ctas):
    """Measure before representative CTA selection. Never sum parallel warps as elapsed time."""
    spec = slot.flow or {}
    if "loop" in spec:
        repeated = {m for marks in spec["series"].values() for m in marks}
        singles = [x for x in slot.phases if x not in repeated and x != "loop_tail"]
    hist = defaultdict(Counter)
    samples = [dict(valid=[], invalid=0) for _ in spec.get("windows", [])]
    edges = [dict(observed=0, reversed=0) for _ in spec.get("requires", [])]
    parallel = [dict(intervals=pair, recorded_ctas=0, partial_ctas=0, missing_intervals=0,
                     reversed_intervals=0, values=[]) for pair in spec.get("parallel", [])]
    blocked = [_blocked(spec, w) for w in spec.get("windows", [])]
    warps = 0
    for cta in ctas:
        intervals = defaultdict(list)
        for warp in cta.warps:
            warps += 1
            for k, _, count in warp.acc:
                hist[("acc_mod_32768", slot.all_phases[k])][count] += 1
            if not spec:
                continue
            t = {k: v for k, v in zip(slot.all_phases, warp.t) if v is not None}
            if parallel and 0 <= warp.role < len(slot.roles):
                intervals[slot.roles[warp.role]].append(t)
            if warp.iterations is not None:
                hist[("device_counter", "iterations")][warp.iterations] += 1
            if "loop" in spec:
                for label in singles:
                    hist[("phase_presence", label)][int(label in t)] += 1
            for label, marks in spec.get("series", {}).items():
                extra = spec.get("overflow", {}).get(label) in t or ("loop" in spec and "loop_tail" in t)
                hist[("lower_bound" if extra else "iteration_marks", label)][sum(m in t for m in marks)] += 1
            for edge, (src, dst) in zip(edges, spec.get("requires", [])):
                if src in t and dst in t:
                    edge["observed"] += 1
                    edge["reversed"] += t[src] > t[dst]
            for sample, w in zip(samples, spec.get("windows", [])):
                if any(v not in t for k, v in w.items() if k != "movable"):
                    continue
                issue, begin, end, a, b = (t[w[k]] for k in
                    ("issue", "wait_begin", "wait_end", "work_begin", "work_end"))
                if not (issue <= begin <= end and a <= b):
                    sample["invalid"] += 1
                    continue
                # Issue and wait return bound outstanding time; they do not timestamp DMA completion.
                covered = max(0, min(begin, b) - max(issue, a))
                # Only declared movable work still after the wait can fill it.
                candidate = min(end - begin, max(0, b - max(a, end)))
                sample["valid"].append((covered, end - begin, candidate, cta.cta, warp.warp,
                                        issue, begin, end, a, b))
        for row in parallel:
            row["recorded_ctas"] += 1
            sides = []
            partial = False
            for role, a, b in row["intervals"]:
                spans = []
                for t in intervals[role]:
                    if a not in t or b not in t:
                        row["missing_intervals"] += 1
                    elif t[a] > t[b]:
                        row["reversed_intervals"] += 1
                    else:
                        spans.append((t[a], t[b]))
                partial |= len(spans) != len(intervals[role])
                sides.append(spans)
            # Equal stamps are a measured zero, even though union drops empty spans.
            if all(sides):
                row["partial_ctas"] += partial
                row["values"].append((cta.cta, _intersect(*map(_union, sides))))
    if not warps or not (spec or hist):
        return None
    windows = []
    for w, sample, block in zip(spec.get("windows", []), samples, blocked):
        v = sample["valid"]
        row = dict(w, observed=len(v), invalid=sample["invalid"], blocked_by_dependency=block)
        if v:
            row["median_us"] = {label: round(median(x[i] for x in v) / 1000, 3)
                                for i, label in enumerate(("work_before_wait", "wait", "candidate_cap"))}
            if block:
                row["median_us"]["candidate_cap"] = 0.0
            elif w.get("movable") is not True:
                row["median_us"]["candidate_cap"] = None
            x = max(v, key=lambda x: x[1])
            if x[0] > 0:
                row["work_before_longest_wait_us"] = [round(max(x[5], x[8]) / 1000, 3),
                                                      round(min(x[6], x[9]) / 1000, 3)]
            row["longest_wait"] = dict(cta=x[3], warp=x[4], times_us={
                k: round(t / 1000, 3) for k, t in zip(
                    ("issue", "wait_begin", "wait_end", "work_begin", "work_end"), x[5:])})
        windows.append(row)
    for row in parallel:
        values = row.pop("values")
        row["observed_ctas"] = len(values)
        if values:
            row["median_overlap_us"] = round(median(_len(iv) for _, iv in values) / 1000, 3)
            c, spans = max(values, key=lambda v: _len(v[1]))
            row["max_overlap_cta"] = c
            row["overlap_us"] = [[round(t / 1000, 3) for t in iv] for iv in spans]
    return {"population": "all recorded warps", "warps": warps, "parallel": parallel,
            "scope": "Recorded warps. Series and dependencies declared by kernel. Parallel = observed interval "
                     "intersection per CTA. phase_presence is a stamp flag, not a repetition count. "
                     "Candidate cap assumes declared movable work; not a speedup. "
                     "Issue to wait return does not measure DMA duration.",
            "counts": [dict(phase=k, source=source, warps_by_count={str(n): v for n, v in sorted(h.items())})
                       for (source, k), h in hist.items()],
            "declared_dependencies": [dict(producer=a, consumer=b, **edge)
                                      for (a, b), edge in zip(spec.get("requires", []), edges)],
            "windows": windows}


def evidence_lines(report):
    """Keep measured overlap separate from hypothetical work movement in both readers."""
    for edge in report.get("declared_dependencies", ()):
        yield (f"declared {edge['producer']} → {edge['consumer']}: {edge['observed']} observed, "
               f"{edge.get('reversed', 'unknown')} reversed")
    for r in report.get("parallel", ()):
        label = " ∩ ".join(":".join(x) for x in r["intervals"])
        if "recorded_ctas" in r:
            label += (f" ({r['observed_ctas']}/{r['recorded_ctas']} CTAs observed, {r['partial_ctas']} partial; "
                      f"{r['missing_intervals']} missing, {r['reversed_intervals']} reversed warp intervals)")
        else:
            label += f" ({r['observed_ctas']} CTAs observed)"
        if not r["observed_ctas"]:
            yield f"{label}: overlap not recorded"
            continue
        spans = ", ".join(f"{a}–{b} µs" for a, b in r["overlap_us"]) or "none"
        yield (f"{label}: {r['median_overlap_us']} µs median observed overlap; "
               f"CTA {r['max_overlap_cta']} max: {spans}")
    for r in report.get("windows", ()):
        label = (f"{r['issue']} → {r['wait_begin']} → {r['wait_end']}, "
                 f"work {r['work_begin']} → {r['work_end']} ({r['observed']} observed, {r['invalid']} invalid)")
        if not r["observed"]:
            yield f"{label}: not recorded"
            continue
        m = r["median_us"]
        cap = m["candidate_cap"]
        limit = ("blocked by dependency" if r["blocked_by_dependency"] else
                 "mobility unknown" if cap is None else f"movable work cap {cap} µs (not a speedup)")
        yield (f"{label}: median {m['work_before_wait']} µs work before wait, "
               f"{m['wait']} µs wait; {limit}")

"""Compare two maps of the same step shape, segment by segment (µSmith App. H: each promoted version's map against the
previous one). The unstamped step time decides whether a version is kept; this says where the walked path changed.

Segment names (all µs):

- ``work <node>``: the path's work on the node (summed over its segments);
- ``handoff <producer> -> <node>``: producer finished, consumer not yet released;
- ``producer-working <producer> -> <node>``: the consumer was resident and waited while its producer still worked
  (overlapped: not part of the span; a shorter producer shows here);
- ``wait <node> (<phase> on <what>)``: a marked wait inside the kernel that no producer launch explains (``on ?``: nobody
  known). The part of ``work`` that was such a wait, summed over a loop, is here and not in ``work``;
- ``slot <node>``, ``launch <node>``: waits for an SM slot / the first launch.

Proposal segments (``segment_value``) also accept ``kind <kind> <work|handoff|slot|launch|wait|wait_producer>`` (the path's
total of one kernel kind), ``total <category>`` and ``span``. Nodes are matched by name, so a renamed or fused node
shows as one segment gone and one new.
"""
from __future__ import annotations

import json
import re
from statistics import stdev
from typing import Mapping, Optional, Sequence

from .info import gpu_identity, gpu_label, issue_text, opaque, render_opaque_text


def wait_name(node: str, phase, on) -> str:
    return f"wait {node} ({phase} on {on or '?'})"


def segments(m: Mapping) -> dict[str, float]:
    out: dict[str, float] = {}

    def add(k: str, v: float) -> None:
        out[k] = round(out.get(k, 0.0) + v, 3)

    for s in m.get("path", []):
        d = (s["end"] or 0.0) - (s["start"] or 0.0)
        node = s["node"]
        if s["kind"] == "work":
            for phase, us, _, on in s.get("inner", ()):
                add(wait_name(node, phase, on), us)
                d -= us
            add(f"work {node}", d)
        elif s["kind"] == "wait":
            add(wait_name(node, s.get("phase"), s.get("on")), d)
        elif s["kind"] == "handoff" and s.get("transit"):  # comm: transit + poll after the last peer sent
            add(f"handoff {node}@peers -> {node}", d)
        elif s["kind"] == "handoff":
            prod = s.get("producer", ["?"])[0]
            add(f"handoff {prod} -> {node}", d)
        else:
            add(f"{s['kind']} {node}", d)
        if s.get("wait_producer"):
            prod = s.get("producer", ["?"])[0]
            add(f"producer-working {prod} -> {node}", s["wait_producer"])
    return out


def noise_of(*versions: Sequence[Mapping]) -> Optional[dict]:
    """How much two maps can differ with nothing changed. Each argument: the maps of one version; those with two or more count.
    {"maps", "span", "segments": {name: µs}, "any"}: 2.8 standard deviations (the difference of two maps is larger in 1 of 20 cases).
    With few maps the deviation of one segment is badly known, so none gets less than the mean (``any``) over all segments."""
    groups = [g for g in versions if len(g) > 1]
    if not groups:
        return None
    paths = [[segments(x) for x in g] for g in groups]
    names = set().union(*(p for g in paths for p in g))
    dev = {k: [stdev([p.get(k, 0.0) for p in g]) for g in paths] for k in names}
    mean = (sum(v * v for d in dev.values() for v in d) / max(len(names) * len(groups), 1)) ** .5
    span = max(stdev([float(x.get("span_us") or 0.0) for x in g]) for g in groups)
    return {"maps": sum(map(len, groups)), "span": round(2.8 * max(span, mean), 3), "any": round(2.8 * mean, 3),
            "segments": {k: round(2.8 * max(*d, mean), 3) for k, d in dev.items()}}


def segment_value(m: Mapping, segment: str) -> Optional[float]:
    """The length (µs) of a proposal's segment in a map (see ``mapstore``): a ``segments`` name, ``kind <kind>
    <category>``, ``total <category>`` or ``span``; None if the map has no such segment."""
    p = segment.split()
    if segment == "span":
        return m.get("span_us")
    if len(p) == 3 and p[0] == "kind":
        v = m.get("by_kind_us", {}).get(p[1], {}).get(p[2])
        return None if v is None else round(v, 3)
    if len(p) == 2 and p[0] == "total":
        v = m.get("totals_us", {}).get(p[1])
        return None if v is None else round(v, 3)
    return segments(m).get(segment)


def check_proposals(props: list, prev: Mapping, cur: Mapping) -> list[dict]:
    out = []
    for e in props:
        a, b = segment_value(prev, e["segment"]), segment_value(cur, e["segment"])
        out.append({**e, "prev_us": a, "cur_us": b,
                    "reached": None if b is None else b <= e["target_us"]})
    return out


def _iteration_changes(prior, node):
    """Count changes by recorded CTA/warp ID, including shifts hidden by equal histograms."""
    old = prior.get("warp_iterations") or {}
    new = node.get("warp_iterations") or {}
    if old == new:
        return None
    matched = changed = added = removed = 0
    examples = []
    for cta in sorted(old.keys() | new.keys(), key=int):
        a, b = old.get(cta, {}), new.get(cta, {})
        for warp in sorted(a.keys() | b.keys(), key=int):
            if warp not in a:
                added += 1
            elif warp not in b:
                removed += 1
            else:
                matched += 1
                changed += a[warp] != b[warp]
            if a.get(warp) != b.get(warp) and len(examples) < 3:
                examples.append(dict(cta=int(cta), warp=int(warp), prev=a.get(warp), cur=b.get(warp)))
    return dict(matched=matched, changed=changed, added_records=added, removed_records=removed, examples=examples)


def _scope(m):
    meta = m.get("meta") or {}
    device = gpu_identity(m)["device"]
    return dict(rank=meta.get("rank"), device=meta.get("device") if device is None else device)


def _changes(prev, cur, kernel, scope):
    """Report changes in what was measured separately from changes in path time."""
    def fields(flow, section, *keys):
        # Ignore timing values, example CTA IDs and declaration order.
        rows = [{k: r[k] for k in keys if k in r} for r in flow.get(section, [])]
        return sorted(rows, key=json.dumps)

    def evidence(node):
        flow = node.get("phase_flow") or {}
        counts = sorted(flow.get("counts", []), key=lambda r: (r["phase"], r["source"]))
        warps = {r[0] for rows in (node.get("warps") or {}).values() for r in rows}  # maps before "writers" existed
        return dict(source=node.get("source"), writers=node.get("writers") or sorted(warps) or None, grid=node.get("grid"), roles=node.get("roles"),
                    phases=node.get("phases"), jobs=node.get("jobs"), clock=node.get("phase_clock"),
                    issue_phases=node.get("issue_phases"),
                    population=flow.get("population"), warps=flow.get("warps"),
                    dependencies=sorted((d["producer"], d["consumer"])
                                        for d in flow.get("declared_dependencies", [])),
                    dependency_coverage=fields(flow, "declared_dependencies", "producer", "consumer",
                                               "observed", "reversed"),
                    parallel=fields(flow, "parallel", "intervals", "observed_ctas", "recorded_ctas",
                                    "partial_ctas", "missing_intervals", "reversed_intervals"),
                    windows=fields(flow, "windows", "issue", "wait_begin", "wait_end", "work_begin",
                                   "work_end", "movable", "blocked_by_dependency", "observed", "invalid"),
                    counts=counts)
    def identity(n, side):
        return {k: n[k] if n.get(k) is not None else v for k, v in scope[side].items()}

    def key(n, side):
        return n["name"], tuple(None if v is None else str(v) for v in identity(n, side).values())

    old = {key(n, "prev"): n for n in prev.get("nodes", [])}
    for node in cur.get("nodes", []):
        name = node["name"]
        prior = old.get(key(node, "cur"))
        if not prior:
            continue
        if kernel and not any(re.search(kernel, k) for k in (name, node.get("kind", ""), prior.get("kind", ""))):
            continue
        a, b = evidence(prior), evidence(node)
        changes = {k: {"prev": a[k], "cur": b[k]} for k in a if a[k] != b[k]}
        iterations = _iteration_changes(prior, node)
        if iterations:
            changes["warp_iterations"] = iterations
        if changes:
            yield {"node": name, "changed": list(changes), **changes,
                   **{k: v for k, v in identity(node, "cur").items() if v is not None}}


def compare(prev: Mapping, cur: Mapping, top: int = 25, kernel: Optional[str] = None,
            same_prev: Sequence[Mapping] = (), same_cur: Sequence[Mapping] = ()) -> dict:
    """``same_prev`` / ``same_cur``: more maps of the two versions. They give the noise limit: a segment that moved by less
    than it differs within one version did not move."""
    scope = dict(prev=_scope(prev), cur=_scope(cur))
    before, after = prev.get("meta") or {}, cur.get("meta") or {}
    conditions = {k: dict(prev=before.get(k), cur=after.get(k))
                  for k in ("key", "workload", "shape", "batch", "batch_size", "context", "level", "target")
                  if before.get(k) != after.get(k)}
    a, b = segments(prev), segments(cur)
    rows = []
    keys = set(a) | set(b)
    if kernel:
        from .summary import segment_matcher

        ka, kb = segment_matcher(prev, kernel), segment_matcher(cur, kernel)
        keys = {k for k in keys if ka(k) or kb(k)}
    for k in keys:
        pa, pb = a.get(k), b.get(k)
        rows.append({"segment": k, "prev_us": pa, "cur_us": pb, "delta_us": round((pb or 0.0) - (pa or 0.0), 3),
                     "status": "gone" if pb is None else "new" if pa is None else "both"})
    noise = noise_of([prev, *same_prev], [cur, *same_cur])
    for r in rows if noise else ():
        r["noise_us"] = noise["segments"].get(r["segment"], noise["any"])
        r["moved"] = abs(r["delta_us"]) > r["noise_us"]
    rows.sort(key=lambda r: -abs(r["delta_us"]))
    tp, tc = prev.get("totals_us", {}), cur.get("totals_us", {})
    kinds = sorted(set(tp) | set(tc))
    bk = {}
    for k in set(prev.get("by_kind_us", {})) | set(cur.get("by_kind_us", {})):
        x, y = prev.get("by_kind_us", {}).get(k, {}), cur.get("by_kind_us", {}).get(k, {})
        bk[k] = {c: round(y.get(c, 0.0) - x.get(c, 0.0), 3) for c in set(x) | set(y)}
    if kernel:
        bk = {k: v for k, v in bk.items() if re.search(kernel, k)}
    return {
        "span_us": {"prev": prev.get("span_us"), "cur": cur.get("span_us"),
                    "delta": round((cur.get("span_us") or 0.0) - (prev.get("span_us") or 0.0), 3)},
        "totals_delta_us": {k: round(tc.get(k, 0.0) - tp.get(k, 0.0), 3) for k in kinds},
        "by_kind_delta_us": dict(sorted(bk.items(), key=lambda kv: -sum(abs(v) for v in kv[1].values()))),
        "noise": {"span_us": noise["span"], "maps": noise["maps"]} if noise else None,
        "segments": rows[:top] if top else rows,
        "n_segments": len(rows),
        "map_identity": scope,
        "changed_conditions": conditions,
        "measurement_changes": list(_changes(prev, cur, kernel, scope)),
        "meta": {"prev": prev.get("meta", {}), "cur": cur.get("meta", {})},
        "opaque": opaque(cur),
        "perturbation": {"prev": (prev.get("perturbation") or {}).get("step"),
                         "cur": (cur.get("perturbation") or {}).get("step")},
    }


def compare_groups(prev: Mapping, cur: Mapping, by: str, kernel: Optional[str] = None, top: int = 25) -> dict:
    """The path of both maps aggregated per ``by`` (``query.group_path``: kind, op = node name with the layer index
    -> ``*``, node, layer, pair) and joined: per group prev / cur on-span µs (work + handoff + slot + launch), the
    work and the producer-working µs, launches on the path, delta."""
    import re

    from .query import Filter, group_path, path_rows, sort_key

    rx = re.compile(kernel) if kernel else None

    def rows_of(m: Mapping) -> list:  # the segments of the nodes whose name or kernel kind matches
        rs = path_rows(m, Filter())
        return rs if rx is None else [r for r in rs if rx.search(r["node"]) or rx.search(str(r["node_kind"]))]

    ga = {g["key"]: g for g in group_path(rows_of(prev), by)}
    gb = {g["key"]: g for g in group_path(rows_of(cur), by)}
    rows = []
    for k in set(ga) | set(gb):
        x, y = ga.get(k) or {}, gb.get(k) or {}
        rows.append({"key": k, "prev_us": x.get("on_span_us"), "cur_us": y.get("on_span_us"),
                     "delta_us": round((y.get("on_span_us") or 0.0) - (x.get("on_span_us") or 0.0), 3),
                     "prev_work": x.get("work"), "cur_work": y.get("work"),
                     "prev_producer_working": x.get("producer_working"),
                     "cur_producer_working": y.get("producer_working"),
                     "prev_launches": x.get("launches", 0), "cur_launches": y.get("launches", 0)})
    rows.sort(key=lambda r: (-abs(r["delta_us"]), sort_key(r["key"])))
    return {"by": by, "kernel": kernel, "n": len(rows), "rows": rows[:top] if top else rows}


def render_text(d: Mapping) -> str:
    sp = d["span_us"]
    lines = [f"walked path {sp['prev']} -> {sp['cur']} µs ({sp['delta']:+.2f})",
             "totals: " + ", ".join(f"{k} {v:+.2f}" for k, v in d["totals_delta_us"].items()),
             (f"noise: from {d['noise']['maps']} maps of the same versions, the step moves by up to {d['noise']['span_us']} µs with nothing "
              "changed; a segment marked ~ moved by less than its own noise" if d.get("noise") else
              "noise: not measured. Map one version twice to know which of these differences are real"),
             f"{'segment':<70} {'prev':>9} {'cur':>9} {'delta':>9}"]
    if conditions := d.get("changed_conditions"):
        def value(x):
            return "unspecified" if x is None else json.dumps(x, ensure_ascii=False, sort_keys=True)
        lines.insert(0, "changed conditions: " + "; ".join(
            f"{k} {value(v['prev'])} → {value(v['cur'])}" for k, v in conditions.items()))
    if scope := d.get("map_identity"):
        labels = [gpu_label(scope[k]) or "unspecified" for k in ("prev", "cur")]
        if labels[0] != labels[1]:
            lines.insert(0, f"path scope: {labels[0]} → {labels[1]} (segments matched by name)")
    for r in d["segments"]:
        f = lambda v: "-" if v is None else f"{v:.2f}"  # noqa: E731
        lines.append(f"{r['segment'][:70]:<70} {f(r['prev_us']):>9} {f(r['cur_us']):>9} {r['delta_us']:>+9.2f}"
                     + (" ~" if r.get("moved") is False else ""))
    for row in d.get("measurement_changes", []):
        label = gpu_label(row)
        prefix = f"{label} · " if label else ""
        lines.append(f"{prefix}{row['node']}: changed measurement fields: " + ", ".join(row["changed"]))
        if clock := row.get("clock"):
            lines.append(f"  phase clock: {clock['prev']} → {clock['cur']}")
        if ph := row.get("issue_phases"):
            a, b = (issue_text(ph[k]) or "none" for k in ("prev", "cur"))
            lines.append(f"  phases stamped at submission: {a} → {b}. This alone moves the end of these phases "
                         "and changes the overhead, so their times and the next phases' are not comparable")
        if pop := row.get("population"):
            lines.append(f"  population: {pop['prev']} → {pop['cur']}")
        if it := row.get("warp_iterations"):
            lines.append(f"  iterations changed for {it['changed']}/{it['matched']} matched CTA/warp IDs; "
                         f"records +{it['added_records']} -{it['removed_records']}")
    if d.get("groups"):
        g = d["groups"]
        f = lambda v: "-" if v is None else f"{v:.1f}"  # noqa: E731
        lines.append(f"by {g['by']}{' (kernel ' + g['kernel'] + ')' if g['kernel'] else ''}: µs on the path (work + "
                     f"handoff + slot + launch + skew), prev -> cur; work; producer-working (overlapped); launches on the "
                     f"path ({len(g['rows'])} of {g['n']} groups, largest |delta| first):")
        lines.append(f"  {g['by']:<48} {'prev':>9} {'cur':>9} {'delta':>9} {'work p':>8} {'work c':>8} {'prodw p':>8} "
                     f"{'prodw c':>8} {'n p':>4} {'n c':>4}")
        for r in g["rows"]:
            lines.append(f"  {str(r['key'])[:48]:<48} {f(r['prev_us']):>9} {f(r['cur_us']):>9} {r['delta_us']:>+9.2f} "
                         f"{f(r['prev_work']):>8} {f(r['cur_work']):>8} {f(r['prev_producer_working']):>8} "
                         f"{f(r['cur_producer_working']):>8} {r['prev_launches']:>4} {r['cur_launches']:>4}")
    if d.get("proposals"):
        lines.append("proposals against the previous version (segment: before -> after, target):")
        for e in d["proposals"]:
            f = lambda v: "-" if v is None else f"{v:.1f}"  # noqa: E731
            st = "reached" if e["reached"] else ("not reached" if e["reached"] is False else "segment gone")
            lines.append(f"  {e['by']}: {e['segment']}: {f(e['prev_us'])} -> {f(e['cur_us'])} µs, target "
                         f"{e['target_us']:.1f} µs ({st}){'; ' + e['note'] if e.get('note') else ''}")
    if d.get("opaque"):
        lines.append(render_opaque_text(d["opaque"], "(current map)"))
    lines.append("stamped maps explain; decide keeps on the unstamped step time")
    return "\n".join(lines)

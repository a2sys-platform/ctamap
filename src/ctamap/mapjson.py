"""The map document (``ctamap.map/1``, docs/schema.md): what ``ctamap build`` writes and every other command reads.

All times are µs on the map's axis (0 = the step origin: the first CTA start of this GPU; ``axis.shift_us`` moves it
onto the multi-GPU axis). Columns of a CTA row: ``[cta, sm, start, waited, main, end]`` (``main`` may be null; cta and
sm are -1 for a kernel known only from its CUPTI interval).
"""
from __future__ import annotations

import gzip
import json
from statistics import median
from typing import Mapping, Optional, Sequence

from .walk import Path, marked_wait, waits_of

SCHEMA = "ctamap.map/1"
COLUMNS = ["cta", "sm", "start", "waited", "main", "end"]
PERTURB_NOTE = ("Stamped build: the map explains where time goes; the unstamped measurement decides (stamps add "
                "instructions and stores, so stamped µs are never the decision number).")


def _us(v):
    return None if v is None else round(v / 1000.0, 3)


def _ranges(ids) -> str:
    ids = sorted(ids)
    out, i = [], 0
    while i < len(ids):
        j = i
        while j + 1 < len(ids) and ids[j + 1] == ids[j] + 1:
            j += 1
        out.append(str(ids[i]) if i == j else f"{ids[i]}-{ids[j]}")
        i = j + 1
    return ",".join(out)


def role_name(roles: Sequence[str], role: int, warp: int) -> str:
    if 0 <= role < len(roles):
        return roles[role]
    return f"wg{warp // 4}"


def warp_summary(st, j: int) -> dict:
    """Per role (or warpgroup when no role is set): warps, and per phase the median time after the warp's start (µs),
    plus accumulated phases as ``<phase>.acc_us`` / ``<phase>.count`` medians."""
    sl = st.layout.slots[j]
    phases = sl.all_phases
    groups: dict = {}
    count: dict = {}
    for x in st.ctas[j]:
        for w in x.warps:
            g = role_name(sl.roles, w.role, w.warp)
            count[g] = count.get(g, 0) + 1
            d = groups.setdefault(g, {})
            if w.t and w.t[0] is not None:
                for k, t in enumerate(w.t):
                    if t is not None:
                        d.setdefault(phases[k], []).append((t - w.t[0]) / 1000.0)
            for k, ns, n in w.acc:
                d.setdefault(f"{phases[k]}.acc_us", []).append(ns / 1000.0)
                d.setdefault(f"{phases[k]}.count", []).append(float(n))
    return {g: {"warps": count[g], **{p: round(median(v), 3) for p, v in d.items()}} for g, d in sorted(groups.items())}


def segment_json(s, names: Sequence[str]) -> dict:
    """One path segment of the map. ``phase`` / ``on`` / ``doing``: a wait inside the kernel; ``inner``: the waits of a work
    segment that were summed over a loop, [phase, µs, passes, on]; ``maybe``: more of them that can be there or in work of
    the CTA that is not on the path; ``early``: producers that still worked when the
    launch was released and that no marked wait names."""
    return {"kind": s.kind, "node": names[s.node], "cta": s.cta, "start": _us(s.start), "end": _us(s.end),
            **({"producer": [names[s.producer[0]], s.producer[1]]} if s.producer else {}),
            **({"wait_producer": _us(s.wait_producer)} if s.wait_producer else {}),
            **({"phase": s.phase} if s.phase else {}),
            **({"warp": s.warp} if s.warp is not None else {}),
            **({"on": s.on} if s.kind == "wait" else {}),
            **({"doing": s.doing} if s.doing else {}),
            **({"inner": [[p, _us(ns), n, on] for p, ns, n, on in s.inner]} if s.inner else {}),
            **({"maybe": [[p, _us(ns), n, on] for p, ns, n, on in s.maybe]} if s.maybe else {}),
            **({"early": [names[j] for j in s.early]} if s.early else {})}


def by_kind_us(path: Path, kinds: Sequence[str]) -> dict:
    """Kernel kind -> µs of its path segments by segment kind. A wait summed over a loop counts as wait, not as work."""
    out: dict = {}
    for s in path.segments:
        d = out.setdefault(kinds[s.node], {})
        waited = sum(i[1] for i in s.inner)
        d[s.kind] = d.get(s.kind, 0.0) + (s.end - s.start - waited) / 1000.0
        if waited:
            d["wait"] = d.get("wait", 0.0) + waited / 1000.0
        if s.wait_producer:
            d["wait_producer"] = d.get("wait_producer", 0.0) + s.wait_producer / 1000.0
    return {k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in
            sorted(out.items(), key=lambda kv: -sum(x for kk, x in kv[1].items() if kk != "wait_producer"))}


def build_map(graph, st, path: Path, kinds: Optional[Sequence[str]] = None, meta: Optional[Mapping] = None,
              counters: Optional[Mapping] = None, warp_ctas: str = "path", extra: Optional[Mapping] = None) -> dict:
    """The map document of one GPU's step. ``warp_ctas``: whose warp rows to keep, ``"path"`` (CTAs on the path and
    the last-ending CTA with stamps per job) or ``"all"``. ``extra``: more top-level fields (clock, axis, perturbation...)."""
    names = [s.name for s in st.layout.slots]
    kinds = list(kinds) if kinds is not None else [s.kind or s.name for s in st.layout.slots]
    on_path: dict = {}
    for sg in path.segments:
        on_path.setdefault(sg.node, set()).add(sg.cta)
    nodes = []
    for j, cs in enumerate(st.ctas):
        sl = st.layout.slots[j]
        src = st.sources[j] if j < len(st.sources) else ("stamp" if cs else "none")
        nd = {"name": sl.name, "kind": kinds[j], "grid": list(sl.grid), "source": src,
              "ctas": [[x.cta, x.sm, _us(x.s), _us(x.w), _us(x.m), _us(x.e)] for x in cs]}
        if sl.worker:
            nd["worker"] = sl.worker
        if src == "cupti":
            nd["cupti"] = True
        has_warps = any(x.warps for x in cs)
        if (sl.cta_jobs and src != "cupti") or has_warps:
            jobs, last = {}, {}
            for x in cs:
                sig = (sl.cta_jobs[x.cta] if sl.cta_jobs else
                       "+".join(sorted({sl.roles[w.role] for w in x.warps if 0 <= w.role < len(sl.roles)})) or "all")
                jobs.setdefault(sig, []).append(x.cta)
                if x.warps:
                    last[sig] = max(last.get(sig, (x.e, x.cta)), (x.e, x.cta))
            if len(jobs) > 1 or sl.roles or sl.cta_jobs:
                nd["jobs"] = {k: _ranges(v) for k, v in jobs.items()}
            if sl.cta_jobs:
                nd["job_source"] = "declared"
        if has_warps:
            nd["phase_clock"] = st.phase_clocks[j] if j < len(st.phase_clocks) else "unknown"
            if j < len(st.issue_phases) and st.issue_phases[j]:
                nd["issue_phases"] = st.issue_phases[j]
            if j < len(st.plain_acc) and st.plain_acc[j]:
                nd["plain_timer_acc"] = st.plain_acc[j]
            nd["phases"] = list(sl.all_phases)
            nd["roles"] = list(sl.roles)
            if "sent" in sl.phases:  # when the last block that recorded it had sent its data
                k = sl.all_phases.index("sent")
                nd["last_sent_us"] = _us(max((w.t[k] for x in cs for w in x.warps if k < len(w.t) and w.t[k] is not None), default=None))
            waits = waits_of(sl)
            if waits:
                nd["cta_wait_us"] = {str(x.cta): us for x in cs if (us := _us(marked_wait(x, sl, waits)))}
            nd["writers"] = sorted({w.warp for x in cs for w in x.warps})
            if sl.waits:
                nd["waits"] = dict(sl.waits)
            nd["warp_summary"] = warp_summary(st, j)
            # Compute before pruning detail rows. Never infer idle from missing roles or stamps.
            from .info import _union, is_loader
            if (sl.warps and len(cs) == sl.ctas and nd["phase_clock"] in (
                    "globaltimer", "globaltimer_ordered", "globaltimer_issue")  # waited / end are ordered in all
                    and all(len(x.warps) == sl.warps and all(
                        0 <= w.role < len(sl.roles) and len(w.t) >= 4 and w.t[1] is not None
                        and w.t[3] is not None and w.t[1] <= w.t[3] for w in x.warps) for x in cs)):
                spans = [(w.t[1], w.t[3]) for x in cs for w in x.warps if not is_loader(sl.roles[w.role])]
                if spans:  # no compute warp wrote: the CTA's own span is used
                    nd["compute_warp_intervals_us"] = [[_us(a), _us(b)] for a, b in _union(spans)]
            from .flow import measure
            flow = measure(sl, cs)
            if flow:
                nd["phase_flow"] = flow
            # Keep counts even for CTAs whose detailed timestamps are elided.
            if (sl.flow or {}).get("loop"):
                nd["warp_iterations"] = {
                    str(x.cta): {str(w.warp): w.iterations for w in x.warps if w.iterations is not None}
                    for x in cs if x.warps}
            keep = on_path.get(j, set()) | {c for _, c in last.values()}
            sel = [x for x in cs if x.warps and (warp_ctas == "all" or x.cta in keep)]
            nd["warps"] = {str(x.cta): [[w.warp, role_name(sl.roles, w.role, w.warp), *[_us(t) for t in w.t]]
                                        for w in x.warps] for x in sel}
            acc = {str(x.cta): [[w.warp, sl.all_phases[k], round(ns / 1000.0, 3), n] for w in x.warps
                                for k, ns, n in w.acc] for x in sel if any(w.acc for w in x.warps)}
            if acc:
                nd["acc"] = acc
        if sl.needs:
            nd["needs"] = dict(sl.needs)
        nodes.append(nd)
    out = {
        "schema": SCHEMA,
        "unit": "us",
        "meta": dict(meta or {}),
        "span_us": _us(path.span),
        "timer_resolution_ns": st.resolution_ns,
        "clock_ghz": round(st.clock_ghz, 4),
        "missing_records": len(st.missing),
        "columns": list(COLUMNS),
        "nodes": nodes,
        "edges": graph.to_json() if hasattr(graph, "to_json") else [],
        "path": [segment_json(s, names) for s in path.segments],
        "totals_us": {k: round(v / 1000.0, 3) for k, v in path.totals.items()},
        "by_kind_us": by_kind_us(path, kinds),
        "note": PERTURB_NOTE,
    }
    if counters:
        out["counters"] = dict(counters)
    if extra:
        out.update(extra)
    return out


def path_from_rows(m: Mapping, path: Path) -> dict:
    """Replace a map's path (e.g. after re-walking its CTA rows) and recompute its totals and per-kind table."""
    names = [n["name"] for n in m["nodes"]]
    kinds = [n.get("kind", n["name"]) for n in m["nodes"]]
    out = dict(m)
    out["path"] = [segment_json(s, names) for s in path.segments]
    out["span_us"] = _us(path.span)
    out["totals_us"] = {k: round(v / 1000.0, 3) for k, v in path.totals.items()}
    out["by_kind_us"] = by_kind_us(path, kinds)
    return out


# ------------------------------------------------------------------------------------------ io + validation


def load(path: str) -> dict:
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt") as f:
        m = json.load(f)
    return upgrade(m)


def save(m: Mapping, path: str) -> None:
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "wt") as f:
        json.dump(m, f, separators=(",", ":"))


def upgrade(m: dict) -> dict:
    """Maps written before the schema field (the engine this tool came from) are read as ``ctamap.map/1``: same CTA
    columns, ``cupti: true`` nodes get ``source: "cupti"``."""
    if m.get("schema") == SCHEMA:
        return m
    if "schema" in m and m["schema"] != SCHEMA:
        raise ValueError(f"unsupported map schema {m['schema']!r} (this ctamap reads {SCHEMA})")
    if not isinstance(m.get("nodes"), list) or not isinstance(m.get("path"), list):
        raise ValueError("not a map: no 'nodes' / 'path' lists (a map document, or a legacy map with those fields)")
    m = dict(m)
    m["schema"] = SCHEMA
    m.setdefault("columns", list(COLUMNS))
    for n in m.get("nodes", []):
        if "source" not in n:
            n["source"] = "cupti" if n.get("cupti") else ("stamp" if n.get("ctas") else "none")
    m.setdefault("note", PERTURB_NOTE)
    m.setdefault("meta", {}).setdefault("upgraded_from", "legacy")
    return m


REQUIRED = {"schema": str, "unit": str, "span_us": (int, float, type(None)), "nodes": list, "path": list,
            "totals_us": dict}


def inverted_segments(m: Mapping) -> int:
    """Path work segments that end before they start: the CTA ended before its binding producer's last CTA, so the
    declared edge is not a full dependency there (e.g. the consumer waits on a flag for part of the producer's output).
    The walk keeps them so the segments still sum to the span; ``summary`` reports the count."""
    return sum(1 for s in m.get("path", []) if s.get("end") is not None and s.get("start") is not None
               and s["end"] < s["start"] - 1e-6)


def validate(m: Mapping) -> list:
    """Problems with a map document (empty list: valid)."""
    errs = []
    for k, t in REQUIRED.items():
        if k not in m:
            errs.append(f"missing {k}")
        elif not isinstance(m[k], t):
            errs.append(f"{k}: wrong type {type(m[k]).__name__}")
    if errs:
        return errs
    if m["schema"] != SCHEMA:
        errs.append(f"schema {m['schema']!r} != {SCHEMA!r}")
    names = set()
    for i, n in enumerate(m["nodes"]):
        if "name" not in n or "ctas" not in n:
            errs.append(f"nodes[{i}]: needs name and ctas")
            continue
        names.add(n["name"])
        for r in n["ctas"]:
            if len(r) != 6:
                errs.append(f"nodes[{i}] {n['name']}: CTA row of {len(r)} columns")
                break
            if r[2] is not None and r[5] is not None and r[5] < r[2]:
                errs.append(f"nodes[{i}] {n['name']}: CTA {r[0]} ends before it starts")
                break
    for i, s in enumerate(m["path"]):
        if s.get("kind") not in ("work", "handoff", "slot", "launch", "skew", "wait"):
            errs.append(f"path[{i}]: kind {s.get('kind')!r}")
        if s.get("node") not in names:
            errs.append(f"path[{i}]: unknown node {s.get('node')!r}")
    for e in m.get("edges", []):
        if len(e) < 2 or e[0] not in names or e[1] not in names:
            errs.append(f"edge {e}: unknown node")
    return errs

"""What a map says beyond its path totals, computed from the map document alone (CPU only): the items of the µSmith
map viewer (Figure 13, App. H) that the viewer, ``summary`` and ``diff`` show.

- ``opaque(m)``: the "unseen main" hint. A kernel whose CTAs on the critical path record no named phase (only the
  four base marks ``start`` / ``waited`` / ``main`` / ``end``, or no records at all: Level 0-1) shows its whole work segment as
  one bar; where that bar is long, the map cannot say what the time inside it is. Summed per kernel (the node's kind:
  the same kernel in every layer) over the path's work segments of one map (one program on one rank); a kernel gets
  the hint when its opaque time is >= ``OPAQUE_FRAC`` of the walked path (relative, so a short step's unstamped
  kernel is flagged as readily as a long step's; ``min_us`` adds an absolute floor, 0 by default). CUPTI-only kernels
  (Level 0, ``cupti: true``) are opaque too: their bar is the kernel's interval, waits included. Inform only: never
  a failure.
- ``compute_gaps(m)``: gaps in recorded non-communication work [waited, end] within the walked span.
  Complete globaltimer maps exclude loader warps; otherwise use CTA envelopes. These may contain internal
  waits, and missing stamps can leave gaps. See ``compute_scope(m)`` for coverage.
- ``cta_jobs(node)``: the CTAs of a node grouped by the job they do (their warps' role set; kernels that set no
  ``CTAMAP_ROLE`` are one job), with the CTA index ranges and counts (Figure 13's rows).
- ``lanes(node, cta)``: per CTA the compute-warp interval (thick lane) and the loader-warp interval (thin lane,
  warps whose role names a loader: ``LOADER_ROLES``).
- the time axis of Figure 13 (0 = the median rank's first stamp on the aligned clocks) is ``clocks.axis_shift_us``.
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Mapping, Optional, Sequence

# "opaque" hint: opaque span >= 5 % of the walked path, per map (relative; OPAQUE_MIN_US is an optional absolute
# floor, off by default). Inform only.
OPAQUE_FRAC = 0.05
OPAQUE_MIN_US = 0.0
OPAQUE_TOP_BELOW = 5  # the text output also lists this many opaque kernels below the threshold
OPAQUE_ADVICE = "add CTAMAP_ROLE / CTAMAP_PHASE marks (instrumentation Level 2-3) to see inside"
BASE_PHASES = ("start", "waited", "main", "end")  # what Level 1 records without any named phase
LOADER_ROLES = ("load", "loader", "tma", "producer", "dma", "copy", "prefetch", "prefetcher")  # role names of a loader (thin-lane) warp
COMM_PREFIXES = ("ar_", "ag_", "allgather", "allreduce", "bulk_ar", "all_reduce", "all_gather", "a2a", "alltoall",
                 "comm", "send", "recv", "nccl")


def kernel_of(node: Mapping) -> str:
    """The kernel a node runs, as the hint names it: its kind without the ``cu_`` prefix."""
    k = str(node.get("kind", node.get("name", "?")))
    return k[3:] if k.startswith("cu_") else k


def path_detail(segment: Mapping, excluded: Mapping) -> dict:
    """Keep the raw path kind for totals, and the measured communication phase for inspection."""
    detail = {k: segment[k] for k in ("part", "transit", "producer_rank", "phase", "on", "doing", "inner", "maybe", "early") if k in segment}
    reason = excluded.get(segment["node"])
    if reason:
        return {**detail, "comm_excluded": reason, "phase_label": f"{segment['kind']} (comm split unknown: {reason})"}
    phase = {"send": "send", "after_receive": "after receive"}.get(segment.get("part"))
    if segment.get("transit"):
        phase = "transit + poll"
    elif segment["kind"] == "skew":
        phase = "rank skew"
    elif segment["kind"] == "wait":
        phase = f"{segment.get('phase')} on {segment.get('on') or '?'}"
        if segment.get("doing"):
            phase += f", which was in {segment['doing']}"
    elif segment.get("phase"):  # a handoff seen by a wait inside the consumer
        phase = f"in {segment['phase']}"
    elif segment.get("inner") or segment.get("maybe"):
        phase = "; ".join(text + ", ".join(f"{p} {us:g} µs in {n} passes on {on or '?'}" for p, us, n, on in segment[k])
                          for k, text in (("inner", "of it waiting: "), ("maybe", "may be waiting: ")) if segment.get(k))
    if phase:
        rank = segment.get("producer_rank")
        detail["phase_label"] = phase + (f" (last sender: rank {rank})" if rank is not None else "")
    return detail


def is_comm(node: Mapping) -> bool:
    """Communication kernels do not count as compute for the no-compute bands: ``"comm": true`` on the node (set by
    ``build_map(..., comm=[names])``), else a kind with a communication prefix / suffix."""
    if "comm" in node:
        return bool(node["comm"])
    k = kernel_of(node)
    return k.startswith(COMM_PREFIXES) or k.endswith(("_ar", "_ag"))


def named_phases(node: Mapping) -> list[str]:
    """The phases a kernel declares beyond the stamp macros' four."""
    return [p for p in node.get("phases", []) if p not in BASE_PHASES]


def is_opaque(node: Mapping) -> bool:
    return not named_phases(node)


def is_cupti_only(node: Mapping) -> bool:
    """A launch known only from its CUPTI interval (Level 0: no stamps, no per-CTA records)."""
    return node.get("source") == "cupti" or bool(node.get("cupti"))


def grid_ctas(node: Mapping) -> Optional[int]:
    """The number of CTAs the launch grid holds (product of ``grid``), or None when the grid is unknown."""
    g = node.get("grid")
    if not g:
        return None
    try:
        n = 1
        for x in (g if isinstance(g, (list, tuple)) else [g]):
            n *= int(x)
        return n if n > 0 else None
    except (TypeError, ValueError):
        return None


def cta_count_text(node: Mapping) -> str:
    """How many CTAs a launch has, for labels: the recorded CTAs, or for a CUPTI-only launch its grid."""
    if is_cupti_only(node) or not node.get("ctas"):
        n = grid_ctas(node)
        source = "CUPTI only" if is_cupti_only(node) else "no CTA records"
        return (f"{n} CTAs" if n else "grid unknown") + ", " + source
    return f"{len(node['ctas'])} CTAs"


def opaque(m: Mapping, frac: float = OPAQUE_FRAC, min_us: float = OPAQUE_MIN_US,
           top_below: int = OPAQUE_TOP_BELOW) -> dict:
    """Opaque work on the critical path per kernel. Returns {"span_us", "threshold", "hints": [...], "below":
    [...]} with, per kernel, ``opaque_us`` (its path work segments, i.e. waited -> end clipped at the producer's
    release), ``main_us`` (the part after the ``main`` stamp where the CTA took it), ``frac`` of the walked path,
    ``segments``, ``nodes``, the longest node and ``text``. ``hints`` pass both thresholds; ``below`` are the next
    ``top_below`` kernels."""
    span = float(m.get("span_us") or 0.0)
    nodes = {n["name"]: n for n in m.get("nodes", [])}
    agg: dict[str, dict] = {}
    for s in m.get("path", []):
        if s.get("kind") != "work":
            continue
        nd = nodes.get(s["node"])
        if nd is None or not is_opaque(nd):
            continue
        d = float(s["end"]) - float(s["start"])
        mm = None
        for c in nd.get("ctas", []):
            if c[0] == s["cta"]:
                mm = c[4]
                break
        main_part = max(0.0, float(s["end"]) - max(float(s["start"]), mm)) if mm is not None else 0.0
        a = agg.setdefault(kernel_of(nd), {"kernel": kernel_of(nd), "opaque_us": 0.0, "main_us": 0.0, "segments": 0,
                                            "nodes": set(), "longest": ("", 0.0), "cupti": False})
        a["opaque_us"] += d
        a["main_us"] += main_part
        a["segments"] += 1
        a["nodes"].add(s["node"])
        a["cupti"] = a["cupti"] or is_cupti_only(nd)
        if d > a["longest"][1]:
            a["longest"] = (s["node"], d)
    rows = []
    for a in agg.values():
        f = a["opaque_us"] / span if span else 0.0
        why = ("an unstamped kernel (CUPTI interval only, Level 0)" if a["cupti"] else "no named phase")
        text = (f"main {a['opaque_us']:.0f} µs of {a['kernel']} is opaque ({f:.1%} of the {span:.0f} µs path, "
                f"{len(a['nodes'])} launches, {why}); {OPAQUE_ADVICE}")
        rows.append({"kernel": a["kernel"], "opaque_us": round(a["opaque_us"], 3), "main_us": round(a["main_us"], 3),
                     "frac": round(f, 4), "segments": a["segments"], "nodes": len(a["nodes"]), "cupti": a["cupti"],
                     "longest_node": a["longest"][0], "longest_us": round(a["longest"][1], 3),
                     "hint": a["opaque_us"] >= min_us and f >= frac, "text": text})
    rows.sort(key=lambda r: -r["opaque_us"])
    hints = [r for r in rows if r["hint"]]
    below = [r for r in rows if not r["hint"]][:top_below]
    return {"span_us": span, "threshold": {"frac": frac, "min_us": min_us}, "hints": hints, "below": below,
            "opaque_kernels": len(rows), "opaque_us_total": round(sum(r["opaque_us"] for r in rows), 3)}


def render_opaque_text(o: Mapping, label: str = "") -> str:
    th = o["threshold"]
    floor = f" and >= {th['min_us']:g} µs" if th.get("min_us") else ""
    head = f"opaque main{(' ' + label) if label else ''} (hint: >= {th['frac']:.0%} of the path{floor}; inform only)"
    lines = [head]
    if not o["hints"]:
        lines.append("  no kernel above the threshold")
    for r in o["hints"]:
        lines.append(f"  HINT {r['text']}")
    if o["below"]:
        lines.append(f"  top {len(o['below'])} below the threshold:")
        for r in o["below"]:
            lines.append(f"    {r['kernel']:<28} {r['opaque_us']:>9.1f} µs  {r['frac']:6.1%}  {r['nodes']} launches")
    return "\n".join(lines)


def _union(ivs: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    out: list[list[float]] = []
    for a, b in sorted(ivs):
        if b <= a:
            continue
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def compute_scope(m: Mapping) -> dict:
    nodes = [n for n in m.get("nodes", []) if not is_comm(n)]
    warp = sum("compute_warp_intervals_us" in n for n in nodes)
    return {"warp_nodes": warp, "cta_nodes": len(nodes) - warp,
             "note": "Recorded non-communication [waited, end] intervals include internal waits; not GPU utilization."}


def compute_intervals(m: Mapping) -> list[tuple[float, float]]:
    """Union of recorded non-loader warp [waited, end] spans, falling back to CTA envelopes."""
    ivs = []
    for n in m.get("nodes", []):
        if is_comm(n):
            continue
        if "compute_warp_intervals_us" in n:
            ivs.extend(n["compute_warp_intervals_us"])
            continue
        for c in n.get("ctas", []):
            w, e = c[3], c[5]
            if w is not None and e is not None:
                ivs.append((float(w), float(e)))
    return _union(ivs)


def interval_gaps(busy, span):
    """Uncovered intervals within [0, span] for a sorted union of intervals, in µs."""
    gaps, t = [], 0.0
    for a, b in busy:
        if a > t:
            gaps.append((t, min(a, span)))
        t = max(t, b)
        if t >= span:
            break
    if t < span:
        gaps.append((t, span))
    return [(round(a, 3), round(b, 3)) for a, b in gaps if b - a > 0]


def compute_gaps(m: Mapping, min_us: float = 0.0) -> dict:
    """Times in [0, span] without a recorded compute span: {"gaps": [[t0, t1], ...] (>= ``min_us`` each), "no_compute_us",
    "pct" of the span}."""
    span = float(m.get("span_us") or 0.0)
    gaps = interval_gaps(compute_intervals(m), span)
    tot = sum(b - a for a, b in gaps)
    shown = [[a, b] for a, b in gaps if b - a >= min_us]
    return {"gaps": shown, "n_gaps": len(gaps), "no_compute_us": round(tot, 3),
            "pct": round(100.0 * tot / span, 2) if span else None}


def role_of(warp_row: Sequence) -> str:
    return str(warp_row[1])


@lru_cache(maxsize=512)
def is_loader(role: str) -> bool:
    # Match words in snake_case and CamelCase, never the "tma" inside "softmax".
    words = re.findall(r"[A-Z]+(?=[A-Z][a-z]|[^a-zA-Z]|$)|[A-Z]?[a-z]+", role)
    return any(word.lower() in LOADER_ROLES for word in words)


def _ranges(ids: Sequence[int]) -> str:
    ids = sorted(ids)
    out, i = [], 0
    while i < len(ids):
        j = i
        while j + 1 < len(ids) and ids[j + 1] == ids[j] + 1:
            j += 1
        out.append(str(ids[i]) if i == j else f"{ids[i]}-{ids[j]}")
        i = j + 1
    return ",".join(out)


def cta_jobs(node: Mapping) -> list[dict]:
    """The node's CTAs grouped by job: CTAs whose recorded warps carry the same set of explicit roles (set with
    ``CTAMAP_ROLE``) form one job; CTAs without warp records join the job of the kernel's unrecorded CTAs
    (with no explicit roles anywhere: one job). Each: {"job", "ctas" (index ranges), "n", "first_start",
    "first_waited", "last_end", "ids"}."""
    if node.get("jobs"):  # every CTA's job, stored by the builder ("role+role": "0-7,9")
        sig_of = {c: job for job, rg in node["jobs"].items() for c in expand_ranges(rg)}
        groups: dict = {}
        for c in node.get("ctas", []):
            groups.setdefault(sig_of.get(c[0], "unrecorded"), []).append(c)
        return _job_rows(groups)
    roles = set(node.get("roles") or [])
    warps = node.get("warps") or {}
    sig_of: dict[int, str] = {}
    for c, rows in warps.items():
        rs = sorted({role_of(r) for r in rows if role_of(r) in roles})
        if rs:
            sig_of[int(c)] = "+".join(rs)
    groups: dict[str, list] = {}
    for c in node.get("ctas", []):
        groups.setdefault(sig_of.get(c[0], "all" if not roles else "unrecorded"), []).append(c)
    return _job_rows(groups)


def expand_ranges(rg: str) -> list:
    out = []
    for part in str(rg).split(","):
        if not part:
            continue
        a, _, b = part.partition("-") if not part.startswith("-") else (part, "", "")
        out += list(range(int(a), int(b) + 1)) if b else [int(part)]
    return out


def _job_rows(groups: Mapping) -> list:
    out = []
    for job, cs in groups.items():
        ws = [c[3] for c in cs if c[3] is not None]
        out.append({"job": job, "ctas": _ranges([c[0] for c in cs]), "n": len(cs),
                    "first_start": min(c[2] for c in cs), "first_waited": min(ws, default=None),
                    "last_end": max(c[5] for c in cs), "ids": [c[0] for c in cs]})
    out.sort(key=lambda g: g["first_start"])
    return out


def lanes(node: Mapping, cta: int) -> dict:
    """Thick lane (compute warps) and thin lane (loader warps) of one CTA with warp records: per lane the interval
    from the earliest ``waited`` to the latest last-phase time of its warps (µs), and the roles in it."""
    rows = (node.get("warps") or {}).get(str(cta))
    if not rows:
        return {}
    phases = node.get("phases", [])
    out: dict = {}
    for r in rows:
        role, ts = role_of(r), r[2:]
        lane = "loader" if is_loader(role) else "compute"
        k_w = phases.index("waited") if "waited" in phases else None
        t_w = ts[k_w] if k_w is not None and k_w < len(ts) else None
        passed = [t for t in ts if t is not None]
        if not passed:
            continue
        a, b = (t_w if t_w is not None else min(passed)), max(passed)
        d = out.setdefault(lane, {"start": a, "end": b, "roles": set(), "warps": 0})
        d["start"], d["end"] = min(d["start"], a), max(d["end"], b)
        d["roles"].add(role)
        d["warps"] += 1
    for d in out.values():
        d["roles"] = sorted(d["roles"])
    return out


def segment_labels(m: Mapping, min_us: float = 0.0) -> list[tuple[dict, float]]:
    """The path segments with their length (µs), for the red labels."""
    return [(s, round(float(s["end"]) - float(s["start"]), 2)) for s in m.get("path", [])
            if float(s["end"]) - float(s["start"]) >= min_us]


def ranks_summary(maps: Mapping[int, Mapping]) -> dict:
    """Per rank: walked span, no-compute µs and %, opaque kernels above the hint threshold (from each rank's map),
    and ``unstamped``: nodes without CTA records (no stamps and no CUPTI interval): they count as no compute and the
    opaque hint does not see them, so the viewer marks those rows "stamped kernels only" when ``unstamped`` > 0."""
    out = {}
    for r, mr in sorted(maps.items()):
        g = compute_gaps(mr)
        o = opaque(mr)
        out[str(r)] = {"span_us": mr.get("span_us"), "no_compute_us": g["no_compute_us"], "no_compute_pct": g["pct"],
                       "opaque_hints": [h["kernel"] for h in o["hints"]],
                       "counters": bool(mr.get("counters")),
                       "unstamped": sum(1 for n in mr.get("nodes", []) if not n.get("ctas")),
                       "cupti_filled": sum(1 for n in mr.get("nodes", []) if n.get("cupti"))}
    return out


def window(m: Mapping, t0: float, t1: float) -> dict:
    """A copy of the map cut to the nodes with a CTA in [t0, t1] (µs) and the path segments overlapping it, times
    shifted so t0 is 0 (for a zoomed view of one launch, as Figure 13)."""
    import copy

    out = {k: copy.deepcopy(v) for k, v in m.items() if k not in ("nodes", "path", "counters")}
    sh = lambda v: None if v is None else round(v - t0, 3)  # noqa: E731
    nodes = []
    for n in m.get("nodes", []):
        cs = [c for c in n.get("ctas", []) if c[5] is not None and c[2] is not None and c[5] >= t0 and c[2] <= t1]
        if not cs:
            continue
        n2 = dict(n)
        if "compute_warp_intervals_us" in n:
            n2["compute_warp_intervals_us"] = [[sh(a), sh(b)] for a, b in n["compute_warp_intervals_us"]]
        n2["ctas"] = [[c[0], c[1], sh(c[2]), sh(c[3]), sh(c[4]), sh(c[5])] for c in n["ctas"]]
        if n.get("warps"):
            n2["warps"] = {k: [[r[0], r[1], *[sh(t) for t in r[2:]]] for r in rows] for k, rows in n["warps"].items()}
        if n.get("phase_flow"):
            flow = n2["phase_flow"] = copy.deepcopy(n["phase_flow"])
            for pair in flow.get("parallel", []):
                if "overlap_us" in pair:
                    pair["overlap_us"] = [[sh(a), sh(b)] for a, b in pair["overlap_us"]]
            for w in flow.get("windows", []):
                if "work_before_longest_wait_us" in w:
                    w["work_before_longest_wait_us"] = [sh(t) for t in w["work_before_longest_wait_us"]]
                if "longest_wait" in w:
                    times = w["longest_wait"]["times_us"]
                    w["longest_wait"]["times_us"] = {k: sh(v) for k, v in times.items()}
        nodes.append(n2)
    out["nodes"] = nodes
    if "origin_ns" in (out.get("capture_axis") or {}):
        out["capture_axis"]["origin_ns"] += round(t0 * 1000)
    if out.get("axis"):
        out["axis"]["shift_us"] = round((out["axis"].get("shift_us") or 0) + t0, 3)
    out["path"] = []
    for s in m.get("path", []):
        if s["end"] >= t0 and s["start"] <= t1:
            s2 = dict(s)
            s2["start"], s2["end"] = sh(s["start"]), sh(s["end"])
            out["path"].append(s2)
    out["span_us"] = round(t1 - t0, 3)
    if m.get("counters"):
        c = dict(m["counters"])
        c["samples"] = [[x[0] - t0, x[1] - t0, *x[2:]] for x in c.get("samples", []) if x[1] >= t0 and x[0] <= t1]
        out["counters"] = c
    if m.get("rank_counters"):
        out["rank_counters"] = {r: {**c, "samples": [[x[0] - t0, x[1] - t0, *x[2:]] for x in c.get("samples", [])
                                                     if x[1] >= t0 and x[0] <= t1]}
                                for r, c in m["rank_counters"].items()}
    out.setdefault("meta", {})["window_us"] = [t0, t1]
    return out


def find_launch(m: Mapping, kernel: str, nth: Optional[int] = None) -> Optional[tuple[float, float, str]]:
    """[first start, last end] (µs) of a launch of ``kernel`` (a kind, without ``cu_``, or a node name) on the path:
    the longest one, or the ``nth`` in path order."""
    nodes = {n["name"]: n for n in m.get("nodes", [])}
    seen, cands = set(), []
    for s in m.get("path", []):
        nd = nodes.get(s["node"])
        if nd is None or s["node"] in seen or (kernel_of(nd) != kernel and nd["name"] != kernel):
            continue
        seen.add(s["node"])
        cs = nd.get("ctas", [])
        cands.append((min(c[2] for c in cs), max(c[5] for c in cs), nd["name"]))
    if not cands:
        return None
    if nth is not None:
        return cands[nth] if nth < len(cands) else None
    return max(cands, key=lambda x: x[1] - x[0])


def issue_kind(node: Mapping, phase: str) -> Optional[str]:
    """"all" / "some" if marks of ``phase`` were stamped at submission (``issue_phases``), else None. A counted loop's
    entry names the repeated phase without its index."""
    kinds = node.get("issue_phases") or {}
    if phase in kinds:
        return kinds[phase]
    declared = node.get("phases", [])
    return next((v for k, v in kinds.items() if k not in declared and phase.startswith(k)
                 and phase[len(k):].isdigit()), None)


ISSUE_NOTE = ("* = the mark that ends this phase was stamped at submission, not completion (CTAMAP_*_ISSUE; ~ = some of "
              "its stamps); the phase after it starts there")


def issue_mark(row: Mapping, key: str = "issue") -> str:
    """The suffix of a phase name in text tables, explained by ISSUE_NOTE."""
    return {"all": "*", "some": "~"}.get(row.get(key), "")


def issue_text(phases: Optional[Mapping]) -> str:
    """``issue_phases`` of a node as text; a phase that also has ordered stamps says so."""
    return ", ".join(k + (" (some stamps)" if v == "some" else "") for k, v in sorted((phases or {}).items()))


def phase_clock_evidence(m: dict) -> dict:
    """Keep clock64 frequency assumptions visible in human and machine summaries."""
    clocks = {n["name"]: n.get("phase_clock", "unknown") for n in m.get("nodes", [])
              if n.get("warps") or n.get("warp_summary")}
    warnings = []
    if any(v in ("clock64_average_frequency", "mixed") for v in clocks.values()):
        warnings.append("Warp phase times assume constant SM frequency; DVFS can distort legacy clock64 records.")
    if any(v in ("globaltimer", "mixed") for v in clocks.values()):
        warnings.append("Direct globaltimer phase reads may run ahead of deferred barriers; barrier completion is unverified.")
    warnings.extend(f"{n['name']}: stamped at submission, not completion (CTAMAP_*_ISSUE): "
                    f"{issue_text(n['issue_phases'])}. The boundary to the next phase is where the work was submitted; "
                    "the other marks are ordered."
                    for n in m.get("nodes", []) if n["name"] in clocks and n.get("issue_phases"))
    if "unknown" in clocks.values():
        warnings.append("Warp phase clock provenance is unknown; sub-kernel time alignment is not certified.")
    return {"by_node": clocks, "warnings": warnings}


def gpu_identity(m: Mapping) -> dict:
    """CUDA ordinals are process-local. Only a declared distributed rank identifies a rank."""
    meta = m.get("meta") or {}
    device = (m.get("capture_axis") or {}).get("device")
    if device is None:
        device = meta.get("device")
    elif meta.get("device") is not None and str(device) != str(meta["device"]):
        raise ValueError(f"map device mismatch: capture axis {device}, metadata {meta['device']}")
    return {"device": device, "rank": meta.get("rank")}


def local_counters(m: Mapping) -> Mapping:
    """Only an explicit rank can select a strip from a distributed capture."""
    identity = gpu_identity(m)
    c = m.get("counters") or {}
    seen = set()
    for rank, strip in (m.get("rank_counters") or {}).items():
        if str(rank) in seen:
            raise ValueError(f"duplicate counter rank {rank}")
        seen.add(str(rank))
        declared = (strip.get("meta") or {}).get("rank")
        if declared is not None and str(declared) != str(rank):
            raise ValueError(f"counter rank mismatch: index {rank}, samples {declared}")
        if identity["rank"] is not None and str(rank) == str(identity["rank"]):
            device = (strip.get("meta") or {}).get("device")
            if device is not None and identity["device"] is not None and str(device) != str(identity["device"]):
                raise ValueError(f"counter device mismatch for local rank {rank}")
            if not c.get("samples"):
                c = strip or c
    meta = c.get("meta") or {}
    for key, expected in identity.items():
        actual = meta.get(key)
        if expected is not None and actual is not None and str(actual) != str(expected):
            raise ValueError(f"counter {key} mismatch: map {expected}, samples {actual}")
    return c


def gpu_label(identity: Mapping) -> str:
    return " · ".join(f"{label} {identity[key]}" for label, key in (("GPU", "device"), ("rank", "rank"))
                      if identity.get(key) is not None)

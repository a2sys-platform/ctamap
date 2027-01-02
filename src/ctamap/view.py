"""Interactive, self-contained HTML viewer of a map (no network access: data, script and styles are inline).

What it shows (docs/reading-a-map.md, µSmith Figures 5 and 13): time left to right; rows by CTA role set, with GPU and stream as secondary labels; per lane one row per
*job* (CTAs whose warps have the same roles: Figure 13's rows); the job's light band spans its CTAs, the thick lane is
the compute warps and the thin lane the loader warps of the CTA on the critical path, colored by phase where warp records
exist; the critical path in red with µs per segment; waits hatched (gray: producer still working, orange: handoff,
purple: SM slot, dark: launch); amber bands where no recorded compute span; counter strips right under the lanes
(DRAM read first, y scale 0-100 %); every GPU's strips (collapsible); warp rows of the CTAs on the path; per-rank table;
perturbation flags. Labels never overlap: path µs first, then launch names in the room left, truncated or dropped (hover
shows all). Launches narrower than a few pixels are drawn as one kind-colored block (the whole step stays readable).

Layout and interaction follow Nsight Systems / Nsight Compute: a compact summary bar (details in the info popover),
collapsible row groups with sticky labels, a sticky time axis and an overview strip (drag its window); wheel / pinch =
zoom at the cursor, drag = pan, shift-drag (or drag on the axis) = select a time range, W/S/A/D/F keys, double-click =
whole step; click a launch = detail panel (time, wait split, phases, CTA timing, counters during it) plus the launches it
depends on; click a path segment = its producer chain; the per-kind table sorts and highlights; the search box
highlights matches and jumps (Enter); "PNG" saves the view; light and dark theme. URL hash hooks (for scripted
screenshots): ``#launch=<name>``, ``#theme=dark``, ``#select=<launch>``, ``#window=T0:T1``, ``#range=T0:T1``, ``#q=<text>``,
``#kind=<kind>``, ``#warps=1``, ``#gpus=1``, ``#info=1``.
"""
from __future__ import annotations

import html
import json
import math
from bisect import bisect_right
from typing import Mapping, Optional

from . import info as MI
from .codegen import resource_line
from .flow import evidence_lines
from .mapjson import inverted_segments
from .overlay import SampleWindows, phase_spans
from .perturb import comparison_lines, flagged_kinds, paired_lines, timing_key

PALETTE = ("#4e79a7", "#59a14f", "#b07aa1", "#9c755f", "#76b7b2", "#edc948", "#f28e2b", "#86bcb6", "#d37295",
           "#79706e", "#a0cbe8", "#8cd17d", "#b6992d", "#499894", "#e15759", "#ff9da7")


def _color(kind: str) -> str:
    h = 0
    for ch in kind:
        h = (h * 131 + ord(ch)) & 0xFFFFFFFF
    return PALETTE[h % len(PALETTE)]


# kernel-kind colors of the viewer: kinds ranked by critical-path time get these in order (no red / orange / purple:
# those mean critical path, handoff and SM slot / perturbed)
KIND_PALETTE = ("#4e79a7", "#59a14f", "#edc948", "#76b7b2", "#9c755f", "#ff9da7", "#a0cbe8", "#8cd17d", "#499894",
                "#b6992d", "#d4a6c8", "#86bcb6", "#f1ce63", "#79706e", "#6b8fd6", "#c9b18a", "#5fa2a0", "#e0a3b5",
                "#9fb35c", "#bab0ac")


def kind_colors(m: Mapping, whole: Optional[Mapping] = None) -> dict:
    """Kind -> color, the same for a map and any window of it: kinds by walked-path time (the whole step's by_kind),
    then by summed kernel time, then by name; colors repeat after len(KIND_PALETTE) kinds."""
    whole = whole or m
    bk = whole.get("by_kind_us") or {}
    kt: dict = {}
    for n in list(whole.get("nodes", [])) or list(m.get("nodes", [])):
        k = n.get("kind", n["name"])
        cs = n.get("ctas") or []
        d = (max(r[5] for r in cs) - min(r[2] for r in cs)) if cs else 0.0
        kt[k] = kt.get(k, 0.0) + max(d, 0.0)
    for n in m.get("nodes", []):
        kt.setdefault(n.get("kind", n["name"]), 0.0)
    for k in bk:
        kt.setdefault(k, 0.0)

    def path_us(k):
        v = bk.get(k) or {}
        return sum(float(v.get(x) or 0.0) for x in ("work", "handoff", "slot", "launch", "skew", "wait"))

    order = sorted(kt, key=lambda k: (-path_us(k), -kt[k], k))
    return {k: KIND_PALETTE[i % len(KIND_PALETTE)] for i, k in enumerate(order)}


def _q(xs: list) -> list:
    """min, p10, median, p90, max."""
    import numpy as np

    if not xs:
        return [None] * 5
    if len(xs) == 1:
        return [round(xs[0], 3)] * 5
    return [round(float(x), 3) for x in np.percentile(xs, [0, 10, 50, 90, 100])]


def _hist(xs: list, bins: int = 20) -> dict:
    lo, hi = min(xs), max(xs)
    if hi - lo < 1e-9:
        return {"lo": round(lo, 3), "hi": round(hi, 3), "c": [len(xs)]}
    w = (hi - lo) / bins
    c = [0] * bins
    for x in xs:
        c[min(bins - 1, int((x - lo) / w))] += 1
    return {"lo": round(lo, 3), "hi": round(hi, 3), "c": c}


def cta_stats(cs: list) -> Optional[dict]:
    """Timing distribution over a launch's CTA records (detail panel): ``n``, distinct ``sms``; quantiles (min, p10,
    median, p90, max, µs) of ``start`` (CTA start after the launch's first CTA start), ``wait`` (start -> released)
    and ``work`` (released -> end); histograms ``h_start`` / ``h_work``. None without CTA records (CUPTI only)."""
    rs = [r for r in cs if r[0] is not None and r[0] >= 0 and r[2] is not None and r[5] is not None]
    if not rs:
        return None
    s0 = min(r[2] for r in rs)
    start = [r[2] - s0 for r in rs]
    wait = [r[3] - r[2] for r in rs if r[3] is not None]
    work = [r[5] - r[3] for r in rs if r[3] is not None]
    sms = {r[1] for r in rs}
    return {"n": len(rs), "released": len(work),
            "sms": len(sms) if all(sm is not None and sm >= 0 for sm in sms) else None,
            "start": _q(start), "wait": _q(wait), "work": _q(work),
            "h_start": _hist(start), "h_work": _hist(work) if work else None}


def counter_means(c: Optional[Mapping], a: float, b: float, starts: Optional[list] = None, *, coverage=None, full=None, full_mean=None, windows=None) -> Optional[list]:
    """Per counter strip (``c["labels"]`` order): [time-weighted mean %, max %] over [a, b], None where no sample
    overlaps. ``starts``: the samples' start times, sorted (pass them when calling per launch)."""
    if not c or not c.get("samples") or b <= a:
        return None
    ss = c["samples"]
    starts = starts if starts is not None else [r[0] for r in ss]
    nl = len(c["labels"])
    acc, wt, mx = [0.0] * nl, [0.0] * nl, [None] * nl
    interior, total = [0.0] * nl, [0.0] * nl
    need_full = full is not None or full_mean is not None
    if need_full:
        lo, hi = (windows or SampleWindows(c)).interior(a, b)
    i = max(0, bisect_right(starts, a) - 1)
    while i < len(ss) and ss[i][0] < b:
        r = ss[i]
        i += 1
        ov = min(b, r[1]) - max(a, r[0])
        if ov <= 0:
            continue
        for q in range(nl):
            v = r[2 + q] if 2 + q < len(r) else None
            if v is None or not math.isfinite(v):
                continue
            acc[q] += float(v) * ov
            wt[q] += ov
            if need_full and lo <= r[0] and r[1] <= hi:
                interior[q] += ov
                total[q] += ov * float(v)
            mx[q] = float(v) if mx[q] is None else max(mx[q], float(v))
    out = [[round(acc[q] / wt[q], 1), round(mx[q], 1)] if wt[q] > 0 else None for q in range(nl)]
    if coverage is not None:
        coverage.extend(round(100 * weight / (b - a), 3) for weight in wt)
    if full is not None:
        full.extend(round(100 * weight / (b - a), 3) for weight in interior)
    if full_mean is not None:
        full_mean.extend(round(t / w, 1) if w else None for t, w in zip(total, interior))
    return out if any(x is not None for x in out) else None


def _r(v, d=3):
    return None if v is None else round(float(v), d)


RANK_LABELS = ("dram_read_pct", "sm_active_pct", "tensor_pct")


def _rank_strip(c, span):
    strip = _strip_order(c, span) or {}
    strip = dict(strip, labels=strip.get("labels") or [], samples=strip.get("samples") or [])
    gaps = strip.setdefault("evidence", {}).setdefault("unmeasured_us", {})
    for label in RANK_LABELS:
        if label not in strip["labels"]:
            gaps[label] = [[0, span]]
    return strip


def _strip_order(c: Optional[Mapping], span_us=None, *, ranks: Optional[Mapping] = None) -> Optional[dict]:
    """Counter strips with DRAM read first (Figure 5: the HBM strip right under the kernels)."""
    if not c or not c.get("labels"):
        return c or None
    labs = list(c["labels"])
    first = [x for x in ("dram_read_pct", "dram_write_pct", "sm_active_pct", "tensor_pct") if x in labs]
    order = [labs.index(x) for x in first] + [i for i, x in enumerate(labs) if x not in first]
    out = dict(c)
    from .counters import evidence
    out["evidence"] = evidence(c, span_us, ranks=ranks)
    out["labels"] = [labs[i] for i in order]
    if c.get("metrics") and len(c["metrics"]) == len(labs):
        out["metrics"] = [c["metrics"][i] for i in order]
    out["samples"] = [[r[0], r[1], *[r[2 + i] if 2 + i < len(r) else None for i in order]] for r in c.get("samples", [])]
    return out


def launch_lanes(m, whole=None):
    """Keep CUDA streams process-local. A focused invocation identifies only its single launch."""
    whole = whole or m
    axis = whole.get("capture_axis") or {}
    device = MI.gpu_identity(whole)["device"]
    inv = axis.get("invocation") or {}
    focused = axis.get("target") and len(whole["nodes"]) == 1 and not axis.get("invocation_warning")
    keys = {}
    for n in m["nodes"]:
        gpu, pid = n.get("device", device), n.get("pid", axis.get("pid"))
        stream = n.get("stream")
        if stream is None and focused and (gpu, pid) == (axis.get("device"), axis.get("pid")):
            stream = inv.get("stream")
        keys[n["name"]] = gpu, pid, stream
    ordered = sorted(set(keys.values()), key=lambda k: tuple((v is None, v) for v in k))
    index = {key: i for i, key in enumerate(ordered)}
    lanes = [{"device": gpu, "pid": pid, "stream": stream,
              "label": f"GPU {gpu if gpu is not None else '?'} / Stream {stream if stream is not None else '?'}"}
             for gpu, pid, stream in ordered]
    return lanes, {name: index[key] for name, key in keys.items()}


def role_label(node, job):
    """Prefer an explicit CTA job; a warp layout by itself is not a job name."""
    if MI.is_cupti_only(node):
        return "Kernel only"
    role = job["job"]
    if node.get("job_source") == "declared":
        return role
    kind = node.get("kind") or node["name"]
    if role == "unrecorded":
        return f"{kind} · role unknown"
    if role == "all" or set(role.split("+")) <= {"compute", "loader"}:
        return kind
    return role.replace("+", " + ")


def cta_label(node, job):
    if MI.is_cupti_only(node):
        return "CUPTI only"
    if len(job["ctas"]) > 20:
        return f"n={job['n']} · CTAs {job['ctas']}"
    return f"CTAs {job['ctas']} · n={job['n']}"


def view_model(m: Mapping, whole: Optional[Mapping] = None, max_jobs: Optional[int] = None, max_rep: Optional[int] = None,
               ranks: Optional[Mapping] = None, title: str = "ctamap") -> dict:
    whole = whole or m
    names = [n["name"] for n in m["nodes"]]
    idx = {n: i for i, n in enumerate(names)}
    on_path: dict = {}
    for s in m.get("path", []):
        on_path.setdefault(s["node"], []).append(s["cta"])
    op = MI.opaque(whole)
    hinted = {h["kernel"] for h in op["hints"]}
    flagged = flagged_kinds(whole)
    pert = whole.get("perturbation") or None
    preds: dict = {}
    for e in m.get("edges", []):
        if e[0] in idx and e[1] in idx:
            preds.setdefault(idx[e[1]], []).append(idx[e[0]])
    colors = kind_colors(m, whole)
    ctr = _strip_order(MI.local_counters(m), m.get("span_us"), ranks=m.get("rank_counters"))
    starts = None
    if ctr and ctr.get("samples"):
        ctr = dict(ctr)
        ctr["samples"] = sorted(ctr["samples"], key=lambda r: r[0])
        starts = [r[0] for r in ctr["samples"]]
    pm = SampleWindows(ctr) if starts else None
    from .commq import comm_query
    comm = comm_query(whole, top=0)
    comm_coverage = comm["path_coverage"]
    splits = {row["name"]: {field: row[field] for field in ("send", "skew", "transit", "after", "handoff_in")}
              for row in comm["rows"]}
    lanes, lane_of = launch_lanes(m, whole)
    nodes = []
    for i, n in enumerate(m["nodes"]):
        cs = n.get("ctas", [])
        byid = {r[0]: r for r in cs}
        jobs = []
        if cs:
            pcs = on_path.get(n["name"], [])
            jobs_all = MI.cta_jobs(n)
            jobs_all.sort(key=lambda j: min(j["ids"]))
            for jn, j in enumerate(jobs_all):
                ids = set(j["ids"])
                if max_jobs and jn >= max_jobs and ids.isdisjoint(pcs):
                    continue
                rep = [c for c in dict.fromkeys(pcs) if c in ids][:max_rep]
                if not rep:
                    recorded = [c for c in ids if str(c) in (n.get("warps") or {})]
                    rep = [max(recorded or ids, key=lambda c: byid[c][5])]
                reps = []
                for c in rep:
                    r = byid[c]
                    ln = MI.lanes(n, c)
                    cw = ln.get("compute") or {}
                    ld = ln.get("loader") or {}
                    phases = phase_spans(n, c)
                    ph = {lane: [[p, _r(a), _r(b)] for p, a, b in d["spans"]]
                          for lane, d in phases.items()}
                    missing, partial, support = {}, {}, {}
                    for lane, data in phases.items() if pm else ():
                        missing[lane] = []
                        for phase, a, b in data["spans"]:
                            intervals = data["warp_intervals"][phase]
                            full, total = pm.support(intervals)
                            support.setdefault(lane, {})[phase] = [full, total]
                            if full < total:
                                missing[lane].append(phase)
                                continue
                            absent = set()
                            for start, end in intervals:
                                if end <= start:
                                    continue
                                means = []
                                counter_means(ctr, start, end, starts, full_mean=means, windows=pm)
                                absent.update(k for k, v in zip(ctr["labels"], means) if v is None)
                            absent = sorted(absent)
                            if absent:
                                partial.setdefault(lane, {})[phase] = absent
                    reps.append({"pm_support": support, "no_full_sample": missing, "missing_metrics": partial,
                                 "cta": c, "sm": r[1] if r[1] is not None and r[1] >= 0 else None, "s": _r(r[2]), "w": _r(r[3]), "m": _r(r[4]), "e": _r(r[5]),
                                 "cs": _r(cw.get("start")), "ce": _r(cw.get("end")), "ls": _r(ld.get("start")),
                                 "le": _r(ld.get("end")), "lroles": ld.get("roles", []),
                                 "croles": cw.get("roles", []), "ph": ph})
                jobs.append({"job": j["job"], "role": role_label(n, j), "ctaLabel": cta_label(n, j),
                             "ctas": j["ctas"], "n": j["n"], "s": _r(j["first_start"]),
                             "w": _r(j["first_waited"]), "e": _r(j["last_end"]), "reps": reps,
                             "path_ctas": [c for c in dict.fromkeys(pcs) if c in ids]})
        ns = _r(min((r[2] for r in cs), default=None))
        ne = _r(max((r[5] for r in cs), default=None))
        coverage, full, full_mean = [], [], []
        nodes.append({"name": n["name"], "worker": n.get("worker") or n["name"],
                      "lane": lane_of[n["name"]], "kind": n.get("kind", n["name"]), "kernel": MI.kernel_of(n),
                      "color": colors.get(n.get("kind", n["name"]), _color(n.get("kind", n["name"]))),
                      "grid": n.get("grid"), "n": len(cs), "nt": MI.cta_count_text(n),
                      "source": "cupti" if MI.is_cupti_only(n) else n.get("source") or ("stamp" if cs else "unknown"),
                      "comm_split": splits.get(n["name"]), "comm_excluded": comm_coverage["excluded"].get(n["name"]),
                      "comm": MI.is_comm(n), "opaque": MI.is_opaque(n), "hint": MI.kernel_of(n) in hinted,
                      "flag": n["name"] in flagged, "timing_key": timing_key(n, pert) if pert else None,
                      "flow_lines": list(evidence_lines(n.get("phase_flow") or {})),
                      "flow": n.get("phase_flow"), "jobs": jobs, "preds": preds.get(i, []),
                      "s": ns, "e": ne, "cta": None if MI.is_cupti_only(n) else cta_stats(cs),
                      "ctr": counter_means(ctr, ns, ne, starts, coverage=coverage, full=full, full_mean=full_mean, windows=pm) if cs else None,
                      "counter_coverage_pct": coverage, "counter_full_bin_pct": full, "counter_full_bin_mean": full_mean})
    path = []
    for s in m.get("path", []):
        pr = s.get("producer")
        path.append({"k": s["kind"], **MI.path_detail(s, comm_coverage["excluded"]), "n": idx.get(s["node"], -1), "c": s["cta"], "s": _r(s["start"]),
                     "e": _r(s["end"]), "wp": _r(s.get("wait_producer") or 0.0),
                     "p": idx.get(pr[0], -1) if pr else -1, "pc": pr[1] if pr else None})
    warps = []
    seen = set()
    for k, s in enumerate(m.get("path", [])):
        n = m["nodes"][idx[s["node"]]] if s["node"] in idx else None
        if s["kind"] != "work" or not n or "warps" not in n or (s["node"], s["cta"]) in seen:
            continue
        rows = n["warps"].get(str(s["cta"]))
        if rows:
            seen.add((s["node"], s["cta"]))
            warps.append({"seg": k, "node": idx[s["node"]], "cta": s["cta"], "phases": n.get("phases", []),
                          "iterations": n.get("warp_iterations", {}).get(str(s["cta"]), {}),
                          "rows": rows})
    opq = {"all": 0.0, "cupti": 0.0}
    for s in path:
        nd = nodes[s["n"]] if 0 <= s["n"] < len(nodes) else None
        if s["k"] == "work" and nd and nd["opaque"]:
            opq["all"] += s["e"] - s["s"]
            if nd["source"] == "cupti":
                opq["cupti"] += s["e"] - s["s"]
    kinds = []
    bk = whole.get("by_kind_us", {}) or {}
    agg: dict = {}
    for nd in nodes:
        a = agg.setdefault(nd["kind"], [0, 0.0])
        a[0] += 1
        a[1] += max(0.0, (nd["e"] or 0.0) - (nd["s"] or 0.0)) if nd["n"] else 0.0
    for k in dict.fromkeys(list(bk) + list(agg)):
        v = bk.get(k) or {}
        kinds.append({"kind": k, "color": colors.get(k, _color(k)), "launches": agg.get(k, [0, 0.0])[0],
                      "kernel_us": round(agg.get(k, [0, 0.0])[1], 3),
                      **{c: round(float(v.get(c) or 0.0), 3) for c in ("work", "handoff", "skew", "wait", "slot", "launch",
                                                                        "wait_producer")}})
    gaps = MI.compute_gaps(m)
    comparisons = (pert or {}).get("kernel_comparisons") or {}
    for node in nodes:
        record = ((pert or {}).get("kernels") or {}).get(node["timing_key"], {})
        if line := resource_line(record.get("codegen") or {}):
            node["resources"] = line
        if comparisons.get(node["name"]):
            node["timings"] = list(paired_lines(comparisons[node["name"]]))
    identity = MI.gpu_identity(whole)
    me = str(identity["rank"]) if identity["rank"] is not None else None
    rk = whole.get("ranks") or ranks
    rank_rows = []
    if rk:
        for r, v in sorted(rk.items(), key=lambda kv: int(kv[0])):
            rank_rows.append({"rank": r, "me": str(r) == me, "span": v.get("span_us"), "nc": v.get("no_compute_us"),
                              "pct": v.get("no_compute_pct"), "counters": bool(v.get("counters")),
                              "opaque": v.get("opaque_hints") or [], "unstamped": v.get("unstamped") or 0})
    ax = m.get("axis") or {}
    ck = whole.get("clock") or {}
    return {
        "title": title, "meta": {k: v for k, v in (m.get("meta") or {}).items() if not isinstance(v, (dict, list))},
        "span": float(m.get("span_us") or 0.0), "whole_span": float(whole.get("span_us") or 0.0),
        "shift": float(ax.get("shift_us") or 0.0), "axis_ref": ax.get("ref"), "totals": whole.get("totals_us", {}),
        "by_kind": whole.get("by_kind_us", {}), "nodes": nodes, "lanes": lanes, "path": path, "warps": warps,
        "gaps": gaps["gaps"], "nc_scope": MI.compute_scope(m), "nc_us": gaps["no_compute_us"], "nc_pct": gaps["pct"],
        "counters": ctr, "kinds": kinds, "opaque_us": round(opq["all"], 3), "opaque_cupti_us": round(opq["cupti"], 3),
        "rank_labels": list(RANK_LABELS),
        "rank_counters": {r: _rank_strip(c, m["span_us"]) for r, c in m["rank_counters"].items()} if m.get("rank_counters") else None,
        "rank": me, "device": identity["device"],
        "ranks": rank_rows, "opaque": op["hints"], "opaque_below": op["below"], "pert": pert,
        "comparison_lines": list(comparison_lines(pert)),
        "clock": {k: ck.get(k) for k in ("latency_ns", "pairs", "residual_mad_ns")} if ck else None,
        "res": whole.get("timer_resolution_ns"), "missing": whole.get("missing_records", 0),
        "window": whole is not m, "note": whole.get("note") or "",
        "comm_coverage": comm_coverage, "inverted_segments": inverted_segments(m),
        "warp_clock": MI.phase_clock_evidence(whole),
    }


def render_html(m: Mapping, title: str = "ctamap", whole: Optional[Mapping] = None, ranks: Optional[Mapping] = None,
                tracks: int = 4, window: Optional[tuple] = None, launch: Optional[str] = None) -> str:
    """``window``: (t0, t1) µs the page opens on (the whole map stays loaded; double-click shows all of it)."""
    vm = view_model(m, whole=whole, ranks=ranks, title=title)
    if launch is not None:
        vm["launch"] = [n["name"] for n in vm["nodes"]].index(launch)
    if window:
        vm["init"] = [float(window[0]), float(window[1])]
    data = json.dumps(vm, separators=(",", ":")).replace("<", "\\u003c").replace(">", "\\u003e") \
        .replace("&", "\\u0026")
    page = _TEMPLATE.replace("__TITLE__", html.escape(title)).replace("__TRACKS__", str(int(tracks)))
    return page.replace("__DATA__", data, 1)  # last, once: data can never be read as a template marker


_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>__TITLE__</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{--bg:#ffffff;--fg:#1f2328;--muted:#59636e;--faint:#8c959f;--line:#d8dee4;--line2:#eef1f4;--card:#f6f8fa;
 --accent:#0969da;--warn:#cf222e;--warnbg:#ffebe9;--chip:#eef1f4;--shadow:0 8px 28px rgba(31,35,40,.18);--red:#d62728;
 --hover:#eef4fd;--font:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif;
 --mono:ui-monospace,SFMono-Regular,Menlo,Consolas,"Liberation Mono",monospace;color-scheme:light}
[data-theme=dark]{--bg:#0f1115;--fg:#e6edf3;--muted:#9aa4af;--faint:#6e7681;--line:#30363d;--line2:#1c2128;
 --card:#161b22;--accent:#58a6ff;--warn:#ff7b72;--warnbg:rgba(248,81,73,.14);--chip:#21262d;
 --shadow:0 8px 28px rgba(0,0,0,.55);--red:#ff6b6b;--hover:#1c2a3d;color-scheme:dark}
*{box-sizing:border-box}
html,body{background:var(--bg);color:var(--fg)}
body{font:12px/1.45 var(--font);margin:0}
button,input,select{font:inherit;color:inherit}
#top{padding:10px 14px 6px 14px;border-bottom:1px solid var(--line)}
.r1{display:flex;align-items:center;gap:10px;min-width:0}
.brand{font-weight:700;font-size:11px;letter-spacing:.04em;color:#fff;background:#76b900;border-radius:4px;padding:1px 6px}
[data-theme=dark] .brand{color:#0f1115}
#title{font-size:15px;font-weight:600;margin:0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;min-width:60px}
#meta{color:var(--muted);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;flex:1;min-width:0;font-size:11px}
.btn{background:var(--card);border:1px solid var(--line);border-radius:6px;padding:2px 9px;cursor:pointer;height:24px;
 line-height:18px;white-space:nowrap}
.btn:hover{background:var(--hover)}.btn.on{border-color:var(--accent);color:var(--accent)}
#summary{display:flex;flex-wrap:wrap;align-items:center;gap:6px 18px;margin-top:8px}
.kpi{display:flex;flex-direction:column;min-width:0}
.kpi .k{font-size:10px;text-transform:uppercase;letter-spacing:.05em;color:var(--faint)}
.kpi .v{font-size:15px;font-weight:600;font-variant-numeric:tabular-nums;white-space:nowrap}
.kpi .v small{font-size:11px;font-weight:400;color:var(--muted);margin-left:3px}
.split{display:flex;flex-direction:column;gap:3px;min-width:260px}
.sbar{display:flex;height:9px;border-radius:3px;overflow:hidden;background:var(--line2);width:280px}
.sbar i{display:block;height:100%}
.slbl{font-size:11px;color:var(--muted);font-variant-numeric:tabular-nums;white-space:nowrap}
.slbl b{font-weight:600;color:var(--fg)}
.sw{display:inline-block;width:9px;height:9px;border-radius:2px;vertical-align:-1px;margin-right:3px}
.chip{display:inline-flex;align-items:center;gap:5px;border-radius:12px;padding:2px 9px;background:var(--chip);
 font-size:11px;white-space:nowrap;max-width:520px;overflow:hidden;text-overflow:ellipsis}
.kc .kn{max-width:230px;overflow:hidden;text-overflow:ellipsis}
.chip.warn{background:var(--warnbg);color:var(--warn);font-weight:600;white-space:normal;max-width:100%;overflow-wrap:anywhere}
#kchips{display:flex;flex-wrap:wrap;gap:4px 6px;margin-top:7px;align-items:center}
#kchips .lab{color:var(--faint);font-size:10px;text-transform:uppercase;letter-spacing:.05em;margin-right:2px}
.kc{cursor:pointer;border:1px solid transparent}.kc:hover{border-color:var(--line)}.kc.on{border-color:var(--accent)}
#content{transition:margin-right .12s}
body.pnl #content{margin-right:430px}
#sticky{position:sticky;top:0;z-index:10;background:var(--bg);border-bottom:1px solid var(--line)}
#bar{display:flex;flex-wrap:wrap;align-items:center;gap:6px;padding:6px 14px}
#bar .sep{width:1px;height:18px;background:var(--line);margin:0 4px}
#bar label{display:inline-flex;align-items:center;gap:4px;white-space:nowrap;color:var(--muted)}
#bar select{background:var(--card);border:1px solid var(--line);border-radius:6px;height:24px}
.sbox{display:inline-flex;align-items:center;border:1px solid var(--line);border-radius:6px;background:var(--card);
 height:24px;padding:0 4px 0 7px}
.sbox input{border:0;outline:0;background:transparent;width:230px}
.sbox .n{color:var(--faint);font-size:11px;min-width:34px;text-align:right;font-variant-numeric:tabular-nums}
.sbox button{border:0;background:transparent;cursor:pointer;padding:0 3px;color:var(--muted)}
#win,#rsel{color:var(--muted);font-variant-numeric:tabular-nums;white-space:nowrap}
#rsel b{color:var(--accent)}
.grow{flex:1}
#sel{padding:0 14px 5px 14px;min-height:0;color:var(--muted)}#sel:empty{display:none}
#sel b{color:var(--fg)}
#sel a,.lnk{color:var(--accent);cursor:pointer;text-decoration:none}
canvas{display:block}
#wrap{position:relative}
#cursor{position:absolute;top:0;bottom:0;width:1px;background:var(--accent);opacity:.45;pointer-events:none;display:none}
#tip{position:fixed;pointer-events:none;background:var(--bg);color:var(--fg);border:1px solid var(--line);
 border-radius:6px;padding:6px 9px;font-size:11px;max-width:540px;display:none;z-index:50;white-space:pre-wrap;
 box-shadow:var(--shadow);font-variant-numeric:tabular-nums}
#tip b{font-size:12px}
#pop{position:absolute;z-index:40;display:none;background:var(--bg);border:1px solid var(--line);border-radius:8px;
 box-shadow:var(--shadow);padding:12px 14px;width:min(760px,calc(100vw - 28px));max-height:80vh;overflow:auto}
#pop h4{margin:10px 0 4px 0;font-size:12px}#pop h4:first-child{margin-top:0}
#pop p{margin:3px 0}#pop ul{margin:3px 0;padding-left:18px}
kbd{font:11px var(--mono);border:1px solid var(--line);border-bottom-width:2px;border-radius:4px;padding:0 4px;
 background:var(--card)}
#panel{position:fixed;right:0;bottom:0;width:430px;background:var(--bg);border-left:1px solid var(--line);
 overflow:auto;display:none;z-index:20;padding:12px 14px 30px 14px}
body.pnl #panel{display:block}
.ph{display:flex;align-items:flex-start;gap:8px}
.pt{font:600 13px var(--mono);word-break:break-all;flex:1}
.x{border:0;background:transparent;font-size:18px;line-height:16px;cursor:pointer;color:var(--muted)}
.chips{display:flex;flex-wrap:wrap;gap:4px;margin:6px 0 4px 0}
.sec{margin-top:12px}
.sec h5{font-size:11px;text-transform:uppercase;letter-spacing:.05em;color:var(--faint);margin:0 0 5px 0;
 border-bottom:1px solid var(--line2);padding-bottom:3px;display:flex;justify-content:space-between;gap:8px}
.sec h5 span+span{text-transform:none;letter-spacing:0;font-weight:400}
.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:6px}
.m{background:var(--card);border-radius:6px;padding:5px 7px}
.m .k{font-size:10px;color:var(--faint)}.m .v{font-size:13px;font-weight:600;font-variant-numeric:tabular-nums}
.bars .r{display:grid;grid-template-columns:165px 1fr 70px;gap:6px;align-items:center;margin:2px 0}
.bars .t{height:8px;background:var(--line2);border-radius:2px;overflow:hidden}.bars .t i{display:block;height:100%}
.bars .n{text-align:right;font-variant-numeric:tabular-nums}
.bars .l{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.muted{color:var(--muted)}.warn{color:var(--warn);font-weight:600}
.pbtn{display:flex;gap:6px;margin-top:8px}
table{border-collapse:collapse;font-variant-numeric:tabular-nums}
td,th{padding:3px 9px;text-align:right;border-bottom:1px solid var(--line2);white-space:nowrap}
td:first-child,th:first-child{text-align:left}
th{font-weight:600;color:var(--muted);font-size:11px;background:var(--card);position:sticky;top:0}
th.s{cursor:pointer;user-select:none}th.s:hover{color:var(--fg)}
tr.k{cursor:pointer}tr.k:hover td{background:var(--hover)}tr.k.on td{background:var(--hover);font-weight:600}
tr.warn td{color:var(--warn)}
#tables{padding:12px 14px 30px 14px;display:flex;flex-wrap:wrap;gap:18px;align-items:flex-start}
.card{border:1px solid var(--line);border-radius:8px;overflow:auto;max-height:560px}
.card h3{margin:0;font-size:12px;padding:7px 10px;border-bottom:1px solid var(--line);background:var(--card);
 position:sticky;left:0}
.card .sub{font-weight:400;color:var(--faint);margin-left:6px}
.ptbl td,.ptbl th{padding:2px 6px}
</style></head><body>
<header id="top">
 <div class="r1"><span class="brand">ctamap</span><h1 id="title"></h1><span id="meta"></span>
  <button class="btn" id="b-info" title="legend, notes and controls (?)">&#9432; Legend &amp; notes</button>
  <button class="btn" id="b-theme" title="light / dark theme (T)">&#9680; Theme</button></div>
 <div id="summary"></div>
 <div id="kchips"></div>
 <canvas id="legend" style="margin-top:7px"></canvas>
</header>
<div id="content">
<div id="sticky">
 <div id="bar">
  <button class="btn" id="b-back" hidden>← Step map</button>
  <button class="btn" id="b-fit" title="whole step (F, double-click)">Fit</button>
  <button class="btn" id="b-in" title="zoom in (W, wheel)">+</button><button class="btn" id="b-out" title="zoom out (S)">&minus;</button>
  <button class="btn" id="b-zsel" title="zoom to the selected range (Z)">Zoom to range</button>
  <span class="sep"></span>
  <span class="sbox"><input id="q" placeholder="jump to launch (name or kind) - Enter" autocomplete="off" spellcheck="false">
   <span class="n" id="qn"></span><button id="q-prev" title="previous match (shift+Enter)">&#8249;</button><button id="q-next" title="next match (Enter)">&#8250;</button></span>
  <span class="sep"></span>
  <label title="Maximum overlap rows per CTA role on each stream">rows/role &le; <select id="tracks"><option>1</option><option>2</option><option>4</option><option>8</option><option>16</option>
<option>32</option></select></label>
  <label><input type="checkbox" id="c-gpus">every GPU's strips</label>
  <label><input type="checkbox" id="c-warps">warp rows</label>
  <button class="btn" id="b-png" title="save the current view as PNG">PNG</button>
  <span class="grow"></span><span id="rsel"></span><span id="win"></span>
 </div>
 <div id="sel"></div>
 <canvas id="mini"></canvas>
 <canvas id="axis"></canvas>
</div>
<div id="wrap"><canvas id="cv"></canvas><div id="cursor"></div></div>
<div id="tables"></div>
</div>
<aside id="panel"></aside>
<div id="tip"></div><div id="pop"></div>
<script>
"use strict";
const D=__DATA__;
let focusId=-1,priorWindow=null;
const axisShift=()=>focusId<0?D.shift:-D.nodes[focusId].s;
const axisTime=t=>t==null?"-":(Math.round((t+axisShift())*1000)/1000).toFixed(3);
let TRACKS=__TRACKS__;
const FONT='-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif';
const fnt=(px,b)=>(b?"600 ":"")+px+"px "+FONT;
const THEMES={
 light:{bg:"#ffffff",fg:"#1f2328",muted:"#59636e",faint:"#8c959f",grid:"#eef1f4",rule:"#d8dee4",lane:"#fbfcfd",
  strip:"#f3f5f7",stripMid:"#e3e7eb",stripBox:"#d0d7de",wait:"#d5d9de",res:"#c4c9cf",grp:"#f1f3f5",grpFg:"#1f2328",
  hatchBg:"rgba(255,255,255,.4)",selFill:"rgba(9,105,218,.10)",sel:"#0969da",outline:"#1f2328",amber:"#ffbf00",
  amberA:.30,red:"#d62728",held:"#b8860b",skew:"#007e92",prod:"#8c959f",slot:"#8e44ad",launch:"#4b535d",shade:"rgba(240,242,245,.78)",
  dimText:"#b8bec5",perturb:"#8e44ad",loader:"#3b434c"},
 dark:{bg:"#0f1115",fg:"#e6edf3",muted:"#9aa4af",faint:"#6e7681",grid:"#1a1f26",rule:"#30363d",lane:"#12151a",
  strip:"#161a21",stripMid:"#242a33",stripBox:"#30363d",wait:"#3a414b",res:"#4a525d",grp:"#181c23",grpFg:"#e6edf3",
  hatchBg:"rgba(0,0,0,.25)",selFill:"rgba(56,139,253,.16)",sel:"#58a6ff",outline:"#e6edf3",amber:"#d29922",
  amberA:.22,red:"#ff5c5c",held:"#e0b040",skew:"#48d5e7",prod:"#9aa4af",slot:"#b77fe0",launch:"#c9d1d9",shade:"rgba(15,17,21,.72)",
  dimText:"#484f58",perturb:"#c48df0",loader:"#c9d1d9"}};
let T=THEMES.light,theme="light",RED,WAITC,P={};
const $=id=>document.getElementById(id);
const esc=s=>String(s).replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const f1=v=>v==null||isNaN(+v)?"-":(+v).toFixed(1),f2=v=>v==null||isNaN(+v)?"-":(+v).toFixed(2);
const fu=v=>v==null||isNaN(+v)?"-":Math.abs(v)>=1000?(+v).toFixed(0):Math.abs(v)>=100?(+v).toFixed(1):(+v).toFixed(2);
const pc=(a,b)=>b>0?(100*a/b).toFixed(1)+"%":"-";
let t0=0,t1=Math.max(D.span,1e-3),hits=[],selSeg=-1,selNode=-1,chain=null,hl=null,rangeSel=null,dpr=window.devicePixelRatio||1;
const cv=$("cv"),ctx=cv.getContext("2d"),LEFT=318,RPAD=12,AXH=24,MINH=46;
function pat(col){const c=document.createElement("canvas");c.width=c.height=6;const g=c.getContext("2d");
 g.fillStyle=T.hatchBg;g.fillRect(0,0,6,6);g.strokeStyle=col;g.lineWidth=2;g.beginPath();
 g.moveTo(-1,7);g.lineTo(7,-1);g.moveTo(-1,1);g.lineTo(1,-1);g.moveTo(5,7);g.lineTo(7,5);g.stroke();
 return ctx.createPattern(c,"repeat");}
const WNAME={producer:"producer still working",handoff:"handoff (producer done)",skew:"skew (late GPU)",wait:"wait in the kernel",slot:"SM slot",launch:"launch"};
function setTheme(t,store){theme=THEMES[t]?t:"light";T=THEMES[theme];RED=T.red;
 WAITC={producer:T.prod,handoff:"#f28e2b",skew:T.skew,wait:T.held,slot:T.slot,launch:T.launch};
 P={unmeasured:pat(T.faint),producer:pat(WAITC.producer),handoff:pat(WAITC.handoff),slot:pat(WAITC.slot),launch:pat(WAITC.launch),skew:pat(WAITC.skew),wait:pat(WAITC.wait)};
 document.documentElement.setAttribute("data-theme",theme);miniCache=null;
 if(store)try{localStorage.setItem("ctamap-theme",theme);}catch(e){}
 if(ready){summary();legendBar();if($("pop").style.display==="block")info(true);drawAll();}}
// ---------------------------------------------------------------- summary bar, notes, tables
const pathKinds=["work","handoff","skew","wait","slot","launch"];
const pathTime=row=>pathKinds.reduce((sum,k)=>sum+(+row[k]||0),0);
const SEGC=()=>({work:RED,handoff:WAITC.handoff,slot:WAITC.slot,launch:WAITC.launch,skew:WAITC.skew,wait:WAITC.wait});
function summary(){
 $("title").textContent=D.title;document.title=D.title;
 const me=Object.entries(D.meta);$("meta").textContent=me.map(([k,v])=>k+": "+v).join("  ·  ");
 $("meta").title=me.map(([k,v])=>k+": "+v).join("\n");
 const t=D.totals,ks=pathKinds,tot=pathTime(t)||1,C=SEGC();
 let h="<div class='kpi'><span class='k'>critical path"+(D.window?" (whole step)":"")+"</span><span class='v'>"+f1(D.whole_span)+
  "<small>µs</small></span></div>";
 h+="<div class='split'><div class='sbar' title='walked path split: work / handoff / skew / wait / slot / launch'>"+
  ks.map(k=>t[k]?"<i style='width:"+(100*(+t[k]||0)/tot).toFixed(2)+"%;background:"+C[k]+"'></i>":"").join("")+
  "</div><div class='slbl'>"+ks.filter(k=>t[k]!=null).map(k=>"<span class='sw' style='background:"+C[k]+"'></span>"+
  k+" <b>"+f1(t[k])+"</b> <span>("+pc(+t[k],tot)+")</span>").join(" &nbsp;")+"</div></div>";
 if(t.wait_producer)h+="<div class='kpi' title='CTAs on the path waited this long, resident, while their producer still worked (overlapped, not added to the path)'><span class='k'>producer working</span><span class='v'>"+
  f1(t.wait_producer)+"<small>µs overlapped</small></span></div>";
 h+="<div class='kpi' title='Non-loader warp spans: "+D.nc_scope.warp_nodes+" nodes; CTA fallback: "+D.nc_scope.cta_nodes+". "+esc(D.nc_scope.note)+" '><span class='k'>no compute</span><span class='v'>"+f1(D.nc_us)+"<small>µs · "+f1(D.nc_pct)+
  "%</small></span></div>";
 h+="<div class='kpi' title='path work in kernels without named phases (dashed outline); CUPTI-only: the whole kernel interval, waits included'><span class='k'>opaque on path</span><span class='v'>"+pc(D.opaque_us,D.whole_span)+
  "<small>"+(D.opaque_cupti_us?"CUPTI only "+pc(D.opaque_cupti_us,D.whole_span):"")+"</small></span></div>";
 h+="<div class='kpi'><span class='k'>launches</span><span class='v'>"+D.nodes.length+"<small>"+D.path.length+" path segments</small></span></div>";
 const p=D.pert;let chips="";
 if(hasStep(p)){const s=p.step;chips+="<span class='chip' title='Step durations before and after instrumentation'>unstamped step <b>"+
  f2(s.unstamped_us)+" µs</b> · stamped "+f2(s.stamped_us)+" ("+(s.delta_pct==null?"-":(s.delta_pct>0?"+":"")+esc(s.delta_pct)+"%")+")</span>";
 }
 else if(!p?.step&&D.comparison_lines.length)chips+="<span class='chip'>Matched step comparisons: "+D.comparison_lines.length+" · Legend &amp; notes</span>";
 else chips+="<span class='chip warn' title='No unstamped vs stamped step measurements.'>&#9888; No unstamped vs stamped step measurements</span>";
 if(p?.flagged?.length)chips+="<span class='chip warn' title='Timing threshold or occupancy change'>&#9888; "+flagLabels(p)+"</span>";
 if(D.inverted_segments)chips+="<span class='chip warn'>"+D.inverted_segments+" reversed path segments · signed totals</span>";
 const cov=D.comm_coverage;
 if(cov&&cov.complete<cov.candidates)chips+="<span class='chip warn'>Communication: "+cov.complete+"/"+cov.candidates+" complete path splits · incomplete excluded from comm totals</span>";
 if(D.window)chips+="<span class='chip'>window "+f1(D.span)+" µs · totals are the whole step's</span>";
 if(D.meta.pm_warning)chips+="<span class='chip warn'>"+esc(D.meta.pm_warning)+"</span>";
 for(const message of [...((D.counters&&D.counters.evidence&&D.counters.evidence.warnings)||[]), ...((D.warp_clock&&D.warp_clock.warnings)||[])])
  chips+="<span class='chip warn'>"+esc(message)+"</span>";
 h+="<div style='display:flex;flex-wrap:wrap;gap:6px'>"+chips+"</div>";
 $("summary").innerHTML=h;
 const top=D.kinds.filter(k=>pathTime(k)>0).sort((a,b)=>pathTime(b)-pathTime(a)).slice(0,8);
 $("kchips").innerHTML=top.length?"<span class='lab'>on the path</span>"+top.map(k=>"<span class='chip kc"+(hl&&hl.kind===k.kind?
  " on":"")+"' data-kind='"+D.kinds.indexOf(k)+"' title='click: highlight its launches'><span class='sw' style='background:"+
  k.color+"'></span><span class='kn'>"+esc(k.kind)+"</span> <span class='muted'>"+f1(pathTime(k))+"</span></span>").join(""):"";
}
function notesHTML(){
 const t=D.totals,parts=pathKinds.filter(k=>t[k]!=null).map(k=>k+" "+f1(t[k]));
 let h="<h4>Legend</h4><canvas id='leg'></canvas><h4>This map</h4>";
 if(D.counters){h+="<h4>Counter evidence</h4><p>"+esc(D.counters.evidence?.scope_note||"")+"</p>";
  const ev=D.counters.evidence||{};
  for(const [k,v] of Object.entries(ev.compute_metrics||{}))
   h+="<p><b>"+esc(k)+"</b>: "+esc(v)+"</p>";
  for(const message of ev.warnings||[])h+="<p class='warn'>"+esc(message)+"</p>";
  if(ev.alignment)h+="<p>Alignment: "+esc(JSON.stringify(ev.alignment))+"</p>";}
 h+="<p>"+Object.entries(D.meta).map(([k,v])=>esc(k)+": "+esc(v)).join(", ")+"</p>";
 h+="<p>"+(D.window?"Window of "+f1(D.span)+" µs; totals and tables are the whole step's. ":"")+
  "Walked path <b>"+f1(D.whole_span)+" µs</b> = "+parts.join(" + ")+" µs"+
  (t.wait_producer?"; CTAs on the path also waited "+f1(t.wait_producer)+" µs while their producer still worked "+
  "(overlapped, not added)":"")+". No compute "+f1(D.nc_us)+" µs ("+f1(D.nc_pct)+"%). Timer step "+esc(D.res)+" ns; "+
  esc(D.missing)+" records missing.</p>";
 const p=D.pert;
 if(hasStep(p)){const s=p.step;h+="<p><b>Perturbation</b>: step unstamped <b>"+f2(s.unstamped_us)+
  " µs</b>, stamped "+f2(s.stamped_us)+" µs ("+(s.delta_pct==null?"-":(s.delta_pct>0?"+":"")+
  esc(s.delta_pct)+"%")+").</p>";}
 else if(p?.step||!D.comparison_lines.length)h+="<p class='warn'>No unstamped vs stamped step measurements. "+sampleInfo(p?.step)+"</p>";
 for(const line of D.comparison_lines)h+="<p>"+esc(line)+"</p>";
 if(p?.flagged?.length)h+="<p class='warn'>Flagged (timing threshold "+esc(p.threshold_pct)+"% or occupancy change): "+flagLabels(p)+"</p>";
 if(D.note)h+="<p class='muted'>"+esc(D.note)+"</p>";
 let ax=D.axis_ref?"Time axis: 0 = "+esc(D.axis_ref)+"'s first stamp; this view starts at "+f2(D.shift)+" µs":
  "Time axis: 0 = this GPU's first stamp";
 if(D.clock&&D.clock.latency_ns!=null)ax+="; clocks aligned by one latency "+f1(D.clock.latency_ns)+" ns fitted to "+
  esc(D.clock.pairs)+" matched send/receive pairs (median |residual| "+f1(D.clock.residual_mad_ns)+" ns)";
 h+="<p>"+(focusId<0?ax:"Time axis: 0 = first recorded CTA of the selected launch")+".</p>";
 if(D.opaque.length)h+="<p><b>Opaque</b> (the map cannot see inside; dashed path outline; at least 5% of the path): "+
  D.opaque.map(o=>esc(o.kernel)+" "+o.opaque_us.toFixed(1)+" µs ("+(100*o.frac).toFixed(1)+"%"+(o.cupti?
  ", CUPTI only: stamp it":"")+")").join("; ")+". Add Level 1 stamps to CUPTI-only kernels, Level 2-3 marks to the others.</p>";
 h+="<h4>Controls</h4><ul><li>Wheel or pinch over the timeline: zoom at the cursor; horizontal swipe or drag: pan; "+
  "<kbd>shift</kbd>+wheel or wheel over the labels: scroll the page.</li><li><kbd>shift</kbd>+drag (or drag on the time axis): "+
  "select a time range (its duration and the path time inside it show in the toolbar); <kbd>Z</kbd> zooms to it, "+
  "<kbd>Esc</kbd> clears.</li><li><kbd>W</kbd>/<kbd>S</kbd> zoom, <kbd>A</kbd>/<kbd>D</kbd> pan, <kbd>F</kbd> or double-click: "+
  "whole step, <kbd>/</kbd> search, <kbd>T</kbd> theme.</li><li>Overview strip: drag the window or click to move it.</li>"+
  "<li>Click a launch: detail panel + the launches it depends on; click a path segment: its producer chain; click a "+
  "row-group heading: collapse it; click a kind (chips, table): highlight its launches.</li></ul>";
 return h;}
function legendBar(){const L=$("legend"),W=Math.max(400,$("top").clientWidth-28);const H=legend(null,W);L.width=W*dpr;L.height=H*dpr;
 L.style.width=W+"px";L.style.height=H+"px";const g=L.getContext("2d");g.scale(dpr,dpr);legend(g,W);}
function info(keep){const pp=$("pop");if(!keep&&pp.style.display==="block"){pp.style.display="none";return;}
 pp.innerHTML=notesHTML();const b=$("b-info").getBoundingClientRect();pp.style.display="block";
 pp.style.top=(b.bottom+window.scrollY+6)+"px";pp.style.left=Math.max(8,Math.min(b.right-pp.offsetWidth,window.innerWidth-pp.offsetWidth-8))+"px";
 const L=$("leg"),W=Math.min(720,pp.clientWidth-30);const H=legend(null,W);L.width=W*dpr;L.height=H*dpr;
 L.style.width=W+"px";L.style.height=H+"px";const g=L.getContext("2d");g.scale(dpr,dpr);legend(g,W);}
let sortK={col:"path",dir:-1};
function tables(){
 let tb="";
 if(D.ranks.length){tb+="<div class='card'><h3>Per GPU<span class='sub'>no compute = amber bands; communication kernels do not count</span></h3><table><tr>"+
  "<th>rank</th><th>walked µs</th><th>no compute µs</th><th>%</th><th>counters</th><th>opaque</th></tr>"+
  D.ranks.map(r=>"<tr><td>rank "+esc(r.rank)+(r.me?" (this map)":"")+(r.unstamped?" <i>("+esc(r.unstamped)+
  " launches unseen)</i>":"")+"</td><td>"+f1(r.span)+"</td><td>"+f1(r.nc)+"</td><td>"+f1(r.pct)+"%</td><td>"+
  (r.counters?"yes":"no")+"</td><td>"+esc(r.opaque.join(", "))+"</td></tr>").join("")+"</table></div>";}
 if(D.kinds.length){const cols=[["kind","kind"],["launches","launches"],["kernel_us","kernel µs"],["path","path µs"],["work","work"],
  ["handoff","handoff"],["skew",WNAME.skew],["wait",WNAME.wait],["slot","slot"],["launch","launch"],["wait_producer","producer working"]];
  const val=(k,c)=>c==="path"?pathTime(k):k[c];
  const rows=D.kinds.map((k,i)=>[k,i]).sort((a,b)=>{const x=val(a[0],sortK.col),y=val(b[0],sortK.col);
   return (typeof x==="string"?String(x).localeCompare(y):x-y)*sortK.dir||a[1]-b[1];});
  tb+="<div class='card'><h3>Walked path by kernel kind (µs)<span class='sub'>click a heading to sort, a row to highlight its launches</span></h3><table id='ktab'><tr>"+
   cols.map(([c,l])=>"<th class='s' data-col='"+c+"'>"+l+(sortK.col===c?(sortK.dir>0?" ▲":" ▼"):"")+"</th>").join("")+"</tr>"+
   rows.map(([k,i])=>"<tr class='k"+(hl&&hl.kind===k.kind?" on":"")+"' data-kind='"+i+"'><td><span class='sw' style='background:"+
   k.color+"'></span>"+esc(k.kind)+"</td><td>"+k.launches+"</td><td>"+f1(k.kernel_us)+"</td><td>"+f1(val(k,"path"))+"</td>"+
   ["work","handoff","skew","wait","slot","launch","wait_producer"].map(c=>"<td>"+f1(k[c]||0)+"</td>").join("")+"</tr>").join("")+"</table></div>";}
 const p=D.pert;
 if(p&&p.kernels){const ks=Object.entries(p.kernels);if(ks.length)tb+="<div class='card'><h3>Kernel overhead<span class='sub'>CUPTI, median</span></h3>"+
  "<table class='ptbl'><tr><th>kernel</th><th>stamped build</th><th>samples (before → after)</th><th>unstamped µs</th><th>stamped µs</th><th>Δ µs</th><th>Δ %</th>"+
  "<th>own delta %</th><th>regs/thread</th><th>max CTAs/SM</th></tr>"+ks.map(([k,v])=>{const cg=v.codegen||{};return "<tr"+(v.flag?
  " class='warn'":"")+"><td>"+esc(k)+"</td><td>"+(v.stamped?"yes":"no")+"</td><td>"+sampleInfo(v)+"</td><td>"+(v.unstamped_us?.toFixed(3)??"—")+"</td><td>"+
  (v.stamped_us?.toFixed(3)??"—")+"</td><td>"+signed(v.delta_us,3)+"</td><td>"+signed(v.delta_pct,2)+"</td><td>"+(v.own_delta_pct==null?"-":esc(v.own_delta_pct))+
  "</td><td>"+(cg.regs?esc(cg.regs.map(x=>x??"—").join(" → ")):"-")+
  "</td><td>"+(cg.occupancy?esc(cg.occupancy.map(x=>x??"—").join(" → ")):"-")+"</td></tr>";}).join("")+"</table></div>";}
 $("tables").innerHTML=tb;}
// ---------------------------------------------------------------- legend (graphics; also in the PNG)
function legend(g,W){let x=0,y=2;const LH=20;const items=[];const item=(draw,label)=>items.push([draw,label]);
 const K0=D.kinds.length?D.kinds[0].color:"#4e79a7";
 item((g,x,y)=>{g.fillStyle=T.res;g.fillRect(x,y,8,14);g.fillStyle=K0;g.fillRect(x+8,y,8,14);
  g.globalAlpha=.6;g.fillRect(x+16,y,6,14);g.globalAlpha=1},"wait / work / after main");
 item((g,x,y)=>{g.fillStyle=K0;g.fillRect(x,y,22,9);g.fillStyle=T.loader;g.fillRect(x,y+11,22,3)},
  "compute lane / loader lane (phases on path CTAs)");
 item((g,x,y)=>{g.fillStyle=K0;g.globalAlpha=.85;g.fillRect(x,y+2,22,12);g.globalAlpha=1;g.fillStyle=RED;g.fillRect(x,y,22,2)},
  "narrow launch (kind color; red top = on the path)");
 item((g,x,y)=>{g.strokeStyle=RED;g.lineWidth=1.5;g.strokeRect(x+.5,y+.5,21,13);},"critical path (µs per segment)");
 for(const k of Object.keys(WNAME))item((g,x,y)=>{g.fillStyle=P[k];g.fillRect(x,y,22,14);
  g.strokeStyle=RED;g.lineWidth=.6;g.strokeRect(x,y,22,14)},WNAME[k]);
 item((g,x,y)=>{g.fillStyle=T.amber;g.globalAlpha=.45;g.fillRect(x,y,22,14);g.globalAlpha=1},"no compute");
 item((g,x,y)=>{g.setLineDash([3,2]);g.strokeStyle=RED;g.lineWidth=1;g.strokeRect(x+.5,y+.5,21,13);g.setLineDash([])},"opaque");
 item((g,x,y)=>{g.strokeStyle=T.perturb;g.lineWidth=2;g.strokeRect(x+1,y+1,20,12)},"perturbed");
 item((g,x,y)=>{g.strokeStyle=T.sel;g.lineWidth=2;g.strokeRect(x+1,y+1,20,12)},"search / kind match");
 for(const [key,[color,label]] of Object.entries(PHASE_GROUPS)){
  if(D.warps.some(w=>w.phases.some(p=>phaseGroup(p)===key)))
   item((g,x,y)=>{g.fillStyle=color;g.fillRect(x,y,22,14)},label);}
 if(g){g.font=fnt(11);g.textBaseline="middle";}const mc=document.createElement("canvas").getContext("2d");mc.font=fnt(11);
 for(const [draw,label] of items){const w=30+mc.measureText(label).width+14;if(x+w>W&&x>0){x=0;y+=LH;}
  if(g){draw(g,x,y+2);g.fillStyle=T.fg;g.fillText(label,x+28,y+9);}x+=w;}
 return y+LH-2;}
// ---------------------------------------------------------------- drawing helpers
const NAMEH=13,THICK=14,THIN=7,JGAP=6,JOBH=THICK+THIN+JGAP,ROWGAP=5,STRIPH=22,STRIPGAP=5,WROW=9,WHEAD=12,FLATH=9,GH=20;
const COMPACT=5;  // launches narrower than this (px) are one kind-colored block
const SLAB={dram_read_pct:"DRAM read",dram_write_pct:"DRAM write",sm_active_pct:"SM active",tensor_pct:"Tensor",
 sm_throughput_pct:"SM throughput",fma_pct:"FMA pipes",fmalite_pct:"FMA-lite pipe",alu_pct:"ALU pipe",fp64_pct:"FP64 pipe",
 warps_active_pct:"warps active",l2_pct:"L2",nvlink_rx_pct:"NVLink rx",nvlink_tx_pct:"NVLink tx"};
const SCOL={dram_read_pct:"#2f6db5",dram_write_pct:"#7aa6dc",sm_active_pct:"#59a14f",tensor_pct:"#b07aa1",
 warps_active_pct:"#76b7b2",l2_pct:"#9c755f",nvlink_rx_pct:"#8c6d31",nvlink_tx_pct:"#bd9e39"};
const STRIPC=["#4e79a7","#f28e2b","#59a14f","#e15759","#76b7b2","#edc948","#b07aa1","#9c755f"];
const slab=l=>SLAB[l]||String(l).replace(/_pct$/,""),scol=(l,i)=>SCOL[l]||STRIPC[i%STRIPC.length];
const PHPAL=["#4e79a7","#59a14f","#b07aa1","#76b7b2","#9c755f","#edc948","#86bcb6","#8cd17d","#a0cbe8","#d4a6c8",
 "#499894","#b6992d"];
const PHASE_GROUPS={load:["#397dcc","load issue"],wait:["#ffb340","wait"],compute:["#22845f","compute"],
 score:["#875bb3","score"],empty_commit:["#a6afb9","empty commit"]};
function phaseGroup(p){return /^(load|wait|compute|score|empty_commit)(?:_|[0-9]*$)/.exec(p)?.[1];}
function phCol(p){if(p==="waited")return T.wait;if(p==="main"||p==="end")return T.res;
 const group=phaseGroup(p);if(group)return PHASE_GROUPS[group][0];let h=0;
 for(const ch of String(p))h=(h*131+ch.charCodeAt(0))>>>0;return PHPAL[h%PHPAL.length];}
function dark(hex){if(hex[0]!=="#")return false;const v=parseInt(String(hex).slice(1),16);return .299*(v>>16)+.587*((v>>8)&255)+.114*(v&255)<140;}
function fitText(t,w,g){g=g||ctx;t=String(t);if(w<10)return "";if(g.measureText(t).width<=w)return t;let lo=0,hi=t.length;
 while(lo<hi){const m=(lo+hi+1)>>1;if(g.measureText(t.slice(0,m)+"…").width<=w)lo=m;else hi=m-1;}
 return lo>=3?t.slice(0,lo)+"…":"";}
// free width in a label strip from x0 (up to xmax) given the occupied [a,b] intervals
function room(occ,x0,xmax){let m=xmax;for(const [a,b] of occ){if(a<=x0&&b>x0)return 0;if(a>x0&&a<m)m=a;}return m-x0;}
// the first place at or after x0 (before xmax) with room for minw px; else the widest place; [x, width]
function spot(occ,x0,xmax,minw){const cs=[x0,...occ.map(o=>o[1]).filter(b=>b>x0&&b<xmax)].sort((a,b)=>a-b);let best=[x0,0];
 for(const c of cs){const w=room(occ,c,xmax);if(w>=minw)return [c,w];if(w>best[1])best=[c,w];}return best;}
function pack(ids,cap,items=D.nodes){
 const order=ids.slice().sort((a,b)=>items[a].s-items[b].s||a-b),ends=[],rowOf={};
 for(const i of order){const n=items[i];let r=ends.findIndex(e=>e<=n.s);
  if(r<0){if(ends.length<Math.max(1,cap)){r=ends.length;ends.push(-Infinity);}
   else{r=0;for(let k=1;k<ends.length;k++)if(ends[k]<ends[r])r=k;}}
  ends[r]=Math.max(ends[r],n.e);rowOf[i]=r;}
 return {rowOf,n:ends.length};}
function launchRows(ids,cap,hier){
 const groups=new Map(),items=[],rows=[];
 for(const i of ids){const n=D.nodes[i];
  for(const j of n.jobs){
   const key=hier?items.length:JSON.stringify([j.role,j.job,j.ctaLabel,n.lane]);
   if(!groups.has(key))groups.set(key,{launch:i,role:j.role,cta:j.ctaLabel,lane:n.lane,ids:[],compute:false,loader:false});
   const g=groups.get(key);
   g.compute ||= j.reps.some(r=>r.cs!=null);
   g.loader ||= j.reps.some(r=>r.ls!=null);
   groups.get(key).ids.push(items.length);items.push({i,j,s:j.s,e:j.e});
  }}
 for(const group of groups.values()){
  const pk=pack(group.ids,cap,items);
  for(const id of group.ids)items[id].r=rows.length+pk.rowOf[id];
  for(let r=0;r<pk.n;r++)rows.push(group);
 }
 return {items,rows,n:rows.length};
}
function laneText(n){const l=D.lanes[n.lane];return l.label+(l.pid==null?"":" · PID "+l.pid);}
let showGpus=false,showWarps=D.warps.length<=24,ready=false;
const COLL={rank:false,worker:false,launches:false,counters:false};
const SUCC={};D.nodes.forEach((n,i)=>(n.preds||[]).forEach(p=>(SUCC[p]=SUCC[p]||[]).push(i)));
// counter strips that stay below 1 % over the whole step are drawn as thin rows (no empty 0-100 % boxes)
const FLAT=new Set();if(D.counters)D.counters.labels.forEach((l,i)=>{let mx=0;for(const s of D.counters.samples)
 if(s[2+i]!=null)mx=Math.max(mx,+s[2+i]);if(mx<1&&!D.counters.evidence.unmeasured_us[l])FLAT.add(l);});
const width=()=>Math.max(600,$("wrap").clientWidth||window.innerWidth);
let pxu=1;const X=t=>LEFT+(t-t0)*pxu,tAt=x=>t0+(x-LEFT)/pxu;
function ticks(W){const shift=axisShift(),span=t1-t0;let tick=1e-3;for(const t of [.001,.002,.005,.01,.02,.05,.1,.2,.5,1,2,5,10,20,50,100,200,500,1e3,2e3,5e3,1e4,2e4,5e4,1e5,2e5,5e5])
  {if(span/t<=Math.max(4,(W-LEFT)/95)){tick=t;break}tick=t;}const out=[];
 for(let t=Math.ceil((t0+shift)/tick)*tick-shift;t<=t1;t+=tick)out.push(t);return out;}
function sizeCanvas(c,W,H){if(c.width!==Math.round(W*dpr)||c.height!==Math.round(H*dpr)){c.width=Math.round(W*dpr);c.height=Math.round(H*dpr);}
 c.style.width=W+"px";c.style.height=H+"px";const g=c.getContext("2d");g.setTransform(dpr,0,0,dpr,0,0);return g;}
const isDim=i=>(chain&&!chain.nodes.has(i))||(hl&&!hl.set.has(i));
let pending=false;function req(){if(!pending){pending=true;requestAnimationFrame(()=>{pending=false;drawAll();});}}
function drawAll(){draw();drawAxis();drawMini();}
// ---------------------------------------------------------------- main canvas
function groupHead(y,W,key,title,sub,open){ctx.fillStyle=T.grp;ctx.fillRect(0,y,W,GH-3);ctx.fillStyle=T.rule;ctx.fillRect(0,y+GH-3,W,1);
 ctx.fillStyle=T.grpFg;ctx.font=fnt(11,1);ctx.textBaseline="middle";const tt=(open?"▾ ":"▸ ")+title;ctx.fillText(tt,8,y+GH/2-1);
 if(sub){const w=ctx.measureText(tt).width;ctx.font=fnt(10);ctx.fillStyle=T.muted;ctx.fillText(sub,16+w,y+GH/2-1);}
 ctx.textBaseline="alphabetic";hits.push({x:0,y,w:W,h:GH-2,z:6,group:key,tip:"click: "+(open?"collapse":"expand")+" "+title});}
const workerName=n=>/^worker\b/i.test(n.worker)?n.worker:"worker "+n.worker;
// Step view with few launches: the GPU (rank) row with every launch in view and the no-compute time under them
function drawRank(ids,W,y){const right=W-RPAD,rank=D.meta.rank==null?"GPU activity":"rank "+D.meta.rank;
 ctx.fillStyle=T.grp;ctx.fillRect(0,y,W,29);
 let idle=0;for(const [a,b] of D.gaps)idle+=Math.max(0,Math.min(b,t1)-Math.max(a,t0));
 ctx.font=fnt(12,1);ctx.fillStyle=T.fg;ctx.fillText((COLL.launches?"▸ ":"▾ ")+rank,8,y+18);
 ctx.font=fnt(10);ctx.fillStyle=RED;ctx.fillText(fitText("no compute "+f2(idle)+" µs ("+pc(idle,Math.min(t1,D.span)-Math.max(t0,0))+")",LEFT-114),109,y+18);
 for(const i of ids){const n=D.nodes[i],a=Math.max(LEFT,X(n.s)),b=Math.min(right,X(n.e));if(b<=a)continue;
  ctx.globalAlpha=.85;ctx.fillStyle=n.color;ctx.fillRect(a,y+5,b-a,14);ctx.globalAlpha=1;
  hits.push({x:a,y:y+5,w:b-a,h:14,z:2,node:i,tip:nodeTip(n)});}
 for(const [a,b] of D.gaps){const xa=Math.max(LEFT,X(a)),xb=Math.min(right,X(b));if(xb>xa){ctx.fillStyle=T.amber;ctx.fillRect(xa,y+21,xb-xa,5);}}
 hits.push({x:0,y,w:LEFT,h:29,z:6,group:"launches",tip:"click: "+(COLL.launches?"expand ":"collapse ")+rank});}
function drawWorker(i,W,y,h,key){const n=D.nodes[i],a=Math.max(LEFT,X(n.s)),b=Math.min(W-RPAD,X(n.e)),name=workerName(n);
 ctx.fillStyle=T.strip;ctx.fillRect(0,y,W,h);
 ctx.font=fnt(11,1);ctx.fillStyle=T.fg;ctx.fillText(fitText((COLL[key]?"▸ ":"▾ ")+name,LEFT-26),20,y+h/2+4);
 hits.push({x:0,y,w:LEFT,h,z:6,group:key,tip:"click: "+(COLL[key]?"expand ":"collapse ")+name});
 if(b>a){ctx.fillStyle=n.color;ctx.fillRect(a,y+3,b-a,h-6);ctx.font=fnt(10);ctx.fillStyle=dark(n.color)?"#fff":"#111";
  ctx.fillText(fitText(name+" · "+n.nt,b-a-6),a+3,y+h/2+3.5);
  hits.push({x:a,y:y+3,w:b-a,h:h-6,z:2,node:i,tip:nodeTip(n)});}}
// Single invocation: keep all timestamps in step coordinates until drawing the axis.
function drawLaunch(n,W,ys,header,top,bottom){
 const right=W-RPAD,lo=a=>Math.max(LEFT,X(a)),hi=b=>Math.min(right,X(b));
 const lane=D.lanes[n.lane],rank=D.meta.rank==null?"GPU activity":"rank "+D.meta.rank;
 const gaps=D.gaps.map(([a,b])=>[Math.max(a,n.s),Math.min(b,n.e)]).filter(([a,b])=>b>a);
 const idle=gaps.reduce((v,[a,b])=>v+b-a,0);
 const text=(s,x,y,w,c=T.fg,size=11,bold=false)=>{
  ctx.font=fnt(size,bold);ctx.fillStyle=c;ctx.fillText(fitText(s,w),x,y);};
 const bar=(a,b,y,h,color,label,tip,fg=T.fg,phaseCTA=null)=>{
  const x=lo(a),w=hi(b)-x;if(w<=0)return;
  if(typeof color!=="string"){ctx.fillStyle=T.bg;ctx.fillRect(x,y,w,h);}
  ctx.fillStyle=color;ctx.fillRect(x,y,w,h);
  if(label&&w>12)text(label,x+3,y+h/2+3.5,w-5,fg,h>13?11:9);
  if(tip)hits.push({x,y,w,h,z:2,node:focusId,phaseCTA,tip:tip+" · "+f2(b-a)+" µs\n"+
    axisTime(a)+" .. "+axisTime(b)+" µs from first CTA"});
 };
 ctx.fillStyle=T.grp;ctx.fillRect(0,header,W,29);
 const fold=(key,label,x,y,h,tip)=>{
  text((COLL[key]?"▸ ":"▾ ")+label,x,y+h/2+4,key==="rank"?100:LEFT-x-4,T.fg,12,true);
  hits.push({x:0,y,w:LEFT,h,z:6,group:key,tip:(COLL[key]?"Expand ":"Collapse ")+tip});
 };
 const worker=workerName(n);
 const detail=n.name+" · "+n.nt+" · "+laneText(n);
 fold("rank",rank,8,header,29,rank+" · no compute in recorded scope");
 text("no compute "+f2(idle)+" µs ("+pc(idle,n.e-n.s)+")",109,header+18,LEFT-114,RED,10);
 const fg=dark(n.color)?"#fff":"#111";
 bar(n.s,n.e,header+5,15,n.color,worker,detail,fg);
 for(const [a,b] of gaps)bar(a,b,header+21,5,T.amber,null,"No compute in recorded scope");
 if(COLL.rank)return;
 ctx.fillStyle=T.strip;ctx.fillRect(0,header+29,W,25);
 fold("worker",worker,20,header+29,25,worker+" · "+detail);
 const context=lane.device==null&&lane.stream==null?"":" · "+laneText(n);
 bar(n.s,n.e,header+34,14,n.color,worker+" · "+n.nt+context,detail,fg);
 if(COLL.worker)return;
 for(const [a,b] of gaps){
  ctx.globalAlpha=T.amberA;bar(a,b,top,bottom-top,T.amber,null,null);ctx.globalAlpha=1;
 }
 const row=new Map(),height=19;
 n.jobs.forEach((j,k)=>{
  const y=ys[k],cy=y+5,ly=y+27;
  ctx.fillStyle=T.rule;ctx.fillRect(0,y,W,1);
  ctx.font=fnt(11,true);
  text(j.role,32,y+18,LEFT-95,T.fg,ctx.measureText(j.role).width>LEFT-95?10:11,true);
  text(j.ctaLabel,32,y+34,LEFT-95,T.muted,10);
  hits.push({x:0,y,w:LEFT,h:42,z:1,node:focusId,tip:n.name+"\n"+j.role+" · "+j.ctaLabel+
    (j.note?"\n"+j.note:"")+"\n"+laneText(n)});
  for(const c of j.path_ctas)row.set(c,cy);
  for(const type of ["compute","loader"]){
   const compute=type==="compute",yy=compute?cy:ly,h=compute?height:11;
   let labeled=false;
   for(const rep of j.reps){
    const a=compute?rep.cs:rep.ls,b=compute?rep.ce:rep.le;
    const desc=n.name+(n.source==="cupti"?"":" · CTA "+rep.cta);
    if(a==null||b==null){
     if(compute&&rep.cs==null&&rep.ls==null){
      const msg=n.source==="cupti"?"CUPTI interval only":"No warp marks";
      bar(rep.s,rep.e,yy,h,T.res,msg,desc+" · "+msg);
     }
     continue;
    }
    if(!labeled){text(type,LEFT-55,yy+h/2+3,53,T.muted,10);labeled=true;}
    const spans=rep.ph[type]||[];
    if(!spans.length)bar(a,b,yy,h,n.color,type,desc+" · "+type);
    for(const [phase,start,end] of spans){
     const col=phCol(phase);
     const note=partialPM(rep,type,phase);
     bar(start,end,yy,h,col,phase,desc+" · "+type+" · "+phase+note,dark(col)?"#fff":"#111",rep.cta);
    }
   }
  }
 });
 let prev=null;
 D.path.forEach((s,k)=>{
  const y=row.get(s.c);
  if(s.n!==focusId||y==null){prev=null;return;}
  const x=X(s.s),end=X(s.e);
  const mid=y+height/2;
  if(prev&&x>=LEFT&&x<=right){
   ctx.strokeStyle=RED;ctx.lineWidth=1.6;ctx.beginPath();ctx.moveTo(prev.x,prev.y);
   ctx.lineTo(x,prev.y);ctx.lineTo(x,mid);ctx.stroke();
  }
  prev={x:end,y:mid};
  if(s.wp>0)bar(s.s-s.wp,s.s,y,height,P.producer,"waiting","Producer still working");
  const a=lo(s.s),w=hi(s.e)-a;
  if(w<=0)return;
  const work=s.k==="work",detail=s.phase_label||(work?"work":WNAME[s.k]||s.k);
  if(!work)bar(s.s,s.e,y,height,P[s.k]||T.res,null,null);
  ctx.strokeStyle=RED;ctx.lineWidth=k===selSeg?2.5:1.6;
  if(n.opaque)ctx.setLineDash([3,2]);
  ctx.strokeRect(a,y,w,height);ctx.setLineDash([]);
  // Keep phase colors and labels visible beneath long critical segments.
  const label=f2(s.e-s.s);
  ctx.font=fnt(11,true);
  const bw=ctx.measureText(label).width+8;
  if(w>=bw){
   const width=w<bw+34?w:bw,left=a+w-width;
   ctx.fillStyle=RED;ctx.fillRect(left,y,width,height);
   text(label,left+(width-bw)/2+4,mid+4,width,"#fff",11,true);
  }
  hits.push({x:a,y,w,h:height,z:4,node:focusId,seg:k,tip:(n.source==="cupti"?"CUPTI interval":"CTA "+s.c)+" · "+detail+" · "+label+" µs\n"+
    axisTime(s.s)+" .. "+axisTime(s.e)+" µs from first CTA"});

 });
}
function draw(){
 const W=width();pxu=(W-LEFT-RPAD)/(t1-t0);const vis=(a,b)=>b>=t0&&a<=t1;
 const clipL=x=>Math.max(x,LEFT),clipR=x=>Math.min(x,W-RPAD);
 const one=focusId>=0,focus=D.nodes[focusId];
 const visN=[];if(one)visN.push(focusId);else D.nodes.forEach((n,i)=>{if(n.jobs.length&&vis(n.s,n.e))visN.push(i);});
 const hier=!one&&visN.length>0&&visN.length<=12;
 const PK=one?null:launchRows(visN,TRACKS,hier);
 // ---- layout: groups top to bottom
 let y=2;const L={},WH=22;
 const foldKey=r=>"w:"+PK.rows[r].launch;
 const firstJob=r=>r===0||PK.rows[r].launch!==PK.rows[r-1].launch;
 L.launches=y;y+=one?(COLL.rank?29:56):hier?29:GH;const rowY=[],lanesTop=y;
 if(one){if(!COLL.rank&&!COLL.worker)for(const j of focus.jobs){rowY.push(y);y+=43;}}
 else if(!COLL.launches){y+=2;for(let r=0;r<PK.n;r++){if(hier&&firstJob(r))y+=WH;rowY.push(y);if(!hier||!COLL[foldKey(r)])y+=NAMEH+JOBH+ROWGAP;}if(!PK.n)y+=18;}
 const lanesBottom=y;
 const cn=D.counters,rc=D.rank_counters;
 const sh=l=>FLAT.has(l)?FLATH:(l==="dram_read_pct"?36:STRIPH);
 if(cn){L.counters=y;y+=GH;if(!COLL.counters){L.sy0=y+3;y=L.sy0+cn.labels.reduce((a,l)=>a+sh(l)+(FLAT.has(l)?2:STRIPGAP),0)+2;}}
 const stripsBottom=y;
 const ranks=rc?Object.keys(rc).sort((a,b)=>a-b):[],GL=D.rank_labels;
 if(ranks.length){L.gpus=y;y+=GH;L.gy0=y+3;y=L.gy0+(showGpus?ranks.length*(GL.length*17+8):ranks.length*11+4);}
 // warp rows: one block per CTA on the path (heading "<launch> CTA c" above it, "w<i> <role>" left of each row),
 // blocks packed into bands by time like the launches: blocks that do not overlap (labels included) share a band
 const warpLabel=(w,r)=>"w"+r[0]+" "+r[1]+(w.iterations[r[0]]==null?"":" · "+w.iterations[r[0]]+"×");
 const WG=[],bandEnd=[],bandRows=[];
 const warpRows=one?D.warps.filter(w=>w.node===focusId):D.warps;
 if(warpRows.length){L.warps=y;y+=GH;}
 if(showWarps&&warpRows.length){ctx.font=fnt(8);warpRows.forEach((w,g)=>{let a=Infinity,b=-Infinity;
  for(const r of w.rows)for(const t of r.slice(2))if(t!=null){a=Math.min(a,t);b=Math.max(b,t);}
  if(!(b>a)||!vis(a,b))return;const xa=X(a),xb=X(b),n=D.nodes[w.node];
  const lw=Math.max(...w.rows.map(r=>ctx.measureText(warpLabel(w,r)).width))+6;
  ctx.font=fnt(9,1);const hw=ctx.measureText(n.name+" CTA "+w.cta).width+8;ctx.font=fnt(8);
  const s0=xa-lw,e0=Math.max(xb,xa+hw)+4;let k=bandEnd.findIndex(e=>e<=s0);
  if(k<0){k=bandEnd.length;bandEnd.push(-Infinity);bandRows.push(0);}
  bandEnd[k]=e0;bandRows[k]=Math.max(bandRows[k],w.rows.length);WG.push({g,band:k,xa,lw});});}
 const bandY=[];let wh=0;for(let k=0;k<bandRows.length;k++){bandY.push(wh);wh+=WHEAD+bandRows[k]*WROW+5;}
 const wy0=y+4;if(showWarps&&warpRows.length)y=wy0+wh+(WG.length?2:16);
 const H=y+10;
 sizeCanvas(cv,W,H);ctx.fillStyle=T.bg;ctx.fillRect(0,0,W,H);ctx.font=fnt(10);ctx.textBaseline="alphabetic";ctx.textAlign="left";hits=[];
 // grid
 ctx.strokeStyle=T.grid;ctx.lineWidth=1;
 for(const t of ticks(W)){const x=Math.round(X(t))+.5;ctx.beginPath();ctx.moveTo(x,0);ctx.lineTo(x,H);ctx.stroke();}
 // gutter
 ctx.fillStyle=T.rule;ctx.fillRect(LEFT-1,0,1,H);
 // ---- launches group
 if(one)drawLaunch(focus,W,rowY,L.launches,lanesTop,lanesBottom);
 else{
 if(hier)drawRank(visN,W,L.launches);
 else groupHead(L.launches,W,"launches","Launches · CTA jobs",visN.length+" of "+D.nodes.length+" in view · "+PK.n+" row"+(PK.n===1?"":"s")+
  " · thick: compute · thin: loader"+(PK.rows.some(g=>g.cta.endsWith(" *"))?" · * roles sampled":""),!COLL.launches);
 const rowpos={},rowof={},occ=rowY.map(()=>[]);
 if(!COLL.launches){
 // amber bands over the lanes and this GPU's strips
 ctx.fillStyle=T.amber;ctx.globalAlpha=T.amberA*.6;
 for(const [a,b] of D.gaps)if(vis(a,b)&&(b-a)*pxu>=3){const x=clipL(X(a)),w=Math.max(clipR(X(b))-x,.6);
  ctx.fillRect(x,lanesTop,w,lanesBottom-lanesTop);hits.push({x,y:lanesTop,w,h:lanesBottom-lanesTop,z:0,
  tip:"no recorded compute span "+f2(b-a)+" µs ["+axisTime(a)+", "+axisTime(b)+"]"});}
 ctx.globalAlpha=1;
 for(let r=0;r<PK.n;r++){const g=PK.rows[r],lane=D.lanes[g.lane];
  const top=rowY[r],sub=lane.device==null&&lane.stream==null?"":lane.label;
  const label=[sub,lane.pid==null?"":"PID "+lane.pid].filter(Boolean).join(" · ");
  if(hier){
   if(firstJob(r))drawWorker(g.launch,W,top-WH-3,WH-2,foldKey(r));
   if(COLL[foldKey(r)])continue;
  }
  ctx.fillStyle=T.rule;ctx.fillRect(LEFT,top-3,W-LEFT-RPAD,1);
  ctx.fillStyle=T.fg;ctx.font=fnt(11,1);ctx.fillText(fitText(g.role,LEFT-80),hier?32:12,top+12);
  ctx.fillStyle=T.muted;ctx.font=fnt(10);ctx.fillText(fitText(g.cta,LEFT-80),hier?32:12,top+25);
  if(label)ctx.fillText(label,12,top+37,LEFT-80);
  ctx.textAlign="right";ctx.font=fnt(9);
  if(g.compute)ctx.fillText("compute",LEFT-10,top+NAMEH+10);
  if(g.loader)ctx.fillText("loader",LEFT-10,top+NAMEH+THICK+7);
  ctx.textAlign="left";
  hits.push({x:0,y:top,w:LEFT,h:NAMEH+JOBH,z:1,tip:g.role+"\n"+g.cta+"\n"+(label||"GPU and stream not recorded")});}
 ctx.font=fnt(10);
 // narrow launches (no highlight active) go to 3-px buckets per row, each drawn in its dominant kind color
 const AGG=!chain&&!hl,BK=3,buckets=rowY.map(()=>new Map());
 for(const {i,j,r} of PK.items){if(hier&&COLL["w:"+i])continue;const n=D.nodes[i],y0=rowY[r]+NAMEH;const dim=isDim(i),A=dim?.22:1;
  ctx.globalAlpha=A;const compact=(j.e-j.s)*pxu<COMPACT;
  if(compact&&AGG&&selNode!==i){
   for(const c of j.path_ctas||[])if(rowpos[i+":"+c]==null){rowpos[i+":"+c]=y0;rowof[i+":"+c]=r;}
   for(const rp of j.reps){rowpos[i+":"+rp.cta]=y0;rowof[i+":"+rp.cta]=r;}
   if(!vis(j.s,j.e))continue;const xa=clipL(X(j.s)),xb=Math.max(clipR(X(j.e)),xa+.6),M=buckets[r];
   for(let b=Math.floor((xa-LEFT)/BK);b<=Math.floor((xb-LEFT-1e-9)/BK);b++){const ov=Math.min(xb,LEFT+(b+1)*BK)-Math.max(xa,LEFT+b*BK);
    if(ov<=0)continue;let m=M.get(b);if(!m){m={};M.set(b,m);}m[n.color]=(m[n.color]||0)+ov;}
   hits.push({x:xa-1,y:y0,w:xb-xa+2,h:THICK+THIN,z:1,node:i,tip:nodeTip(n)+jobTip(n,j)});continue;}
  const y=y0;for(const c of j.path_ctas||[])if(rowpos[i+":"+c]==null){rowpos[i+":"+c]=y;rowof[i+":"+c]=r;}
   if(compact){for(const rp of j.reps){rowpos[i+":"+rp.cta]=y;rowof[i+":"+rp.cta]=r;}
    if(!vis(j.s,j.e))continue;const xa=clipL(X(j.s)),xb=clipR(X(j.e));ctx.fillStyle=n.color;ctx.globalAlpha=A*.9;
    ctx.fillRect(xa,y,Math.max(xb-xa,.8),THICK+THIN+1);ctx.globalAlpha=A;
    hits.push({x:xa-1,y,w:Math.max(xb-xa,1)+2,h:THICK+THIN,z:1,node:i,tip:nodeTip(n)+jobTip(n,j)});}else if(vis(j.s,j.e)){
    if(j.w!=null&&j.w>j.s){ctx.fillStyle=T.wait;ctx.fillRect(clipL(X(j.s)),y,Math.max(clipR(X(j.w))-clipL(X(j.s)),0),THICK);}
    ctx.fillStyle=n.color;ctx.globalAlpha=A*.3;const xa=clipL(X(j.w??j.s));
    ctx.fillRect(xa,y,Math.max(clipR(X(j.e))-xa,.5),THICK+THIN+1);ctx.globalAlpha=A;
    hits.push({x:xa,y,w:Math.max(X(j.e)-xa,2),h:THICK+THIN,z:1,node:i,tip:n.source==="cupti"?nodeTip(n):laneText(n)+"\n"+n.name+" ("+n.kind+")"+
     jobTip(n,j)+"\nfirst start "+axisTime(j.s)+", first released "+
     axisTime(j.w)+", last end "+axisTime(j.e)+" µs\ngrid "+JSON.stringify(n.grid)+", "+n.nt+
     (n.opaque?"\nOPAQUE: no named phases":"")+(n.flag?"\nPERTURBED: stamped duration moved over the threshold":"")+"\nclick: details"});}
   if(!compact)for(const rp of j.reps){rowpos[i+":"+rp.cta]=y;rowof[i+":"+rp.cta]=r;if(!vis(rp.s,rp.e))continue;
    if(rp.w!=null&&rp.w>rp.s){ctx.fillStyle=T.res;ctx.fillRect(clipL(X(rp.s)),y,Math.max(clipR(X(rp.w))-clipL(X(rp.s)),0),THICK);}
    const named=a=>a&&a.some(q=>!["waited","main","end"].includes(q[0]))?a:null;  // opaque lanes keep the kind color
    const cph=named(rp.ph&&rp.ph.compute),lph=named(rp.ph&&rp.ph.loader);
    if(cph&&cph.length){for(const [p,a,b] of cph){if(!vis(a,b)||p==="waited")continue;const xa=clipL(X(a)),xb=clipR(X(b));
      if(xb<=xa)continue;const col=phCol(p);ctx.fillStyle=col;ctx.fillRect(xa,y,Math.max(xb-xa,.5),THICK);
      ctx.font=fnt(8);const tx=fitText(p,xb-xa-3);if(tx){ctx.fillStyle=dark(col)?"#fff":"#111";
       ctx.fillText(tx,xa+1.5,y+THICK-3);}ctx.font=fnt(10);
      hits.push({x:xa,y,w:Math.max(xb-xa,1),h:THICK,z:2.5,node:i,phaseCTA:rp.cta,tip:n.name+" CTA "+rp.cta+" compute warps ("+
       rp.croles.join(", ")+")\nphase "+p+": "+f2(b-a)+" µs ["+axisTime(a)+", "+axisTime(b)+"] (median over the lane's warps; "+
       "from the previous mark to its own)"+partialPM(rp,"compute",p)});}}
    else{const cs=rp.cs!=null?rp.cs:(rp.w!=null?rp.w:rp.s),ce=rp.ce!=null?rp.ce:rp.e;
     const sp=(rp.m!=null&&rp.m>=cs&&rp.m<=ce)?rp.m:ce;ctx.fillStyle=n.color;
     if(sp>cs)ctx.fillRect(clipL(X(cs)),y,Math.max(clipR(X(sp))-clipL(X(cs)),.5),THICK);
     if(ce>sp){ctx.globalAlpha=A*.6;ctx.fillRect(clipL(X(sp)),y,Math.max(clipR(X(ce))-clipL(X(sp)),.5),THICK);
      ctx.globalAlpha=A;}}
    if(lph&&lph.length){for(const [p,a,b] of lph){if(!vis(a,b)||p==="waited")continue;const xa=clipL(X(a)),xb=clipR(X(b));
      if(xb<=xa)continue;ctx.fillStyle=phCol(p);ctx.fillRect(xa,y+THICK+1.5,Math.max(xb-xa,.5),THIN);}
     hits.push({x:X(rp.ls),y:y+THICK,w:Math.max(X(rp.le)-X(rp.ls),2),h:THIN+1,z:2,tip:"loader warps ("+rp.lroles.join(", ")+
      ") of "+n.name+" CTA "+rp.cta+"\n"+lph.map(([p,a,b])=>p+" "+f2(b-a)+" µs"+partialPM(rp,"loader",p)).join(", ")});}
    else if(rp.ls!=null){ctx.fillStyle=T.loader;ctx.fillRect(clipL(X(rp.ls)),y+THICK+1.5,Math.max(clipR(X(rp.le))-clipL(X(rp.ls)),.5),THIN);
     hits.push({x:X(rp.ls),y:y+THICK,w:Math.max(X(rp.le)-X(rp.ls),2),h:THIN+1,z:2,tip:"loader warps ("+
      rp.lroles.join(", ")+") of "+n.name+" CTA "+rp.cta+": "+axisTime(rp.ls)+" .. "+axisTime(rp.le)+" µs"});}
    if(n.flag){ctx.strokeStyle=T.perturb;ctx.lineWidth=1.5;ctx.strokeRect(X(rp.s),y-.5,Math.max(X(rp.e)-X(rp.s),1),THICK+1);}
    hits.push({x:X(rp.s),y,w:Math.max(X(rp.e)-X(rp.s),2),h:THICK,z:2,node:i,tip:laneText(n)+"\n"+j.role+" · "+(rp.cta<0?n.name+": CUPTI interval "+
     axisTime(rp.s)+" .. "+axisTime(rp.e)+" µs ("+n.nt+"; no CTA records)\nclick: details":n.name+" CTA "+rp.cta+" (SM "+(rp.sm??"—")+")\n"+
     "start "+axisTime(rp.s)+", released "+axisTime(rp.w)+", main "+axisTime(rp.m)+", end "+axisTime(rp.e)+" µs\n"+(rp.w==null?"release not recorded":"wait "+f2(rp.w-rp.s)+
     " µs, work "+f2(rp.e-rp.w)+" µs")+(rp.ce!=null?"\ncompute lane "+axisTime(rp.cs)+" .. "+axisTime(rp.ce)+" ("+
     rp.croles.join(", ")+")":"")+(cph?"\nphases: "+cph.map(([p,a,b])=>p+" "+f2(b-a)).join(", ")+" µs":"")+"\nclick: details")});}
  const hy=y0-1,hh=JOBH-JGAP+2,hx=X(j.s)-1,hw=Math.max(X(j.e)-X(j.s),2)+2;ctx.globalAlpha=1;
  if(hl&&hl.set.has(i)){ctx.strokeStyle=T.sel;ctx.lineWidth=2;ctx.strokeRect(hx,hy,hw,hh);}
  if(selNode===i){ctx.strokeStyle=T.outline;ctx.lineWidth=1.5;ctx.setLineDash([]);ctx.strokeRect(hx-1,hy-1,hw+2,hh+2);}
  ctx.globalAlpha=1;}
 ctx.globalAlpha=1;
 buckets.forEach((M,r)=>{const y=rowY[r]+NAMEH;for(const [b,m] of M){let best=null,bv=0,cov=0;
  for(const c in m){cov+=m[c];if(m[c]>bv){bv=m[c];best=c;}}ctx.fillStyle=best;ctx.globalAlpha=Math.min(1,.3+.7*cov/BK);
  ctx.fillRect(LEFT+b*BK,y,BK,THICK+THIN+1);}ctx.globalAlpha=1;});
 // critical path
 let prev=null;const rh=THICK,plabels=[];
 D.path.forEach((s,k)=>{const y=rowpos[s.n+":"+s.c];if(y==null){prev=null;return;}const x0=X(s.s),x1=X(s.e),d=s.e-s.s;
  const n=D.nodes[s.n]||{name:"?"};const inChain=chain?chain.segs.has(k):true;ctx.globalAlpha=inChain?(hl&&!hl.set.has(s.n)?.3:1):.2;
  const yc=y+rh/2,cmp=(n.e-n.s)*pxu<COMPACT;
  if(vis(s.s-(s.wp||0),s.e)){
   if(s.wp>0){const xa=clipL(X(s.s-s.wp)),xb=clipR(X(s.s));if(xb-xa>=3&&!cmp){ctx.fillStyle=P.producer;ctx.fillRect(xa,y-1,xb-xa,rh+1.5);}
    hits.push({x:xa,y:y-1,w:Math.max(xb-xa,1),h:rh+2,z:3,seg:k,tip:"producer still working: "+n.name+" CTA "+s.c+
     " resident, waited "+f2(s.wp)+" µs while "+(s.p>=0?D.nodes[s.p].name:"its producer")+" worked (overlapped)"});}
   const xa=clipL(x0),xb=clipR(x1);
   if(s.k==="work"&&xb-xa<12){ctx.fillStyle=RED;if(n.opaque&&xb-xa>=6){for(let q=xa;q<xb;q+=4)ctx.fillRect(q,y-1.5,Math.min(2.5,xb-q),2);}
    else ctx.fillRect(xa,y-1.5,Math.max(xb-xa,.6),2);}
   else if(s.k==="work"){ctx.strokeStyle=RED;ctx.lineWidth=k===selSeg?2.5:1.4;if(n.opaque)ctx.setLineDash([3,1.5]);
    ctx.strokeRect(xa,y-1,Math.max(xb-xa,.6),rh+1.5);ctx.setLineDash([]);}
   else if(xb-xa>=2){ctx.fillStyle=P[s.k]||"#ccc";ctx.fillRect(xa,y-1,xb-xa,rh+1.5);if(xb-xa>=3){ctx.strokeStyle=RED;
    ctx.lineWidth=k===selSeg?2:.7;ctx.strokeRect(xa,y-1,xb-xa,rh+1.5);}}
   if(xb-xa>=14)plabels.push({r:rowof[s.n+":"+s.c],xa,xb,d,k});
   const what=s.phase_label||{work:"work",handoff:"handoff (producer finished, consumer not yet released)",slot:"previous CTA end to release (includes resident time)",
    launch:"launch"}[s.k]||WNAME[s.k]||s.k;
   const ctaT=c=>c==null||c<0?" (CUPTI interval)":" CTA "+c;
   hits.push({x:xa,y:y-1,w:Math.max(xb-xa,3),h:rh+2,z:4,seg:k,tip:"path segment "+k+": "+what+"\n"+n.name+ctaT(s.c)+
    ": "+f2(d)+" µs ["+axisTime(s.s)+", "+axisTime(s.e)+"]"+(s.p>=0&&s.p!==s.n?"\nproducer "+D.nodes[s.p].name+ctaT(s.pc):"")+
    (n.opaque?"\nopaque (dashed): "+(n.source==="cupti"?"CUPTI only, waits inside count as work":"no named phases"):"")+
    (s.wp?"\nalso waited "+f2(s.wp)+" µs while the producer worked":"")+(n.flag?"\nPERTURBED kernel: read with care":
    "")+"\nclick: highlight its producer chain"});}
  if(prev&&pxu>=.8){ctx.strokeStyle=RED;ctx.lineWidth=.8;ctx.beginPath();ctx.moveTo(prev[0],prev[1]);ctx.lineTo(x0,yc);ctx.stroke();}
  prev=[x1,yc];ctx.globalAlpha=1;});
 // labels: path µs first (red, centered over the segment), then launch names in the space left; never overlapping
 ctx.font=fnt(9,1);ctx.textAlign="left";
 plabels.sort((a,b)=>(b.xb-b.xa)-(a.xb-a.xa));
 for(const Lb of plabels){if(Lb.r==null)continue;const t=Lb.d.toFixed(Lb.d<10?2:1),tw=ctx.measureText(t).width;
  if(tw+2>Lb.xb-Lb.xa)continue;const x=(Lb.xa+Lb.xb)/2-tw/2;const o=occ[Lb.r];if(room(o,x-1,x+tw+1)<tw+2)continue;
  ctx.globalAlpha=chain&&!chain.segs.has(Lb.k)?.25:1;ctx.fillStyle=RED;ctx.fillText(t,x,rowY[Lb.r]+NAMEH-3);o.push([x-2,x+tw+2]);}
 ctx.globalAlpha=1;ctx.font=fnt(10);
 for(const {i,j,r} of PK.items.sort((a,b)=>(b.e-b.s)-(a.e-a.s))){if(hier&&COLL["w:"+i])continue;const n=D.nodes[i];
  const full=n.name+"  ["+(n.source==="cupti"?n.nt:j.n+" CTAs")+"]";
  const [xa,w0]=spot(occ[r],clipL(X(j.s))+1,clipR(X(j.e)),ctx.measureText(full).width+3);const w=w0-3;if(w<14)continue;
  ctx.fillStyle=n.flag?T.perturb:(isDim(i)?T.dimText:T.fg);
  const t=ctx.measureText(full).width<=w?full:fitText(n.name,w);if(!t)continue;
  ctx.fillText(t,xa,rowY[r]+NAMEH-3);occ[r].push([xa,xa+ctx.measureText(t).width+3]);
  hits.push({x:xa,y:rowY[r],w:ctx.measureText(t).width,h:NAMEH-1,z:1,node:i,tip:n.name+" ("+n.kind+"), "+n.nt+
   n.jobs.map(j=>jobTip(n,j)).join("")});}
 }
 }
 // ---- counter strips of this GPU, right under the lanes
 function counterGaps(c,label,y,h,name){
  for(const [a,b] of c.evidence?.unmeasured_us?.[label]||[]){
   const x=clipL(X(a)),w=clipR(X(b))-x;if(w<=0)continue;
   ctx.fillStyle=P.unmeasured;ctx.fillRect(x,y,w,h);
   hits.push({x,y,w,h,z:1,tip:name+" · unmeasured ["+axisTime(a)+", "+axisTime(b)+"] µs"});
  }
 }
 function strip(c,li,y,h,col,name,small,label=c.labels[li]){ctx.fillStyle=T.strip;ctx.fillRect(LEFT,y,W-LEFT-RPAD,h);
  ctx.strokeStyle=T.stripMid;ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(LEFT,Math.round(y+h/2)+.5);ctx.lineTo(W-RPAD,Math.round(y+h/2)+.5);ctx.stroke();
  counterGaps(c,label,y,h,name);
  ctx.fillStyle=col;
  if(li>=0)for(const s of c.samples){if(s[1]<t0||s[0]>t1)continue;const v=s[2+li];if(v==null)continue;const a=clipL(X(s[0])),b=clipR(X(s[1]));
   if(b<=a)continue;const hh=Math.max(0,Math.min(100,v))/100*h;ctx.fillRect(a,y+h-hh,Math.max(b-a,.5),hh);
   hits.push({x:a,y,w:Math.max(b-a,1),h,z:1,tip:()=>name+" "+(+v).toFixed(1)+"% ["+axisTime(s[0])+", "+axisTime(s[1])+
    "] µs\n"+c.labels.map((l,q)=>slab(l)+" "+(s[2+q]==null?"-":(+s[2+q]).toFixed(1))+"%").join(", ")});}
  ctx.strokeStyle=T.stripBox;ctx.strokeRect(LEFT+.5,y+.5,W-LEFT-RPAD-1,h-1);
  ctx.fillStyle=T.fg;ctx.font=fnt(small?9:10);ctx.textBaseline="middle";
  ctx.fillText(fitText(name,LEFT-40),14,y+h/2);ctx.fillStyle=T.faint;ctx.font=fnt(8);ctx.textAlign="right";
  if(h>=20)ctx.fillText("100",LEFT-4,y+5);if(h>=30)ctx.fillText("50",LEFT-4,y+h/2);ctx.fillText("0",LEFT-4,y+h-3);
  ctx.textAlign="left";ctx.textBaseline="alphabetic";ctx.font=fnt(10);}
 if(cn){groupHead(L.counters,W,"counters","GPU counters",cn.labels.length+" strips · % of peak"+(cn.interval_ns?" · one sample per "+
   f2(cn.interval_ns/1000)+" µs":""),!COLL.counters);
  if(!COLL.counters){let yy=L.sy0;
   ctx.fillStyle=T.amber;ctx.globalAlpha=T.amberA*.6;
   for(const [a,b] of D.gaps)if(vis(a,b)&&(b-a)*pxu>=3){const x=clipL(X(a)),w=Math.max(clipR(X(b))-x,.6);ctx.fillRect(x,L.sy0,w,stripsBottom-L.sy0);}
   ctx.globalAlpha=1;
   cn.labels.forEach((l,i)=>{const h=sh(l);strip(cn,i,yy,h,scol(l,i),slab(l)+" %"+(FLAT.has(l)?" (<1% measured)":""),FLAT.has(l));
    yy+=h+(FLAT.has(l)?2:STRIPGAP);});}}
 // ---- every GPU's strips: collapsed = one DRAM-read heat row per GPU; expanded = DRAM read, SM, tensor per GPU
 if(ranks.length){groupHead(L.gpus,W,"gpus","Every GPU on this axis",ranks.length+" GPUs"+(showGpus?" · DRAM read, SM active, tensor":
   " · DRAM read, darker = higher"),showGpus);
  let gy=L.gy0;
  for(const r of ranks){const c=rc[r],me=r===D.rank;
   if(!showGpus){const li=c.labels.indexOf("dram_read_pct");ctx.fillStyle=T.strip;ctx.fillRect(LEFT,gy,W-LEFT-RPAD,10);
    counterGaps(c,"dram_read_pct",gy,10,"rank "+r+" DRAM read");
    if(li>=0)for(const s of c.samples){if(s[1]<t0||s[0]>t1)continue;const v=s[2+li];if(v==null)continue;
     const a=clipL(X(s[0])),b=clipR(X(s[1]));if(b<=a)continue;ctx.fillStyle=(theme==="dark"?"rgba(88,166,255,":"rgba(47,109,181,")+(.05+.95*Math.max(0,Math.min(100,v))/100)+")";
     ctx.fillRect(a,gy,Math.max(b-a,.5),10);hits.push({x:a,y:gy,w:Math.max(b-a,1),h:10,z:1,tip:"rank "+r+" DRAM read "+(+v).toFixed(1)+
      "% ["+axisTime(s[0])+", "+axisTime(s[1])+"] µs"});}
    ctx.fillStyle=me?T.fg:T.muted;ctx.font=fnt(9,me);ctx.textBaseline="middle";
    ctx.fillText("rank "+r+(me?" (this map)":""),14,gy+5);ctx.textBaseline="alphabetic";ctx.font=fnt(10);gy+=11;}
   else{GL.forEach((l,k)=>{const li=c.labels.indexOf(l);strip(c,li,gy,14,scol(l,k),"rank "+r+(me?"*":"")+" "+slab(l),true,l);gy+=17;});gy+=8;}}}
 // ---- warp rows of the path CTAs
 if(warpRows.length){groupHead(L.warps,W,"warps","Warp rows",warpRows.length+" CTAs on the critical path · one row per warp, "+
   "color = phase (named by the mark that ends it)",showWarps);
  if(showWarps&&!WG.length){ctx.fillStyle=T.faint;ctx.font=fnt(10);ctx.fillText("no warp block in this view",LEFT+8,wy0+10);}
  for(let k=0;k<bandY.length;k++){ctx.fillStyle=T.grid;ctx.fillRect(LEFT,wy0+bandY[k],W-LEFT-RPAD,1);}
  for(const B of WG){const w=warpRows[B.g],n=D.nodes[w.node],gy=wy0+bandY[B.band];ctx.textBaseline="middle";
   ctx.fillStyle=isDim(w.node)?T.dimText:T.fg;ctx.font=fnt(9,1);ctx.fillText(n.name+" CTA "+w.cta,Math.max(B.xa,LEFT),gy+WHEAD/2+1);
   w.rows.forEach((r,i)=>{const y=gy+WHEAD+i*WROW;const ts=r.slice(2);
    ctx.fillStyle=T.muted;ctx.font=fnt(8);ctx.textAlign="right";
    if(B.xa-B.lw>=LEFT-2)ctx.fillText(warpLabel(w,r),B.xa-3,y+WROW/2);ctx.textAlign="left";
    const pass=ts.map((t,k)=>[k,t]).filter(a=>a[1]!=null).sort((a,b)=>a[1]-b[1]);
    for(let q=0;q+1<pass.length;q++){const [k,t]=pass[q],[k2,t2]=pass[q+1];if(t2<=t||!vis(t,t2))continue;
     const nm=w.phases[k2]||String(k2),xa=clipL(X(t)),xb=clipR(X(t2));ctx.fillStyle=phCol(nm);
     ctx.fillRect(xa,y,Math.max(xb-xa,.4),WROW-1);
     hits.push({x:xa,y,w:xb-xa,h:WROW,z:3,node:w.node,tip:n.name+" CTA "+w.cta+" warp "+r[0]+" ("+r[1]+")\n"+
       nm+" · "+Math.round((t2-t)*1000)+" ns · ["+axisTime(t)+", "+axisTime(t2)+"] µs"});
     ctx.font=fnt(7);const tx=fitText(nm,xb-xa-2);if(tx){ctx.fillStyle=dark(phCol(nm))?"#fff":"#111";
      ctx.fillText(tx,xa+1,y+WROW/2);}}
    if(pass.length&&vis(pass[0][1],pass[pass.length-1][1]))hits.push({x:X(pass[0][1]),y,w:Math.max(X(pass[pass.length-1][1])-
     X(pass[0][1]),2),h:WROW,z:2,node:w.node,tip:n.name+" CTA "+w.cta+" warp "+r[0]+" ("+r[1]+")\n"+pass.map(([k,t])=>
     (w.phases[k]||k)+" "+f2(t)).join(", ")});});
   ctx.textBaseline="alphabetic";ctx.font=fnt(10);}
  if(!showWarps){}}
 // ---- range selection
 if(rangeSel){const a=X(rangeSel[0]),b=X(rangeSel[1]);ctx.fillStyle=T.selFill;ctx.fillRect(Math.max(a,LEFT),0,Math.max(0,Math.min(b,W-RPAD)-Math.max(a,LEFT)),H);
  ctx.strokeStyle=T.sel;ctx.lineWidth=1;for(const x of [a,b])if(x>=LEFT&&x<=W-RPAD){ctx.beginPath();ctx.moveTo(Math.round(x)+.5,0);ctx.lineTo(Math.round(x)+.5,H);ctx.stroke();}}
 $("win").textContent="view "+axisTime(t0)+" .. "+axisTime(t1)+" µs ("+f2(t1-t0)+" µs)";
 document.body.setAttribute("data-h",String(Math.ceil($("content").getBoundingClientRect().bottom+window.scrollY)));  // PNG export height
}
function partialPM(rp,lane,p){
 const counts=rp.pm_support?.[lane]?.[p];
 if(counts&&counts[0]<counts[1])return " · full device sample (any metric) in "+counts.join("/")+" warp intervals";
 const absent=rp.missing_metrics?.[lane]?.[p];
 return Array.isArray(absent)?" · at least one warp lacks a full PM sample: "+absent.map(slab).join(", "):"";
}
// Same text as the summary, with its map-time overlap ranges (start–end µs) moved to the axis in use.
const flowLine=line=>esc(line).replace(/(-?[\d.]+(?:e-?\d+)?)–(-?[\d.]+(?:e-?\d+)?) µs/g,(_,a,b)=>axisTime(+a)+"–"+axisTime(+b)+" µs");
function jobTip(n,j){return n.source==="cupti"?"":"\njob "+j.job+": CTAs "+j.ctas+" ("+j.n+")";}
function nodeTip(n){if(n.s==null)return n.name+" · launch timing unavailable";return laneText(n)+"\n"+n.name+" ("+n.kind+")\n"+f2(n.e-n.s)+" µs ["+axisTime(n.s)+", "+axisTime(n.e)+"], "+n.nt+
 (n.source==="cupti"?"\nOPAQUE: CUPTI interval only":n.opaque?"\nOPAQUE: no named phases":"")+(n.flag?"\nPERTURBED":"")+"\nclick: details";}
// ---------------------------------------------------------------- time axis (sticky) and overview strip
let cursorX=null;
function drawAxis(){const W=width(),c=$("axis"),g=sizeCanvas(c,W,AXH);g.fillStyle=T.bg;g.fillRect(0,0,W,AXH);
 g.fillStyle=T.rule;g.fillRect(0,AXH-1,W,1);g.fillRect(LEFT-1,0,1,AXH);
 g.font=fnt(10);g.fillStyle=T.muted;g.textBaseline="middle";g.fillText(focusId<0?"time (µs)":"µs from launch · first recorded CTA",14,AXH/2);
 g.save();g.beginPath();g.rect(LEFT,0,W-LEFT-RPAD,AXH);g.clip();
 if(rangeSel){const a=X(rangeSel[0]),b=X(rangeSel[1]);g.fillStyle=T.selFill;g.fillRect(a,0,b-a,AXH);g.fillStyle=T.sel;g.fillRect(a,0,1,AXH);g.fillRect(b,0,1,AXH);}
 for(const t of ticks(W)){const x=Math.round(X(t))+.5;g.strokeStyle=T.rule;g.beginPath();g.moveTo(x,AXH-6);g.lineTo(x,AXH);g.stroke();
  const v=t+axisShift();g.fillStyle=T.muted;g.fillText(String(Math.abs(v)<1e-9?0:+v.toPrecision(6)),x+3,AXH/2-1);}
 const box=(x,txt,col)=>{g.font=fnt(10,1);const tw=g.measureText(txt).width+10;let bx=Math.min(Math.max(x-tw/2,LEFT),W-RPAD-tw);
  g.fillStyle=col;g.fillRect(bx,2,tw,AXH-5);g.fillStyle="#fff";g.fillText(txt,bx+5,AXH/2-1);g.font=fnt(10);};
 if(rangeSel){const a=X(rangeSel[0]),b=X(rangeSel[1]);box((a+b)/2,"Δ "+fu(rangeSel[1]-rangeSel[0])+" µs",T.sel);}
 if(cursorX!=null&&cursorX>=LEFT){g.fillStyle=T.sel;g.fillRect(Math.round(cursorX),0,1,AXH);if(!drag)box(cursorX,fu(tAt(cursorX)+axisShift())+" µs",theme==="dark"?"#30363d":"#57606a");}
 g.restore();}
let miniCache=null;const tmin=()=>-D.span*.01,tmax=()=>D.span*1.01;
function miniX(W){const a=tmin(),b=tmax();return t=>LEFT+(t-a)/(b-a)*(W-LEFT-RPAD);}
function drawMini(){const W=width(),c=$("mini"),g=sizeCanvas(c,W,MINH);
 if(!miniCache||miniCache.W!==W||miniCache.th!==theme||miniCache.tr!==TRACKS){const oc=document.createElement("canvas");oc.width=W*dpr;oc.height=MINH*dpr;
  const o=oc.getContext("2d");o.scale(dpr,dpr);o.fillStyle=T.bg;o.fillRect(0,0,W,MINH);o.fillStyle=T.strip;o.fillRect(LEFT,3,W-LEFT-RPAD,MINH-6);
  const mx=miniX(W);o.font=fnt(10,1);o.fillStyle=T.muted;o.textBaseline="middle";o.fillText("overview",14,MINH/2-6);
  o.font=fnt(9);o.fillStyle=T.faint;o.fillText("whole step "+fu(D.span)+" µs",14,MINH/2+7);
  o.fillStyle=T.amber;o.globalAlpha=.35;for(const [a,b] of D.gaps)o.fillRect(mx(a),3,Math.max(mx(b)-mx(a),.5),MINH-6);o.globalAlpha=1;
  const C=SEGC();for(const s of D.path){if(s.e<=s.s)continue;const n=D.nodes[s.n];o.fillStyle=s.k==="work"?(n?n.color:"#999"):C[s.k];
   o.fillRect(mx(s.s),5,Math.max(mx(s.e)-mx(s.s),.5),7);}
  const ids=[];D.nodes.forEach((n,i)=>{if(n.jobs.length)ids.push(i);});const pk=pack(ids,5);
  for(const i of ids){const n=D.nodes[i];o.fillStyle=n.color;o.fillRect(mx(n.s),14+pk.rowOf[i]*4,Math.max(mx(n.e)-mx(n.s),.5),3);}
  const cn=D.counters;if(cn){const li=cn.labels.indexOf("dram_read_pct");if(li>=0){o.fillStyle=theme==="dark"?"#58a6ff":"#2f6db5";o.globalAlpha=.8;
   for(const s of cn.samples){const v=s[2+li];if(v==null)continue;const hh=Math.max(0,Math.min(100,v))/100*10;o.fillRect(mx(s[0]),MINH-3-hh,Math.max(mx(s[1])-mx(s[0]),.5),hh);}
   o.globalAlpha=1;}}
  miniCache={W,th:theme,tr:TRACKS,c:oc};}
 g.drawImage(miniCache.c,0,0,W,MINH);const mx=miniX(W);
 const a=Math.max(LEFT,mx(t0)),b=Math.min(W-RPAD,mx(t1));g.fillStyle=T.shade;g.fillRect(LEFT,3,Math.max(0,a-LEFT),MINH-6);
 g.fillRect(b,3,Math.max(0,W-RPAD-b),MINH-6);g.strokeStyle=T.sel;g.lineWidth=1.5;g.strokeRect(a,2.5,Math.max(b-a,2),MINH-5);
 if(rangeSel){g.fillStyle=T.sel;g.globalAlpha=.5;g.fillRect(mx(rangeSel[0]),MINH-4,Math.max(mx(rangeSel[1])-mx(rangeSel[0]),1),3);g.globalAlpha=1;}
 g.fillStyle=T.rule;g.fillRect(LEFT-1,0,1,MINH);}
// ---------------------------------------------------------------- detail panel (ncu-like)
const sec=(t,r,body)=>"<div class='sec'><h5><span>"+t+"</span><span>"+(r||"")+"</span></h5>"+body+"</div>";
const met=(k,v,u)=>"<div class='m'><div class='k'>"+k+"</div><div class='v'>"+v+(u?" <span class='muted' style='font-weight:400;font-size:11px'>"+u+"</span>":"")+"</div></div>";
function barRows(rows,max,unit){max=max||Math.max(1e-9,...rows.map(r=>r[1]||0));return "<div class='bars'>"+rows.map(([l,v,col,tt])=>"<div class='r'"+
 (tt?" title='"+esc(tt)+"'":"")+"><span class='l'>"+l+"</span><span class='t'><i style='width:"+Math.max(0,Math.min(100,100*(v||0)/max)).toFixed(1)+
 "%;background:"+col+"'></i></span><span class='n'>"+(v==null?"-":fu(v))+(unit||"")+"</span></div>").join("")+"</div>";}
function hist(h,col,lab){if(!h)return "";const c=h.c,mx=Math.max(1,...c),W=380,H=54,bw=W/c.length;let s="<svg width='"+W+"' height='"+(H+14)+"' style='display:block'>";
 c.forEach((v,i)=>{const hh=v/mx*H;s+="<rect x='"+(i*bw+.5).toFixed(1)+"' y='"+(H-hh).toFixed(1)+"' width='"+Math.max(bw-1,1).toFixed(1)+"' height='"+
  hh.toFixed(1)+"' fill='"+col+"'><title>"+v+" CTAs</title></rect>";});
 s+="<line x1='0' x2='"+W+"' y1='"+H+"' y2='"+H+"' stroke='currentColor' opacity='.25'/><text x='0' y='"+(H+11)+"' font-size='10' fill='currentColor' opacity='.6'>"+
  fu(h.lo)+" µs</text><text x='"+W+"' y='"+(H+11)+"' font-size='10' text-anchor='end' fill='currentColor' opacity='.6'>"+fu(h.hi)+" µs</text>"+
  "<text x='"+W/2+"' y='"+(H+11)+"' font-size='10' text-anchor='middle' fill='currentColor' opacity='.6'>"+lab+"</text></svg>";return s;}
const nlink=i=>"<a class='lnk' data-node='"+i+"'>"+esc(D.nodes[i].name)+"</a>";
const signed=(v,d)=>Number.isFinite(v)?(v>0?"+":"")+v.toFixed(d):"—";
function hasStep(p){return !p?.step?.sample_issue&&Number.isFinite(p?.step?.unstamped_us)&&Number.isFinite(p.step.stamped_us);}
function flagLabels(p){
 const labels={own_delta_pct:"own time",delta_pct:"duration",occupancy_changed:"occupancy"};
 return p.flagged.map(k=>{
  const why=p.kernels?.[k]?.flag_reasons;
  return esc(k)+(why?.length?" ("+why.map(r=>esc(labels[r]??r)).join(", ")+")":" (flagged)");
 }).join("; ");
}
function sampleInfo(v){
 if(!v)return "";
 const info=[v.n?.join(" → "),v.sample_issue,v.own_sample_issue&&"own: "+v.own_sample_issue];
 return esc(info.filter(Boolean).join(" · "));
}
function kernelTiming(n){
 const matched=(n.timings||[]).map(line=>"<p><b>Kernel</b> · "+esc(line)+"</p>").join("");
 const resources=n.resources?"<p><b>Original → stamped</b> · "+esc(n.resources)+"</p>":"";
 return resources+matched+kernelMedians(n);
}
function kernelMedians(n){
 const ks=D.pert?.kernels||{};
 const key=n.timing_key;
 const v=key==null?null:ks[key],a=v?.unstamped_us,b=v?.stamped_us;
 if(n.timings&&a==null&&b==null)return "";
 if(!Number.isFinite(a)||!Number.isFinite(b))
  return "<p class='muted'>Kernel overhead · "+(!v?"No paired CUPTI timings":a==null?"Missing baseline":"Missing instrumented run")+"</p>";
 if(v.sample_issue)return "<p>Kernel medians · "+a.toFixed(3)+" → "+b.toFixed(3)+" µs · "+sampleInfo(v)+"</p>";
 const delta=v.delta_us??(b-a),pct=a>0?(v.delta_pct??100*delta/a):null;
 const hint="Median CUPTI duration · "+key+(v.n?" · samples "+v.n.join(" → "):"");
 return '<p title="'+esc(hint)+'"><b>'+(v.stamped===false?"Control":"Kernel overhead")+"</b> · "+
  a.toFixed(3)+" → "+b.toFixed(3)+" µs · "+signed(delta,3)+" µs ("+
  (pct==null?"zero baseline":signed(pct,2)+"%")+")</p>";
}
function commDetail(n){
 const r=n.comm_split;
 if(n.comm_excluded)return sec("Communication","whole path","<p class='warn'>Excluded from communication totals: "+esc(n.comm_excluded)+". Skew and transit are unknown.</p>");
 if(!r)return n.comm?"<p class='muted'>No measured communication split on this path.</p>":"";
 return sec("Communication","whole path · µs","<div class='grid'>"+
  met("input handoff",fu(r.handoff_in))+met("send",fu(r.send))+met("rank skew",fu(r.skew))+
  met("transit + poll",fu(r.transit))+met("after receive",fu(r.after))+"</div>");
}
// waits of a work segment that were summed over a loop: [phase, us, passes, on]
function innerWait(s){return (s.inner||[]).reduce((t,x)=>t+x[1],0);}
function panel(i,k){const n=D.nodes[i];if(!n)return;const C=SEGC();
 const segs=[];D.path.forEach((s,j)=>{if(s.n===i)segs.push(j);});
 const sp=Object.fromEntries(pathKinds.map(k=>[k,0]));let wp=0;const prods=new Map();
 for(const j of segs){const s=D.path[j];const iw=innerWait(s);sp[s.k]=(sp[s.k]||0)+(s.e-s.s)-iw;sp.wait+=iw;wp+=s.wp||0;if(s.p>=0&&s.p!==i)prods.set(s.p,(prods.get(s.p)||0)+(s.e-s.s));}
 const onp=pathTime(sp),dur=n.e-n.s;
 const cons=new Set();D.path.forEach(s=>{if(s.p===i&&s.n!==i&&s.n>=0)cons.add(s.n);});
 const ki=D.kinds.findIndex(q=>q.kind===n.kind);
 let h="<div class='ph'><div class='pt'>"+esc(n.name)+"</div><button class='x' id='p-x' title='close (Esc)'>&times;</button></div>";
 if(focusId<0&&n.jobs.length&&n.source!=="cupti")h+="<button class='btn' id='p-cta'>Open CTA map →</button>";
 h+="<div class='chips'><span class='chip kc' data-kind='"+ki+"' title='kernel kind: click to highlight its launches'><span class='sw' style='background:"+n.color+"'></span>"+esc(n.kind)+"</span>"+
  "<span class='chip'>"+(n.s==null?"no launch interval":n.source==="cupti"?"CUPTI only":n.source==="stamp"?"stamped":"stamped ("+esc(n.source)+")")+"</span>"+
  (segs.length?"<span class='chip' style='color:"+RED+"'>on the critical path</span>":"<span class='chip'>not on the path</span>")+
  (n.opaque?"<span class='chip' title='no named phases: the map cannot see inside'>opaque</span>":"")+(n.comm?"<span class='chip'>communication</span>":"")+
  (n.flag?"<span class='chip warn'>perturbed</span>":"")+"</div>";
 h+=kernelTiming(n)+commDetail(n);
 if(k!=null&&k>=0){const s=D.path[k];h+="<div class='m' style='border-left:3px solid "+(C[s.k]||RED)+"'><div class='k'>selected path segment "+k+"</div><div class='v'>"+
  esc(s.phase_label||s.k)+" "+fu(s.e-s.s)+" <span class='muted' style='font-weight:400'>µs ["+axisTime(s.s)+", "+axisTime(s.e)+"]"+(s.p>=0&&s.p!==s.n?" · producer "+esc(D.nodes[s.p].name):"")+
  (s.wp?" · producer working "+fu(s.wp)+" µs":"")+"</span></div></div>";}
 if(n.s==null)h+=sec("Launch",esc(laneText(n)),"<p class='muted'>Launch timing unavailable · "+esc(n.nt)+"</p>");
 else h+=sec("Launch",esc(laneText(n)),"<div class='grid'>"+met("duration",fu(dur),"µs")+met("start",axisTime(n.s),"µs")+met("end",axisTime(n.e),"µs")+
  met("CTAs",esc(n.nt))+met("grid",n.grid?esc(JSON.stringify(n.grid)):"-")+met("jobs",n.jobs.length)+"</div>");
 h+=sec("Critical path time",segs.length?fu(onp)+" µs · "+pc(onp,D.whole_span)+" of path":"",segs.length?
  "<div class='sbar' style='width:100%;margin:2px 0 6px 0'>"+pathKinds.map(q=>sp[q]?"<i style='width:"+(100*sp[q]/onp).toFixed(2)+"%;background:"+C[q]+"'></i>":"").join("")+"</div>"+
  barRows([["work",sp.work,C.work],["handoff",sp.handoff,C.handoff,"producer done, consumer not yet released"],[WNAME.skew,sp.skew,C.skew],[WNAME.wait,sp.wait,C.wait,"marked as a wait, charged to no other launch"],["SM slot",sp.slot,C.slot],
   ["launch",sp.launch,C.launch],["producer working",wp,WAITC.producer,"overlapped, not added: the CTA was resident while its producer worked"]],Math.max(onp,wp)," µs")+
  "<p class='muted' style='margin:5px 0 0 0'>"+segs.length+" segment"+(segs.length===1?"":"s")+
  (prods.size?" · producers: "+[...prods.keys()].slice(0,6).map(nlink).join(", "):"")+(cons.size?" · feeds: "+[...cons].slice(0,6).map(nlink).join(", "):"")+"</p>":
  "<p class='muted'>No path segment in this launch: it is off the critical path"+(D.window?" (in this window)":"")+".</p>");
 // phases of the CTAs on the path (or the representative CTA)
 let ph="";for(const j of n.jobs)for(const rp of j.reps){const cph=(rp.ph&&rp.ph.compute)||[],lph=(rp.ph&&rp.ph.loader)||[];
  const rows=[];
  if(!cph.length&&!lph.length&&rp.cta>=0){
   if(rp.w!=null)rows.push(["wait (start → released)",rp.w-rp.s,T.res]);
   rows.push(rp.w==null?["CTA duration (release not recorded)",rp.e-rp.s,n.color]:["released → end",rp.e-rp.w,n.color]);
  }
  for(const [lane,spans] of [["compute",cph],["loader",lph]])for(const [p,a,b] of spans){
   const note=partialPM(rp,lane,p);
   rows.push([lane+" · "+esc(p)+(note?" *":""),b-a,phCol(p),lane+" · "+p+note]);
  }
  if(rp.cta<0)rows.push(["kernel interval (CUPTI)",rp.e-rp.s,n.color]);
  ph+="<div style='margin:4px 0 8px 0'><div class='muted' style='margin-bottom:2px'>"+(rp.cta<0?"CUPTI interval":"CTA "+esc(rp.cta)+" · SM "+esc(rp.sm??"—")+
   " · job "+esc(j.job)+(j.path_ctas.includes(rp.cta)?" · on the path":" · representative")+" · "+f2(rp.e-rp.s)+" µs")+"</div>"+barRows(rows,null," µs")+"</div>";}
 if(n.jobs.some(j=>j.reps.some(r=>Object.keys(r.missing_metrics||{}).length||Object.values(r.no_full_sample||{}).some(v=>v.length))))
  ph+="<p class='muted'>* At least one metric lacks a full device sample after the stamp-clock margin. Hover for details.</p>";
 h+=sec("Phases",n.opaque?"opaque: no named phases":"median over the lane's warps",ph||"<p class='muted'>none</p>");
 if(n.flow){
  const f=n.flow, lines=[];
  for(const r of f.counts||[])lines.push(esc(r.phase)+" · "+esc(r.source)+"<br>"+
   Object.entries(r.warps_by_count).map(([count,num])=>
    (r.source==="phase_presence"?(count==="1"?"marked":"unmarked"):esc(count)+"×")+" ("+esc(num)+" warps)").join(", "));
  for(const line of n.flow_lines)lines.push(flowLine(line));
  h+=sec("Phase flow",esc(f.population||"unknown population")+(f.warps==null?"":" · "+esc(f.warps)+" warps"),lines.map(l=>"<p>"+l+"</p>").join("")+"<p class='muted'>"+esc(f.scope||"")+"</p>");
 }
 if(n.source!=="cupti"&&n.jobs.length)h+=sec("Jobs","","<table style='width:100%'><tr><th>job</th><th>CTAs</th><th>n</th><th>first start</th><th>released</th><th>last end</th></tr>"+
  n.jobs.map(j=>"<tr><td>"+esc(j.job)+"</td><td style='max-width:90px;overflow:hidden;text-overflow:ellipsis'>"+esc(j.ctas)+"</td><td>"+j.n+"</td><td>"+axisTime(j.s)+"</td><td>"+
  axisTime(j.w)+"</td><td>"+axisTime(j.e)+"</td></tr>").join("")+"</table>");
 const cs=n.cta;
 if(cs){const qr=(l,q)=>"<tr><td>"+l+"</td>"+q.map(v=>"<td>"+fu(v)+"</td>").join("")+"</tr>";
  h+=sec("CTA timing",cs.n+" CTAs"+(cs.sms==null?" · SM count unknown":" on "+cs.sms+" SMs")+
   (cs.released<cs.n?" · wait/work measured for "+cs.released+"/"+cs.n:""),
   "<table style='width:100%'><tr><th>µs</th><th>min</th><th>p10</th><th>median</th><th>p90</th><th>max</th></tr>"+
   qr("start offset",cs.start)+qr("wait",cs.wait)+qr("work",cs.work)+"</table>"+
   (cs.n>1?"<div style='margin-top:6px'>"+hist(cs.h_work,n.color,"work per CTA (released → end)")+"</div><div style='margin-top:4px'>"+
   hist(cs.h_start,T.faint,"CTA start after the first (waves)")+"</div>":""));}
 else h+=sec("CTA timing","","<p class='muted'>No CTA records: "+(n.source==="cupti"?"a CUPTI-only launch (stamp it, Level 1, to see its CTAs).":"none stored.")+"</p>");
 if(D.counters&&!n.ctr)h+=sec("Counters during the launch","No overlapping samples","");
 if(D.counters&&n.ctr)h+=sec("Counters during the launch","Device mean · max, % of peak"+((n.e-n.s)*1000<D.counters.interval_ns?" · shorter than one sample, includes other work":""),
  barRows(D.counters.labels.map((l,q)=>[esc(slab(l))+(n.ctr[q]?" <span class='muted'>max "+f1(n.ctr[q][1])+" · "+f1(n.counter_coverage_pct[q])+"% covered · "+f1(n.counter_full_bin_pct[q])+"% in full bins · full-bin mean "+(n.counter_full_bin_mean[q]==null?"—":f1(n.counter_full_bin_mean[q])+"%")+"</span>":""),n.ctr[q]?n.ctr[q][0]:null,scol(l,q)]),100," %"));
 const deps=n.preds||[],succ=SUCC[i]||[];
 h+=sec("Dependencies (edges)","",(deps.length?"<p style='margin:2px 0'>depends on: "+deps.slice(0,12).map(nlink).join(", ")+(deps.length>12?" …":"")+"</p>":"<p class='muted' style='margin:2px 0'>no incoming edges in the map</p>")+
  (succ.length?"<p style='margin:2px 0'>used by: "+succ.slice(0,12).map(nlink).join(", ")+(succ.length>12?" …":"")+"</p>":""));
 h+="<div class='pbtn'><button class='btn' id='p-zoom'>Zoom to launch</button><button class='btn' id='p-chain'>Highlight dependencies</button></div>";
 const P0=$("panel");P0.innerHTML=h;P0.scrollTop=0;document.body.classList.add("pnl");placePanel();
 if($("p-cta"))$("p-cta").onclick=()=>openLaunch(i);$("p-x").onclick=closePanel;$("p-zoom").onclick=()=>zoomTo(i);$("p-chain").onclick=()=>{selNode=i;selSeg=-1;setChainFromNode(i);req();};
 req();}
function closePanel(){document.body.classList.remove("pnl");selNode=-1;selSeg=-1;req();}
function placePanel(){const b=$("sticky").getBoundingClientRect().bottom;$("panel").style.top=Math.max(0,b)+"px";}
// ---------------------------------------------------------------- selection, highlight, search
function hitAt(x,y){
 let best=null;const phases=[];
 for(const h of hits)if(x>=h.x&&x<=h.x+h.w&&y>=h.y&&y<=h.y+h.h){
  if(h.phaseCTA!=null)phases.push(h);
  if(!best||h.z>=best.z)best=h;
 }
 if(phases.length&&(best.seg!=null||best.phaseCTA!=null)){
  // Several CTAs can share a row and phases of one CTA can overlap.
  const s=best.seg!=null?D.path[best.seg]:{n:best.node,c:best.phaseCTA};
  const tips=phases.filter(h=>h.node===s.n&&h.phaseCTA===s.c).map(h=>h.tip);
  if(tips.length)return {...best,tip:(best.seg!=null?best.tip+"\nDisplayed lane: ":"")+tips.join("\n")};
 }
 return best;
}
function clr(){return " <a id='clr'>clear</a>";}
function bindClr(){const c=$("clr");if(c)c.onclick=e=>{e.preventDefault();chain=null;selSeg=-1;setHL(null);$("sel").textContent="";req();};}
function setChainFromSeg(k){const segs=new Set(),nodes=new Set();const tot={};for(let i=0;i<=k;i++){segs.add(i);
 const s=D.path[i];nodes.add(s.n);if(s.p>=0)nodes.add(s.p);tot[s.k]=(tot[s.k]||0)+(s.e-s.s);
 if(s.wp)tot.wait_producer=(tot.wait_producer||0)+s.wp;}
 chain={segs,nodes};const s=D.path[k],n=D.nodes[s.n];
 $("sel").innerHTML="<b>Producer chain of segment "+k+"</b> ("+esc(s.phase_label||s.k)+" "+esc(n.name)+" CTA "+esc(s.c)+", "+f2(s.e-s.s)+
  " µs): path start .. this segment = "+Object.entries(tot).map(([a,b])=>esc(a)+" "+f1(b)).join(" + ")+" µs."+clr();bindClr();}
function setChainFromNode(i){const nodes=new Set([i]);const st=[i];while(st.length&&nodes.size<200){const j=st.pop();
 for(const p of D.nodes[j].preds||[])if(!nodes.has(p)){nodes.add(p);st.push(p);}}
 chain={segs:new Set(D.path.map((s,k)=>nodes.has(s.n)?k:-1).filter(k=>k>=0)),nodes};
 $("sel").innerHTML="<b>"+esc(D.nodes[i].name)+"</b> and the "+(nodes.size-1)+" launches it depends on"+
 (D.nodes[i].preds&&D.nodes[i].preds.length?"":" (no edges in the map)")+"."+clr();bindClr();}
function setHL(h){hl=h;document.querySelectorAll("[data-kind]").forEach(e=>{const k=D.kinds[+e.getAttribute("data-kind")];
 e.classList.toggle("on",!!(hl&&k&&hl.kind===k.kind));});}
function hlKind(ki){const k=D.kinds[ki];if(!k)return;if(hl&&hl.kind===k.kind){setHL(null);$("sel").textContent="";req();return;}
 const set=new Set();D.nodes.forEach((n,i)=>{if(n.kind===k.kind)set.add(i);});setHL({kind:k.kind,set});chain=null;
 $("sel").innerHTML="<b>kind "+esc(k.kind)+"</b>: "+set.size+" launches highlighted · on the path work "+f1(k.work)+" µs, handoff "+
  f1(k.handoff)+" µs, skew "+f1(k.skew)+" µs, wait "+f1(k.wait)+" µs, slot "+f1(k.slot)+", launch "+f1(k.launch)+", producer working "+f1(k.wait_producer)+" µs."+clr();bindClr();req();}
let qm=[],qi=-1;
function search(){const q=$("q").value.trim().toLowerCase();qm=[];qi=-1;
 if(!q){$("qn").textContent="";if(hl&&hl.q!=null)setHL(null);req();return;}
 D.nodes.forEach((n,i)=>{if(n.name.toLowerCase().includes(q)||String(n.kind).toLowerCase().includes(q))qm.push(i);});
 qm.sort((a,b)=>D.nodes[a].s-D.nodes[b].s);
 const ex=qm.findIndex(i=>D.nodes[i].name.toLowerCase()===q||String(D.nodes[i].kind).toLowerCase()===q);
 $("qn").textContent=qm.length?"0/"+qm.length:"none";setHL(qm.length?{q,set:new Set(qm)}:null);
 if(!qm.length){$("sel").textContent="no launch matches "+$("q").value;}req();return ex;}
function jump(dir){if(!qm.length){search();if(!qm.length)return;}qi=(qi+dir+qm.length)%qm.length;$("qn").textContent=(qi+1)+"/"+qm.length;
 const i=qm[qi];zoomTo(i);selNode=i;selSeg=-1;setChainFromNode(i);panel(i);}
function openLaunch(i){
 const n=D.nodes[i];if(!n||!n.jobs.length)return;
 if(focusId<0)priorWindow=[t0,t1];
 COLL.rank=COLL.worker=false;focusId=i;closePanel();chain=hl=null;rangeSel=null;$("sel").textContent="";$("rsel").textContent="";
 $("b-back").hidden=false;
 const pad=Math.max((n.e-n.s)*.025,.001);t0=n.s-pad;t1=n.e+pad;req();
}
function leaveLaunch(){
 if(focusId<0)return;
 focusId=-1;[t0,t1]=priorWindow;$("b-back").hidden=true;closePanel();req();
}
$("b-back").onclick=leaveLaunch;
function zoomTo(i){leaveLaunch();const n=D.nodes[i];if(n.s==null)return;const pad=Math.max((n.e-n.s)*.15,.5);t0=n.s-pad;t1=n.e+pad;req();}
// ---------------------------------------------------------------- mouse, wheel, keys
let drag=null;
function zoomAt(tc,f){const nw=Math.min(Math.max((t1-t0)*f,1e-3),(tmax()-tmin())*4);t0=tc-(tc-t0)*nw/(t1-t0);t1=t0+nw;req();}
function pan(fr){const d=(t1-t0)*fr;t0+=d;t1+=d;req();}
function fit(){leaveLaunch();t0=tmin();t1=tmax();req();}
function setRange(a,b){rangeSel=b-a>1e-6?[Math.min(a,b),Math.max(a,b)]:null;rangeInfo();req();}
function rangeInfo(){const el=$("rsel");if(!rangeSel){el.innerHTML="";return;}const [a,b]=rangeSel,tot=Object.fromEntries(pathKinds.map(k=>[k,0]));
 let reversed=0,cutWait=false;
 for(const s of D.path){
  const delta=Math.min(b,Math.max(a,s.e))-Math.min(b,Math.max(a,s.s));
  if(delta<0)reversed++;
  const iw=innerWait(s);
  if(iw&&delta<s.e-s.s-1e-6){tot[s.k]+=delta;if(delta>0)cutWait=true;}else{tot[s.k]+=delta-(delta?iw:0);tot.wait+=delta?iw:0;}
 }
 let nc=0;for(const [x,y] of D.gaps){const o=Math.min(b,y)-Math.max(a,x);if(o>0)nc+=o;}
 el.innerHTML="range <b>"+fu(b-a)+" µs</b> ["+axisTime(a)+", "+axisTime(b)+"] · path: "+pathKinds.filter(k=>tot[k]!==0).map(k=>k+" "+fu(tot[k])).join(", ")+
  (reversed?" · signed sum includes "+reversed+" reversed segments":"")+
  (cutWait?" · work cut by this range holds waits summed over a loop, whose place is unknown":"")+
  (nc>0?" · no compute "+fu(nc):"")+" &nbsp;";}
cv.addEventListener("mousedown",e=>{if(e.button!==0)return;const r=cv.getBoundingClientRect(),x=e.clientX-r.left;
 drag={mode:e.shiftKey&&x>=LEFT?"range":"pan",x0:e.clientX,a:t0,b:t1,moved:false,ts:tAt(x),r};e.preventDefault();});
$("axis").addEventListener("mousedown",e=>{const r=$("axis").getBoundingClientRect(),x=e.clientX-r.left;if(x<LEFT)return;
 drag={mode:"range",x0:e.clientX,a:t0,b:t1,moved:false,ts:tAt(x),r};e.preventDefault();});
$("mini").addEventListener("mousedown",e=>{const W=width(),r=$("mini").getBoundingClientRect(),x=e.clientX-r.left;if(x<LEFT)return;
 const a=tmin(),b=tmax(),t=a+(x-LEFT)/(W-LEFT-RPAD)*(b-a),w=t1-t0;if(t<t0||t>t1){t0=t-w/2;t1=t+w/2;req();}
 drag={mode:"mini",x0:e.clientX,a:t0,b:t1,moved:true,k:(b-a)/(W-LEFT-RPAD)};e.preventDefault();});
window.addEventListener("mousemove",e=>{
 if(drag){const dx=e.clientX-drag.x0;if(Math.abs(dx)>2)drag.moved=true;$("tip").style.display="none";
  if(drag.mode==="pan"&&drag.moved){const dt=dx/pxu;t0=drag.a-dt;t1=drag.b-dt;req();}
  else if(drag.mode==="range"&&drag.moved){const x=e.clientX-drag.r.left;setRange(drag.ts,tAt(Math.max(LEFT,x)));}
  else if(drag.mode==="mini"){const dt=dx*drag.k;t0=drag.a+dt;t1=drag.b+dt;req();}
  return;}
 const r=cv.getBoundingClientRect(),x=e.clientX-r.left,y=e.clientY-r.top,inside=x>=0&&y>=0&&x<=r.width&&y<=r.height;
 const cur=$("cursor");
 if(inside&&x>=LEFT&&x<=r.width-RPAD){cur.style.display="block";cur.style.left=x+"px";cursorX=x;}else{cur.style.display="none";cursorX=null;}
 drawAxis();
 const tp=$("tip");if(!inside){tp.style.display="none";return;}const h=hitAt(x,y);
 if(h){const tx=typeof h.tip==="function"?h.tip():h.tip,ls=String(tx).split("\n");
  tp.innerHTML="<b>"+esc(ls[0])+"</b>"+(ls.length>1?"\n"+esc(ls.slice(1).join("\n")):"");tp.style.display="block";
  const tw=tp.offsetWidth,th=tp.offsetHeight;tp.style.left=Math.max(4,Math.min(e.clientX+14,window.innerWidth-tw-8))+"px";
  tp.style.top=(e.clientY+16+th>window.innerHeight?e.clientY-th-10:e.clientY+16)+"px";cv.style.cursor=h.group||h.node!=null||h.seg!=null?"pointer":"default";}
 else{tp.style.display="none";cv.style.cursor=x>=LEFT?"grab":"default";}});
cv.addEventListener("mouseleave",()=>{$("tip").style.display="none";$("cursor").style.display="none";cursorX=null;drawAxis();});
window.addEventListener("mouseup",e=>{if(!drag)return;const d=drag;drag=null;
 if(d.mode==="range"&&!d.moved){setRange(0,0);return;}
 if(d.mode!=="pan"||d.moved){req();return;}
 const r=cv.getBoundingClientRect(),h=hitAt(e.clientX-r.left,e.clientY-r.top);if(!h)return;
 if(h.group){if(h.group==="gpus"){showGpus=!showGpus;$("c-gpus").checked=showGpus;}
  else if(h.group==="warps"){showWarps=!showWarps;$("c-warps").checked=showWarps;}else COLL[h.group]=!COLL[h.group];req();}
 else if(h.seg!=null){selSeg=h.seg;selNode=D.path[h.seg].n;setChainFromSeg(h.seg);panel(D.path[h.seg].n,h.seg);}
 else if(h.node!=null){selNode=h.node;selSeg=-1;setChainFromNode(h.node);panel(h.node);}});
function onWheel(e,el){const r=el.getBoundingClientRect(),x=e.clientX-r.left;if(e.shiftKey||x<LEFT)return;e.preventDefault();
 if(Math.abs(e.deltaX)>Math.abs(e.deltaY)&&!e.ctrlKey){pan(e.deltaX/Math.max(200,width()-LEFT));return;}
 const tc=el.id==="mini"?tmin()+(x-LEFT)/(width()-LEFT-RPAD)*(tmax()-tmin()):tAt(x);
 zoomAt(tc,Math.exp(e.deltaY*(e.ctrlKey?.01:.0015)));}
for(const el of [cv,$("axis"),$("mini")])el.addEventListener("wheel",e=>onWheel(e,el),{passive:false});
cv.addEventListener("dblclick",e=>{const r=cv.getBoundingClientRect();if(hitAt(e.clientX-r.left,e.clientY-r.top)&&hitAt(e.clientX-r.left,e.clientY-r.top).group)return;fit();});
$("b-fit").onclick=fit;$("b-in").onclick=()=>zoomAt((t0+t1)/2,.5);$("b-out").onclick=()=>zoomAt((t0+t1)/2,2);
$("b-zsel").onclick=()=>{if(rangeSel){t0=rangeSel[0];t1=rangeSel[1];req();}};
$("q").addEventListener("input",search);
$("q").addEventListener("keydown",e=>{if(e.key==="Enter"){e.preventDefault();if(!qm.length||hl==null||hl.q==null){const ex=search();if(ex>0)qi=ex-1;}
 jump(e.shiftKey?-1:1);}else if(e.key==="Escape"){$("q").value="";search();$("q").blur();}});
$("q-next").onclick=()=>jump(1);$("q-prev").onclick=()=>jump(-1);
$("c-gpus").onchange=e=>{showGpus=e.target.checked;req();};$("c-warps").onchange=e=>{showWarps=e.target.checked;req();};
$("tracks").value=String(TRACKS);$("tracks").onchange=e=>{TRACKS=+e.target.value;req();};
$("b-theme").onclick=()=>setTheme(theme==="dark"?"light":"dark",true);
$("b-info").onclick=e=>{e.stopPropagation();info();};
document.addEventListener("click",e=>{const pp=$("pop");if(pp.style.display==="block"&&!pp.contains(e.target)&&e.target.id!=="b-info")pp.style.display="none";
 const kk=e.target.closest&&e.target.closest("[data-kind]");if(kk){hlKind(+kk.getAttribute("data-kind"));return;}
 const nl=e.target.closest&&e.target.closest("[data-node]");if(nl){const i=+nl.getAttribute("data-node");zoomTo(i);selNode=i;setChainFromNode(i);panel(i);return;}
 const th=e.target.closest&&e.target.closest("th[data-col]");if(th){const c=th.getAttribute("data-col");
  sortK=sortK.col===c?{col:c,dir:-sortK.dir}:{col:c,dir:c==="kind"?1:-1};tables();}});
$("b-png").onclick=()=>{const W=width(),lh=legend(null,W-20),th=30,H=th+lh+MINH+AXH+cv.height/dpr;const c=document.createElement("canvas");
 c.width=W*dpr;c.height=H*dpr;const g=c.getContext("2d");g.scale(dpr,dpr);g.fillStyle=T.bg;g.fillRect(0,0,W,H);
 g.fillStyle=T.fg;g.font=fnt(14,1);g.textBaseline="middle";g.fillText(D.title,10,th/2);g.font=fnt(11);g.fillStyle=T.muted;
 const tw=(()=>{g.font=fnt(14,1);const w=g.measureText(D.title).width;g.font=fnt(11);return w;})();
 g.fillText("path "+f1(D.whole_span)+" µs · view "+axisTime(t0)+" .. "+axisTime(t1)+" µs",tw+24,th/2);
 g.save();g.translate(10,th);legend(g,W-20);g.restore();g.textBaseline="alphabetic";
 g.drawImage($("mini"),0,th+lh,W,MINH);g.drawImage($("axis"),0,th+lh+MINH,W,AXH);g.drawImage(cv,0,th+lh+MINH+AXH,W,cv.height/dpr);
 const a=document.createElement("a");a.download=(D.title||"ctamap").replace(/[^A-Za-z0-9._-]+/g,"_")+".png";a.href=c.toDataURL("image/png");a.click();};
window.addEventListener("resize",()=>{miniCache=null;placePanel();legendBar();drawAll();});
window.addEventListener("scroll",placePanel,{passive:true});
window.addEventListener("keydown",e=>{const tg=e.target.tagName;if(tg==="INPUT"||tg==="SELECT"||e.metaKey||e.ctrlKey||e.altKey)return;const k=e.key;
 const tc=cursorX!=null?tAt(cursorX):(t0+t1)/2;
 if(k==="w"||k==="W"||k==="+"||k==="=")zoomAt(tc,.7);else if(k==="s"||k==="S"||k==="-")zoomAt(tc,1/.7);
 else if(k==="a"||k==="A"||k==="ArrowLeft")pan(-.15);else if(k==="d"||k==="D"||k==="ArrowRight")pan(.15);
 else if(k==="f"||k==="F"||k==="0")fit();else if((k==="z"||k==="Z")&&rangeSel){t0=rangeSel[0];t1=rangeSel[1];req();}
 else if(k==="t"||k==="T")setTheme(theme==="dark"?"light":"dark",true);
 else if(k==="/"){e.preventDefault();$("q").focus();}else if(k==="?")info();
 else if(k==="Escape"){if($("pop").style.display==="block"){$("pop").style.display="none";return;}
  if(rangeSel){setRange(0,0);return;}if(document.body.classList.contains("pnl")){closePanel();return;}
  chain=null;setHL(null);$("sel").textContent="";req();}});
// ---------------------------------------------------------------- start: theme, URL hash hooks (#theme=dark&select=NAME&window=A:B ...)
function hashOpts(){const o={};for(const kv of location.hash.replace(/^#/,"").split("&")){if(!kv)continue;const i=kv.indexOf("=");
 o[decodeURIComponent(i<0?kv:kv.slice(0,i))]=i<0?"1":decodeURIComponent(kv.slice(i+1));}return o;}
function findNode(q){if(/^\d+$/.test(q)&&+q<D.nodes.length)return +q;let i=D.nodes.findIndex(n=>n.name===q);
 if(i<0)i=D.nodes.findIndex(n=>n.kind===q||n.name.includes(q));return i;}
function applyHash(){const o=hashOpts(),rg=s=>{const m=String(s).split(":").map(Number);return m.length===2&&m.every(isFinite)?m:null;};
 if(o.theme)setTheme(o.theme,false);
 if(o.tracks!=null&&+o.tracks>0){TRACKS=+o.tracks;$("tracks").value=String(TRACKS);}
 if(o.warps!=null){showWarps=o.warps!=="0";$("c-warps").checked=showWarps;}
 if(o.gpus!=null){showGpus=o.gpus!=="0";$("c-gpus").checked=showGpus;}
 if(o.q!=null){$("q").value=o.q;search();}
 if(o.kind!=null){const ki=D.kinds.findIndex(k=>k.kind===o.kind);if(ki>=0)hlKind(ki);}
 if(o.launch!=null){const i=findNode(o.launch);if(i>=0)openLaunch(i);}
 if(o.select!=null){const i=findNode(o.select);if(i>=0){zoomTo(i);selNode=i;setChainFromNode(i);panel(i);}}
 if(o.seg!=null&&D.path[+o.seg]){const k=+o.seg;selSeg=k;selNode=D.path[k].n;setChainFromSeg(k);panel(selNode,k);}
 if(o.window&&rg(o.window)){const w=rg(o.window);t0=w[0]-axisShift();t1=w[1]-axisShift();}
 if(o.range&&rg(o.range)){const w=rg(o.range);setRange(w[0]-axisShift(),w[1]-axisShift());}
 if(o.info)setTimeout(()=>info(true),0);drawAll();
 if(o.bench){const N=+o.bench||20,a0=t0,a1=t1,T0=performance.now();for(let q=0;q<N;q++){const f=Math.pow(.8,q%10);t0=a0;t1=a0+(a1-a0)*f;draw();}
  document.body.setAttribute("data-bench",((performance.now()-T0)/N).toFixed(2));t0=a0;t1=a1;drawAll();}}
let th0="light";try{th0=localStorage.getItem("ctamap-theme")||"";}catch(e){}
if(!th0)th0=window.matchMedia&&window.matchMedia("(prefers-color-scheme: dark)").matches?"dark":"light";
setTheme(th0,false);$("c-warps").checked=showWarps;
if(!D.warps.length){$("c-warps").checked=false;$("c-warps").disabled=true;$("c-warps").parentNode.title="no warp records in this map";}
if(!D.rank_counters){$("c-gpus").disabled=true;$("c-gpus").parentNode.title="no other GPU's counters in this map";}
summary();tables();legendBar();ready=true;
if(D.init){t0=D.init[0];t1=D.init[1];}else{t0=tmin();t1=tmax();}
if(D.launch!=null)openLaunch(D.launch);
drawAll();applyHash();window.addEventListener("hashchange",applyHash);
</script></body></html>
"""

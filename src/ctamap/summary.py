"""``ctamap summary``: a compact, stable report of one map for people and agents (schema ``ctamap.summary/1``,
docs/schema.md). Everything an agent needs to pick the next change without opening the viewer: the walked path and
its split, the segments that cost most, what each measured segment does and does not establish, no-compute time, opaque kernels, the clock
fit, and how much the stamps perturbed the step.

The text form has one fact per line, ``key: value`` first, so it can be grepped; the order and keys are stable within
a schema version.
"""
from __future__ import annotations

import re
from statistics import median
from typing import Mapping, Optional

from . import info, overlay
from .diff import segments
from .flow import evidence_lines
from .mapjson import inverted_segments
from .codegen import resource_line
from .perturb import comparison_lines, flagged_kinds, paired_lines

SCHEMA = "ctamap.summary/1"
FIX = {
    "work": "elapsed work segment attributed to {node}; unmarked internal stalls may be included",
    "handoff": "recorded producer {prod} finished before consumer {node} was released; "
               "this interval is not a demonstrated removable cost",
    "wait": "waiting inside {node}, marked as such and not charged to another launch; not the kernel's own work",
    "producer-working": "consumer {node} resident while producer {prod} was still working; "
                        "overlapped time, not additional path cost",
    "slot": "prior CTA end to release at {node}; includes time already resident, not pure admission delay",
    "launch": "interval from map start to first tracked release of {node}, including any initial CTA wait. Host latency is unknown",
    "skew": "inferred wait at {node} for a GPU that had not sent yet in this stamped run; "
            "verify without stamps before pursuing rank balancing (ctamap comm {node})",
}
# a comm launch's handoff after the last peer sent (comm.split_path): what it is, not what to change
TRANSIT = "transit + poll after the last peer sent at {node} (fitted latency is not a proven floor; ctamap comm {node})"
# a work segment of a CUPTI-only launch is the kernel's whole interval: its waits are inside it
# Keep the legacy `fix` JSON key for schema compatibility, but report evidence, not prescriptions.
FIX_CUPTI = ("CUPTI interval only for {node}: internal work and waits are unresolved")
FIX_OPAQUE = ("no named phases in {node}: internal work and stalls are unresolved")


def segment_label(r: Mapping) -> str:
    """A top-segment row's name with what the map cannot see in it: ``work scale (opaque, CUPTI only)``."""
    if r.get("kind") != "work":
        return r["segment"]
    if r.get("source") == "cupti":
        return f"{r['segment']} (opaque, CUPTI only)"
    if r.get("opaque"):
        return f"{r['segment']} (opaque, no named phases)"
    return r["segment"]


def _seg_kind(name: str) -> tuple:
    kind, _, rest = name.partition(" ")
    if kind == "wait":  # wait <node> (<phase> on <what>)
        rest = rest.rpartition(" (")[0]
    if "->" in rest:
        prod, _, node = rest.partition(" -> ")
        return kind, prod, node
    return kind, None, rest


def segment_matcher(m: Mapping, kernel: Optional[str]):
    """A predicate on segment names (``diff.segments``): True when the regex ``kernel`` is found in the name or kernel
    kind of the segment's node or producer; None without a regex."""
    if not kernel:
        return None
    rx = re.compile(kernel)
    kinds = {n["name"]: str(n.get("kind", n["name"])) for n in m.get("nodes", [])}

    def ok(name: str) -> bool:
        _, prod, node = _seg_kind(name)
        return any(x is not None and (rx.search(x) or rx.search(kinds.get(x, ""))) for x in (node, prod))

    return ok


def _boundaries(m, rows, gaps, excluded):
    """Join measured handoffs by launch name, never by adjacency in a stream."""
    kinds = {n["name"]: n.get("kind", n["name"]) for n in m["nodes"]}
    by_name = {r["name"]: r for r in rows}
    exits, windows, tails = {}, {}, {}
    nodes = {n["name"]: n for n in m["nodes"]}
    for seg in m.get("path", []):
        src = (seg.get("producer") or [None])[0]
        dst = seg["node"]
        if dst in excluded:
            continue  # An excluded collective's input cannot reappear as another launch's output.
        if seg["kind"] == "handoff" and not seg.get("transit") and src in by_name and dst not in by_name:
            exits.setdefault(src, []).append((kinds.get(dst, dst), seg))
            name = src
        elif dst in by_name and (seg.get("part") in ("send", "after_receive") or
                                  (seg["kind"] == "handoff" and not seg.get("transit"))):
            name = dst
        else:
            continue
        windows.setdefault(name, []).append((seg["start"], seg["end"]))
    # No CTA timestamps (e.g. path-only export) is not evidence of GPU inactivity.
    observed = any(n.get("ctas") and not info.is_comm(n) for n in m["nodes"])
    groups = {}
    fields = ("handoff_in", "send", "after", "skew", "transit")
    for name, r in by_name.items():
        targets = exits.get(name, [])
        consumers = tuple(sorted({kind for kind, _ in targets}))
        producer = kinds.get(r.get("producer"), r.get("producer"))
        key = (producer, r["kind"], consumers)
        g = groups.setdefault(key, dict(producer=producer, collective=r["kind"], consumers=list(consumers),
                                        launches=0, handoff_out=0., **dict.fromkeys(fields, 0.)))
        g["launches"] += 1
        source = nodes.get(r.get("producer"))
        if source and not info.is_cupti_only(source):
            ends = [c[5] for c in source.get("ctas", []) if c[5] is not None]
            if ends:
                tails.setdefault(key, []).append(max(ends) - median(ends))
        for field in fields:
            g[field] += r[field]
        g["handoff_out"] += sum(s["end"] - s["start"] for _, s in targets)
        g["consumer_resident_before_completion"] = g.get("consumer_resident_before_completion", 0) + int(
            any(s.get("wait_producer", 0) > 0 for _, s in targets))
        if observed:
            g["no_compute"] = g.get("no_compute", 0.) + overlay._len(
                overlay._intersect(overlay._union(windows.get(name, [])), gaps))
    for key, g in groups.items():
        if key in tails:
            g["producer_cta_tail_median"] = round(median(tails[key]), 3)
            g["producer_tail_samples"] = len(tails[key])
        for field in (*fields, "handoff_out"):
            g[field] = round(g[field], 3)
        if "no_compute" in g:
            g["no_compute"] = round(g["no_compute"], 3)
        g["boundary"] = round(sum(g[k] for k in ("handoff_in", "send", "after", "handoff_out")), 3)
    return sorted(groups.values(), key=lambda g: -g["boundary"])


def _slot_details(path, nodes):
    """The walk charges previous CTA end -> release, not just time before admission."""
    starts, groups = {}, {}
    for seg in path:
        if seg["kind"] != "slot":
            continue
        name = seg["node"]
        node = nodes.get(name, {})
        if name not in starts:
            starts[name] = {c[0]: c[2] for c in node.get("ctas", [])}
        start = starts[name].get(seg["cta"])
        a, b = seg["start"], seg["end"]
        g = groups.setdefault(node.get("kind", name), dict(segments=0, same_launch=0, unknown_holder=0,
                              before_start_us=0., resident_us=0., unresolved_us=0.))
        holder = (seg.get("producer") or [None])[0]
        g["segments"] += 1
        g["same_launch"] += holder == name
        g["unknown_holder"] += holder is None
        if start is None or not a <= start <= b:
            g["unresolved_us"] += b - a
        else:
            g["before_start_us"] += start - a
            g["resident_us"] += b - start
    return {k: {f: round(v, 3) for f, v in g.items()} for k, g in groups.items()}


def summarize(m: Mapping, top: int = 10, hbm_low: float = overlay.HBM_LOW_PCT, kernel: Optional[str] = None) -> dict:
    span = float(m.get("span_us") or 0.0)
    tot = dict(m.get("totals_us", {}))
    nodes = m.get("nodes", [])
    segs = segments(m)
    keep = segment_matcher(m, kernel)
    krx = re.compile(kernel) if kernel else None
    byname = {n["name"]: n for n in nodes}
    op = info.opaque(m)
    rows = []
    for name, us in sorted(segs.items(), key=lambda kv: -kv[1]):
        if keep and not keep(name):
            continue
        kind, prod, node = _seg_kind(name)
        nd = byname.get(node) or {}
        cupti = info.is_cupti_only(nd) if nd else False
        opaque = bool(nd) and kind == "work" and (cupti or info.is_opaque(nd))
        fix = (FIX_CUPTI if (kind == "work" and cupti) else FIX_OPAQUE if opaque else TRANSIT if (kind == "handoff" and prod and
                                                                         prod.endswith("@peers")) else FIX.get(kind, ""))
        rows.append({"segment": name, "kind": kind, "us": round(us, 3),
                     "pct_of_path": round(100.0 * us / span, 2) if span else None,
                     "fix": fix.format(node=node, prod=prod),
                     "source": "cupti" if cupti else "stamp",
                     "opaque": opaque})
    on_span = [r for r in rows if r["kind"] != "producer-working"][:top]
    overlapped = [r for r in rows if r["kind"] == "producer-working"][:max(3, top // 3)]
    by_kind = []
    for k, d in (m.get("by_kind_us") or {}).items():
        if krx and not krx.search(k):
            continue
        t = sum(v for kk, v in d.items() if kk != "wait_producer")
        by_kind.append({"kind": k, "on_path_us": round(t, 3), **{kk: round(v, 3) for kk, v in d.items()}})
    by_kind.sort(key=lambda r: -r["on_path_us"])
    slot_details = _slot_details(m.get("path", []), byname)
    for row in by_kind:
        if row["kind"] in slot_details:
            row["slot_detail"] = slot_details[row["kind"]]
    gaps = info.compute_gaps(m)
    longest = max((b - a for a, b in gaps["gaps"]), default=0.0)
    clk = m.get("clock") or {}
    pert = m.get("perturbation") or None
    flagged = sorted(flagged_kinds(m)) if pert else []
    flagged_us = sum(r["us"] for r in on_span if _seg_kind(r["segment"])[2] in flagged)
    cnt = info.local_counters(m) or {}
    from .counters import evidence
    stats = overlay.Strips(cnt).stats([(0, span)], coverage=True) or {}
    cmean = {lab: stats.get(lab, {}).get("mean") for lab in cnt.get("labels", [])}
    coverage = {lab: stats.get(lab, {}).get("coverage_pct", 0) for lab in cmean}
    out = {
        "schema": SCHEMA,
        "map": {"meta": dict(m.get("meta") or {}), "nodes": len(nodes),
                "stamped_nodes": sum(1 for n in nodes if n.get("source", "stamp") == "stamp" and n.get("ctas")),
                "cupti_nodes": sum(1 for n in nodes if n.get("source") == "cupti" or n.get("cupti")),
                "unseen_nodes": sum(1 for n in nodes if not n.get("ctas")),
                "missing_records": m.get("missing_records", 0),
                "inverted_segments": inverted_segments(m),
                "timer_resolution_ns": m.get("timer_resolution_ns")},
        "path": {"span_us": span, "work_us": tot.get("work", 0.0), "handoff_us": tot.get("handoff", 0.0),
                 "skew_us": tot.get("skew", 0.0), "wait_us": tot.get("wait", 0.0),
                 "slot_us": tot.get("slot", 0.0), "launch_us": tot.get("launch", 0.0),
                 "producer_working_us": tot.get("wait_producer", 0.0), "segments": len(m.get("path", []))},
        "top_segments": on_span,
        "overlapped_waits": overlapped,
        "by_kind": by_kind[:top],
        "no_compute": {"us": gaps["no_compute_us"], "pct": gaps["pct"], "gaps": gaps["n_gaps"],
                       "longest_us": round(longest, 3), "scope": info.compute_scope(m)},
        "opaque": [{k: h[k] for k in ("kernel", "opaque_us", "frac", "nodes", "cupti")} for h in op["hints"]
                   if not krx or krx.search(h["kernel"])],
        "opaque_below": [{k: h[k] for k in ("kernel", "opaque_us", "frac", "nodes", "cupti")} for h in op["below"]
                         if not krx or krx.search(h["kernel"])],
        "clock": ({"latency_ns": clk.get("latency_ns"), "residual_mad_ns": clk.get("residual_mad_ns"),
                   "pairs": clk.get("pairs"),
                   "ranks": len(clk.get("offset_ns", {}) or {}) or len(m.get("ranks") or m.get("rank_counters") or {})
                   or None}
                  if clk else None),
        "warp_clock": info.phase_clock_evidence(m),
        "perturbation": ({"step": pert.get("step"), "step_comparisons": pert.get("step_comparisons", {}),
                          "codegen": {k: v["codegen"] for k, v in (pert.get("kernels") or {}).items()
                                      if v.get("codegen")},
                          "kernel_comparisons": pert.get("kernel_comparisons", {}),
                          "threshold_pct": pert.get("threshold_pct"),
                          "sample_issues": {
                              k: {key: v[key] for key in ("sample_issue", "own_sample_issue") if key in v}
                              for k, v in (pert.get("kernels") or {}).items()
                              if "sample_issue" in v or "own_sample_issue" in v},
                          "flag_reasons": {k: v["flag_reasons"] for k, v in (pert.get("kernels") or {}).items()
                                           if v.get("flag_reasons")},
                          "flagged_kernels": pert.get("flagged", []), "flagged_nodes": len(flagged),
                          "top_segments_on_flagged_us": round(flagged_us, 3)} if pert else None),
        "counters": ({"labels": cnt.get("labels", []), "step_mean_pct": cmean, "coverage_pct": coverage,
                      "full_bin_count": {lab: stats.get(lab, {}).get("full_bin_count", 0) for lab in cmean},
                      "full_bin_mean": {lab: stats.get(lab, {}).get("full_bin_mean") for lab in cmean},
                      "full_bin_pct": {lab: stats.get(lab, {}).get("full_bin_pct", 0) for lab in cmean},
                      "interval_ns": cnt.get("interval_ns"),
                      **evidence(cnt, span, ranks=m.get("rank_counters"))} if cnt else None),
        "decision_rule": "stamped map explains; decide keeps on the unstamped step time"
                         + (f" ({pert['step'].get('unstamped_us')} µs)" if pert and pert.get("step", {}).get(
                             "unstamped_us") is not None else ""),
    }
    lost = span - sum((x.get("end") or 0.0) - (x.get("start") or 0.0) for x in m.get("path", []))
    if m.get("path") and abs(lost) > 0.05 + 0.002 * len(m["path"]):
        out["path"]["unaccounted_us"] = round(lost, 3)
    early: dict = {}
    for seg in m.get("path", []):
        if seg.get("early"):
            early.setdefault(seg["node"], set()).update(seg["early"])
    if early:
        out["early_release"] = [{"node": k, "producers": sorted(v)} for k, v in early.items()
                                if not krx or krx.search(k) or krx.search(str(byname[k].get("kind", k)))]
    wrote: dict = {}
    for n in nodes:
        if n.get("writers") and (not krx or krx.search(n["name"]) or krx.search(str(n.get("kind", "")))):
            roles = {r[0]: r[1] for rows_ in (n.get("warps") or {}).values() for r in rows_ if n.get("roles")}
            who = ", ".join(f"warp {w}" + (f" ({roles[w]})" if w in roles else "") for w in n["writers"])
            wrote.setdefault(str(n.get("kind", n["name"])), {})[who] = True
    if wrote:
        out["writers"] = {k: "; in other launches ".join(v) for k, v in wrote.items()}
    flows = {n["name"]: n["phase_flow"] for n in nodes if n.get("phase_flow")
             and (not krx or krx.search(n.get("kind", n["name"])) or krx.search(n["name"]))}
    if flows:
        out["phase_flow"] = flows
    measured = [n for n in nodes if len(n.get("phases", [])) > 4
                and (not krx or krx.search(n.get("kind", n["name"])) or krx.search(n["name"]))]
    if measured:
        counted = sum(any(r["source"] != "phase_presence" for r in flows.get(n["name"], {}).get("counts", []))
                      for n in measured)
        out["map"]["phase_coverage"] = {
            "nodes_with_phases": len(measured), "nodes_with_any_counts": counted,
            "scope": "phase_presence means marked or unmarked. A phase stamp does not establish repetition count, "
                     "data dependence or whether work can move before a wait."}
    from .commq import comm_query
    communication = comm_query(m, top=0)
    if communication["rows"]:
        totals = communication["totals"]
        boundaries = _boundaries(m, communication["rows"], gaps["gaps"], communication["path_coverage"]["excluded"])
        handoff_out = sum(g["handoff_out"] for g in boundaries)
        out["communication"] = {
            "path_coverage": communication["path_coverage"],
            "path_us": totals, "handoff_out_us": round(handoff_out, 3),
            "boundary_cost_us": round(totals["send"] + totals["after"] + totals["handoff_in"] + handoff_out, 3),
            "boundaries_us": boundaries,
            "interpretation": "Boundary = send + after + producer and consumer handoffs, not a guaranteed speedup. "
                              "Skew and transit are separate. Missing endpoints mean no recorded handoff.",
            "aggregation": {**communication["aggregation"],
                            "producer_cta_tail_median": "Median across launches of last minus median recorded "
                            "producer CTA end (us). Not additive. CTA completion does not prove tile readiness.",
                            "boundary_scope": "Complete path splits only. no_compute intersects boundary intervals "
                            "with gaps in recorded non-communication CTA work, not hardware idle time. "
                            "consumer_resident_before_completion counts launches with a consumer already resident; "
                            "residency does not establish input readiness."},
            "clock": communication["clock"],
        }
    elif communication["has_comm_marks"]:
        out["communication"] = {"path_coverage": communication["path_coverage"], "interpretation": communication["warning"]}
    else:
        out["communication"] = {"interpretation": "No sent/received marks: rank skew versus transport is unknown."}
    out["overlay"] = overlay.summary_block(m, on_span, by_kind[:top], top, hbm_low) if cnt else None  # added last
    if kernel:  # only with --kernel: the rows above are the matching ones (path totals stay the whole map's)
        out["filter"] = {"kernel": kernel, "segments": sum(1 for r in rows if r["kind"] != "producer-working"),
                         "kinds": len(by_kind), "work_us": round(sum(r["work"] for r in by_kind if "work" in r), 3),
                         "on_path_us": round(sum(r["on_path_us"] for r in by_kind), 3)}
    return out


def render_text(s: Mapping) -> str:
    p = s["path"]
    L = [f"schema: {s['schema']}"]
    meta = s["map"]["meta"]
    if meta:
        L.append("meta: " + ", ".join(f"{k}={v}" for k, v in meta.items() if not isinstance(v, (dict, list))))
    mp = s["map"]
    L.append(f"nodes: {mp['nodes']} (stamped {mp['stamped_nodes']}, cupti-only {mp['cupti_nodes']}, unseen "
             f"{mp['unseen_nodes']}); missing records {mp['missing_records']}; timer step {mp['timer_resolution_ns']} ns"
             + (f"; {mp['inverted_segments']} path segments end before they start (signed totals; check dependency and timestamp order)"
                if mp["inverted_segments"] else ""))
    L.append(f"path_us: {p['span_us']:.1f} = work {p['work_us']:.1f} + handoff {p['handoff_us']:.1f} + "
             + (f"skew {p['skew_us']:.1f} + " if p.get("skew_us") else "") + (f"wait {p['wait_us']:.1f} + " if p.get("wait_us") else "") + "slot "
             f"{p['slot_us']:.1f} + launch {p['launch_us']:.1f}; producer-working (overlapped, not added) "
             f"{p['producer_working_us']:.1f}")
    if p.get("unaccounted_us"):
        L.append(f"WARNING: {p['unaccounted_us']} µs of the span are on no path segment")
    pt = s.get("perturbation")
    st = (pt or {}).get("step") or {}
    if st.get("sample_issue"):
        L.append(f"perturbation: not measured as a pair: {st['sample_issue']} (valid step samples: {st['n']})")
    elif st.get("unstamped_us") is not None and st.get("stamped_us") is not None:
        delta = st.get("delta_pct")
        L.append(f"perturbation: step unstamped {st['unstamped_us']} µs, stamped {st['stamped_us']} µs"
                 + (f", delta {delta}%" if delta is not None else ""))
    elif st or not (pt or {}).get("step_comparisons"):
        L.append("perturbation: not measured for both step passes")
    L.extend(comparison_lines(pt))
    for name, cg in ((pt or {}).get("codegen") or {}).items():
        if line := resource_line(cg):
            L.append(f"kernel {name} · original → stamped · {line}")
    for name, comparisons in ((pt or {}).get("kernel_comparisons") or {}).items():
        L.extend(f"kernel {name} · {line}" for line in paired_lines(comparisons))
    issues = (pt or {}).get("sample_issues", {})
    if issues:
        L.append(f"  incomplete kernel comparisons: {len(issues)}; " + "; ".join(
            f"{k}: " + ", ".join(("own: " if key == "own_sample_issue" else "") + msg
                                 for key, msg in reasons.items())
            for k, reasons in list(issues.items())[:5]))
    if pt and pt.get("flagged_kernels"):
        reasons = pt.get("flag_reasons", {})
        L.append("  flagged kernels: " + ", ".join(
            k + (" (" + ", ".join(reasons[k]) + ")" if k in reasons else "") for k in pt["flagged_kernels"]))
    L.extend("warp clock: " + message for message in s.get("warp_clock", {}).get("warnings", []))
    coverage = mp.get("phase_coverage")
    if coverage:
        L.append(f"phase count coverage: {coverage['nodes_with_any_counts']}/{coverage['nodes_with_phases']} "
                 f"nodes with phases. {coverage['scope']}")
    for name, flow in s.get("phase_flow", {}).items():
        for line in evidence_lines(flow):
            L.append(f"phase flow: {name} ({flow.get('population', 'unknown population')}) {line}")
        if not flow.get("counts"):
            continue
        L.append(f"phase counts: {name} ({flow.get('population', 'unknown population')}; count × warps)")
        for row in flow["counts"]:
            if row["source"] == "phase_presence":
                bins = row["warps_by_count"]
                hist = f"{bins.get('1', 0)} marked, {bins.get('0', 0)} unmarked warps"
            else:
                hist = ", ".join(f"{n} × {warps}" for n, warps in row["warps_by_count"].items())
            L.append(f"  {row['phase']} [{row['source']}]: {hist}")
    if s.get("writers"):
        groups: dict = {}
        for k, who in s["writers"].items():
            groups.setdefault(who, []).append(k)
        L.append("written by (per CTA; its end is the last of these): " + "; ".join(
            f"{who}: {', '.join(ks[:8])}{' ...' if len(ks) > 8 else ''}" for who, ks in groups.items()))
    L.append(f"decision: {s['decision_rule']}")
    comm = s.get("communication", {})
    if "boundary_cost_us" in comm:
        cov = comm.get("path_coverage")
        if cov and cov["excluded"]:
            L.append(f"communication coverage: {cov['complete']}/{cov['candidates']} complete launch splits; "
                     "others excluded from totals")
        t = comm["path_us"]
        L.append(f"communication: boundary cost {comm['boundary_cost_us']} µs = send {t['send']} + after "
                 f"{t['after']} + handoff_in {t['handoff_in']} + handoff_out {comm['handoff_out_us']}; "
                 f"separately skew {t['skew']}, transit+poll {t['transit']} µs")
    if comm:
        L.append("communication_evidence: " + comm["interpretation"])
    if s.get("filter"):
        f = s["filter"]
        L.append(f"filter: --kernel {f['kernel']}: tables below keep only matching rows ({f['segments']} segments, "
                 f"{f['kinds']} kinds; matching kinds on the path {f['on_path_us']:.1f} µs, work {f['work_us']:.1f} "
                 f"µs); path_us, no_compute, clock, dram_low, hbm_idle_on_waits are the whole map's")
    L.append("top_segments (on the path; timing interpretation):")
    for r in s["top_segments"]:
        L.append(f"  {r['us']:9.2f} µs {r['pct_of_path'] or 0:5.1f}%  {segment_label(r)}  -> {r['fix']}")
    if s["overlapped_waits"]:
        L.append("overlapped_waits (consumer resident while producer worked; not on the span):")
        for r in s["overlapped_waits"]:
            L.append(f"  {r['us']:9.2f} µs  {r['segment']}")
    if s.get("early_release"):
        L.append("early_release (released before the producer ended, without a mark for what they wait for: waits on that "
                 "producer may be inside their work): " + "; ".join(
                     f"{e['node']} on {', '.join(e['producers'])}" for e in s["early_release"][:10]))
    sk = any(r.get("skew") for r in s["by_kind"])
    wt = any(r.get("wait") for r in s["by_kind"])
    L.append("by_kind (µs on path: work / handoff / producer-working" + (" / skew" if sk else "")
             + (" / wait" if wt else "") + "):")
    for r in s["by_kind"]:
        L.append(f"  {r['kind']:<28} {r['on_path_us']:9.1f}  ({r.get('work', 0):.1f} / {r.get('handoff', 0):.1f} / "
                 f"{r.get('wait_producer', 0):.1f}" + (f" / {r.get('skew', 0):.1f}" if sk else "")
                 + (f" / {r.get('wait', 0):.1f}" if wt else "") + ")")
        if d := r.get("slot_detail"):
            L.append(f"    slot: before start {d['before_start_us']} µs, already resident {d['resident_us']} µs, "
                     f"unresolved {d['unresolved_us']} µs; prior CTA same launch {d['same_launch']}/{d['segments']}")
    nc = s["no_compute"]
    L.append(f"no_compute: {nc['us']:.1f} µs ({nc['pct'] or 0:.1f}% of path) in {nc['gaps']} gaps, longest "
             f"{nc['longest_us']:.1f} µs")
    if scope := nc.get("scope"):
        L.append(f"  non-loader warp spans: {scope['warp_nodes']} nodes; CTA fallback: {scope['cta_nodes']}. {scope['note']}")
    if s["opaque"]:
        L.append(f"opaque (kernels on the path the map cannot see inside, >= {100 * info.OPAQUE_FRAC:.0f}% of the path; "
                 "CUPTI only: stamp it (Level 1); stamped: add Level 2-3 marks): " + "; ".join(
                     f"{o['kernel']} {o['opaque_us']:.1f} µs ({o['frac']:.1%}{', CUPTI only' if o.get('cupti') else ''})"
                     for o in s["opaque"]))
    else:
        L.append(f"opaque: none at >= {100 * info.OPAQUE_FRAC:.0f}% of the path")
    c = s.get("clock")
    if c and c.get("latency_ns") is not None:
        L.append(f"clock: {c['ranks']} GPUs aligned by one latency {c['latency_ns']:.0f} ns over {c['pairs']} pairs, "
                 f"median |residual| {c['residual_mad_ns']} ns")
    else:
        L.append("clock: no cross-GPU latency fit reported")
    cn = s.get("counters")
    if cn:
        L.append("counters_mean_pct: " + ", ".join(f"{k} {v}" for k, v in cn["step_mean_pct"].items())
                 + f" (pass: {cn['pass']})")
        if cn.get("scope_note"):
            L.append(cn["scope_note"])
        L.extend(f"  {k}: {meaning}" for k, meaning in cn.get("compute_metrics", {}).items())
        partial = [f"{k} {v:g}%" for k, v in cn.get("coverage_pct", {}).items() if v < 100]
        if partial:
            L.append("partial counter coverage: " + ", ".join(partial))
        if cn.get("full_bin_mean"):
            L.append("full-bin device mean: " + ", ".join(
                f"{k} {v:g}%" if v is not None else f"{k} —" for k, v in cn["full_bin_mean"].items()))
        if cn.get("full_bin_pct"):
            L.append("time in full bins after stamp margin: " +
                     ", ".join(f"{k} {v:g}%" for k, v in cn["full_bin_pct"].items()))
        L.extend("counter evidence: " + message for message in cn.get("warnings", []))
    if s.get("overlay"):
        L += overlay.render_text(s["overlay"])
    return "\n".join(L)


def summary(m: Mapping, top: int = 10, fmt: str = "text", hbm_low: float = overlay.HBM_LOW_PCT,
            kernel: Optional[str] = None) -> str:
    import json

    s = summarize(m, top, hbm_low, kernel)
    return json.dumps(s, indent=1, sort_keys=False) if fmt == "json" else render_text(s)

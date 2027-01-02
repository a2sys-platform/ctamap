"""``ctamap comm``: the communication launches of a map as facts (CPU only, from the map document).

For every launch whose kernel stamps ``sent`` / ``received`` (docs/instrumenting-kernels.md "Communication kernels")
the map's builder cut its path work (``comm.split_path``) into

- ``send``: work from its release to ``sent`` (its pushes);
- ``skew``: waiting while the last peer had not sent yet (real lateness of that GPU: ``late`` names it);
- ``transit``: handoff after the last peer sent: transit + poll;
- ``after``: work after ``received`` (reduce, stores, the kernel's end);

and the wait in front of it (its producer on this GPU): ``prodw`` (resident while the producer still worked,
overlapped) and ``handoff_in`` (producer done, not yet released). Per launch the map also carries, over all of its
(CTA, warp) events: how late each GPU sent versus the median GPU (``late_us`` of the latest one), this GPU's median
skew / transit, and the floors (``transit_poll``: the fitted one-way latency incl. the poll, the same for every launch;
``clockfree``: the smallest received - wait over the GPUs, each on its own clock, a lower bound of it).

The map explains the stamped run; the unstamped measurement decides. What a map cannot tell: why the late GPU was
late (open that GPU's map at the same launch: its release vs the others').
"""
from __future__ import annotations

from math import isfinite
from statistics import median
from typing import Mapping, Optional

from . import query as Q

SCHEMA = "ctamap.comm/1"


def _r(v, nd=3):
    return None if v is None else round(float(v), nd)


def _complete_split(segments):
    # split_path omits zero-length waits, but always keeps both work endpoints.
    order = [s.get("part") if s["kind"] == "work" else s["kind"] for s in segments
             if s["kind"] != "wait" and not (s["kind"] == "handoff" and s.get("phase"))]  # other marked waits may lie between
    order = [x for i, x in enumerate(order) if not i or x != order[i - 1]]
    return (order in (["send", "after_receive"], ["send", "skew", "after_receive"],
                      ["send", "handoff", "after_receive"], ["send", "skew", "handoff", "after_receive"])
            and all(a["end"] == b["start"] for a, b in zip(segments, segments[1:])))


def comm_query(m: Mapping, flt=None, by: Optional[str] = None, top: int = 40) -> dict:
    facts = {x["node"]: x for x in (m.get("skew") or []) if isinstance(x, Mapping) and "skew_us" in x}
    comm = m.get("comm") or {}
    clk = comm.get("clock") or m.get("clock") or {}
    nodes = {n["name"]: n for n in m.get("nodes", [])}
    path = m.get("path", [])
    # A builder may emit an empty comm envelope even when no sent/received marks exist.
    # Metadata alone must not turn "unknown" into measured zero (map-audit L29).
    has_marks = any(f.get("skew_us") is not None and f.get("handoff_us") is not None
                    for f in facts.values()) or any(s.get("transit") or s.get("part") == "after_receive"
                                                   for s in path)
    # A launch-level fit does not guarantee that the walked CTA has both marks.
    candidates = set(facts)
    candidates.update(s["node"] for s in path if s.get("transit") or s["kind"] == "skew"
                      or s.get("part") in ("send", "after_receive"))
    rows, parts, excluded = {}, {}, {}
    for s in path:
        nm = s["node"]
        if nm not in candidates:
            continue
        nd = nodes.get(nm) or {}
        if flt is not None and not flt.node(nd or {"name": nm}):
            continue
        d = rows.setdefault(nm, {"name": nm, "kind": nd.get("kind", nm), "op": Q.op_of(nm), "layer": Q.layer_of(nm),
                                 "send": 0.0, "skew": 0.0, "transit": 0.0, "after": 0.0, "handoff_in": 0.0,
                                 "prodw": 0.0, "late": None, "on_path": True})
        dur = float(s["end"]) - float(s["start"])
        if not isfinite(dur):
            excluded[nm] = "nonfinite"
        elif dur < 0:
            excluded[nm] = "inverted"
        if s["kind"] in ("skew", "work", "wait") or s.get("transit") or s["kind"] == "handoff" and s.get("phase"):
            parts.setdefault(nm, {}).setdefault(s.get("cta"), []).append(s)
        if s["kind"] == "skew":
            d["skew"] += dur
            d["late"] = s.get("producer_rank")
        elif s["kind"] == "handoff" and s.get("transit"):
            d["transit"] += dur
            if d["late"] is None:
                d["late"] = s.get("producer_rank")
        elif s["kind"] == "handoff":
            d["handoff_in"] += dur
            d["prodw"] += float(s.get("wait_producer") or 0.0)
            d["producer"] = (s.get("producer") or [None])[0]
        elif s["kind"] == "work":
            part = s.get("part")
            if part not in ("send", "after_receive"):
                excluded.setdefault(nm, "unsplit")
                continue
            d["after" if part == "after_receive" else "send"] += dur
            d["prodw"] += float(s.get("wait_producer") or 0.0)
    out_rows = []
    for nm, d in rows.items():
        if nm not in parts or not all(_complete_split(group) for group in parts[nm].values()):
            excluded.setdefault(nm, "unsplit")
        if nm in excluded:
            continue
        f = facts.get(nm, {})
        fl = f.get("floor") or {}
        out_rows.append({**{k: (_r(v) if isinstance(v, float) else v) for k, v in d.items()},
                         "late_rank": f.get("late_rank"), "late_us": f.get("late_us"),
                         "skew_med_us": f.get("skew_us"), "transit_med_us": f.get("handoff_us"),
                         "wait_med_us": f.get("wait_us"), "spread_us": f.get("spread_us"),
                         "floor_transit_poll_us": fl.get("transit_poll_us"),
                         "floor_clockfree_us": fl.get("clockfree_min_wait_us")})
    span = float(m.get("span_us") or 0.0)
    tot = {k: _r(sum(r[k] for r in out_rows)) for k in ("send", "skew", "transit", "after", "handoff_in", "prodw")}
    tot["launches_on_path"] = len(out_rows)
    tot["pct_of_span"] = _r(100.0 * sum(r["send"] + r["skew"] + r["transit"] + r["after"] + r["handoff_in"]
                                        for r in out_rows) / span, 2) if span else None
    lr = [r["late"] for r in out_rows if r["skew"] > 0 and r["late"] is not None]
    tot["late_rank_counts_on_path"] = {str(k): lr.count(k) for k in sorted(set(lr))}
    out = {"schema": SCHEMA, "map": Q.map_head(m), "units": "us", "model": comm.get("model"),
           "clock": {k: clk.get(k) for k in ("latency_ns", "residual_mad_ns", "pairs", "last_rank_agree",
                                              "clockfree_min_wait_ns", "latency_from_prior") if k in clk},
           "has_comm_marks": has_marks, "totals": tot, "by": by}
    out["path_coverage"] = {"candidates": len(rows), "complete": len(out_rows),
                            "excluded": excluded}
    out["aggregation"] = {
        "totals_and_medians": "selected critical-path CTA/warp for each launch on this GPU",
        "row_med_us": "all recorded CTA/warp events of that launch; a different population",
        "late_rank": "inferred in the stamped run; not evidence of unstamped rank imbalance",
        "floor_fields": "fitted latency and observed clock-free minimum; not proven physical limits",
    }
    if not has_marks or not out_rows:
        out["totals"] = {key: None for key in tot}
        out["rows"], out["n_rows"] = [], 0
        out["warning"] = ("No complete communication path splits; phase totals are unknown." if has_marks else
                          "No sent/received marks: communication phase totals and rank skew are unknown.")
        return out
    if by:
        keyf = {"op": lambda r: r["op"], "kind": lambda r: r["kind"], "layer": lambda r: str(r["layer"]),
                "late": lambda r: str(r["late"])}[by]
        g: dict = {}
        for r in out_rows:
            x = g.setdefault(keyf(r), {"key": keyf(r), "n": 0, **{k: 0.0 for k in ("send", "skew", "transit", "after",
                                                                                  "handoff_in", "prodw")},
                                      "late": []})
            x["n"] += 1
            for k in ("send", "skew", "transit", "after", "handoff_in", "prodw"):
                x[k] += r[k]
            if r["skew"] > 0 and r["late"] is not None:
                x["late"].append(r["late"])
        groups = []
        for x in g.values():
            lt = x.pop("late")
            groups.append({**{k: (_r(v) if isinstance(v, float) else v) for k, v in x.items()},
                           "late_rank_counts": {str(k): lt.count(k) for k in sorted(set(lt))},
                           "per_launch_us": _r((x["send"] + x["skew"] + x["transit"] + x["after"]) / x["n"])})
        groups.sort(key=lambda r: -(r["skew"] + r["transit"] + r["send"] + r["after"]))
        out["groups"] = groups[:top] if top else groups
        out["rows"] = []
    else:
        # rows preserves first appearance on the forward path.
        out["rows"] = out_rows[:top] if top else out_rows
        out["n_rows"] = len(out_rows)
    if out_rows:
        out["medians_us"] = {k: _r(median(r[k] for r in out_rows)) for k in ("send", "skew", "transit", "after")}
    return out


def render(d: Mapping) -> str:
    c = d.get("clock") or {}
    L = [f"schema: {d['schema']}   {Q.map_text(d['map'])}",
         "units: µs on this GPU's critical path. send = release -> sent; skew = waiting while the last peer had not "
         "sent (late = that GPU); transit = handoff after the last peer sent (transit + poll); after = received -> "
         "end; handoff_in / prodw = the wait in front (producer done / producer still working, overlapped)."]
    L.append("aggregation: path totals/medians use selected critical CTAs; *_med_us uses all recorded events. "
             "Do not substitute one population for the other. Rank lateness describes the stamped run only.")
    if not d.get("has_comm_marks"):
        L.append("No sent/received marks: communication phase totals and rank skew are unknown. "
                 "Unsplit communication intervals do not prove useful computation or rank imbalance.")
        return "\n".join(L)
    cov = d.get("path_coverage", {})
    if cov.get("excluded"):
        L.append(f"Complete splits: {cov['complete']}/{cov['candidates']}; incomplete launches excluded.")
    if d["totals"]["send"] is None:
        return "\n".join(L + [d["warning"]])
    us = lambda ns: "-" if ns is None else f"{ns / 1000.0:.3f}"  # noqa: E731
    L.append(f"clock: transit+poll estimate {us(c.get('latency_ns'))} µs (fitted; residual MAD "
             f"{c.get('residual_mad_ns')} ns, {c.get('pairs')} pairs"
             + (", from a prior" if c.get("latency_from_prior") else "") + "); clock-free observed minimum "
             f"{us(c.get('clockfree_min_wait_ns'))} µs (smallest received - wait over GPUs, own clocks); last-GPU "
             f"agreement {c.get('last_rank_agree')}" if d.get("has_comm_marks") else
             f"clock: {us(c.get('latency_ns'))} µs latency of the older per-peer fit (residual MAD "
             f"{c.get('residual_mad_ns')} ns): not a transit floor")
    t = d["totals"]
    L.append(f"totals: {t['launches_on_path']} comm launches on the path ({t['pct_of_span']}% of the span): send "
             f"{t['send']} + skew {t['skew']} + transit {t['transit']} + after {t['after']}; handoff_in "
             f"{t['handoff_in']}; prodw {t['prodw']} (overlapped); late GPU on the path: {t['late_rank_counts_on_path']}")
    if d.get("medians_us"):
        mm = d["medians_us"]
        L.append(f"per launch medians: send {mm['send']} skew {mm['skew']} transit {mm['transit']} after {mm['after']}")
    if d.get("groups"):
        W = Q._w([g["key"] for g in d["groups"]], 6, 40)
        L.append(f"  {'by ' + d['by']:<{W}} {'n':>4} {'send':>8} {'skew':>8} {'transit':>8} {'after':>8} "
                 f"{'hand_in':>8} {'prodw':>8} {'per_launch':>10}  late GPU (launches with skew)")
        for g in d["groups"]:
            L.append(f"  {g['key']:<{W}} {g['n']:>4} {g['send']:>8.2f} {g['skew']:>8.2f} {g['transit']:>8.2f} "
                     f"{g['after']:>8.2f} {g['handoff_in']:>8.2f} {g['prodw']:>8.2f} {g['per_launch_us']:>10.2f}  "
                     f"{g['late_rank_counts']}")
    else:
        rows = d.get("rows", [])
        W = Q._w([r["name"] for r in rows], 8, 40)
        L.append(f"  {'launch':<{W}} {'send':>7} {'skew':>7} {'late':>4} {'transit':>7} {'after':>7} {'hand_in':>7} "
                 f"{'prodw':>7} | all events: {'late_us':>7} {'skew':>6} {'transit':>7} {'floor':>6}")
        for r in rows:
            L.append(f"  {Q._cut(r['name'], W):<{W}} {r['send']:>7.2f} {r['skew']:>7.2f} "
                     f"{('-' if r['late'] is None else str(r['late'])):>4} {r['transit']:>7.2f} {r['after']:>7.2f} "
                     f"{r['handoff_in']:>7.2f} {r['prodw']:>7.2f} |             "
                     f"{Q._f(r['late_us'], '7.2f', 7)} {Q._f(r['skew_med_us'], '6.2f', 6)} "
                     f"{Q._f(r['transit_med_us'], '7.2f', 7)} {Q._f(r['floor_transit_poll_us'], '6.2f', 6)}")
        L += Q._more(d.get("n_rows", 0), len(rows))
    L.append("late_us = how much later than the median GPU the latest GPU sent (median over the launch's events). "
             "Why it was late is on that GPU's map (its release of this launch vs the others').")
    return "\n".join(L)

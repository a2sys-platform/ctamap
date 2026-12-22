"""How much the stamps changed what they measure (the perturbation block of every map, docs/schema.md).

Stamps add instructions, registers and one store per warp, so a stamped kernel can run longer than its normal build,
and a slower kernel shifts everything after it. The map therefore carries, per stamped kernel, its duration with and
without stamps (CUPTI intervals of the same launches in the same setup), the whole-step delta, and the code-generation
delta (registers, local memory / spills, shared memory, occupancy) of the stamped build. Segments of a kernel whose
duration moved by more than ``threshold_pct`` are flagged in ``summary`` and in the viewer.

Rule: never present stamped µs as the decision number; decide on the unstamped measurement.
"""
from __future__ import annotations

from math import isfinite
from statistics import median
from typing import Mapping, Optional, Sequence

DEFAULT_THRESHOLD_PCT = 5.0


def _durations(before, after, *, own=False):
    """Keep the two observed medians, but never infer a matched delta from incomplete samples."""
    def valid(xs):
        values = (float(x) for x in xs if x is not None)
        return [x for x in values if isfinite(x) and (x >= 0 if own else x > 0)]

    groups = [valid(before), valid(after)]
    counts = list(map(len, groups))
    row = {"n": counts}
    for label, xs in zip(("unstamped_us", "stamped_us"), groups):
        row[label] = round(median(xs) / 1000, 3) if xs else None
    if counts != [len(before), len(after)]:
        row["sample_issue"] = "invalid or missing durations"
    elif not all(counts):
        row["sample_issue"] = "missing pass"
    elif counts[0] != counts[1]:
        row["sample_issue"] = "unequal counts"
    else:
        a, b = map(median, groups)
        row["delta_us"] = round((b - a) / 1000, 3)
        if a:
            row["delta_pct"] = round(100 * (b - a) / a, 2)
    return row


def _pair_medians(rows):
    return {f"median_pair_{unit}": median(r[f"median_delta_{unit}"] for r in rows)
            for unit in ("pct", "ns")}


def paired_steps(control_ns: Mapping, measured_ns: Mapping, *, measured_first: Optional[Mapping] = None,
                 control_name: str = "control", measured_name: str = "measured",
                 timing_source: Optional[str] = None) -> dict:
    """Matched repeats keyed by caller-supplied pair ID, each with positive step intervals in ns."""
    if not all(isinstance(name, str) and name.strip() for name in (control_name, measured_name)) or (
            control_name.strip() == measured_name.strip()):
        raise ValueError("give the two conditions distinct nonempty names")
    if timing_source is not None and not (isinstance(timing_source, str) and timing_source.strip()):
        raise ValueError("timing_source must name the clock or capture used for both conditions")
    for group in (control_ns, measured_ns, measured_first or {}):
        for key in group:
            if not ((isinstance(key, str) and key.strip()) or (type(key) is int and abs(key) < 2**53)):
                raise ValueError("pair IDs must be nonempty strings or safe integers; use strings for large IDs")
    if not control_ns or control_ns.keys() != measured_ns.keys():
        raise ValueError("step comparisons require the same nonempty pair IDs")
    if measured_first is not None and (measured_first.keys() != control_ns.keys()
                                       or any(type(v) is not bool for v in measured_first.values())):
        raise ValueError("execution order requires one boolean per pair ID")
    rows = []
    for key, a in control_ns.items():
        b = measured_ns[key]
        if not len(a) or len(a) != len(b) or not all(
                type(x) is int and x > 0
                for seq in (a, b) for x in seq):
            raise ValueError(f"pair {key}: need equal counts of positive integer ns intervals")
        ma, mb = median(a), median(b)
        rows.append({"id": key, "steps": len(a), "control_ns": sum(a), "measured_ns": sum(b),
                     "median_delta_ns": mb - ma, "median_delta_pct": 100 * (mb / ma - 1)})
    total = sum(r["control_ns"] for r in rows)
    measured = sum(r["measured_ns"] for r in rows)
    out = {"control_name": control_name, "measured_name": measured_name,
           "pairs": rows, **_pair_medians(rows),
           "pooled_pct": 100 * (measured / total - 1)}
    if timing_source is not None:
        out["timing_source"] = timing_source.strip()
    if measured_first is not None:
        out["by_order"] = {}
        for r in rows:
            r["first"] = "measured" if measured_first[r["id"]] else "control"
        for first in ("control", "measured"):
            group = [r for r in rows if r["first"] == first]
            if group:
                before = sum(r["control_ns"] for r in group)
                after = sum(r["measured_ns"] for r in group)
                out["by_order"][first] = {"n": len(group), "pooled_pct": 100 * (after / before - 1),
                                          **_pair_medians(group)}
    if len(rows) > 1:
        omitted = [100 * ((measured - r["measured_ns"]) / (total - r["control_ns"]) - 1) for r in rows]
        out["omit_one_pair_pooled_pct"] = [min(omitted), max(omitted)]
    return out


def comparison_lines(pert):
    yield from paired_lines((pert or {}).get("step_comparisons"))


def _median_change(row):
    absolute = f" ({row['median_pair_ns'] / 1000:+.3f} µs)" if "median_pair_ns" in row else ""
    return f"{row['median_pair_pct']:+.3f}%" + absolute


def paired_lines(comparisons):
    for label, row in (comparisons or {}).items():
        bounds = row.get("omit_one_pair_pooled_pct")
        order = row.get("by_order", {})
        names = {k: row.get(k + "_name", k) for k in ("control", "measured")}
        split = ", ".join(f"{names[k]} first {_median_change(v)} (n={v['n']})"
                          + (f" total {v['pooled_pct']:+.3f}%" if "pooled_pct" in v else "")
                          for k, v in order.items())
        if "control_name" in row:
            label = f"{label} · {names['control']} → {names['measured']}"
        if row.get("timing_source"):
            label += f" [{row['timing_source']}]"
        count = sum(r["steps"] for r in row["pairs"])
        before, after = (sum(r[k] for r in row["pairs"]) / count / 1000 for k in ("control_ns", "measured_ns"))
        yield (f"{label} ({len(row['pairs'])} pairs): {count} observations per condition, mean {before:.3f} → {after:.3f} µs, "
               f"median of pair median changes {_median_change(row)}, "
               f"total time {row['pooled_pct']:+.3f}%" +
               (f"; total omitting one pair {bounds[0]:+.3f}% to {bounds[1]:+.3f}% (not a CI)" if bounds else "")
               + (f"; pair medians by order: {split}" if split else "")
               + ("; only one order observed" if len(order) == 1 else ""))


def compare(unstamped: Mapping[str, Sequence[float]], stamped: Mapping[str, Sequence[float]],
            step_unstamped: Sequence[float] = (), step_stamped: Sequence[float] = (),
            stamped_kernels: Optional[Sequence[str]] = None, threshold_pct: float = DEFAULT_THRESHOLD_PCT,
            codegen: Optional[Mapping[str, Mapping]] = None, own_unstamped: Optional[Mapping] = None,
            own_stamped: Optional[Mapping] = None) -> dict:
    """``unstamped`` / ``stamped``: kernel name -> durations (ns) over repeats of the same step; ``step_*``: step
    times (ns, e.g. first kernel start to last kernel end, or host wall per replay). ``stamped_kernels``: the kernels
    that ran their stamped build (the others ran their normal build in both passes: their delta is the noise floor).
    ``codegen``: kernel -> ``codegen.compare`` result. ``own_*``: durations after the producer finished
    (``cupti.own_durations``); when given, a kernel is flagged on its own-time delta (a PDL consumer's plain duration
    includes its resident wait, which moves with the producer)."""
    sk = set(stamped_kernels) if stamped_kernels is not None else set(stamped)
    kern = {}
    flagged = []
    noise = []
    for k in sorted(set(unstamped) | set(stamped)):
        row = _durations(unstamped.get(k, ()), stamped.get(k, ()))
        row["stamped"] = k in sk
        if k in (own_unstamped or {}) or k in (own_stamped or {}):
            own = _durations((own_unstamped or {}).get(k, ()), (own_stamped or {}).get(k, ()), own=True)
            if "sample_issue" not in own:
                if "sample_issue" in row or own["n"] != row["n"]:
                    own["sample_issue"] = "not matched to launch durations"
                    own.pop("delta_us", None)
                    own.pop("delta_pct", None)
                elif "delta_pct" not in own:
                    own["sample_issue"] = "zero baseline; percentage undefined"
            row.update(("own_" + name, value) for name, value in own.items())
        if "delta_pct" in row and "own_sample_issue" not in row:
            if k in sk:
                row["flag"] = abs(row.get("own_delta_pct", row["delta_pct"])) > threshold_pct
                if row["flag"]:
                    row["flag_reasons"] = ["own_delta_pct" if "own_delta_pct" in row else "delta_pct"]
                    flagged.append(k)
            else:
                noise.append(abs(row["delta_pct"]))
        if codegen and k in codegen:
            row["codegen"] = dict(codegen[k])
            if codegen[k].get("occupancy_changed"):
                row.setdefault("flag_reasons", []).append("occupancy_changed")
                row["flag"] = True
                if k not in flagged:
                    flagged.append(k)
        kern[k] = row
    step = _durations(step_unstamped, step_stamped)
    return {"threshold_pct": threshold_pct, "step": step, "kernels": kern, "flagged": flagged,
            "unstamped_noise_pct": round(median(noise), 2) if noise else None,
            "note": "decide on step.unstamped_us; stamped times explain only"}


def timing_key(node: Mapping, pert: Mapping):
    """Per-launch measurements take precedence over shared symbol or kind rows."""
    from .info import kernel_of

    keys = (node["name"], kernel_of(node), node.get("kind"))
    kernels = pert.get("kernels") or {}
    flags = pert.get("flagged") or ()
    return next((k for k in keys if k is not None and (k in kernels or k in flags)), None)


def flagged_kinds(m: Mapping) -> set:
    """Node names flagged by their most specific timing record."""
    p = m.get("perturbation") or {}
    fl = set(p.get("flagged") or [])
    return {n["name"] for n in m.get("nodes", []) if timing_key(n, p) in fl} if fl else set()

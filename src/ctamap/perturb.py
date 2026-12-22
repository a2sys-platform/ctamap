"""How much the stamps changed what they measure (the perturbation block of every map, docs/schema.md).

Stamps add instructions, registers and one store per warp, so a stamped kernel can run longer than its normal build,
and a slower kernel shifts everything after it. The map therefore carries, per stamped kernel, its duration with and
without stamps (CUPTI intervals of the same launches in the same setup), the whole-step delta, and the code-generation
delta (registers, local memory / spills, shared memory, occupancy) of the stamped build. Segments of a kernel whose
duration moved by more than ``threshold_pct`` are flagged in ``summary`` and in the viewer.

Rule: never present stamped µs as the decision number; decide on the unstamped measurement.
"""
from __future__ import annotations

from statistics import median
from typing import Mapping, Optional, Sequence

DEFAULT_THRESHOLD_PCT = 5.0


def _med(xs) -> Optional[float]:
    xs = [float(x) for x in xs if x is not None]
    return float(median(xs)) if xs else None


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
        a, b = _med(unstamped.get(k, ())), _med(stamped.get(k, ()))
        row = {"stamped": k in sk, "unstamped_us": None if a is None else round(a / 1000.0, 3),
               "stamped_us": None if b is None else round(b / 1000.0, 3), "n": [len(unstamped.get(k, ())),
                                                                             len(stamped.get(k, ()))]}
        oa = _med((own_unstamped or {}).get(k, ()))
        ob = _med((own_stamped or {}).get(k, ()))
        if oa and ob is not None:
            row["own_unstamped_us"] = round(oa / 1000.0, 3)
            row["own_stamped_us"] = round(ob / 1000.0, 3)
            row["own_delta_pct"] = round(100.0 * (ob - oa) / oa, 2)
        if a and b is not None:
            row["delta_us"] = round((b - a) / 1000.0, 3)
            row["delta_pct"] = round(100.0 * (b - a) / a, 2)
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
    a, b = _med(step_unstamped), _med(step_stamped)
    step = {"unstamped_us": None if a is None else round(a / 1000.0, 3),
            "stamped_us": None if b is None else round(b / 1000.0, 3), "n": [len(step_unstamped), len(step_stamped)]}
    if a and b is not None:
        step["delta_us"] = round((b - a) / 1000.0, 3)
        step["delta_pct"] = round(100.0 * (b - a) / a, 2)
    return {"threshold_pct": threshold_pct, "step": step, "kernels": kern, "flagged": flagged,
            "unstamped_noise_pct": round(median(noise), 2) if noise else None,
            "note": "decide on step.unstamped_us; stamped times explain only"}


def flagged_kinds(m: Mapping) -> set:
    """Node names whose kernel is flagged in the map's perturbation block (matched by node name or kind)."""
    p = m.get("perturbation") or {}
    fl = set(p.get("flagged", []))
    return {n["name"] for n in m.get("nodes", []) if n["name"] in fl or n.get("kind") in fl}

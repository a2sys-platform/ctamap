"""Made-up stamps of the cases, to rehearse the benchmark without a GPU. They follow a simple timeline, so a right answer here
only shows that the tool and the questions work on maps of this shape; it says nothing about real kernels."""

from __future__ import annotations

import random
import sys
from pathlib import Path

import cases

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
import synth  # noqa: E402

from ctamap.build import build_map  # noqa: E402
from ctamap.codegen import compare  # noqa: E402
from ctamap.record import Layout  # noqa: E402

PEAK = 2.6e12


def simulate(q, seed=0, beside=4.4):
    """(map, {launch: (start, end) us}) of one step. ``beside``: how much slower a block runs beside ``stats``; measured on an H100: 4.4 times (c04)."""
    rng = random.Random(seed)
    j = lambda v, r=0.03: v * (1 + rng.uniform(-r, r))  # noqa: E731
    elements = (
        int((q["update"] - 1.2) * 1e-6 * PEAK / cases.BYTES)
        if q["update"] > 10
        else int(q["update"] * 1e-6 * 0.7 * PEAK / cases.BYTES)
    )
    lay, rows = Layout(tuple(cases.slots(q, elements))), {}
    at = {s.name: i for i, s in enumerate(lay.slots)}

    def put(name, c, start, waited, end, **ph):
        names = lay.slots[at[name]].all_phases
        us = lambda t: int(round(t * 1000 / 32)) * 32  # the timer's steps  # noqa: E731
        rows[at[name], c] = {
            "sm": c % cases.SM,
            "warps": {
                0: {
                    "start": us(start),
                    "waited": None if waited is None else us(waited),
                    "end": us(end),
                    "phases": {names.index(k): us(t) for k, t in ph.items()},
                }
            },
        }
        return end

    half = cases.SM // 2
    stats = [(s := 0.2 + 0.01 * c, s + j(q["stats"])) for c in range(half)]
    for c, (s, e) in enumerate(stats):
        put("stats", c, s, s + 0.05, e + 0.05, work=e)
    slow = lambda c, t: beside if c < half and stats[c][1] > t + 5 else 1.0  # noqa: E731
    if q["fused"]:
        ends = []
        for c in range(cases.SM):
            s = 0.5 + 0.008 * c
            m = s + j(q["embed"])
            ends.append(put("embed_blend", c, s, s + 0.05, m + 0.5, mix=m, store=m + 0.4))
        end, s0 = max(ends), max(ends) + 1.3
    else:
        outs = []
        for c in range(cases.SM):
            s = 0.5 + 0.008 * c
            outs.append(o := s + j(q["embed"]) * slow(c, s))
            put("embed", c, s, s + 0.05, o + q["after"] + 0.1, out=o, tail=o + q["after"])
        ready, begin = max(outs), 2.0
        nap = q["nap_ns"] / 1000
        rest, mixed = {}, {}
        for c in range(cases.SM):
            s = begin + 0.008 * c
            w = s + (int((ready - s) / nap) + 1) * nap + 0.5 if nap > 1 else ready + 0.5 + rng.uniform(0, 0.1)
            t = w + j(q["table"])
            f = t + j(0.8)
            mixed[c] = f + j(q["mix"] + q["slope"] * c / cases.SM)
            rest[c] = (s, w, t, f)
        reply, ends = mixed[0] + 0.1 + q["reply"] + 0.5, []
        for c, (s, w, t, f) in rest.items():
            m = mixed[c]
            got = max(m + 0.15, reply if c == 0 else 0)
            ends.append(
                put(
                    "blend",
                    c,
                    s,
                    None,
                    got + 0.5,
                    wait_ready=w,
                    table=t,
                    fetch=f,
                    mix=m,
                    sent=m + 0.1,
                    received=got,
                    store=got + 0.4,
                )
            )
        end, s0 = max(ends), 3.5
    ends = []
    for c in range(cases.SM):
        s = s0 + 0.008 * c
        p = s + j(q["prep"])
        w = max(p, end + 0.6) + 0.05
        ends.append(put("scale", c, s, w, w + (d := j(q["work"])) + 0.05, prep=p, work=w + d))
    t = max(ends) + 1.2
    ends = [
        put("update", c, s := t + 0.002 * c, s + 0.05, s + (d := j(q["update"], 0.02)) + 0.05, stream=s + d)
        for c in range(cases.MOVERS)
    ]
    v0 = max(ends) + 1.2
    v1 = v0 + q["vendor"]
    t = v1 + 1.2
    for c in range(cases.SM):
        s = t + 0.008 * c
        put("project", c, s, s + 0.05, s + 1.1 + (d := j(q["project"])), load=s + 1.0, products=s + 1.0 + d)
    row = lambda regs, spill: {
        "regs": regs,
        "spill_stores": spill,
        "spill_loads": spill,
        "static_smem": 1024,
        "occupancy": 4,
    }  # noqa: E731
    code = {k: compare(row(60, 0), row(64, 0)) for k in at if k != "vendor"}
    if "blend" in code and q["live"] > 200:
        code["blend"] = compare(row(255, 436), row(255, 444))
    if not q["plain"]:
        why = {
            "wgmma_serialized": "non wgmma instructions defining accumulator registers of a wgmma between start and end of the pipeline stage"
        }
        code["project"] = compare({**row(60, 0), **why}, {**row(64, 0), **why})
    times = {"vendor": (v0, v1)}
    for (i, _), r in rows.items():
        r, name = r["warps"][0], lay.slots[i].name
        a, b = times.get(name, (1e9, 0))
        times[name] = (min(a, r["start"] / 1000), max(b, r["end"] / 1000))
    m = build_map(
        lay,
        synth.ctamap1(lay, rows),
        cases.graph(q),
        perturbation={"kernels": {k: {"codegen": c} for k, c in code.items()}},
        cupti={k: (synth.BASE + int(a * 1000), synth.BASE + int(b * 1000)) for k, (a, b) in times.items()},
        meta={"peak": {"bytes_per_s": PEAK, "source": "measured (a plain copy)"}},
    )
    return m, times


def main(out, repeats=3):
    import material

    for name in cases.CASES:
        for r in range(repeats):
            now, before = cases.quantities(name, r)
            maps, times, text = {}, {}, {}
            for k, q, seed in (
                ("map", now, r),
                ("same", now, 100 + r),
                ("prev", before, 200 + r),
                ("same_prev", before, 300 + r),
            ):
                if q:
                    maps[k], times[k] = simulate(q, seed)
                    count = {x: round(v * 300) for x, v in q.items() if x not in ("nap_ns", "live", "plain", "fused")}
                    count["update"] = sum(n.get("needs", {}).get("bytes", 0) for n in maps[k]["nodes"]) // cases.BYTES
                    count["project"] = round(q["project"] * 12)
                    text[k] = cases.launch_text(q, count)
            for k in ("same", "same_prev"):
                times.pop(k, None), text.pop(k, None)
            text["compiler"] = material.compiler(maps["map"])
            material.save(Path(out) / name / str(r), maps, times, text)


if __name__ == "__main__":
    main(sys.argv[1])

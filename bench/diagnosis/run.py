"""Maps of all cases on a GPU, and the tool test.   python run.py OUT [REPEATS]"""

import json
import sys
from pathlib import Path

import cases
import device
import material
import tool


def main(out, repeats=3):
    out = Path(out)
    (out / "maps").mkdir(parents=True, exist_ok=True)
    g = device.Gpu()
    print(json.dumps(g.calibrate(), indent=1), flush=True)
    faults = {}
    for name in cases.CASES:
        for r in range(repeats):
            now, before = cases.quantities(name, r)
            for q in filter(None, (before, now)):
                for _ in range(5):  # warm up both builds
                    g.step(q, g.count(q), "normal")
                    g.map(q, g.count(q))
            maps = {"map": g.map(now, g.count(now)), "same": g.map(now, g.count(now))}
            times, text = {"map": g.step(now, g.count(now), "normal")}, {"map": cases.launch_text(now, g.count(now))}
            if before:
                maps["prev"], times["prev"] = g.map(before, g.count(before)), g.step(before, g.count(before), "normal")
                text["prev"] = cases.launch_text(before, g.count(before))
            zero = {k: min(a for a, _ in t.values()) for k, t in times.items()}
            material.save(
                out / "maps" / name / str(r),
                maps,
                {
                    k: {n: ((a - zero[k]) / 1000, (b - zero[k]) / 1000) for n, (a, b) in t.items()}
                    for k, t in times.items()
                },
                text,
            )
        code = {k: v["codegen"] for k, v in maps["map"]["perturbation"]["kernels"].items()}
        faults[name] = {
            k: {f: v.get(f) for f in ("regs", "spill_stores", "spill_loads", "wgmma_serialized", "occupancy")}
            for k, v in code.items()
        }
        print(name, maps["map"]["span_us"], json.dumps(faults[name]), flush=True)
    (out / "code.json").write_text(json.dumps(faults, indent=1))
    (out / "project.log").write_text("\n".join(k.log for key, k in g.made.items() if key[0] in ("project", "blend")))
    tool.main(out / "maps", out / "tool.json")


if __name__ == "__main__":
    main(sys.argv[1], *map(int, sys.argv[2:]))

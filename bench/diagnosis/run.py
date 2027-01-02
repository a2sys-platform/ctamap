"""Maps of all cases on a GPU, and the tool test.   python run.py OUT [REPEATS]"""

import json
import sys
from pathlib import Path
from statistics import median

import cases
import device
import material
import tool


def on_path(m):
    out = {}
    for s in m["path"]:
        out[s["node"]] = out.get(s["node"], 0.0) + s["end"] - s["start"]
    return out


def problems(name, g, q, m, prev=None):
    """Why this map does not hold the fault that the case is about. Read from block times, not from ``ctamap diagnose``."""
    out, r = [], g.rate
    ctas = {n["name"]: n["ctas"] for n in m["nodes"]}
    begin, end = ({k: f(c[i] for c in v) for k, v in ctas.items()} for f, i in ((median, 2), (max, 5)))
    if not q["fused"]:
        if begin["blend"] > end["embed"] - 0.5 * q["embed"]:
            out.append("blend did not start while embed ran")
        if begin["scale"] > end["blend"] - 0.5 * q["mix"]:
            out.append("scale did not start while blend ran")
    path = on_path(m)
    top, want = max(path, key=path.get), cases.CASES[name]["launch"]
    if top != want:
        out.append(
            f"the largest part of the path is {top} ({path[top]:.1f} us), not {want} ({path.get(want, 0):.1f} us)"
        )
    code = m["perturbation"]["kernels"]
    if name == "c01":
        slower = r["project", 0] / r["project"]
        if slower < 1.3 or not code["project"]["codegen"].get("wgmma_serialized"):
            out.append(f"not serialized, or it costs little: {slower:.2f} times the good build")
    if name == "c02":
        slower = (r["mix", 320] / 320) / (r["mix", 48] / 48)
        if slower < 1.3 or not (code["blend"]["codegen"].get("spill_stores") or [0])[0]:
            out.append(f"not spilled, or it costs little: {slower:.2f} times the time per value of the good build")
    if name == "c04":
        beside = {c[1] for c in ctas["stats"]}
        took = {True: [], False: []}
        for c in ctas["embed"]:
            took[c[1] in beside].append(c[5] - c[3])
        if min(map(len, took.values())) < 8 or median(took[True]) < 1.3 * median(took[False]):
            out.append(
                f"{len(took[True])} of {cases.SM} blocks of embed sit beside stats, or they are not slower there"
            )
    if want in (
        "embed",
        "blend",
        "scale",
    ):  # the scheduler sometimes puts two blocks of one launch on an SM and leaves another SM out
        sms = [c[1] for c in ctas[want]]
        took = {k: [c[5] - c[2] for c in ctas[want] if (sms.count(c[1]) > 1) == k] for k in (True, False)}
        if took[True] and median(took[True]) > 1.15 * median(took[False]):
            out.append(f"{len(took[True])} blocks of {want} share an SM with another one of it and are slower")
    if name == "c06":
        asleep = sum(
            s["end"] - s["start"] for s in m["path"] if s["node"] == "blend" and s.get("phase") == "wait_ready"
        )
        if asleep < 0.5 * path.get("blend", 0):
            out.append(f"blend saw the flag {asleep:.1f} us late: less than half of its part of the path")
    if name == "c08":
        c, need = ctas["update"], next(n["needs"]["bytes"] for n in m["nodes"] if n["name"] == "update")
        over = (end["update"] - min(x[3] for x in c)) / (need / g.peak * 1e6)
        if not 0.9 <= over <= 1.12:
            out.append(f"update took {over:.2f} times what the copy's bandwidth allows: it is not at the limit")
    if name == "c10" and on_path(prev).get("scale", 0) > path["scale"] - 0.5 * q["prep"]:
        out.append("the preparation of scale was not hidden before the last change")
    return out


def main(out, repeats=3):
    out = Path(out)
    (out / "maps").mkdir(parents=True, exist_ok=True)
    g = device.Gpu()
    print(json.dumps(g.calibrate(), indent=1), flush=True)
    faults, bad = {}, {}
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
                maps["same_prev"] = g.map(before, g.count(before))
                text["prev"] = cases.launch_text(before, g.count(before))
            text["compiler"] = material.compiler(maps["map"])
            if why := problems(name, g, now, maps["map"], maps.get("prev")):
                bad[f"{name} {r}"] = why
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
    (out / "problems.json").write_text(json.dumps(bad, indent=1))
    print("cases without their fault:", json.dumps(bad, indent=1))
    (out / "code.json").write_text(json.dumps(faults, indent=1))
    (out / "project.log").write_text("\n".join(k.log for key, k in g.made.items() if key[0] in ("project", "blend")))
    tool.main(out / "maps", out / "tool.json")


if __name__ == "__main__":
    main(sys.argv[1], *map(int, sys.argv[2:]))

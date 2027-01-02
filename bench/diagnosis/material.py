"""One folder per case and repeat: the map, the step before (c10), both mapped again for the noise, and the plain build's kernel times."""

from __future__ import annotations

import json
from pathlib import Path

import cases  # noqa: F401  (first: it puts this tree's ctamap on the path)

from ctamap import diagnose, mapjson, summary
from ctamap.codegen import strip_source

HERE = Path(__file__).resolve().parent


def save(folder, maps, times, text):
    """``maps``: {"map", "same", "prev"?, "same_prev"?}; ``times`` and ``text``: {"map", "prev"?}."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for k, m in maps.items():
        mapjson.save(m, str(folder / f"{k}.json.gz"))
    (folder / "times.json").write_text(
        json.dumps({k: {n: [round(a, 2), round(b, 2)] for n, (a, b) in t.items()} for k, t in times.items()})
    )
    (folder / "launches.json").write_text(json.dumps(text))


def load(folder):
    folder = Path(folder)
    maps = {
        k: mapjson.load(str(p)) for k in ("map", "same", "prev", "same_prev") if (p := folder / f"{k}.json.gz").exists()
    }
    return maps, json.loads((folder / "times.json").read_text()), json.loads((folder / "launches.json").read_text())


def diagnosis(maps) -> dict:
    return diagnose.diagnose(
        maps["map"],
        prev=maps.get("prev"),
        same=[maps["same"]],
        same_prev=[maps["same_prev"]] if "same_prev" in maps else [],
    )


def compiler(m) -> str:
    """What the compiler says about the builds without marks. Both arms get it: one needs no map for it."""
    out = []
    for name, k in m["perturbation"]["kernels"].items():
        c = {f: v[0] for f, v in k["codegen"].items() if isinstance(v, list)}
        spill = max(c.get("spill_stores") or 0, c.get("spill_loads") or 0)
        out.append(
            f"{name}: {c.get('regs')} registers, {spill} bytes spilled per thread"
            + (
                f"; wgmma instructions are serialized due to {c['wgmma_serialized']}"
                if c.get("wgmma_serialized")
                else ""
            )
        )
    return "\n".join(out)


def _table(t):
    return "\n".join(
        f"{n:<12} start {a:8.2f}  end {b:8.2f}  duration {b - a:7.2f} us"
        for n, (a, b) in sorted(t.items(), key=lambda kv: kv[1])
    )


def shown(folder, with_map: bool) -> str:
    """What a reader gets. Without the map: the source without marks, and the kernel times that CUPTI gives for the plain build."""
    maps, times, text = load(folder)
    src = (HERE / "step.cu").read_text()
    parts = [
        "# Kernels (step.cu)\n"
        + (src if with_map else strip_source(src).replace(" Every mark is one line that begins with CTAMAP_.", "")),
        "# Launches of the step, in the order of the host\n" + text["map"],
    ]
    parts.append("# Messages of the compiler\n" + text["compiler"])
    if "prev" in maps:
        parts.append("# Launches of the version before the last change\n" + text["prev"])
    parts.append(
        "`vendor` is a library's kernel: its source is not available. `blend` exchanges data with another GPU, which is not recorded here."
    )
    if with_map:
        d = diagnosis(maps)
        guide = (HERE.parents[1] / "docs/agent-guide.md").read_text()
        parts += [
            "# How to read `ctamap diagnose`\n" + guide.split("## Reading `diagnose`")[1].split("\n## ")[0].strip(),
            "# Output of `ctamap diagnose`\n" + diagnose.render_text(d),
            "# Output of `ctamap summary`\n" + summary.summary(maps["map"]),
        ]
    else:
        parts.append("# Kernel times from CUPTI\n" + _table(times["map"]))
        if "prev" in times:
            parts.append("# Kernel times from CUPTI, version before the last change\n" + _table(times["prev"]))
    return "\n\n".join(parts)

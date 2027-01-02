"""The second part: readers without any tool get the material of one case and answer from closed lists.

    python ask.py MATERIAL OUT.json --model MODEL [--repeats 3] [--only c01,c02] [--arms map,times]

Arm ``map``: the source with marks and the output of ctamap. Arm ``times`` (the control): the same source without marks and the
kernel times of CUPTI. Every question goes to a new process in an empty folder, without tools, settings or memory."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cases
import material
import score

SYSTEM = "You analyse the performance of GPU kernels. Answer only from the material you are given."


def question(shown: str, phases) -> str:
    lists = [
        f"{title}:\n" + "\n".join(f"- {k}: {v}" for k, v in d.items())
        for title, d in (("Causes", cases.CAUSES), ("Directions", cases.DIRECTIONS))
    ]
    return (
        f"{shown}\n\n# Question\nThe step must get shorter. Take the largest single piece of time on its critical path. Say in which launch it is"
        f"{' and in which phase (the name of the phase, or null)' if phases else ''}, why it takes that long, and which kind of change fits. "
        "Say how sure you are: certain, likely or guess.\n\n"
        + "\n\n".join(lists)
        + '\n\nThink first, then end with one line of JSON: {"launch": "...", "phase": '
        + ('"..." or null' if phases else "null")
        + ', "cause": "...", "direction": "...", "certainty": "certain" | "likely" | "guess"}'
    )


def ask(text: str, model: str) -> dict:
    try:
        return _ask(text, model)
    except subprocess.TimeoutExpired:
        return {"said": None, "error": "no answer in 15 minutes"}


def _ask(text: str, model: str) -> dict:
    with tempfile.TemporaryDirectory() as empty:
        p = subprocess.run(
            [
                "claude",
                "-p",
                "--model",
                model,
                "--tools",
                "",
                "--setting-sources",
                "",
                "--strict-mcp-config",
                "--system-prompt",
                SYSTEM,
                "--no-session-persistence",
                "--output-format",
                "json",
            ],
            input=text,
            capture_output=True,
            text=True,
            cwd=empty,
            timeout=900,
        )
    try:
        d = json.loads(p.stdout)
        said = d["result"]
        row = json.loads(re.findall(r"\{[^{}]*\"launch\"[^{}]*\}", said)[-1])
        return {"said": row, "text": said, "usd": d.get("total_cost_usd"), "model": sorted(d.get("modelUsage") or {})}
    except (ValueError, KeyError, IndexError) as e:
        return {"said": None, "error": f"{type(e).__name__}: {p.stdout[-500:]} {p.stderr[-500:]}"}


def table(rows) -> dict:
    out = {}
    for arm in sorted({r["arm"] for r in rows}):
        mine = [r for r in rows if r["arm"] == arm]  # no answer counts as a wrong one
        n = len(mine)
        per = {
            c: f"{sum(r['score']['right'] for r in mine if r['case'] == c)}/{sum(r['case'] == c for r in mine)}"
            for c in sorted({r["case"] for r in mine})
        }
        share = (
            {
                k: round(sum(r["score"][k] for r in mine) / n, 3)
                for k in ("right", "launch", "phase", "cause", "direction")
            }
            if n
            else {}
        )
        bad = sum(r["score"]["certain_and_wrong"] for r in mine)
        out[arm] = {
            "answers": n,
            "no_answer": sum(not r.get("said") for r in mine),
            **share,
            "certain_and_wrong": bad,
            "per_case": per,
            "passed": bool(n) and share["right"] >= score.PASS and bad == 0,
        }
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("material")
    p.add_argument("out")
    p.add_argument("--model", required=True)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--only", default="")
    p.add_argument("--arms", default="map,times")
    p.add_argument("--jobs", type=int, default=6)
    a = p.parse_args()
    todo = [
        (c, r, arm)
        for c in cases.CASES
        if not a.only or c in a.only.split(",")
        for r in range(a.repeats)
        for arm in a.arms.split(",")
    ]

    def one(x):
        c, r, arm = x
        row = {
            "case": c,
            "repeat": r,
            "arm": arm,
            **ask(question(material.shown(Path(a.material) / c / str(r), arm == "map"), arm == "map"), a.model),
        }
        row["score"] = score.score(cases.CASES[c], row["said"] or {})
        return row

    with ThreadPoolExecutor(a.jobs) as pool:
        rows = list(pool.map(one, todo))
    done = {"model": a.model, "table": table(rows), "usd": round(sum(r.get("usd") or 0 for r in rows), 2), "rows": rows}
    Path(a.out).write_text(json.dumps(done, indent=1))
    print(json.dumps({k: done[k] for k in ("model", "usd", "table")}, indent=1))


if __name__ == "__main__":
    main()

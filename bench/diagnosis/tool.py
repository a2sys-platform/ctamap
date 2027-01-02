"""The first part: does the first item of ``ctamap diagnose`` name the right place, cause and direction, without a reader?

python tool.py MATERIAL [OUT.json]"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cases
import material
import score


def main(root, out=None):
    rows = []
    for name, c in cases.CASES.items():
        for folder in sorted((Path(root) / name).iterdir()):
            said = score.tool_says(material.diagnosis(material.load(folder)[0]))
            rows.append({"case": name, "repeat": folder.name, "said": said, **score.score(c, said)})
    for r in rows:
        print(r["case"], r["repeat"], "right" if r["right"] and r["phase"] else "WRONG", json.dumps(r["said"]))
    print(
        f"{sum(r['right'] for r in rows)} of {len(rows)} right; {sum(r['certain_and_wrong'] for r in rows)} wrong directions called certain"
    )
    if out:
        Path(out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])

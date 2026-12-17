"""PNG of a map for reports. Two renderers:

- ``browser`` (default when Chrome / Chromium / Edge is found): screenshots the interactive viewer headless, so the
  PNG is exactly what the viewer shows (``CTAMAP_BROWSER`` = path to the browser binary);
- ``matplotlib`` (``pip install ctamap[png]``): a static drawing of the same elements, for machines without a browser.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from typing import Mapping, Optional

from . import info as MI
from .view import _color, render_html

BROWSERS = ("google-chrome", "chromium", "chromium-browser", "microsoft-edge",
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            "/Applications/Chromium.app/Contents/MacOS/Chromium",
            "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge")


def find_browser() -> Optional[str]:
    if os.environ.get("CTAMAP_BROWSER"):
        return os.environ["CTAMAP_BROWSER"]
    for b in BROWSERS:
        p = shutil.which(b) or (b if os.path.isabs(b) and os.path.exists(b) else None)
        if p:
            return p
    return None


def browser_png(m: Mapping, out: str, title: str = "ctamap", width: int = 1600, height: int = 1100,
                window: Optional[tuple] = None, tracks: int = 4, html: Optional[str] = None) -> str:
    b = find_browser()
    if not b:
        raise RuntimeError("no Chrome/Chromium/Edge found (set CTAMAP_BROWSER) - use --renderer matplotlib")
    with tempfile.TemporaryDirectory() as d:
        page = os.path.join(d, "map.html")
        with open(page, "w") as f:
            f.write(html or render_html(m, title=title, window=window, tracks=tracks))
        cmd = [b, "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--window-size={width},{height}",
               f"--screenshot={os.path.abspath(out)}", "--virtual-time-budget=4000", "file://" + page]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if not os.path.exists(out):
            raise RuntimeError(f"browser screenshot failed: {p.stderr[-800:]}")
    return out


def matplotlib_png(m: Mapping, out: str, title: str = "ctamap", window: Optional[tuple] = None, tracks: int = 4,
                   dpi: int = 150) -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    span = float(m.get("span_us") or 0.0)
    t0, t1 = window if window else (0.0, span)
    cnt = m.get("counters") or {}
    nstrip = len(cnt.get("labels", []))
    fig, axes = plt.subplots(1 + (1 if nstrip else 0), 1, figsize=(16, 6 + 0.35 * nstrip), sharex=True,
                             gridspec_kw={"height_ratios": [6] + ([0.35 * nstrip] if nstrip else [])})
    ax = axes[0] if nstrip else axes
    if not nstrip:
        axes = [ax]
    names = {n["name"]: i for i, n in enumerate(m["nodes"])}
    for a, b in MI.compute_gaps(m)["gaps"]:
        ax.axvspan(a, b, color="#ffbf00", alpha=0.28, lw=0)
    rowy = {}
    for i, n in enumerate(m["nodes"]):
        if not n.get("ctas"):
            continue
        y0 = (i % tracks) * 8
        col = _color(n.get("kind", n["name"]))
        for k, j in enumerate(MI.cta_jobs(n)[:6]):
            y = y0 + k * 1.2
            ax.add_patch(Rectangle((j["first_waited"], y), j["last_end"] - j["first_waited"], 1.0, color=col,
                                   alpha=0.35, lw=0))
            for c in j["ids"]:
                rowy.setdefault((n["name"], c), y)
    for s in m.get("path", []):
        y = rowy.get((s["node"], s["cta"]))
        if y is None:
            continue
        a, b = s["start"], s["end"]
        if s.get("wait_producer"):
            ax.add_patch(Rectangle((a - s["wait_producer"], y), s["wait_producer"], 1.0, fill=False, hatch="////",
                                   color="#999", lw=0))
        if s["kind"] == "work":
            ax.add_patch(Rectangle((a, y), b - a, 1.0, color=_color(m["nodes"][names[s["node"]]].get("kind", "")),
                                   lw=0))
            ax.add_patch(Rectangle((a, y), b - a, 1.0, fill=False, ec="#d62728", lw=0.8))
        else:
            c = {"handoff": "#f28e2b", "slot": "#8e44ad", "launch": "#555"}.get(s["kind"], "#ccc")
            ax.add_patch(Rectangle((a, y), b - a, 1.0, fill=False, hatch="////", ec=c, lw=0.5))
        if window and (b - a) > (t1 - t0) / 40:
            ax.text((a + b) / 2, y + 1.15, f"{b - a:.1f}", color="#d62728", fontsize=6, ha="center")
    ax.set_xlim(t0, t1)
    ax.set_ylim(-1, tracks * 8)
    ax.invert_yaxis()
    ax.set_yticks([])
    tot = m.get("totals_us", {})
    ax.set_title(f"{title}\nwalked path {span:.1f} µs = " + " + ".join(
        f"{k} {v:.1f}" for k, v in tot.items() if k != "wait_producer") + " µs; stamped: explains only, the "
        "unstamped measurement decides", fontsize=9, loc="left")
    if nstrip:
        sx = axes[1]
        for i, lab in enumerate(cnt["labels"]):
            for smp in cnt["samples"]:
                v = smp[2 + i]
                if v is None:
                    continue
                sx.add_patch(Rectangle((smp[0], i), smp[1] - smp[0], max(0.0, min(100.0, v)) / 100.0 * 0.9,
                                       color=_color(lab), lw=0))
        sx.set_ylim(0, nstrip)
        sx.set_yticks([i + 0.45 for i in range(nstrip)], cnt["labels"], fontsize=6)
    axes[-1].set_xlabel("µs")
    fig.tight_layout()
    fig.savefig(out, dpi=dpi)
    plt.close(fig)
    return out


def render_png(m: Mapping, out: str, renderer: str = "auto", **kw) -> str:
    if renderer == "browser" or (renderer == "auto" and find_browser()):
        return browser_png(m, out, **kw)
    kw.pop("width", None)
    kw.pop("height", None)
    kw.pop("html", None)
    return matplotlib_png(m, out, **kw)

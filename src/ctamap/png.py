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


def page_height(browser: str, page: str, width: int, default: int) -> int:
    """The rendered page's height (the viewer writes it to ``body[data-h]``), so the screenshot ends where the page
    ends; ``default`` when it cannot be read."""
    import re

    cmd = [browser, "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--window-size={width},{default}",
           "--virtual-time-budget=4000", "--dump-dom", "file://" + page]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        mt = re.search(r'data-h="(\d+)"', p.stdout)
        return max(300, min(int(mt.group(1)) + 8, 12000)) if mt else default
    except (OSError, subprocess.SubprocessError, ValueError):
        return default


def browser_png(m: Mapping, out: str, title: str = "ctamap", width: int = 1600, height: Optional[int] = None,
                window: Optional[tuple] = None, tracks: int = 4, html: Optional[str] = None) -> str:
    """``height``: None = the page's own height (no empty space below it)."""
    b = find_browser()
    if not b:
        raise RuntimeError("no Chrome/Chromium/Edge found (set CTAMAP_BROWSER) - use --renderer matplotlib")
    with tempfile.TemporaryDirectory() as d:
        page = os.path.join(d, "map.html")
        with open(page, "w") as f:
            f.write(html or render_html(m, title=title, window=window, tracks=tracks))
        if height is None:
            height = page_height(b, page, width, 1100)
        cmd = [b, "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--window-size={width},{height}",
               f"--screenshot={os.path.abspath(out)}", "--virtual-time-budget=4000", "file://" + page]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if not os.path.exists(out):
            raise RuntimeError(f"browser screenshot failed: {p.stderr[-800:]}")
    return out


PHPAL = ("#4e79a7", "#59a14f", "#b07aa1", "#76b7b2", "#9c755f", "#edc948", "#86bcb6", "#8cd17d", "#a0cbe8", "#d4a6c8",
         "#499894", "#b6992d")  # phase colors, the viewer's
WAITC = {"producer": "#999999", "handoff": "#f28e2b", "slot": "#8e44ad", "launch": "#555555", "skew": "#007e92", "wait": "#b8860b"}
STRIP_NAMES = {"dram_read_pct": "DRAM read", "dram_write_pct": "DRAM write", "sm_active_pct": "SM active",
               "tensor_pct": "tensor pipe", "warps_active_pct": "warps active", "l2_pct": "L2",
               "nvlink_rx_pct": "NVLink rx", "nvlink_tx_pct": "NVLink tx"}
STRIP_COLORS = {"dram_read_pct": "#2f6db5", "dram_write_pct": "#7aa6dc", "sm_active_pct": "#59a14f",
                "tensor_pct": "#b07aa1", "warps_active_pct": "#76b7b2", "l2_pct": "#9c755f",
                "nvlink_rx_pct": "#8c6d31", "nvlink_tx_pct": "#bd9e39"}


def _phase_color(p: str) -> str:
    if p == "waited":
        return "#d4d4d4"
    if p in ("main", "end"):
        return "#bdbdbd"
    h = 0
    for ch in p:
        h = (h * 131 + ord(ch)) & 0xFFFFFFFF
    return PHPAL[h % len(PHPAL)]


def _pack(spans: list, rows_max: int) -> tuple:
    """Launches (start, end, key) into rows by time, as the viewer packs them: {key: row}, number of rows."""
    ends: list = []
    row = {}
    for a, b, k in sorted(spans, key=lambda x: (x[0], x[2])):
        r = next((i for i, e in enumerate(ends) if e <= a), None)
        if r is None:
            if len(ends) < max(1, rows_max):
                ends.append(float("-inf"))
                r = len(ends) - 1
            else:
                r = min(range(len(ends)), key=lambda i: ends[i])
        ends[r] = max(ends[r], b)
        row[k] = r
    return row, len(ends)


def _room(occ: list, a: float, b: float) -> bool:
    return all(b <= x or a >= y for x, y in occ)


def matplotlib_png(m: Mapping, out: str, title: str = "ctamap", window: Optional[tuple] = None, tracks: int = 4,
                   dpi: int = 150) -> str:
    """A static drawing of the viewer's elements, readable without a browser: launch lanes (one row per CTA job)
    with their names and CTA counts, the phases of the CTAs on the path, the critical path in red with µs per
    segment (dashed: opaque, no named phases), waits hatched, no-compute bands, a legend, a time axis in µs and the
    counter strips (DRAM read first; strips that stay near 0 over the view are listed in one line instead)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Rectangle

    from .overlay import phase_spans
    from .view import _strip_order, cta_label, launch_lanes, role_label

    span = float(m.get("span_us") or 0.0)
    t0, t1 = (float(window[0]), float(window[1])) if window else (-0.005 * span, 1.005 * span)
    W = max(t1 - t0, 1e-6)
    vis = lambda a, b: b >= t0 and a <= t1  # noqa: E731
    nodes = {n["name"]: n for n in m.get("nodes", [])}
    # ------------------------------------------------------------------ layout: launches packed into rows by time
    lanes, lane_of = launch_lanes(m)
    groups, jobs = {}, {}
    for name, n in nodes.items():
        for k, j in enumerate(MI.cta_jobs(n)):
            a, b = j["first_start"], j["last_end"]
            if vis(a, b):
                key = (name, k)
                jobs[key] = j
                groups.setdefault((role_label(n, j), cta_label(n, j), j["job"], lane_of[name]), []).append((a, b, key))
    row_of, row_labels = {}, []
    for (role, ctas, _, lane_id), group in groups.items():
        packed, count = _pack(group, tracks)
        row_of.update({key: len(row_labels) + r for key, r in packed.items()})
        lane = lanes[lane_id]
        label = role[:32] + "\n" + (ctas if len(ctas) <= 32 else ctas[:31] + "…")
        if lane["device"] is not None or lane["stream"] is not None:
            label += "\n" + lane["label"]
        if lane["pid"] is not None:
            label += f" · PID {lane['pid']}"
        row_labels.extend([label] * count)
    NAME_H, JOB_H, GAP = 1.0, 1.35, 0.35
    nrows = len(row_labels)
    row_top = [1.3 + r * (NAME_H + JOB_H + GAP) for r in range(nrows)]
    y = 1.3 + nrows * (NAME_H + JOB_H + GAP)
    lanes_h = max(y, 2.5)
    # counter strips: near-zero ones (max < 1 % in the view) are listed, not drawn
    cnt = _strip_order(MI.local_counters(m)) or {}
    labels = list(cnt.get("labels", []))
    shown, flat = [], []
    for i, lab in enumerate(labels):
        vals = [s[2 + i] for s in cnt.get("samples", []) if s[2 + i] is not None and vis(s[0], s[1])]
        (shown if vals and max(vals) >= 1.0 else flat).append((i, lab))
    fig_w = 16.0
    lane_in = 0.2 * lanes_h
    strip_in = 0.42 * len(shown) + (0.25 if flat else 0.0)
    top_in, bottom_in = 1.0, 0.45  # title + legend above the lanes; the x label of the lowest axes below
    fig_h = top_in + lane_in + (0.5 + strip_in if shown or flat else 0.0) + bottom_in
    fig = plt.figure(figsize=(fig_w, fig_h))
    L, R = 0.16, 0.99
    legend_in = bottom_in
    ax = fig.add_axes([L, 1 - (top_in + lane_in) / fig_h, R - L, lane_in / fig_h])
    sx = None
    if shown or flat:
        sx = fig.add_axes([L, legend_in / fig_h, R - L, strip_in / fig_h], sharex=ax)
    us_per_pt = W / ((R - L) * fig_w * 72.0)
    tw = lambda text, size: len(text) * 0.56 * size * us_per_pt  # noqa: E731 - text width in µs (estimate)
    occ: dict = {r: [] for r in range(nrows)}
    # ------------------------------------------------------------------ no-compute bands, ribbon
    for a, b in MI.compute_gaps(m)["gaps"]:
        if vis(a, b):
            ax.add_patch(Rectangle((a, 0.4), b - a, lanes_h - 0.4, color="#ffbf00", alpha=0.25, lw=0, zorder=0))
    rib = {"work": "#d62728", **{k: v for k, v in WAITC.items() if k != "producer"}}
    for s in m.get("path", []):
        a, b = min(s["start"], s["end"]), max(s["start"], s["end"])
        if b > a and vis(a, b):
            ax.add_patch(Rectangle((a, 0.35), b - a, 0.55, color=rib.get(s["kind"], "#999"), lw=0, zorder=2))
    ax.text(t0 - 0.004 * W, 0.62, "critical path", ha="right", va="center", fontsize=7, color="#333",
            fontweight="bold", clip_on=False)
    # ------------------------------------------------------------------ launches: job bands, CTAs on the path
    rowy: dict = {}
    on_path = {}
    for s in m.get("path", []):
        on_path.setdefault(s["node"], []).append(s["cta"])
    for key, r in row_of.items():
        name, j = key[0], jobs[key]
        n = nodes[name]
        col = _color(n.get("kind", name))
        yy = row_top[r] + NAME_H
        pcs = list(dict.fromkeys(on_path.get(name, [])))
        ids = set(j["ids"])
        release = j["first_waited"] if j["first_waited"] is not None else j["first_start"]
        if release > j["first_start"]:
            ax.add_patch(Rectangle((j["first_start"], yy), release - j["first_start"], 1.0,
                                   color="#e3e3e3", lw=0, zorder=1))
        ax.add_patch(Rectangle((release, yy), j["last_end"] - release, 1.0, color=col,
                               alpha=0.3, lw=0, zorder=1))
        for c in pcs:
            if c in ids:
                rowy[name, c] = r
        for c in [c for c in pcs if c in ids]:
            ps = phase_spans(n, c)
            comp = [x for x in (ps.get("compute") or {}).get("spans", []) if x[0] != "waited"]
            if any(p not in MI.BASE_PHASES for p, _, _ in comp):
                for p, a, b in comp:
                    if b <= a or not vis(a, b):
                        continue
                    ax.add_patch(Rectangle((a, yy), b - a, 0.72, color=_phase_color(p), lw=0, zorder=3))
                    if tw(p, 6) < (b - a) * 0.95:
                        ax.text(a + 0.004 * W * 0.2, yy + 0.4, p, fontsize=6, va="center", ha="left",
                                color="#111", zorder=6, clip_on=True)
                for p, a, b in [x for x in (ps.get("loader") or {}).get("spans", []) if x[0] != "waited"]:
                    if b > a and vis(a, b):
                        ax.add_patch(Rectangle((a, yy + 0.76), b - a, 0.24, color=_phase_color(p), lw=0,
                                               zorder=3))
    # ------------------------------------------------------------------ critical path
    prev = None
    labels_us = []
    for s in m.get("path", []):
        r = rowy.get((s["node"], s["cta"]))
        if r is None:
            prev = None
            continue
        yy = row_top[r] + NAME_H
        n = nodes.get(s["node"]) or {}
        a, b = s["start"], s["end"]
        if s.get("wait_producer") and vis(a - s["wait_producer"], a):
            ax.add_patch(Rectangle((a - s["wait_producer"], yy), s["wait_producer"], 1.0, fill=False, hatch="////",
                                   ec=WAITC["producer"], lw=0, zorder=4))
        if b > a and vis(a, b):
            if s["kind"] == "work":
                ax.add_patch(Rectangle((a, yy - 0.06), b - a, 1.12, fill=False, ec="#d62728", lw=1.1, zorder=5,
                                       ls=(0, (3, 1.5)) if MI.is_opaque(n) else "-"))
            else:
                ax.add_patch(Rectangle((a, yy - 0.06), b - a, 1.12, fill=False, hatch="////",
                                       ec=WAITC.get(s["kind"], "#999"), lw=0.6, zorder=5))
            labels_us.append((b - a, a, b, r))
        if prev is not None and vis(prev[0], a):
            ax.plot([prev[0], a], [prev[1], yy + 0.5], color="#d62728", lw=0.7, zorder=5)
        prev = (b, yy + 0.5)
    # labels: path µs first (red, over the segment), then launch names where room is left; never overlapping
    for d, a, b, r in sorted(labels_us, reverse=True):
        if r is None:
            continue
        t = f"{d:.2f}" if d < 10 else f"{d:.1f}"
        w = tw(t, 7)
        x0, x1 = max(a, t0), min(b, t1)
        if w > (x1 - x0):
            continue
        xa = (x0 + x1) / 2 - w / 2
        if _room(occ[r], xa, xa + w):
            ax.text(xa, row_top[r] + 0.55, t, fontsize=7, color="#d62728", fontweight="bold", va="center", zorder=7)
            occ[r].append((xa - 0.3 * w / max(len(t), 1), xa + w * 1.1))
    spans = (span for group in groups.values() for span in group)
    for a, b, key in sorted(spans, key=lambda x: -(x[1] - x[0])):
        r = row_of[key]
        name = key[0]
        full = f"{name}  [{jobs[key]['n']} CTAs]" if not MI.is_cupti_only(nodes[name]) else name
        x0, x1 = max(a, t0), min(b, t1)
        for text in (full, name):
            w = tw(text, 7)
            cands = [x0] + sorted(e for _, e in occ[r] if x0 < e < x1)
            x = next((c for c in cands if c + w <= x1 and _room(occ[r], c, c + w)), None)
            if x is not None:
                ax.text(x, row_top[r] + 0.55, text, fontsize=7, color="#222", va="center", zorder=7)
                occ[r].append((x, x + w * 1.05))
                break
    # ------------------------------------------------------------------ axes, title, legend
    ax.set_xlim(t0, t1)
    ax.set_ylim(lanes_h, 0.2)
    ax.set_yticks([y + NAME_H for y in row_top], labels=row_labels, fontsize=7)
    ax.tick_params(axis="y", length=0)
    for sp in ("left", "right", "top"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="x", labelsize=7, labelbottom=True)
    ax.grid(axis="x", color="#eeeeee", lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.set_xlabel("time (µs, the map's axis)", fontsize=7, labelpad=1)
    tot = m.get("totals_us", {})
    st = ((m.get("perturbation") or {}).get("step") or {})
    dec = (f"; unstamped step {st['unstamped_us']} µs decides" if st.get("unstamped_us") is not None
           else "; stamped: explains only, the unstamped measurement decides")
    fig.text(L, 1 - 0.18 / fig_h, title, fontsize=10, fontweight="bold", va="top")
    fig.text(L, 1 - 0.45 / fig_h, f"walked path {span:.1f} µs = " + " + ".join(
        f"{k} {v:.1f}" for k, v in tot.items() if k != "wait_producer") + " µs" + (
        f"; consumers also waited {tot['wait_producer']:.1f} µs while their producer worked (overlapped)"
        if tot.get("wait_producer") else "") + dec, fontsize=8, va="top")
    handles = [Patch(fc="#4e79a7", alpha=0.3, label="job's CTAs (first release .. last end)"),
               Patch(fc="#e3e3e3", label="resident, not yet released"),
               Patch(fc="none", ec="#d62728", lw=1.1, label="critical path, µs in red"),
               Patch(fc="none", ec="#d62728", lw=1.1, ls=(0, (3, 1.5)), label="opaque (no named phases)"),
               Patch(fc="white", ec=WAITC["producer"], hatch="////", lw=0, label="producer still working"),
               Patch(fc="white", ec=WAITC["handoff"], hatch="////", lw=0.6, label="handoff"),
               Patch(fc="white", ec=WAITC["skew"], hatch="////", lw=0.6, label="skew (late GPU)"),
               Patch(fc="white", ec=WAITC["wait"], hatch="////", lw=0.6, label="wait in the kernel"),
               Patch(fc="white", ec=WAITC["slot"], hatch="////", lw=0.6, label="SM slot"),
               Patch(fc="#ffbf00", alpha=0.25, label="no recorded compute span"),
               Line2D([], [], color="#59a14f", lw=5, label="phases (path CTAs, named by the mark that ends them)")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(L, 1 - 0.62 / fig_h), ncol=5, fontsize=7,
               frameon=False, handlelength=2.2, columnspacing=1.4)
    if sx is not None:
        k = 0
        for i, lab in shown:
            col = STRIP_COLORS.get(lab, "#4e79a7")
            ybase = k + 1
            for smp in cnt["samples"]:
                v = smp[2 + i]
                if v is None or not vis(smp[0], smp[1]):
                    continue
                h = max(0.0, min(100.0, float(v))) / 100.0 * 0.85
                sx.add_patch(Rectangle((smp[0], ybase - h), smp[1] - smp[0], h, color=col, lw=0))
            sx.axhline(ybase, color="#cccccc", lw=0.5)
            k += 1
        sx.set_ylim(len(shown) + (0.6 if flat else 0.05), 0)
        sx.set_yticks([j + 0.55 for j in range(len(shown))],
                      [f"{STRIP_NAMES.get(lab, lab)} %" for _, lab in shown], fontsize=7)
        sx.tick_params(axis="x", labelsize=7)
        sx.tick_params(axis="y", length=0)
        for sp in ("right", "top"):
            sx.spines[sp].set_visible(False)
        sx.set_xlabel("time (µs); counters device-wide, % of peak (each strip 0-100 %)", fontsize=7, labelpad=1)
        if flat:
            sx.text(t0, len(shown) + 0.35, "near 0 % over this view: " + ", ".join(
                STRIP_NAMES.get(lab, lab) for _, lab in flat), fontsize=7, color="#555", va="center")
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

"""Question commands over one map (CPU only, from the map document alone): the queries agents otherwise write by hand
against the map JSON. Each returns a dict with a ``schema`` (docs/schema.md) and has a fixed-width text form whose
header states the units and what the map cannot tell.

- ``launches``: one row per launch (node) matching the filters: grid, CTAs, first start / release / last end, its
  path time, the gap after the previous launch, skew at collectives, optional counters; ``by`` aggregates per kernel
  kind, op (node name with the layer index replaced by ``*``) or layer; ``during`` lists what ran while one launch ran.
- ``path``: the critical path's segments, filtered (window, node, segment kind, around a node) or aggregated per
  kind / op / node / layer / producer->consumer pair.
- ``ctas``: the CTA distribution of one launch or of all matching launches (times relative to each launch's first
  start), per job / SM / grid coordinate, and the latest CTAs with why they ended late (started late: SM slot holder;
  longer start-to-release or release-to-end interval).
- ``phases``: warp phase intervals of the matching kernels over all CTAs with warp records, per role and phase,
  optionally against a second map.

Filters (all optional, combined with AND): ``kernel`` (regex searched in the node's kind), ``name`` (regex searched in
the node name), ``layers`` (set of layer indices, from the node name: the first dot-separated token that is digits,
optionally after ``l``, ``layer``, ``layers``, ``mtp``, ``blk``, ``block``: ``l10.wo_a``, ``layers.10.ffn.moe.w13``,
``mtp.0.ffn.moe.gate``, ``mhc.mtp0.attn``), ``window`` (launches / segments overlapping [t0, t1] µs), ``on_path``.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from statistics import median
from typing import Iterable, Mapping, Optional, Sequence

import numpy as np

from . import info as MI
from .perturb import flagged_kinds, timing_key
from . import overlay as OV

LAYER_TOKEN = re.compile(r"^(?:l|layer|layers|blk|block)?(\d+)$")  # main model layers: l10, layers.10, 10
MTP_TOKEN = re.compile(r"^mtp(\d+)$")  # draft (MTP) stages: mtp0, mtp.0 -> "mtp0", never a main layer index
SEG_KINDS = ("work", "handoff", "slot", "launch", "skew", "wait")  # skew: comm wait for a late GPU (comm.split_path); wait: walk.WAIT
COUNTER_TEXT = ("dram_read_pct", "dram_write_pct", "sm_active_pct", "sm_throughput_pct", "tensor_pct",
                "fma_pct", "fmalite_pct", "alu_pct", "fp64_pct")
SLOT_GAP_US = 2.0  # same threshold as the walk's slot_gap_ns default


# ------------------------------------------------------------------------------------------- names and filters


def _layer_token(name: str):
    """(tokens, index of the token holding the number, its regex match, value): value = int for a main layer,
    ``"mtp<k>"`` for a draft (MTP) stage (``mtp0`` or ``mtp.0``); (toks, None, None, None) without one."""
    toks = str(name).split(".")
    for i, t in enumerate(toks):
        mm = MTP_TOKEN.match(t)
        if mm:
            return toks, i, mm, f"mtp{int(mm.group(1))}"
        if t == "mtp" and i + 1 < len(toks):
            mm = re.match(r"^(\d+)$", toks[i + 1])
            if mm:
                return toks, i + 1, mm, f"mtp{int(mm.group(1))}"
        mm = LAYER_TOKEN.match(t)
        if mm:
            return toks, i, mm, int(mm.group(1))
    return toks, None, None, None


def layer_of(name: str):
    """The node's layer: an int for a main model layer (``l10.wo_a``, ``layers.10.ffn.moe.w13``), ``"mtp<k>"`` for a
    draft stage (``mtp0.wo_a``, ``mtp.0.ffn.moe.gate``, ``mhc.mtp0.attn``), None without one."""
    return _layer_token(name)[3]


def layer_key(name: str):
    """``layer_of`` with ``"-"`` for None (a grouping key)."""
    v = layer_of(name)
    return "-" if v is None else v


def sort_key(k):
    """A total order over mixed group keys: ints first (numeric), then strings."""
    return (0, k, "") if isinstance(k, int) else (1, 0, str(k))


def op_of(name: str) -> str:
    """The node name with its layer index replaced by ``*`` (``l10.wo_a`` -> ``l*.wo_a``, ``mtp.0.x`` ->
    ``mtp.*.x``)."""
    toks, i, mm, _ = _layer_token(name)
    if mm is None:
        return name
    toks = list(toks)
    toks[i] = toks[i][:mm.start(1)] + "*"
    return ".".join(toks)


def parse_layers(spec: Optional[str]) -> Optional[set]:
    """``"10"``, ``"5-8"``, ``"0,2,20-22"`` (main layers), ``"mtp0"``, ``"mtp0-2"``, ``"mtp"`` (every draft stage)
    -> a set of ints / ``"mtp<k>"`` / ``"mtp"``; None -> no filter."""
    if spec is None or spec == "":
        return None
    out: set = set()
    for part in str(spec).split(","):
        part = part.strip()
        if part == "mtp":
            out.add("mtp")
            continue
        pre = "mtp" if part.startswith("mtp") else ""
        a, _, b = part[len(pre):].partition("-")
        rng = range(int(a), int(b) + 1) if b else [int(a)]
        out |= {f"mtp{x}" for x in rng} if pre else set(rng)
    return out


def layer_matches(layers: set, name: str) -> bool:
    v = layer_of(name)
    return v in layers or (isinstance(v, str) and "mtp" in layers)


def parse_window(spec) -> Optional[tuple]:
    if spec is None:
        return None
    if isinstance(spec, (tuple, list)):
        return float(spec[0]), float(spec[1])
    a, b = str(spec).split(":")
    return float(a), float(b)


class Filter:
    def __init__(self, kernel: Optional[str] = None, name: Optional[str] = None, layers=None, window=None,
                 on_path: bool = False):
        self.kernel = re.compile(kernel) if kernel else None
        self.name = re.compile(name) if name else None
        self.layers = parse_layers(layers) if isinstance(layers, (str, type(None))) else set(layers)
        self.window = parse_window(window)
        self.on_path = on_path

    def node(self, n: Mapping) -> bool:
        if self.kernel and not self.kernel.search(str(n.get("kind", n["name"]))):
            return False
        if self.name and not self.name.search(n["name"]):
            return False
        if self.layers is not None and not layer_matches(self.layers, n["name"]):
            return False
        return True

    def to_json(self) -> dict:
        return {"kernel": self.kernel.pattern if self.kernel else None, "name": self.name.pattern if self.name else None,
                "layers": sorted(self.layers, key=sort_key) if self.layers is not None else None,
                "window": list(self.window) if self.window else None, "on_path": self.on_path}

    def node_filters(self) -> bool:
        return bool(self.kernel or self.name or self.layers is not None)

    def text(self) -> str:
        j = self.to_json()
        parts = [f"{k}={v}" for k, v in j.items() if v not in (None, False)]
        return ", ".join(parts) or "none"


# ------------------------------------------------------------------------------------------- shared helpers


def _r(v, nd: int = 3):
    return None if v is None else round(float(v), nd)


def pct(vals: Sequence[float], q: float) -> Optional[float]:
    return None if not len(vals) else round(float(np.percentile(np.asarray(vals, dtype=float), q)), 3)


def map_head(m: Mapping, file: Optional[str] = None) -> dict:
    """``file``: the map's path (the CLI sets it); ``key`` / ``version`` from the map's meta (null when not stored)."""
    meta = m.get("meta") or {}
    return {"file": file, "key": meta.get("key"), "version": meta.get("version"), **MI.gpu_identity(m),
            **({"pm_warning": meta["pm_warning"]} if meta.get("pm_warning") else {}),
            "span_us": m.get("span_us"), "nodes": len(m.get("nodes", [])), "path_segments": len(m.get("path", []))}


def map_text(mp: Mapping) -> str:
    """``map: <file> (key K, version V)``: the map's file when known, plus the store key / version when it has them."""
    kv = ", ".join(f"{k} {mp[k]}" for k in ("key", "version") if mp.get(k) is not None)
    name = mp.get("file") or "(not read from a file)"
    warning = f"\n{mp['pm_warning']}" if mp.get("pm_warning") else ""
    return f"map: {name}" + (f" ({kv})" if kv else "") + warning


def _cta(v) -> str:
    """A CTA index for text: '-' for a CUPTI-only launch (no CTA records, index -1) or none."""
    return "-" if v is None or (isinstance(v, int) and v < 0) else str(v)


def caveat(m: Mapping, window=None, unit="launches") -> str:
    pert = m.get("perturbation") or {}
    st = pert.get("step") or {}
    u, v = st.get("unstamped_us"), st.get("stamped_us")
    timing = (f"step unstamped {u} µs, stamped {v} µs" if u is not None and v is not None
              else "no complete unstamped/stamped step comparison")
    if st.get("sample_issue"):
        timing = f"step samples not comparable: {st['sample_issue']}"
    return ("stamped build: the map explains, the unstamped step time decides"
            + (f" ({timing})" if st or not pert.get("step_comparisons") else "")
            + ("; see summary perturbation.step_comparisons for matched repeats and sensitivity"
               if pert.get("step_comparisons") else "")
            + (f"; window selects overlapping {unit}, without clipping their measurements" if window else ""))


def node_span(n: Mapping) -> Optional[tuple]:
    cs = [c for c in n.get("ctas", []) if c[2] is not None and c[5] is not None]
    if not cs:
        return None
    ws = [c[3] for c in cs if c[3] is not None]
    return min(c[2] for c in cs), (min(ws) if ws else min(c[2] for c in cs)), \
        (max(ws) if ws else min(c[2] for c in cs)), max(c[5] for c in cs)


def path_by_node(m: Mapping) -> dict:
    """node -> {work, handoff, slot, launch, producer_working, ctas}: the node's path segments (µs)."""
    out: dict = {}
    for s in m.get("path", []):
        d = out.setdefault(s["node"], {k: 0.0 for k in SEG_KINDS} | {"producer_working": 0.0, "ctas": set()})
        for k, us in _parts({**s, "us": (s["end"] or 0.0) - (s["start"] or 0.0)}).items():
            d[k] = d.get(k, 0.0) + us
        d["producer_working"] += float(s.get("wait_producer") or 0.0)
        d["ctas"].add(s["cta"])
    return out


def _overlaps(a0, a1, w) -> bool:
    return w is None or (a1 >= w[0] and a0 <= w[1])


def _counter_cells(row: Mapping, labels: Sequence[str]) -> str:
    c = row.get("counters") or {}
    cells = []
    for lab in labels:
        v = c.get(lab)
        if not v:
            cells.append("-")
            continue
        full = v.get("full_bin_pct")
        pct = "-" if full is None else "<1" if 0 < full < 1 else str(int(full))
        inner = OV.counter_pct(v.get("full_bin_mean"))
        count = v.get("full_bin_count")
        suffix = f"×{count}" if count else ""
        cells.append(f"{OV.counter_pct(v['mean'])}/{pct}/{inner}{suffix}")
    return "".join(f" {cell:>15}" for cell in cells) + " " + OV.sample_flags(row, labels)


def _counter_notes(meta):
    interval = meta.get("interval_ns")
    rate = f" every {interval / 1000:g} µs" if interval else ""
    scope = meta.get("scope") or "unknown"
    return [f"  counters: {scope} mean (% of peak) / % of time in full bins (after stamp margin, rounded down) / full-bin mean (% of peak) × distinct bins per row; {scope} samples{rate}.",
            "  - = unmeasured; 0 = reported zero; <1 = positive below 1%.",
            *OV.sample_notes(meta)]


def _w(names: Iterable[str], lo: int, hi: int) -> int:
    return max(lo, min(hi, max((len(x) for x in names), default=lo) + 1))


def _cut(s: str, n: int) -> str:
    s = str(s)
    return s if len(s) <= n else s[:n - 2] + ".."


def _f(v, fmt: str = "9.2f", width: int = 9) -> str:
    return f"{'-':>{width}}" if v is None else format(v, fmt)


def _more(n_all: int, n_shown: int) -> list:
    return [f"... {n_all - n_shown} more rows (--top 0 for all)"] if n_all > n_shown else []


# ------------------------------------------------------------------------------------------- launches


def launches(m: Mapping, flt: Filter, by: Optional[str] = None, during: Optional[str] = None,
             counters: bool = False, sort: Optional[str] = None, top: int = 60) -> dict:
    nodes = m.get("nodes", [])
    pbn = path_by_node(m)
    skew = {s["node"]: s for s in m.get("skew") or []}
    flg = flagged_kinds(m)
    pert = m.get("perturbation") or {}
    ov = OV.Overlay(m) if counters else None
    ov = ov if ov else None  # an Overlay without strips is falsy
    dur = None
    if during:
        dn = next((n for n in nodes if n["name"] == during), None)
        if dn is None:
            raise KeyError(f"no node named {during}")
        sp = node_span(dn)
        if sp is None:
            raise KeyError(f"{during} has no CTA records")
        dur = {"name": during, "start": sp[0], "end": sp[3],
               "ctas": [] if MI.is_cupti_only(dn) else
               [c for c in dn["ctas"] if c[2] is not None and c[5] is not None]}
    nth = Counter()
    rows, prev_end, prev_name = [], None, None
    for i, n in enumerate(nodes):
        sp = node_span(n)
        kind = n.get("kind", n["name"])
        k_idx = nth[kind]
        nth[kind] += 1
        if sp is None:
            continue
        s0, w0, w1, e1 = sp
        my_prev_end, my_prev = prev_end, prev_name
        prev_end, prev_name = e1, n["name"]
        if not flt.node(n) or not _overlaps(s0, e1, flt.window):
            continue
        p = pbn.get(n["name"])
        if flt.on_path and not p:
            continue
        if dur is not None and (n["name"] == during or not (e1 > dur["start"] and s0 < dur["end"])):
            continue
        cs = [c for c in n["ctas"] if c[2] is not None and c[5] is not None]
        ends = sorted(c[5] for c in cs)
        cupti = MI.is_cupti_only(n)
        works = [] if cupti else [c[5] - c[3] for c in cs if c[3] is not None]
        if not works:
            w0 = w1 = None
        row = {"i": i, "name": n["name"], "kind": kind, "layer": layer_of(n["name"]), "op": op_of(n["name"]),
               "n": k_idx, "grid": n.get("grid"),
               # a CUPTI-only launch has no CTA records: its CTA count is the grid's (when known)
               "ctas": MI.grid_ctas(n) if cupti else len(cs),
               "source": "cupti" if MI.is_cupti_only(n) else n.get("source", "stamp"),
               "start": _r(s0), "waited_first": _r(w0), "waited_last": _r(w1), "end": _r(e1), "us": _r(e1 - s0),
               "released_us": _r(e1 - w0) if works else None, "cta_work_n": len(works),
               "cta_work_med_us": _r(median(works)) if works else None, "tail_us": None if cupti else _r(e1 - median(ends)),
               "after_prev_us": None if my_prev_end is None or w0 is None else _r(w0 - my_prev_end), "prev": my_prev,
               "on_path_us": _r(sum(p[k] for k in SEG_KINDS)) if p else 0.0,
               "path": ({k: _r(p[k]) for k in SEG_KINDS} | {"producer_working": _r(p["producer_working"])})
               if p else None,
               "perturbed": n["name"] in flg or None}
        if pert:
            key = timing_key(n, pert)
            if key is not None:
                row["timing_key"] = key
                if key in (pert.get("kernels") or {}):
                    row["timing"] = pert["kernels"][key]
            if n["name"] in (pert.get("kernel_comparisons") or {}):
                row["kernel_comparisons"] = pert["kernel_comparisons"][n["name"]]
        sk = skew.get(n["name"])
        if sk:
            row["skew"] = {"spread_us": sk.get("spread_us"), "last_rank": sk.get("last_rank"),
                           "first_rank": sk.get("first_rank")}
        if ov:
            row.update(ov.over([(s0, e1)]))
        if dur is not None:
            row["overlap"] = _overlap(dur, [] if cupti else cs, s0, e1)
        rows.append(row)
    out = {"schema": "ctamap.launches/1", "map": map_head(m), "filter": flt.to_json(), "units": "us",
           "note": caveat(m, flt.window), "during": ({"name": during, "start": _r(dur["start"]), "end": _r(dur["end"])}
                                         if dur else None),
           "counters": ov.meta() if ov else None, "by": by, "n_rows": len(rows)}
    span = float(m.get("span_us") or 0.0)
    out["totals"] = {"launches": len(rows), "us_sum": _r(sum(r["us"] for r in rows)),
                     "on_path_us": _r(sum(r["on_path_us"] for r in rows)),
                     "on_path_pct": _r(100 * sum(r["on_path_us"] for r in rows) / span, 2) if span else None}
    out["totals"].update(_timing_counts(rows))
    if by:
        gkeys = {"us": "us_sum", "path": "on_path_us", "launches": "launches", "name": "key"}
        if sort and sort not in gkeys:
            raise ValueError(f"--sort {sort} with --by: one of {', '.join(gkeys)}")
        groups = _group_launches(rows, by, ov, nodes)
        key = gkeys[sort or "us"]
        groups.sort(key=lambda g: sort_key(g["key"]) if key == "key" else (-(g[key] or 0), sort_key(g["key"])))
        out["groups"] = groups[:top] if top else groups
        out["n_groups"] = len(groups)
        out["rows"] = []
    else:
        if sort == "launches":
            raise ValueError("--sort launches needs --by (rows are single launches)")
        if sort and sort != "i":
            key = {"us": "us", "path": "on_path_us", "start": "start", "name": "name", "after_prev": "after_prev_us",
                   "spread": "spread", "released": "released_us", "tail": "tail_us"}[sort]
            if key == "spread":
                rows.sort(key=lambda r: -((r.get("skew") or {}).get("spread_us") or 0))
            elif key in ("start", "name"):
                rows.sort(key=lambda r: r[key])
            else:
                rows.sort(key=lambda r: -(r[key] if r[key] is not None else -1e18))
        out["rows"] = rows[:top] if top else rows
    return out


def _overlap(dur: Mapping, cs: Sequence, s0: float, e1: float) -> dict:
    # Activity-only launches carry one synthetic interval, not a resident CTA.
    a, b = dur["start"], dur["end"]
    result = {"overlap_us": _r(max(0.0, min(b, e1) - max(a, s0))),
              "live_at_start": sum(c[2] <= a < c[5] for c in cs) if cs else None,
              "shared_sms": None, "sms": None}
    if not cs or any(c[1] is None or c[1] < 0 for c in cs):
        return result
    result["sms"] = len({c[1] for c in cs})
    if not dur["ctas"] or any(c[1] is None or c[1] < 0 for c in dur["ctas"]):
        return result
    mine: dict = defaultdict(list)
    for c in dur["ctas"]:
        mine[c[1]].append((c[2], c[5]))
    result["shared_sms"] = len({c[1] for c in cs if any(
        c[5] > x0 and c[2] < x1 for x0, x1 in mine.get(c[1], ()))})
    return result


def _timing_counts(rows):
    def timed(r):
        v = r.get("timing") or {}
        return bool(r.get("kernel_comparisons")) or (not v.get("sample_issue") and
                v.get("unstamped_us") is not None and v.get("stamped_us") is not None)

    return {"flagged_launches": sum(bool(r.get("perturbed")) for r in rows),
            "timed_launches": sum(timed(r) for r in rows)}


def _group_launches(rows: Sequence[Mapping], by: str, ov, nodes) -> list:
    if by not in ("kind", "op", "layer", "name"):
        raise ValueError(f"--by {by}: kind, op, layer or name")
    g: dict = {}
    for r in rows:
        g.setdefault(r[by] if by != "layer" else layer_key(r["name"]), []).append(r)
    out = []
    for k, rs in g.items():
        us = [r["us"] for r in rs]
        counts = [r["ctas"] for r in rs if r["ctas"] is not None]
        d = {"key": k, "launches": len(rs), "ctas_med": median(counts) if counts else None,
             "ctas_known": len(counts), "us_sum": _r(sum(us)),
             "us_med": pct(us, 50), "us_p90": pct(us, 90), "us_max": _r(max(us)),
             "released_med": pct([r["released_us"] for r in rs if r["released_us"] is not None], 50),
             "on_path_us": _r(sum(r["on_path_us"] for r in rs)), "on_path_launches": sum(1 for r in rs if r["path"]),
             "path_wait_us": _r(sum(sum((r["path"] or {}).get(x) or 0 for x in ("handoff", "slot", "launch", "skew", "wait"))
                                    for r in rs)),
             "producer_working_us": _r(sum((r["path"] or {}).get("producer_working") or 0 for r in rs)),
             "after_prev_med": pct([r["after_prev_us"] for r in rs if r["after_prev_us"] is not None], 50)}
        d.update(_timing_counts(rs))
        sk = [r["skew"] for r in rs if r.get("skew")]
        if sk:
            sp = [s["spread_us"] for s in sk if s.get("spread_us") is not None]
            d["skew"] = {"n": len(sk), "spread_med": pct(sp, 50), "spread_max": _r(max(sp)) if sp else None,
                         "last_rank_counts": dict(Counter(str(s.get("last_rank")) for s in sk).most_common())}
        if ov:
            d.update(ov.over([(r["start"], r["end"]) for r in rs]))
        out.append(d)
    return out


def render_launches(d: Mapping) -> str:
    mp = d["map"]
    L = [f"schema: {d['schema']}",
         f"{map_text(mp)} {MI.gpu_label(mp)}, span {mp['span_us']} µs; filter: "
         f"{_ftext(d['filter'])}",
         f"note: {d['note']}",
         "units: µs on the map's axis. start = first CTA start, waited = CTA released (first / last), end = last CTA "
         "end; us = end - start; rel = end - first release; cta = median CTA work (end - waited); tail = end - "
         "median CTA end; after_prev = first release - last end of the previous launch in issue order (negative: "
         "released before it ended); path = µs of the step's critical path on this launch (work + handoff + slot + "
         "launch + skew); wait = handoff + slot + launch + skew"]
    if d.get("during"):
        du = d["during"]
        L.append(f"during: {du['name']} [{du['start']}, {du['end']}]: overlapping launch spans; ovl = "
                 "overlap of the launch spans µs, live = CTAs resident at its first start, shr = SMs where a CTA of "
                 "both ran at the same time / SMs used; - = unmeasured")
    t = d["totals"]
    L.append(f"matched: {t['launches']} launches, us sum {t['us_sum']} (launches overlap: not additive), on the path "
             f"{t['on_path_us']} µs ({t['on_path_pct']}% of the span)")
    if "timed_launches" in t:
        L.append(f"kernel comparisons: {t['timed_launches']}/{t['launches']} launches with timing data; "
                 f"{t['flagged_launches']} flagged (timing threshold or occupancy change). "
                 "Missing comparisons do not establish zero overhead.")
    labs = (d.get("counters") or {}).get("labels")
    clabs = [x for x in COUNTER_TEXT if labs and x in labs]
    if clabs:
        L.extend(_counter_notes(d["counters"]))
    ch = "".join(f" {OV.short(x):>15}" for x in clabs)
    if d.get("groups") is not None:
        gs = d["groups"]
        W = _w([str(g["key"]) for g in gs], 8, 44)
        sk = any(g.get("skew") for g in gs)
        show_cost = t.get("timed_launches") or t.get("flagged_launches")
        L.append(f"by {d['by']} ({d['n_groups']} groups):")
        L.append(f"  {d['by']:<{W}} {'n':>4} {'ctas':>6} {'us_sum':>10} {'us_med':>8} {'us_p90':>8} {'us_max':>8} "
                 f"{'rel_med':>8} {'path_us':>9} {'on_p':>4} {'wait_us':>8} {'prodw':>8} {'aft_med':>8}"
                 + (f" {'spr_med':>8} {'spr_max':>8} last_rank" if sk else "") + ch + (" timed flags" if show_cost else ""))
        for g in gs:
            s = g.get("skew") or {}
            lr = " ".join(f"r{k}x{v}" for k, v in list((s.get("last_rank_counts") or {}).items())[:3])
            L.append(f"  {_cut(g['key'], W):<{W}} {g['launches']:>4} {_f(g['ctas_med'], '6.0f', 6)} {g['us_sum']:>10.1f} "
                     f"{_f(g['us_med'], '8.2f', 8)} {_f(g['us_p90'], '8.2f', 8)} {_f(g['us_max'], '8.2f', 8)} "
                     f"{_f(g['released_med'], '8.2f', 8)} {g['on_path_us']:>9.1f} {g['on_path_launches']:>4} "
                     f"{g['path_wait_us']:>8.1f} {g['producer_working_us']:>8.1f} {_f(g['after_prev_med'], '8.2f', 8)}"
                     + (f" {_f(s.get('spread_med'), '8.2f', 8)} {_f(s.get('spread_max'), '8.2f', 8)} {lr:<9}"
                        if sk else "") + (_counter_cells(g, clabs) if clabs else "")
                     + (f" {g['timed_launches']:>5} {g['flagged_launches']:>5}" if show_cost else ""))
        L += _more(d["n_groups"], len(gs))
        return "\n".join(L)
    rows = d["rows"]
    W = _w([r["name"] for r in rows], 8, 40)
    K = _w([r["kind"] for r in rows], 6, 26)
    sk = any(r.get("skew") for r in rows)
    ov = d.get("during") is not None
    L.append(f"  {'i':>4} {'name':<{W}} {'kind':<{K}} {'L':>3} {'#':>3} {'grid':<12} {'ctas':>6} {'start':>9} "
             f"{'waited':>9} {'end':>9} {'us':>8} {'rel':>8} {'cta':>7} {'tail':>7} {'aft_prev':>8} {'path':>8} "
             f"{'wait':>7}" + (f" {'spread':>8} {'last':>4}" if sk else "")
             + (f" {'ovl':>7} {'live':>5} {'shr':>9}" if ov else "") + ch)
    for r in rows:
        g = "x".join(str(x) for x in (r["grid"] or []))
        p = r["path"] or {}
        wait = sum(p.get(x) or 0 for x in ("handoff", "slot", "launch", "skew", "wait"))
        s = r.get("skew") or {}
        o = r.get("overlap") or {}
        mark = "*" if r.get("perturbed") else ("c" if r["source"] == "cupti" else " ")
        L.append(f" {mark}{r['i']:>4} {_cut(r['name'], W):<{W}} {_cut(r['kind'], K):<{K}} "
                 f"{'-' if r['layer'] is None else r['layer']:>3} {r['n']:>3} {_cut(g, 12):<12} {_f(r['ctas'], '6d', 6)} "
                 f"{r['start']:>9.1f} {_f(r['waited_first'], '9.1f', 9)} {r['end']:>9.1f} {r['us']:>8.2f} "
                 f"{_f(r['released_us'], '8.2f', 8)} {_f(r['cta_work_med_us'], '7.2f', 7)} {_f(r['tail_us'], '7.2f', 7)} "
                 f"{_f(r['after_prev_us'], '8.2f', 8)} {r['on_path_us']:>8.2f} {wait:>7.2f}"
                 + (f" {_f(s.get('spread_us'), '8.2f', 8)} {'-' if s.get('last_rank') is None else s['last_rank']:>4}"
                    if sk else "")
                 + (f" {o['overlap_us']:>7.2f} {_f(o['live_at_start'], '5d', 5)} "
                    f"{_f(o['shared_sms'], '4d', 4)}/{_f(o['sms'], '<4d', 4)}" if ov else "")
                 + (_counter_cells(r, clabs) if clabs else ""))
    L += _more(d["n_rows"], len(rows))
    if any(r.get("perturbed") for r in rows):
        L.append("* = kernel flagged by the perturbation check (timing threshold or occupancy change)")
    if any(r["source"] == "cupti" for r in rows):
        L.append("c = launch known from its CUPTI interval only (no per-CTA records)")
    if sk:
        L.append("spread = last minus first rank's arrival at this collective (map skew); last = the rank that "
                 "arrived last")
    return "\n".join(L)


def _ftext(f: Mapping) -> str:
    return ", ".join(f"{k}={v}" for k, v in f.items() if v not in (None, False)) or "none"


# ------------------------------------------------------------------------------------------- path


def path_rows(m: Mapping, flt: Filter, seg: Optional[Sequence[str]] = None, around: Optional[str] = None,
              *, coverage=None) -> list:
    nodes = {n["name"]: n for n in m.get("nodes", [])}
    P = m.get("path", [])
    from .commq import comm_query
    if coverage is None:
        coverage = comm_query(m, top=0)["path_coverage"]
    excluded = coverage["excluded"]
    lo, hi = 0, len(P)
    if around and flt.node_filters():
        raise ValueError("--around lists the path around one node: drop --kernel / --name / --layer (--seg and "
                         "--window still apply)")
    if around:
        nm, _, k = around.partition(":")
        k = int(k) if k else 4
        idx = [i for i, s in enumerate(P) if s["node"] == nm]
        if not idx:
            raise KeyError(f"{nm} has no segment on the path")
        lo, hi = max(0, idx[0] - k), min(len(P), idx[-1] + k + 1)
    out = []
    for i in range(lo, hi):
        s = P[i]
        n = nodes.get(s["node"], {"name": s["node"]})
        if not around and not flt.node(n):
            continue
        if seg and s["kind"] not in seg:
            continue
        if not _overlaps(min(s["start"], s["end"]), max(s["start"], s["end"]), flt.window):
            continue
        prod = (s.get("producer") or [None, None])
        out.append({"i": i, "kind": s["kind"], **MI.path_detail(s, excluded), "node": s["node"], "node_kind": n.get("kind", s["node"]),
                    "cta": s["cta"], "start": _r(s["start"]), "end": _r(s["end"]), "us": _r(s["end"] - s["start"]),
                    "producer": prod[0], "producer_cta": prod[1] if len(prod) > 1 else None,
                    "producer_kind": (nodes.get(prod[0]) or {}).get("kind") if prod[0] else None,
                    "producer_working_us": _r(s.get("wait_producer") or 0.0)})
    return out


def path_query(m: Mapping, flt: Filter, by: Optional[str] = None, seg=None, around=None, sort: Optional[str] = None,
               top: int = 60) -> dict:
    from .commq import comm_query
    comm = comm_query(m, top=0)
    coverage = comm["path_coverage"]
    rows = path_rows(m, flt, seg, around, coverage=coverage)
    span = float(m.get("span_us") or 0.0)
    tot = {k: _r(sum(_parts(r).get(k, 0.0) for r in rows)) for k in SEG_KINDS}
    out = {"schema": "ctamap.path/1", "map": map_head(m), "filter": flt.to_json(), "segment_kinds": list(seg or []),
           "around": around, "units": "us", "note": caveat(m, flt.window, "segments"), "by": by,
           "totals": {**tot, "on_span_us": _r(sum(r["us"] for r in rows)),
                      "pct_of_span": _r(100 * sum(r["us"] for r in rows) / span, 2) if span else None,
                      "producer_working_us": _r(sum(r["producer_working_us"] for r in rows)), "segments": len(rows)}}
    backwards = [r for r in rows if r["us"] < 0]
    out["totals"]["inverted_segments"] = len(backwards)
    out["totals"]["inverted_us"] = _r(sum(r["us"] for r in backwards))
    if backwards:
        out["note"] += (f"; signed path totals include {len(backwards)} reversed segments "
                        f"({out['totals']['inverted_us']} µs), not negative execution time")
    if coverage["candidates"] or m.get("comm") is not None or "skew" in (seg or []):
        out["map_comm_coverage"] = coverage
        if comm.get("warning"):
            out["note"] += "; " + comm["warning"]
        elif coverage["excluded"]:
            out["note"] += (f"; whole map: {coverage['complete']}/{coverage['candidates']} complete "
                            "communication splits; raw path retains incomplete launches")
    if by:
        gkeys = {"us": "on_span_us", "n": "segments", "name": "key", "work": "work", "handoff": "handoff",
                 "prodw": "producer_working"}
        if sort and sort not in gkeys:
            raise ValueError(f"--sort {sort} with --by: one of {', '.join(gkeys)}")
        gs = group_path(rows, by)
        key = gkeys[sort or "us"]
        gs.sort(key=lambda g: sort_key(g["key"]) if key == "key" else (-(g[key] or 0), sort_key(g["key"])))
        for g in gs:
            g["pct_of_span"] = _r(100 * g["on_span_us"] / span, 2) if span else None
        out["n_groups"] = len(gs)
        out["groups"] = gs[:top] if top else gs
        out["rows"] = []
    else:
        if sort and sort not in ("i", "us", "prodw"):
            raise ValueError(f"--sort {sort} without --by: i (path order), us or prodw")
        if sort in ("us", "prodw"):
            rows = sorted(rows, key=lambda r: -r["us"] if sort == "us" else -r["producer_working_us"])
        out["n_rows"] = len(rows)
        out["rows"] = rows[:top] if top else rows
    return out


def _parts(r: Mapping) -> dict:
    """µs of one row by segment kind: a work segment may hold waits that were summed over a loop."""
    waited = sum(i[1] for i in r.get("inner") or ())
    return {r["kind"]: r["us"] - waited, "wait": waited} if waited else {r["kind"]: r["us"]}


def _pair_key(r: Mapping) -> str:
    if r["kind"] == "work":
        return f"work {op_of(r['node'])}"
    return f"{r['kind']} {op_of(r['producer']) if r['producer'] else '-'} -> {op_of(r['node'])}"


def group_path(rows: Sequence[Mapping], by: str) -> list:
    keyf = {"kind": lambda r: r["node_kind"], "op": lambda r: op_of(r["node"]), "node": lambda r: r["node"],
            "layer": lambda r: layer_key(r["node"]), "pair": _pair_key,
            "segment": lambda r: r["kind"]}.get(by)
    if keyf is None:
        raise ValueError(f"--by {by}: kind, op, node, layer, pair or segment")
    g: dict = {}
    for r in rows:
        d = g.setdefault(keyf(r), {"key": keyf(r), "segments": 0, "launches": set(), **{k: 0.0 for k in SEG_KINDS},
                                   "producer_working": 0.0})
        if r.get("comm_excluded"):
            d.setdefault("comm_excluded", set()).add(r["node"])
        if r["us"] < 0:
            d["inverted_segments"] = d.get("inverted_segments", 0) + 1
            d["inverted_us"] = d.get("inverted_us", 0.0) + r["us"]
        d["segments"] += 1
        d["launches"].add(r["node"])
        for k, us in _parts(r).items():
            d[k] += us
        d["producer_working"] += r["producer_working_us"]
    out = []
    for d in g.values():
        on = sum(d[k] for k in SEG_KINDS)
        n = len(d["launches"])
        out.append({"key": d["key"], "segments": d["segments"], "launches": n,
                    "comm_excluded_launches": len(d.get("comm_excluded", ())),
                    "inverted_segments": d.get("inverted_segments", 0), "inverted_us": _r(d.get("inverted_us", 0.0)),
                    **{k: _r(d[k]) for k in SEG_KINDS}, "producer_working": _r(d["producer_working"]),
                    "on_span_us": _r(on), "per_launch_us": _r(on / n) if n else None})
    return out


def render_path(d: Mapping) -> str:
    mp, t = d["map"], d["totals"]
    L = [f"schema: {d['schema']}",
         f"{map_text(mp)} {MI.gpu_label(mp)}, span {mp['span_us']} µs, {mp['path_segments']} "
         f"path segments; filter: {_ftext(d['filter'])}"
         + (f"; segment kinds: {','.join(d['segment_kinds'])}" if d["segment_kinds"] else "")
         + (f"; around {d['around']}" if d["around"] else ""),
         f"note: {d['note']}",
         "units: µs on the map's axis; path segments are contiguous and sum to the span; work = the launch's own "
         "CTA work, handoff = release delay or transit + poll, skew = waiting for the last sender, wait = a marked wait inside the launch that no other launch explains, slot = previous CTA end to release (includes resident time), launch = before "
         "the first kernel; prodw = consumer resident while its producer still worked (overlapped, not on the span)",
         f"matched: {t['segments']} segments, {t['on_span_us']} µs ({t['pct_of_span']}% of the span) = work "
         f"{t['work']} + handoff {t['handoff']} + skew {t['skew']} + wait {t['wait']} + slot {t['slot']} + launch {t['launch']}; prodw "
         f"{t['producer_working_us']}"]
    if d.get("groups") is not None:
        gs = d["groups"]
        W = _w([str(g["key"]) for g in gs], 8, 60)
        if any(g.get("comm_excluded_launches") for g in gs):
            L.append("incomplete = launches without a complete communication breakdown (included in raw path time)")
        L.append(f"by {d['by']} ({d['n_groups']} groups):")
        L.append(f"  {d['by']:<{W}} {'segs':>5} {'launch':>6} {'on_span':>9} {'%span':>6} {'work':>9} {'handoff':>8} "
                 f"{'skew':>7} {'wait':>7} {'slot':>7} {'launch':>7} {'prodw':>8} {'per_l':>8}")
        for g in gs:
            L.append(f"  {_cut(g['key'], W):<{W}} {g['segments']:>5} {g['launches']:>6} {g['on_span_us']:>9.1f} "
                     f"{_f(g['pct_of_span'], '6.2f', 6)} {g['work']:>9.1f} {g['handoff']:>8.1f} {g['skew']:>7.1f} {g['wait']:>7.1f} {g['slot']:>7.1f} "
                     f"{g['launch']:>7.1f} {g['producer_working']:>8.1f} {_f(g['per_launch_us'], '8.2f', 8)}")
            if g.get("inverted_segments"):
                L[-1] += f"  reversed={g['inverted_segments']} ({g['inverted_us']} µs)"
            if g.get("comm_excluded_launches"):
                L[-1] += f"  incomplete={g['comm_excluded_launches']}"
        L += _more(d["n_groups"], len(gs))
        return "\n".join(L)
    rows = d["rows"]
    W = _w([r["node"] for r in rows], 8, 40)
    P = _w([str(r["producer"] or "-") for r in rows], 8, 40)
    L.append(f"  {'i':>5} {'kind':<8} {'node':<{W}} {'cta':>5} {'start':>10} {'end':>10} {'us':>8} "
             f"{'producer':<{P}} {'pcta':>5} {'prodw':>8}")
    for r in rows:
        L.append(f"  {r['i']:>5} {r['kind']:<8} {_cut(r['node'], W):<{W}} {_cta(r['cta']):>5} {r['start']:>10.2f} "
                 f"{r['end']:>10.2f} {r['us']:>8.2f} {_cut(r['producer'] or '-', P):<{P}} "
                 f"{_cta(r['producer_cta']):>5} {r['producer_working_us']:>8.2f}" + (f"  {r['phase_label']}" if r.get("phase_label") else ""))
    L += _more(d["n_rows"], len(rows))
    return "\n".join(L)


# ------------------------------------------------------------------------------------------- ctas


def _coords(cta: int, grid) -> tuple:
    if not grid:
        return None, None, None
    g = list(grid) + [1, 1, 1]
    gx, gy = max(1, int(g[0])), max(1, int(g[1]))
    return cta % gx, (cta // gx) % gy, cta // (gx * gy)


def _sm_index(m: Mapping) -> dict:
    by: dict = defaultdict(list)
    for n in m.get("nodes", []):
        if MI.is_cupti_only(n):
            continue
        for c in n.get("ctas", []):
            if c[1] is not None and c[1] >= 0 and c[5] is not None:
                by[c[1]].append((c[5], n["name"], c[0], c[2]))
    for v in by.values():
        v.sort()
    return {k: (np.array([x[0] for x in v]), v) for k, v in by.items()}


def resolve_launch(m: Mapping, spec: str) -> list:
    """``NAME`` (a node name) or ``KERNEL[:N]`` (as ``summary --launch``: the longest launch of the kernel on the
    path, or the N-th in path order) -> [node]."""
    nodes = m.get("nodes", [])
    n = next((x for x in nodes if x["name"] == spec), None)
    if n is not None:
        return [n]
    k, _, i = spec.partition(":")
    w = MI.find_launch(m, k, int(i) if i else None)
    if w is None:
        raise KeyError(f"no node named {spec} and no launch of kernel {k} on the path")
    return [next(x for x in nodes if x["name"] == w[2])]


def ctas_query(m: Mapping, flt: Filter, launch: Optional[str] = None, group_by: str = "job", late: int = 10,
               late_by: str = "end", top: int = 60) -> dict:
    if launch and flt.node_filters():
        raise ValueError("--launch selects one launch: drop --kernel / --name / --layer, or drop --launch to pool "
                         "every matching launch")
    nodes = resolve_launch(m, launch) if launch else [n for n in m.get("nodes", []) if flt.node(n)]
    pbn = path_by_node(m)
    if flt.on_path:
        nodes = [n for n in nodes if n["name"] in pbn]
    if flt.window:
        nodes = [n for n in nodes if (sp := node_span(n)) and _overlaps(sp[0], sp[3], flt.window)]
    cupti = [n["name"] for n in nodes if n.get("source") == "cupti" or n.get("cupti")]
    nodes = [n for n in nodes if n["name"] not in cupti and node_span(n)]
    if not nodes:
        raise KeyError("no launch with CTA records matches")
    recs = []
    for n in nodes:
        t0 = node_span(n)[0]
        job_of = {}
        if group_by == "job":
            for j in MI.cta_jobs(n):
                for c in j["ids"]:
                    job_of[c] = j["job"]
        onp = (pbn.get(n["name"]) or {}).get("ctas", set())
        for c in n["ctas"]:
            if c[2] is None or c[5] is None:
                continue
            w = c[3]
            x, y, z = _coords(c[0], n.get("grid"))
            recs.append({"node": n["name"], "cta": c[0], "sm": c[1] if c[1] is not None and c[1] >= 0 else None,
                         "x": x, "y": y, "z": z, "job": job_of.get(c[0]),
                         "start": c[2] - t0, "waited": None if w is None else w - t0, "main": None if c[4] is None else c[4] - t0,
                         "end": c[5] - t0, "wait": None if w is None else w - c[2],
                         "work": None if w is None else c[5] - w, "dur": c[5] - c[2],
                         "abs_start": c[2], "on_path": c[0] in onp})
    gk = _group_key(group_by)
    groups: dict = {}
    for r in recs:
        groups.setdefault(gk(r), []).append(r)
    metrics = ("start", "wait", "work", "end")
    grows = []
    for k, rs in sorted(groups.items(), key=lambda kv: sort_key(kv[0])):
        sms = {r["sm"] for r in rs}
        d = {"group": k, "ctas": len(rs), "sms": None if None in sms else len(sms)}
        for mt in metrics:
            v = [r[mt] for r in rs if r[mt] is not None]
            d[mt] = {"n": len(v), "p10": pct(v, 10), "p50": pct(v, 50), "p90": pct(v, 90), "max": _r(max(v, default=None))}
        grows.append(d)
    incomplete = {r["node"] for r in recs if r["sm"] is None}
    per_sm = Counter(Counter((r["node"], r["sm"]) for r in recs if r["node"] not in incomplete).values())
    med = {}
    for mt in metrics:
        values = [r[mt] for r in recs if r[mt] is not None]
        med[mt] = median(values) if values else None
    key = {"end": "end", "work": "work", "start": "start", "wait": "wait", "dur": "dur"}[late_by]
    lates = sorted((r for r in recs if r[key] is not None), key=lambda r: -r[key])[:late] if late else []
    smi = _sm_index(m) if lates else {}
    lrows = []
    for r in lates:
        why = {mt + "_excess_us": None if r[mt] is None else _r(r[mt] - med[mt])
               for mt in ("start", "wait", "work")}
        holder = None
        if r["sm"] in smi:
            ends, v = smi[r["sm"]]
            j = int(np.searchsorted(ends, r["abs_start"], "right")) - 1
            while j >= 0 and v[j][1] == r["node"] and v[j][2] == r["cta"]:
                j -= 1
            if j >= 0 and r["abs_start"] - v[j][0] <= SLOT_GAP_US:
                holder = {"node": v[j][1], "cta": v[j][2], "ended_before_us": _r(r["abs_start"] - v[j][0])}
        dom = max(why, key=lambda k2: why[k2] or 0)
        reason = {"start_excess_us": "started late" + (f" (SM {r['sm']} slot: {holder['node']} cta {holder['cta']} "
                                                         f"ended {holder['ended_before_us']} µs before)" if holder
                                                        else " (SM unknown)" if r["sm"] is None
                                                        else " (no nearby recorded CTA end on this SM)"),
                  "wait_excess_us": "longer start-to-release interval",
                  "work_excess_us": "longer release-to-end interval"}[dom] if (why[dom] or 0) > 0 else "no positive measured excess"
        lrows.append({k2: (_r(v2) if isinstance(v2, float) else v2) for k2, v2 in r.items() if k2 != "abs_start"}
                     | why | {"slot_holder": holder, "reason": reason})
    note = "Work is elapsed time after release, including internal waits, not compute time."
    if incomplete:
        note += f" Missing SM IDs: {len(incomplete)} launches excluded from CTAs per SM."
    missing = sum(r["waited"] is None for r in recs)
    if missing:
        note += f" Missing release: {missing} CTAs excluded from wait and work statistics."
    return {"schema": "ctamap.ctas/1", "map": map_head(m), "filter": flt.to_json(), "launch": launch,
            "units": "us", "note": (caveat(m, flt.window) + " " + note).strip(), "launches": [n["name"] for n in nodes][:50], "n_launches": len(nodes),
            "cupti_only": cupti, "ctas": len(recs), "group_by": group_by, "n_groups": len(grows),
            "ctas_per_sm": dict(sorted(per_sm.items())), "median": {k2: _r(v2) for k2, v2 in med.items()},
            "groups": grows[:top] if top else grows, "late_by": late_by, "late": lrows}


def _group_key(g: str):
    if g in ("job", "sm", "x", "y", "z", "node"):
        return lambda r: r[g] if r[g] is not None else "-"
    if g in ("gx", "gy", "gz"):
        return lambda r: "-" if r[g[1]] is None else r[g[1]]
    if g.startswith("mod:"):
        k = int(g[4:])
        return lambda r: r["cta"] % k
    if g == "none":
        return lambda r: "all"
    raise ValueError(f"--group-by {g}: job, sm, node, gx, gy, gz, mod:K or none")


def render_ctas(d: Mapping) -> str:
    mp = d["map"]
    L = [f"schema: {d['schema']}",
         f"{map_text(mp)} {MI.gpu_label(mp)}; "
         + (f"launch {d['launches'][0]}" if d["n_launches"] == 1 else
            f"{d['n_launches']} launches (filter: {_ftext(d['filter'])})") + f", {d['ctas']} CTAs",
         f"note: {d['note']}",
         "units: µs relative to each launch's first CTA start; wait = start..released (waited), work = released.."
         "end, end = CTA end; p10/p50/p90/max over the CTAs of the group",
         "CTAs per SM (per launch; most frequent first): " + ", ".join(
             f"{k} on {v} SMs" for k, v in sorted(d["ctas_per_sm"].items(), key=lambda kv: -kv[1])[:8])
         + (" ..." if len(d["ctas_per_sm"]) > 8 else "" if d["ctas_per_sm"] else "unavailable")]
    if d["cupti_only"]:
        L.append(f"skipped (CUPTI interval only, no CTA records): {', '.join(d['cupti_only'][:10])}")
    W = _w([str(g["group"]) if g["group"] != "unrecorded" else "unrecorded (no warp rows)" for g in d["groups"]], 6,
           30)
    L.append(f"by {d['group_by']}:")
    L.append(f"  {d['group_by']:<{W}} {'ctas':>6} {'sms':>4} | {'start p50/p90/max':>20} | {'wait p50/p90/max':>20} | "
             f"{'work p10/p50/p90/max':>27} | {'end p10/p50/p90/max':>27}")
    for g in d["groups"]:
        c = lambda mt, ks: "/".join(_f(g[mt][k], ".2f", 1) for k in ks)  # noqa: E731
        gname = "unrecorded (no warp rows)" if g["group"] == "unrecorded" else g["group"]
        L.append(f"  {_cut(gname, W):<{W}} {g['ctas']:>6} {_f(g['sms'], '4d', 4)} | {c('start', ('p50', 'p90', 'max')):>20} | "
                 f"{c('wait', ('p50', 'p90', 'max')):>20} | {c('work', ('p10', 'p50', 'p90', 'max')):>27} | "
                 f"{c('end', ('p10', 'p50', 'p90', 'max')):>27}")
    L += _more(d["n_groups"], len(d["groups"]))
    if d["late"]:
        md = d["median"]
        L.append(f"latest {len(d['late'])} CTAs by {d['late_by']} (excess = vs the median CTA: start {md['start']}, "
                 f"wait {md['wait']}, work {md['work']}, end {md['end']}; P = on the critical path):")
        N = _w([r["node"] for r in d["late"]], 6, 36)
        L.append(f"  {'node':<{N}} {'cta':>6} {'x,y,z':>11} {'sm':>4} {'start':>7} {'wait':>7} {'work':>7} {'end':>7} "
                 f"{'+start':>7} {'+wait':>7} {'+work':>7}  why")
        for r in d["late"]:
            L.append(f"  {_cut(r['node'], N):<{N}} {r['cta']:>5}{'P' if r['on_path'] else ' '} "
                     f"{(f'{r[chr(120)]},{r[chr(121)]},{r[chr(122)]}' if r['x'] is not None else '-'):>11} "
                     f"{_f(r['sm'], '4d', 4)} {r['start']:>7.2f} "
                     f"{_f(r['wait'], '7.2f', 7)} {_f(r['work'], '7.2f', 7)} {r['end']:>7.2f} {r['start_excess_us']:>+7.2f} "
                     f"{_f(r['wait_excess_us'], '+7.2f', 7)} {_f(r['work_excess_us'], '+7.2f', 7)}  {r['reason']}")
    return "\n".join(L)


# ------------------------------------------------------------------------------------------- phases


def phase_table(m: Mapping, flt: Filter, by: str = "kind", launch: Optional[str] = None,
                counters: bool = False) -> dict:
    if launch and flt.node_filters():
        raise ValueError("--launch selects one launch: drop --kernel / --name / --layer, or drop --launch to pool "
                         "every matching launch")
    nodes = resolve_launch(m, launch) if launch else [n for n in m.get("nodes", []) if flt.node(n)]
    pbn = path_by_node(m)
    if flt.window:
        nodes = [n for n in nodes if (sp := node_span(n)) and _overlaps(sp[0], sp[3], flt.window)]
    keyf = {"kind": lambda n: n.get("kind", n["name"]), "op": lambda n: op_of(n["name"]), "node": lambda n: n["name"],
            "layer": lambda n: layer_key(n["name"])}.get(by)
    if keyf is None:
        raise ValueError(f"--by {by}: kind, op, node or layer")
    acc: dict = {}
    iterations = []
    n_ctas = n_launch = n_all = 0
    src = Counter()
    for n in nodes:
        warps = n.get("warps") or {}
        onp = (pbn.get(n["name"]) or {}).get("ctas", set())
        n_all += len(onp) if flt.on_path else len(n.get("ctas", []))
        ph = n.get("phases", [])
        # Counted loops keep all device counts even when only a few CTA timestamps are retained.
        counts = Counter(count for cta, ws in (n.get("warp_iterations") or {}).items()
                         if not flt.on_path or int(cta) in onp for count in ws.values() if count is not None)
        if counts:
            iterations.append({"node": n["name"], "source": "device_counter",
                               "population": "path CTAs" if flt.on_path else "all recorded CTAs",
                               "warps_by_count": {str(k): v for k, v in sorted(counts.items())}})
        used = False
        for cta, rows in warps.items():
            if flt.on_path and int(cta) not in onp:
                continue
            used = True
            n_ctas += 1
            role_of_warp = {}
            for r in rows:
                role_of_warp[r[0]] = str(r[1])
                st = r[2] if len(r) > 2 else None
                for name, a, b in OV.warp_spans(ph, r):
                    d = acc.setdefault((keyf(n), str(r[1]), name), {"us": [], "at": [], "ctas": set(), "nodes": set(),
                                                                    "ivs": []})
                    d.setdefault("issue", set()).add(MI.issue_kind(n, name))
                    d["us"].append(b - a)
                    if st is not None:
                        d["at"].append(b - st)
                    d["ctas"].add((n["name"], cta))
                    d["nodes"].add(n["name"])
                    d["ivs"].append((a, b))
            for w, name, tot, cnt in (n.get("acc") or {}).get(cta, []):
                d = acc.setdefault((keyf(n), role_of_warp.get(w, "?"), f"{name} (acc)"),
                                   {"us": [], "at": [], "ctas": set(), "nodes": set(), "ivs": [], "count": []})
                d["us"].append(tot)
                d.setdefault("count", []).append(cnt)
                d["ctas"].add((n["name"], cta))
                d["nodes"].add(n["name"])
        # Launch-wide medians have no CTA identity; never attribute them to the critical path.
        if not flt.on_path and n.get("warp_summary") and not warps:
            used = True
            src["warp_summary"] += 1
            for role, ws in n["warp_summary"].items():
                pts = sorted((v, p) for p, v in ws.items() if p != "warps" and v is not None
                             and (p in ph or not p.endswith((".acc_us", ".count"))))
                for (ta, _), (tb, pb) in zip(pts, pts[1:]):
                    d = acc.setdefault((keyf(n), role, pb), {"us": [], "at": [], "ctas": set(), "nodes": set(),
                                                            "ivs": []})
                    d.setdefault("issue", set()).add(MI.issue_kind(n, pb))
                    d["us"].append(tb - ta)
                    d["at"].append(tb)
                    d["nodes"].add(n["name"])
        if used and warps:
            src["warps"] += 1
        n_launch += used
    ov = OV.Overlay(m) if counters else None
    rows = []
    for (g, role, phase), d in acc.items():
        r = {"group": g, "role": role, "lane": "loader" if MI.is_loader(role) else "compute", "phase": phase,
             "issue": OV._merge(d.get("issue") or {None}),
             "samples": len(d["us"]), "ctas": len(d["ctas"]), "launches": len(d["nodes"]),
             "us_med": pct(d["us"], 50), "us_p90": pct(d["us"], 90), "us_max": _r(max(d["us"])),
             "at_med": pct(d["at"], 50) if d["at"] else None}
        if d.get("count"):
            r["count_med"] = pct(d["count"], 50)
            r["count_source"] = "acc_mod_32768"
        if ov and d["ivs"]:
            r.update(ov.over(d["ivs"]))
        rows.append(r)
    order = defaultdict(float)
    for r in rows:
        order[r["group"]] += (r["us_med"] or 0) * (0 if "(acc)" in r["phase"] or r["phase"] == "waited" else 1)
    rows.sort(key=lambda r: (-order[r["group"]], sort_key(r["group"]), r["lane"] != "compute", r["role"],
                             "(acc)" in r["phase"], r["at_med"] if r["at_med"] is not None else 1e18))
    return {"schema": "ctamap.phases/1", "map": map_head(m), "filter": flt.to_json(), "launch": launch, "by": by,
            "units": "us", "note": caveat(m, flt.window), "launches": n_launch, "ctas_with_warps": n_ctas, "ctas_all": n_all,
            "device_iterations": iterations, "source": dict(src), "counters": ov.meta() if ov else None, "rows": rows}


def compare_phases(cur: Mapping, prev: Mapping) -> dict:
    """``cur`` and ``prev`` phase tables -> rows joined on (group, role, phase) with both medians and the delta."""
    pk = {(r["group"], r["role"], r["phase"]): r for r in prev["rows"]}
    rows = []
    seen = set()
    for r in cur["rows"]:
        k = (r["group"], r["role"], r["phase"])
        seen.add(k)
        p = pk.get(k)
        rows.append({**r, "prev_us_med": p["us_med"] if p else None, "prev_samples": p["samples"] if p else 0,
                     "delta_us_med": _r(r["us_med"] - p["us_med"]) if p and r["us_med"] is not None
                     and p["us_med"] is not None else None})
    for k, p in pk.items():
        if k not in seen:
            rows.append({**{x: p[x] for x in ("group", "role", "lane", "phase", "at_med")}, "issue": None, "samples": 0, "ctas": 0,
                         "launches": 0, "us_med": None, "us_p90": None, "us_max": None, "prev_us_med": p["us_med"],
                         "prev_samples": p["samples"], "delta_us_med": None})
    for row in rows:
        old = pk.get((row["group"], row["role"], row["phase"]))
        row["prev_issue"] = old.get("issue") if old else None
        if old and "counters" in old:
            row["prev_pm"] = {key: old[key] for key in ("counters", "ranks", "subsample_intervals",
                                                        "positive_intervals", "intervals_without_full_sample") if key in old}
        if old and "count_med" in old:
            row["prev_count_med"] = old["count_med"]
            row["prev_count_source"] = old.get("count_source", "unknown")
    differ = [{k: r[k] for k in ("group", "role", "phase", "prev_issue", "issue")} for r in rows
              if r["samples"] and r["prev_samples"] and r["issue"] != r["prev_issue"]]
    vs = {key: prev[key] for key in ("map", "launches", "ctas_with_warps", "source", "device_iterations", "counters")
          if key in prev}
    vs["issue_differences"] = differ
    if cur.get("counters") or prev.get("counters"):
        a, b = (t.get("counters") or {} for t in (cur, prev))
        ma, mb = (t.get("metrics_by_label", {}) for t in (a, b))
        common = set(a.get("labels", ())) & set(b.get("labels", ()))
        vs["different_metrics"] = sorted(k for k in common if ma.get(k) and mb.get(k) and ma[k] != mb[k])
        vs["unknown_metrics"] = sorted(k for k in common if not ma.get(k) or not mb.get(k))
        if a and b:
            def conditions(meta):
                alignment = meta.get("alignment")
                fields = {k: meta.get(k) for k in ("scope", "pass", "interval_ns", "sample_margin_ns")}
                if isinstance(alignment, Mapping):
                    fields.update(alignment_method=alignment.get("method"), alignment_verified=alignment.get("verified"))
                return fields

            left, right = conditions(a), conditions(b)
            vs["counter_differences"] = {
                k: {"current": left.get(k), "previous": right.get(k)}
                for k in sorted(left.keys() | right.keys()) if left.get(k) != right.get(k)
            }
    return {**cur, "vs": vs, "rows": rows}



def render_phases(d: Mapping) -> str:
    mp = d["map"]
    vs = d.get("vs")
    L = [f"schema: {d['schema']}",
         f"{map_text(mp)} {MI.gpu_label(mp)}; "
         + (f"launch {d['launch']}" if d["launch"] else f"filter: {_ftext(d['filter'])}") + f"; by {d['by']}",
         f"note: {d['note']}",
         "units: µs; a phase runs from the previous mark the warp passed to its own mark (waited = resident before "
         "release); med/p90/max over the warps of the group; at = median time of the mark after the warp's start; "
         "(acc) = accumulated loop phase: summed µs per warp, count = iterations modulo 32768",
         f"records: retained warp timestamps for {d['ctas_with_warps']} of {d['ctas_all']} selected CTAs; "
         f"{d['launches']} launches contributed records"
         + (f"; {d['source'].get('warp_summary')} launches from warp_summary medians only" if d["source"].get(
             "warp_summary") else "")]
    for prefix, table in (("", d), ("vs ", vs or {})):
        items = table.get("device_iterations", [])
        if not items and (d.get("device_iterations") or (vs or {}).get("device_iterations")):
            L.append(prefix + "device iterations: not recorded")
        for item in items:
            hist = ", ".join(f"{k}×: {v}" for k, v in item["warps_by_count"].items())
            L.append(f"{prefix}device iterations → warps: {item['node']} ({item['population']}): {hist}")
    if vs:
        L.append(f"vs: {map_text(vs['map'])[5:]} ({vs['ctas_with_warps']} CTAs with warp rows "
                 f"in {vs['launches']} launches); delta = this map - vs")
    if any(r.get("issue") or r.get("prev_issue") for r in d["rows"]):
        L.append("stamps: " + MI.ISSUE_NOTE)
    if vs and vs.get("issue_differences"):
        kind = {None: "ordered", "all": "at submission", "some": "some at submission"}
        names = list(dict.fromkeys(f"{r['group']} {r['phase']} ({kind[r['issue']]}, vs {kind[r['prev_issue']]})"
                                   for r in vs["issue_differences"]))
        L.append("WARNING: the two maps stamped these phases differently: "
                 + ", ".join(names[:10]) + (f" and {len(names) - 10} more" if len(names) > 10 else "")
                 + ". Their deltas (!) and those of the phases after them do not show a change of the kernel")
    previous = (vs or {}).get("counters") or {}
    labs = (d.get("counters") or {}).get("labels") or []
    clabs = [x for x in COUNTER_TEXT if x in labs or x in previous.get("labels", [])]
    if clabs:
        if d.get("counters"):
            L.extend(_counter_notes(d["counters"]))
        if vs:
            if previous:
                L.extend("vs " + line for line in _counter_notes(previous))
            if not previous or not labs:
                L.append("  Missing counters: " + ("vs" if not previous else "current"))
            for field, values in vs.get("counter_differences", {}).items():
                current, prior = values["current"], values["previous"]
                L.append(f"  PM {field}: {current if current is not None else 'unknown'} vs "
                         f"{prior if prior is not None else 'unknown'}")
            for key, reason in (("different_metrics", "different metrics"), ("unknown_metrics", "unknown metric source")):
                if vs.get(key):
                    L.append(f"  {reason} for same label: " + ", ".join(vs[key]))
    ch = (f" {'full/n':>10}" if clabs else "") + "".join(f" {OV.short(x):>15}" for x in clabs)

    def phase_cells(row):
        return f" {OV._phase_support(row):>10}" + _counter_cells(row, clabs)

    rows = d["rows"]
    G = _w([str(r["group"]) for r in rows], 6, 36)
    R = _w([r["role"] for r in rows], 4, 14)
    marks = [MI.issue_mark(r) + ("!" if vs and r["samples"] and r["prev_samples"] and r.get("issue") != r.get("prev_issue")
                                 else "") for r in rows]
    names = [_cut(r["phase"], 22 - len(k)) + k for r, k in zip(rows, marks)]
    P = _w(names, 5, 22)
    L.append(f"  {d['by']:<{G}} {'role':<{R}} {'lane':<7} {'phase':<{P}} {'warps':>6} {'ctas':>5} {'launch':>6} "
             f"{'at':>8} {'med':>8} {'p90':>8} {'max':>8}" + (f" {'vs_med':>8} {'delta':>8}" if vs else "") + ch)
    prefix_width = len(L[-1]) - len(ch)
    for r, shown in zip(rows, names):
        L.append(f"  {_cut(r['group'], G):<{G}} {_cut(r['role'], R):<{R}} {r['lane']:<7} {_cut(shown, P):<{P}} "
                 f"{r['samples']:>6} {r['ctas']:>5} {r['launches']:>6} {_f(r['at_med'], '8.2f', 8)} "
                 f"{_f(r['us_med'], '8.2f', 8)} {_f(r['us_p90'], '8.2f', 8)} {_f(r['us_max'], '8.2f', 8)}"
                 + (f" {_f(r.get('prev_us_med'), '8.2f', 8)} {_f(r.get('delta_us_med'), '+8.2f', 8)}" if vs else "")
                 + (phase_cells(r) if clabs else ""))
        if clabs and r.get("prev_pm"):
            L.append("    vs counters:".ljust(prefix_width) + phase_cells(r["prev_pm"]))
        if "count_med" in r or "prev_count_med" in r:
            L.append(f"    accumulated count median: {r.get('count_med', '-')}"
                     + (f" vs {r.get('prev_count_med', '-')}" if vs else ""))
    if not rows:
        L.append("  (no warp records for the matching launches: Level 1 kernels record no phases)")
    return "\n".join(L)

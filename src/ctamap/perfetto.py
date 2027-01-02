"""Export a map to the Chrome trace-event JSON format, which ui.perfetto.dev and chrome://tracing open: the map for a
person (agents read the text commands). Times are µs (``ts`` / ``dur``) on the map's axis, the times ``ctamap
launches`` / ``path`` / ``summary`` print (``metadata.axis_shift_us``: add it for the shared multi-GPU axis), moved
so that no event is negative (Perfetto drops those): trace time 0 is map time ``metadata.trace_zero_us``.

One process per GPU (``GPU <rank>``, sorted by rank). The map's own GPU has, top to bottom:

- ``critical path``: one slice per path segment named as ``ctamap path`` / ``summary`` name it, ``work <node> <µs>``,
  ``handoff <producer> -> <node> <µs>``, ``slot <node> <µs>``, ``launch <node> <µs>`` (args: µs, CTA, producer,
  producer-working µs);
- ``no compute``: the amber intervals (no recorded compute span);
- per kernel on the path, one track per CTA job and lane, ``<kind> [<job>] compute lane`` / ``... loader lane``: a
  slice per launch (first start .. last end of the job's CTAs, args: CTA range, path CTA) with the phases of the CTA
  on the path inside it (median over the lane's warps, a phase from the previous mark to its own; without warp
  records the CTA's ``wait`` and ``work``); launches that overlap in time go to a second track of the same name (#2);
  flow arrows follow the critical path from launch to launch;
- ``other launches``: launches with no path segment, packed by time;
- optionally (``warps=True``) one track per warp of the CTAs on the path;
- counter tracks ``1. DRAM read``, ``2. ...`` with the value in ``% of peak`` (Perfetto names them ``<name> % of
  peak``), DRAM read first.

Every other GPU of ``rank_counters`` gets a process with its counter tracks (its kernels are in its own map).
``window=(t0, t1)`` (µs, map axis) keeps the launches, segments and samples overlapping it (``ctamap export --launch``
/ ``--window``): small files around one launch.
"""
from __future__ import annotations

import json
from typing import Mapping, Optional

from . import info as MI
from . import overlay as OV
from .diff import wait_name

NAMES = {"dram_read_pct": "DRAM read", "dram_write_pct": "DRAM write", "sm_active_pct": "SM active",
         "tensor_pct": "tensor pipe", "warps_active_pct": "warps active", "l2_pct": "L2", "nvlink_rx_pct": "NVLink rx",
         "nvlink_tx_pct": "NVLink tx"}
UNIT = "% of peak"


def _ns(t: float) -> int:
    return int(round(float(t) * 1000.0))


class _Trace:
    def __init__(self, sh: float):
        self.ev: list = []
        self.sh = sh
        self.tids: dict = {}

    def process(self, pid: int, name: str, sort: int) -> None:
        self.ev.append({"ph": "M", "pid": pid, "name": "process_name", "args": {"name": name}})
        self.ev.append({"ph": "M", "pid": pid, "name": "process_sort_index", "args": {"sort_index": sort}})

    def thread(self, pid: int, name: str, sort: int) -> int:
        tid = self.tids[pid] = self.tids.get(pid, 0) + 1
        self.ev.append({"ph": "M", "pid": pid, "tid": tid, "name": "thread_name", "args": {"name": name}})
        self.ev.append({"ph": "M", "pid": pid, "tid": tid, "name": "thread_sort_index", "args": {"sort_index": sort}})
        return tid

    def x(self, pid: int, tid: int, name: str, a, b, cat: str, args=None, clip=None) -> Optional[tuple]:
        """A complete slice [a, b] µs (clipped to ``clip`` = (a_ns, b_ns) so children nest exactly); returns its ns
        interval."""
        if a is None or b is None:
            return None
        a_ns, b_ns = _ns(a + self.sh), _ns(b + self.sh)
        if clip is not None:
            a_ns, b_ns = max(a_ns, clip[0]), min(b_ns, clip[1])
        if b_ns < a_ns:
            return None
        self.ev.append({"ph": "X", "pid": pid, "tid": tid, "name": name, "cat": cat, "ts": a_ns / 1000.0,
                        "dur": (b_ns - a_ns) / 1000.0, "args": args or {}})
        return a_ns, b_ns


def _sequential(spans) -> list:
    """Phase spans of one lane (medians over its warps, so neighbours can overlap) as a sequence: each starts no
    earlier than the previous one ends; empty ones are dropped."""
    out, t = [], None
    for ph, a, b in sorted(spans, key=lambda x: (x[1], x[2])):
        a = a if t is None else max(a, t)
        if b > a:
            out.append((ph, a, b))
            t = b
    return out


def _pack(lanes: list, a: float, b: float) -> int:
    """Index of the first sub-track whose last slice ended by ``a`` (time-ordered input)."""
    for i, end in enumerate(lanes):
        if a >= end:
            lanes[i] = b
            return i
    lanes.append(b)
    return len(lanes) - 1


def to_trace(m: Mapping, warps: bool = False, window: Optional[tuple] = None) -> dict:
    meta = m.get("meta") or {}
    identity = MI.gpu_identity(m)
    # Allocate a separate trace process when a local device has no distributed rank.
    remote = m.get("rank_counters") or {}
    rank = int(identity["rank"]) if identity["rank"] is not None else max(map(int, remote), default=-1) + 1
    pid = rank + 1
    sh_axis = float((m.get("axis") or {}).get("shift_us") or 0.0)
    sh = 0.0  # times stay on the map's axis (the one `ctamap launches` / `path` print); the shift is in the metadata
    W = (float(window[0]), float(window[1])) if window else None
    inw = (lambda a, b: True) if W is None else (lambda a, b: b >= W[0] and a <= W[1])  # noqa: E731
    T = _Trace(sh)
    key = " ".join(str(x) for x in (meta.get("key", meta.get("name", "step")), meta.get("version") or "") if x)
    T.process(pid, f"{MI.gpu_label(identity) or 'local process'} ({key})" + (f" window [{W[0]:.1f}, {W[1]:.1f}] µs" if W else ""), rank)
    nodes = {n["name"]: n for n in m.get("nodes", [])}
    path = [s for s in m.get("path", []) if inw(min(s["start"], s["end"]), max(s["start"], s["end"]))]

    # one track; a segment that overlaps the previous one (a walk across parallel branches, or an inverted
    # segment) goes to "critical path #2" instead of breaking Perfetto's nesting
    cp_end: list = []
    cp_tid: dict = {}
    for k, s in enumerate(sorted(path, key=lambda s: (min(s["start"], s["end"]), max(s["start"], s["end"])))):
        a, b = s["start"], s["end"]
        lane = _pack(cp_end, _ns(min(a, b)) / 1000.0, _ns(max(a, b)) / 1000.0)
        if lane not in cp_tid:
            cp_tid[lane] = T.thread(pid, "critical path" + (f" #{lane + 1} (overlapping segments)" if lane else ""),
                                    0 if not lane else lane)
        tp = cp_tid[lane]
        us = round(b - a, 3)
        args = {"segment_kind": s["kind"], "node": s["node"], "us": us, "cta": s["cta"]}
        if s.get("producer"):
            args["producer"] = f"{s['producer'][0]} cta {s['producer'][1]}"
        if s.get("wait_producer"):
            args["producer_working_us"] = s["wait_producer"]
        if s.get("inner"):
            args["of_it_waiting"] = [f"{p} {w} us in {n} passes on {on or '?'}" for p, w, n, on in s["inner"]]
        if b < a:  # the walk's inverted segment (CTA ended before its producer's last CTA): a point, flagged
            args["inverted"] = True
        if s["kind"] == "handoff" and s.get("producer"):  # named as the CLI names it: handoff producer -> consumer
            label = f"handoff {s['producer'][0]} -> {s['node']}"
        elif s["kind"] == "wait":
            label = wait_name(s["node"], s.get("phase"), s.get("on"))
        else:
            label = f"{s['kind']} {s['node']}"
        if s["cta"] is None or s["cta"] < 0:
            args["cta"] = "CUPTI interval (no CTA records)"
        T.x(pid, tp, f"{label} {us:.2f} µs", a, max(a, b), "path", args)
    tg = T.thread(pid, "no compute (no recorded compute span)", max(1, len(cp_end)))
    for a, b in MI.compute_gaps(m)["gaps"]:
        if inw(a, b):
            T.x(pid, tg, "no compute", a, b, "gap", {"us": round(b - a, 3)})

    # kernels on the path: one track per (kind, job, lane), packed when launches overlap
    on_path: dict = {}  # from the whole path: a path launch whose CTAs overlap the window is drawn as one
    for s in m.get("path", []):
        if s["kind"] == "work":
            on_path.setdefault(s["node"], []).append(s["cta"])
    tracks: dict = {}  # (kind, job, lane, i) -> tid
    pack: dict = {}  # (kind, job, lane) -> [end of the last slice per sub-track]
    sorts: dict = {}
    where: dict = {}  # node -> (tid, (a_ns, b_ns)) of its compute-lane slice with the path CTA

    def track_for(kind: str, job: str, lane: str, a: float, b: float, base: int) -> int:
        k3 = (kind, job, lane)
        i = _pack(pack.setdefault(k3, []), a, b)
        k4 = k3 + (i,)
        if k4 not in tracks:
            if k3 not in sorts:
                sorts[k3] = base
            jl = "CTAs without warp rows" if job == "unrecorded" else job
            label = f"{kind}{'' if jl in ('all', '') else f' [{jl}]'} {lane} lane" + (f" #{i + 1}" if i else "")
            tracks[k4] = T.thread(pid, label, sorts[k3] + i)
        return tracks[k4]

    order = 0
    for name in on_path:
        n = nodes.get(name)
        if not n or not n.get("ctas"):
            continue
        sp = [(c[2], c[5]) for c in n["ctas"] if c[2] is not None and c[5] is not None]
        if not sp or not inw(min(x[0] for x in sp), max(x[1] for x in sp)):
            continue
        order += 1
        kind = str(n.get("kind", name))
        pcta = on_path[name][0]
        ps = OV.phase_spans(n, pcta)
        row = next((c for c in n["ctas"] if c[0] == pcta), None)
        jobs = sorted(MI.cta_jobs(n), key=lambda j: pcta not in set(j["ids"]))  # the path CTA's job first
        for jn, j in enumerate(jobs):
            has = pcta in set(j["ids"])
            a, b = j["first_start"], j["last_end"]
            jargs = {"node": name, "ctas": j["ctas"], "n": j["n"], "kind": kind, "grid": n.get("grid"),
                     "source": n.get("source", "stamp")}
            lanes = ["compute"] + (["loader"] if has and "loader" in ps else [])
            for lane in lanes:
                base = 100 * order
                tid = track_for(kind, j["job"], lane, a, b, base + (1 if lane == "loader" else 2 * jn))
                iv = T.x(pid, tid, name if lane == "compute" else f"{name} (loader warps)", a, b, kind,
                         {**jargs, "path_cta": pcta if has else None})
                if not iv or not has:
                    continue
                if lane == "compute":
                    where[name] = (tid, iv)
                d = ps.get(lane)
                if d:
                    for ph, pa, pb in _sequential(d["spans"]):
                        T.x(pid, tid, ph, pa, pb, f"phase.{lane}",
                            {"us": round(pb - pa, 3), "cta": pcta, "warps": d["warps"], "roles": d["roles"],
                             "lane": lane}, clip=iv)
                elif lane == "compute" and row is not None:
                    w = row[3] if row[3] is not None else row[2]
                    if w > row[2]:
                        T.x(pid, tid, "wait", row[2], w, "cta", {"cta": pcta, "us": round(w - row[2], 3)}, clip=iv)
                    T.x(pid, tid, "work", w, row[5], "cta", {"cta": pcta, "us": round(row[5] - w, 3), "main": row[4]},
                        clip=iv)
    # flow arrows along the path: from each launch's slice to the next launch's on the path
    works = [s for s in path if s["kind"] == "work" and s["node"] in where]
    fid = 0
    for s, t in zip(works, works[1:]):
        if s["node"] == t["node"]:
            continue
        (ta, ia), (tb, ib) = where[s["node"]], where[t["node"]]
        t0 = min(max(_ns(s["end"] + sh) - 1, ia[0]), ia[1])
        t1 = min(max(_ns(t["start"] + sh) + 1, ib[0]), ib[1])
        if t1 < t0:  # the next path launch's slice ends before this one's: overlapping branches, no forward arrow
            continue
        fid += 1
        T.ev.append({"ph": "s", "pid": pid, "tid": ta, "id": fid, "ts": t0 / 1000.0, "cat": "path", "name": "path"})
        T.ev.append({"ph": "f", "bp": "e", "pid": pid, "tid": tb, "id": fid, "ts": max(t0, t1) / 1000.0,
                     "cat": "path", "name": "path"})
    # launches with no path segment, packed by time
    other, lanes_o, tid_o = [], [], {}
    for n in m.get("nodes", []):
        if n["name"] in on_path or not n.get("ctas"):
            continue
        sp = [(c[2], c[5]) for c in n["ctas"] if c[2] is not None and c[5] is not None]
        if sp:
            a, b = min(x[0] for x in sp), max(x[1] for x in sp)
            if inw(a, b):
                other.append((a, b, n))
    for a, b, n in sorted(other, key=lambda x: x[0]):
        i = _pack(lanes_o, a, b)
        if i not in tid_o:
            tid_o[i] = T.thread(pid, "other launches (not on the path)" + (f" #{i + 1}" if i else ""), 900000 + i)
        T.x(pid, tid_o[i], n["name"], a, b, str(n.get("kind", "node")),
            {"kind": n.get("kind"), "ctas": len(n["ctas"]), "grid": n.get("grid"), "source": n.get("source", "stamp")})
    if warps:
        seen = set()
        for s in path:
            n = nodes.get(s["node"])
            if s["kind"] != "work" or not n or (s["node"], s["cta"]) in seen:
                continue
            rows = (n.get("warps") or {}).get(str(s["cta"]))
            if not rows:
                continue
            seen.add((s["node"], s["cta"]))
            for r in rows:
                tw = T.thread(pid, f"warps {s['node']} cta {s['cta']} w{r[0]} ({r[1]})", 1000000 + len(seen))
                for ph, a, b in OV.warp_spans(n.get("phases", []), r):
                    T.x(pid, tw, ph, a, b, "warp", *([{"stamped_at_submission": k}] if (k := MI.issue_kind(n, ph)) else []))
    # counters: this GPU's strips, then every other GPU's as its own process
    local = MI.local_counters(m)
    strips = {str(rank): local} if local.get("samples") else {}
    for r, c in remote.items():
        if str(r) not in strips and (c or {}).get("samples"):
            strips[str(r)] = c
    for r, c in sorted(strips.items(), key=lambda kv: int(kv[0])):
        p = int(r) + 1
        if p != pid:
            T.process(p, f"rank {r} (counters only: its kernels are in its own map)", int(r))
        labels = list(c.get("labels", []))
        idx = sorted(range(len(labels)), key=lambda i: (labels[i] != "dram_read_pct", i))
        for k, i in enumerate(idx):
            nm = f"{k + 1}. {NAMES.get(labels[i], labels[i].replace('_pct', ''))}"
            last = None
            for smp in sorted((x for x in c.get("samples", []) if x[0] is not None), key=lambda x: x[0]):
                v = smp[2 + i] if 2 + i < len(smp) else None
                if v is None or not inw(smp[0], smp[1] if smp[1] is not None else smp[0]):
                    continue
                v = round(float(v), 1)
                if v != last:  # a counter track holds its value until the next event: repeats add nothing
                    T.ev.append({"ph": "C", "pid": p, "name": nm, "ts": _ns(smp[0] + sh) / 1000.0, "args": {UNIT: v}})
                    last = v
    # Perfetto drops events with a negative time (a launch that started before the map's first stamp, e.g. one known
    # only from CUPTI): shift the whole trace to start at 0 and say so in the metadata
    t_min = min((e["ts"] for e in T.ev if "ts" in e), default=0.0)
    zero_us = 0.0
    if t_min < 0:
        zero_us = -t_min
        for e in T.ev:
            if "ts" in e:
                e["ts"] = round(e["ts"] + zero_us, 3)
    return {"traceEvents": T.ev, "displayTimeUnit": "ns",
            "metadata": {"source": "ctamap", "schema": m.get("schema"), "note": m.get("note", ""), "units": "µs",
                         "axis_shift_us": sh_axis, "window_us": list(W) if W else None, **identity,
                         "trace_zero_us": -zero_us}}


def check(t: Mapping) -> dict:
    """Structure check of a trace (what ui.perfetto.dev needs to show it as intended): known event types; every slice
    on a named, sorted thread of a named, sorted process; slices on one thread nest (no partial overlap); every flow
    start has its end and both sit inside a slice of their thread. Returns counts; raises ValueError on a problem."""
    ev = t["traceEvents"]
    bad = {e["ph"] for e in ev} - {"M", "X", "C", "s", "f"}
    if bad:
        raise ValueError(f"unexpected event types {bad}")
    pnames = {e["pid"] for e in ev if e["ph"] == "M" and e["name"] == "process_name"}
    psort = {e["pid"] for e in ev if e["ph"] == "M" and e["name"] == "process_sort_index"}
    tnames = {(e["pid"], e["tid"]): e["args"]["name"] for e in ev if e["ph"] == "M" and e["name"] == "thread_name"}
    tsort = {(e["pid"], e["tid"]) for e in ev if e["ph"] == "M" and e["name"] == "thread_sort_index"}
    if pnames != psort:
        raise ValueError("process without name or sort index")
    if set(tnames) != tsort:
        raise ValueError("thread without name or sort index")
    by: dict = {}
    for e in ev:
        if e["ph"] in ("X", "C", "s", "f") and e["pid"] not in pnames:
            raise ValueError(f"event on an unnamed process {e['pid']}")
        if e["ph"] == "X":
            if (e["pid"], e["tid"]) not in tnames:
                raise ValueError(f"slice {e['name']} on an unnamed thread")
            if e["dur"] < 0:
                raise ValueError(f"negative duration {e['name']}")
            by.setdefault((e["pid"], e["tid"]), []).append((_ns(e["ts"]), _ns(e["ts"]) + _ns(e["dur"]), e["name"]))
    for k, xs in by.items():
        xs.sort(key=lambda x: (x[0], -x[1]))
        stack: list = []
        for a, b, nm in xs:
            while stack and stack[-1][1] <= a:
                stack.pop()
            if stack and b > stack[-1][1]:
                raise ValueError(f"{tnames[k]}: slice {nm} overlaps {stack[-1][2]} without nesting")
            stack.append((a, b, nm))
    starts = {e["id"]: e for e in ev if e["ph"] == "s"}
    ends = {e["id"]: e for e in ev if e["ph"] == "f"}
    if set(starts) != set(ends):
        raise ValueError("flow start without end (or the reverse)")
    for e in list(starts.values()) + list(ends.values()):
        t0 = _ns(e["ts"])
        if not any(a <= t0 <= b for a, b, _ in by.get((e["pid"], e["tid"]), ())):
            raise ValueError(f"flow {e['id']} not inside a slice of its thread")
    counters: dict = {}
    for e in ev:
        if e["ph"] == "C":
            counters.setdefault(e["pid"], set()).add(e["name"])
    return {"events": len(ev), "processes": len(pnames), "threads": len(tnames),
            "slices": sum(len(x) for x in by.values()), "flows": len(starts),
            "counter_tracks": {p: sorted(v) for p, v in sorted(counters.items())}}


def save(m: Mapping, path: str, warps: bool = False, window: Optional[tuple] = None) -> dict:
    t = to_trace(m, warps, window)
    with open(path, "w") as f:
        json.dump(t, f, separators=(",", ":"))
    return check(t)

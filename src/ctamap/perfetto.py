"""Export a map to the Chrome trace-event JSON format, which ui.perfetto.dev and chrome://tracing open.

Process = one GPU (``meta.rank``, default 0). Threads, top to bottom:

- ``critical path``: one slice per path segment (``work``, ``handoff``, ``slot``, ``launch``), with µs, CTA and
  producer in the args, and flow arrows from each segment to the next;
- ``no compute``: the amber bands;
- one thread per launch: a slice per CTA job ([first start, last end], args: CTA range and count), and below it the
  representative CTAs (the ones on the path, else the last to end) as ``wait`` + ``work`` slices;
- ``warps <launch> cta <c>``: the warp phases of the CTAs on the path (one thread per warp, slice per phase interval);
- counters (``ph: C``): every counter strip, % of peak.

Times are µs on the map's axis (``axis.shift_us`` applied).
"""
from __future__ import annotations

import json
from typing import Mapping

from . import info as MI


def to_trace(m: Mapping, warps: bool = True) -> dict:
    meta = m.get("meta") or {}
    pid = int(meta.get("rank", 0) or 0)
    sh = float((m.get("axis") or {}).get("shift_us") or 0.0)
    ev: list = []
    tid = [10]

    def thread(name: str, sort: int) -> int:
        tid[0] += 1
        ev.append({"ph": "M", "pid": pid, "tid": tid[0], "name": "thread_name", "args": {"name": name}})
        ev.append({"ph": "M", "pid": pid, "tid": tid[0], "name": "thread_sort_index", "args": {"sort_index": sort}})
        return tid[0]

    def x(t, name, a, b, cat, args=None):
        if a is None or b is None or b < a:
            return
        ev.append({"ph": "X", "pid": pid, "tid": t, "name": name, "cat": cat, "ts": round(a + sh, 3),
                   "dur": round(b - a, 3), "args": args or {}})

    ev.append({"ph": "M", "pid": pid, "name": "process_name",
               "args": {"name": f"GPU {pid} ({meta.get('key', meta.get('name', 'step'))})"}})
    tp = thread("critical path", 0)
    for k, s in enumerate(m.get("path", [])):
        a, b = s["start"], s["end"]
        args = {"segment": k, "us": round(b - a, 3), "node": s["node"], "cta": s["cta"]}
        if s.get("producer"):
            args["producer"] = f"{s['producer'][0]} cta {s['producer'][1]}"
        if s.get("wait_producer"):
            args["producer_working_us"] = s["wait_producer"]
        x(tp, f"{s['kind']} {s['node']}", a, max(b, a + 1e-3), "path", args)
        if k:
            ev.append({"ph": "f", "bp": "e", "pid": pid, "tid": tp, "id": k, "ts": round(a + sh, 3), "cat": "path",
                       "name": "path"})
        if k + 1 < len(m["path"]):
            ev.append({"ph": "s", "pid": pid, "tid": tp, "id": k + 1, "ts": round(max(b - 1e-3, a) + sh, 3),
                       "cat": "path", "name": "path"})
    tg = thread("no compute", 1)
    for a, b in MI.compute_gaps(m)["gaps"]:
        x(tg, "no compute", a, b, "gap")
    on_path: dict = {}
    for s in m.get("path", []):
        on_path.setdefault(s["node"], []).append(s["cta"])
    for i, n in enumerate(m.get("nodes", [])):
        cs = n.get("ctas", [])
        if not cs:
            continue
        t = thread(n["name"], 10 + 2 * i)
        byid = {r[0]: r for r in cs}
        reps = []
        for j in MI.cta_jobs(n):
            x(t, f"{n['name']} [{j['job']}] CTAs {j['ctas']}", j["first_start"], j["last_end"], n.get("kind", "node"),
              {"ctas": j["ctas"], "n": j["n"], "kind": n.get("kind"), "source": n.get("source", "stamp")})
            ids = set(j["ids"])
            rep = [c for c in dict.fromkeys(on_path.get(n["name"], [])) if c in ids][:2] or \
                [max((byid[c] for c in ids), key=lambda r: r[5])[0]]
            reps += rep
        for c in reps[:4]:
            r = byid[c]
            tc = thread(f"  {n['name']} cta {c} (sm {r[1]})", 11 + 2 * i)
            if r[3] is not None and r[3] > r[2]:
                x(tc, "wait", r[2], r[3], "cta", {"cta": c})
            x(tc, "work", r[3] if r[3] is not None else r[2], r[5], "cta", {"cta": c, "main": r[4]})
    if warps:
        seen = set()
        nodes = {n["name"]: n for n in m.get("nodes", [])}
        for s in m.get("path", []):
            n = nodes.get(s["node"])
            if s["kind"] != "work" or not n or "warps" not in n or (s["node"], s["cta"]) in seen:
                continue
            rows = n["warps"].get(str(s["cta"]))
            if not rows:
                continue
            seen.add((s["node"], s["cta"]))
            ph = n.get("phases", [])
            for r in rows:
                tw = thread(f"warps {s['node']} cta {s['cta']} w{r[0]} ({r[1]})", 100000 + len(seen))
                ts = sorted([(k, v) for k, v in enumerate(r[2:]) if v is not None], key=lambda kv: kv[1])
                for (k, a), (k2, b) in zip(ts, ts[1:]):
                    x(tw, f"{ph[k] if k < len(ph) else k} -> {ph[k2] if k2 < len(ph) else k2}", a, b, "warp")
    for key, c in [("counters", m.get("counters"))] + [(f"rank {r}", c) for r, c in
                                                        (m.get("rank_counters") or {}).items()]:
        if not c:
            continue
        for smp in c.get("samples", []):
            for i, lab in enumerate(c.get("labels", [])):
                v = smp[2 + i]
                if v is not None:
                    ev.append({"ph": "C", "pid": pid, "name": lab if key == "counters" else f"{key} {lab}",
                               "ts": round(smp[0] + sh, 3), "args": {"pct": v}})
    return {"traceEvents": ev, "displayTimeUnit": "ns",
            "metadata": {"source": "ctamap", "schema": m.get("schema"), "note": m.get("note", "")}}


def save(m: Mapping, path: str, warps: bool = True) -> None:
    with open(path, "w") as f:
        json.dump(to_trace(m, warps), f)

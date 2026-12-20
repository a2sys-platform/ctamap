"""Interactive, self-contained HTML viewer of a map (no network access: data, script and styles are inline).

What it shows (docs/reading-a-map.md, µSmith Figures 5 and 13): time left to right; a critical-path ribbon; one lane per
launch, launches that overlap in time in different rows (packed by time); per lane one row per *job* (CTAs whose warps
have the same roles: Figure 13's rows); the job's light band spans its CTAs, the thick lane is the compute warps and the
thin lane the loader warps of the CTA on the critical path, colored by phase where warp records exist; the critical path
in red with µs per segment; waits hatched (gray: producer still working, orange: handoff, purple: SM slot, dark:
launch); amber bands where no compute CTA on the GPU works; counter strips right under the lanes (DRAM read first, y
scale 0-100 %); every GPU's strips (collapsible); warp rows of the CTAs on the path; per-rank table; perturbation flags.
Labels never overlap: path µs first, then launch names in the room left, truncated or dropped (hover shows all).

Interaction: wheel = zoom around the cursor, drag = pan, double-click = whole step, hover = details, click a path
segment = highlight its producer chain (the path up to it, with its µs split), click a lane = highlight the launches
it depends on (edges), search box = jump to a launch, "PNG" = save the current view.
"""
from __future__ import annotations

import html
import json
from typing import Mapping, Optional

from . import info as MI
from .overlay import phase_spans
from .perturb import flagged_kinds

PALETTE = ("#4e79a7", "#59a14f", "#b07aa1", "#9c755f", "#76b7b2", "#edc948", "#f28e2b", "#86bcb6", "#d37295",
           "#79706e", "#a0cbe8", "#8cd17d", "#b6992d", "#499894", "#e15759", "#ff9da7")


def _color(kind: str) -> str:
    h = 0
    for ch in kind:
        h = (h * 131 + ord(ch)) & 0xFFFFFFFF
    return PALETTE[h % len(PALETTE)]


def _r(v, d=3):
    return None if v is None else round(float(v), d)


def _merge_unrecorded(node: Mapping, jobs: list) -> list:
    """Without a builder ``jobs`` field the CTAs without warp records form an "unrecorded" job. When the recorded CTAs
    all carry one role set, the rest are taken to do the same job: one row, as Figure 13 draws it."""
    if node.get("jobs") or len(jobs) != 2 or "unrecorded" not in {j["job"] for j in jobs}:
        return jobs
    rec = next(j for j in jobs if j["job"] != "unrecorded")
    ids = sorted(jobs[0]["ids"] + jobs[1]["ids"])
    return [{"job": rec["job"], "ctas": MI._ranges(ids), "n": len(ids),
             "first_start": min(j["first_start"] for j in jobs), "first_waited": min(j["first_waited"] for j in jobs),
             "last_end": max(j["last_end"] for j in jobs), "ids": ids,
             "note": f"roles from the {rec['n']} CTAs with warp records"}]


def _strip_order(c: Optional[Mapping]) -> Optional[dict]:
    """Counter strips with DRAM read first (Figure 5: the HBM strip right under the kernels)."""
    if not c or not c.get("labels"):
        return c or None
    labs = list(c["labels"])
    first = [x for x in ("dram_read_pct", "dram_write_pct", "sm_active_pct", "tensor_pct") if x in labs]
    order = [labs.index(x) for x in first] + [i for i, x in enumerate(labs) if x not in first]
    out = dict(c)
    out["labels"] = [labs[i] for i in order]
    if c.get("metrics") and len(c["metrics"]) == len(labs):
        out["metrics"] = [c["metrics"][i] for i in order]
    out["samples"] = [[r[0], r[1], *[r[2 + i] if 2 + i < len(r) else None for i in order]] for r in c.get("samples", [])]
    return out


def view_model(m: Mapping, whole: Optional[Mapping] = None, max_jobs: int = 6, max_rep: int = 3,
               ranks: Optional[Mapping] = None, title: str = "ctamap") -> dict:
    whole = whole or m
    names = [n["name"] for n in m["nodes"]]
    idx = {n: i for i, n in enumerate(names)}
    on_path: dict = {}
    for s in m.get("path", []):
        on_path.setdefault(s["node"], []).append(s["cta"])
    op = MI.opaque(whole)
    hinted = {h["kernel"] for h in op["hints"]}
    flagged = flagged_kinds(whole)
    preds: dict = {}
    for e in m.get("edges", []):
        if e[0] in idx and e[1] in idx:
            preds.setdefault(idx[e[1]], []).append(idx[e[0]])
    nodes = []
    for i, n in enumerate(m["nodes"]):
        cs = n.get("ctas", [])
        byid = {r[0]: r for r in cs}
        jobs = []
        if cs:
            pcs = on_path.get(n["name"], [])
            jobs_all = _merge_unrecorded(n, MI.cta_jobs(n))
            for jn, j in enumerate(jobs_all):
                ids = set(j["ids"])
                if jn >= max_jobs:  # jobs past the drawn ones: their path CTAs go to the last drawn row
                    jobs[-1]["path_ctas"] += [c for c in dict.fromkeys(pcs) if c in ids]
                    continue
                rep = [c for c in dict.fromkeys(pcs) if c in ids][:max_rep]
                if not rep:
                    rep = [max((byid[c] for c in ids), key=lambda r: r[5])[0]]
                reps = []
                for c in rep:
                    r = byid[c]
                    ln = MI.lanes(n, c)
                    cw = ln.get("compute") or {}
                    ld = ln.get("loader") or {}
                    ph = {lane: [[p, _r(a), _r(b)] for p, a, b in d["spans"]]
                          for lane, d in phase_spans(n, c).items()}
                    reps.append({"cta": c, "sm": r[1], "s": _r(r[2]), "w": _r(r[3]), "m": _r(r[4]), "e": _r(r[5]),
                                 "cs": _r(cw.get("start")), "ce": _r(cw.get("end")), "ls": _r(ld.get("start")),
                                 "le": _r(ld.get("end")), "lroles": ld.get("roles", []),
                                 "croles": cw.get("roles", []), "ph": ph})
                jobs.append({"job": j["job"], "ctas": j["ctas"], "n": j["n"], "s": _r(j["first_start"]),
                             "note": j.get("note", ""),
                             "w": _r(j["first_waited"]), "e": _r(j["last_end"]), "reps": reps,
                             "path_ctas": [c for c in dict.fromkeys(pcs) if c in ids]})
        nodes.append({"name": n["name"], "kind": n.get("kind", n["name"]), "color": _color(n.get("kind", n["name"])),
                      "grid": n.get("grid"), "n": len(cs), "nt": MI.cta_count_text(n),
                      "source": "cupti" if MI.is_cupti_only(n) else n.get("source", "stamp"),
                      "comm": MI.is_comm(n), "opaque": MI.is_opaque(n), "hint": MI.kernel_of(n) in hinted,
                      "flag": n["name"] in flagged,
                      "jobs": jobs, "preds": preds.get(i, []),
                      "s": _r(min((r[2] for r in cs), default=0.0)), "e": _r(max((r[5] for r in cs), default=0.0))})
    path = []
    for s in m.get("path", []):
        pr = s.get("producer")
        path.append({"k": s["kind"], "n": idx.get(s["node"], -1), "c": s["cta"], "s": _r(s["start"]),
                     "e": _r(s["end"]), "wp": _r(s.get("wait_producer") or 0.0),
                     "p": idx.get(pr[0], -1) if pr else -1, "pc": pr[1] if pr else None})
    warps = []
    seen = set()
    for k, s in enumerate(m.get("path", [])):
        n = m["nodes"][idx[s["node"]]] if s["node"] in idx else None
        if s["kind"] != "work" or not n or "warps" not in n or (s["node"], s["cta"]) in seen:
            continue
        rows = n["warps"].get(str(s["cta"]))
        if rows:
            seen.add((s["node"], s["cta"]))
            warps.append({"seg": k, "node": idx[s["node"]], "cta": s["cta"], "phases": n.get("phases", []),
                          "rows": rows})
    gaps = MI.compute_gaps(m)
    pert = whole.get("perturbation") or None
    rk = whole.get("ranks") or ranks
    rank_rows = []
    if rk:
        me = str((whole.get("meta") or {}).get("rank", 0))
        for r, v in sorted(rk.items(), key=lambda kv: int(kv[0])):
            rank_rows.append({"rank": r, "me": r == me, "span": v.get("span_us"), "nc": v.get("no_compute_us"),
                              "pct": v.get("no_compute_pct"), "counters": bool(v.get("counters")),
                              "opaque": v.get("opaque_hints") or [], "unstamped": v.get("unstamped") or 0})
    ax = m.get("axis") or {}
    ck = whole.get("clock") or {}
    return {
        "title": title, "meta": {k: v for k, v in (m.get("meta") or {}).items() if not isinstance(v, (dict, list))},
        "span": float(m.get("span_us") or 0.0), "whole_span": float(whole.get("span_us") or 0.0),
        "shift": float(ax.get("shift_us") or 0.0), "axis_ref": ax.get("ref"), "totals": whole.get("totals_us", {}),
        "by_kind": whole.get("by_kind_us", {}), "nodes": nodes, "path": path, "warps": warps,
        "gaps": gaps["gaps"], "nc_us": gaps["no_compute_us"], "nc_pct": gaps["pct"],
        "counters": _strip_order(m.get("counters")),
        "rank_counters": {r: _strip_order(c) for r, c in m["rank_counters"].items()} if m.get("rank_counters") else None,
        "rank": str((whole.get("meta") or {}).get("rank", 0)),
        "ranks": rank_rows, "opaque": op["hints"], "opaque_below": op["below"], "pert": pert,
        "clock": {k: ck.get(k) for k in ("latency_ns", "pairs", "residual_mad_ns")} if ck else None,
        "res": whole.get("timer_resolution_ns"), "missing": whole.get("missing_records", 0),
        "window": whole is not m, "note": whole.get("note") or "",
    }


def render_html(m: Mapping, title: str = "ctamap", whole: Optional[Mapping] = None, ranks: Optional[Mapping] = None,
                tracks: int = 4, window: Optional[tuple] = None) -> str:
    """``window``: (t0, t1) µs the page opens on (the whole map stays loaded; double-click shows all of it)."""
    vm = view_model(m, whole=whole, ranks=ranks, title=title)
    if window:
        vm["init"] = [float(window[0]), float(window[1])]
    data = json.dumps(vm, separators=(",", ":")).replace("<", "\\u003c").replace(">", "\\u003e") \
        .replace("&", "\\u0026")
    page = _TEMPLATE.replace("__TITLE__", html.escape(title)).replace("__TRACKS__", str(int(tracks)))
    return page.replace("__DATA__", data, 1)  # last, once: data can never be read as a template marker


_TEMPLATE = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>__TITLE__</title>
<style>
body{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;font-size:12px;margin:8px;color:#222}
h3{margin:4px 0 6px 0}.hdr p{margin:3px 0}
#bar{position:sticky;top:0;background:#fff;padding:4px 0;z-index:2;border-bottom:1px solid #eee}
#bar button,#bar input,#bar select{font-size:12px;margin-right:6px}
#wrap{position:relative;border:1px solid #ddd}
canvas{display:block}
#tip{position:fixed;pointer-events:none;background:rgba(255,255,255,.97);border:1px solid #999;padding:4px 6px;
 font-size:11px;max-width:520px;display:none;z-index:5;white-space:pre-wrap;box-shadow:0 1px 4px rgba(0,0,0,.2)}
table{border-collapse:collapse;margin:4px 0}td,th{border:1px solid #ccc;padding:1px 6px;text-align:right}
td:first-child,th:first-child{text-align:left}.warn{color:#b00020;font-weight:600}.muted{color:#777}
#sel{margin:4px 0;min-height:16px}
</style></head><body>
<h3 id="title"></h3><div class="hdr" id="hdr"></div>
<div id="bar"><button id="b-fit" title="whole step (double-click)">fit</button><button id="b-in">+</button>
<button id="b-out">&minus;</button><input id="q" placeholder="jump to launch (name or kind)" size="28">
rows &le; <select id="tracks" title="launch rows (launches overlapping in time go to different rows)"><option>1</option><option>2</option><option>4</option><option>8</option><option>16</option>
<option>32</option></select><label><input type="checkbox" id="c-gpus">every GPU's strips</label>
<label><input type="checkbox" id="c-warps" checked>warp rows</label> <button id="b-png">PNG</button><span id="win" class="muted"></span></div>
<canvas id="legend" height="26"></canvas>
<div id="sel"></div>
<div id="wrap"><canvas id="cv"></canvas></div><div id="tip"></div>
<div id="tables"></div>
<script>
"use strict";
const D=__DATA__;
let TRACKS=__TRACKS__;
const AMBER="#ffbf00",RED="#d62728";
const WAITC={producer:"#999999",handoff:"#f28e2b",slot:"#8e44ad",launch:"#555555"};
const PHC=["#bbbbbb","#4e79a7","#59a14f","#e15759","#f28e2b","#76b7b2","#edc948","#b07aa1","#ff9da7","#9c755f",
"#86bcb6","#d37295"];
const STRIPC=["#4e79a7","#f28e2b","#59a14f","#e15759","#76b7b2","#edc948","#b07aa1","#9c755f"];
const $=id=>document.getElementById(id);
const esc=s=>String(s).replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const f1=v=>v==null||isNaN(+v)?"-":(+v).toFixed(1),f2=v=>v==null||isNaN(+v)?"-":(+v).toFixed(2);
let t0=0,t1=Math.max(D.span,1e-3),hits=[],selSeg=-1,selNode=-1,chain=null,dpr=window.devicePixelRatio||1;
const cv=$("cv"),ctx=cv.getContext("2d"),LEFT=150;
function pat(col){const c=document.createElement("canvas");c.width=c.height=6;const g=c.getContext("2d");
 g.fillStyle="rgba(255,255,255,0.35)";g.fillRect(0,0,6,6);g.strokeStyle=col;g.lineWidth=2;g.beginPath();
 g.moveTo(-1,7);g.lineTo(7,-1);g.moveTo(-1,1);g.lineTo(1,-1);g.moveTo(5,7);g.lineTo(7,5);g.stroke();
 return ctx.createPattern(c,"repeat");}
const P={producer:pat(WAITC.producer),handoff:pat(WAITC.handoff),slot:pat(WAITC.slot),launch:pat(WAITC.launch)};
// ---------------------------------------------------------------- header + tables
function header(){
 $("title").textContent=D.title;
 const t=D.totals,parts=["work","handoff","slot","launch"].filter(k=>t[k]!=null).map(k=>k+" "+f1(t[k]));
 let h="<p>"+Object.entries(D.meta).map(([k,v])=>esc(k)+": "+esc(v)).join(", ")+"</p>";
 h+="<p>"+(D.window?"Window of "+f1(D.span)+" µs; totals and tables are the whole step's. ":"")+
  "Walked path <b>"+f1(D.whole_span)+" µs</b> = "+parts.join(" + ")+" µs"+
  (t.wait_producer?"; CTAs on the path also waited "+f1(t.wait_producer)+" µs while their producer still worked "+
  "(overlapped, not added)":"")+". No compute "+f1(D.nc_us)+" µs ("+f1(D.nc_pct)+"%). Timer step "+esc(D.res)+" ns; "+
  esc(D.missing)+" records missing.</p>";
 const p=D.pert;
 if(p&&p.step){const s=p.step;h+="<p><b>Perturbation</b>: step unstamped <b>"+f2(s.unstamped_us)+
  " µs</b> (the decision number), stamped "+f2(s.stamped_us)+" µs ("+(s.delta_pct==null?"-":(s.delta_pct>0?"+":"")+
  esc(s.delta_pct)+"%")+"). "+(p.flagged&&p.flagged.length?"<span class='warn'>Kernels perturbed over "+esc(p.threshold_pct)+
  "%: "+esc(p.flagged.join(", "))+"</span> (outlined purple).":"No kernel perturbed over "+esc(p.threshold_pct)+"%.")+"</p>";}
 else h+="<p class='warn'>Perturbation not measured: stamped µs explain only; decide on an unstamped measurement.</p>";
 h+="<p class='muted'>"+esc(D.note)+"</p>";
 let ax=D.axis_ref?"Time axis: 0 = "+esc(D.axis_ref)+"'s first stamp; this view starts at "+f2(D.shift)+" µs":
  "Time axis: 0 = this GPU's first stamp";
 if(D.clock&&D.clock.latency_ns!=null)ax+="; clocks aligned by one latency "+f1(D.clock.latency_ns)+" ns fitted to "+
  esc(D.clock.pairs)+" matched send/receive pairs (median |residual| "+f1(D.clock.residual_mad_ns)+" ns)";
 h+="<p>"+ax+".</p>";
 if(D.opaque.length)h+="<p><b>Opaque</b> (the map cannot see inside; dashed path outline; at least 5% of the path): "+
  D.opaque.map(o=>esc(o.kernel)+" "+o.opaque_us.toFixed(1)+" µs ("+(100*o.frac).toFixed(1)+"%"+(o.cupti?
  ", CUPTI only: stamp it":"")+")").join("; ")+". Add Level 1 stamps to CUPTI-only kernels, Level 2-3 marks to the others.</p>";
 $("hdr").innerHTML=h;
 let tb="";
 if(D.ranks.length){tb+="<p>Per GPU (no compute = amber bands; communication kernels do not count):</p><table><tr>"+
  "<th>rank</th><th>walked µs</th><th>no compute µs</th><th>%</th><th>counters</th><th>opaque</th></tr>"+
  D.ranks.map(r=>"<tr><td>rank "+esc(r.rank)+(r.me?" (this map)":"")+(r.unstamped?" <i>("+esc(r.unstamped)+
  " launches unseen)</i>":"")+"</td><td>"+f1(r.span)+"</td><td>"+f1(r.nc)+"</td><td>"+f1(r.pct)+"%</td><td>"+
  (r.counters?"yes":"no")+"</td><td>"+esc(r.opaque.join(", "))+"</td></tr>").join("")+"</table>";}
 const bk=Object.entries(D.by_kind);
 if(bk.length)tb+="<p>Walked path by kernel kind (µs):</p><table><tr><th>kind</th><th>work</th><th>handoff</th>"+
  "<th>slot</th><th>launch</th><th>producer working</th></tr>"+bk.map(([k,v])=>"<tr><td>"+esc(k)+"</td>"+
  ["work","handoff","slot","launch","wait_producer"].map(c=>"<td>"+f1(v[c]||0)+"</td>").join("")+"</tr>").join("")+
  "</table>";
 if(p&&p.kernels){const ks=Object.entries(p.kernels);if(ks.length)tb+="<p>Perturbation per kernel (CUPTI, median):"+
  "</p><table><tr><th>kernel</th><th>stamped build</th><th>unstamped µs</th><th>stamped µs</th><th>delta %</th>"+
  "<th>own delta %</th><th>regs</th><th>occupancy</th></tr>"+ks.map(([k,v])=>{const cg=v.codegen||{};return "<tr"+(v.flag?
  " class='warn'":"")+"><td>"+esc(k)+"</td><td>"+(v.stamped?"yes":"no")+"</td><td>"+f2(v.unstamped_us)+"</td><td>"+
  f2(v.stamped_us)+"</td><td>"+(v.delta_pct==null?"-":esc(v.delta_pct))+"</td><td>"+(v.own_delta_pct==null?"-":esc(v.own_delta_pct))+
  "</td><td>"+(cg.regs?esc(cg.regs.join(" → ")):"-")+
  "</td><td>"+(cg.occupancy?esc(cg.occupancy.join(" → ")):"-")+"</td></tr>";}).join("")+"</table>";}
 $("tables").innerHTML=tb;
}
// ---------------------------------------------------------------- legend (graphics)
function legend(){
 const L=$("legend"),W=Math.min(window.innerWidth-24,1500);L.width=W*dpr;L.height=26*dpr;L.style.width=W+"px";
 L.style.height="26px";const g=L.getContext("2d");g.scale(dpr,dpr);g.font="11px sans-serif";g.textBaseline="middle";
 let x=2;const item=(draw,label)=>{draw(g,x,6);g.fillStyle="#222";g.fillText(label,x+26,13);
  x+=30+g.measureText(label).width+12;};
 item((g,x,y)=>{g.fillStyle="#cfcfcf";g.fillRect(x,y,8,14);g.fillStyle=PALETTE0;g.fillRect(x+8,y,8,14);
  g.globalAlpha=.6;g.fillRect(x+16,y,6,14);g.globalAlpha=1},"wait / work / after main");
 item((g,x,y)=>{g.fillStyle=PALETTE0;g.fillRect(x,y,22,9);g.fillStyle="#333";g.fillRect(x,y+11,22,3)},
  "compute lane / loader lane (phases on path CTAs)");
 item((g,x,y)=>{g.strokeStyle=RED;g.lineWidth=1.5;g.strokeRect(x+.5,y+.5,21,13);},"critical path (µs per segment)");
 for(const k of ["producer","handoff","slot","launch"])item((g,x,y)=>{g.fillStyle=P[k];g.fillRect(x,y,22,14);
  g.strokeStyle=RED;g.lineWidth=.6;g.strokeRect(x,y,22,14)},{producer:"producer still working",handoff:
  "handoff (producer done)",slot:"SM slot",launch:"launch"}[k]);
 item((g,x,y)=>{g.fillStyle=AMBER;g.globalAlpha=.4;g.fillRect(x,y,22,14);g.globalAlpha=1},"no compute");
 item((g,x,y)=>{g.setLineDash([3,2]);g.strokeStyle=RED;g.strokeRect(x+.5,y+.5,21,13);g.setLineDash([])},"opaque");
 item((g,x,y)=>{g.strokeStyle="#8e44ad";g.lineWidth=2;g.strokeRect(x+1,y+1,20,12)},"perturbed");
}
const PALETTE0="#4e79a7";
// ---------------------------------------------------------------- drawing helpers
const NAMEH=13,THICK=13,THIN=4,JGAP=3,JOBH=THICK+THIN+JGAP,ROWGAP=5,STRIPH=22,STRIPGAP=5,WROW=9,WHEAD=12,FLATH=9;
const SLAB={dram_read_pct:"DRAM read",dram_write_pct:"DRAM write",sm_active_pct:"SM active",tensor_pct:"tensor pipe",
 warps_active_pct:"warps active",l2_pct:"L2",nvlink_rx_pct:"NVLink rx",nvlink_tx_pct:"NVLink tx"};
const SCOL={dram_read_pct:"#2f6db5",dram_write_pct:"#7aa6dc",sm_active_pct:"#59a14f",tensor_pct:"#b07aa1",
 warps_active_pct:"#76b7b2",l2_pct:"#9c755f",nvlink_rx_pct:"#8c6d31",nvlink_tx_pct:"#bd9e39"};
const slab=l=>SLAB[l]||String(l).replace(/_pct$/,""),scol=(l,i)=>SCOL[l]||STRIPC[i%STRIPC.length];
const PHPAL=["#4e79a7","#59a14f","#b07aa1","#76b7b2","#9c755f","#edc948","#86bcb6","#8cd17d","#a0cbe8","#d4a6c8",
 "#499894","#b6992d"];
function phCol(p){if(p==="waited")return "#d4d4d4";if(p==="main"||p==="end")return "#bdbdbd";let h=0;
 for(const ch of String(p))h=(h*131+ch.charCodeAt(0))>>>0;return PHPAL[h%PHPAL.length];}
function dark(hex){const v=parseInt(String(hex).slice(1),16);return .299*(v>>16)+.587*((v>>8)&255)+.114*(v&255)<140;}
function fitText(t,w){t=String(t);if(w<10)return "";if(ctx.measureText(t).width<=w)return t;let lo=0,hi=t.length;
 while(lo<hi){const m=(lo+hi+1)>>1;if(ctx.measureText(t.slice(0,m)+"…").width<=w)lo=m;else hi=m-1;}
 return lo>=3?t.slice(0,lo)+"…":"";}
// free width in a label strip from x0 (up to xmax) given the occupied [a,b] intervals
function room(occ,x0,xmax){let m=xmax;for(const [a,b] of occ){if(a<=x0&&b>x0)return 0;if(a>x0&&a<m)m=a;}return m-x0;}
// the first place at or after x0 (before xmax) with room for minw px; else the widest place; [x, width]
function spot(occ,x0,xmax,minw){const cs=[x0,...occ.map(o=>o[1]).filter(b=>b>x0&&b<xmax)].sort((a,b)=>a-b);let best=[x0,0];
 for(const c of cs){const w=room(occ,c,xmax);if(w>=minw)return [c,w];if(w>best[1])best=[c,w];}return best;}
function pack(ids){const order=ids.slice().sort((a,b)=>D.nodes[a].s-D.nodes[b].s||a-b),ends=[],rowOf={},maxJ=[];
 for(const i of order){const n=D.nodes[i];let r=ends.findIndex(e=>e<=n.s);
  if(r<0){if(ends.length<Math.max(1,TRACKS)){r=ends.length;ends.push(-Infinity);maxJ.push(1);}
   else{r=0;for(let k=1;k<ends.length;k++)if(ends[k]<ends[r])r=k;}}
  ends[r]=Math.max(ends[r],n.e);rowOf[i]=r;maxJ[r]=Math.max(maxJ[r],n.jobs.length);}
 return {rowOf,n:ends.length,maxJ};}
let showGpus=false,showWarps=true;
// counter strips that stay below 1 % over the whole step are drawn as thin rows (no empty 0-100 % boxes)
const FLAT=new Set();if(D.counters)D.counters.labels.forEach((l,i)=>{let mx=0;for(const s of D.counters.samples)
 if(s[2+i]!=null)mx=Math.max(mx,+s[2+i]);if(mx<1)FLAT.add(l);});
function draw(){
 const W=Math.max(600,$("wrap").clientWidth||window.innerWidth-24),top=24;
 const pxu=(W-LEFT-10)/(t1-t0),X=t=>LEFT+(t-t0)*pxu,vis=(a,b)=>b>=t0&&a<=t1;
 const clipL=x=>Math.max(x,LEFT),clipR=x=>Math.min(x,W-10);
 const visN=[];D.nodes.forEach((n,i)=>{if(n.jobs.length&&vis(n.s,n.e))visN.push(i);});
 const PK=pack(visN),rowY=[],RIB=D.path.length?14:0;let y=top+RIB;
 for(let r=0;r<PK.n;r++){rowY.push(y);y+=NAMEH+PK.maxJ[r]*JOBH+ROWGAP;}
 const lanesBottom=Math.max(y,top+20),cn=D.counters,rc=D.rank_counters;
 const sh=l=>FLAT.has(l)?FLATH:(l==="dram_read_pct"?36:STRIPH),sy0=lanesBottom+6;
 const stripsBottom=sy0+(cn?cn.labels.reduce((a,l)=>a+sh(l)+(FLAT.has(l)?2:STRIPGAP),0):0);
 const ranks=rc?Object.keys(rc).sort((a,b)=>a-b):[],GL=["dram_read_pct","sm_active_pct","tensor_pct"];
 const gy0=stripsBottom+(ranks.length?16:0);
 const gpuH=ranks.length?(showGpus?ranks.length*(GL.length*17+8):ranks.length*11+4):0;
 // warp rows: one block per CTA on the path (heading "<launch> CTA c" above it, "w<i> <role>" left of each row),
 // blocks packed into bands by time like the launches: blocks that do not overlap (labels included) share a band
 const WG=[],bandEnd=[],bandRows=[];
 if(showWarps){ctx.font="8px sans-serif";D.warps.forEach((w,g)=>{let a=Infinity,b=-Infinity;
  for(const r of w.rows)for(const t of r.slice(2))if(t!=null){a=Math.min(a,t);b=Math.max(b,t);}
  if(!(b>a)||!vis(a,b))return;const xa=X(a),xb=X(b),n=D.nodes[w.node];
  const lw=Math.max(...w.rows.map(r=>ctx.measureText("w"+r[0]+" "+r[1]).width))+6;
  ctx.font="bold 9px sans-serif";const hw=ctx.measureText(n.name+" CTA "+w.cta).width+8;ctx.font="8px sans-serif";
  const s0=xa-lw,e0=Math.max(xb,xa+hw)+4;let k=bandEnd.findIndex(e=>e<=s0);
  if(k<0){k=bandEnd.length;bandEnd.push(-Infinity);bandRows.push(0);}
  bandEnd[k]=e0;bandRows[k]=Math.max(bandRows[k],w.rows.length);WG.push({g,band:k,xa,lw});});}
 const bandY=[];let wh=0;for(let k=0;k<bandRows.length;k++){bandY.push(wh);wh+=WHEAD+bandRows[k]*WROW+5;}
 const wrows=WG.length;
 const wy0=gy0+gpuH+(wrows?24:0),H=wy0+(wrows?wh+2:0)+12;
 cv.width=W*dpr;cv.height=H*dpr;cv.style.width=W+"px";cv.style.height=H+"px";ctx.setTransform(dpr,0,0,dpr,0,0);
 ctx.clearRect(0,0,W,H);ctx.font="10px sans-serif";ctx.textBaseline="alphabetic";ctx.textAlign="left";hits=[];
 // axis + grid
 const span=t1-t0;let tick=1e-3;for(const t of [.001,.002,.005,.01,.02,.05,.1,.2,.5,1,2,5,10,20,50,100,200,500,1e3,2e3,5e3,1e4,2e4,5e4])
  {if(span/t<=Math.max(4,(W-LEFT)/95)){tick=t;break}tick=t;}
 ctx.strokeStyle="#ececec";ctx.fillStyle="#555";ctx.lineWidth=1;
 for(let t=Math.ceil((t0+D.shift)/tick)*tick-D.shift;t<=t1;t+=tick){const x=Math.round(X(t))+.5;ctx.beginPath();
  ctx.moveTo(x,top-4);ctx.lineTo(x,H-10);ctx.stroke();const v=t+D.shift;
  ctx.fillText((Math.abs(v)<1e-9?0:+v.toPrecision(6))+" µs",x+2,top-10);}
 // amber bands: lanes and this GPU's strips
 ctx.fillStyle=AMBER;ctx.globalAlpha=.28;
 for(const [a,b] of D.gaps)if(vis(a,b)){const x=clipL(X(a)),w=Math.max(clipR(X(b))-x,.6);
  ctx.fillRect(x,top-4,w,stripsBottom-top+4);hits.push({x,y:top-4,w,h:lanesBottom-top+4,z:0,
  tip:"no compute CTA working "+f2(b-a)+" µs ["+f2(a+D.shift)+", "+f2(b+D.shift)+"]"});}
 ctx.globalAlpha=1;
 // gutter labels of the lane rows
 ctx.fillStyle="#555";ctx.font="bold 10px sans-serif";ctx.fillText("launches",4,top+RIB+10);ctx.font="9px sans-serif";
 ctx.fillStyle="#888";ctx.fillText("one row per CTA job;",4,top+RIB+22);ctx.fillText("rows packed by time",4,top+RIB+33);
 for(let r=0;r<PK.n;r++){ctx.strokeStyle="#f0f0f0";ctx.beginPath();ctx.moveTo(LEFT,rowY[r]-2.5);ctx.lineTo(W-10,rowY[r]-2.5);ctx.stroke();}
 if(RIB){const RC={work:RED,handoff:WAITC.handoff,slot:WAITC.slot,launch:WAITC.launch};ctx.fillStyle="#555";
  ctx.font="bold 10px sans-serif";ctx.fillText("critical path",4,top+8);ctx.fillStyle="#f2f2f2";ctx.fillRect(LEFT,top,W-LEFT-10,8);
  D.path.forEach((s,k)=>{if(!vis(s.s,s.e)||s.e<=s.s)return;const a=clipL(X(s.s)),b=clipR(X(s.e));ctx.fillStyle=RC[s.k]||"#999";
   ctx.globalAlpha=chain&&!chain.segs.has(k)?.25:1;ctx.fillRect(a,top,Math.max(b-a,.5),8);ctx.globalAlpha=1;
   const n=D.nodes[s.n]||{name:"?"};hits.push({x:a,y:top,w:Math.max(b-a,1),h:8,z:4,seg:k,tip:"path segment "+k+": "+s.k+" "+
    n.name+" "+f2(s.e-s.s)+" µs ["+f2(s.s)+", "+f2(s.e)+"]\nribbon: red work, orange handoff, purple slot, dark launch"});});}
 ctx.font="10px sans-serif";
 const rowpos={},rowof={},occ=rowY.map(()=>[]),hiNodes=chain?chain.nodes:null;
 for(const i of visN){const n=D.nodes[i],r=PK.rowOf[i],y0=rowY[r]+NAMEH;const dim=hiNodes&&!hiNodes.has(i);
  ctx.globalAlpha=dim?.25:1;
  n.jobs.forEach((j,k)=>{const y=y0+k*JOBH;for(const c of j.path_ctas||[])if(rowpos[i+":"+c]==null){rowpos[i+":"+c]=y;rowof[i+":"+c]=r;}
   if(vis(j.s,j.e)){
    if(j.w>j.s){ctx.fillStyle="#e6e6e6";ctx.fillRect(clipL(X(j.s)),y,Math.max(clipR(X(j.w))-clipL(X(j.s)),0),THICK);}
    ctx.fillStyle=n.color;ctx.globalAlpha=(dim?.25:1)*.3;const xa=clipL(X(j.w));
    ctx.fillRect(xa,y,Math.max(clipR(X(j.e))-xa,.5),THICK+THIN+1);ctx.globalAlpha=dim?.25:1;
    hits.push({x:xa,y,w:Math.max(X(j.e)-xa,2),h:THICK+THIN,z:1,node:i,tip:n.name+" ("+n.kind+")\n"+
     "job "+j.job+": CTAs "+j.ctas+" ("+j.n+")"+(j.note?" - "+j.note:"")+"\nfirst start "+f2(j.s)+", first released "+
     f2(j.w)+", last end "+f2(j.e)+" µs\ngrid "+JSON.stringify(n.grid)+", "+n.nt+
     (n.source==="cupti"?"\nOPAQUE: CUPTI interval only (no stamps: waits inside it count as work)":
      n.opaque?"\nOPAQUE: no named phases":"")+(n.flag?"\nPERTURBED: stamped duration moved over the threshold":"")});}
   for(const rp of j.reps){rowpos[i+":"+rp.cta]=y;rowof[i+":"+rp.cta]=r;if(!vis(rp.s,rp.e))continue;
    if(rp.w!=null&&rp.w>rp.s){ctx.fillStyle="#cdcdcd";ctx.fillRect(clipL(X(rp.s)),y,Math.max(clipR(X(rp.w))-clipL(X(rp.s)),0),THICK);}
    const named=a=>a&&a.some(q=>!["waited","main","end"].includes(q[0]))?a:null;  // opaque lanes keep the kind color
    const cph=named(rp.ph&&rp.ph.compute),lph=named(rp.ph&&rp.ph.loader);
    if(cph&&cph.length){for(const [p,a,b] of cph){if(!vis(a,b)||p==="waited")continue;const xa=clipL(X(a)),xb=clipR(X(b));
      if(xb<=xa)continue;const col=phCol(p);ctx.fillStyle=col;ctx.fillRect(xa,y,Math.max(xb-xa,.5),THICK);
      ctx.font="8px sans-serif";const tx=fitText(p,xb-xa-3);if(tx){ctx.fillStyle=dark(col)?"#fff":"#111";
       ctx.fillText(tx,xa+1.5,y+THICK-2);}ctx.font="10px sans-serif";
      hits.push({x:xa,y,w:Math.max(xb-xa,1),h:THICK,z:2.5,node:i,tip:n.name+" CTA "+rp.cta+" compute warps ("+
       rp.croles.join(", ")+")\nphase "+p+": "+f2(b-a)+" µs ["+f2(a)+", "+f2(b)+"] (median over the lane's warps; "+
       "from the previous mark to its own)"});}}
    else{const cs=rp.cs!=null?rp.cs:(rp.w!=null?rp.w:rp.s),ce=rp.ce!=null?rp.ce:rp.e;
     const sp=(rp.m!=null&&rp.m>=cs&&rp.m<=ce)?rp.m:ce;ctx.fillStyle=n.color;
     if(sp>cs)ctx.fillRect(clipL(X(cs)),y,Math.max(clipR(X(sp))-clipL(X(cs)),.5),THICK);
     if(ce>sp){ctx.globalAlpha=(dim?.25:1)*.6;ctx.fillRect(clipL(X(sp)),y,Math.max(clipR(X(ce))-clipL(X(sp)),.5),THICK);
      ctx.globalAlpha=dim?.25:1;}}
    if(lph&&lph.length){for(const [p,a,b] of lph){if(!vis(a,b)||p==="waited")continue;const xa=clipL(X(a)),xb=clipR(X(b));
      if(xb<=xa)continue;ctx.fillStyle=phCol(p);ctx.fillRect(xa,y+THICK+.5,Math.max(xb-xa,.5),THIN);}
     hits.push({x:X(rp.ls),y:y+THICK,w:Math.max(X(rp.le)-X(rp.ls),2),h:THIN+1,z:2,tip:"loader warps ("+rp.lroles.join(", ")+
      ") of "+n.name+" CTA "+rp.cta+"\n"+lph.map(([p,a,b])=>p+" "+f2(b-a)+" µs").join(", ")});}
    else if(rp.ls!=null){ctx.fillStyle="#333";ctx.fillRect(clipL(X(rp.ls)),y+THICK+.5,Math.max(clipR(X(rp.le))-clipL(X(rp.ls)),.5),THIN);
     hits.push({x:X(rp.ls),y:y+THICK,w:Math.max(X(rp.le)-X(rp.ls),2),h:THIN+1,z:2,tip:"loader warps ("+
      rp.lroles.join(", ")+") of "+n.name+" CTA "+rp.cta+": "+f2(rp.ls)+" .. "+f2(rp.le)+" µs"});}
    if(n.flag){ctx.strokeStyle="#8e44ad";ctx.lineWidth=1.5;ctx.strokeRect(X(rp.s),y-.5,Math.max(X(rp.e)-X(rp.s),1),THICK+1);}
    hits.push({x:X(rp.s),y,w:Math.max(X(rp.e)-X(rp.s),2),h:THICK,z:2,node:i,tip:rp.cta<0?n.name+": CUPTI interval "+
     f2(rp.s)+" .. "+f2(rp.e)+" µs ("+n.nt+"; no CTA records)":n.name+" CTA "+rp.cta+" (SM "+rp.sm+")\n"+
     "start "+f2(rp.s)+", released "+f2(rp.w)+", main "+f2(rp.m)+", end "+f2(rp.e)+" µs\nwait "+f2((rp.w||rp.s)-rp.s)+
     " µs, work "+f2(rp.e-(rp.w||rp.s))+" µs"+(rp.ce!=null?"\ncompute lane "+f2(rp.cs)+" .. "+f2(rp.ce)+" ("+
     rp.croles.join(", ")+")":"")+(cph?"\nphases: "+cph.map(([p,a,b])=>p+" "+f2(b-a)).join(", ")+" µs":"")});}
  });
  if(selNode===i){ctx.strokeStyle="#000";ctx.lineWidth=1;ctx.strokeRect(X(n.s),y0-1,Math.max(X(n.e)-X(n.s),2),n.jobs.length*JOBH);}
  ctx.globalAlpha=1;}
 // critical path
 let prev=null;const rh=THICK,plabels=[];
 D.path.forEach((s,k)=>{const y=rowpos[s.n+":"+s.c];if(y==null){prev=null;return;}const x0=X(s.s),x1=X(s.e),d=s.e-s.s;
  const n=D.nodes[s.n]||{name:"?"};const inChain=chain?chain.segs.has(k):true;ctx.globalAlpha=inChain?1:.2;
  const yc=y+rh/2;
  if(vis(s.s-(s.wp||0),s.e)){
   if(s.wp>0){const xa=clipL(X(s.s-s.wp)),xb=clipR(X(s.s));if(xb>xa){ctx.fillStyle=P.producer;ctx.fillRect(xa,y-1,xb-xa,rh+1.5);}
    hits.push({x:xa,y:y-1,w:Math.max(xb-xa,1),h:rh+2,z:3,seg:k,tip:"producer still working: "+n.name+" CTA "+s.c+
     " resident, waited "+f2(s.wp)+" µs while "+(s.p>=0?D.nodes[s.p].name:"its producer")+" worked (overlapped)"});}
   const xa=clipL(x0),xb=clipR(x1);
   if(s.k==="work"&&xb-xa<3){ctx.fillStyle=RED;ctx.fillRect(xa,y-1.5,Math.max(xb-xa,.6),2);}
   else if(s.k==="work"){ctx.strokeStyle=RED;ctx.lineWidth=k===selSeg?2.5:1.4;if(n.opaque)ctx.setLineDash([3,1.5]);
    ctx.strokeRect(xa,y-1,Math.max(xb-xa,.6),rh+1.5);ctx.setLineDash([]);}
   else if(xb>xa){ctx.fillStyle=P[s.k]||"#ccc";ctx.fillRect(xa,y-1,xb-xa,rh+1.5);ctx.strokeStyle=RED;
    ctx.lineWidth=k===selSeg?2:.7;ctx.strokeRect(xa,y-1,xb-xa,rh+1.5);}
   if(xb-xa>=14)plabels.push({r:rowof[s.n+":"+s.c],xa,xb,d,k});
   const what={work:"work",handoff:"handoff (producer finished, consumer not yet released)",slot:"SM slot wait",
    launch:"launch"}[s.k];
   const ctaT=c=>c==null||c<0?" (CUPTI interval)":" CTA "+c;
   hits.push({x:xa,y:y-1,w:Math.max(xb-xa,3),h:rh+2,z:4,seg:k,tip:"path segment "+k+": "+what+"\n"+n.name+ctaT(s.c)+
    ": "+f2(d)+" µs ["+f2(s.s)+", "+f2(s.e)+"]"+(s.p>=0?"\nproducer "+D.nodes[s.p].name+ctaT(s.pc):"")+
    (n.opaque?"\nopaque (dashed): "+(n.source==="cupti"?"CUPTI only, waits inside count as work":"no named phases"):"")+
    (s.wp?"\nalso waited "+f2(s.wp)+" µs while the producer worked":"")+(n.flag?"\nPERTURBED kernel: read with care":
    "")+"\nclick: highlight its producer chain"});}
  if(prev&&pxu>=.8){ctx.strokeStyle=RED;ctx.lineWidth=.8;ctx.beginPath();ctx.moveTo(prev[0],prev[1]);ctx.lineTo(x0,yc);ctx.stroke();}
  prev=[x1,yc];ctx.globalAlpha=1;});
 // labels: path µs first (red, centered over the segment), then launch names in the space left; never overlapping
 ctx.font="bold 9px sans-serif";ctx.textAlign="left";
 plabels.sort((a,b)=>(b.xb-b.xa)-(a.xb-a.xa));
 for(const L of plabels){if(L.r==null)continue;const t=L.d.toFixed(L.d<10?2:1),tw=ctx.measureText(t).width;
  if(tw+2>L.xb-L.xa)continue;const x=(L.xa+L.xb)/2-tw/2;const o=occ[L.r];if(room(o,x-1,x+tw+1)<tw+2)continue;
  ctx.globalAlpha=chain&&!chain.segs.has(L.k)?.25:1;ctx.fillStyle=RED;ctx.fillText(t,x,rowY[L.r]+NAMEH-3);o.push([x-2,x+tw+2]);}
 ctx.globalAlpha=1;ctx.font="10px sans-serif";
 for(const i of visN.slice().sort((a,b)=>(D.nodes[b].e-D.nodes[b].s)-(D.nodes[a].e-D.nodes[a].s))){const n=D.nodes[i],r=PK.rowOf[i];
  const jd=n.jobs.length>1?", "+n.jobs.length+" jobs":"";const full=n.name+"  ["+n.nt+jd+"]";
  const [xa,w0]=spot(occ[r],clipL(X(n.s))+1,clipR(X(n.e)),ctx.measureText(full).width+3);const w=w0-3;if(w<14)continue;
  ctx.fillStyle=n.flag?"#8e44ad":(hiNodes&&!hiNodes.has(i)?"#bbb":"#222");
  const t=ctx.measureText(full).width<=w?full:fitText(n.name,w);if(!t)continue;
  ctx.fillText(t,xa,rowY[r]+NAMEH-3);occ[r].push([xa,xa+ctx.measureText(t).width+3]);
  hits.push({x:xa,y:rowY[r],w:ctx.measureText(t).width,h:NAMEH-1,z:1,node:i,tip:n.name+" ("+n.kind+"), "+n.nt+"\n"+
   n.jobs.map(j=>"job "+j.job+": CTAs "+j.ctas+" ("+j.n+")").join("\n")});}
 // counter strips of this GPU, right under the lanes
 function strip(c,li,y,h,col,name,small){ctx.fillStyle="#f6f6f6";ctx.fillRect(LEFT,y,W-LEFT-10,h);
  ctx.strokeStyle="#e0e0e0";ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(LEFT,Math.round(y+h/2)+.5);ctx.lineTo(W-10,Math.round(y+h/2)+.5);ctx.stroke();
  ctx.fillStyle=col;
  for(const s of c.samples){if(s[1]<t0||s[0]>t1)continue;const v=s[2+li];if(v==null)continue;const a=clipL(X(s[0])),b=clipR(X(s[1]));
   if(b<=a)continue;const hh=Math.max(0,Math.min(100,v))/100*h;ctx.fillRect(a,y+h-hh,Math.max(b-a,.5),hh);
   hits.push({x:a,y,w:Math.max(b-a,1),h,z:1,tip:()=>name+" "+(+v).toFixed(1)+"% ["+f2(s[0]+D.shift)+", "+f2(s[1]+D.shift)+
    "] µs\n"+c.labels.map((l,q)=>slab(l)+" "+(s[2+q]==null?"-":(+s[2+q]).toFixed(1))+"%").join(", ")});}
  ctx.strokeStyle="#bbb";ctx.strokeRect(LEFT+.5,y+.5,W-LEFT-11,h-1);
  ctx.fillStyle="#222";ctx.font=small?"9px sans-serif":"10px sans-serif";ctx.textBaseline="middle";
  ctx.fillText(fitText(name,LEFT-26),4,y+h/2);ctx.fillStyle="#777";ctx.font="8px sans-serif";ctx.textAlign="right";
  if(h>=20){ctx.fillText("100",LEFT-3,y+4);ctx.fillText("50",LEFT-3,y+h/2);}ctx.fillText("0",LEFT-3,y+h-3);
  ctx.textAlign="left";ctx.textBaseline="alphabetic";ctx.font="10px sans-serif";}
 if(cn){let yy=sy0;cn.labels.forEach((l,i)=>{const h=sh(l);strip(cn,i,yy,h,scol(l,i),slab(l)+" %"+(FLAT.has(l)?
  " (<1% all step)":""),FLAT.has(l));yy+=h+(FLAT.has(l)?2:STRIPGAP);});}
 // every GPU's strips: collapsed = one DRAM-read heat row per GPU; expanded = DRAM read, SM, tensor per GPU
 if(ranks.length){ctx.fillStyle="#333";ctx.font="bold 10px sans-serif";
  ctx.fillText((showGpus?"▾":"▸")+" every GPU on this axis ("+ranks.length+")"+(showGpus?"":": DRAM read, darker = higher"),4,gy0-4);
  hits.push({x:0,y:gy0-14,w:LEFT+260,h:14,z:5,toggle:"gpus",tip:"click: "+(showGpus?"collapse":"expand")+" the per-GPU strips"});
  ctx.font="10px sans-serif";let gy=gy0;
  for(const r of ranks){const c=rc[r],me=r===D.rank;
   if(!showGpus){const li=c.labels.indexOf("dram_read_pct");ctx.fillStyle="#f6f6f6";ctx.fillRect(LEFT,gy,W-LEFT-10,10);
    if(li>=0)for(const s of c.samples){if(s[1]<t0||s[0]>t1)continue;const v=s[2+li];if(v==null)continue;
     const a=clipL(X(s[0])),b=clipR(X(s[1]));if(b<=a)continue;ctx.fillStyle="rgba(47,109,181,"+(.05+.95*Math.max(0,Math.min(100,v))/100)+")";
     ctx.fillRect(a,gy,Math.max(b-a,.5),10);hits.push({x:a,y:gy,w:Math.max(b-a,1),h:10,z:1,tip:"GPU "+r+" DRAM read "+(+v).toFixed(1)+
      "% ["+f2(s[0]+D.shift)+", "+f2(s[1]+D.shift)+"] µs"});}
    ctx.fillStyle=me?"#000":"#444";ctx.font=(me?"bold ":"")+"9px sans-serif";ctx.textBaseline="middle";
    ctx.fillText("GPU "+r+(me?" (this map)":""),4,gy+5);ctx.textBaseline="alphabetic";ctx.font="10px sans-serif";gy+=11;}
   else{GL.forEach((l,k)=>{const li=c.labels.indexOf(l);if(li>=0)strip(c,li,gy,14,scol(l,k),"GPU "+r+" "+slab(l),true);gy+=17;});gy+=8;}}}
 // warp rows of the path CTAs
 if(wrows){ctx.fillStyle="#333";ctx.font="bold 10px sans-serif";ctx.fillText("warp rows of the CTAs on the critical path "+
  "(one row per warp; color = phase, named by the mark that ends it: previous mark .. its mark)",4,wy0-8);
  ctx.font="9px sans-serif";ctx.fillStyle="#888";ctx.fillText("heading: launch CTA;",4,wy0+10);
  ctx.fillText("left of rows: warp role",4,wy0+21);
  for(let k=0;k<bandY.length;k++){ctx.strokeStyle="#eeeeee";ctx.beginPath();ctx.moveTo(LEFT,wy0+bandY[k]+.5);
   ctx.lineTo(W-10,wy0+bandY[k]+.5);ctx.stroke();}
  for(const B of WG){const w=D.warps[B.g],n=D.nodes[w.node],gy=wy0+bandY[B.band];ctx.textBaseline="middle";
   ctx.fillStyle="#222";ctx.font="bold 9px sans-serif";ctx.fillText(n.name+" CTA "+w.cta,Math.max(B.xa,LEFT),gy+WHEAD/2+1);
   w.rows.forEach((r,i)=>{const y=gy+WHEAD+i*WROW;const ts=r.slice(2);
    ctx.fillStyle="#666";ctx.font="8px sans-serif";ctx.textAlign="right";
    if(B.xa-B.lw>=LEFT-2)ctx.fillText("w"+r[0]+" "+r[1],B.xa-3,y+WROW/2);ctx.textAlign="left";
    const pass=ts.map((t,k)=>[k,t]).filter(a=>a[1]!=null).sort((a,b)=>a[1]-b[1]);
    for(let q=0;q+1<pass.length;q++){const [k,t]=pass[q],[k2,t2]=pass[q+1];if(t2<=t||!vis(t,t2))continue;
     const nm=w.phases[k2]||String(k2),xa=clipL(X(t)),xb=clipR(X(t2));ctx.fillStyle=phCol(nm);
     ctx.fillRect(xa,y,Math.max(xb-xa,.4),WROW-1);
     ctx.font="7px sans-serif";const tx=fitText(nm,xb-xa-2);if(tx){ctx.fillStyle=dark(phCol(nm))?"#fff":"#111";
      ctx.fillText(tx,xa+1,y+WROW/2);}}
    if(pass.length&&vis(pass[0][1],pass[pass.length-1][1]))hits.push({x:X(pass[0][1]),y,w:Math.max(X(pass[pass.length-1][1])-
     X(pass[0][1]),2),h:WROW,z:2,tip:n.name+" CTA "+w.cta+" warp "+r[0]+" ("+r[1]+")\n"+pass.map(([k,t])=>
     (w.phases[k]||k)+" "+f2(t)).join(", ")});});
   ctx.textBaseline="alphabetic";ctx.font="10px sans-serif";}}
 $("win").textContent=" view "+f2(t0+D.shift)+" .. "+f2(t1+D.shift)+" µs ("+f2(t1-t0)+" µs)";
 document.body.setAttribute("data-h",String(Math.ceil(document.body.getBoundingClientRect().bottom+window.scrollY)));  // PNG export height
}
// ---------------------------------------------------------------- interaction
function hitAt(x,y){let best=null;for(const h of hits)if(x>=h.x&&x<=h.x+h.w&&y>=h.y&&y<=h.y+h.h)
 if(!best||h.z>=best.z)best=h;return best;}
function setChainFromSeg(k){const segs=new Set(),nodes=new Set();const tot={};for(let i=0;i<=k;i++){segs.add(i);
 const s=D.path[i];nodes.add(s.n);if(s.p>=0)nodes.add(s.p);tot[s.k]=(tot[s.k]||0)+(s.e-s.s);
 if(s.wp)tot.wait_producer=(tot.wait_producer||0)+s.wp;}
 chain={segs,nodes};const s=D.path[k],n=D.nodes[s.n];
 $("sel").innerHTML="<b>Producer chain of segment "+k+"</b> ("+esc(s.k)+" "+esc(n.name)+" CTA "+esc(s.c)+", "+f2(s.e-s.s)+
  " µs): path start .. this segment = "+Object.entries(tot).map(([a,b])=>esc(a)+" "+f1(b)).join(" + ")+
  " µs. <a href='#' id='clr'>clear</a>";$("clr").onclick=e=>{e.preventDefault();chain=null;selSeg=-1;selNode=-1;
  $("sel").textContent="";draw();};}
function setChainFromNode(i){const nodes=new Set([i]);const st=[i];while(st.length&&nodes.size<200){const j=st.pop();
 for(const p of D.nodes[j].preds||[])if(!nodes.has(p)){nodes.add(p);st.push(p);}}
 chain={segs:new Set(D.path.map((s,k)=>nodes.has(s.n)?k:-1).filter(k=>k>=0)),nodes};
 $("sel").innerHTML="<b>"+esc(D.nodes[i].name)+"</b> and the "+(nodes.size-1)+" launches it depends on"+
 (D.nodes[i].preds&&D.nodes[i].preds.length?"":" (no edges in the map)")+". <a href='#' id='clr'>clear</a>";
 $("clr").onclick=e=>{e.preventDefault();chain=null;selSeg=-1;selNode=-1;$("sel").textContent="";draw();};}
cv.addEventListener("mousemove",e=>{const r=cv.getBoundingClientRect(),h=hitAt(e.clientX-r.left,e.clientY-r.top);
 const tp=$("tip");if(drag){tp.style.display="none";return;}
 if(h){tp.textContent=typeof h.tip==="function"?h.tip():h.tip;tp.style.display="block";tp.style.left=Math.min(e.clientX+12,window.innerWidth-530)+"px";
  tp.style.top=(e.clientY+12)+"px";}else tp.style.display="none";});
cv.addEventListener("mouseleave",()=>{$("tip").style.display="none";});
let drag=null,moved=false;
cv.addEventListener("mousedown",e=>{drag={x:e.clientX,a:t0,b:t1};moved=false;});
window.addEventListener("mouseup",e=>{if(drag&&!moved){const r=cv.getBoundingClientRect();const h=hitAt(e.clientX-r.left,
 e.clientY-r.top);if(h&&h.toggle==="gpus"){showGpus=!showGpus;$("c-gpus").checked=showGpus;draw();}
 else if(h&&h.seg!=null){selSeg=h.seg;selNode=-1;setChainFromSeg(h.seg);draw();}
 else if(h&&h.node!=null){selNode=h.node;selSeg=-1;setChainFromNode(h.node);draw();}}drag=null;});
window.addEventListener("mousemove",e=>{if(!drag)return;const W=cv.clientWidth,pxu=(W-LEFT-10)/(drag.b-drag.a);
 const dt=(e.clientX-drag.x)/pxu;if(Math.abs(e.clientX-drag.x)>2)moved=true;if(moved){t0=drag.a-dt;t1=drag.b-dt;draw();}});
cv.addEventListener("wheel",e=>{e.preventDefault();const r=cv.getBoundingClientRect(),W=cv.clientWidth;
 const tc=t0+(e.clientX-r.left-LEFT)*(t1-t0)/(W-LEFT-10);const f=Math.exp(e.deltaY*.0015);zoomAt(tc,f);},{passive:false});
function zoomAt(tc,f){const nw=Math.max((t1-t0)*f,1e-3);t0=tc-(tc-t0)*nw/(t1-t0);t1=t0+nw;draw();}
function fit(){t0=-D.span*.01;t1=D.span*1.01;draw();}
cv.addEventListener("dblclick",fit);$("b-fit").onclick=fit;
$("b-in").onclick=()=>zoomAt((t0+t1)/2,.5);$("b-out").onclick=()=>zoomAt((t0+t1)/2,2);
$("q").addEventListener("change",e=>{const q=e.target.value.trim();if(!q)return;const i=D.nodes.findIndex(n=>
 n.name===q||n.kind===q||n.name.includes(q));if(i<0){$("sel").textContent="no launch matches "+q;return;}
 const n=D.nodes[i],pad=Math.max((n.e-n.s)*.15,.5);t0=n.s-pad;t1=n.e+pad;selNode=i;setChainFromNode(i);draw();});
$("c-gpus").onchange=e=>{showGpus=e.target.checked;draw();};$("c-warps").onchange=e=>{showWarps=e.target.checked;draw();};
$("tracks").value=String(TRACKS);$("tracks").onchange=e=>{TRACKS=+e.target.value;draw();};
$("b-png").onclick=()=>{const a=document.createElement("a");a.download=(D.title||"ctamap").replace(/[^A-Za-z0-9._-]+/g,
 "_")+".png";a.href=cv.toDataURL("image/png");a.click();};
window.addEventListener("resize",()=>{legend();draw();});
window.addEventListener("keydown",e=>{if(e.target.tagName==="INPUT")return;if(e.key==="+"||e.key==="=")zoomAt((t0+t1)/2,.5);
 else if(e.key==="-")zoomAt((t0+t1)/2,2);else if(e.key==="0")fit();});
header();legend();if(D.init){t0=D.init[0];t1=D.init[1];draw();}else fit();
</script></body></html>
"""

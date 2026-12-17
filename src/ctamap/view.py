"""Interactive, self-contained HTML viewer of a map (no network access: data, script and styles are inline).

What it shows (docs/reading-a-map.md): time left to right; one lane per launch, packed into tracks; per lane one row
per *job* (CTAs whose warps have the same roles: Figure 13's rows) with the CTA range and count; the job's light band
spans its CTAs, the thick lane is the compute warps and the thin lane the loader warps of the CTA on the critical
path; the critical path in red with µs per segment; waits hatched (gray: producer still working, orange: handoff,
purple: SM slot, dark: launch); amber bands where no compute CTA on the GPU works; warp lanes of the CTAs on the path;
counter strips; per-rank table; perturbation flags.

Interaction: wheel = zoom around the cursor, drag = pan, double-click = whole step, hover = details, click a path
segment = highlight its producer chain (the path up to it, with its µs split), click a lane = highlight the launches
it depends on (edges), search box = jump to a launch, "PNG" = save the current view.
"""
from __future__ import annotations

import html
import json
from typing import Mapping, Optional

from . import info as MI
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
            jobs_all = MI.cta_jobs(n)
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
                    reps.append({"cta": c, "sm": r[1], "s": _r(r[2]), "w": _r(r[3]), "m": _r(r[4]), "e": _r(r[5]),
                                 "cs": _r(cw.get("start")), "ce": _r(cw.get("end")), "ls": _r(ld.get("start")),
                                 "le": _r(ld.get("end")), "lroles": ld.get("roles", []),
                                 "croles": cw.get("roles", [])})
                jobs.append({"job": j["job"], "ctas": j["ctas"], "n": j["n"], "s": _r(j["first_start"]),
                             "w": _r(j["first_waited"]), "e": _r(j["last_end"]), "reps": reps,
                             "path_ctas": [c for c in dict.fromkeys(pcs) if c in ids]})
        nodes.append({"name": n["name"], "kind": n.get("kind", n["name"]), "color": _color(n.get("kind", n["name"])),
                      "grid": n.get("grid"), "n": len(cs), "source": n.get("source", "stamp"),
                      "comm": MI.is_comm(n), "opaque": MI.kernel_of(n) in hinted, "flag": n["name"] in flagged,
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
        "counters": m.get("counters") or None, "rank_counters": m.get("rank_counters") or None,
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
tracks <select id="tracks"><option>1</option><option>2</option><option>4</option><option>8</option><option>16</option>
<option>32</option></select><button id="b-png">PNG</button><span id="win" class="muted"></span></div>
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
 if(D.opaque.length)h+="<p><b>Opaque</b> (no named phases; dashed): "+D.opaque.map(o=>esc(o.kernel)+" "+
  o.opaque_us.toFixed(0)+" µs ("+(100*o.frac).toFixed(1)+"%)").join("; ")+". Add Level 2-3 marks to see inside.</p>";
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
 const L=$("legend"),W=Math.min(window.innerWidth-24,1400);L.width=W*dpr;L.height=26*dpr;L.style.width=W+"px";
 L.style.height="26px";const g=L.getContext("2d");g.scale(dpr,dpr);g.font="11px sans-serif";g.textBaseline="middle";
 let x=2;const item=(draw,label)=>{draw(g,x,6);g.fillStyle="#222";g.fillText(label,x+26,13);
  x+=30+g.measureText(label).width+12;};
 item((g,x,y)=>{g.fillStyle="#cfcfcf";g.fillRect(x,y,8,14);g.fillStyle=PALETTE0;g.fillRect(x+8,y,8,14);
  g.globalAlpha=.6;g.fillRect(x+16,y,6,14);g.globalAlpha=1},"wait / work / after main");
 item((g,x,y)=>{g.fillStyle=PALETTE0;g.fillRect(x,y,22,9);g.fillStyle="#333";g.fillRect(x,y+11,22,3)},
  "compute lane / loader lane");
 item((g,x,y)=>{g.strokeStyle=RED;g.lineWidth=1.5;g.strokeRect(x+.5,y+.5,21,13)},"critical path");
 for(const k of ["producer","handoff","slot","launch"])item((g,x,y)=>{g.fillStyle=P[k];g.fillRect(x,y,22,14);
  g.strokeStyle=RED;g.lineWidth=.6;g.strokeRect(x,y,22,14)},{producer:"producer still working",handoff:
  "handoff",slot:"SM slot",launch:"launch"}[k]);
 item((g,x,y)=>{g.fillStyle=AMBER;g.globalAlpha=.4;g.fillRect(x,y,22,14);g.globalAlpha=1},"no compute");
 item((g,x,y)=>{g.setLineDash([3,2]);g.strokeStyle=RED;g.strokeRect(x+.5,y+.5,21,13);g.setLineDash([])},"opaque");
 item((g,x,y)=>{g.strokeStyle="#8e44ad";g.lineWidth=2;g.strokeRect(x+1,y+1,20,12)},"perturbed");
}
const PALETTE0="#4e79a7";
// ---------------------------------------------------------------- drawing
function layout(){
 const thick=9,thin=3,jobH=thick+thin+3;let maxJobs=1;for(const n of D.nodes)maxJobs=Math.max(maxJobs,n.jobs.length);
 const laneH=maxJobs*jobH,trackH=laneH+14;return {thick,thin,jobH,laneH,trackH};
}
function draw(){
 const W=Math.max(600,$("wrap").clientWidth||window.innerWidth-24),G=layout(),top=22;
 const tracksBottom=top+TRACKS*G.trackH;let wrows=0;for(const w of D.warps)wrows=Math.max(wrows,w.rows.length);
 const wy0=tracksBottom+18,wrow=6,cn=D.counters,rc=D.rank_counters;
 const nStrip=(cn?cn.labels.length:0),stripH=22;let sy=wy0+(wrows?wrows*wrow+16:0);
 const rStrips=rc?Object.keys(rc).length*3:0;const H=sy+nStrip*(stripH+4)+(rStrips?rStrips*11+Object.keys(rc).length*3+16:0)+20;
 cv.width=W*dpr;cv.height=H*dpr;cv.style.width=W+"px";cv.style.height=H+"px";ctx.setTransform(dpr,0,0,dpr,0,0);
 ctx.clearRect(0,0,W,H);ctx.font="10px sans-serif";hits=[];
 const pxu=(W-LEFT-10)/(t1-t0),X=t=>LEFT+(t-t0)*pxu,vis=(a,b)=>b>=t0&&a<=t1;
 const clipL=x=>Math.max(x,LEFT);
 // axis
 const span=t1-t0;let tick=1e-3;for(const t of [.001,.002,.005,.01,.02,.05,.1,.2,.5,1,2,5,10,20,50,100,200,500,1e3,2e3,5e3,1e4,2e4,5e4])
  {if(span/t<=Math.max(4,(W-LEFT)/90)){tick=t;break}tick=t;}
 ctx.strokeStyle="#eee";ctx.fillStyle="#666";ctx.textBaseline="alphabetic";
 for(let t=Math.ceil((t0+D.shift)/tick)*tick-D.shift;t<=t1;t+=tick){const x=X(t);ctx.beginPath();ctx.moveTo(x,top-4);
  ctx.lineTo(x,H-12);ctx.stroke();const v=t+D.shift;ctx.fillText((Math.abs(v)<1e-9?0:+v.toPrecision(6))+" µs",x+2,top-8);}
 // amber bands
 ctx.fillStyle=AMBER;ctx.globalAlpha=.28;
 for(const [a,b] of D.gaps)if(vis(a,b)){const x=clipL(X(a));const w=Math.max(X(b)-x,.6);ctx.fillRect(x,top-4,w,
  tracksBottom-top+4);hits.push({x,y:top-4,w,h:tracksBottom-top+4,z:0,tip:"no compute CTA working "+f2(b-a)+
  " µs ["+f2(a+D.shift)+", "+f2(b+D.shift)+"]"});}
 ctx.globalAlpha=1;
 // track labels
 ctx.fillStyle="#888";for(let k=0;k<TRACKS;k++)ctx.fillText("track "+k,4,top+k*G.trackH+10);
 const rowpos={},hiNodes=chain?chain.nodes:null;
 D.nodes.forEach((n,i)=>{
  if(!n.jobs.length)return;const y0=top+(i%TRACKS)*G.trackH;const dim=hiNodes&&!hiNodes.has(i);
  ctx.globalAlpha=dim?.25:1;
  n.jobs.forEach((j,k)=>{const y=y0+k*G.jobH;for(const c of j.path_ctas||[])if(rowpos[i+":"+c]==null)rowpos[i+":"+c]=y;
   if(vis(j.s,j.e)){
    if(j.w>j.s){ctx.fillStyle="#e4e4e4";ctx.fillRect(clipL(X(j.s)),y,Math.max(X(j.w)-clipL(X(j.s)),0),G.thick);}
    ctx.fillStyle=n.color;ctx.globalAlpha=(dim?.25:1)*.35;const xa=clipL(X(j.w));
    ctx.fillRect(xa,y,Math.max(X(j.e)-xa,.5),G.thick);ctx.globalAlpha=dim?.25:1;
    hits.push({x:xa,y,w:Math.max(X(j.e)-xa,2),h:G.thick+G.thin,z:1,node:i,tip:n.name+" ("+n.kind+")\n"+
     "job "+j.job+": CTAs "+j.ctas+" ("+j.n+")\nfirst start "+f2(j.s)+", first released "+f2(j.w)+", last end "+
     f2(j.e)+" µs\ngrid "+JSON.stringify(n.grid)+", "+n.n+" CTAs, source "+n.source+(n.opaque?"\nOPAQUE: no named phases":
     "")+(n.flag?"\nPERTURBED: stamped duration moved over the threshold":"")});}
   for(const r of j.reps){rowpos[i+":"+r.cta]=y;if(!vis(r.s,r.e))continue;
    if(r.w!=null&&r.w>r.s){ctx.fillStyle="#cfcfcf";ctx.fillRect(clipL(X(r.s)),y,Math.max(X(r.w)-clipL(X(r.s)),0),G.thick);}
    const cs=r.cs!=null?r.cs:(r.w!=null?r.w:r.s),ce=r.ce!=null?r.ce:r.e;
    const sp=(r.m!=null&&r.m>=cs&&r.m<=ce)?r.m:ce;ctx.fillStyle=n.color;
    if(sp>cs)ctx.fillRect(clipL(X(cs)),y,Math.max(X(sp)-clipL(X(cs)),.5),G.thick);
    if(ce>sp){ctx.globalAlpha=(dim?.25:1)*.6;ctx.fillRect(clipL(X(sp)),y,Math.max(X(ce)-clipL(X(sp)),.5),G.thick);
     ctx.globalAlpha=dim?.25:1;}
    if(r.ls!=null){ctx.fillStyle="#333";ctx.fillRect(clipL(X(r.ls)),y+G.thick+.5,Math.max(X(r.le)-clipL(X(r.ls)),.5),G.thin);
     hits.push({x:X(r.ls),y:y+G.thick,w:Math.max(X(r.le)-X(r.ls),2),h:G.thin+1,z:2,tip:"loader warps ("+
      r.lroles.join(", ")+") of "+n.name+" CTA "+r.cta+": "+f2(r.ls)+" .. "+f2(r.le)+" µs"});}
    if(n.flag){ctx.strokeStyle="#8e44ad";ctx.lineWidth=1.5;ctx.strokeRect(X(r.s),y-.5,Math.max(X(r.e)-X(r.s),1),G.thick+1);}
    hits.push({x:X(r.s),y,w:Math.max(X(r.e)-X(r.s),2),h:G.thick,z:2,node:i,tip:n.name+" CTA "+r.cta+" (SM "+r.sm+")\n"+
     "start "+f2(r.s)+", released "+f2(r.w)+", main "+f2(r.m)+", end "+f2(r.e)+" µs\nwait "+f2((r.w||r.s)-r.s)+
     " µs, work "+f2(r.e-(r.w||r.s))+" µs"+(r.ce!=null?"\ncompute lane "+f2(r.cs)+" .. "+f2(r.ce)+" ("+
     r.croles.join(", ")+")":"")});}
   if(n.jobs.length>1&&(X(j.e)-X(j.s))>60){ctx.fillStyle="#222";ctx.font="8px sans-serif";
    ctx.fillText(j.job+" [CTAs "+j.ctas+"] ("+j.n+")",clipL(X(j.s))+1,y+G.thick-1);ctx.font="10px sans-serif";}
  });
  if(vis(n.s,n.e)&&(X(n.e)-X(n.s))>36){ctx.fillStyle=n.flag?"#8e44ad":"#333";let lab=n.name;
   if(n.jobs.length==1)lab+=" [CTAs "+n.jobs[0].ctas+"] ("+n.jobs[0].n+")";ctx.fillText(lab,clipL(X(n.s)),y0+G.laneH+9);}
  if(selNode===i){ctx.strokeStyle="#000";ctx.lineWidth=1;ctx.strokeRect(X(n.s),y0-1,Math.max(X(n.e)-X(n.s),2),G.laneH);}
  ctx.globalAlpha=1;});
 // critical path
 let prev=null;const rh=G.thick;
 D.path.forEach((s,k)=>{const y=rowpos[s.n+":"+s.c];if(y==null)return;const x0=X(s.s),x1=X(s.e),d=s.e-s.s;
  const n=D.nodes[s.n]||{name:"?"};const inChain=chain?chain.segs.has(k):true;ctx.globalAlpha=inChain?1:.2;
  const yc=y+rh/2;
  if(vis(s.s-(s.wp||0),s.e)){
   if(s.wp>0){ctx.fillStyle=P.producer;ctx.fillRect(X(s.s-s.wp),y-1,s.wp*pxu,rh+1.5);
    hits.push({x:X(s.s-s.wp),y:y-1,w:s.wp*pxu,h:rh+2,z:3,seg:k,tip:"producer still working: "+n.name+" CTA "+s.c+
     " resident, waited "+f2(s.wp)+" µs while "+(s.p>=0?D.nodes[s.p].name:"its producer")+" worked (overlapped)"});}
   if(s.k==="work"){ctx.strokeStyle=RED;ctx.lineWidth=k===selSeg?2.5:1.3;if(n.opaque)ctx.setLineDash([3,1.5]);
    ctx.strokeRect(x0,y-1,Math.max(x1-x0,.6),rh+1.5);ctx.setLineDash([]);}
   else if(x1>x0){ctx.fillStyle=P[s.k]||"#ccc";ctx.fillRect(x0,y-1,x1-x0,rh+1.5);ctx.strokeStyle=RED;
    ctx.lineWidth=k===selSeg?2:.6;ctx.strokeRect(x0,y-1,x1-x0,rh+1.5);}
   if(x1-x0>=24){ctx.fillStyle=RED;ctx.font="9px sans-serif";ctx.textAlign="center";
    ctx.fillText(d.toFixed(d<10?2:1),(x0+x1)/2,y-2.5);ctx.textAlign="left";ctx.font="10px sans-serif";}
   const what={work:"work",handoff:"handoff (producer finished, consumer not yet released)",slot:"SM slot wait",
    launch:"launch"}[s.k];
   hits.push({x:x0,y:y-1,w:Math.max(x1-x0,3),h:rh+2,z:4,seg:k,tip:"path segment "+k+": "+what+"\n"+n.name+" CTA "+
    s.c+": "+f2(d)+" µs ["+f2(s.s)+", "+f2(s.e)+"]"+(s.p>=0?"\nproducer "+D.nodes[s.p].name+" CTA "+s.pc:"")+
    (s.wp?"\nalso waited "+f2(s.wp)+" µs while the producer worked":"")+(n.flag?"\nPERTURBED kernel: read with care":
    "")+"\nclick: highlight its producer chain"});}
  if(prev){ctx.strokeStyle=RED;ctx.lineWidth=.8;ctx.beginPath();ctx.moveTo(prev[0],prev[1]);ctx.lineTo(x0,yc);ctx.stroke();}
  prev=[x1,yc];ctx.globalAlpha=1;});
 // warp lanes of the path CTAs
 if(wrows){ctx.fillStyle="#333";ctx.fillText("warp lanes of the CTAs on the critical path (color = interval after each "+
  "phase; names where they fit)",4,wy0-4);
  for(const w of D.warps){const n=D.nodes[w.node];w.rows.forEach((r,i)=>{const y=wy0+i*wrow;const ts=r.slice(2);
   const pass=ts.map((t,k)=>[k,t]).filter(a=>a[1]!=null).sort((a,b)=>a[1]-b[1]);
   for(let q=0;q+1<pass.length;q++){const [k,t]=pass[q],[k2,t2]=pass[q+1];if(t2<=t||!vis(t,t2))continue;
    ctx.fillStyle=PHC[k%PHC.length];ctx.fillRect(clipL(X(t)),y,Math.max(X(t2)-clipL(X(t)),.4),wrow-.8);
    const nm=w.phases[k2]||String(k2);if(i===0&&X(t2)-X(t)>nm.length*5+4){ctx.fillStyle="#111";ctx.font="7px sans-serif";
     ctx.textAlign="right";ctx.fillText(nm,X(t2)-1,y+wrow-1);ctx.textAlign="left";ctx.font="10px sans-serif";}}
   if(pass.length&&vis(pass[0][1],pass[pass.length-1][1]))hits.push({x:X(pass[0][1]),y,w:Math.max(X(pass[pass.length-1][1])-
    X(pass[0][1]),2),h:wrow,z:2,tip:n.name+" CTA "+w.cta+" warp "+r[0]+" ("+r[1]+")\n"+pass.map(([k,t])=>
    (w.phases[k]||k)+" "+f2(t)).join(", ")});});}}
 // counter strips
 function strip(c,li,y,h,col,name){ctx.fillStyle="#fafafa";ctx.fillRect(LEFT,y,W-LEFT-10,h);
  for(const s of c.samples){const a=Math.max(s[0],t0),b=Math.min(s[1],t1),v=s[2+li];if(b<=a||v==null)continue;
   const hh=Math.max(0,Math.min(100,v))/100*h;ctx.fillStyle=col;ctx.globalAlpha=.75;
   ctx.fillRect(X(a),y+h-hh,Math.max(X(b)-X(a),.5),hh);ctx.globalAlpha=1;
   hits.push({x:X(a),y,w:Math.max(X(b)-X(a),1),h,z:1,tip:name+" "+(+v).toFixed(1)+"% ["+f2(s[0]+D.shift)+", "+
    f2(s[1]+D.shift)+"] µs"});}
  ctx.fillStyle="#222";ctx.font="9px sans-serif";ctx.fillText(name,4,y+Math.min(10,h-1));ctx.font="10px sans-serif";}
 if(cn){cn.labels.forEach((l,i)=>{strip(cn,i,sy,stripH,STRIPC[i%STRIPC.length],l+" %");sy+=stripH+4;});}
 if(rc){sy+=12;ctx.fillStyle="#333";ctx.fillText("counter strips of every GPU on this axis",4,sy-3);
  for(const r of Object.keys(rc).sort((a,b)=>a-b)){const c=rc[r];["dram_read_pct","tensor_pct","sm_active_pct"].
   forEach((l,k)=>{const li=c.labels.indexOf(l);if(li<0)return;strip(c,li,sy,10,STRIPC[k],"rank "+r+" "+l);sy+=11;});sy+=3;}}
 $("win").textContent=" view "+f2(t0+D.shift)+" .. "+f2(t1+D.shift)+" µs ("+f2(t1-t0)+" µs)";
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
 if(h){tp.textContent=h.tip;tp.style.display="block";tp.style.left=Math.min(e.clientX+12,window.innerWidth-530)+"px";
  tp.style.top=(e.clientY+12)+"px";}else tp.style.display="none";});
cv.addEventListener("mouseleave",()=>{$("tip").style.display="none";});
let drag=null,moved=false;
cv.addEventListener("mousedown",e=>{drag={x:e.clientX,a:t0,b:t1};moved=false;});
window.addEventListener("mouseup",e=>{if(drag&&!moved){const r=cv.getBoundingClientRect();const h=hitAt(e.clientX-r.left,
 e.clientY-r.top);if(h&&h.seg!=null){selSeg=h.seg;selNode=-1;setChainFromSeg(h.seg);draw();}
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
$("tracks").value=String(TRACKS);$("tracks").onchange=e=>{TRACKS=+e.target.value;draw();};
$("b-png").onclick=()=>{const a=document.createElement("a");a.download=(D.title||"ctamap").replace(/[^A-Za-z0-9._-]+/g,
 "_")+".png";a.href=cv.toDataURL("image/png");a.click();};
window.addEventListener("resize",()=>{legend();draw();});
window.addEventListener("keydown",e=>{if(e.target.tagName==="INPUT")return;if(e.key==="+"||e.key==="=")zoomAt((t0+t1)/2,.5);
 else if(e.key==="-")zoomAt((t0+t1)/2,2);else if(e.key==="0")fit();});
header();legend();if(D.init){t0=D.init[0];t1=D.init[1];draw();}else fit();
</script></body></html>
"""

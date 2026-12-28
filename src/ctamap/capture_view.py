"""A capture-wide GPU/process/stream timeline, with the existing map viewer for phase detail.

Raw CUPTI timestamps share the capture's host time axis. Independently selected step maps are never overlaid on
that axis: their own viewer explains their path and any fitted multi-GPU clock alignment separately.
"""
from collections import defaultdict
import html
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from . import info, mapjson
from .info import _union
from .overlay import SampleWindows, _intersect, _len
from .perfetto import _pack
from .profile_build import records, short
from .view import render_html, _color
from .counters import load_capture, evidence


def _capture_lane(key, rows):
    """Keep row indices stable for PM annotations even when kernel intervals overlap."""
    ends = []
    levels = [_pack(ends, r[0], r[1]) for r in rows]
    lane = dict(gpu=key[0], pid=key[1], stream=key[2], rows=rows)
    if len(ends) > 1:
        lane.update(levels=levels, depth=len(ends))
    return lane


def _worker_costs(stages):
    """Partition one receipt only; sampler details are nested within these stages."""
    groups = {"before_sampling": ("setup", "start"),
              "after_sampling": ("stop", "decode", "save", "postprocess", "cleanup"),
              "trigger_wait": ("wait_for_trigger",), "sampling": ("sampling_window",)}
    if not isinstance(stages, dict) or set(stages) != {k for keys in groups.values() for k in keys}:
        return None
    if any(type(ns) is not int or ns < 0 for ns in stages.values()):
        return None
    return {name: sum(stages[k] for k in keys) for name, keys in groups.items()}


def _timeline(run):
    run = Path(run)
    per_device = records(run)
    rows = [r for rs in per_device.values() for r in rs]
    origin = min((r["start"] for r in rows), default=0)
    lanes = defaultdict(list)
    names, symbols = {}, []
    for r in rows:
        if r["name"] not in names:
            names[r["name"]] = len(symbols)
            symbols.append({"name": r["name"], "short": short(r["name"]), "color": _color(short(r["name"]))})
        lanes[(r["device"], r["pid"], r["stream"])].append([
            (r["start"] - origin) / 1000, (r["end"] - origin) / 1000, names[r["name"]],
            r["correlation"], r["graph_node"], r["grid"], r["block"]])
    for lane in lanes.values():
        lane.sort()
    # Only gaps bounded on both sides by recorded kernels on this device.
    # A gap on one stream can be covered by another process or stream.
    gaps, kernel_windows = {}, {}
    for gpu, launches in per_device.items():
        busy = _union([(r["start"], r["end"]) for r in launches])
        kernel_windows[gpu] = [((a - origin) / 1000, (b - origin) / 1000) for a, b in busy]
        gaps[str(gpu)] = [[(left[1] - origin) / 1000, (right[0] - origin) / 1000]
                          for left, right in zip(busy, busy[1:])]
    report_path = run / "profile.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else {"status": "unknown"}
    span = max(((r["end"] - origin) / 1000 for r in rows), default=0)
    counters = []
    errors = list(report.get("collection_errors", []))
    for key in ("error", "build_error"):
        if report.get(key):
            errors.append(report[key])
    receipt = report.get("counters") or {}
    marker = None
    if not report_path.exists():
        for name in ("pm-error", "pm-done", "pm-saved"):
            if (run / name).exists():
                marker = name
                receipt = json.loads((run / name).read_text())
                if name == "pm-error":
                    errors.append(receipt.get("error") or "PM worker failed.")
                    report["status"] = "failed"
                break
    requested = set(report.get("counter_devices", []))
    missing = requested.copy()
    failed = receipt.get("complete") is False or bool(receipt.get("errors"))
    for message in receipt.get("errors", []):
        if message not in errors:
            errors.append(message)
    if receipt.get("complete") is False:
        errors.append("PM worker did not complete; retained samples are partial evidence.")

    def timelines():
        nonlocal failed
        for path in sorted(run.glob("counters-device-*.json")):
            try:
                device = int(path.stem.split("-")[-1])
                missing.discard(device)
                yield device, path, load_capture(path, device)
            except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
                failed = True
                errors.append(f"{path.name}: {exc}")
                continue

    sources = timelines()
    if not rows:
        # A bracketed run has stamp maps and PM samples but no launch records.
        sources = list(sources)
        # A full decode image can lose the tail without a gap between retained samples.
        # Keep the measured acquisition envelope visible, even when no bins survived.
        bounds = []
        for _, _, t in sources:
            a, b = t.meta.get("acquisition_begin_ns"), t.meta.get("acquisition_end_ns")
            data = (min(t.t0), max(t.t1)) if len(t) else None
            if type(a) is int and type(b) is int and 0 < a < b and (
                    not data or a <= data[0] <= data[1] <= b):
                bounds.append((a, b))
            elif data:
                bounds.append(data)
        if bounds:
            origin = min(a for a, _ in bounds)
            span = (max(b for _, b in bounds) - origin) / 1000
    for device, path, timeline in sources:
        if not len(timeline):
            errors.append(f"GPU {device}: PM file contains no samples.")
        failed |= not len(timeline) or timeline.overflow
        strips = timeline.strips(origin, span * 1000)
        provenance = evidence(strips, span)
        provenance["recorded_launches"] = len(per_device.get(device, ()))
        if rows and not provenance["recorded_launches"]:
            provenance["warnings"].append("No kernel records for this GPU; PM samples are device-wide.")
        if device in kernel_windows:
            windows = kernel_windows[device]
            provenance["kernel_union_us"] = round(_len(windows), 3)
            provenance["kernel_unmeasured_us"] = {
                label: round(_len(_intersect(windows, provenance["unmeasured_us"].get(label, []))), 3)
                for label in strips["labels"]}
            uncovered = [label for label, duration in provenance["kernel_unmeasured_us"].items()
                         if duration == provenance["kernel_union_us"]]
            if uncovered and strips["samples"]:
                provenance["warnings"].append(
                    "No valid PM samples overlap recorded kernels on this GPU for: " + ", ".join(uncovered))
        bins = SampleWindows(strips)
        # Row indices are local to a stream and stay valid when the GPU selector filters lanes.
        provenance["no_full_sample_rows"] = {
            f"{pid}:{stream}": [i for i, row in enumerate(lane) if not bins.contains_bin(row[0], row[1])]
            for (gpu, pid, stream), lane in lanes.items() if gpu == device}
        # These are the original PM timestamps, not an inferred offset or a separate-run warp.
        counters.append({"gpu": timeline.meta.get("device"), "source": path.name,
                         **strips, "evidence": provenance})
        errors.extend(f"GPU {timeline.meta.get('device')}: {message}" for message in provenance["warnings"])
        if len(timeline) and not strips["samples"]:
            failed = True
            errors.append(f"{path.name}: PM timestamps do not overlap the activity window; no offset inferred.")
        elif strips["samples"]:
            absent = [label for label, gaps in provenance["unmeasured_us"].items() if gaps == [[0, span]]]
            if absent:
                failed = True
                errors.append(f"GPU {device}: no valid samples in the activity window for {', '.join(absent)}.")
    for device in sorted(missing):
        errors.append(f"GPU {device}: requested PM file missing.")
    status = report.get("status", "unknown")
    if status in ("complete", "unknown") and (missing or failed):
        status = "partial"
    return {"kernel_gaps_us": gaps, "lanes": [_capture_lane(k, v) for k, v in sorted(lanes.items())], "symbols": symbols, "origin_ns": origin,
            "schema": "ctamap.capture/1", "span": span, "counters": counters,
            "kernels": len(rows), "status": status,
            "axis_source": "activity" if rows else ("pm" if span else None),
            "pm_worker_startup_ns": report.get("pm_worker_startup_ns"),
            "pm_start_to_arm_ns": report.get("pm_start_to_arm_ns"),
            "parent_wall_ns": report.get("parent_wall_ns", {}),
            "pm_worker_windows": [{"pm_worker_wall_ns": w.get("worker_wall_ns", {}),
                                   "pm_worker_cost_ns": _worker_costs(w.get("worker_wall_ns"))}
                                  for w in receipt.get("windows", [])],
            "pm_worker_cost_ns": _worker_costs(receipt.get("worker_wall_ns")),
            "pm_worker_marker": marker, "pm_worker_wall_ns": receipt.get("worker_wall_ns", {}),
            "counter_devices": sorted(requested), "missing_counter_devices": sorted(missing),
            "errors": errors}


def map_window(m, origin_ns):
    """Relative capture coordinates; subtract integers before converting to microseconds."""
    axis = m.get("capture_axis") or {}
    device = info.gpu_identity(m)["device"]
    if device is None or axis.get("pid") is None or axis.get("origin_ns") is None:
        return None
    start = (int(axis["origin_ns"]) - int(origin_ns)) / 1000
    identity = {}
    meta = (m.get("counters") or {}).get("meta") or {}
    if meta.get("pass") == "same" and meta.get("device") == axis["device"]:
        begin = int(axis["origin_ns"])
        end = begin + round(m["span_us"] * 1000)
        error = (axis.get("stamp_clock") or {}).get("error_bound_ns") or 0
        matches = [i for i, w in enumerate(meta.get("windows", []))
                   if type(w.get("acquisition_begin_ns")) is int and type(w.get("acquisition_end_ns")) is int
                   and w["acquisition_begin_ns"] <= begin - error < end + error <= w["acquisition_end_ns"]]
        if len(matches) == 1:
            identity["pm_window_index"] = matches[0]
    if axis.get("target"):
        identity["target"] = axis["target"]
        inv = axis.get("invocation")
        if inv:
            identity.update(stream=inv.get("stream"), graph_node=inv.get("graph_node"),
                            launch_start=(inv["start"] - origin_ns) / 1000,
                            launch_end=(inv["end"] - origin_ns) / 1000)
    return {**identity, "gpu": device, "pid": axis["pid"], "start": start,
            "end": start + m["span_us"], "correlations": axis.get("correlations", []),
            "error_us": ((axis.get("stamp_clock") or {}).get("error_bound_ns") or 0) / 1000}


def _maps(run, model, pages=None):
    for path in sorted(Path(run).glob("*.map.json.gz")):
        m = mapjson.load(str(path))
        if pages is not None:
            pages[path.name] = render_html(m, title=path.name)
        yield {"name": path.name, "device": info.gpu_identity(m)["device"],
               "window": map_window(m, model["origin_ns"]) if model.get("axis_source") else None}


def _index_maps(run, model, pages=None):
    model["maps"] = sorted(_maps(run, model, pages),
                           key=lambda entry: entry["window"]["start"] if entry["window"] else float("inf"))
    devices = {row["gpu"] for row in model["lanes"] + model["counters"]}
    devices.update(m["device"] for m in model["maps"] if m["device"] is not None)
    model["devices"] = sorted(devices)
    model["gpus"] = len(devices)
    return model


def capture_model(run):
    return _index_maps(run, _timeline(run))


def write_capture(run, title="ctamap capture", out=None):
    """Rebuild both default artifacts from one snapshot. Explicit exports leave the source alone."""
    run = Path(run)
    model, page = _capture_page(run, title)
    target = Path(out) if out else run / "index.html"
    with TemporaryDirectory(dir=target.parent) as tmp:
        staging = Path(tmp)
        (staging / "index.html").write_text(page, encoding="utf-8")
        del page  # Release the larger HTML before encoding the JSON snapshot.
        if target.absolute() == (run / "index.html").absolute():
            with (staging / "capture.json").open("w") as f:
                f.write(json.dumps(model, separators=(",", ":")))
            (staging / "capture.json").replace(run / "capture.json")
        (staging / "index.html").replace(target)
    return target


def render_capture(run, title="ctamap capture", model=None):
    return _capture_page(run, title, model)[1]


def _capture_page(run, title, model=None):
    model = _timeline(run) if model is None else dict(model)
    pages = {}
    _index_maps(run, model, pages)
    embedded = dict(model, maps=[dict(entry, html=pages[entry["name"]]) for entry in model["maps"]])
    data = json.dumps(embedded, separators=(",", ":")).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    return model, _PAGE.replace("__TITLE__", html.escape(title)).replace("__DATA__", data, 1)


_PAGE = r'''<!DOCTYPE html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title><style>
:root{font:13px -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;color:#dfe6ee;background:#10141b;color-scheme:dark}
*{box-sizing:border-box}body{margin:0}header{padding:18px 24px;border-bottom:1px solid #303947;display:flex;align-items:center;gap:22px}
h1{font-size:19px;margin:0;letter-spacing:-.3px}header p{margin:5px 0 0;color:#9aa9ba}button,select,input{font:inherit;background:#1d2734;color:inherit;border:1px solid #3a495b;border-radius:5px;padding:6px 10px}
button{cursor:pointer}button:hover{background:#2b3c50}button:focus-visible,input:focus-visible,select:focus-visible{outline:2px solid #6cb7ff}input{width:260px}#status{margin-left:auto;border:1px solid #46576b;border-radius:20px;padding:5px 12px;text-transform:uppercase;font-size:11px;letter-spacing:.6px}
.toolbar button,#range{white-space:nowrap}.toolbar{padding:10px 24px;display:flex;gap:8px;align-items:center;border-bottom:1px solid #303947}.muted{color:#9aa9ba}.hint{margin-left:auto;font-size:12px}.section{margin:16px 24px;border:1px solid #303947;border-radius:8px;overflow:hidden;background:#141b24}.section h2{font-size:13px;margin:0;padding:11px 14px;background:#1b2532;display:flex;align-items:center;gap:14px}.section h2 span{font-size:12px;font-weight:400;color:#9aa9ba}#scroll{max-height:440px;overflow:auto}canvas{display:block;position:sticky;top:0;width:100%;touch-action:none}#detail{padding:12px 14px;min-height:61px;line-height:1.8;border-top:1px solid #303947;overflow-wrap:anywhere}#notice{padding:10px 24px;color:#e4b978;background:#2a251c;white-space:pre-wrap}#notice:empty{display:none}#map-frame{width:100%;height:750px;border:0;background:white}#map-picker{max-width:600px}#tip{position:fixed;display:none;pointer-events:none;background:#223246;border:1px solid #7389a3;padding:8px;border-radius:5px;max-width:500px;z-index:5;font-size:12px}#range{font-variant-numeric:tabular-nums;color:#b8cadb}a{color:#80bdff}
</style><header><div><h1>__TITLE__</h1><p>GPU activity → critical path → CTA and warp phases</p></div><div id="stats"></div><div id="status"></div></header>
<details id="worker" hidden style="padding:8px 24px"><summary>Host time (ms) · CLI and PM worker</summary><p class="muted"></p></details>
<div id="notice"></div><div class="toolbar"><select id="gpu" aria-label="Select GPU"><option value="all">All GPUs</option></select><input id="search" aria-label="Find kernel" placeholder="Find kernel by name…"><button id="reset">Fit capture</button><button id="zin" aria-label="Zoom in">＋</button><button id="zout" aria-label="Zoom out">−</button><span id="range"></span><label><input id="compact" type="checkbox" style="width:auto"> Active streams</label><span class="hint muted">Wheel: zoom · drag: pan</span></div>
<div class="section"><h2>Capture timeline <span>CUPTI activity · GPU / process / stream · time in µs · amber: no recorded kernel on this GPU</span></h2><div id="scroll"><div id="surface"><canvas id="timeline" aria-label="GPU stream timeline"></canvas></div></div><div id="detail" aria-live="polite">Select a kernel to see its exact interval, launch shape and correlation ID. Internal waits require a stamped map below.</div></div>
<div class="section"><h2>Step analysis <select id="map-picker" aria-label="Select step map"></select><button hidden id="focus-map">Locate on timeline</button><span>Step-relative time · CTA and warp phases</span></h2><iframe id="map-frame" title="Critical path and CTA warp detail" sandbox="allow-scripts allow-same-origin allow-downloads"></iframe><div id="empty" class="muted" style="padding:16px;display:none">No step map was built. Raw activity remains available above; no critical path is inferred without dependency evidence.</div></div><div id="tip"></div>
<script>
const D=__DATA__, canvas=document.querySelector('#timeline'), ctx=canvas.getContext('2d'), tip=document.querySelector('#tip');
const $=s=>document.querySelector(s), LEFT=190, ROW=34, TOP=35;
const allLanes=D.lanes,allCounters=D.counters;
let tracks=D.counters.flatMap(c=>c.labels.map((label,index)=>({c,label,index})));
let lo=0,hi=Math.max(D.span,1),query='',selected=null,down=null,hits=[];
const activity=D.axis_source==='activity'?`${D.lanes.length} stream${D.lanes.length===1?"":"s"} · ${D.kernels.toLocaleString()} launches`:'No Activity records';
$('#stats').textContent=`${D.gpus} GPU${D.gpus===1?'':'s'} · ${D.maps.length} map${D.maps.length===1?'':'s'} · ${activity}`;
$('#status').textContent=D.status;
if(D.axis_source==='pm'){
  $('#search').hidden=true;
  $('.section h2 span').textContent='PM time · µs from capture start';
  $('#detail').textContent='No kernel activity recorded. Device counters do not identify individual streams or launches.';
}
function workerLines(windowData,counters){
const stages=Object.entries(windowData.pm_worker_wall_ns||{}).filter(([,ns])=>Number.isFinite(ns));
const nativeCosts=counters.flatMap(c=>{
  const rows=[],ms=ns=>(ns/1e6).toFixed(3);
  const valid=(...values)=>values.every(v=>Number.isFinite(v)&&v>=0);
  const s=c.meta?.sampler_setup_ns,d=c.meta?.native_decode;
  if(Number.isInteger(c.meta?.acquisition_index)&&c.meta.acquisition_index>1)
    rows.push(`GPU ${c.gpu} · reused session · window ${c.meta.acquisition_index} · initial setup recorded in window 1`);
  if(s&&valid(s.library,s.selection,s.open))
    rows.push(`GPU ${c.gpu} · sampler setup · library ${ms(s.library)} ms · metric selection ${ms(s.selection)} ms · session open ${ms(s.open)} ms`);
  if(d&&valid(d.reset_ns,d.decode_ns,d.evaluate_ns,d.chunks,d.raw_samples))
    rows.push(`GPU ${c.gpu} · ${d.raw_samples.toLocaleString()} raw samples · ${d.chunks} chunk${d.chunks===1?'':'s'} · image reset ${ms(d.reset_ns)} ms · CUPTI decode ${ms(d.decode_ns)} ms · metric evaluation ${ms(d.evaluate_ns)} ms`);
  return rows;
});
if(stages.length||nativeCosts.length){
  const lines=stages.length?[stages.map(([k,ns])=>k.replaceAll('_',' ')+' '+(ns/1e6).toFixed(3)).join(' · ')]:[];
  const cost=windowData.pm_worker_cost_ns;
  if(cost)lines.unshift(`Worker before sampling ${(cost.before_sampling/1e6).toFixed(3)} ms · after ${(cost.after_sampling/1e6).toFixed(3)} ms (excludes trigger wait and sampling)`);
  if(D.pm_worker_marker==="pm-saved")lines.unshift("Intermediate window · session cleanup is recorded in the final window.");
  if(nativeCosts.length)lines.push(stages.length?'Sampler costs by device (already included in worker time):':'Sampler costs by device:',...nativeCosts);
  return lines;
}
return [];
}
const workerRows=D.pm_worker_windows?.length?D.pm_worker_windows.flatMap((w,i)=>{
 const costs=workerLines(w,allCounters.map(c=>({gpu:c.gpu,meta:c.meta?.windows?.[i]})));
 return [`Window ${i+1} · pm-${i}`,...(costs.length?costs:['No timing recorded'])];
}):workerLines(D,allCounters);
const parentStages=Object.entries(D.parent_wall_ns||{}).filter(([,ns])=>Number.isFinite(ns)&&ns>=0);
if(Number.isFinite(D.pm_start_to_arm_ns)&&D.pm_start_to_arm_ns>=0)
  workerRows.unshift(`PM start to Activity arm request ${(D.pm_start_to_arm_ns/1e6).toFixed(3)} ms (within sampling window)`);
if(Number.isFinite(D.pm_worker_startup_ns)&&D.pm_worker_startup_ns>=0)
  workerRows.unshift(`PM process launch to setup ${(D.pm_worker_startup_ns/1e6).toFixed(3)} ms (before CUDA setup)`);
if(parentStages.length){
  const stages=parentStages.map(([k,ns])=>k.replaceAll('_',' ')+' '+(ns/1e6).toFixed(3)).join(' · ');
  if(workerRows.length)workerRows.unshift('PM worker runs concurrently. Do not add its durations to the CLI stages.');
  const total=parentStages.reduce((sum,[,ns])=>sum+ns,0);
  const scope=parentStages.some(([k])=>k==='capture_export')?'includes capture export':'excludes capture export';
  workerRows.unshift(`CLI stages ${(total/1e6).toFixed(3)} ms (includes target runtime; ${scope}): `+stages);
}
if(workerRows.length){
  $('#worker').hidden=false;
  $('#worker p').innerText=[...workerRows,'Host durations, not added GPU step time.'].join('\n');
}
const warnings=new Map();
for(const message of D.errors){const match=/^GPU (\d+): (.*)$/.exec(message);const key=match?match[2]:message;if(!warnings.has(key))warnings.set(key,[]);if(match)warnings.get(key).push(match[1]);}
$('#notice').textContent=(D.status!=='complete'?`Capture status: ${D.status}. Treat this as partial or unverified evidence.\n`:'')+Array.from(warnings,([message,gpus])=>(gpus.length?`GPU ${gpus.join(', ')}: `:'')+message).join('\n');
for(const gpu of D.devices){const option=document.createElement('option');option.value=gpu;option.textContent=`GPU ${gpu}`;$('#gpu').append(option);}
function selectGpu(){const gpu=$('#gpu').value;D.lanes=allLanes.filter(l=>gpu==='all'||String(l.gpu)===gpu);tracks=allCounters.filter(c=>gpu==='all'||String(c.gpu)===gpu).flatMap(c=>c.labels.map((label,index)=>({c,label,index})));selected=null;$('#detail').textContent='';$('#scroll').scrollTop=0;Array.from($('#map-picker').options).forEach((o,i)=>{o.disabled=gpu!=='all'&&String(D.maps[i].device)!==gpu;});
}
$('#gpu').onchange=()=>{selectGpu();const gpu=$('#gpu').value;
if(gpu!=='all'){const index=D.maps.findIndex(m=>String(m.device)===gpu);if(index>=0){$('#map-picker').value=index;showMap();}else hideMap();}draw();};
for(const c of allCounters){
 if(c.samples.every((r,i,a)=>!i||r[0]>=a[i-1][1]))c.ends=c.samples.map(r=>r[1]);
}
for(const lane of D.lanes){let end=-Infinity;lane.ends=lane.rows.map(r=>end=Math.max(end,r[1]));}
const gapsByGpu=new Map(Object.entries(D.kernel_gaps_us||{}).map(([gpu,rows])=>[Number(gpu),{rows,ends:rows.map(r=>r[1])}]));
function gapText(h){return `GPU ${h.gpu} · no recorded kernel across captured streams · ${h.row[0].toFixed(3)}–${h.row[1].toFixed(3)} µs · ${(h.row[1]-h.row[0]).toFixed(3)} µs`;}
function firstAfter(xs,v){let a=0,b=xs.length;while(a<b){let m=(a+b)>>1;if(xs[m]<=v)a=m+1;else b=m;}return a;}
function color(r){return D.symbols[r[2]].color;}
function fit(){$('#compact').checked=false;lo=0;hi=Math.max(D.span,1);draw();}
function change(a,b){const full=Math.max(D.span,1),width=Math.min(full,Math.max(.05,b-a));lo=Math.max(0,Math.min(full-width,a));hi=lo+width;draw();}
function zoom(f,anchor=(lo+hi)/2){change(anchor+(lo-anchor)*f,anchor+(hi-anchor)*f);}
const viewport=$('#scroll'),surface=$('#surface');
const compact=$('#compact');
compact.onchange=()=>{viewport.scrollTop=0;draw();};
function laneHeight(l){
 if(compact.checked){
  const j=firstAfter(l.ends,lo);
  if(j===l.rows.length||l.rows[j][0]>=hi)return 0;
 }
 return ROW+24*((l.depth||1)-1);
}
function draw(){
 const total=TOP+D.lanes.reduce((h,l)=>h+laneHeight(l),0)+54*tracks.length+8;
 surface.style.height=total+'px';
 const W=viewport.clientWidth,H=viewport.clientHeight,dpr=devicePixelRatio||1;
 canvas.style.height=H+'px';canvas.width=W*dpr;canvas.height=H*dpr;
 ctx.scale(dpr,dpr);ctx.fillStyle='#141b24';ctx.fillRect(0,0,W,H);const width=W-LEFT-20,scale=width/(hi-lo),x=t=>LEFT+(t-lo)*scale;hits=[];ctx.font='11px ui-monospace,monospace';
 for(let t=0;t<=8;t++){let at=lo+(hi-lo)*t/8,px=x(at);ctx.strokeStyle='#293443';ctx.beginPath();ctx.moveTo(px,TOP);ctx.lineTo(px,H);ctx.stroke();ctx.fillStyle='#9aa9ba';ctx.fillText(at.toFixed(hi-lo<10?2:1),Math.min(px,W-65),20);}
 ctx.save();ctx.beginPath();ctx.rect(0,TOP,W,H-TOP);ctx.clip();
 let bottom=TOP-viewport.scrollTop;
 D.lanes.forEach((lane,i)=>{const y=bottom,height=laneHeight(lane);bottom+=height;if(!height||bottom<=TOP||y>=H)return;ctx.fillStyle=i%2?'#17212c':'#141b24';ctx.fillRect(0,y,LEFT,height);ctx.fillStyle='#dde7f3';ctx.fillText(`GPU ${lane.gpu}  stream ${lane.stream}`,12,y+13);ctx.fillStyle='#8394a8';ctx.fillText(`process ${lane.pid}`,12,y+27);ctx.save();ctx.beginPath();ctx.rect(LEFT,y,width,height);ctx.clip();
 const gaps=gapsByGpu.get(lane.gpu);
 if(gaps)for(let j=firstAfter(gaps.ends,lo);j<gaps.rows.length;j++){
  const row=gaps.rows[j];if(row[0]>=hi)break;
  const a=Math.max(LEFT,x(row[0])),b=Math.min(LEFT+width,x(row[1]));
  if(b-a<2)continue;
  ctx.fillStyle='#f6b55428';ctx.fillRect(a,y,b-a,height);
  hits.push({x:a,e:b,y,height,row,gpu:lane.gpu,gap:true});
 }
 for(let j=firstAfter(lane.ends,lo);j<lane.rows.length;j++){const r=lane.rows[j],ry=y+24*(lane.levels?.[j]||0);if(r[0]>hi)break;let sx=x(r[0]),ex=x(r[1]),match=!query||D.symbols[r[2]].name.toLowerCase().includes(query);ctx.globalAlpha=match?1:.14;ctx.fillStyle=color(r);ctx.fillRect(sx,ry+5,Math.max(1,ex-sx),22);if(selected&&selected.lane===i&&selected.row===r){ctx.strokeStyle='#fff';ctx.lineWidth=2;ctx.strokeRect(sx,ry+4,Math.max(2,ex-sx),24);}if(ex-sx>65){ctx.fillStyle='#07111e';ctx.save();ctx.beginPath();ctx.rect(sx+3,ry+5,ex-sx-6,22);ctx.clip();ctx.fillText(D.symbols[r[2]].short,sx+4,ry+20);ctx.restore();}if(match)hits.push({x:sx,e:Math.max(sx+2,ex),y:ry+4,height:24,lane:i,row:r});}ctx.restore();ctx.globalAlpha=1;});
 tracks.forEach(({c,label,index},i)=>{const y=bottom+54*i;if(y+54<=TOP||y>=H)return;
 ctx.fillStyle='#141b24';ctx.fillRect(0,y,LEFT,54);ctx.fillStyle='#dde7f3';ctx.fillText(`GPU ${c.gpu} ${label}`,12,y+15);
 ctx.fillStyle='#9aa9ba';ctx.fillText(`0–100% · ${(c.interval_ns||0)/1000} µs/sample`,12,y+31);
 const missing=c.evidence.kernel_unmeasured_us?.[label];
 if(missing!=null)ctx.fillText(`PM missing in kernels: ${missing.toFixed(3)} µs`,12,y+46,LEFT-18);
 else if(!c.evidence.recorded_launches)ctx.fillText("No kernel records",12,y+46);
 ctx.save();ctx.beginPath();ctx.rect(LEFT,y,width,50);ctx.clip();
 for(const r of c.evidence.unmeasured_us?.[label]||[]){
  const a=x(Math.max(lo,r[0])),b=x(Math.min(hi,r[1]));if(b<=a)continue;
  ctx.save();ctx.beginPath();ctx.rect(a,y,b-a,50);ctx.clip();ctx.strokeStyle='#566579';ctx.beginPath();
  for(let u=a-50;u<b;u+=7){ctx.moveTo(u,y+50);ctx.lineTo(u+50,y);}ctx.stroke();ctx.restore();
  hits.push({x:a,e:b,y,height:50,row:r,counter:{gpu:c.gpu,label,value:null,evidence:c.evidence}});
 }
 ctx.fillStyle=label.startsWith('dram')?'#56b9e9':'#d89eea';
 for(let j=c.ends?firstAfter(c.ends,lo):0;j<c.samples.length;j++){
 const r=c.samples[j];if(c.ends&&r[0]>=hi)break;if(r[1]<=lo||r[0]>=hi)continue;const value=r[index+2];if(value==null||!Number.isFinite(value))continue;
 const height=Math.max(0,Math.min(100,value))*.4;ctx.fillRect(x(r[0]),y+46-height,Math.max(.5,x(r[1])-x(r[0])),height);
 hits.push({x:Math.max(LEFT,x(r[0])),e:Math.min(LEFT+width,x(r[1])),y,height:50,row:r,counter:{gpu:c.gpu,label,value,evidence:c.evidence}});}
 ctx.restore();});
 ctx.restore();
 $('#range').textContent=`${lo.toFixed(1)}–${hi.toFixed(1)} µs`;
}
function at(e){const b=canvas.getBoundingClientRect(),x=e.clientX-b.left,y=e.clientY-b.top;if(y<TOP||x<LEFT)return;return hits.findLast(h=>x>=h.x&&x<h.e&&y>=h.y&&y<h.y+(h.height||ROW));}
function counterText(h){
 const {gpu,label,value,evidence}=h.counter;
 const time=`${h.row[0].toFixed(3)}–${h.row[1].toFixed(3)} µs`;
 if(value==null)return `GPU ${gpu} · ${label}: unmeasured · ${time}`;
 return `GPU ${gpu} · ${label}: ${value.toFixed(2)}% · sample ${time} · ${evidence.scope_note}`+((evidence.warnings||[]).length?' · '+evidence.warnings.join(' '):'');}
function pmNote(l,r){
 const c=allCounters.find(c=>c.gpu===l.gpu);
 if(!c)return '';
 const missing=c.evidence.no_full_sample_rows?.[l.pid+':'+l.stream];
 return missing?.includes(l.rows.indexOf(r))?' · No full PM sample inside this launch (device-wide counters)':'';
}
function inspect(h){if(!h)return;if(h.gap){selected=null;$('#detail').textContent=gapText(h);hideMap();$('#empty').textContent='No recorded kernel in this interval. Other GPU activity may be present.';draw();return;}if(h.counter){$('#detail').textContent=counterText(h);return;}selected=h;const r=h.row,l=D.lanes[h.lane],s=D.symbols[r[2]];$('#detail').textContent=`${s.name}\nGPU ${l.gpu} · process ${l.pid} · stream ${l.stream} · ${r[0].toFixed(3)}–${r[1].toFixed(3)} µs · duration ${(r[1]-r[0]).toFixed(3)} µs · grid ${r[5].join('×')} · block ${r[6].join('×')} · correlation ${r[3]} · graph node ${r[4]}${pmNote(l,r)}`;matchMap(l,r);draw();}
canvas.addEventListener('wheel',e=>{const b=canvas.getBoundingClientRect();if(e.clientX-b.left<LEFT)return;e.preventDefault();const fraction=Math.max(0,Math.min(1,(e.clientX-b.left-LEFT)/(b.width-LEFT-20)));zoom(Math.exp(e.deltaY*.002),lo+(hi-lo)*fraction);},{passive:false});
canvas.addEventListener('pointerdown',e=>{down={x:e.clientX,lo,hi,moved:false};canvas.setPointerCapture(e.pointerId);});
canvas.addEventListener('pointermove',e=>{if(down){const dx=e.clientX-down.x;down.moved=down.moved||Math.abs(dx)>3;let delta=dx*(down.hi-down.lo)/(canvas.clientWidth-LEFT-20);change(down.lo-delta,down.hi-delta);tip.style.display='none';return;}const h=at(e);if(!h){tip.style.display='none';return;}tip.textContent=h.gap?gapText(h):h.counter?counterText(h):`${D.symbols[h.row[2]].short} · ${(h.row[1]-h.row[0]).toFixed(3)} µs`;tip.style.display='block';tip.style.left=Math.min(e.clientX+12,innerWidth-510)+'px';tip.style.top=Math.min(e.clientY+15,innerHeight-50)+'px';});
canvas.addEventListener('pointerup',e=>{if(down&&!down.moved)inspect(at(e));down=null;});canvas.addEventListener('pointerleave',()=>tip.style.display='none');
canvas.addEventListener('dblclick',e=>{const h=at(e);if(h){inspect(h);let pad=Math.max(.1,(h.row[1]-h.row[0])*.4);change(h.row[0]-pad,h.row[1]+pad);}});
$('#search').addEventListener('input',e=>{query=e.target.value.toLowerCase();draw();});$('#search').addEventListener('keydown',e=>{if(e.key==='Enter'){for(let i=0;i<D.lanes.length;i++){const r=D.lanes[i].rows.find(r=>D.symbols[r[2]].name.toLowerCase().includes(query));if(r){compact.checked=false;draw();const lane=D.lanes[i],level=lane.levels?.[lane.rows.indexOf(r)]||0;
 viewport.scrollTop=D.lanes.slice(0,i).reduce((h,l)=>h+laneHeight(l),0)+24*level;
 inspect({lane:i,row:r});const pad=Math.max(1,(r[1]-r[0])*2);change(r[0]-pad,r[1]+pad);break;}}}});
$('#reset').onclick=fit;$('#zin').onclick=()=>zoom(.5);$('#zout').onclick=()=>zoom(2);
D.maps.forEach((m,i)=>{const o=document.createElement('option');o.value=i;
 const w=m.window;
 o.textContent=w?.pm_window_index==null?m.name:`Window ${w.pm_window_index+1} · GPU ${w.gpu}${w.stream==null?'':' / stream '+w.stream} · ${w.target||m.name} · ${w.start.toFixed(3)} µs`;
 o.title=m.name;$('#map-picker').append(o);});
function matchMap(l,r){const candidates=D.maps.map((m,i)=>({m,i})).filter(({m})=>{const w=m.window;if(!w||w.gpu!==l.gpu||w.pid!==l.pid||!w.correlations.includes(r[3]))return false;if(w.target&&w.target!==D.symbols[r[2]].name)return false;
 if(w.launch_start!=null)return w.stream===l.stream&&w.graph_node===r[4]&&w.launch_start===r[0]&&w.launch_end===r[1];
 const e=w.error_us+.001;return (r[0]>=w.start-e&&r[1]<=w.end+e)||(w.start>=r[0]-e&&w.end<=r[1]+e);}).sort((a,b)=>Number(!!b.m.window.target)-Number(!!a.m.window.target)||(a.m.window.end-a.m.window.start)-(b.m.window.end-b.m.window.start));
 if(candidates.length){$('#map-picker').value=candidates[0].i;showMap();}else hideMap();}
function hideMap(){$('#focus-map').hidden=true;$('#map-frame').hidden=true;$('#map-picker').selectedIndex=-1;$('#empty').textContent='No step map has verified GPU, process, correlation and interval identity for this invocation. This capture stores selected steps; another replay must not be used as its phase detail.';$('#empty').style.display='block';}
function showMap(){const m=D.maps[$('#map-picker').selectedIndex];if(m){
 const w=m.window;
 $('#focus-map').hidden=!(w&&w.start>=0&&w.end>w.start&&w.end<=D.span+.001);
 $('#map-frame').hidden=false;$('#empty').style.display='none';$('#map-frame').srcdoc=m.html;}}
$('#focus-map').onclick=()=>{
 const w=D.maps[$('#map-picker').selectedIndex]?.window;
 if(!w)return;
 $('#gpu').value=String(w.gpu);
 if(!$('#gpu').value)$('#gpu').value='all';
 selectGpu();
 compact.checked=true;
 const pad=Math.max(.1,w.error_us,(w.end-w.start)*.2);
 change(w.start-pad,w.end+pad);
 const lane=D.lanes.findIndex(l=>laneHeight(l)&&l.gpu===w.gpu&&l.pid===w.pid&&(w.stream==null||l.stream===w.stream));
 const track=tracks.findIndex(t=>t.c.gpu===w.gpu);
 viewport.scrollTop=lane>=0?D.lanes.slice(0,lane).reduce((h,l)=>h+laneHeight(l),0):
   D.lanes.reduce((h,l)=>h+laneHeight(l),0)+54*Math.max(0,track);
 $('#detail').textContent=`GPU ${w.gpu} · map ${w.start.toFixed(3)}–${w.end.toFixed(3)} µs`+
   (w.error_us?` · stamp clock bound ±${w.error_us.toFixed(3)} µs`:'')+
   (w.correlations.length?'':' · no launch correlation');
 viewport.scrollIntoView({block:'nearest'});
};
$('#map-picker').onchange=showMap;if(D.maps.length)showMap();else{$('#map-picker').hidden=true;$('#map-frame').hidden=true;$('#empty').style.display='block';}
let pending=false;
viewport.addEventListener('scroll',()=>{tip.style.display='none';if(!pending){pending=true;requestAnimationFrame(()=>{pending=false;draw();});}});
new ResizeObserver(draw).observe(viewport);draw();
</script></html>'''

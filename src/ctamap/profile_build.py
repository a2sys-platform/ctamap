"""Maps from a `ctamap profile` run directory (`ctamap profile` calls it after the command; also
`python -m ctamap.profile_build <run dir> [--key KEY]`).

Level 0 (every engine): the CUPTI kernel records of each GPU (kernels-<pid>.json) are split into steps: the
kernels one CUDA graph replay launched (they share the replay's correlation id), else runs of kernels separated by
an idle gap of at least --gap-us. Of the steps with the most common kernel count, the one of median length becomes
a map: one node per kernel, in issue order, with its CUPTI interval (ctamap fills unstamped launches from CUPTI);
its edges are the CUDA graph's own (graphs-<pid>.json: branches on several streams walk as they ran), or an
observed single-stream issue order. Missing graph or multi-stream dependencies are refused.
Levels 1-3: every `*.raw.json` in the run directory (ctamap Session.save_raw of the engine's own stamped step, with
`<name>.edges.json` beside it for a multi-launch step) is built as ctamap's `build --raw` does; every
engine stamp dump (`<tag>_rank<r>_<key>.layout.json` + `.npz`/`.npy`, `<key>.graph.json`) as `build --engine-dump`
does: all its ranks together (clocks aligned, comm waits split).

For each map: <key>.map.json.gz, <key>.summary.json, <key>.summary.txt, <key>.html, <key>.perfetto.json. Also window.txt: per GPU the
window's kernels by kind (time, count, share of the window) and its step lengths. Exit 0 when a map was built.
"""
import argparse
import collections
import json
from pathlib import Path
import re
import statistics
import subprocess
import sys

from ctamap import mapjson
from ctamap.build import build_map, strip_private
from ctamap.cli import build_engine_dump
from ctamap.graph import Graph, from_cuda_graphs
from ctamap.mapjson import build_map as map_document
from ctamap.record import Layout, Slot, fill_unstamped, parse, rebase
from ctamap.walk import walk

FIELDS = ("name", "start", "end", "correlation", "stream", "device", "graph_node", "grid", "block")


def _itanium(name):
    """The last two components of a mangled nested name (_ZN10flashinfer4norm15QKRMSNormKernel... ->
    norm.QKRMSNormKernel), else None."""
    m = re.match(r"_ZN[KVr]*", name)
    if not m:
        return None
    parts, i = [], m.end()
    while True:
        n = re.match(r"\d+", name[i:])
        if not n:
            break
        size, i = int(n.group(0)), i + len(n.group(0))
        parts.append(name[i:i + size])
        i += size
    parts = [x for x in parts if x and not x.startswith("_GLOBAL__N")]
    return ".".join(parts[-2:]) if parts else None


def short(name):
    """A readable kernel kind from a (possibly mangled or templated) symbol."""
    mangled = _itanium(name)
    if mangled:
        return re.sub(r"[^A-Za-z0-9_.+-]", "_", mangled)[:60]
    s = re.sub(r"^void\s+", "", name)
    s = s.split("(", 1)[0]
    depth, cut = 0, []
    for ch in s:
        depth += ch == "<"
        if depth == 0:
            cut.append(ch)
        depth -= ch == ">"
    s = "".join(cut).split("::")[-1].strip() or name[:40]
    return re.sub(r"[^A-Za-z0-9_.+-]", "_", s)[:60]


def records(run):
    per_dev = collections.defaultdict(list)
    for path in sorted(run.glob("kernels-*.json")):
        doc = json.loads(path.read_text())
        for row in doc["records"]:
            r = dict(zip(FIELDS, row))
            r["pid"] = doc["pid"]
            per_dev[r["device"]].append(r)
    for rows in per_dev.values():
        rows.sort(key=lambda r: (r["start"], r["end"]))
    return per_dev


def replay_durations(rows, nodes, repeats):
    """Selected Activity rows for one trial; full graph node ID -> unique map name.

    Return per-node ns lists for paired_steps. Independent branches can change
    start order; a missing launch cannot be replaced by one from another replay.
    """
    from .cupti import durations

    if (not nodes or type(repeats) is not int or repeats < 1 or len(set(nodes.values())) != len(nodes)
            or any(not isinstance(n, str) or not n.strip() for n in nodes.values())):
        raise ValueError("require distinct node names and a positive replay count")
    rows = sorted(rows, key=lambda r: r["start"])
    if len(rows) != repeats * len(nodes) or len({(r["pid"], r["device"]) for r in rows}) != 1:
        raise ValueError("expected complete replays from one process and device")
    if any(not r["correlation"] or not r["graph_node"] or r["end"] <= r["start"] for r in rows):
        raise ValueError("missing graph identity or invalid launch interval")
    _, groups = steps_of(rows, 0)
    if len(groups) != repeats:
        raise ValueError("unexpected number of graph replays")
    signatures = {}
    steps = []
    for group in groups:
        if len(group) != len(nodes) or {r["graph_node"] for r in group} != nodes.keys():
            raise ValueError("missing, duplicate or unexpected graph node in replay")
        # A graph update can change the workload without changing its node ID.
        for r in group:
            signature = (r.get("name"), r.get("grid"), r.get("block"))
            if signatures.setdefault(r["graph_node"], signature) != signature:
                raise ValueError("kernel name or launch dimensions changed across replays")
        steps.append({nodes[r["graph_node"]]: (r["start"], r["end"]) for r in group})
    return durations(steps)


def steps_of(rows, gap_ns):
    by_corr = collections.defaultdict(list)
    for r in rows:
        by_corr[(r["pid"], r["correlation"])].append(r)
    graphs = [g for g in by_corr.values() if g[0]["correlation"] and all(r["graph_node"] for r in g)]
    if graphs and (len(graphs) >= 3 or sum(map(len, graphs)) == len(rows)):
        return "cuda-graph replay", sorted(graphs, key=lambda g: g[0]["start"])
    # Stream and correlation IDs are process-local. An idle-gap step must not
    # turn overlapping work from unrelated processes into a serial dependency.
    by_pid = collections.defaultdict(list)
    for row in rows:
        by_pid[row['pid']].append(row)
    runs = []
    for process_rows in by_pid.values():
        cur, last_end = [], 0
        for row in sorted(process_rows, key=lambda r: (r['start'], r['end'])):
            if cur and row['start'] - last_end >= gap_ns:
                runs.append(cur)
                cur = []
            last_end = max(last_end, row['end'])
            cur.append(row)
        if cur:
            runs.append(cur)
    return f"per-process idle gap >= {gap_ns / 1000:g} us", sorted(runs, key=lambda g: g[0]['start'])



def pick(steps):
    """Of the steps with the most common kernel count, the one of median length."""
    count = collections.Counter(len(s) for s in steps).most_common(1)[0][0]
    same = sorted((s for s in steps if len(s) == count), key=span_ns)
    return same[len(same) // 2], count, len(same)


def span_ns(rows):
    return max(r['end'] for r in rows) - min(r['start'] for r in rows) if rows else 0


def graph_edges(run):
    """pid -> the CUDA graphs that process instantiated (graphs-<pid>.json from ctamap_hook.py)."""
    out = {}
    for path in sorted(run.glob("graphs-*.json")):
        doc = json.loads(path.read_text())
        out[doc["pid"]] = doc.get("graphs", [])
    return out


def level0_map(step, key, meta, graphs=()):
    if len({r.get("pid") for r in step}) > 1:
        raise ValueError("a step spans multiple processes without inter-process dependency evidence")
    names = [f"{i:03d}.{short(r['name'])}" for i, r in enumerate(step)]
    layout = Layout(tuple(Slot(n, kind=short(r["name"]), grid=tuple(r["grid"]) if any(r["grid"]) else (1, 1, 1),
                               stamped=False) for n, r in zip(names, step)))
    st = parse([], layout)
    st.origin_ns = int(step[0]["start"])
    fill_unstamped(st, {i: (r["start"], r["end"]) for i, r in enumerate(step)}, 0)
    rebase(st)
    graph = (from_cuda_graphs(layout.names, [r["graph_node"] for r in step], graphs)
             if graphs else None)
    streams = len({r["stream"] for r in step})
    if graph is not None:
        meta = dict(meta, edges=f"CUDA graph ({len(graph.to_json())} edges, {streams} stream(s))")
    else:
        if any(r['graph_node'] for r in step):
            raise ValueError("CUDA graph replay has missing or ambiguous graph dependencies; "
                             "its activity stream IDs do not prove serial execution")
        if streams > 1:
            raise ValueError("cannot infer a critical path across multiple CUDA streams without graph edges; "
                             "raw activity is retained in the run directory; capture graph dependencies first")
        graph = Graph.chain(layout.names)
        meta = dict(meta, edges="single-stream issue order")
    path = walk(graph, st.ctas)
    doc = map_document(graph, st, path, kinds=[short(r["name"]) for r in step], meta=dict(meta, key=key),
                        extra={"cupti": {"level": 0, "source": "ctamap profile activity", "matched": len(step)}})
    for node, row in zip(doc["nodes"], step):
        node.update(device=row["device"], stream=row["stream"], correlation=row["correlation"])
    return doc


def window_table(dev, rows, how, steps):
    span = span_ns(rows) / 1e3
    busy = collections.defaultdict(lambda: [0.0, 0])
    for r in rows:
        k = busy[short(r["name"])]
        k[0] += (r["end"] - r["start"]) / 1e3
        k[1] += 1
    lines = [f"GPU {dev}: {len(rows)} kernels over {span:.1f} us (window), steps by {how}: {len(steps)}"]
    if steps:
        lens = sorted(span_ns(s) / 1e3 for s in steps)
        lines.append(f"  step length us: p50 {statistics.median(lens):.1f}, min {lens[0]:.1f}, max {lens[-1]:.1f}; "
                     f"kernels per step: {collections.Counter(len(s) for s in steps).most_common(3)}")
    lines.append(f"  {'kind':60s} {'us':>10s} {'count':>7s} {'% window':>8s}")
    for kind, (us, n) in sorted(busy.items(), key=lambda kv: -kv[1][0])[:30]:
        lines.append(f"  {kind:60s} {us:10.1f} {n:7d} {100 * us / span if span else 0:8.1f}")
    return lines


def outputs(run, key, doc):
    target = run / f"{key}.map.json.gz"
    mapjson.save(doc, str(target))
    ctamap = [sys.executable, "-m", "ctamap.cli"]
    from .summary import render_text, summarize

    report = summarize(doc)
    text = render_text(report)
    (run / f"{key}.summary.json").write_text(json.dumps(report, indent=2) + "\n")
    (run / f"{key}.summary.txt").write_text(text + "\n")
    subprocess.run([*ctamap, "view", str(target), "-o", str(run / f"{key}.html")], check=True, capture_output=True)
    subprocess.run([*ctamap, "export", str(target), "--perfetto", str(run / f"{key}.perfetto.json")], check=True,
                   capture_output=True)
    print(f"== {key}: {target.name}\n{text}")


def attach_sampled_counters(run, doc, probes, activity):
    """Put same-capture PM samples on a stamp map using enclosing probe intervals, never correlation."""
    from .clocks import bound_stamp_offset

    device, pid = int(probes["device"]), int(probes["pid"])
    rows = sorted((r for r in activity.get(device, [])
                   if r["pid"] == pid and r["name"] == probes["kernel"]), key=lambda r: r["start"])
    stamps = probes["stamps"]
    if (doc.get("meta") or {}).get("device", device) != device:
        raise ValueError("stamp map and clock probes name different devices")
    intervals = [(r["start"], r["end"]) for r in rows]
    bracketed = "intervals" in probes
    if bracketed:
        if rows:
            raise ValueError("ambiguous clock probes: both embedded and external activity")
        intervals = probes["intervals"]
        split = probes["split"]
        start = int(doc["_origin_ns"])
        stop = start + round(doc["span_us"] * 1000)
        if (not 0 < split < len(stamps) or not stamps[split-1] <= start <= stop <= stamps[split]
                or any(a >= b for a, b in zip(stamps, stamps[1:]))
                or any(a[1] > b[0] for a, b in zip(intervals, intervals[1:]))):
            raise ValueError("clock probes do not bracket this stamp map in order")
    if not stamps or len(intervals) != len(stamps):
        raise ValueError(f"clock probes: {len(intervals)} activity records for {len(stamps)} stamps")
    fit = bound_stamp_offset([(stamp, a, b) for stamp, (a, b) in zip(stamps, intervals)])
    if bracketed:
        fit["bracket_split"] = split
    if not fit["consistent"]:
        raise ValueError("clock probes have no consistent offset; refusing counter overlay")
    origin = int(doc["_origin_ns"]) + fit["offset_ns"]
    doc["capture_axis"] = {"origin_ns": origin, "device": device, "pid": pid, "stamp_clock": fit}
    target = (doc.get("meta") or {}).get("target")
    if target and not bracketed:
        error = fit["error_bound_ns"]
        end = origin + round(doc["span_us"] * 1000)
        matches = [r for r in activity.get(device, [])
                   if r["pid"] == pid and r["name"] == target
                   and r["start"] <= origin + error and r["end"] >= end - error]
        if len(matches) == 1:
            doc["capture_axis"]["correlations"] = [matches[0]["correlation"]]
            doc["capture_axis"]["target"] = target
            doc["capture_axis"]["invocation"] = {k: matches[0][k] for k in
                ("start", "end", "stream", "graph_node") if k in matches[0]}
        else:
            doc["capture_axis"]["invocation_warning"] = (
                f"{len(matches)} matching target invocations; automatic drill-down disabled")
    attach_pm_window(run, doc, device, origin, {
        "method": "enclosing same-capture stamp probes", "verified": False, "stamp_clock": fit,
        "note": "Stamp bound does not certify PM sampling latency."})


def attach_pm_window(run, doc, device, origin, alignment=None):
    """Shared PM attachment for an activity map or a calibrated stamp map."""
    from .counters import load_capture
    path = run / f"counters-device-{device}.json"
    if not path.exists():
        return
    if doc.get("counters"):
        raise ValueError("raw map already has counters; refusing to replace their provenance")
    timeline = load_capture(path, device)
    strips = timeline.strips(origin, doc["span_us"] * 1000)
    if not strips["samples"]:
        raise ValueError("PM samples do not overlap the selected map")
    if alignment is not None:
        strips["meta"]["alignment"] = {**alignment, "pm_clock": timeline.meta.get("alignment")}
    doc["counters"] = strips


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--key", default="step")
    ap.add_argument("--gap-us", type=float, default=20.0)
    a = ap.parse_args(argv[1:])
    run = Path(a.run)
    built, failed, table = 0, 0, []
    errors = []
    edges_by_pid = graph_edges(run)
    activity = records(run)
    for dev, rows in sorted(activity.items()):
        how, steps = steps_of(rows, a.gap_us * 1000)
        table += window_table(dev, rows, how, steps)
        if not steps:
            continue
        step, count, same = pick(steps)
        key = f"{a.key}.gpu{dev}"
        meta = {"level": 0, "device": dev, "steps_in_window": len(steps), "steps_like_this": same,
                "kernels": count, "split": how, "edges": "chain in issue order"}
        try:
            doc = level0_map(step, key, meta, edges_by_pid.get(step[0]["pid"], []))
        except ValueError as exc:
            # An unresolved Level 0 path must not suppress independent stamped maps or other GPUs.
            failed += 1
            errors.append(f"GPU {dev}: {exc}")
            continue
        origin = min(r["start"] for r in step)
        doc["capture_axis"] = {"origin_ns": origin, "device": dev, "pid": step[0]["pid"],
                               "clock": "CUPTI activity timestamps",
                               "correlations": sorted({r["correlation"] for r in step})}
        attach_pm_window(run, doc, dev, origin)
        outputs(run, key, doc)
        built += 1
    for raw in sorted(run.glob("*.raw.json")):
        d = json.loads(raw.read_text())
        layout = Layout.from_json(d["layout"])
        edges = raw.with_name(raw.name.replace(".raw.json", ".edges.json"))
        graph = None
        if edges.is_file():
            e = json.loads(edges.read_text())
            graph = Graph.from_json(layout.names, e.get("edges", e) if isinstance(e, dict) else e)
        doc = build_map(layout, d["words"], graph, meta=d.get("meta", {}), cupti=d.get("cupti"),
                                      perturbation=d.get("perturbation"), comm=d.get("comm", ()),
                                       counters=d.get("counters"))
        if d.get("clock_probes"):
            attach_sampled_counters(run, doc, d["clock_probes"], activity)
        doc = strip_private(doc)
        outputs(run, raw.name[: -len(".raw.json")], doc)
        built += 1
    dumps = sorted({(m.group(1), m.group(2)) for p in run.glob("*_rank*_*.layout.json")
                    for m in [re.match(r"(.+?)_rank\d+_(.+)\.layout\.json$", p.name)] if m})
    for tag, key in dumps:
        try:
            res = build_engine_dump(str(run), key, str(run), tag)
        except (SystemExit, Exception) as exc:  # noqa: BLE001 - the other maps still build
            print(f"== engine dump {key}: {type(exc).__name__}: {exc}")
            failed += 1
            continue
        for r, x in sorted(res["ranks"].items()):
            outputs(run, f"{key}_rank{r}", mapjson.load(x["map"]))
            built += 1
    table.extend(errors)
    (run / "window.txt").write_text("\n".join(table) + "\n")
    print("\n".join(table))
    if errors:
        raise ValueError(" | ".join(errors))
    return 0 if built and not failed else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))

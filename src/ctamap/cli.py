"""``ctamap`` command line (docs/agent-guide.md lists the exact commands).

    ctamap build    --raw RAW.json [--edges E.json | --streams S.json] [--cupti C.json] [--perturbation P.json]
                    [--meta k=v ...] -o MAP.json.gz
    ctamap build    --rewalk MAP [--edges E.json] -o MAP2.json.gz     (walk a stored map's CTA rows again)
    ctamap summary  MAP [--json] [--top N] [--hbm-low PCT] [--launch KERNEL[:N]] [--kernel RE]
    ctamap launches MAP [filters] [--by kind|op|layer|name] [--during NAME] [--counters] [--sort K] [--top N] [--json]
    ctamap path     MAP [filters] [--seg work,handoff,...] [--around NAME[:K]] [--by kind|op|node|layer|pair|segment]
    ctamap ctas     MAP (--launch NAME|KERNEL[:N] | filters) [--group-by job|sm|node|gx|gy|gz|mod:K|none] [--late N]
    ctamap phases   MAP (--launch NAME|KERNEL[:N] | filters) [--by kind|op|node|layer] [--vs PREV] [--counters]
                    filters: --kernel RE (kind) --name RE (node name) --layer 10|5-8|0,2 --window T0:T1 --on-path
    ctamap view     MAP [-o MAP.html] [--launch KERNEL[:N] | --window T0:T1] [--tracks N]
    ctamap export   MAP (--perfetto OUT.json [--warps] | --png OUT.png [--renderer auto|browser|matplotlib])
                    [--launch KERNEL[:N] | --window T0:T1]
    ctamap diagnose MAP [--vs PREV] [--same MAP] [--peak-gbs G] [--build CHECK.json] [--top N] [--json]  |  --root R --key K
    ctamap diff     PREV CUR [--same MAP] [--json OUT] [--top N] [--by kind|op|node|layer|pair] [--kernel RE]
                    |  --root R --key K [--version V]
    ctamap store    --root R --version V --key K MAP
    ctamap propose  --root R --key K --segment SEG --target US --by WHO [--version V] [--note TEXT]
    ctamap check-kernel SRC... [--build] [--sass] [--warps N] [--block N] [--json]
    ctamap validate MAP
    ctamap pair     -o DIR [--rounds N] [--no-normal] [profile's window options] -- COMMAND   |  --join DIR [--json]
    ctamap import-legacy MAP [--edges E.json] -o MAP2.json.gz
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from . import mapjson


def _load_json(path: str):
    import gzip

    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as f:
        return json.load(f)


def _launch(m, launch):
    from . import info

    if launch:
        k, _, n = launch.partition(":")
        w = info.find_launch(m, k, int(n) if n else None)
        if w is None:
            raise SystemExit(f"no launch of {k} on the path")
        return w


def _window(m, launch, window, pad=5.0):
    if launch:
        w = _launch(m, launch)
        return (w[0] - pad, w[1] + pad)
    if window:
        a, b = (float(x) for x in window.split(":"))
        return (a, b)
    return None


def build_engine_dump(directory: str, key: str, out: str, tag: str = "s") -> dict:
    """All ranks of one key of an engine stamp dump -> one map per rank (``<out>/<key>_rank<r>.map.json.gz``), clocks
    aligned and comm waits split when the comm launches stamp sent / received. Beside the dump: ``<key>.graph.json``
    ({nodes, kernels, edges: [[src, dst(, type)]]}, names or indices), ``<key>.cupti_rank<r>.json`` ({node: [start,
    end]} ns of the same replay, CUPTI clock) for the launches without records."""
    import os

    from .adapters.legacy import load_engine_dump
    from .build import build_maps, strip_private
    from .graph import Graph, infer

    gp = os.path.join(directory, f"{key}.graph.json")
    g, kinds = None, None
    if os.path.exists(gp):
        d = _load_json(gp)
        names, kn = d["nodes"], d.get("kernels") or d["nodes"]
        kinds = {n: str(k).split("__", 1)[0] for n, k in zip(names, kn)}
        edges = [[names[e[0]], names[e[1]], *e[2:]] if isinstance(e[0], int) else e for e in d.get("edges", [])]
        g = Graph.from_json(names, edges)
    per = load_engine_dump(directory, key, tag, kinds)
    if not per:
        raise SystemExit(f"build: no {tag}_rank*_{key}.layout.json in {directory}")
    cupti = {}
    for r in per:
        cp = os.path.join(directory, f"{key}.cupti_rank{r}.json")
        if os.path.exists(cp):
            cupti[r] = {k: tuple(v) for k, v in _load_json(cp).items()}
    lay0 = per[min(per)][0]
    maps = build_maps({r: (lay, w) for r, (lay, w) in per.items()}, g if g is not None else infer(lay0.names),
                      meta={"key": key, "source": "engine stamp dump"}, cupti=cupti)
    os.makedirs(out, exist_ok=True)
    res = {}
    for r, m in maps.items():
        m = strip_private(m)
        p = os.path.join(out, f"{key}_rank{r}.map.json.gz")
        mapjson.save(m, p)
        res[r] = {"map": p, "span_us": m["span_us"], "missing": m["missing_records"],
                  "totals_us": m["totals_us"]}
    return {"key": key, "clock": maps[min(maps)].get("clock"), "ranks": res}


def cmd_build(a) -> int:
    from .graph import Graph, infer
    from .record import Layout

    if a.flow and not a.raw:
        raise SystemExit("--flow requires --raw")
    if a.engine_dump:
        res = build_engine_dump(a.engine_dump, a.key, a.out, a.tag)
        c = res["clock"] or {}
        print(json.dumps({"key": res["key"], "clock": {k: c.get(k) for k in ("model", "latency_ns",
                                                                             "residual_mad_ns", "pairs")},
                          "ranks": {r: {k: v for k, v in x.items() if k != "totals_us"} for r, x in
                                    res["ranks"].items()}}, default=str))
        return 0
    if a.rewalk:
        from .walk import ctas_from_map, slots_from_map, unseen_waits, walk

        m = mapjson.load(a.rewalk)
        names = [n["name"] for n in m["nodes"]]
        edges = _load_json(a.edges) if a.edges else m.get("edges")
        if isinstance(edges, dict):
            edges = edges.get("edges")
        g = infer(names, edges)
        ctas, slots = ctas_from_map(m), slots_from_map(m)
        p = walk(g, ctas, slot_gap_ns=a.slot_gap_ns, slots=slots)
        if lost := unseen_waits(p, slots, ctas):
            raise SystemExit(f"--rewalk: the new path needs the marks of {lost[0][0]} CTA {lost[0][1]}, which this map did not "
                             "keep. Build it from the raw file (--raw) with these edges")
        out = mapjson.path_from_rows(m, p)
        out["edges"] = g.to_json()
        mapjson.save(out, a.out)
        print(f"{a.out}: path {out['span_us']} µs, totals {out['totals_us']} (edges: "
              f"{'given' if edges is not None else 'single launch'})")
        return 0
    from .build import build_map, strip_private

    if not a.raw:
        raise SystemExit("build: give --raw RAW.json (from Session.save_raw) or --rewalk MAP")
    d = _load_json(a.raw)
    if a.flow:
        specs = _load_json(a.flow)
        for slot in d["layout"]["slots"]:
            if slot["name"] in specs:
                slot["flow"] = specs.pop(slot["name"])
        if specs:
            raise SystemExit(f"unknown launch names: {list(specs)}")
    lay = Layout.from_json(d["layout"])
    words = d["words"]
    g = None
    if a.edges:
        e = _load_json(a.edges)
        g = Graph.from_json(lay.names, e.get("edges", e) if isinstance(e, dict) else e)
    elif a.streams:
        g = infer(lay.names, None, _load_json(a.streams))
    cupti = _load_json(a.cupti) if a.cupti else d.get("cupti")
    pert = _load_json(a.perturbation) if a.perturbation else d.get("perturbation")
    meta = dict(d.get("meta", {}))
    for kv in a.meta or []:
        k, _, v = kv.partition("=")
        meta[k] = v
    m = strip_private(build_map(lay, words, g, meta=meta, cupti=cupti, perturbation=pert, comm=d.get("comm", ()),
                                slot_gap_ns=a.slot_gap_ns, counters=d.get("counters")))
    mapjson.save(m, a.out)
    print(f"{a.out}: path {m['span_us']} µs, {m['missing_records']} records missing")
    return 0


def cmd_summary(a) -> int:
    from .summary import summary

    m = mapjson.load(a.map)
    if a.launch:
        from .overlay import launch_detail, render_launch

        k, _, n = a.launch.partition(":")
        try:
            d = launch_detail(m, k, int(n) if n else None)
        except KeyError as e:
            raise SystemExit(str(e).strip("'\""))
        print(json.dumps(d, indent=1) if a.json else render_launch(d))
        return 0
    top = a.top if a.top is not None else (25 if a.kernel else 10)
    print(summary(m, top, "json" if a.json else "text", hbm_low=a.hbm_low, kernel=a.kernel))
    return 0


def _flt(a):
    from .query import Filter

    return Filter(kernel=a.kernel, name=a.name, layers=a.layer, window=a.window, on_path=a.on_path)


def _emit(a, d, render) -> int:
    if isinstance(d.get("map"), dict):  # name the map by its file (key / version come from its meta when stored)
        d["map"]["file"] = a.map
    if isinstance(d.get("vs"), dict) and isinstance(d["vs"].get("map"), dict) and getattr(a, "vs", None):
        d["vs"]["map"]["file"] = a.vs
    print(json.dumps(d, indent=1, default=sorted) if a.json else render(d))
    return 0


def _query(a, fn):
    try:
        return fn()
    except (KeyError, ValueError) as e:
        raise SystemExit(f"ctamap {a.cmd}: " + str(e).strip("'\""))


def cmd_launches(a) -> int:
    from . import query as Q

    m = mapjson.load(a.map)
    d = _query(a, lambda: Q.launches(m, _flt(a), by=a.by, during=a.during, counters=a.counters, sort=a.sort,
                                     top=a.top))
    return _emit(a, d, Q.render_launches)


def cmd_comm(a) -> int:
    from . import commq

    m = mapjson.load(a.map)
    d = _query(a, lambda: commq.comm_query(m, _flt(a), by=a.by, top=a.top))
    return _emit(a, d, commq.render)


def cmd_path(a) -> int:
    from . import query as Q

    m = mapjson.load(a.map)
    seg = [x for x in a.seg.split(",") if x] if a.seg else None
    d = _query(a, lambda: Q.path_query(m, _flt(a), by=a.by, seg=seg, around=a.around, sort=a.sort, top=a.top))
    return _emit(a, d, Q.render_path)


def cmd_ctas(a) -> int:
    from . import query as Q

    m = mapjson.load(a.map)
    if not (a.launch or a.kernel or a.name or a.layer):
        raise SystemExit("ctamap ctas: give --launch NAME|KERNEL[:N], or --kernel / --name / --layer")
    d = _query(a, lambda: Q.ctas_query(m, _flt(a), launch=a.launch, group_by=a.group_by, late=a.late,
                                       late_by=a.late_by, top=a.top))
    return _emit(a, d, Q.render_ctas)


def cmd_phases(a) -> int:
    from . import query as Q

    m = mapjson.load(a.map)

    def run():
        d = Q.phase_table(m, _flt(a), by=a.by, launch=a.launch, counters=a.counters)
        if a.vs:
            d = Q.compare_phases(d, Q.phase_table(mapjson.load(a.vs), _flt(a), by=a.by, launch=a.launch,
                                                 counters=a.counters))
        return d

    return _emit(a, _query(a, run), Q.render_phases)


def cmd_view(a) -> int:
    from .view import render_html

    if os.path.isdir(a.map):
        from .capture_view import write_capture
        if a.launch or a.window:
            raise ValueError("--launch and --window select a step map, not a capture directory")
        print(write_capture(a.map, title=a.title or "ctamap capture", out=a.out))
        return 0
    m = mapjson.load(a.map)
    out = a.out or (a.map.split(".json")[0] + ".html")
    with open(out, "w") as f:
        f.write(render_html(m, title=a.title or os.path.basename(a.map), tracks=a.tracks,
                            window=_window(m, None, a.window), launch=_launch(m, a.launch)[2] if a.launch else None))
    print(out)
    return 0


def cmd_export(a) -> int:
    m = mapjson.load(a.map)
    if a.perfetto:
        from .perfetto import save

        c = save(m, a.perfetto, warps=a.warps, window=_window(m, a.launch, a.window))
        ct = c["counter_tracks"]
        print(a.perfetto)  # first line: the bare path, as before
        print(f"perfetto: {c['processes']} GPU processes, {c['threads']} tracks, {c['slices']} slices, "
              f"{c['flows']} path arrows, counter tracks on {len(ct)} GPUs ({len(next(iter(ct.values()), []))} each); "
              f"open in ui.perfetto.dev")
    if a.png:
        from .png import render_png

        render_png(m, a.png, a.renderer, title=a.title or os.path.basename(a.map), window=_window(m, a.launch, a.window),
                   tracks=a.tracks)
        print(a.png)
    if not (a.perfetto or a.png):
        raise SystemExit("export: give --perfetto and/or --png")
    return 0


def cmd_diagnose(a) -> int:
    from . import diagnose, store

    prev, same, same_prev = None, [mapjson.load(x) for x in a.same], [mapjson.load(x) for x in a.same_prev]
    if a.root:
        e = store.latest(a.root, a.key, a.version)
        if e is None:
            raise SystemExit(f"no map for {a.key} {a.version or ''}")
        m = store.load(a.root, e)
        same += [store.load(a.root, x) for x in store.repeats(a.root, e)]
        if p := store.previous(a.root, a.key, e["version"]):
            prev = store.load(a.root, p)
            same_prev += [store.load(a.root, x) for x in store.repeats(a.root, p)]
    elif a.map:
        m = mapjson.load(a.map)
    else:
        raise SystemExit("diagnose: a map file, or --root/--key")
    if a.vs:
        prev = mapjson.load(a.vs)
    peak = {**({"bytes_per_s": a.peak_gbs * 1e9} if a.peak_gbs else {}), **({"flops_per_s": a.peak_tflops * 1e12} if a.peak_tflops
                                                                              else {})}
    build: dict = {}
    for p in a.build:
        for rep in [x if "build" in x else {"build": x} for x in (lambda d: d if isinstance(d, list) else [d])(_load_json(p))]:
            build.update((rep["build"] or {}).get("kernels") or {})
    d = diagnose.diagnose(m, a.top, peak or None, prev, same, build, same_prev)
    print(json.dumps(d, indent=1) if a.json else diagnose.render_text(d))
    return 0


def cmd_diff(a) -> int:
    from . import diff, store

    props, same, same_prev = None, [mapjson.load(x) for x in a.same], [mapjson.load(x) for x in a.same_prev]
    if a.root:
        cur_e = store.latest(a.root, a.key, a.version)
        if cur_e is None:
            print(f"no map for {a.key} {a.version or ''}", file=sys.stderr)
            return 2
        prev_e = store.previous(a.root, a.key, cur_e["version"])
        if prev_e is None:
            print(f"{a.key} {cur_e['version']}: no earlier map to compare with", file=sys.stderr)
            return 2
        prev, cur = store.load(a.root, prev_e), store.load(a.root, cur_e)
        same += [store.load(a.root, x) for x in store.repeats(a.root, cur_e)]
        same_prev += [store.load(a.root, x) for x in store.repeats(a.root, prev_e)]
        print(f"{a.key}: {prev_e['version']} -> {cur_e['version']}")
        props = [e for e in store.proposals(a.root, a.key) if e["base_version"] == prev_e["version"]]
    else:
        if len(a.maps) != 2:
            raise SystemExit("diff: two map files, or --root/--key")
        prev, cur = mapjson.load(a.maps[0]), mapjson.load(a.maps[1])
    d = diff.compare(prev, cur, a.top, kernel=a.kernel, same_prev=same_prev, same_cur=same)
    if a.by:
        d["groups"] = diff.compare_groups(prev, cur, a.by, a.kernel, a.top)
    if props:
        d["proposals"] = diff.check_proposals(props, prev, cur)
    d["schema"] = "ctamap.diff/1"
    print(diff.render_text(d))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(d, f, indent=1)
    return 0


def cmd_store(a) -> int:
    from . import store
    from .view import render_html

    m = mapjson.load(a.map)
    e = store.store(a.root, a.version, a.key, m, render_html(m, title=f"{a.key} {a.version}"), replace=a.replace)
    print(json.dumps(e))
    return 0


def cmd_propose(a) -> int:
    from . import store

    e = store.propose(a.root, a.key, a.segment, a.target, a.by, a.version, a.note)
    print(json.dumps(e))
    return 0


def cmd_check(a) -> int:
    from .check import check_file, render

    reps = [check_file(p, build=a.build, sass=a.sass, warps=a.warps, block=a.block) for p in a.sources]
    if a.json:
        print(json.dumps([r.to_json() for r in reps], indent=1))
    else:
        print("\n".join(render(r) for r in reps))
    return 0 if all(r.ok for r in reps) else 1


def cmd_validate(a) -> int:
    errs = mapjson.validate(mapjson.load(a.map))
    print("\n".join(errs) if errs else f"{a.map}: valid {mapjson.SCHEMA}")
    return 1 if errs else 0


def cmd_import(a) -> int:
    from .adapters.legacy import from_legacy_map

    m = _load_json(a.map)
    e = _load_json(a.edges) if a.edges else None
    if isinstance(e, dict):
        e = e.get("edges")
    out = from_legacy_map(m, e)
    mapjson.save(out, a.out)
    print(a.out)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="ctamap", description="per-CTA maps of GPU kernel steps (µSmith App. H)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build", help="raw stamps (+ edges, CUPTI) -> map; or re-walk a map")
    p.add_argument("--raw")
    p.add_argument("--rewalk")
    p.add_argument("--flow", help="JSON object of launch name to phase flow declarations for --raw")
    p.add_argument("--edges")
    p.add_argument("--streams")
    p.add_argument("--cupti")
    p.add_argument("--perturbation")
    p.add_argument("--meta", nargs="*")
    p.add_argument("--slot-gap-ns", type=float, default=2000.0)
    p.add_argument("--engine-dump", help="DIR: an engine's stamp dump (<tag>_rank<r>_<key>.layout.json + .npy/.npz); "
                                         "all ranks of --key, -o is then a directory")
    p.add_argument("--key")
    p.add_argument("--tag", default="s")
    p.add_argument("-o", "--out", required=True)
    p.set_defaults(fn=cmd_build)
    p = sub.add_parser("summary", help="compact text / JSON report of a map")
    p.add_argument("map")
    p.add_argument("--json", action="store_true")
    p.add_argument("--top", type=int, default=None, help="rows per table (default 10; 25 with --kernel)")
    p.add_argument("--launch", help="KERNEL[:N]: one launch in detail (phases per CTA row group, with counters)")
    p.add_argument("--kernel", help="regex: keep only the segments / kinds / overlay rows whose kernel kind or node "
                                    "name matches")
    p.add_argument("--hbm-low", type=float, default=10.0, help="DRAM read %% below which HBM counts as idle")
    p.set_defaults(fn=cmd_summary)
    for name, fn, hlp in (("view", cmd_view, "interactive self-contained HTML"),
                          ("export", cmd_export, "Perfetto / Chrome trace JSON and PNG")):
        p = sub.add_parser(name, help=hlp)
        p.add_argument("map")
        p.add_argument("--launch", help="KERNEL[:N]: open on the longest (or N-th) launch of a kernel on the path")
        p.add_argument("--window", help="T0:T1 µs")
        p.add_argument("--tracks", type=int, default=4)
        p.add_argument("--title")
        if name == "view":
            p.add_argument("-o", "--out")
        else:
            p.add_argument("--perfetto")
            p.add_argument("--png")
            p.add_argument("--renderer", default="auto", choices=("auto", "browser", "matplotlib"))
            p.add_argument("--warps", action="store_true", help="perfetto: one track per warp of the path CTAs")
        p.set_defaults(fn=fn)
    def filters(p, launch=False):
        p.add_argument("map")
        p.add_argument("--kernel", help="regex searched in the node's kernel kind (e.g. 'w13', 'moe_w2$')")
        p.add_argument("--name", help="regex searched in the node name (e.g. '^l10[.]', 'attn_ar')")
        p.add_argument("--layer", help="layer indices from the node name: 10, 5-8, 0,2,20")
        p.add_argument("--window", help="T0:T1 µs: launches / segments overlapping it (use = when T0 < 0)")
        p.add_argument("--on-path", action="store_true", help="only launches with segments on the critical path")
        p.add_argument("--top", type=int, default=60, help="rows shown (0: all)")
        p.add_argument("--json", action="store_true")
        if launch:
            p.add_argument("--launch", help="NAME (node name) or KERNEL[:N] (as summary --launch)")

    p = sub.add_parser("launches", help="one row per launch (or per kind / op / layer): times, path µs, skew")
    filters(p)
    p.add_argument("--by", choices=("kind", "op", "layer", "name"), help="aggregate (op = name with layer -> *)")
    p.add_argument("--during", help="NAME: the launches that ran while this launch ran (overlap, shared SMs)")
    p.add_argument("--counters", action="store_true", help="mean DRAM read / SM / tensor %% over each launch")
    p.add_argument("--sort", choices=("i", "start", "us", "path", "name", "after_prev", "spread", "released", "tail",
                                      "launches"), help="rows: issue order (default); groups: us sum (default)")
    p.set_defaults(fn=cmd_launches)
    p = sub.add_parser("path", help="critical-path segments: filtered list, around a node, or aggregated")
    filters(p)
    p.add_argument("--seg", help="segment kinds to keep: work,handoff,skew,slot,launch")
    p.add_argument("--around", help="NAME[:K]: K segments (default 4) before and after the node's segments")
    p.add_argument("--by", choices=("kind", "op", "node", "layer", "pair", "segment"))
    p.add_argument("--sort", choices=("i", "us", "n", "name", "work", "handoff", "prodw"))
    p.set_defaults(fn=cmd_path)
    p = sub.add_parser("comm", help="communication launches (sent / received marks): send / skew (late GPU) / "
                                    "transit / after on the path, the late GPU, the floors")
    filters(p)
    p.add_argument("--by", choices=("op", "kind", "layer", "late"), help="aggregate (op = name with layer -> *)")
    p.set_defaults(fn=cmd_comm)
    p = sub.add_parser("ctas", help="CTA distribution of a launch (or of all matching launches); the latest CTAs")
    filters(p, launch=True)
    p.add_argument("--group-by", default="job", help="job (default), sm, node, gx, gy, gz, mod:K, none")
    p.add_argument("--late", type=int, default=10, help="latest CTAs listed with why (0: none)")
    p.add_argument("--late-by", default="end", choices=("end", "work", "start", "wait", "dur"))
    p.set_defaults(fn=cmd_ctas)
    p = sub.add_parser("phases", help="warp phase intervals of the matching kernels per role, over all warp records")
    filters(p, launch=True)
    p.add_argument("--by", default="kind", choices=("kind", "op", "node", "layer"))
    p.add_argument("--vs", help="a second map (e.g. the previous version): its medians and the delta")
    p.add_argument("--counters", action="store_true", help="mean counters over each phase's intervals")
    p.set_defaults(fn=cmd_phases)
    p = sub.add_parser("diagnose", help="short answers: where the time is, work or waiting, on whom, the floor, what change fits")
    p.add_argument("map", nargs="?")
    p.add_argument("--root", help="a map store: the last map of --key, against the version before")
    p.add_argument("--key")
    p.add_argument("--version")
    p.add_argument("--vs", metavar="PREV", help="the map of the version before: what moved, and what came back elsewhere")
    p.add_argument("--same", action="append", default=[], metavar="MAP", help="this version mapped again: gives the noise limit")
    p.add_argument("--same-prev", action="append", default=[], metavar="MAP", help="the version before mapped again")
    p.add_argument("--peak-gbs", type=float, help="measured memory bandwidth in GB/s, for the floor of Slot(needs=...)")
    p.add_argument("--peak-tflops", type=float, help="measured peak arithmetic rate in TFLOP/s, likewise")
    p.add_argument("--build", action="append", default=[], metavar="JSON", help="output of check-kernel --build --json: compiler messages")
    p.add_argument("--top", type=int, default=5)
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_diagnose)
    p = sub.add_parser("diff", help="per-segment comparison of two maps")
    p.add_argument("maps", nargs="*")
    p.add_argument("--root")
    p.add_argument("--key")
    p.add_argument("--version")
    p.add_argument("--top", type=int, default=25)
    p.add_argument("--json")
    p.add_argument("--same", action="append", default=[], metavar="MAP", help="CUR mapped again: gives the noise limit")
    p.add_argument("--same-prev", action="append", default=[], metavar="MAP", help="PREV mapped again")
    p.add_argument("--by", choices=("kind", "op", "node", "layer", "pair"),
                   help="also compare the path per kernel kind / op (layer -> *) / node / layer / pair")
    p.add_argument("--kernel", help="regex: only segments / groups whose node name or kernel kind matches")
    p.set_defaults(fn=cmd_diff)
    p = sub.add_parser("store", help="keep a map under a version in a map store")
    p.add_argument("map")
    p.add_argument("--root", required=True)
    p.add_argument("--version", required=True)
    p.add_argument("--key", required=True)
    p.add_argument("--replace", action="store_true", help="drop the maps kept for this version and key (default: keep them as repeats)")
    p.set_defaults(fn=cmd_store)
    p = sub.add_parser("propose", help="record a proposal: the segment it cuts and the target length")
    p.add_argument("--root", required=True)
    p.add_argument("--key", required=True)
    p.add_argument("--segment", required=True)
    p.add_argument("--target", type=float, required=True)
    p.add_argument("--by", required=True)
    p.add_argument("--version")
    p.add_argument("--note", default="")
    p.set_defaults(fn=cmd_propose)
    p = sub.add_parser("check-kernel", help="validate an instrumented kernel source")
    p.add_argument("sources", nargs="+")
    p.add_argument("--build", action="store_true", help="compile both builds (NVRTC): regs / spills / smem / occupancy")
    p.add_argument("--sass", action="store_true", help="off build == stripped source, byte for byte (NVRTC)")
    p.add_argument("--warps", type=int, default=None, help="check the build that records warps 0..N-1 (default: one writer)")
    p.add_argument("--block", type=int)
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_check)
    p = sub.add_parser("validate", help="check a map against the schema")
    p.add_argument("map")
    p.set_defaults(fn=cmd_validate)
    p = sub.add_parser("import-legacy", help="a map stored by the engine ctamap came from -> ctamap.map/1")
    p.add_argument("map")
    p.add_argument("--edges")
    p.add_argument("-o", "--out", required=True)
    p.set_defaults(fn=cmd_import)
    p = sub.add_parser("pair", help="run a command once per capture (normal, light, ordered marks) and join them per "
                                    "kernel: times from the light one, phase shares from the ordered one, the overhead of both")
    p.add_argument("-o", "--out", help="new directory; one <round>-<pass> folder per run, pair.json and pair.txt")
    p.add_argument("--join", metavar="DIR", help="only join the captures of an earlier run")
    p.add_argument("--rounds", type=int, default=2, help="runs of every capture (default 2: shows how much an overhead moves)")
    p.add_argument("--no-normal", action="store_true", help="two captures per round; the overhead of the light one stays unknown")
    p.add_argument("--gap-us", type=float, default=20.0, help="idle time that separates steps without a CUDA graph or a copy of a result to the host")
    p.add_argument("--top", type=int, default=30, help="kernels shown in the text")
    p.add_argument("--json", action="store_true", help="print the JSON document instead of the text")
    for flag, kw in (("--delay-s", dict(type=float, default=10.0)), ("--window-ms", dict(type=float, default=300.0)),
                     ("--manual", dict(action="store_true")), ("--wait", dict(action="store_true")),
                     ("--window-activity", dict(action="store_true")), ("--collect-timeout-s", dict(type=float, default=900.0)),
                     ("--max-s", dict(type=float, default=0.0)),
                     ("--collector", dict(choices=("python", "native"), default="native"))):
        p.add_argument(flag, help="as in ctamap profile, for every run", **kw)
    p.set_defaults(fn=None)
    p = sub.add_parser("profile", help="run a command with ctamap attached (as nsys profile -- cmd): CUPTI kernel "
                                       "records + CUDA graph edges of every process (Level 0), the program's own "
                                       "stamp records (Levels 1-3), then the maps")
    p.add_argument("-o", "--out", default="", help="run directory (default ctamap-runs/<time>-<pid>)")
    p.add_argument("--delay-s", type=float, default=10.0, help="arm the window this long after the start")
    p.add_argument("--window-ms", type=float, default=300.0)
    p.add_argument("--arm-when", default="", help="FILE: arm when it appears (instead of --delay-s)")
    p.add_argument("--window-activity", action="store_true",
                   help="native manual capture: wait for armed-PID before launch, synchronize all profiled GPUs before disarm, then wait for done-PID")
    p.add_argument("--manual", action="store_true", help="write <run>/arm, wait for armed-PID for each collector before launching, then write <run>/disarm")
    p.add_argument("--wait", action="store_true", help="wait for the command to exit (default: stop it after the "
                                                       "window was collected)")
    p.add_argument("--collect-timeout-s", type=float, default=900.0, help="wait this long for every hooked process (and an engine's stamped steps: seen-/done-<id> files) after the window")
    p.add_argument("--max-s", type=float, default=0.0, help="overall capture/command deadline in seconds, plus stop grace (0: none)")
    p.add_argument("--key", default="step", help="map key of the Level 0 maps")
    p.add_argument("--no-build", action="store_true")
    p.add_argument("--counter-devices", type=int, nargs="+", default=[],
                   help="CUDA device indices for simultaneous device-wide PM sampling")
    p.add_argument("--counter-focus", choices=("tensor", "fma"), default="tensor",
                   help="prioritize tensor or full FMA pipe counters alongside HBM in one execution")
    p.add_argument("--counter-windows", type=int, default=1,
                   help="reuse PM sessions: --manual --wait, arm/disarm pm-0 through pm-(N-1) inside the run window; "
                        "wait for each pm-N/pm-started before launching, armed-PID alone does not cover PM start")
    p.add_argument("--counter-image-samples", type=int,
                   help="PM decode capacity per device for short captures; leave headroom above window/period. "
                        "Smaller images reduce setup cost; saturated captures fail.")
    p.add_argument("--counter-interval-ns", type=int, default=20000,
                   help="PM sampling period in ns; raw clocks retained until alignment is verified")
    p.add_argument("--collector", choices=("python", "native", "stamps"), default="native",
                   help="native CUDA injection (default; Linux, CUPTI 12.8/13.0), Python startup hook, or stamps "
                        "(--manual --wait; engine writes *.raw.json to CTAMAP_RUN_DIR; no Activity injection)")
    p.set_defaults(fn=None)
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd = []
    if argv[:1] in (["profile"], ["pair"]) and "--" in argv:
        i = argv.index("--")
        argv, cmd = argv[:i], argv[i + 1:]
    a = ap.parse_args(argv)
    if a.cmd == "pair":
        from pathlib import Path

        from .pair import finish, run_pair

        if bool(a.join) == bool(cmd) or bool(a.join) == bool(a.out):
            ap.error("pair: give either -o DIR -- COMMAND, or --join DIR")
        if a.join:
            return finish(Path(a.join), a.gap_us, a.json, a.top)
        return run_pair(cmd, a.out, a.rounds, not a.no_normal, a.gap_us, a.json, a.top, delay_s=a.delay_s,
                        window_ms=a.window_ms, manual=a.manual, wait=a.wait, window_activity=a.window_activity,
                        collect_timeout_s=a.collect_timeout_s, max_s=a.max_s, collector=a.collector)
    if a.cmd == "profile":
        from .profile import run_profile

        return run_profile(cmd, a.out, a.delay_s, a.window_ms, a.arm_when, a.manual, a.wait, a.collect_timeout_s,
                           a.key, not a.no_build, a.max_s, a.collector, a.counter_devices, a.counter_interval_ns, a.counter_focus,
                           a.window_activity, counter_image_samples=a.counter_image_samples, counter_windows=a.counter_windows)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())

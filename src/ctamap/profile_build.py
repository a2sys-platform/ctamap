"""Maps from a `ctamap profile` run directory (`ctamap profile` calls it after the command; also
`python -m ctamap.profile_build <run dir> [--key KEY]`).

Level 0 (every engine): the CUPTI kernel records of each GPU (kernels-<pid>.json) are split into steps (split_steps):
the kernels between two copies of a result to the host, as a server makes one per step; else the kernels one CUDA graph
replay launched (they share the replay's correlation id); else runs of kernels separated by an idle gap of at least
--gap-us. A window that none of them splits safely is refused. Of the steps with the most common kernel count, the one of
median length becomes a map: one node per kernel, in issue order, with its CUPTI interval (ctamap fills unstamped launches from CUPTI);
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
import bisect
import collections
import itertools
import json
from pathlib import Path
import re
import statistics
import sys

from ctamap import mapjson
from ctamap.build import build_map, strip_private
from ctamap.cli import build_engine_dump
from ctamap.graph import Graph, from_cuda_graphs, node_names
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


def collected(run):
    """pid -> {"copies": its copies to the host (``copies_of`` reads them) or None (not known), "window": [begin, end] or None}."""
    out = {}
    for path in sorted(run.glob("kernels-*.json")):
        doc = json.loads(path.read_text())
        window = doc.get("window_cupti_ns")
        out[doc["pid"]] = {"copies": doc.get("copies_to_host"), "window": window if window and all(window) else None}
    return out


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



RESULT_COPIES = "copies of results to the host"
ADVICE = "Take a longer window, or mark the window around one step (--manual)"
PLAIN_SHARE = 0.005  # of the kernels' time: what runs beside the replays of a graph and may be left out of its step
LONGEST_TURN = 12    # pieces of one step that are looked for


def copies_of(told, pid, device, devices):
    """Correlation numbers of the copies to the host of this GPU, or None when they are not known. An entry is [correlation, device], or
    a bare correlation in older files: good only when the process used one GPU."""
    noted = told.get(pid, {}).get("copies")
    if noted is None:
        return None
    pairs = [c if isinstance(c, (list, tuple)) else (c, None) for c in noted]
    if len(devices.get(pid, ())) > 1 and any(d is None for _, d in pairs):
        return None
    mine = [c for c, d in pairs if d is None or d == device]
    # CUPTI might number a GPU differently in a context and in a record: with one GPU there is nothing to tell apart
    return mine if mine or len(devices.get(pid, ())) > 1 else [c for c, _ in pairs]


def between_copies(rows, copies):
    """The kernels of one process between its copies to the host, in issue order. The first and the last piece are cut by
    the window. Correlation numbers grow with every call, so they order copies and launches whatever streams they use."""
    rows = sorted(rows, key=lambda r: (r["correlation"], r["start"]))
    copies = sorted(set(copies))
    pieces = collections.defaultdict(list)
    for r in rows:
        pieces[bisect.bisect_left(copies, r["correlation"])].append(r)
    return [pieces[i] for i in sorted(pieces)]


def split_steps(rows, gap_ns, told=None, copies=None, manual=False):
    """(how, whole steps, pieces that the window cut, doubts) of one GPU. ValueError when the records do not show where a step
    begins: a wrong step is worse than none. ``copies``: of this GPU, if known. ``manual``: the window was put around the work, so its
    edges cut nothing and what is in it is not judged."""
    told = told or {}
    if manual:
        how, steps = steps_of(rows, gap_ns)
        if how == "cuda-graph replay" and plain_share(rows, steps) > PLAIN_SHARE:
            return "the marked window", [rows], 0, []
        if how == "cuda-graph replay" and len({frozenset(r["graph_node"] for r in s) for s in steps}) > 1:  # a graph per layer, say
            return "the marked window", [rows], 0, []
        return how, steps, 0, []
    why = None
    if copies and len({r["pid"] for r in rows}) == 1:
        pieces = between_copies(rows, copies)
        whole = pieces[1:-1]
        try:
            if len(whole) < 2:
                raise ValueError(f"the window holds {len(whole)} whole step{'s' * (len(whole) != 1)} (from one copy of a result to the host to "
                                 f"the next), and at least 2 are needed to know a step: use a longer window than {span_ns(rows) / 1e6:.0f} ms")
            doubts = judged(whole, "the kernels between two copies to the host", twice=True)
            edges_fit(pieces)
            return RESULT_COPIES, whole, 2, doubts
        except ValueError as exc:
            why = exc  # the graph or the gaps may still show the steps
            if any(len({r["correlation"] for r in p if r["graph_node"]}) > 1 and len({r["graph_node"] for r in p if r["graph_node"]})
                   > max(collections.Counter(r["correlation"] for r in p if r["graph_node"]).values()) for p in pieces):
                raise  # different graphs between two copies: one of them is no step
    try:
        how, steps = steps_of(rows, gap_ns)
        if how == "cuda-graph replay":
            return how, steps, 0, replays_judged(rows, steps)
        return (how, *gaps_judged(steps, gap_ns, told, twice=why is not None))
    except ValueError as exc:
        raise (why or exc) from None


def edges_fit(pieces):
    """The window cuts the first and the last piece, so each is a part of a step. With few whole pieces, refuse when one is not a part
    of any of them: then the pieces may be parts of steps themselves."""
    names = [collections.Counter(r["name"] for r in p) for p in pieces]
    if len(pieces) < 7:
        for edge in (names[0], names[-1]):
            if not any(10 * (edge & n).total() >= 9 * edge.total() for n in names[1:-1]):
                raise ValueError(f"the window holds {len(pieces) - 2} pieces between copies to the host, and the kernels at its edge are no part of "
                                 f"any of them: too few to know a step. {ADVICE}")


def plain_share(rows, replays):
    """Share of the kernels' time that launches outside any graph take between the first and the last replay."""
    lo, hi = min(r["start"] for s in replays for r in s), max(r["start"] for s in replays for r in s)
    alone = len(replays) == 1
    inside = [r for r in rows if alone or lo <= r["start"] <= hi]
    time = lambda some: sum(r["end"] - r["start"] for r in some)  # noqa: E731
    return time(r for r in inside if not r["graph_node"]) / max(1, time(inside))


def replays_judged(rows, steps):
    share = plain_share(rows, steps)
    if share > PLAIN_SHARE:
        raise ValueError(f"CUDA graph replays are only a part of the step here: launches outside them take {100 * share:.0f} % of the kernels' time. {ADVICE}")
    nodes = [{r["graph_node"] for r in s} for s in steps]
    whole = [s for i, s in enumerate(steps) if i not in (0, len(steps) - 1) or not any(nodes[i] < n for n in nodes)]  # else cut by the window
    doubts = judged(whole, "the replays of CUDA graphs", graphs=True)
    plain = collections.Counter(short(r["name"]) for r in rows if not r["graph_node"])
    if plain:
        doubts.append(f"{sum(plain.values())} launches of the window are in no graph and not in this step ({100 * share:.2g} % of the kernels' "
                      f"time): {', '.join(k for k, _ in plain.most_common(3))}")
    return doubts


def gaps_judged(steps, gap_ns, told, twice):
    cut = [s for s in steps if (w := told.get(s[0]["pid"], {}).get("window"))
           and (min(r["start"] for r in s) - w[0] < gap_ns or w[1] - max(r["end"] for r in s) < gap_ns)]
    whole = [s for s in steps if not any(s is c for c in cut)]
    if steps and not whole:
        raise ValueError(f"the kernels run without a gap of {gap_ns / 1000:g} us up to the edge of the window, so no whole step is known, and no "
                         f"copies of results to the host show one. {ADVICE}")
    return whole, len(cut), judged(whole, "the kernels between two idle gaps", twice=twice)


def alike(pieces):
    """A number per piece; pieces with the same number run the same kernels, up to one in ten."""
    kinds, out, exact = [], [], {}
    for p in pieces:
        names = tuple(r["name"] for r in p)
        if names not in exact:
            mine = collections.Counter(names)
            exact[names] = next((i for i, k in enumerate(kinds) if 10 * (k & mine).total() >= 9 * (k | mine).total()), len(kinds))
            if exact[names] == len(kinds):
                kinds.append(mine)
        out.append(exact[names])
    return out


def turn(kinds, longest=LONGEST_TURN):
    """(pieces after which the kinds come again in the same order, whether that is well shown), when it is no plain repetition: then these
    pieces together may be one step. (0, False) when there is none. A few pieces may be out of order."""
    n = len(kinds)
    if n < 3:
        return 0, False
    main = collections.Counter(kinds).most_common(1)[0][0]
    rare = [i for i, k in enumerate(kinds) if k != main]
    off = lambda p: sum(a != b for a, b in zip(kinds, kinds[p:])) / (n - p)  # noqa: E731
    single = off(1)
    for p in range(2, min(longest, n - 1) + 1):
        if not rare or n - p < p - 1:
            break
        again = [kinds[i] == kinds[i + p] for i in rare if i + p < n]
        before = [kinds[i] == kinds[i - p] for i in rare if i >= p]
        if 3 * sum(again + before) >= 2 * len(again + before) > 0 and (wrong := off(p)) <= 0.25 and wrong <= 0.5 * single:
            return p, sum(again) >= 2 or p <= 4
    return 0, False


def judged(pieces, what, twice=False, graphs=False):
    """Refuse pieces that are likely parts of steps, or several steps in one; return what stays in doubt. ``twice``: at least two
    pieces have to be alike. ``graphs``: each piece is a whole graph, which most engines make one step, so less is refused."""
    if not pieces:
        return []
    if graphs:  # graphs of equal layers have equal names, but each has nodes of its own
        kinds = [frozenset(r["graph_node"] for r in s) for s in pieces]
        p, _ = turn(kinds, longest=256)
    else:
        kinds = alike(pieces)
        p, shown = turn(kinds)
    if p and not graphs and shown:
        raise ValueError(f"{what} take turns in a fixed order of {p} different or unequal pieces: it is not known whether those {p} together are one step. {ADVICE}")
    main, count = collections.Counter(kinds).most_common(1)[0]
    chosen = [s for s, k in zip(pieces, kinds) if k == main]
    size = collections.Counter(map(len, chosen)).most_common(1)[0][0]
    if twice and (count < 2 or 4 * count < len(kinds)):
        raise ValueError(f"{what} are nearly all different: the most frequent piece comes {count} time{'s' * (count != 1)} in {len(kinds)}. {ADVICE}")
    weighted = sorted(len(s) for s in pieces for _ in s)
    usual = weighted[len(weighted) // 2]
    if 2 * size < usual and not graphs:
        raise ValueError(f"{what} are no steps: the most frequent piece has {size} kernel{'s' * (size != 1)}, but half of all kernels are in pieces "
                         f"of {usual} or more. {ADVICE}")
    if twice and size == 1 and not chosen[0][0]["graph_node"]:
        raise ValueError(f"{what} are one kernel: a step of one kernel is not believed without a mark around it. {ADVICE}")
    names = collections.Counter(tuple(r["name"] for r in s) for s in chosen).most_common(1)[0][0]
    if not graphs and (k := unit(names)):
        raise ValueError(f"{what} are {len(names) // k} times the same {k}: there may be several steps in one piece. {ADVICE}")
    doubts = []
    for look in (lambda s: tuple(r["name"] for r in s), lambda s: s[0]["name"], lambda s: s[-1]["name"]):  # noqa: E731
        p = p or turn([look(s) for s in pieces])[0]
    if p:
        doubts.append(f"{p} {'different graphs' if graphs else 'pieces that are not quite equal'} take turns in a fixed order, and may be parts of one step")
    if count == 1:
        doubts.append("no other piece of the window is like this step, so nothing shows that it is whole")
    elif len(set(kinds)) > 1 and (graphs or max(len(list(g)) for k, g in itertools.groupby(kinds) if k == main) <= 8):
        doubts.append(f"{len(kinds) - count} of {len(kinds)} pieces are {'other graphs' if graphs else 'of other kernels'}; should they belong to the same step as this one, then this is a part of it")
    return doubts


def unit(names):
    """k > 1 when the names are the same k names again and again, else 0."""
    return next((k for k in range(2, len(names) // 2 + 1) if len(names) % k == 0 and len(set(names)) > 1
                 and names == names[:k] * (len(names) // k)), 0)


def pick(steps, sampled=(), replay=False):
    """Of the steps with the most common kernel count, the one of median length.

    With PM ``sampled`` intervals (sorted, disjoint), only the best covered of those steps compete: a step between two
    PM windows has no samples to draw. ``replay``: each step is one replay of a CUDA graph, so one that looks cut is."""
    if not replay:  # one kind of piece: lengths alone may mix two
        kinds = alike(steps)
        main = collections.Counter(kinds).most_common(1)[0][0]
        steps = [s for s, k in zip(steps, kinds) if k == main]
    names = [[r.get("name") for r in s] for s in steps]

    def cut(i):
        """Only the ends of the window cut a step: the first is then the tail of a whole one, the last the head."""
        mine, longer = names[i], [n for n in names if len(n) > len(names[i])]
        ids = [{r.get("graph_node") for r in s} for s in steps]
        if all(ids[i]):  # the nodes of the graph say it whatever order its branches ran in
            return i in (0, len(names) - 1) and any(ids[i] < other for other in ids)
        return (i == 0 and any(n[-len(mine):] == mine for n in longer)
                or i == len(names) - 1 and any(n[:len(mine)] == mine for n in longer))

    if replay:
        counts = collections.Counter(len(n) for i, n in enumerate(names) if not cut(i))
        count = max(counts, key=lambda n: (counts[n], n))
    else:  # steps split at idle time: a long one may be two without a gap between them
        count = collections.Counter(map(len, names)).most_common(1)[0][0]
    same = sorted((s for s in steps if len(s) == count), key=span_ns)
    share = [covered(s, sampled) for s in same]
    best = [s for s, c in zip(same, share) if c >= 0.99 * max(share)]
    return best[len(best) // 2], count, len(same)


def covered(step, sampled):
    """Share of the step's span inside the sampled intervals."""
    lo, hi = min(r["start"] for r in step), max(r["end"] for r in step)
    i = bisect.bisect_left(sampled, (lo, lo))
    i = max(0, i - 1)  # the interval that starts before the step may reach into it
    total = 0
    while i < len(sampled) and sampled[i][0] < hi:
        total += max(0, min(hi, sampled[i][1]) - max(lo, sampled[i][0]))
        i += 1
    return total / max(1, hi - lo)


def pm_intervals(run, device):
    """The device's PM sample intervals; none without a usable capture (attach_pm_window reports why)."""
    from .counters import load_capture
    try:
        timeline = load_capture(run / f"counters-device-{device}.json", device)
    except (OSError, ValueError, KeyError, TypeError, OverflowError):
        return []
    return list(zip(timeline.t0, timeline.t1))


def step_period_us(steps):
    """Median time from the start of a step to the start of the next, or None. With work queued ahead it is the step time that the
    engine sees."""
    starts = sorted(min(r["start"] for r in s) for s in steps)
    return statistics.median(b - a for a, b in zip(starts, starts[1:])) / 1e3 if len(starts) > 1 else None


def span_ns(rows):
    return max(r['end'] for r in rows) - min(r['start'] for r in rows) if rows else 0


def graph_edges(run, errors=None):
    """pid -> the CUDA graphs that process instantiated: graphs-<pid>.json from the hook, and what an engine wrote
    itself (``"source": "engine"``, kept on each graph). A file that cannot be read is named in ``errors``."""
    out = {}
    for path in sorted(run.glob("graphs-*.json")):
        try:
            doc = json.loads(path.read_text())
            pid, graphs = int(doc["pid"]), doc.get("graphs", [])
            for g in graphs:
                if not all(len(n) >= 2 for n in g["nodes"]) or not all(len(e) >= 2 for e in g["edges"]):
                    raise ValueError("a node needs an id and a type, an edge two ids")
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            if errors is None:
                raise
            errors.append(f"{path.name} not used: {type(exc).__name__}: {exc}")
            continue
        engine = doc.get("source") == "engine"
        out.setdefault(pid, []).extend({**g, "source": "engine"} if engine else g for g in graphs)
    return out


def level0_map(step, key, meta, graphs=()):
    if len({r.get("pid") for r in step}) > 1:
        raise ValueError("a step spans multiple processes without inter-process dependency evidence")
    replays = [list(g) for _, g in itertools.groupby(step, key=lambda r: r["correlation"] if r["graph_node"] else None)]
    mixed = any(r["graph_node"] for r in step) and not (len(replays) == 1)
    names = ((not mixed and node_names([r["graph_node"] for r in step], graphs))
             or [f"{i:03d}.{short(r['name'])}" for i, r in enumerate(step)])
    layout = Layout(tuple(Slot(n, kind=short(r["name"]), grid=tuple(r["grid"]) if any(r["grid"]) else (1, 1, 1),
                               stamped=False) for n, r in zip(names, step)))
    st = parse([], layout)
    st.origin_ns = int(step[0]["start"])
    fill_unstamped(st, {i: (r["start"], r["end"]) for i, r in enumerate(step)}, 0)
    rebase(st)
    streams = len({r["stream"] for r in step})
    if mixed:
        graph = replays_on_a_stream(layout.names, replays, graphs, streams)
    else:
        graph = (from_cuda_graphs(layout.names, [r["graph_node"] for r in step], graphs)
                 if graphs else None)
    if graph is not None:
        meta = dict(meta, edges=f"CUDA graph ({len(graph.to_json())} edges, {streams} stream(s)"
                                + (f"; {graph.source})" if graph.source else ")"))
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


def replays_on_a_stream(names, replays, graphs, streams):
    """Edges of a step made of CUDA graph replays and plain launches on one stream: inside a replay its own, and every part waits
    for all of the part before it. None when a replay's edges are not known or the parts did not run one after another."""
    if streams != 1:
        return None
    out, at, ends, last, count = Graph(names), 0, [], 0, 0
    for part in replays:
        mine = names[at:at + len(part)]
        at += len(part)
        if part[0]["graph_node"]:
            inner = from_cuda_graphs(mine, [r["graph_node"] for r in part], graphs)
            count += 1
        else:
            inner = Graph.chain(mine)
        if inner is None or min(r["start"] for r in part) < last:
            return None
        for a, b, kind in inner.to_json():
            out.edge(a, b, kind)
        begun, left = {b for _, b, _ in inner.to_json()}, {a for a, _, _ in inner.to_json()}
        for a in ends:
            for b in mine:
                if b not in begun:
                    out.edge(a, b)
        ends = [n for n in mine if n not in left]
        last = max(r["end"] for r in part)
    out.source = f"{count} replay{'s' * (count != 1)} and the launches around on one stream"
    return out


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
        if period := step_period_us(steps):
            lines.append(f"  from the start of a step to the start of the next, us: p50 {period:.1f}")
    lines.append(f"  {'kind':60s} {'us':>10s} {'count':>7s} {'% window':>8s}")
    for kind, (us, n) in sorted(busy.items(), key=lambda kv: -kv[1][0])[:30]:
        lines.append(f"  {kind:60s} {us:10.1f} {n:7d} {100 * us / span if span else 0:8.1f}")
    return lines


def outputs(run, key, doc):
    target = run / f"{key}.map.json.gz"
    mapjson.save(doc, str(target))
    from . import perfetto
    from .view import render_html
    from .summary import render_text, summarize

    report = summarize(doc)
    text = render_text(report)
    (run / f"{key}.summary.json").write_text(json.dumps(report, indent=2) + "\n")
    (run / f"{key}.summary.txt").write_text(text + "\n")
    # Both exports consume the same normalized JSON as standalone view/export.
    saved = mapjson.load(str(target))
    (run / f"{key}.html").write_text(render_html(saved, title=target.name), encoding="utf-8")
    perfetto.save(saved, str(run / f"{key}.perfetto.json"))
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
        # One constant clock offset must enclose BOTH edges. Independently
        # padding the edges can pair a stamp map with a shorter invocation.
        first = int(doc["_origin_ns"])
        last = first + round(doc["span_us"] * 1000)
        matches = []
        for r in activity.get(device, []):
            if r["pid"] != pid or r["name"] != target:
                continue
            lo = max(fit["lower_ns"], r["start"] - first)
            hi = min(fit["upper_ns"], r["end"] - last)
            if lo <= hi:
                matches.append(r)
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


def main(argv, report=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--key", default="step")
    ap.add_argument("--gap-us", type=float, default=20.0)
    a = ap.parse_args(argv[1:])
    run = Path(a.run)
    built, failed, table = 0, 0, []
    errors = []
    if report is None:
        path = run / "profile.json"
        report = json.loads(path.read_text()) if path.exists() else {}
    receipt = report.get("counters") or {}

    def attach(doc, device, fn, *args):
        # A broken counter overlay must not discard the underlying activity or other devices.
        issues = []
        requested = device in report.get("counter_devices", [])
        try:
            fn(run, doc, *args)
            if requested and not doc.get("counters"):
                issues.append("requested PM file missing")
        except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
            issues.append(f"overlay unavailable: {type(exc).__name__}: {exc}")
        if (requested or doc.get("counters")) and (receipt.get("complete") is False or receipt.get("errors")):
            issues.append("PM worker incomplete; retained samples are partial evidence")
        if issues:
            warning = f"GPU {device}: " + "; ".join(issues)
            doc.setdefault("meta", {})["pm_warning"] = warning
            errors.append(warning)

    edges_by_pid = graph_edges(run, errors)
    activity, told = records(run), collected(run)
    devices = collections.defaultdict(set)
    for dev, rows in activity.items():
        for r in rows:
            devices[r["pid"]].add(dev)
    for dev, raw in sorted(activity.items()):
        # Keep calibration launches for clock matching and the raw timeline only.
        rows = [r for r in raw if not re.fullmatch(r"ctamap_clock_probe(?:_w[0-9]+)?", r["name"])]
        if len(raw) != len(rows):
            table.append(f"GPU {dev}: excluded {len(raw) - len(rows)} clock probes from step statistics")
        pids = {r["pid"] for r in rows}
        copies = copies_of(told, next(iter(pids)), dev, devices) if len(pids) == 1 else None
        try:
            how, steps, cut, doubts = split_steps(rows, a.gap_us * 1000, told, copies, bool(report.get("manual")))
        except ValueError as exc:
            table += window_table(dev, rows, "nothing", [])
            failed += 1
            errors.append(f"GPU {dev}: no map: {exc}")
            continue
        table += window_table(dev, rows, how, steps)
        if not steps:
            continue
        step, count, same = pick(steps, pm_intervals(run, dev), how == "cuda-graph replay")
        key = f"{a.key}.gpu{dev}"
        names = [row["name"] for row in step]
        matches = sum(len(group) == count and [r["name"] for r in group] == names for group in steps)
        meta = {"level": 0, "device": dev, "split": how,
                "selected_group_1based": next(i for i, group in enumerate(steps, 1) if group is step),
                "steps_in_window": len(steps), "cut_by_window": cut, "same_kernel_name_order": matches,
                "selection": ("most frequent kernel count without cut replays (largest in tie), "
                              if how == "cuda-graph replay" else "most frequent kernel count (first in tie), ")
                + "best PM coverage if sampled, upper median span",
                "steps_like_this": same, "steps_like_this_basis": "kernel count only",
                "step_period_us": step_period_us(steps), "kernels": count, "edges": "chain in issue order"}
        if doubts:
            meta["step_in_doubt"] = "; ".join(doubts)
            table.append(f"GPU {dev}: the step is in doubt: {meta['step_in_doubt']}")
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
        attach(doc, dev, attach_pm_window, dev, origin)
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
            attach(doc, int(d["clock_probes"]["device"]), attach_sampled_counters, d["clock_probes"], activity)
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

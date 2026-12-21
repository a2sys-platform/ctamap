"""CUDA graph edges on the GPU: GraphEdgeRecorder + the kernel tracer on torch graphs (stream capture).

    python tests/gpu/graph_edges.py

1. fork / join: GEMM a@b on the capture stream and c@d on a side stream, then their sum; the replay's records get
   their edges from graph.from_cuda_graphs, and the walk takes the branch that ended last.
2. a 300-kernel chain graph: how long reading one graph takes (it happens once, when the graph is instantiated).
3. replay time with the recorder subscribed and after it is closed.
Prints RES lines and GRAPH_EDGES_OK / GRAPH_EDGES_FAIL.
"""
import json
import time

import torch

from ctamap import cupti
from ctamap.graph import Graph, from_cuda_graphs
from ctamap.record import Layout, Slot, fill_unstamped, parse, rebase
from ctamap.walk import walk

ok = True
rec = cupti.GraphEdgeRecorder()
tr = cupti.KernelTracer()
print("RES", json.dumps({"recorder_error": rec.error}))
N = 2048
a, b, c, d = (torch.randn(N, N, device="cuda", dtype=torch.bfloat16) for _ in range(4))
side = torch.cuda.Stream()


def fork_join():
    main = torch.cuda.current_stream()
    side.wait_stream(main)
    with torch.cuda.stream(side):
        x = c @ d
        x = x @ d  # the side branch is the longer one
    y = a @ b
    main.wait_stream(side)
    return x + y


def chain300(v):
    for _ in range(300):
        v = v * 1.0001
    return v


v = torch.randn(1 << 16, device="cuda")
for fn, arg in ((fork_join, None), (chain300, v)):
    for _ in range(2):
        fn() if arg is None else fn(arg)
torch.cuda.synchronize()
g1, g2 = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
t0 = time.perf_counter()
with torch.cuda.graph(g1):
    fork_join()
t1 = time.perf_counter()
with torch.cuda.graph(g2):
    chain300(v)
t2 = time.perf_counter()
print("RES", json.dumps({"capture_ms": {"fork_join": round((t1 - t0) * 1e3, 1), "chain300": round((t2 - t1) * 1e3, 1)},
                         "graphs": [{"graph": x["graph"], "nodes": len(x["nodes"]), "edges": len(x["edges"])}
                                    for x in rec.graphs], "errors": rec.errors}))

tr.collect()
g1.replay()
torch.cuda.synchronize()
rs = sorted(tr.collect(), key=lambda r: r.start)
names = [f"{i}.{r.name[:30]}" for i, r in enumerate(rs)]
g = from_cuda_graphs(names, [r.graph_node_id for r in rs], rec.graphs)
print("RES", json.dumps({"replay": [(n, r.stream, r.graph_node_id, r.start - rs[0].start, r.end - rs[0].start)
                                    for n, r in zip(names, rs)], "edges": g.to_json() if g else None}))
if g is None or len(g.to_json()) != 3:
    ok = False
else:
    lay = Layout(tuple(Slot(n, grid=(1, 1, 1), stamped=False) for n in names))
    st = parse([], lay)
    fill_unstamped(st, {i: (r.start, r.end) for i, r in enumerate(rs)}, 0)
    rebase(st)
    on = sorted({names[s.node] for s in walk(g, st.ctas).segments if s.kind == "work"})
    chain_on = sorted({names[s.node] for s in walk(Graph.chain(names), st.ctas).segments if s.kind == "work"})
    # expected path: from the sum back through the predecessor that ended last (CUDA picks the replay's streams
    # itself, so the branch is told by the edges and the times, not by the capture streams)
    preds = {}
    for a_, b_, _ in g.to_json():
        preds.setdefault(b_, []).append(a_)
    end = {n: r.end for n, r in zip(names, rs)}
    want, cur = {names[-1]}, names[-1]
    while preds.get(cur):
        cur = max(preds[cur], key=end.get)
        want.add(cur)
    print("RES", json.dumps({"path_work": on, "chain_path_work": chain_on, "expected": sorted(want)}))
    ok = ok and set(on) == want and set(chain_on) != want

tr.collect()
g2.replay()
torch.cuda.synchronize()
rs2 = sorted(tr.collect(), key=lambda r: r.start)
g300 = from_cuda_graphs([str(i) for i in range(len(rs2))], [r.graph_node_id for r in rs2], rec.graphs)
print("RES", json.dumps({"chain300_records": len(rs2), "chain300_edges": len(g300.to_json()) if g300 else None}))
ok = ok and g300 is not None and len(g300.to_json()) == len(rs2) - 1
tr.close()


def per_replay(gr, n=300):
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        gr.replay()
    torch.cuda.synchronize()
    return round((time.perf_counter() - t) / n * 1e6, 2)


on_ = [per_replay(g2) for _ in range(5)]
rec.close()
off_ = [per_replay(g2) for _ in range(5)]
print("RES", json.dumps({"chain300_replay_us_recorder_on": on_, "off": off_}))
print("GRAPH_EDGES_OK" if ok else "GRAPH_EDGES_FAIL")

"""Edges of a CUDA graph replay from GraphEdgeRecorder entries (graph.from_cuda_graphs), and the walk over them."""
import json

import pytest

from ctamap.graph import COMPLETION, PROGRAMMATIC, Graph, from_cuda_graphs, node_names
from ctamap.profile_build import graph_edges, level0_map
from ctamap.record import Layout, Slot, fill_unstamped, parse, rebase
from ctamap.walk import walk

G1 = 1 << 32  # the captured graph's ids (graph 1) ...
G2 = 2 << 32  # ... and its instantiated copy's (graph 2), the ids the kernel records carry
# H100 probe (tests/gpu/graph_edges.py): GEMM a@b on the capture stream, GEMM c@d on a side stream, then x + y
FORK_JOIN = {"graph": 1, "nodes": [[G1 + 0, 0], [G1 + 1, 0], [G1 + 2, 0]],
             "edges": [[G1 + 0, G1 + 2, COMPLETION], [G1 + 1, G1 + 2, COMPLETION]]}
NAMES = ["gemm0", "gemm1", "add"]


def test_local_ids_match_the_instantiated_copy():
    g = from_cuda_graphs(NAMES, [G2 + 0, G2 + 1, G2 + 2], [FORK_JOIN])
    assert sorted(g.to_json()) == [["gemm0", "add", COMPLETION], ["gemm1", "add", COMPLETION]]


def test_full_ids_win_over_local_ids():
    other = {"graph": 2, "nodes": [[G2 + 0, 0], [G2 + 1, 0], [G2 + 2, 0]],
             "edges": [[G2 + 0, G2 + 1, COMPLETION], [G2 + 1, G2 + 2, COMPLETION]]}
    g = from_cuda_graphs(NAMES, [G2 + 0, G2 + 1, G2 + 2], [FORK_JOIN, other])
    assert sorted(g.to_json()) == [["gemm0", "gemm1", COMPLETION], ["gemm1", "add", COMPLETION]]


def test_ambiguous_or_unknown_gives_none():
    chain = {"graph": 3, "nodes": [[(3 << 32) + i, 0] for i in range(3)],
             "edges": [[(3 << 32) + 0, (3 << 32) + 1], [(3 << 32) + 1, (3 << 32) + 2]]}
    assert from_cuda_graphs(NAMES, [G2 + 0, G2 + 1, G2 + 2], [FORK_JOIN, chain]) is None  # two shapes, same ids
    assert from_cuda_graphs(NAMES, [G2 + 0, G2 + 1, G2 + 2], []) is None
    assert from_cuda_graphs(NAMES, [0, 0, 0], [FORK_JOIN]) is None  # not a graph replay
    assert from_cuda_graphs(NAMES[:2], [G2 + 0, G2 + 1], [FORK_JOIN]) is None  # a different node set


def test_an_engines_own_graph_settles_what_the_low_bits_cannot(tmp_path):
    """Two graphs of an engine with as many nodes and other edges: the recorder's entries are ambiguous, the engine's
    entry with the running graph's ids is not, and its names are in the map."""
    chain = {"graph": 3, "nodes": [[(3 << 32) + i, 0] for i in range(3)],
             "edges": [[(3 << 32) + 0, (3 << 32) + 1, COMPLETION], [(3 << 32) + 1, (3 << 32) + 2, COMPLETION]]}
    own = {"graph": 2, "nodes": [[G2 + i, 0, n] for i, n in enumerate(("qkv.0", "attention.0", "sum.0"))],
           "edges": [[G2 + 0, G2 + 2, COMPLETION], [G2 + 1, G2 + 2, PROGRAMMATIC]]}
    for name, doc in (("graphs-9.json", {"graphs": [FORK_JOIN, chain]}), ("graphs-9-engine.json", {"source": "engine", "graphs": [own]})):
        (tmp_path / name).write_text(json.dumps({"schema": "ctamap.graphs/1", "pid": 9, **doc}))
    got, ids = graph_edges(tmp_path)[9], [G2 + 0, G2 + 1, G2 + 2]
    assert [g.get("source") for g in got].count("engine") == 1 and len(got) == 3
    assert from_cuda_graphs(NAMES, ids, got[1:]) is None and node_names(ids, got[1:]) is None
    rows = [dict(name=f"gemm{i}", start=1000 * i + 1, end=1000 * i + 900, correlation=1, stream=7 + i % 2, device=0, graph_node=n,
                 grid=[1, 1, 1], block=[1, 1, 1], pid=9) for i, n in enumerate(ids)]
    doc = level0_map(rows, "step", {}, graphs=got)
    assert [n["name"] for n in doc["nodes"]] == ["qkv.0", "attention.0", "sum.0"]
    assert sorted(map(tuple, doc["edges"])) == [("attention.0", "sum.0", PROGRAMMATIC), ("qkv.0", "sum.0", COMPLETION)]
    assert node_names([(5 << 32) + i for i in range(3)], got) is None           # another graph with the same low bits


def test_non_kernel_nodes_are_collapsed():
    # k0 -> memset(type 2) -> k1 ; k0 -event(type 6)-> k2 ; programmatic k1 -> k2
    nodes = [[G1 + 0, 0], [G1 + 1, 2], [G1 + 2, 0], [G1 + 3, 6], [G1 + 4, 0]]
    edges = [[G1 + 0, G1 + 1, COMPLETION], [G1 + 1, G1 + 2, COMPLETION], [G1 + 0, G1 + 3, COMPLETION],
             [G1 + 3, G1 + 4, COMPLETION], [G1 + 2, G1 + 4, PROGRAMMATIC]]
    g = from_cuda_graphs(["k0", "k1", "k2"], [G2 + 0, G2 + 2, G2 + 4], [{"graph": 1, "nodes": nodes, "edges": edges}])
    assert sorted(g.to_json()) == [["k0", "k1", COMPLETION], ["k0", "k2", COMPLETION], ["k1", "k2", PROGRAMMATIC]]


def _walk(graph):
    # the probe's replay (ns): gemm0 0..25440 (stream 7), gemm1 12608..48320 (stream 142), add 50048..56896
    times = {0: (0, 25440), 1: (12608, 48320), 2: (50048, 56896)}
    lay = Layout(tuple(Slot(n, grid=(1, 1, 1), stamped=False) for n in NAMES))
    st = parse([], lay)
    fill_unstamped(st, times, 0)
    rebase(st)
    return walk(graph, st.ctas)


def test_walk_follows_the_branch_that_ended_last():
    p = _walk(from_cuda_graphs(NAMES, [G2 + 0, G2 + 1, G2 + 2], [FORK_JOIN]))
    on = {s.node for s in p.segments if s.kind == "work"}
    assert on == {1, 2}  # gemm1 (the side stream, ended last) and add; gemm0 overlapped, off the path
    c = _walk(Graph.chain(NAMES))  # the chain charges gemm0 as gemm1's producer: a different split
    assert {s.node for s in c.segments if s.kind == "work"} != on


def _engine(edges, names=("a", "b", "c"), ids=(G2, G2 + 1, G2 + 2)):
    return {"graph": 2, "source": "engine", "nodes": [[i, 0, n] for i, n in zip(ids, names)], "edges": edges}


@pytest.mark.parametrize("edges, why", [
    ([[0, 2, "completion"]], "not both are nodes"),  # the ids of the graph it was made from
    ([[G2, G2 + 1, "completion"], [G2 + 1, G2, "completion"]], "cycle"),
    ([[G2, G2 + 1, "soft"]], "kind"),
])
def test_an_engines_edges_that_cannot_be_right_are_refused(edges, why):
    with pytest.raises(ValueError, match=why):
        from_cuda_graphs(NAMES, [G2, G2 + 1, G2 + 2], [_engine(edges)])


def test_an_engines_edges_must_be_those_cuda_recorded():
    """Without this an engine that forgot its edges gets a map without dependencies."""
    full = {"graph": 2, "nodes": [[G2 + i, 0] for i in range(3)], "edges": [[G2, G2 + 2], [G2 + 1, G2 + 2]]}
    for recorded in (FORK_JOIN, full):
        with pytest.raises(ValueError, match="not those CUDA recorded"):
            from_cuda_graphs(NAMES, [G2, G2 + 1, G2 + 2], [recorded, _engine([])])


def test_an_engine_that_says_two_things_is_refused():
    one, two = _engine([]), _engine([[G2, G2 + 1, "completion"]])
    ids = [G2, G2 + 1, G2 + 2]
    with pytest.raises(ValueError, match="twice with different edges"):
        from_cuda_graphs(NAMES, ids, [one, two])
    with pytest.raises(ValueError, match="same name"):
        node_names(ids, [_engine([], ("a", "a", "c"))])
    with pytest.raises(ValueError, match="different names"):
        node_names(ids, [one, _engine([], ("a", "b", "d"))])


def test_the_map_says_who_vouches_for_an_engines_edges():
    ids = [G2, G2 + 1, G2 + 2]
    edges = [[G2, G2 + 2, COMPLETION], [G2 + 1, G2 + 2, COMPLETION]]
    assert from_cuda_graphs(NAMES, ids, [_engine(edges)]).source.endswith("not recorded by CUDA")
    assert from_cuda_graphs(NAMES, ids, [_engine(edges), FORK_JOIN]).source.endswith("as CUDA recorded them")
    assert from_cuda_graphs(NAMES, ids, [FORK_JOIN]).source == ""
    early = dict(FORK_JOIN, edges=[[a, b, PROGRAMMATIC] for a, b, *_ in FORK_JOIN["edges"]])
    with pytest.raises(ValueError, match="not those CUDA recorded"):  # CUDA knows the kind here, and it differs
        from_cuda_graphs(NAMES, ids, [_engine(edges), early])

"""Producer -> consumer edges between the launches of a step, without any graph IR.

The walk needs, for each launch, the launches whose completion (or, for a PDL consumer, whose release) it waits for.
Three ways to state them, from the least to the most work:

1. ``Graph.chain(names)``: one stream, launches in issue order. A kernel on a stream starts after the previous kernel
   on the same stream completes (with programmatic dependent launch, PDL, it may start early and wait in-kernel; the
   walk sees that from the stamps, the edge is the same). Pass this explicitly for a known serial stream.
2. ``Graph.from_streams(launches, waits)``: several streams. ``launches`` = [(name, stream), ...] in issue order;
   each launch depends on the previous launch on its stream, plus every ``waits`` edge (src, dst) you add for an
   event recorded after src and waited before dst (``cudaStreamWaitEvent``), or a CUDA graph dependency.
3. ``Graph(names)`` + ``edge(src, dst)``: explicit edges, e.g. from your own graph builder or from
   ``cudaGraphGetEdges`` of a captured graph.

Edge kind ``completion`` or ``programmatic`` is recorded for the reader; the walk treats both the same way (a resident
consumer that waited before the producer finished is charged "producer still working" either way).
"""
from __future__ import annotations

from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter
from typing import Iterable, Mapping, Optional, Sequence

COMPLETION, PROGRAMMATIC = "completion", "programmatic"


@dataclass(frozen=True)
class Edge:
    src: int
    dst: int
    kind: str = COMPLETION


class Graph:
    def __init__(self, names: Sequence[str]):
        self.names = list(names)
        if len(set(self.names)) != len(self.names):
            raise ValueError("node names must be unique")
        self._idx = {n: i for i, n in enumerate(self.names)}
        self._preds: list = [[] for _ in self.names]
        self._edges: dict = {}
        self.source = ""  # where the edges of a CUDA graph came from, when an engine gave them

    @property
    def n(self) -> int:
        return len(self.names)

    def name(self, i: int) -> str:
        return self.names[i]

    def index(self, name) -> int:
        if isinstance(name, int):
            if not 0 <= name < self.n:
                raise ValueError(f"node index {name} outside [0, {self.n})")
            return name
        if name not in self._idx:
            raise KeyError(f"no node {name!r}")
        return self._idx[name]

    def edge(self, src, dst, kind: str = COMPLETION) -> "Graph":
        a, b = self.index(src), self.index(dst)
        if a == b:
            raise ValueError("self edge")
        if kind not in (COMPLETION, PROGRAMMATIC):
            raise ValueError(f"edge kind {kind!r}")
        if (a, b) not in self._edges:
            e = Edge(a, b, kind)
            self._edges[(a, b)] = e
            self._preds[b].append(e)
        return self

    def preds(self, j: int) -> list:
        return list(self._preds[j])

    @property
    def edges(self) -> list:
        return list(self._edges.values())

    # ------------------------------------------------------------------ constructors
    @classmethod
    def chain(cls, names: Sequence[str], programmatic: Iterable[str] = ()) -> "Graph":
        """One stream: each launch waits for the previous one. ``programmatic``: names of launches that start early
        through PDL (recorded as edge kind only)."""
        g = cls(names)
        pdl = set(programmatic)
        for a, b in zip(g.names, g.names[1:]):
            g.edge(a, b, PROGRAMMATIC if b in pdl else COMPLETION)
        return g

    @classmethod
    def from_streams(cls, launches: Sequence[tuple], waits: Iterable[tuple] = (),
                     programmatic: Iterable[str] = ()) -> "Graph":
        """``launches``: [(name, stream id), ...] in issue order; ``waits``: [(src, dst), ...] cross-stream
        dependencies (an event recorded after src and waited for before dst)."""
        g = cls([n for n, _ in launches])
        pdl = set(programmatic)
        last: dict = {}
        for name, stream in launches:
            if stream in last:
                g.edge(last[stream], name, PROGRAMMATIC if name in pdl else COMPLETION)
            last[stream] = name
        for a, b in waits:
            if g.index(a) >= g.index(b):
                raise ValueError(f"wait {a} -> {b}: the producer must be issued before the consumer")
            g.edge(a, b)
        return g

    def to_json(self) -> list:
        return [[self.names[e.src], self.names[e.dst], e.kind] for e in self.edges]

    @classmethod
    def from_json(cls, names: Sequence[str], edges: Sequence) -> "Graph":
        g = cls(names)
        for e in edges:
            g.edge(e[0], e[1], e[2] if len(e) > 2 else COMPLETION)
        return g


def infer(names: Sequence[str], edges: Optional[Sequence] = None, streams: Optional[Mapping[str, int]] = None) -> Graph:
    """Use explicit edges or a complete single-stream declaration; never invent dependencies."""
    if edges is not None:
        return Graph.from_json(names, edges)
    if streams is not None:
        if any(n not in streams for n in names):
            raise ValueError("stream declaration must include every launch")
        if len({streams[n] for n in names}) > 1:
            raise ValueError("multiple streams require explicit dependency edges")
        return Graph.from_streams([(n, streams[n]) for n in names])
    if len(names) > 1:
        raise ValueError("multiple launches require explicit dependency edges or a single-stream declaration")
    return Graph(names)


KERNEL_NODE = 0  # CUgraphNodeType CU_GRAPH_NODE_TYPE_KERNEL
_LOCAL = 0xFFFFFFFF


def _kernel_edges(graph: Mapping) -> set:
    """Edges between the kernel nodes of one recorded CUDA graph (``cupti.GraphEdgeRecorder`` entry): an edge through
    non-kernel nodes (memcpy, memset, event, empty) joins the kernels on either side; programmatic only if every edge
    on the way is."""
    kind = {int(n[0]): int(n[1]) for n in graph["nodes"]}
    succ: dict = {}
    for e in graph["edges"]:
        succ.setdefault(int(e[0]), []).append((int(e[1]), e[2] if len(e) > 2 else COMPLETION))
    out = set()
    for src in kind:
        if kind[src] != KERNEL_NODE:
            continue
        stack, seen = [(d, k) for d, k in succ.get(src, [])], set()
        while stack:
            dst, k = stack.pop()
            if (dst, k) in seen:
                continue
            seen.add((dst, k))
            if kind.get(dst) == KERNEL_NODE:
                out.add((src, dst, k))
            else:
                stack += [(d, k if k2 == PROGRAMMATIC else COMPLETION) for d, k2 in succ.get(dst, [])]
    # a pair reached both ways is a completion edge
    return {(a, b, k) for a, b, k in out if k == COMPLETION or (a, b, COMPLETION) not in out}


def node_names(node_ids: Sequence[int], graphs: Sequence[Mapping]) -> Optional[list]:
    """The names an engine gave its graph nodes, in the order of ``node_ids``, or None. An engine that builds its graph
    itself knows them and writes a third entry per node (docs/collecting.md "An engine that builds its own graphs").
    Only full ids count: the low 32 bits also fit another graph with as many nodes."""
    want = {int(n) for n in node_ids}
    found = []
    for gr in graphs:
        named = {int(n[0]): str(n[2]) for n in gr["nodes"]
                 if int(n[1]) == KERNEL_NODE and len(n) > 2 and str(n[2]).strip()}
        if named.keys() == want and len(want) == len(node_ids):
            if len(set(named.values())) != len(named):
                raise ValueError("the engine gave two nodes of this graph the same name")
            found.append([named[int(n)] for n in node_ids])
    if any(x != found[0] for x in found):
        raise ValueError("the engine gave this graph twice with different names")
    return found[0] if found else None


def _low(n) -> int:
    return int(n) & _LOCAL


def _kernels(graph: Mapping, key) -> set:
    return {key(n[0]) for n in graph["nodes"] if int(n[1]) == KERNEL_NODE}


def _check_edges(graph: Mapping) -> None:
    """A wrong id in an engine's file would silently drop its edge, and a cycle gives a path that means nothing."""
    nodes = {int(n[0]) for n in graph["nodes"]}
    before: dict = {n: set() for n in nodes}
    for e in graph["edges"]:
        a, b = int(e[0]), int(e[1])
        if a not in nodes or b not in nodes:
            raise ValueError(f"the engine gave an edge {a} -> {b}, but not both are nodes of that graph")
        if len(e) > 2 and e[2] not in (COMPLETION, PROGRAMMATIC):
            raise ValueError(f"the engine gave an edge of kind {e[2]!r}")
        before[b].add(a)
    try:
        list(TopologicalSorter(before).static_order())
    except CycleError:
        raise ValueError("the engine gave edges that form a cycle") from None


def from_cuda_graphs(names: Sequence[str], node_ids: Sequence[int], graphs: Sequence[Mapping]) -> Optional[Graph]:
    """The edges of a CUDA graph replay, or None when they cannot be told.

    ``names[i]`` is the launch of kernel record i of one replay, ``node_ids[i]`` its CUPTI graph node id
    (``KernelRec.graph_node_id``); ``graphs`` the entries ``cupti.GraphEdgeRecorder`` wrote (node ids and edges of
    every graph the process created or instantiated). A recorded graph matches when its kernel nodes are exactly the
    replay's nodes: by full id first, else by the id's low 32 bits (CUPTI gives the instantiated copy of a graph new
    ids with the same local part). Several matches with different edges: None (no dependency evidence).

    An entry with ``"source": "engine"`` is the engine's own statement about the running graph: it counts by full id only
    and settles what the low bits leave open. ValueError when its edges cannot be right, or when CUDA's own record of
    that graph has others."""
    if not node_ids or any(not n for n in node_ids) or len(set(node_ids)) != len(node_ids):
        return None
    ids = {int(n) for n in node_ids}
    told = [g for g in graphs if g.get("source") == "engine" and _kernels(g, int) == ids]
    recorded = [g for g in graphs if g.get("source") != "engine"]
    if told:
        for g in told:
            _check_edges(g)
        edges = {frozenset(_kernel_edges(g)) for g in told}
        if len(edges) > 1:
            raise ValueError("the engine gave this graph twice with different edges")
        mine = next(iter(edges))
        checked = "not recorded by CUDA"
        for key in (int, _low):
            want = {key(n) for n in ids}
            seen = [{(key(a), key(b)): k for a, b, k in _kernel_edges(g)} for g in recorded
                    if len(want) == len(ids) and _kernels(g, key) == want]
            told_kinds = {(key(a), key(b)): k for a, b, k in mine}
            # older drivers do not report the kind and give completion for every edge
            if seen and not any(r == told_kinds or r.keys() == told_kinds.keys() and PROGRAMMATIC not in r.values()
                                for r in seen):
                raise ValueError("the edges the engine gave for this graph are not those CUDA recorded")
            if seen:
                checked = ("as CUDA recorded them" if len({frozenset(r.items()) for r in seen}) == 1
                           else "one of several graphs CUDA recorded with these nodes")
                break
        recorded = told
    graphs = recorded
    for key in (int, _low):
        want = {key(n) for n in node_ids}
        if len(want) != len(node_ids):
            continue
        found = set()
        for gr in graphs:
            kern = {key(n[0]) for n in gr["nodes"] if int(n[1]) == KERNEL_NODE}
            if kern == want:
                found.add(frozenset((key(a), key(b), k) for a, b, k in _kernel_edges(gr)))
        if len(found) == 1:
            idx = {key(n): i for i, n in enumerate(node_ids)}
            g = Graph(names)
            for a, b, k in sorted(next(iter(found)), key=lambda e: (idx[e[1]], idx[e[0]])):
                g.edge(names[idx[a]], names[idx[b]], k)
            if told:
                g.source = f"given by the engine, {checked}"
            return g
        if len(found) > 1:
            return None
    return None

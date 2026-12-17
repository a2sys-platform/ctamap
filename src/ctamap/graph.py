"""Producer -> consumer edges between the launches of a step, without any graph IR.

The walk needs, for each launch, the launches whose completion (or, for a PDL consumer, whose release) it waits for.
Three ways to state them, from the least to the most work:

1. ``Graph.chain(names)``: one stream, launches in issue order. A kernel on a stream starts after the previous kernel
   on the same stream completes (with programmatic dependent launch, PDL, it may start early and wait in-kernel; the
   walk sees that from the stamps, the edge is the same). This is what you get from ``Session`` by default.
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

    @property
    def n(self) -> int:
        return len(self.names)

    def name(self, i: int) -> str:
        return self.names[i]

    def index(self, name) -> int:
        if isinstance(name, int):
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
    """The graph a map is walked over: explicit ``edges`` if given, else from ``streams`` (name -> stream), else a
    chain in issue order."""
    if edges is not None:
        return Graph.from_json(names, edges)
    if streams:
        return Graph.from_streams([(n, streams.get(n, 0)) for n in names])
    return Graph.chain(names)

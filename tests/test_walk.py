"""The backward walk: wait classes, slot waits, graphs without an IR (ported from the engine's tests, extended)."""
import pytest
import synth

from ctamap.graph import Graph
from ctamap.record import Layout, Slot, parse
from ctamap.walk import ctas_from_map, walk

LAY2 = Layout((Slot("a", grid=(2,), fmt="cta1"), Slot("b", grid=(2,), fmt="cta1")))


def st(rows, lay=LAY2):
    return parse(synth.cta1(lay, rows), lay)


def test_completion_handoff():
    rows = {(0, 0): (0, 0, 0, 400, 1000), (0, 1): (1, 0, 0, 300, 800),
            (1, 0): (2, 1600, 1610, 1800, 2000), (1, 1): (3, 1500, 1505, 1700, 1900)}
    p = walk(Graph.chain(["a", "b"]), st(rows).ctas)
    assert [(s.kind, s.node, s.cta) for s in p.segments] == [("work", 0, 0), ("handoff", 1, 0), ("work", 1, 0)]
    assert p.totals["handoff"] == 610 and p.totals["work"] == 1000 + 390
    assert sum(s.end - s.start for s in p.segments) == pytest.approx(p.span) == 2000


def test_pdl_producer_still_working_then_handoff():
    rows = {(0, 0): (0, 0, 0, 400, 1000), (0, 1): (1, 0, 0, 300, 800),
            (1, 0): (2, 200, 1100, 1300, 1500), (1, 1): (3, 210, 1090, 1200, 1400)}
    p = walk(Graph.chain(["a", "b"], programmatic=["b"]), st(rows).ctas)
    h = [s for s in p.segments if s.kind == "handoff"]
    assert len(h) == 1 and (h[0].start, h[0].end) == (1000, 1100) and h[0].wait_producer == 800
    assert h[0].producer == (0, 0) and p.totals["wait_producer"] == 800
    assert sum(s.end - s.start for s in p.segments) == pytest.approx(p.span)


def test_sm_slot_wait_within_a_node():
    lay = Layout((Slot("a", grid=(1,), fmt="cta1"), Slot("b", grid=(3,), fmt="cta1")))
    rows = {(0, 0): (0, 0, 0, 50, 100), (1, 0): (5, 200, 210, 600, 700), (1, 1): (6, 200, 210, 600, 650),
            (1, 2): (5, 900, 905, 1100, 1200)}
    s = st(rows, lay)
    p = walk(Graph.chain(["a", "b"]), s.ctas, slot_gap_ns=500)
    assert [(x.kind, x.node, x.cta) for x in p.segments] == [("work", 0, 0), ("handoff", 1, 0), ("work", 1, 0),
                                                             ("slot", 1, 2), ("work", 1, 2)]
    assert (p.segments[3].start, p.segments[3].end, p.segments[3].producer) == (700, 905, (1, 0))
    assert [x.kind for x in walk(Graph.chain(["a", "b"]), s.ctas, slot_gap_ns=100).segments] == ["work", "handoff",
                                                                                                  "work"]


def test_launch_segment_and_empty():
    lay = Layout((Slot("a", grid=(1,), fmt="cta1"),))
    p = walk(Graph(["a"]), st({(0, 0): (0, 0, 50, 0, 100)}, lay).ctas)
    assert [(s.kind, s.start, s.end) for s in p.segments] == [("launch", 0, 50), ("work", 50, 100)]
    assert walk(Graph(["a"]), [[]]).segments == []
    with pytest.raises(ValueError):
        walk(Graph(["a", "b"]), [[]])


def test_two_streams_binding_producer_is_the_last_to_end():
    lay = Layout(tuple(Slot(n, grid=(1,), fmt="cta1") for n in ("x", "y", "z")))
    rows = {(0, 0): (0, 0, 0, 0, 500), (1, 0): (1, 0, 0, 0, 900), (2, 0): (2, 950, 960, 0, 1200)}
    g = Graph.from_streams([("x", 0), ("y", 1), ("z", 0)], waits=[("y", "z")])
    assert sorted((e.src, e.dst) for e in g.edges) == [(0, 2), (1, 2)]
    p = walk(g, st(rows, lay).ctas)
    assert [(s.kind, s.node) for s in p.segments] == [("work", 1), ("handoff", 2), ("work", 2)]
    # without the cross-stream wait, z's producer is x only: the walk says z waited for its launch after x
    p2 = walk(Graph.from_streams([("x", 0), ("y", 1), ("z", 0)]), st(rows, lay).ctas)
    assert [(s.kind, s.node) for s in p2.segments][:2] == [("work", 0), ("handoff", 2)]


def test_graph_api():
    g = Graph(["a", "b", "c"]).edge("a", "c").edge("b", "c", "programmatic")
    assert [(e.src, e.kind) for e in g.preds(2)] == [(0, "completion"), (1, "programmatic")]
    assert Graph.from_json(g.names, g.to_json()).to_json() == g.to_json()
    with pytest.raises(ValueError):
        g.edge("a", "a")
    with pytest.raises(KeyError):
        g.edge("a", "zz")
    with pytest.raises(ValueError):
        Graph.from_streams([("x", 0), ("y", 1)], waits=[("y", "x")])


def test_ctas_from_map_roundtrip():
    m = {"nodes": [{"name": "a", "ctas": [[0, 1, 0.0, 0.5, None, 1.0]]}, {"name": "b", "ctas": []}]}
    cs = ctas_from_map(m)
    assert cs[0][0].w == 500.0 and cs[0][0].m is None and cs[1] == []

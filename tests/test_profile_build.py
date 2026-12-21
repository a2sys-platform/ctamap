"""Level-0 maps must not invent dependencies between independent CUDA streams."""
import pytest
from ctamap.profile_build import level0_map, pick, span_ns


def kernel(name, stream, start, end):
    return dict(name=name, stream=stream, start=start, end=end, device=0,
                correlation=1, graph_node=0, grid=[1, 1, 1], block=[32, 1, 1])


def test_missing_multistream_dependencies_are_refused():
    # A slow producer on stream 1 overlaps a short independent kernel on stream 2.
    # A synthetic chain would claim that the short kernel depends on the long one.
    with pytest.raises(ValueError, match="multiple CUDA streams without graph edges"):
        level0_map([kernel("slow", 1, 1000, 10000), kernel("short", 2, 2000, 3000)], "step", {})


def test_single_stream_map_keeps_device_and_stream_identity():
    doc = level0_map([kernel("a", 7, 1000, 2000), kernel("b", 7, 2500, 3000)], "step", {})
    assert doc["span_us"] == 2
    assert len(doc["edges"]) == 1
    assert all(n["stream"] == 7 and n["device"] == 0 for n in doc["nodes"])
    assert all(s["end"] >= s["start"] for s in doc["path"])


def test_graph_launch_stream_is_not_a_serial_dependency():
    rows = [dict(kernel('slow', 7, 1000, 10000), graph_node=1),
            dict(kernel('short', 7, 2000, 3000), graph_node=2)]
    with pytest.raises(ValueError, match='missing or ambiguous graph dependencies'):
        level0_map(rows, 'step', {})
    doc = level0_map(rows, 'step', {}, graphs=[{'nodes': [[1, 0], [2, 0]], 'edges': []}])
    assert doc['edges'] == []
    assert doc['span_us'] == 9


def test_representative_parallel_step_uses_last_completion_not_last_start():
    steps = [[kernel('slow', 1, 0, end), kernel('short', 2, 1, short_end)]
             for end, short_end in [(100, 2), (50, 4), (10, 3)]]
    assert span_ns(steps[0]) == 100
    chosen, count, repetitions = pick(steps)
    assert chosen is steps[1]
    assert (count, repetitions) == (2, 3)

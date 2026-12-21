"""Level-0 maps must not invent dependencies between independent CUDA streams."""
import pytest
from ctamap.profile_build import level0_map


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

import pytest
from ctamap import native_inject
from ctamap.cupti import GraphEdgeRecorder


def test_native_environment_uses_cuda_entry_point_without_python_hook(monkeypatch):
    monkeypatch.setattr(native_inject, 'build', lambda: '/installed/ctamap/inject.so')
    env = native_inject.child_env('/capture', {'PATH':'/bin','PYTHONPATH':'/engine'})
    assert env['CUDA_INJECTION64_PATH'] == '/installed/ctamap/inject.so'
    assert env['PYTHONPATH'] == '/engine'
    assert env['CTAMAP_RUN_DIR'] == '/capture'


def test_native_does_not_replace_an_existing_collector():
    with pytest.raises(RuntimeError, match='another collector'):
        native_inject.child_env('/capture', {'CUDA_INJECTION64_PATH':'/other.so'})


def test_resource_graph_callbacks_match_cupti_header():
    # CUPTI API 26: 10 is GRAPH_DESTROY_STARTING, not GRAPH_CLONED.
    assert (GraphEdgeRecorder._GRAPH_CLONED, GraphEdgeRecorder._GRAPHEXEC_CREATED) == (11, 18)

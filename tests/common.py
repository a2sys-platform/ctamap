"""A small map used by several tests: 1000 µs step with an opaque kernel, a phased kernel, a comm kernel."""
import copy

BASE = ["start", "waited", "main", "end"]


def seg(kind, node, cta, a, b, **kw):
    return {"kind": kind, "node": node, "cta": cta, "start": a, "end": b, **kw}


def small_map():
    nodes = [
        {"name": "l0.gemm", "kind": "big_gemm", "grid": [2, 1, 1], "phases": BASE,
         "ctas": [[0, 0, 0.0, 10.0, 50.0, 310.0], [1, 1, 0.0, 10.0, 40.0, 300.0]],
         "warps": {"0": [[0, "wg0", 0.0, 10.0, 50.0, 310.0], [4, "tma_load", 0.0, 5.0, 20.0, 200.0]]},
         "roles": ["tma_load"]},
        {"name": "l0.attn", "kind": "attn", "grid": [1, 1, 1], "phases": BASE + ["pages", "combine"],
         "ctas": [[0, 2, 300.0, 320.0, None, 520.0]],
         "warps": {"0": [[0, "wg0", 300.0, 320.0, None, 520.0, 400.0, 500.0]]}, "roles": []},
        {"name": "l0.ar", "kind": "allreduce_x", "grid": [1, 1, 1], "phases": BASE + ["sent"],
         "ctas": [[0, 3, 520.0, 530.0, None, 630.0]]},
        {"name": "l0.small", "kind": "small", "grid": [1, 1, 1], "phases": BASE,
         "ctas": [[0, 4, 700.0, 700.0, None, 740.0]]},
        {"name": "l1.gemm", "kind": "big_gemm", "grid": [1, 1, 1], "phases": BASE,
         "ctas": [[0, 5, 740.0, 750.0, None, 1000.0]]},
    ]
    path = [seg("work", "l0.gemm", 0, 10.0, 310.0), seg("handoff", "l0.attn", 0, 310.0, 320.0,
                                                          producer=["l0.gemm", 0], wait_producer=10.0),
            seg("work", "l0.attn", 0, 320.0, 520.0), seg("work", "l0.ar", 0, 530.0, 630.0),
            seg("handoff", "l0.small", 0, 630.0, 700.0, producer=["l0.ar", 0]),
            seg("work", "l0.small", 0, 700.0, 740.0), seg("work", "l1.gemm", 0, 750.0, 1000.0)]
    m = {"schema": "ctamap.map/1", "unit": "us", "meta": {"key": "t"}, "span_us": 1000.0, "timer_resolution_ns": 32,
         "missing_records": 0, "columns": ["cta", "sm", "start", "waited", "main", "end"], "nodes": nodes,
         "path": path, "edges": [["l0.gemm", "l0.attn", "completion"], ["l0.attn", "l0.ar", "completion"],
                                 ["l0.ar", "l0.small", "completion"], ["l0.small", "l1.gemm", "completion"]],
         "totals_us": {"work": 890.0, "handoff": 80.0, "wait_producer": 10.0},
         "by_kind_us": {"big_gemm": {"work": 550.0}, "attn": {"work": 200.0, "handoff": 10.0, "wait_producer": 10.0},
                        "allreduce_x": {"work": 100.0}, "small": {"work": 40.0, "handoff": 70.0}}}
    return copy.deepcopy(m)

"""ctamap: per-CTA maps of GPU kernel steps (the per-CTA map of the µSmith paper, Appendix H), runtime-agnostic.

Core (CPU, numpy only): ``record`` (buffer layout + parser), ``graph`` (edges without a graph IR), ``walk`` (critical
path), ``clocks`` (multi-GPU alignment), ``mapjson`` (the map document), ``info`` / ``summary`` / ``diff`` / ``store``
(reading maps), ``view`` / ``perfetto`` / ``png`` (output). GPU side (optional deps): ``session`` (torch buffers),
``nvrtc`` (compile + launch both builds with cuda-python), ``cupti`` (kernel intervals), ``counters`` (PM sampling),
``codegen`` (register / occupancy delta). Adapters for other runtimes live in ``ctamap.adapters``.
"""
from .graph import Graph  # noqa: F401
from .record import Layout, Slot, parse  # noqa: F401

__version__ = "0.1.0"


def __getattr__(name):  # GPU-side classes import torch / cuda-python lazily
    if name == "Session":
        from .session import Session

        return Session
    raise AttributeError(name)

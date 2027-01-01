"""The Python API on the GPU side (needs torch): allocate the stamp buffer, hand each stamped launch its slice,
collect the records after a launch sequence or a CUDA-graph replay, and build the map.

    from ctamap import Session, Slot, Graph

    s = Session([Slot("load", grid=(132,), warps=8, phases=("tile", "mma"), roles=("loader", "compute")),
                 Slot("scale", grid=(64,), stamped=False)],     # runs its normal build: CUPTI interval only
                device="cuda:0")
    s.zero()                                   # before the launches you want to map
    k_load.launch(grid, block, [..., ptr(s.ptr("load"))])
    k_scale.launch(...)
    torch.cuda.synchronize()
    m = s.build(graph=Graph.chain(s.layout.names), cupti=...)     # the map document

CUDA graphs: capture the launches with the same pointers; every replay overwrites the records, so ``collect()``
after a replay returns that replay. Zero the buffer before the replay you map if some marks are conditional (a value a
replay did not write keeps the previous replay's; the parser drops values outside the warp's own window).
"""
from __future__ import annotations

from typing import Mapping, Optional, Sequence

from . import passes
from .build import build_map
from .graph import Graph
from .record import Layout, Slot, parse


class Session:
    def __init__(self, slots: Sequence[Slot], device="cuda", align_words: int = 16):
        import torch  # noqa: PLC0415

        self.torch = torch
        self.layout = Layout(tuple(map(passes.slot, slots)), align_words)  # `ctamap pair` runs one pass at a time
        self._dropped = {a.name for a, b in zip(slots, self.layout.slots) if a.stamped and not b.stamped}
        self.device = torch.device(device)
        self.buf = torch.zeros(max(self.layout.words, 1), dtype=torch.int64, device=self.device)
        self._off = dict(zip(self.layout.names, self.layout.offsets))

    def ptr(self, name: str) -> int:
        """Device address of ``name``'s records (pass it as the stamped kernel's last argument)."""
        sl = self.layout.slots[self.layout.index(name)]
        if name in self._dropped:
            return 0  # the normal pass: Kernel.launch leaves this argument out
        if not sl.stamped:
            raise ValueError(f"{name} is not stamped (Slot(stamped=False)): launch its normal build without a pointer")
        return int(self.buf.data_ptr()) + 8 * self._off[name]

    def view(self, name: str):
        j = self.layout.index(name)
        o = self._off[name]
        return self.buf[o:o + self.layout.node_words(j)]

    def zero(self) -> None:
        self.buf.zero_()

    def raw(self) -> list:
        """The buffer's words (synchronizes)."""
        return self.buf.cpu().tolist()

    def collect(self, offset_ns: float = 0.0):
        return parse(self.raw(), self.layout, offset_ns=offset_ns)

    def build(self, graph: Optional[Graph] = None, raw: Optional[Sequence[int]] = None, **kw) -> dict:
        """The map of the last launches (``kw``: ``build.build_map`` arguments: cupti, counters, perturbation, meta,
        comm, kinds)."""
        return build_map(self.layout, raw if raw is not None else self.raw(), graph, **kw)

    def save_raw(self, path: str, raw: Optional[Sequence[int]] = None, extra: Optional[Mapping] = None) -> None:
        """Raw words + layout as JSON (``ctamap build --raw`` reads it): for building the map elsewhere.
        In the normal pass of ``ctamap pair`` there are no records: only ``extra`` and the layout are written, so that
        the input can be compared."""
        if self._dropped:
            raw = []
        self.layout.save_raw(path, raw if raw is not None else self.raw(), extra)

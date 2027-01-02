"""Which capture of `ctamap pair` this process runs: the program's kernels are built for it.

``ctamap pair`` runs the same command once per capture with ``CTAMAP_PASS`` set:

- ``normal``: no marks, the build that ships. The reference for both overheads.
- ``light``: Level 1, one writer per CTA (the slot's writers, if it names some). Its kernel times are the ones to read.
- ``ordered``: every mark of the source. Slower; only its phase shares are used.

``nvrtc.Kernel.build(stamped=True)`` and ``Session`` follow it by themselves. A program with its own compiler passes
``macros(warps)`` to it and ``slot(...)`` to ``Layout``, and appends the stamp pointer only if ``macros`` is not empty.
Without ``CTAMAP_PASS`` nothing changes.
"""

from __future__ import annotations

import os
from dataclasses import replace
from typing import Optional, Sequence

from .record import Slot

ENV = "CTAMAP_PASS"
PASSES = ("normal", "light", "ordered")


def current() -> Optional[str]:
    which = os.environ.get(ENV) or None
    if which is not None and which not in PASSES:
        raise ValueError(f"{ENV}={which}: one of {', '.join(PASSES)}")
    return which


def macros(warps: Optional[int] = None, writers: Sequence[int] = ()) -> dict:
    """Macros for the stamped build of a kernel. Empty in the normal pass: build without marks. Default: one writer per
    CTA, warp 0. ``writers``: these warps, one per role. ``warps``: warps 0..n-1, for the kernel under study.
    Values are plain: on an nvcc command line a comma in a -D value is written ``\\,``."""
    if warps is not None and writers:
        raise ValueError("give writers or warps, not both")
    if warps is None:
        who = {"CTAMAP_WRITERS": ",".join(str(int(w)) for w in writers or (0,))}
    else:
        who = {"CTAMAP_WARPS": int(warps)}
    which = current()
    if which == "normal":
        return {}
    if which == "light":
        return {"CTAMAP": 1, "CTAMAP_LEVEL": 1,
                **(who if warps is None else {"CTAMAP_WARPS": 1, "CTAMAP_GUARD": 1})}
    return {"CTAMAP": 1, **who}


def slot(s: Slot) -> Slot:
    """The slot as this pass records it."""
    which = current()
    if which == "normal" and s.stamped:
        return replace(s, stamped=False, flow=None, cta_jobs=())
    if which == "light" and s.stamped:
        return replace(s, flow=None) if s.writers else replace(s, warps=1, flow=None)
    return s

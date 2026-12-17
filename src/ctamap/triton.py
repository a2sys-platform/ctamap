"""Stamps for Triton kernels: the CTA-level record (format ``cta1``, Level 1): start, waited, main, end per CTA.

Triton has no warp-level control, so roles and named phases (Levels 2-3) are not available here. A stampable kernel
ends its parameters with ``stamp, STAMP: tl.constexpr`` and wraps every call in ``if STAMP:``; with ``STAMP=False``
(the default) the blocks vanish at compile time and the normal build is unchanged::

    @triton.jit
    def k(x_ptr, ..., stamp, STAMP: tl.constexpr):
        if STAMP:
            st_g0 = ctt.now(); st_c0 = ctt.clk()
        ...                                    # tl.extra.cuda.gdc_wait() here for a PDL consumer
        if STAMP:
            st_g1 = ctt.now(); st_c1 = ctt.clk()
        ...
        if STAMP:
            st_g2 = ctt.now_after(acc_sum); st_c2 = ctt.clk_after(acc_sum)    # after the main loads (optional)
        ...
        if STAMP:
            ctt.write(stamp, st_g0, st_c0, st_g1, st_c1, st_g2, st_c2)       # last statement

Host side: ``Slot(name, grid=..., fmt="cta1")``; pass ``stamp=sess.view(name)`` (the launch's int64 slice) and
``STAMP=True``. For the normal build pass any int64 tensor (e.g. a 1-element dummy) and ``STAMP=False``: the code is
the uninstrumented kernel's, only the unused pointer parameter remains (Triton does not accept ``None`` for it).
"""
from __future__ import annotations

import triton
import triton.language as tl

SLOTS = 16
_SLOTS = tl.constexpr(SLOTS)


@triton.jit
def now():
    return tl.inline_asm_elementwise("mov.u64 $0, %globaltimer;", "=l", [], dtype=tl.int64, is_pure=False, pack=1)


@triton.jit
def clk():
    return tl.inline_asm_elementwise("mov.u64 $0, %clock64;", "=l", [], dtype=tl.int64, is_pure=False, pack=1)


@triton.jit
def now_after(dep):
    """%globaltimer read that cannot move above the computation of ``dep`` (a scalar)."""
    bits = dep.to(tl.float32).to(tl.int32, bitcast=True)
    return tl.inline_asm_elementwise(
        "{ .reg .pred p; setp.ne.b32 p, $1, 2143289345; @p mov.u64 $0, %globaltimer; @!p mov.u64 $0, 0; }",
        "=l,r", [bits], dtype=tl.int64, is_pure=False, pack=1)


@triton.jit
def clk_after(dep):
    bits = dep.to(tl.float32).to(tl.int32, bitcast=True)
    return tl.inline_asm_elementwise(
        "{ .reg .pred p; setp.ne.b32 p, $1, 2143289345; @p mov.u64 $0, %clock64; @!p mov.u64 $0, 0; }",
        "=l,r", [bits], dtype=tl.int64, is_pure=False, pack=1)


@triton.jit
def smid():
    return tl.inline_asm_elementwise("mov.u32 $0, %smid;", "=r", [], dtype=tl.int32, is_pure=True, pack=1)


@triton.jit
def write(stamp, g0, c0, g1, c1, g2, c2):
    """Take the end time and store the CTA's 16-word record. Call it last."""
    g3 = now()
    c3 = clk()
    sm = smid().to(tl.int64)
    n0 = tl.num_programs(0)
    n1 = tl.num_programs(1)
    cta = (tl.program_id(0) + tl.program_id(1) * n0 + tl.program_id(2) * n0 * n1).to(tl.int64)
    i = tl.arange(0, _SLOTS)
    z = tl.zeros([_SLOTS], dtype=tl.int64)
    v = tl.where(i == 0, g0, z)
    v = tl.where(i == 1, g1, v)
    v = tl.where(i == 2, g2, v)
    v = tl.where(i == 3, g3, v)
    v = tl.where(i == 4, c0, v)
    v = tl.where(i == 5, c1, v)
    v = tl.where(i == 6, c2, v)
    v = tl.where(i == 7, c3, v)
    v = tl.where(i == 8, sm, v)
    v = tl.where(i == 9, cta, v)
    tl.store(stamp + cta * _SLOTS + i, v)

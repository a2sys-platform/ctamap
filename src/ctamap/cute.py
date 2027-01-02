"""Stamps for CuTe DSL kernels (``nvidia-cutlass-dsl``), writing the same ``ctamap1`` record as ``ctamap.cuh``.

A kernel builder takes ``stamp=None`` (the normal build: every call below returns at trace time without emitting
anything, so the IR is the uninstrumented kernel's) or a dict ``{"phases": [...], "roles": [...], "writers": [0, 8]}``
(the stamped build), makes ``st = Stamp(stamp)`` at trace time and, inside the kernel, with ``gS`` the int64 stamp
tensor (the kernel's last argument, the launch's slice of ``Session``'s buffer)::

    st.start(gS)                      first statement                                   (Level 1)
    st.waited(gS)                     after the dependency wait (griddepcontrol.wait)   (Level 1)
    st.role(gS, "loader")             this warp's role                                  (Level 2)
    st.phase(gS, "mma")               a named phase, last pass kept                     (Level 3)
    st.phase_if(gS, "mma", pred)      only where ``pred`` (an Int32/Boolean) is true: loop modes
                                      FIRST (pred = i == 0), LAST-once (i == n - 1), every Nth (i % N == 0)
    st.phase_at(gS, "arrive0", i)     phase arrive<i> of consecutively declared names, runtime i
    st.sent(gS) / st.wait(gS) / st.received(gS)
                                      communication marks (phases sent / wait / received; never inside a poll
                                      loop: docs/instrumenting-kernels.md "Communication kernels"); _if forms take
                                      a predicate (e.g. "this warp moves data")
    st.main(gS)                       after the main loads were consumed (optional)
    st.end(gS)                        last statement of every warp that records (no barrier)

Cost model (direct mode): each phase mark is an ordered header-word load, a dependent ``%globaltimer`` read and one 8-byte store by lane 0 of each recorded warp
(``start`` / ``waited`` / ``end`` add a ``%globaltimer`` read and store; ``end`` also stores the warp's identity
word: magic, CTA id, %smid), so keep marks out of hot loops or use ``phase_if`` with a predicate that is true once.
No CTA header is written (the host takes the CTA's times from its warps), so no thread stores more than its warp's
lane 0 does. The CUDA C++ header keeps the record in a register and stores once
per warp; CuTe DSL has no portable way to carry a register through the DSL's control flow, so this module stores at
each mark. Accumulated phases (ACC) are CUDA C++ only.
"""
from __future__ import annotations

BASE = ("start", "waited", "main", "end")
MAGIC = 0x43544D4150310000  # the CTA header magic of older writers (not written here)
WARP_MAGIC = 0xC7A4  # bits 48..63 of warp word 0
HDR, WW = 16, 32
GT_LANE = {"start": 29, "waited": 30, "end": 31}


class Stamp:
    def __init__(self, cfg=None):
        self.on = cfg is not None
        if not self.on:
            return
        # one writer per CTA by default, as in CUDA C++; "warps": n records warps 0..n-1 instead
        if "warps" in cfg and "writers" in cfg:
            raise ValueError("give writers or warps, not both")
        self.writers = tuple(range(int(cfg["warps"]))) if "warps" in cfg else tuple(map(int, cfg.get("writers", (0,))))
        self.warps = len(self.writers)
        if len(set(self.writers)) != self.warps or not all(0 <= w < 32 for w in self.writers):
            raise ValueError(f"writers are distinct warps of a CTA (0..31), got {self.writers}")
        self.phases = BASE + tuple(cfg.get("phases", ()))
        self.roles = tuple(cfg.get("roles", ()))
        if len(self.phases) > 28:
            raise ValueError("at most 24 named phases")
        self.rec = HDR + self.warps * WW

    # ------------------------------------------------------------------ PTX pieces
    def _prologue(self) -> str:
        """p: lane 0 of a recorded warp; w: its record in the CTA; o: CTA record address."""
        pick = "" if self.writers == tuple(range(self.warps)) else (
            "mov.u32 t, w; mov.u32 w, " + str(self.warps) + "; "
            + "".join(f"setp.eq.u32 q, t, {x}; selp.b32 w, {i}, w, q; " for i, x in enumerate(self.writers)))
        return (
            ".reg .pred p, q; .reg .u32 l, tx, ty, tz, nx, ny, t, w, cx, cy, cz, gx, gy, sm; "
            ".reg .u64 c64, o, a, v, g, id; "
            "mov.u32 l, %laneid; mov.u32 tx, %tid.x; mov.u32 ty, %tid.y; mov.u32 tz, %tid.z; "
            "mov.u32 nx, %ntid.x; mov.u32 ny, %ntid.y; mad.lo.u32 t, tz, ny, ty; mad.lo.u32 t, t, nx, tx; "
            "shr.u32 w, t, 5; " + pick + "setp.eq.u32 p, l, 0; setp.lt.and.u32 p, w, " + str(self.warps) + ", p; "
            "mov.u32 cx, %ctaid.x; mov.u32 cy, %ctaid.y; mov.u32 cz, %ctaid.z; mov.u32 gx, %nctaid.x; "
            "mov.u32 gy, %nctaid.y; mul.wide.u32 id, cz, gy; cvt.u64.u32 c64, cy; add.u64 id, id, c64; "
            "cvt.u64.u32 c64, gx; mul.lo.u64 id, id, c64; cvt.u64.u32 c64, cx; add.u64 id, id, c64; "
            "mul.lo.u64 o, id, " + str(self.rec * 8) + "; add.u64 o, o, $1; "
        )

    def _wstore(self, slot: int, reg: str, typ: str = "u64", byte: int = 0) -> str:
        """lane 0 of each recorded warp: ``reg`` -> warp record word ``slot`` (+ ``byte``)."""
        return ("cvt.u64.u32 c64, w; mul.lo.u64 a, c64, " + str(WW * 8) + "; add.u64 a, a, o; "
                "add.u64 a, a, " + str((HDR + slot) * 8 + byte) + "; @p st.global." + typ + " [a], " + reg + "; ")

    def _asm(self, body: str, base, pred=None):
        from cutlass._mlir.dialects import llvm
        from cutlass.cutlass_dsl import T

        if pred is None:
            return llvm.inline_asm(T.i32(), [base], "{ " + body + "mov.u32 $0, 0; }", "=r,l,~{memory}",
                                   has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)
        return llvm.inline_asm(T.i32(), [base, pred], "{ " + body + "mov.u32 $0, 0; }", "=r,l,r,~{memory}",
                               has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)

    @staticmethod
    def _base(gS):
        v = gS.iterator.toint()
        return v.ir_value() if hasattr(v, "ir_value") else v

    @staticmethod
    def _pred(x):
        from cutlass import Int32

        v = Int32(x)
        return v.ir_value() if hasattr(v, "ir_value") else v

    @staticmethod
    def _timer(reg: str) -> str:
        # Volatile load + dependent timer cannot run ahead of a deferred CTA barrier.
        return ("ld.volatile.global.u32 t, [$1]; setp.ne.u32 q, t, 2143289345; "
                "@q mov.u64 " + reg + ", %globaltimer; @!q mov.u64 " + reg + ", 0; ")

    def _mark(self, gS, name: str, pred=None, index=None) -> None:
        k = self.phases.index(name)
        body = self._prologue()
        if pred is not None:
            body += "setp.ne.u32 q, $2, 0; and.pred p, p, q; "
        if index is not None:  # runtime phase index: slot 1 + k + index (dropped past slot 28, as in CUDA C++)
            body += (self._timer("v") + "cvt.u64.u32 c64, w; mul.lo.u64 a, c64, " + str(WW * 8) + "; add.u64 a, a, o; "
                     "add.u64 a, a, " + str((HDR + 1 + k) * 8) + "; cvt.u64.u32 c64, $2; "
                     "setp.lt.u32 q, $2, " + str(28 - k) + "; and.pred p, p, q; shl.b64 c64, c64, 3; "
                     "add.u64 a, a, c64; @p st.global.u64 [a], v; ")
            self._asm(body, self._base(gS), self._pred(index))
            return
        body += ("mov.u64 v, %clock64; " if name in GT_LANE else self._timer("v")) + self._wstore(1 + k, "v")
        if name in GT_LANE:
            body += self._timer("g") + self._wstore(GT_LANE[name], "g")
        if name == "end":  # identity: word 0 byte 1 warp + 1, 2..3 %smid, 4..7 cta id mod 2^16 | magic << 16 (role: byte 0)
            body += ("mad.lo.u32 t, tz, ny, ty; mad.lo.u32 t, t, nx, tx; shr.u32 t, t, 5; add.u32 t, t, 1; "
                     + self._wstore(0, "t", "u8", 1) + "mov.u32 sm, %smid; " + self._wstore(0, "sm", "u16", 2)
                     + "cvt.u32.u64 t, id; and.b32 t, t, 65535; or.b32 t, t, " + str(WARP_MAGIC << 16) + "; "
                     + self._wstore(0, "t", "u32", 4))
        self._asm(body, self._base(gS), None if pred is None else self._pred(pred))

    # ------------------------------------------------------------------ API
    def start(self, gS) -> None:
        if self.on:
            self._mark(gS, "start")

    def waited(self, gS) -> None:
        if self.on:
            self._mark(gS, "waited")

    def main(self, gS) -> None:
        if self.on:
            self._mark(gS, "main")

    def phase(self, gS, name: str) -> None:
        if self.on:
            self._mark(gS, name)

    def phase_if(self, gS, name: str, pred) -> None:
        if self.on:
            self._mark(gS, name, pred)

    def phase_at(self, gS, name0: str, i) -> None:
        """Phase ``name0`` + i of consecutively declared names (``arrive0``, ``arrive1``...) for a runtime index."""
        if not self.on:
            return
        if isinstance(i, int):  # declaration order, as in CUDA C++
            k = self.phases.index(name0) + i
            if k < len(self.phases):
                self._mark(gS, self.phases[k])
        else:
            self._mark(gS, name0, index=i)

    def sent(self, gS, pred=None) -> None:
        """Communication: this warp's data is out (after its last store to the peers)."""
        if self.on:
            self._mark(gS, "sent", pred)

    def wait(self, gS, pred=None) -> None:
        """Communication (optional): right before the first poll."""
        if self.on:
            self._mark(gS, "wait", pred)

    def received(self, gS, pred=None) -> None:
        """Communication: the poll loop has exited for every peer (mark it after the loop, never inside)."""
        if self.on:
            self._mark(gS, "received", pred)

    def end(self, gS) -> None:
        if self.on:
            self._mark(gS, "end")

    def role(self, gS, name: str) -> None:
        if not self.on:
            return
        r = self.roles.index(name) + 1
        body = self._prologue() + "mov.u32 t, " + str(r) + "; " + self._wstore(0, "t", "u8")
        self._asm(body, self._base(gS))

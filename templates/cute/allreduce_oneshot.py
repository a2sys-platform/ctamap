"""Template (CuTe DSL): one-shot all-reduce over peer-mapped buffers. Every warp pushes its chunk to every peer with a
flag, then waits for every peer's chunk. Communication marks (docs/instrumenting-kernels.md "Communication
kernels"), never inside the poll loop: ``sent`` after the pushes, ``received`` after the poll loop exits for every
peer. The map aligns the GPUs' clocks from these marks alone and splits each wait into skew (a late peer) and handoff
(transit + poll).
"""
import cutlass.cute as cute

from ctamap.cute import Stamp

NRANKS = 8
STAMPED = {"warps": 4, "phases": ["sent", "received", "summed"], "roles": []}


def build(stamp=None):
    st = Stamp(stamp)

    @cute.kernel
    def allreduce(mX: cute.Tensor, mOut: cute.Tensor, gS: cute.Tensor):
        st.start(gS)
        cute.arch.griddepcontrol_wait()
        st.waited(gS)
        ...  # push this warp's chunk + a release flag to every peer
        st.sent(gS)
        ...  # whole warp polls every pending peer's flag per pass until none is pending (no mark in the loop)
        st.received(gS)
        ...  # accumulate the peers' chunks
        st.phase(gS, "summed")
        st.end(gS)

    return allreduce

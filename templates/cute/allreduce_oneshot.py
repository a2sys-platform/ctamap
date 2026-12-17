"""Template (CuTe DSL): one-shot all-reduce over peer-mapped buffers. Every warp pushes its chunk to every peer with a
flag, then waits for every peer's chunk. The marks are the cross-GPU pairs that align the clocks:
sent (before the push, on the sender) and arrive<p> (peer p's chunk seen, on the receiver; ``phase_at`` with the
runtime peer index; take it only if the warp had to wait - see docs/collecting.md "valid pairs").
"""
import cutlass.cute as cute

from ctamap.cute import Stamp

NRANKS = 8
STAMPED = {"warps": 4, "phases": ["sent"] + [f"arrive{p}" for p in range(NRANKS)] + ["summed"], "roles": []}


def build(stamp=None):
    st = Stamp(stamp)

    @cute.kernel
    def allreduce(mX: cute.Tensor, mOut: cute.Tensor, gS: cute.Tensor):
        st.start(gS)
        cute.arch.griddepcontrol_wait()
        st.waited(gS)
        st.phase(gS, "sent")
        ...  # push this warp's chunk + a release flag to every peer
        for p in cute.range(NRANKS):
            ...  # whole warp polls peer p's flag (lane 0 loads, shuffle); waited = 1 if the first poll failed
            st.phase_at(gS, "arrive0", p)  # wrap in the waited-predicate in real code: st.phase_if per peer
            ...  # accumulate peer p's chunk
        st.phase(gS, "summed")
        st.end(gS)

    return allreduce

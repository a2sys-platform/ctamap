"""Template (CuTe DSL): split-K with a cross-CTA reduction - partial, ticket (atomic), the last CTA reduces.

Level 1 + Level 3 phases: partial (partial stored), ticket (atomic returned), reduce (the last CTA's sum; only the
last CTA per tile passes it - the branch is CTA-uniform).
"""
import cutlass.cute as cute

from ctamap.cute import Stamp

STAMPED = {"warps": 4, "phases": ["partial", "ticket", "reduce"], "roles": []}


def build(stamp=None):
    st = Stamp(stamp)

    @cute.kernel
    def splitk(mA: cute.Tensor, mPart: cute.Tensor, mC: cute.Tensor, mTicket: cute.Tensor, gS: cute.Tensor):
        st.start(gS)
        cute.arch.griddepcontrol_wait()
        st.waited(gS)
        ...  # MMA over this CTA's K slice, store the partial
        st.phase(gS, "partial")
        last = ...  # thread 0: atomicAdd on the tile's ticket == splits - 1, broadcast through shared memory
        st.phase(gS, "ticket")
        if last:
            ...  # sum the partials, store, reset the ticket
            st.phase(gS, "reduce")
        st.end(gS)

    return splitk

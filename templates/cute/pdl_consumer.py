"""Template (CuTe DSL): a PDL consumer - prologue that does not need the producer, then griddepcontrol.wait.
Level 1 is the point: start (resident), waited (released, right after the wait), end; plus a prologue phase.
"""
import cutlass.cute as cute

from ctamap.cute import Stamp

STAMPED = {"warps": 8, "phases": ["prologue"], "roles": []}


def build(stamp=None):
    st = Stamp(stamp)

    @cute.kernel
    def consumer(mW: cute.Tensor, mX: cute.Tensor, mY: cute.Tensor, gS: cute.Tensor):
        st.start(gS)
        ...  # weights to shared memory, L2 prefetch: independent of the producer
        st.phase(gS, "prologue")
        cute.arch.griddepcontrol_wait()
        st.waited(gS)
        ...  # consume the producer's output
        st.end(gS)

    return consumer

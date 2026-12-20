"""Template (CuTe DSL): warp-specialized GEMM marks - one producer warp (TMA loads into a pipeline of shared-memory
stages) and MMA consumer warpgroups. Copy the marks, not the math: the mainloop bodies are elided (``...``) and live
in your kernel. ``stamp`` is None for the normal build (nothing is emitted) or the dict below for the stamped build.

Level 1: start / waited / end.  Level 2: role producer | consumer.  Level 3 (CuTe direct mode stores at each mark,
so marks in the K loop are predicated to fire once). A phase is named by the mark that ends it: first_k (waited ->
first stage consumed: pipeline fill), last_k (-> last stage consumed: the main loop), epilogue (-> after the
epilogue's stores).
"""
import cutlass.cute as cute

from ctamap.cute import Stamp

STAMPED = {"warps": 9, "phases": ["first_k", "last_k", "epilogue"], "roles": ["producer", "consumer"]}


def build(stamp=None):
    st = Stamp(stamp)

    @cute.kernel
    def ws_gemm(mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor, k_tiles: int, gS: cute.Tensor):
        st.start(gS)
        warp = cute.arch.warp_idx()
        cute.arch.griddepcontrol_wait()
        st.waited(gS)
        if warp == 8:  # producer warp (all 32 lanes run the marks; one elected lane issues the TMA copies)
            st.role(gS, "producer")
            for k in cute.range(k_tiles):
                ...  # wait stage empty (mbarrier), TMA copy A/B tiles into the stage, arrive on the full barrier
        else:  # consumer warpgroups
            st.role(gS, "consumer")
            for k in cute.range(k_tiles):
                ...  # wait stage full, wgmma over the stage, release the stage
                st.phase_if(gS, "first_k", k == 0)
                st.phase_if(gS, "last_k", k == k_tiles - 1)
            ...  # epilogue: convert, store
            st.phase(gS, "epilogue")  # a phase is named by the mark that ends it: last_k -> here = the epilogue
        st.end(gS)

    return ws_gemm

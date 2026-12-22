// Template: one-shot all-reduce over NRANKS GPUs (peer-mapped buffers): every warp pushes its chunk into every peer's
// receive buffer with a flag, then waits for every peer's chunk and sums. Communication marks (docs/instrumenting-
// kernels.md "Communication kernels"), never inside the poll loop:
//   sent      after this warp's pushes and flags are issued (on the sender)
//   received  after the poll loop exits: every peer's chunk has arrived (on the receiver)
//   summed    after the sum
// The map aligns the GPUs' clocks from these marks alone (ctamap.comm.fit_last_sender: a receiver completes when the
// last peer's data lands) and splits each wait into skew (the last peer had not sent yet) and handoff (transit + poll).
// Matching: warp (cta, w) on every GPU sends the chunk that warp (cta, w) on every other GPU waits for.
// Marks are warp-collective: the whole warp polls (lane 0 loads every pending peer's flag in one pass, the result is
// shuffled), so the marks run converged.
// Host: Slot(..., phases=("sent", "received", "summed")), comm=["<this launch>"].
#include <ctamap/ctamap.cuh>

CTAMAP_PHASES(sent, received, summed);
#define NRANKS 8

struct Peers {
  float* data[NRANKS];     // peer p's receive buffer [NRANKS][chunks * 32]
  unsigned* flag[NRANKS];  // peer p's flags [NRANKS][chunks]
};

__device__ __forceinline__ unsigned ld_acquire(const unsigned* p) {
  unsigned v;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

extern "C" __global__ void __launch_bounds__(128)
allreduce_oneshot(const float* __restrict__ x, float* __restrict__ out, Peers peers, const float* my_data,
                  const unsigned* my_flag, int rank, int chunks, unsigned epoch CTAMAP_PARAM) {
  CTAMAP_START();
  asm volatile("griddepcontrol.wait;" ::: "memory");
  CTAMAP_WAITED();
  const int lane = threadIdx.x & 31;
  const int chunk = blockIdx.x * 4 + (threadIdx.x >> 5);
  const float v = x[chunk * 32 + lane];
  for (int p = 0; p < NRANKS; ++p) peers.data[p][(rank * chunks + chunk) * 32 + lane] = v;
  __syncwarp();
  if (lane == 0) {
    __threadfence_system();
    for (int p = 0; p < NRANKS; ++p)
      asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(peers.flag[p] + rank * chunks + chunk), "r"(epoch)
                   : "memory");
  }
  CTAMAP_SENT();
  unsigned pending = (1u << NRANKS) - 1u;
  while (pending) {  // one pass loads every pending peer's flag (no mark in here)
    unsigned got = 0;
    if (lane == 0)
      for (int p = 0; p < NRANKS; ++p)
        if ((pending >> p & 1u) && ld_acquire(my_flag + p * chunks + chunk) >= epoch) got |= 1u << p;
    pending &= ~__shfl_sync(0xffffffffu, got, 0);
  }
  CTAMAP_RECEIVED();
  float s = 0.f;
  for (int p = 0; p < NRANKS; ++p) s += my_data[(p * chunks + chunk) * 32 + lane];
  out[chunk * 32 + lane] = s;
  CTAMAP_PHASE(summed);
  CTAMAP_END();
}

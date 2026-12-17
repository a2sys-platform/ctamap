// Template: one-shot all-reduce over NRANKS GPUs (peer-mapped buffers): every warp pushes its chunk into every peer's
// receive buffer with a flag, then waits for every peer's chunk and sums. The stamps give the cross-GPU pairs that
// align the clocks (ctamap.clocks.pairs_from_phases with send_phase="sent", recv_phase="arrive{src}"):
//   sent        right before this warp pushes (on the sender)
//   arrive<p>   when peer p's chunk was seen (on the receiver), via CTAMAP_PHASE_AT(arrive0, p)
//   summed      after the sum
// Marks are warp-collective: the whole warp spins (lane 0 polls, the result is shuffled).
// Host: Slot(..., phases=("sent", "arrive0", ..., "arrive7", "summed")), comm=["<this launch>"].
#include <ctamap/ctamap.cuh>

CTAMAP_PHASES(sent, arrive0, arrive1, arrive2, arrive3, arrive4, arrive5, arrive6, arrive7, summed);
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
  CTAMAP_PHASE(sent);
  for (int p = 0; p < NRANKS; ++p) peers.data[p][(rank * chunks + chunk) * 32 + lane] = v;
  __syncwarp();
  if (lane == 0) {
    __threadfence_system();
    for (int p = 0; p < NRANKS; ++p)
      asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(peers.flag[p] + rank * chunks + chunk), "r"(epoch)
                   : "memory");
  }
  float s = 0.f;
  for (int p = 0; p < NRANKS; ++p) {
    unsigned f;
    do {
      f = lane == 0 ? ld_acquire(my_flag + p * chunks + chunk) : 0u;
      f = __shfl_sync(0xffffffffu, f, 0);
    } while (f < epoch);
    CTAMAP_PHASE_AT(arrive0, p);
    s += my_data[(p * chunks + chunk) * 32 + lane];
  }
  out[chunk * 32 + lane] = s;
  CTAMAP_PHASE(summed);
  CTAMAP_END();
}

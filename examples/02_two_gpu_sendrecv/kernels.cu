// Example 2: two GPUs exchange a message per warp (a toy all-reduce step: compute, send to the peer, wait for the
// peer's data, combine). Each warp of each CTA writes its payload and a flag into the PEER GPU's memory (peer access),
// then spins on its own flag until the peer's message arrived. The stamps:
//   sent        right before the payload is written to the peer        (the send time of the pair)
//   arrive0/1   right after the flag from GPU 0 / GPU 1 was observed  (the receive time of the pair)
// Matched by (CTA, warp), these pairs fit one latency and the clock offset between the two GPUs
// (clocks.fit_one_latency). Marks are warp-collective: the spin loop is executed by the whole warp.
// A receive is a valid pair only if the receiver was already waiting when the data arrived (else the stamp is when the
// receiver came to look, not when the data arrived): the arrive mark is taken only if the first poll failed. The local
// work is heavier on GPU 0 for even CTAs and on GPU 1 for odd CTAs, so both directions get waiting receivers. A hello
// handshake first lines the two kernels up (they are launched one after the other from the host).
#include <ctamap/ctamap.cuh>

CTAMAP_PHASES(wait_start, compute, sent, arrive0, arrive1, combine);
CTAMAP_ROLES(worker);

#define WARPS 4
#define WORDS 32  // payload words per warp message

__device__ __forceinline__ void st_release_sys(unsigned* p, unsigned v) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ unsigned ld_acquire_sys(const unsigned* p) {
  unsigned v;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

// peer_payload / peer_flag: the PEER's receive buffers (mapped through peer access); my_payload / my_flag: this GPU's.
extern "C" __global__ void __launch_bounds__(WARPS * 32)
exchange_kernel(const float* __restrict__ x, float* __restrict__ out, float* peer_payload, unsigned* peer_flag,
                const float* my_payload, const unsigned* my_flag, unsigned epoch, int iters, int heavy_iters, int rank,
                int peer CTAMAP_PARAM) {
  CTAMAP_START();
  CTAMAP_ROLE(worker);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const long long slot = (long long)blockIdx.x * WARPS + warp;
  const unsigned hello = 2 * epoch - 1, data = 2 * epoch;  // flag values of this step (monotonic over steps)
  if (lane == 0) st_release_sys(peer_flag + slot, hello);
  unsigned h = 0;
  do {
    h = lane == 0 ? ld_acquire_sys(my_flag + slot) : 0u;
    h = __shfl_sync(0xffffffffu, h, 0);
  } while (h < hello);
  CTAMAP_PHASE(wait_start);  // both GPUs are here: a wait, so the map must not read it as work
  float v = x[slot * WORDS + lane];
  const int n_it = (int)(blockIdx.x & 1) == rank ? heavy_iters : iters;  // the heavy side alternates per CTA
  for (int i = 0; i < n_it; ++i) v = fmaf(v, 0.999f, 0.001f);  // local work (the "compute" phase)
  CTAMAP_PHASE(compute);
  CTAMAP_PHASE(sent);
  peer_payload[slot * WORDS + lane] = v;
  __syncwarp();
  if (lane == 0) {
    __threadfence_system();
    st_release_sys(peer_flag + slot, data);
  }
  __syncwarp();
  unsigned f = 0;
  int polls = 0;
  do {  // the whole warp spins, so the arrive mark below runs converged
    f = lane == 0 ? ld_acquire_sys(my_flag + slot) : 0u;
    f = __shfl_sync(0xffffffffu, f, 0);
    ++polls;
  } while (f < data);  // <: the peer may already be in the next step
  if (polls > 1) {  // this warp was waiting: the mark is the arrival (warp-uniform condition)
    if (peer == 0) {
      CTAMAP_PHASE(arrive0);
    } else {
      CTAMAP_PHASE(arrive1);
    }
  }
  const float r = v + my_payload[slot * WORDS + lane];
  out[slot * WORDS + lane] = r;
  CTAMAP_PHASE(combine);
  CTAMAP_END();
}

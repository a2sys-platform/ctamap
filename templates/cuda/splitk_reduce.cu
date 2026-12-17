// Template: split-K GEMM with a cross-CTA reduction - every CTA computes a partial over its K slice, writes it, takes
// a ticket; the last CTA of each output tile sums the partials ("serial reduction"). The interesting wait is the
// ticket: CTAs that finish early leave, the last one reduces.
//
// Level 1: START / WAITED / END.  Level 3 (3 phases):
//   partial   the partial is stored              (mma = waited -> partial)
//   ticket    the atomic ticket returned         (the cost of the cross-CTA handshake)
//   reduce    the last CTA finished the sum      (only the last CTA per tile passes it)
// The branch on `last` is CTA-uniform (not lane-divergent), so marks inside it are fine.
#include <ctamap/ctamap.cuh>

CTAMAP_PHASES(partial, ticket, reduce);

__device__ __forceinline__ void gdc_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }

extern "C" __global__ void __launch_bounds__(128)
splitk_gemm(const float* __restrict__ A, float* __restrict__ partials, float* __restrict__ C,
            unsigned* __restrict__ tickets, int splits, int k_per_split CTAMAP_PARAM) {
  CTAMAP_START();
  gdc_wait();
  CTAMAP_WAITED();
  const int tile = blockIdx.x / splits, split = blockIdx.x % splits;
  float acc = 0.f;
  for (int k = threadIdx.x; k < k_per_split; k += blockDim.x)  // MMA over this CTA's K slice
    acc += A[((long long)tile * splits + split) * k_per_split + k];
  partials[((long long)tile * splits + split) * 128 + threadIdx.x] = acc;
  CTAMAP_PHASE(partial);
  __shared__ unsigned last;
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) last = atomicAdd(&tickets[tile], 1u) == (unsigned)(splits - 1);
  __syncthreads();
  CTAMAP_PHASE(ticket);
  if (last) {  // CTA-uniform
    float s = 0.f;
    for (int p = 0; p < splits; ++p) s += partials[((long long)tile * splits + p) * 128 + threadIdx.x];
    C[tile * 128 + threadIdx.x] = s;
    if (threadIdx.x == 0) tickets[tile] = 0;
    CTAMAP_PHASE(reduce);
  }
  CTAMAP_END();
}

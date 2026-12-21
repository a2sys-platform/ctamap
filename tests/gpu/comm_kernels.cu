// Kernels of tests/gpu/comm_check.py: a one-shot all-reduce over up to 8 GPUs of one process (peer-mapped buffers,
// LL words {value, epoch}: one 8-byte store carries data and flag) behind a spinning producer, with the communication
// marks of docs/instrumenting-kernels.md "Communication kernels".
//   prod_k   griddepcontrol.wait, spin `ns` (globaltimer; per GPU, per launch: an injected delay), write x, trigger
//   ar_k     one chunk per thread: push to every GPU's slot [epoch & 1][rank][chunk], CTAMAP_SENT_IF, poll every
//            pending peer per pass (all loads of a pass in flight at once), CTAMAP_RECEIVED_IF, sum.
//            -DPERPEER=1: the older instrumentation, CTAMAP_PHASE_AT(arrive0, p) inside the poll loop when peer p's
//            word is first seen after a failed pass (what the comm marks replace; check-kernel flags it, E011).
//   bump_k   epoch base += K at the start of every graph replay (ar_k k of a replay uses base - K + k + 1).
#include <ctamap/ctamap.cuh>

CTAMAP_PHASES(sent, received, arrive0, arrive1, arrive2, arrive3, arrive4, arrive5, arrive6, arrive7);
#define NR 8
#define SPIN_MAX (1 << 26)

__device__ __forceinline__ long long gt() {
  long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
__device__ __forceinline__ unsigned long long ld_vol(const unsigned long long* p) {
  unsigned long long v;
  asm volatile("ld.volatile.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void st_vol(unsigned long long* p, unsigned long long v) {
  asm volatile("st.volatile.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}

extern "C" __global__ void bump_k(unsigned* ep, int K) {
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (threadIdx.x == 0) *ep += (unsigned)K;
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

extern "C" __global__ void __launch_bounds__(256) prod_k(float* __restrict__ x, int n, long long ns, int salt) {
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const long long t0 = gt();
  while (gt() - t0 < ns) {
  }
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    x[i] = (float)((i + salt) & 15) * 0.25f;
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

extern "C" __global__ void __launch_bounds__(64)
ar_k(const float* __restrict__ x, float* __restrict__ out, const unsigned long long* __restrict__ peers,
     unsigned long long* __restrict__ mine, const unsigned* __restrict__ ep, int* __restrict__ err, int rank,
     int nranks, int chunks, int k, int K CTAMAP_PARAM) {
  CTAMAP_START();
  asm volatile("griddepcontrol.wait;" ::: "memory");
  CTAMAP_WAITED();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const unsigned e = *ep - (unsigned)K + (unsigned)k + 1u;
  const int i = blockIdx.x * 64 + threadIdx.x;
  const bool act = blockIdx.x * 64 + (int)(threadIdx.x & ~31u) < chunks;  // warp-uniform: this warp moves data
  const long long region = (long long)(e & 1u) * NR * chunks;
  if (i < chunks) {
    const unsigned long long w = ((unsigned long long)e << 32) | __float_as_uint(x[i]);
    for (int p = 0; p < nranks; ++p)
      st_vol(reinterpret_cast<unsigned long long*>(peers[p]) + region + (long long)rank * chunks + i, w);
  }
  CTAMAP_SENT_IF(act);
  float s = 0.f;
  if (i < chunks) {
    unsigned pending = (1u << nranks) - 1u;
    int it = 0;
    while (pending) {
      unsigned long long v[NR];
#pragma unroll
      for (int p = 0; p < NR; ++p)
        if (p < nranks && (pending >> p & 1u)) v[p] = ld_vol(mine + region + (long long)p * chunks + i);
#pragma unroll
      for (int p = 0; p < NR; ++p)
        if (p < nranks && (pending >> p & 1u) && (unsigned)(v[p] >> 32) == e) {
          pending &= ~(1u << p);
          s += __uint_as_float((unsigned)v[p]);
#if defined(PERPEER) && PERPEER
          if (it > 0) CTAMAP_PHASE_AT(arrive0, p);
#endif
        }
      if (++it >= SPIN_MAX) {
        atomicAdd(err, 1);
        break;
      }
    }
    out[i] = s;
  }
  CTAMAP_RECEIVED_IF(act);
  CTAMAP_END();
}

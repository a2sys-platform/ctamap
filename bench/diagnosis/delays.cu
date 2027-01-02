// Kernels for the truth test of marks.py. One place at a time is late by a known length.
//   make    the producer
//   work    the kernel with marks: load, compute, turns, sent, received, store. One named phase can be late. In turns, warp 0 waits
//           ten times for another warp
//   peer    plays the other GPU: sees the flag of block 0 of work, waits as long as it is told, answers. Runs on another stream
#include <ctamap/ctamap.cuh>
CTAMAP_PHASES(load, compute, wait_turn, turns, sent, received, store);

__device__ __forceinline__ unsigned long long now() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ void spin(int ns) { if (ns > 0) { const unsigned long long t = now(); while (now() - t < (unsigned long long)ns) {} } }
__device__ __forceinline__ int see(const int* p) { int v; asm volatile("ld.volatile.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void tell(int* p, int v) { asm volatile("st.volatile.global.s32 [%0], %1;" ::"l"(p), "r"(v) : "memory"); }

extern "C" __global__ void make(float* x, int n, int late) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) x[i] = x[i] * 0.5f + 1.f;
  __syncthreads();
  spin(late);
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// where: 0 load, 1 compute, 2 store, 3 the other warp in each of its turns. only: the one block that is late, -1: all
extern "C" __global__ void __launch_bounds__(256) work(const float* x, float* y, int n, int iters, int* sent_flag, const int* reply, int round, int where, int late, int only CTAMAP_PARAM) {
  CTAMAP_START();
  __shared__ float tile[2048];
  asm volatile("griddepcontrol.wait;" ::: "memory");
  CTAMAP_WAITED();
  const int mine = only < 0 || only == (int)blockIdx.x ? late : 0, base = blockIdx.x * 2048;
  for (int i = threadIdx.x; i < 2048; i += blockDim.x) tile[i] = x[(base + i) % n];
  __syncthreads();
  if (where == 0) spin(mine);
  __syncthreads();
  CTAMAP_PHASE(load);
  for (int i = threadIdx.x; i < 2048; i += blockDim.x) { float v = tile[i]; for (int k = 0; k < iters; ++k) v = fmaf(v, 0.999f, 0.001f); tile[i] = v; }
  __syncthreads();
  if (where == 1) spin(mine);
  __syncthreads();
  CTAMAP_PHASE(compute);
  __shared__ int turn;
  if (threadIdx.x == 0) turn = 0;
  __syncthreads();
  for (int pass = 1; pass <= 10; ++pass) {
    if (threadIdx.x == 128) { spin(where == 3 ? mine / 10 : 0); *(volatile int*)&turn = pass; }
    CTAMAP_ACC_BEGIN(wait_turn);
    if (threadIdx.x < 32) while (*(volatile int*)&turn < pass) {}
    CTAMAP_ACC_END(wait_turn);
  }
  __syncthreads();
  CTAMAP_PHASE(turns);
  if (blockIdx.x == 0 && threadIdx.x == 0) { __threadfence(); tell(sent_flag, round); }
  __syncthreads();
  CTAMAP_SENT();
  if (threadIdx.x == 0) { const unsigned long long t = now(); while (see(reply) < round && now() - t < 50000000ull) {} }
  __syncthreads();
  CTAMAP_RECEIVED();
  for (int i = threadIdx.x; i < 2048; i += blockDim.x) y[(base + i) % n] = tile[i];
  __syncthreads();
  if (where == 2) spin(mine);
  __syncthreads();
  CTAMAP_PHASE(store);
  CTAMAP_END();
}

extern "C" __global__ void peer(const int* sent_flag, int* reply, int round, int late) {
  if (threadIdx.x) return;
  const unsigned long long t = now();
  while (see(sent_flag) < round && now() - t < 50000000ull) {}
  spin(late);
  tell(reply, round);
}

// Example 1: a step of three kernels on one GPU, one stream.
//
//   scale_kernel    normal build only (Level 0: its interval comes from CUPTI)
//   pc_kernel       warp-specialized: one loader warp fills a double-buffered shared-memory tile, four compute
//                   warps consume it (Level 3: roles + named phases, loop modes FIRST and ACC); PDL consumer of scale
//   reduce_kernel   PDL consumer of pc_kernel with an independent prologue (Level 1: start / waited / main / end)
//
// Build: the normal build is this file compiled as is; the stamped build adds -DCTAMAP=1 -DCTAMAP_WARPS=<n>.
#include <ctamap/ctamap.cuh>

// A phase is named by the mark that ends it (from the previous mark the warp passed to its own): first_full =
// waited .. the first buffer is full; mainloop = first_full .. the tile loop is done; end = mainloop .. the end.
CTAMAP_PHASES(load, compute, first_full, mainloop);
CTAMAP_ROLES(loader, consumer);

#define TILE_ROWS 16
#define K 256
#define NCOMP 4  // compute warps; the loader is warp NCOMP

__device__ __forceinline__ void gdc_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void gdc_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void bar_arrive(int id, int n) {
  asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(n) : "memory");
}

extern "C" __global__ void scale_kernel(float* __restrict__ x, long long n, float a) {
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x)
    x[i] = x[i] * a + 1e-3f;
  gdc_launch();
}

extern "C" __global__ void __launch_bounds__(160)
pc_kernel(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y, int tiles_per_cta,
          int iters CTAMAP_PARAM) {
  CTAMAP_START();
  __shared__ float sw[K];
  __shared__ __align__(16) float buf[2][TILE_ROWS * K];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  for (int i = threadIdx.x; i < K; i += blockDim.x) sw[i] = w[i];  // independent of the producer: before the wait
  __syncthreads();
  gdc_wait();
  CTAMAP_WAITED();
  gdc_launch();  // let reduce_kernel become resident early (PDL): its prologue overlaps this kernel
  const long long tile0 = (long long)blockIdx.x * tiles_per_cta;
  if (warp == NCOMP) {  // loader warp
    CTAMAP_ROLE(loader);
    for (int t = 0; t < tiles_per_cta; ++t) {
      const int b = t & 1;
      if (t >= 2) bar_sync(3 + b, 160);  // consumers freed buffer b
      CTAMAP_ACC_BEGIN(load);
      const float4* src = reinterpret_cast<const float4*>(x + (tile0 + t) * TILE_ROWS * K);
      float4* dst = reinterpret_cast<float4*>(buf[b]);
      for (int i = lane; i < TILE_ROWS * K / 4; i += 32) dst[i] = src[i];
      CTAMAP_ACC_END(load);
      CTAMAP_PHASE_FIRST(first_full);
      bar_arrive(1 + b, 160);  // buffer b full
    }
  } else {  // compute warps
    CTAMAP_ROLE(consumer);
    for (int t = 0; t < tiles_per_cta; ++t) {
      const int b = t & 1;
      bar_sync(1 + b, 160);
      CTAMAP_PHASE_FIRST(first_full);
      CTAMAP_ACC_BEGIN(compute);
      for (int r = warp; r < TILE_ROWS; r += NCOMP) {
        float acc = 0.f;
        for (int k = lane; k < K; k += 32) acc += buf[b][r * K + k] * sw[k];
        for (int i = 0; i < iters; ++i) acc = fmaf(acc, 0.999f, 0.001f);
        for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
        if (lane == 0) y[(tile0 + t) * TILE_ROWS + r] = acc;
      }
      CTAMAP_ACC_END(compute);
      if (t + 2 < tiles_per_cta) bar_arrive(3 + b, 160);  // buffer b free again
    }
    CTAMAP_PHASE(mainloop);  // ends the main loop: the phase first_full -> here is "mainloop"
  }
  CTAMAP_END();
}

extern "C" __global__ void __launch_bounds__(256)
reduce_kernel(const float* __restrict__ y, float* __restrict__ partial, long long n, int pre_iters CTAMAP_PARAM) {
  CTAMAP_START();
  __shared__ float red[8];
  float pre = (float)threadIdx.x;
  for (int i = 0; i < pre_iters; ++i) pre = fmaf(pre, 0.999f, 0.001f);  // independent prologue (overlaps under PDL)
  gdc_wait();
  CTAMAP_WAITED();
  float s = 0.f;
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x)
    s += y[i];
  CTAMAP_MAIN(s);
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (lane == 0) red[warp] = s;
  __syncthreads();
  if (warp == 0) {
    s = lane < 8 ? red[lane] : 0.f;
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) partial[blockIdx.x] = s + pre * 1e-30f;
  }
  CTAMAP_END();
}

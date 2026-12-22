// Deliberately distinct resource phases in one cooperatively launched kernel.
#include <cooperative_groups.h>
#include <ctamap/ctamap.cuh>
CTAMAP_PHASES(sync0, compute0, sync1, memory0, sync2, compute1, sync3, memory1);
CTAMAP_ROLES(worker);
__device__ __forceinline__ unsigned long long timer() {
  unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t;
}
extern "C" __global__ void phase_alignment(float* x, float* y, int n,
                                          unsigned long long* bounds CTAMAP_PARAM) {
  CTAMAP_START(); CTAMAP_ROLE(worker); CTAMAP_WAITED();
  auto grid = cooperative_groups::this_grid();
  float a=threadIdx.x+1, b=a+1, c=a+2, d=a+3;
  for (int phase=0; phase<4; ++phase) {
    grid.sync();
    CTAMAP_PHASE_AT(sync0, phase*2);
    if (threadIdx.x==0) bounds[blockIdx.x*8+phase*2]=timer();
    if (!(phase&1)) {
      #pragma unroll 1
      for (int i=0; i<30000; ++i) {
        a=fmaf(a, .99999f, .001f); b=fmaf(b, .99999f, .002f);
        c=fmaf(c, .99999f, .003f); d=fmaf(d, .99999f, .004f);
      }
    } else {
      for (int repeat=0; repeat<4; ++repeat)
        for (int i=blockIdx.x*blockDim.x+threadIdx.x; i<n; i+=gridDim.x*blockDim.x) {
          float v; asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(x+i));
          asm volatile("st.global.wb.f32 [%0], %1;" :: "l"(y+i), "f"(v));
        }
    }
    if (threadIdx.x==0) bounds[blockIdx.x*8+phase*2+1]=timer();
    if (phase==0) CTAMAP_PHASE(compute0);
    if (phase==1) CTAMAP_PHASE(memory0);
    if (phase==2) CTAMAP_PHASE(compute1);
    if (phase==3) CTAMAP_PHASE(memory1);
  }
  y[blockIdx.x*blockDim.x+threadIdx.x]=a+b+c+d;
  CTAMAP_END();
}

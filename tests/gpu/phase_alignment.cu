// Deliberately distinct resource phases in one cooperatively launched kernel.
#include <cooperative_groups.h>
#include <ctamap/ctamap.cuh>
CTAMAP_PHASES(sync0, compute0, sync1, memory0, sync2, compute1, sync3, memory1);
CTAMAP_ROLES(worker);
__device__ __forceinline__ unsigned long long timer() {
  unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory"); return t;
}
__device__ __forceinline__ unsigned long long timer_after(float dep) {
  unsigned long long t;
  asm volatile("{ .reg .pred p; setp.ne.b32 p, %1, 2143289345; @p mov.u64 %0, %%globaltimer; @!p mov.u64 %0, 0; }"
               : "=l"(t) : "r"(__float_as_int(dep)) : "memory");
  return t;
}
extern "C" __global__ void phase_alignment(float* x, float* y, int n,
                                          unsigned long long* bounds CTAMAP_PARAM) {
  CTAMAP_START(); CTAMAP_ROLE(worker); CTAMAP_WAITED();
  auto grid = cooperative_groups::this_grid();
  float a=threadIdx.x+1, b=a+1, c=a+2, d=a+3;
#ifdef CTAMAP_TEST_TENSOR
  // Use one device-wide deadline, not a fixed iteration count: otherwise the
  // tail of slow warps looks like PM lag. Reuse bounds[0] before its first write.
  if (!grid.thread_rank()) bounds[0] = timer() + 50000;
  grid.sync();
  const auto epoch = bounds[0];
#endif
  for (int phase=0; phase<4; ++phase) {
    grid.sync();
#ifdef CTAMAP_TEST_TENSOR
    const auto begin = epoch + phase * 150000;
    const auto end = begin + 100000;
    while (timer() < begin) {}
    __syncwarp();
#endif
    if (phase == 0) {
      CTAMAP_PHASE_FIRST(sync0);
    } else {
      CTAMAP_PHASE_AT(sync0, phase*2);
    }
    // Read before the lane-0 store predicate so address calculation and reconvergence are not
    // included in the gap between the stamp and its independent reference.
    const auto reference_start = timer();
    if (threadIdx.x%32==0) bounds[(blockIdx.x*8+threadIdx.x/32)*8+phase*2]=reference_start;
    if (phase == 0) CTAMAP_PHASE_FIRST(sync0);  // verify retention without delaying its reference
    if (!(phase&1)) {
#ifdef CTAMAP_TEST_TENSOR
      // Packed FP16 operands, FP32 accumulators. Consume all outputs in timer_after.
      unsigned h = 0x24002400;
      #pragma unroll 1
      while (__shfl_sync(0xffffffff, timer(), 0) < end) {
        #pragma unroll
        for (int i=0; i<16; ++i) {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                     "{%0,%1,%2,%3}, {%4,%4,%4,%4}, {%4,%4}, {%0,%1,%2,%3};"
                     : "+f"(a), "+f"(b), "+f"(c), "+f"(d) : "r"(h));
        }
      }
#else
      #pragma unroll 1
      for (int i=0; i<30000; ++i) {
        a=fmaf(a, .99999f, .001f); b=fmaf(b, .99999f, .002f);
        c=fmaf(c, .99999f, .003f); d=fmaf(d, .99999f, .004f);
      }
#endif
    } else {
#ifdef CTAMAP_TEST_TENSOR
      int i = blockIdx.x*blockDim.x+threadIdx.x;
      while (__shfl_sync(0xffffffff, timer(), 0) < end) {
        float v;
        asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(x+i));
        asm volatile("st.global.wb.f32 [%0], %1;" :: "l"(y+i), "f"(v));
        i = (i + gridDim.x*blockDim.x) % n;
      }
#else
      for (int repeat=0; repeat<4; ++repeat)
        for (int i=blockIdx.x*blockDim.x+threadIdx.x; i<n; i+=gridDim.x*blockDim.x) {
          float v; asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(x+i));
          asm volatile("st.global.wb.f32 [%0], %1;" :: "l"(y+i), "f"(v));
        }
#endif
    }
    // Keep the reference store and lane reconvergence outside the measured gap.
    const auto reference_end = timer_after(a+b+c+d);
    if (phase==0) CTAMAP_PHASE_AFTER(compute0, a+b+c+d);
    if (phase==1) CTAMAP_PHASE(memory0);
    if (phase==2) CTAMAP_PHASE_AFTER(compute1, a+b+c+d);
    if (phase==3) CTAMAP_PHASE(memory1);
    if (threadIdx.x%32==0) bounds[(blockIdx.x*8+threadIdx.x/32)*8+phase*2+1]=reference_end;
  }
  y[blockIdx.x*blockDim.x+threadIdx.x]=a+b+c+d;
  CTAMAP_END();
}

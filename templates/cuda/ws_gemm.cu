// Template: warp-specialized GEMM - one producer warp (TMA or cp.async loads into a shared-memory ring) and MMA
// consumer warpgroups. Copy the marks, not the math: the loads and the MMA below are placeholders that compile.
//
// Level 1: START / WAITED / END.  Level 2: ROLE(producer | consumer).  Level 3: 5 coarse phases, loop modes.
// A phase is named by the mark that ENDS it: it runs from the previous mark the warp passed to its own mark.
//   load      ACC over the producer's tile loads   (time the producer spends issuing / waiting for loads, + count)
//   mma       ACC over the consumers' MMA blocks   (time in MMA, + count of K tiles)
//   Both ACC marks run on every 4th K tile only (CTAMAP_ACC_*_IF): the record's count says how many passes the sum
//   covers. A mark on every tile of a ~0.3 us tile loop costs ~10 % here; every 4th tile ~4 % (docs/overhead.md).
//   first_k   FIRST: the first K tile is ready     (pipeline fill: waited -> first_k)
//   mainloop  right after the K loop               (main loop: first_k -> mainloop)
//   epilogue  right after the epilogue's stores    (epilogue: mainloop -> epilogue)
// Stamped build: -DCTAMAP=1 -DCTAMAP_WARPS=9 (1 producer warp + 2 consumer warpgroups of 4 warps).
#include <ctamap/ctamap.cuh>

CTAMAP_PHASES(load, mma, first_k, mainloop, epilogue);
CTAMAP_ROLES(producer, consumer);

#define STAGES 2
#define TILE 1024  // floats per stage (placeholder tile)

__device__ __forceinline__ void gdc_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void bar_arrive(int id, int n) {
  asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(n) : "memory");
}

extern "C" __global__ void __launch_bounds__(288)
ws_gemm(const float* __restrict__ A, float* __restrict__ C, int k_tiles CTAMAP_PARAM) {
  CTAMAP_START();
  __shared__ __align__(16) float ring[STAGES][TILE];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  gdc_wait();  // the producer kernel's output (A) is complete after this
  CTAMAP_WAITED();
  if (warp == 8) {  // producer warp: whole warp runs the marks (elect one lane only inside the load itself)
    CTAMAP_ROLE(producer);
    for (int k = 0; k < k_tiles; ++k) {
      const int s = k % STAGES;
      if (k >= STAGES) bar_sync(1 + STAGES + s, 288);  // stage s empty
      CTAMAP_ACC_BEGIN_IF(load, (k & 3) == 0);
      const float* src = A + ((long long)blockIdx.x * k_tiles + k) * TILE;  // TMA: one elected lane issues
      for (int i = lane * 4; i < TILE; i += 128) {                          // cp.async.bulk + mbarrier instead
        const unsigned d = (unsigned)__cvta_generic_to_shared(&ring[s][i]);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(d), "l"(src + i) : "memory");
      }
      asm volatile("cp.async.commit_group;\n\tcp.async.wait_group 0;" ::: "memory");
      CTAMAP_ACC_END_IF(load, (k & 3) == 0);
      bar_arrive(1 + s, 288);  // stage s full
    }
  } else {  // consumer warpgroups
    CTAMAP_ROLE(consumer);
    float acc = 0.f;
    for (int k = 0; k < k_tiles; ++k) {
      const int s = k % STAGES;
      bar_sync(1 + s, 288);
      CTAMAP_PHASE_FIRST(first_k);
      CTAMAP_ACC_BEGIN_IF(mma, (k & 3) == 0);
      for (int i = threadIdx.x; i < TILE; i += 256) acc += ring[s][i];  // wgmma.mma_async ... wgmma.wait_group
      CTAMAP_ACC_END_IF(mma, (k & 3) == 0);
      if (k + STAGES < k_tiles) bar_arrive(1 + STAGES + s, 288);
    }
    CTAMAP_PHASE(mainloop);
    C[blockIdx.x * 256 + threadIdx.x] = acc;  // epilogue: convert, store (TMA store)
    CTAMAP_PHASE(epilogue);
  }
  CTAMAP_END();  // every warp, producer included (it reaches here after its loop)
}

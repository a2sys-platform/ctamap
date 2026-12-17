// Template: a PDL (programmatic dependent launch) consumer - launched with programmatic stream serialization, it
// becomes resident while its producer still runs, does work that does not need the producer's output (prologue:
// weights to shared memory, L2 prefetch), then waits (griddepcontrol.wait) and consumes.
//
// Level 1 is the whole point here: START (resident), WAITED (released: right after griddepcontrol.wait), END.
// The walk charges [start, producer end] to "producer still working" and [producer end, waited] to "handoff".
// Optional Level 3: prologue (end of the independent part) and MAIN(dep) after the main loads were consumed.
// Trigger early in the PRODUCER (griddepcontrol.launch_dependents) so this kernel can become resident early.
#include <ctamap/ctamap.cuh>

CTAMAP_PHASES(prologue);

extern "C" __global__ void __launch_bounds__(256)
pdl_consumer(const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int n CTAMAP_PARAM) {
  CTAMAP_START();
  __shared__ float sw[256];
  sw[threadIdx.x] = w[threadIdx.x];  // independent of the producer
  __syncthreads();
  CTAMAP_PHASE(prologue);
  asm volatile("griddepcontrol.wait;" ::: "memory");
  CTAMAP_WAITED();
  float s = 0.f;
  for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) s += x[i] * sw[threadIdx.x];
  CTAMAP_MAIN(s);  // after the main loads were consumed (the read cannot move above the computation of s)
  y[blockIdx.x * 256 + threadIdx.x] = s;
  CTAMAP_END();
}

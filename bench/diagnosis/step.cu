// The kernels of one GPU step. Every mark is one line that begins with CTAMAP_.
#include <ctamap/ctamap.cuh>
CTAMAP_PHASES(table, wait_ready, fetch, mix, sent, received, store, out, tail, prep, work, stream, load, products);

#ifndef LIVE
#define LIVE 48
#endif
#ifndef PLAIN
#define PLAIN 1
#endif

__device__ __forceinline__ unsigned long long now() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ int see(const int* p) { int v; asm volatile("ld.volatile.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void tell(int* p, int v) { asm volatile("st.volatile.global.s32 [%0], %1;" ::"l"(p), "r"(v) : "memory"); }
__device__ __forceinline__ void rest(int ns) { const unsigned long long t = now(); while (now() - t < (unsigned long long)ns) asm volatile("nanosleep.u32 32;"); }
__device__ __forceinline__ void let_next_start() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ void wait_for_the_one_before() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
// four values that do not depend on each other, n rounds
__device__ __forceinline__ float turn(float v, int n) {
  float a = v, b = v + 1.f, c = v + 2.f, d = v + 3.f;
  for (int i = 0; i < n; ++i) {
    a = fmaf(a, .999f, .001f);
    b = fmaf(b, .998f, .002f);
    c = fmaf(c, .997f, .003f);
    d = fmaf(d, .996f, .004f);
  }
  return a + b + c + d;
}
// one value, n rounds
__device__ __forceinline__ float chain(float v, int n) {
  for (int i = 0; i < n; ++i) v = fmaf(v, .999f, .001f);
  return v;
}

// Writes x. Every block adds one to *ready when its part is there.
extern "C" __global__ void __launch_bounds__(256) embed(float* x, int n, int rounds, int after, int* ready CTAMAP_PARAM) {
  CTAMAP_START();
  let_next_start();
  CTAMAP_WAITED();
  const int base = blockIdx.x * blockDim.x;
  x[(base + threadIdx.x) % n] = chain(threadIdx.x * .01f, rounds);
  __syncthreads();
  if (threadIdx.x == 0) { __threadfence(); atomicAdd(ready, 1); }
  __syncthreads();
  CTAMAP_PHASE(out);
  x[(base + threadIdx.x) % n + n] = chain(threadIdx.x * .02f, after);
  __syncthreads();
  CTAMAP_PHASE(tail);
  CTAMAP_END();
}

// Starts while embed runs. Waits until all blocks of embed have said that x is there. slope: how much more a later block mixes.
extern "C" __global__ void __launch_bounds__(128) blend(const float* x, float* y, int n, int entries, int rounds, int slope, const int* ready, int goal, int nap,
                                                        int* sent, const int* reply, int number CTAMAP_PARAM) {
  CTAMAP_START();
  __shared__ float angle[128];
  let_next_start();
  if (threadIdx.x == 0)
    while (see(ready) < goal) rest(nap);
  __syncthreads();
  CTAMAP_PHASE(wait_ready);
  angle[threadIdx.x] = chain(threadIdx.x * 1e-4f, entries);
  __syncthreads();
  CTAMAP_PHASE(table);
  float v[LIVE];
  const int base = blockIdx.x * blockDim.x + threadIdx.x;
#pragma unroll
  for (int i = 0; i < LIVE; ++i) v[i] = x[(base + 977 * i) % n] * angle[(threadIdx.x + i) & 127];
  __syncthreads();
  CTAMAP_PHASE(fetch);
  const int mine = rounds + slope * (int)blockIdx.x / (int)gridDim.x;
  for (int r = 0; r < mine; ++r) {
#pragma unroll
    for (int i = 0; i < LIVE; ++i) v[i] = fmaf(v[i], .999f, v[(i + 7) % LIVE] * .001f);
  }
  float sum = 0.f;
#pragma unroll
  for (int i = 0; i < LIVE; ++i) sum += v[i];
  __syncthreads();
  CTAMAP_PHASE(mix);
  if (blockIdx.x == 0 && threadIdx.x == 0) { __threadfence(); tell(sent, number); }
  __syncthreads();
  CTAMAP_SENT();
  if (blockIdx.x == 0 && threadIdx.x == 0) while (see(reply) < number) {}
  __syncthreads();
  CTAMAP_RECEIVED();
  y[base % n] = sum;
  __syncthreads();
  CTAMAP_PHASE(store);
  CTAMAP_END();
}

// Writes x and y: embed and blend in one kernel.
extern "C" __global__ void __launch_bounds__(256) embed_blend(float* x, float* y, int n, int rounds CTAMAP_PARAM) {
  CTAMAP_START();
  let_next_start();
  CTAMAP_WAITED();
  const int base = (blockIdx.x * blockDim.x + threadIdx.x) % n;
  const float v = chain(threadIdx.x * .01f, rounds);
  __syncthreads();
  CTAMAP_PHASE(mix);
  x[base] = v;
  y[base] = v * .5f;
  __syncthreads();
  CTAMAP_PHASE(store);
  CTAMAP_END();
}

// Reads y.
extern "C" __global__ void __launch_bounds__(256) scale(const float* y, float* z, int n, int entries, int rounds CTAMAP_PARAM) {
  CTAMAP_START();
  __shared__ float gain[256];
  gain[threadIdx.x] = turn(threadIdx.x * 1e-3f, entries);
  __syncthreads();
  CTAMAP_PHASE(prep);
  wait_for_the_one_before();
  CTAMAP_WAITED();
  const int at = (blockIdx.x * blockDim.x + threadIdx.x) % n;
  z[at] = turn(y[at] * gain[threadIdx.x], rounds);
  __syncthreads();
  CTAMAP_PHASE(work);
  CTAMAP_END();
}

// On a stream of its own; its result is needed at the end of the step.
extern "C" __global__ void __launch_bounds__(256) stats(float* w, int n, int rounds CTAMAP_PARAM) {
  CTAMAP_START();
  CTAMAP_WAITED();
  w[(blockIdx.x * blockDim.x + threadIdx.x) % n] = turn(threadIdx.x * .03f, rounds);
  __syncthreads();
  CTAMAP_PHASE(work);
  CTAMAP_END();
}

// c = a + s b, n values of 16 bytes
extern "C" __global__ void __launch_bounds__(256) update(const float4* a, const float4* b, float4* c, long long n CTAMAP_PARAM) {
  CTAMAP_START();
  CTAMAP_WAITED();
  for (long long i = blockIdx.x * 256ll + threadIdx.x; i < n; i += 256ll * gridDim.x) {
    const float4 p = a[i], q = b[i];
    c[i] = make_float4(fmaf(q.x, .5f, p.x), fmaf(q.y, .5f, p.y), fmaf(q.z, .5f, p.z), fmaf(q.w, .5f, p.w));
  }
  __syncthreads();
  CTAMAP_PHASE(stream);
  CTAMAP_END();
}

// Products of 64 x 64 tiles, 16 along K at a time; tiles stay in the shared memory.
__device__ __forceinline__ unsigned long long tile_at(const void* p) {  // K-major, swizzle of 128 bytes
  const unsigned long long a = (unsigned)__cvta_generic_to_shared(p);
  return ((a & 0x3FFFFull) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}
extern "C" __global__ void __launch_bounds__(128) project(const int* in, float* out, int steps CTAMAP_PARAM) {
  CTAMAP_START();
  __shared__ __align__(1024) int tile[2][2048];
  CTAMAP_WAITED();
  for (int i = threadIdx.x; i < 4096; i += 128) tile[i >> 11][i & 2047] = in[(blockIdx.x * 4096 + i) & 0xFFFFF];
  __syncthreads();
  CTAMAP_PHASE(load);
  asm volatile("fence.proxy.async;" ::: "memory");
  float acc[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) acc[i] = 0.f;
  const unsigned long long a = tile_at(tile[0]), b = tile_at(tile[1]);
  for (int k = 0; k < steps; ++k) {
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const unsigned long long da = a + 2 * q, db = b + 2 * q;
      asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, 1, 1, 1, 0, 0;"
                   : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]),
                     "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]),
                     "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31])
                   : "l"(da), "l"(db));
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
#if !PLAIN
#pragma unroll
    for (int i = 0; i < 32; ++i) acc[i] *= .5f;
#endif
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
  }
  float sum = 0.f;
#pragma unroll
  for (int i = 0; i < 32; ++i) sum += acc[i];
  out[blockIdx.x * 128 + threadIdx.x] = sum;
  __syncthreads();
  CTAMAP_PHASE(products);
  CTAMAP_END();
}

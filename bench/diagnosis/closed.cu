// Kernels whose source the reader of a map does not get: a library's kernel, and a stand-in for another GPU.
__device__ __forceinline__ unsigned long long now() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ int see(const int* p) { int v; asm volatile("ld.volatile.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void tell(int* p, int v) { asm volatile("st.volatile.global.s32 [%0], %1;" ::"l"(p), "r"(v) : "memory"); }

extern "C" __global__ void __launch_bounds__(256) vendor(float* x, int n, int rounds) {
  float v = threadIdx.x;
  for (int i = 0; i < rounds; ++i) v = fmaf(v, .999f, .001f);
  x[(blockIdx.x * blockDim.x + threadIdx.x) % n] = v;
}
// For the memory's bandwidth, and nothing else of the benchmark: 16 bytes read and 16 written for each of n elements.
struct alignas(16) Four { float v[4]; };
extern "C" __global__ void __launch_bounds__(256) copy(const Four* a, Four* c, long long n) {
  for (long long i = blockIdx.x * 256ll + threadIdx.x; i < n; i += 256ll * gridDim.x) c[i] = a[i];
}
// Block 0 answers number ns after it was sent. The others only sleep until then, one on every SM: with a block on one SM alone, the
// scheduler left that SM out for the kernels after it and put two of their blocks on another.
extern "C" __global__ void other_gpu(const int* sent, int* reply, int number, int ns) {
  if (threadIdx.x) return;
  if (blockIdx.x) {
    while (see(reply) < number) asm volatile("nanosleep.u32 1000;");
    return;
  }
  while (see(sent) < number) {}
  const unsigned long long t = now();
  while (now() - t < (unsigned long long)ns) {}
  tell(reply, number);
}

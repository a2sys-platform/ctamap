// Kernels whose source the reader of a map does not get: a library's kernel, and a stand-in for another GPU.
__device__ __forceinline__ unsigned long long now() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ int see(const int* p) { int v; asm volatile("ld.volatile.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void tell(int* p, int v) { asm volatile("st.volatile.global.s32 [%0], %1;" ::"l"(p), "r"(v) : "memory"); }

extern "C" __global__ void __launch_bounds__(256) vendor(float* x, int n, int rounds) {
  float v = threadIdx.x;
  for (int i = 0; i < rounds; ++i) v = fmaf(v, .999f, .001f);
  x[(blockIdx.x * blockDim.x + threadIdx.x) % n] = v;
}
// answers number ns after it was sent
extern "C" __global__ void other_gpu(const int* sent, int* reply, int number, int ns) {
  if (threadIdx.x) return;
  while (see(sent) < number) {}
  const unsigned long long t = now();
  while (now() - t < (unsigned long long)ns) {}
  tell(reply, number);
}

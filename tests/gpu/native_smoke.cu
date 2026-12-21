// Native executable, no Python hook: a two-stream CUDA graph with a known result.
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <thread>
#define CUDA(call) do { cudaError_t e = (call); if(e != cudaSuccess) { std::fprintf(stderr,"%s: %s\n",#call,cudaGetErrorString(e)); std::exit(1); } } while(0)
__global__ void fill(float* x, float value) { x[threadIdx.x + blockIdx.x * blockDim.x] = value; }
__global__ void add(float* x, float* y, float* z) { int i=threadIdx.x + blockIdx.x*blockDim.x; z[i]=x[i]+y[i]; }
int main() {
  float *x,*y,*z; constexpr int count=4096;
  CUDA(cudaMalloc(&x,count*sizeof(float))); CUDA(cudaMalloc(&y,count*sizeof(float))); CUDA(cudaMalloc(&z,count*sizeof(float)));
  cudaStream_t main,side; CUDA(cudaStreamCreate(&main)); CUDA(cudaStreamCreate(&side));
  cudaEvent_t fork,join; CUDA(cudaEventCreateWithFlags(&fork,cudaEventDisableTiming)); CUDA(cudaEventCreateWithFlags(&join,cudaEventDisableTiming));
  CUDA(cudaStreamBeginCapture(main,cudaStreamCaptureModeGlobal));
  CUDA(cudaEventRecord(fork,main)); CUDA(cudaStreamWaitEvent(side,fork));
  fill<<<16,256,0,main>>>(x,1);
  fill<<<16,256,0,side>>>(y,2); CUDA(cudaEventRecord(join,side)); CUDA(cudaStreamWaitEvent(main,join));
  add<<<16,256,0,main>>>(x,y,z);
  cudaGraph_t graph; CUDA(cudaStreamEndCapture(main,&graph)); cudaGraphExec_t exec; CUDA(cudaGraphInstantiate(&exec,graph,0));
  const char* run = std::getenv("CTAMAP_RUN_DIR");
  if (run) { std::ofstream ready(std::string(run) + "/ready"); ready << "ready"; }
  auto end=std::chrono::steady_clock::now()+std::chrono::seconds(4);
  while(std::chrono::steady_clock::now()<end) { CUDA(cudaGraphLaunch(exec,main)); CUDA(cudaStreamSynchronize(main)); std::this_thread::sleep_for(std::chrono::milliseconds(1)); }
  float result=0; CUDA(cudaMemcpy(&result,z,sizeof(float),cudaMemcpyDeviceToHost));
  CUDA(cudaGraphExecDestroy(exec)); CUDA(cudaGraphDestroy(graph)); CUDA(cudaStreamDestroy(side)); CUDA(cudaStreamDestroy(main));
  CUDA(cudaEventDestroy(fork)); CUDA(cudaEventDestroy(join)); CUDA(cudaFree(x)); CUDA(cudaFree(y)); CUDA(cudaFree(z));
  if(result!=3) { std::fprintf(stderr,"wrong result: %f\n",result); return 1; }
  std::puts("NATIVE_SMOKE_PASS"); return 0;
}

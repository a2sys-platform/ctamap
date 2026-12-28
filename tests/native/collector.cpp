// The native collector on a CUPTI that hands over the buffers written in <run>/buffers. The window is 1000 to 2000 ns.
//   buffer opening|early|final   a buffer delivered before the window, while it is open, or by the forced flush after it
//   KIND LAUNCH STREAM START END   one kernel record; a KIND with the top bit set, or 0, stops the reader like CUPTI does
//   bytes N              N bytes that are no record;  dropped N   what CUPTI says it dropped
#include INJECT
#include <cstdio>
namespace fake {
struct Buffer { std::string when, bytes; };
std::vector<Buffer> buffers; size_t dropped = 0; int asked = 0;
void (*request)(uint8_t**, size_t*, size_t*); void (*complete)(CUcontext, uint32_t, uint8_t*, size_t, size_t);
void deliver(const char* when) {
  for (auto& b : buffers) if (b.when == when) {
    uint8_t* p; size_t size, most; request(&p, &size, &most); std::memcpy(p, b.bytes.data(), b.bytes.size()); complete(nullptr, 0, p, size, b.bytes.size());
  }
}
}
CUptiResult cuptiGetGraphNodeId(CUgraphNode, uint64_t*) { return CUPTI_SUCCESS; }
CUptiResult cuptiGetVersion(uint32_t* v) { *v = CUPTI_API_VERSION; return CUPTI_SUCCESS; }
CUptiResult cuptiGetResultString(CUptiResult r, const char** s) { *s = r == CUPTI_ERROR_INVALID_KIND ? "CUPTI_ERROR_INVALID_KIND" : "CUPTI_ERROR_UNKNOWN"; return CUPTI_SUCCESS; }
CUptiResult cuptiGetTimestamp(uint64_t* t) { if (fake::asked++) { fake::deliver("early"); *t = 2000; } else { fake::deliver("opening"); *t = 1000; } return CUPTI_SUCCESS; }
CUptiResult cuptiActivityEnable(CUpti_ActivityKind) { return CUPTI_SUCCESS; }
CUptiResult cuptiActivityDisable(CUpti_ActivityKind) { return CUPTI_SUCCESS; }
CUptiResult cuptiActivityFlushAll(uint32_t) { fake::deliver("final"); return CUPTI_SUCCESS; }
CUptiResult cuptiActivityFlushPeriod(uint32_t) { return CUPTI_SUCCESS; }
CUptiResult cuptiActivityGetNextRecord(uint8_t* buffer, size_t valid, CUpti_Activity** record) {
  uint8_t* next = *record ? reinterpret_cast<uint8_t*>(*record) + sizeof(KernelActivity) : buffer;
  if (next >= buffer + valid) return CUPTI_ERROR_MAX_LIMIT_REACHED;
  uint32_t kind; std::memcpy(&kind, next, sizeof kind);
  if (kind == 77) return CUPTI_ERROR_UNKNOWN;
  if (kind != CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) return CUPTI_ERROR_INVALID_KIND;
  *record = reinterpret_cast<CUpti_Activity*>(next); return CUPTI_SUCCESS;
}
CUptiResult cuptiActivityGetNumDroppedRecords(CUcontext, uint32_t, size_t* n) { *n = fake::dropped; fake::dropped = 0; return CUPTI_SUCCESS; }
CUptiResult cuptiActivityRegisterCallbacks(decltype(fake::request) r, decltype(fake::complete) c) { fake::request = r; fake::complete = c; return CUPTI_SUCCESS; }
CUptiResult cuptiSubscribe(CUpti_SubscriberHandle*, void (*)(void*, CUpti_CallbackDomain, CUpti_CallbackId, const void*), void*) { return CUPTI_SUCCESS; }
CUptiResult cuptiEnableDomain(uint32_t, CUpti_SubscriberHandle, CUpti_CallbackDomain) { return CUPTI_SUCCESS; }
int main() {
  std::string run = std::getenv("CTAMAP_RUN_DIR"), word; std::ifstream in(run + "/buffers");
  while (in >> word) {
    if (word == "buffer") { in >> word; fake::buffers.push_back({word, ""}); continue; }
    if (word == "dropped") { in >> fake::dropped; continue; }
    auto& bytes = fake::buffers.back().bytes;
    if (word == "bytes") { size_t n; in >> n; bytes.append(n, '\xAB'); continue; }
    KernelActivity r{}; r.kind = CUpti_ActivityKind(std::stoul(word)); in >> r.correlationId >> r.streamId >> r.start >> r.end; r.name = "kernel";
    bytes.append(reinterpret_cast<char*>(&r), sizeof r);
  }
  std::printf("%zu\n", sizeof(KernelActivity)); std::fflush(stdout);
  InitializeInjection();
  for (int i = 0; i < 500 && !exists(("done-" + std::to_string(getpid())).c_str()); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
  _exit(0);
}

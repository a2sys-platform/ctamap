// The native collector on a CUPTI that hands over the buffers written in <run>/buffers. The window is 1000 to 2000 ns.
//   buffer opening|early|final|slow|stuck|late   a buffer delivered before the window, while it is open, or by the forced flush after it;
//                        slow, stuck and late: by another thread. When the flush returns, slow and stuck are still reading
//                        (100 ms, 10 s), and late has only just looked whether the capture is saved
//   KIND LAUNCH STREAM START END DEVICE CONTEXT   one kernel record; a KIND with the top bit set, or 0, stops the reader like CUPTI does
//   bytes N              N bytes that are no record;  cut N   the buffer is valid only up to N bytes before its end
//   copy LAUNCH KIND DOMAIN DEVICE (-1: no context)   a copy call (KIND 2: to the host; DOMAIN 1 driver, 2 runtime), while the window is open
//   nocopies             CUPTI cannot report copy calls
//    dropped N   what CUPTI says it dropped
//   blocked NAME         the file NAME-<pid>.json cannot be written;  noclock   CUPTI gives no time
#include <atomic>
#include <chrono>
#include <thread>
namespace fake {
std::atomic<int> look{0};
// The test puts this around complete()'s look at `saved` (test_native_collector.py).
bool looked(bool saved) { if (int ms = look.exchange(0)) std::this_thread::sleep_for(std::chrono::milliseconds(ms)); return saved; }
}
#include INJECT
#include <cstdio>
#include <sys/stat.h>
namespace fake {
struct Buffer { std::string when, bytes; size_t cut = 0; };
struct Copy { uint32_t launch; int kind, domain, device; };
std::vector<Copy> copies; bool nocopies = false;
void (*call)(void*, CUpti_CallbackDomain, CUpti_CallbackId, const void*);
std::vector<Buffer> buffers; size_t dropped = 0; int asked = 0; bool noclock = false; std::atomic<int> hold{0};
void (*request)(uint8_t**, size_t*, size_t*); void (*complete)(CUcontext, uint32_t, uint8_t*, size_t, size_t);
void deliver(const char* when) {
  for (auto& b : buffers) if (b.when == when) {
    uint8_t* p; size_t size, most; request(&p, &size, &most); std::memcpy(p, b.bytes.data(), b.bytes.size()); complete(nullptr, 0, p, size, b.bytes.size() - b.cut);
  }
}
}
CUptiResult cuptiGetGraphNodeId(CUgraphNode, uint64_t*) { return CUPTI_SUCCESS; }
CUptiResult cuptiGetVersion(uint32_t* v) { *v = CUPTI_API_VERSION; return CUPTI_SUCCESS; }
CUptiResult cuptiGetResultString(CUptiResult r, const char** s) { *s = r == CUPTI_ERROR_INVALID_KIND ? "CUPTI_ERROR_INVALID_KIND" : "CUPTI_ERROR_UNKNOWN"; return CUPTI_SUCCESS; }
CUptiResult cuptiGetTimestamp(uint64_t* t) { if (fake::noclock) return CUPTI_ERROR_UNKNOWN; if (fake::asked++) {
  for (auto& c : fake::copies) for (auto site : {CUPTI_API_ENTER, CUPTI_API_EXIT}) {
    struct { void* d; const void* s; size_t n; int kind; } args{nullptr, nullptr, 4, c.kind};
    CUpti_CallbackData data{site, &args, c.device < 0 ? nullptr : reinterpret_cast<CUcontext>(intptr_t(c.device + 1)), c.launch}; fake::call(nullptr, CUpti_CallbackDomain(c.domain), 0, &data);
  }
  fake::deliver("early"); *t = 2000; } else { fake::deliver("opening"); *t = 1000; } return CUPTI_SUCCESS; }
CUptiResult cuptiActivityEnable(CUpti_ActivityKind) { return CUPTI_SUCCESS; }
CUptiResult cuptiActivityDisable(CUpti_ActivityKind) { return CUPTI_SUCCESS; }
CUptiResult cuptiActivityFlushAll(uint32_t) {
  fake::deliver("final");
  for (const char* when : {"slow", "stuck", "late"}) for (auto& b : fake::buffers) if (b.when == when) {
    auto& wait = when[0] == 'l' ? fake::look : fake::hold;
    wait = when[1] == 't' ? 10000 : 100; std::thread([when] { fake::deliver(when); }).detach();
    while (wait) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return CUPTI_SUCCESS;
}
CUptiResult cuptiActivityFlushPeriod(uint32_t) { return CUPTI_SUCCESS; }
CUptiResult cuptiActivityGetNextRecord(uint8_t* buffer, size_t valid, CUpti_Activity** record) {
  uint8_t* next = *record ? reinterpret_cast<uint8_t*>(*record) + sizeof(KernelActivity) : buffer;
  if (next >= buffer + valid) return CUPTI_ERROR_MAX_LIMIT_REACHED;
  uint32_t kind; std::memcpy(&kind, next, sizeof kind);
  if (kind == 77) return CUPTI_ERROR_UNKNOWN;
  if (kind != CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) return CUPTI_ERROR_INVALID_KIND;
  *record = reinterpret_cast<CUpti_Activity*>(next); return CUPTI_SUCCESS;
}
CUptiResult cuptiActivityGetNumDroppedRecords(CUcontext, uint32_t, size_t* n) { if (int ms = fake::hold.exchange(0)) std::this_thread::sleep_for(std::chrono::milliseconds(ms)); *n = fake::dropped; fake::dropped = 0; return CUPTI_SUCCESS; }
CUptiResult cuptiActivityRegisterCallbacks(decltype(fake::request) r, decltype(fake::complete) c) { fake::request = r; fake::complete = c; return CUPTI_SUCCESS; }
CUptiResult cuptiSubscribe(CUpti_SubscriberHandle*, void (*f)(void*, CUpti_CallbackDomain, CUpti_CallbackId, const void*), void*) { fake::call = f; return CUPTI_SUCCESS; }
CUptiResult cuptiGetDeviceId(CUcontext c, uint32_t* d) { *d = uint32_t(reinterpret_cast<intptr_t>(c)) - 1; return CUPTI_SUCCESS; }
CUptiResult cuptiEnableCallback(uint32_t, CUpti_SubscriberHandle, CUpti_CallbackDomain, CUpti_CallbackId) { return fake::nocopies ? CUPTI_ERROR_UNKNOWN : CUPTI_SUCCESS; }
CUptiResult cuptiEnableDomain(uint32_t, CUpti_SubscriberHandle, CUpti_CallbackDomain) { return CUPTI_SUCCESS; }
int main() {
  std::string run = std::getenv("CTAMAP_RUN_DIR"), word; std::ifstream in(run + "/buffers");
  while (in >> word) {
    if (word == "buffer") { in >> word; fake::buffers.push_back({word, "", 0}); continue; }
    if (word == "blocked") { in >> word; mkdir((run + "/" + word + "-" + std::to_string(getpid()) + ".json").c_str(), 0700); continue; }
    if (word == "noclock") { fake::noclock = true; continue; }
    if (word == "nocopies") { fake::nocopies = true; continue; }
    if (word == "copy") { fake::Copy c; in >> c.launch >> c.kind >> c.domain >> c.device; fake::copies.push_back(c); continue; }
    if (word == "dropped") { in >> fake::dropped; continue; }
    auto& bytes = fake::buffers.back().bytes;
    if (word == "cut") { in >> fake::buffers.back().cut; continue; }
    if (word == "bytes") { size_t n; in >> n; bytes.append(n, '\xAB'); continue; }
    KernelActivity r{}; r.kind = CUpti_ActivityKind(std::stoul(word)); in >> r.correlationId >> r.streamId >> r.start >> r.end >> r.deviceId >> r.contextId; r.name = "kernel";
    bytes.append(reinterpret_cast<char*>(&r), sizeof r);
  }
  std::printf("%zu\n", sizeof(KernelActivity)); std::fflush(stdout);
  InitializeInjection();
  for (int i = 0; i < 500 && !exists(("done-" + std::to_string(getpid())).c_str()) && !exists(("error-" + std::to_string(getpid())).c_str()); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
  _exit(0);
}

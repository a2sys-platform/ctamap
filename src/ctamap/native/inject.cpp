// Package-owned CUDA injection collector. No Python runtime and no per-kernel host callback.
#include <cupti.h>
#include <cupti_activity.h>
#include <cupti_callbacks.h>
#include <cupti_driver_cbid.h>
#include <cupti_runtime_cbid.h>
#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <link.h>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

#if CUPTI_API_VERSION == 26
using KernelActivity = CUpti_ActivityKernel9;
constexpr bool same_records(uint32_t api) { return api == 26; }
#elif CUPTI_API_VERSION == 130000 || CUPTI_API_VERSION == 130001
using KernelActivity = CUpti_ActivityKernel10;
constexpr bool same_records(uint32_t api) { return api == 130000 || api == 130001; }
#else
#error "ctamap native collector supports CUPTI 12.8 or 13.0; unknown record ABI"
#endif

namespace {
// Own the name: CUPTI's record and name pointers need not survive the callback.
struct Row {
  size_t name_offset;
  uint64_t start, end, graph_node;
  uint32_t correlation, stream, device;
  int32_t gx, gy, gz, bx, by, bz;
};
struct Batch {
  std::vector<Row> rows;
  std::string names;  // NUL-separated; offsets survive reallocations and batch moves.
};
// Kernels of one stream start in launch order, and correlation numbers grow with every launch.
struct Order {
  uint32_t device, context, stream;
  uint32_t before = 0;                    // last launch seen to start before the window
  uint32_t first = UINT32_MAX, last = 0;  // launches seen to start in the window
  uint32_t after = UINT32_MAX;            // first launch seen to start after the window
  uint64_t lost = 0, outside = 0;         // kernels with a start but no end, by that start
  std::vector<uint32_t> untimed;          // launches of kernels without a start: not finished, or not measured
  // Can a launch without a start not have run in the window? Threads sharing a stream swap neighbouring launches, so the
  // launch has to lie beyond every launch seen in the window as well. A launch before the window that is still running
  // blocks its stream: without a later start on the stream, `before` proves nothing.
  bool outside_window(uint32_t launch) const {
    if (before > after) return false;
    const bool moved_on = first != UINT32_MAX || after != UINT32_MAX;
    return (moved_on && launch < std::min(before, first)) || launch > std::max(after, last);
  }
};
struct State {
  std::string run, error;
  std::set<std::string> errors;
  std::vector<Order> order;
  uint64_t unread = 0;       // bytes of completed buffers that CUPTI did not hand out as records
  uint64_t unreadable = 0;   // the part of them that does not look like kernel records either
  std::atomic<bool> flushing{false};  // the forced flush after the window
  std::atomic<int> reading{0};        // complete() calls in progress
  std::mutex mu;
  std::atomic<uint64_t> begin{0}, end{0};
  std::atomic<bool> saved{false};
  bool window_activity = false;
  uint64_t dropped = 0;
  std::vector<Batch> batches;
  std::vector<std::string> graphs;
  std::set<std::vector<uint64_t>> graph_keys;
  CUpti_SubscriberHandle subscriber{};
  bool sees_copies = false;
  struct Copy { uint32_t correlation, device; };
  std::vector<Copy> copies;  // to the host, in call order: a step ends with one
};
// Callbacks may outlive application static destructors. Keep state valid until process exit.
State* state = nullptr;
void append_quoted(std::string& out, const char* text) {
  out += '"';
  const char* first = text ? text : "";
  for (const char* p = first; *p; ++p) {
    unsigned char c = *p;
    if (c >= 32 && c != '"' && c != '\\') continue;
    out.append(first, p - first);
    if (c < 32) { char b[7]; snprintf(b, sizeof(b), "\\u%04x", c); out += b; }
    else { out += '\\'; out += char(c); }
    first = p + 1;
  }
  out.append(first);
  out += '"';
}
std::string quote(const char* text) {
  std::string out;
  append_quoted(out, text);
  return out;
}
bool write(const std::string& name, const std::string& data) {
  auto path = state->run + "/" + name, tmp = path + ".tmp";
  std::ofstream f(tmp);
  f << data;
  f.close();
  return f && rename(tmp.c_str(), path.c_str()) == 0;
}
void add_error(const std::string& text) {  // with state->mu held
  if (state->errors.size() < 8 && state->errors.insert(text).second) state->error += (state->error.empty() ? "" : "; ") + text;
}
void error(const std::string& text) { std::lock_guard<std::mutex> lock(state->mu); add_error(text); }
bool check(CUptiResult result, const char* what) {
  if (result == CUPTI_SUCCESS) return true;
  const char* text = nullptr; cuptiGetResultString(result, &text);
  error(std::string(what) + ": " + (text ? text : "unknown CUPTI error")); return false;
}
bool exists(const char* name) { return access((state->run + "/" + name).c_str(), F_OK) == 0; }
void CUPTIAPI request(uint8_t** buffer, size_t* size, size_t* max_records) {
  *size = 4 * 1024 * 1024; *max_records = 0;
  *buffer = static_cast<uint8_t*>(std::malloc(*size));
  if (!*buffer) { *size = 0; error("activity buffer allocation failed"); }
}
Order& order_of(std::vector<Order>& all, uint32_t device, uint32_t context, uint32_t stream) {
  for (auto& o : all) if (o.stream == stream && o.context == context && o.device == device) return o;
  all.push_back({device, context, stream});
  return all.back();
}
bool is_kernel(uint32_t kind) { return kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL || kind == CUPTI_ACTIVITY_KIND_KERNEL; }
// A forced flush also returns the buffer that CUPTI is writing. The record of a launch still in progress has the top bit
// of its kind set, and cuptiActivityGetNextRecord stops there with CUPTI_ERROR_INVALID_KIND ("incomplete or invalid"; seen
// with CUPTI 12.8, not documented). Note the launches from there on; judge() decides whether they can belong to the window.
// A start in the window counts as lost. Any other start is not used, as CUPTI has not declared the record valid.
// Returns false when some bytes do not look like such records.
bool read_unfinished(const uint8_t* at, size_t bytes, std::vector<Order>& order) {
  if (!bytes || bytes % sizeof(KernelActivity)) return false;
  for (const uint8_t* end = at + bytes; at < end; at += sizeof(KernelActivity)) {
    KernelActivity r; std::memcpy(&r, at, sizeof r);
    if (!is_kernel(uint32_t(r.kind) & 0x7fffffffu) || !r.correlationId) return false;
    auto& o = order_of(order, r.deviceId, r.contextId, r.streamId);
    if (r.start >= state->begin.load() && r.start <= state->end.load()) ++o.lost;
    else o.untimed.push_back(r.correlationId);
  }
  return true;
}
void CUPTIAPI complete(CUcontext context, uint32_t stream, uint8_t* buffer, size_t size, size_t valid) {
  if (!state) { std::free(buffer); return; }
  struct Reading { Reading() { ++state->reading; } ~Reading() { --state->reading; } } reading;
  if (state->saved.load()) { std::free(buffer); return; }
  Batch batch;
  auto& rows = batch.rows;
  std::vector<Order> order;
  size_t read = 0;  // bytes of the records read
  CUpti_Activity* record = nullptr;
  CUptiResult result;
  while ((result = cuptiActivityGetNextRecord(buffer, valid, &record)) == CUPTI_SUCCESS) {
    if (!is_kernel(record->kind)) continue;
    // The delivered record type is versioned; runtime must match the build header.
    auto* r = reinterpret_cast<KernelActivity*>(record);
    read = reinterpret_cast<uint8_t*>(record) - buffer + sizeof(KernelActivity);
    uint64_t begin = state->begin.load(), end = state->end.load();
    if (!begin) continue;
    auto& o = order_of(order, r->deviceId, r->contextId, r->streamId);
    const uint32_t launch = r->correlationId;
    const bool ended = r->end >= r->start;
    if (!r->start) { o.untimed.push_back(launch); continue; }
    if (r->start < begin) { o.before = std::max(o.before, launch); o.outside += !ended; continue; }
    if (end && r->start > end) { o.after = std::min(o.after, launch); o.outside += !ended; continue; }
    o.first = std::min(o.first, launch); o.last = std::max(o.last, launch);
    if (!ended) { ++o.lost; continue; }
    if (rows.empty()) {
      rows.reserve(valid / sizeof(KernelActivity));
      batch.names.reserve(rows.capacity() * 64);
    }
    const char* name = r->name ? r->name : "";
    size_t offset = batch.names.size();
    batch.names.append(name, std::strlen(name) + 1);
    rows.push_back({offset, r->start, r->end, r->graphNodeId,
                    r->correlationId, r->streamId, r->deviceId, r->gridX, r->gridY, r->gridZ,
                    r->blockX, r->blockY, r->blockZ});
  }
  size_t unread = 0, unreadable = 0;
  if (result != CUPTI_ERROR_MAX_LIMIT_REACHED) {
    unread = valid > read ? valid - read : 0;
    if (result != CUPTI_ERROR_INVALID_KIND || !state->flushing.load() || !read_unfinished(buffer + read, unread, order)) {
      unreadable = unread;
      check(result, "activity records");
    }
  }
  size_t dropped = 0; check(cuptiActivityGetNumDroppedRecords(context, stream, &dropped), "dropped records");
  { std::lock_guard<std::mutex> lock(state->mu); state->dropped += dropped;
    state->unread += unread; state->unreadable += unreadable;
    for (auto& o : order) {
      auto& all = order_of(state->order, o.device, o.context, o.stream);
      all.before = std::max(all.before, o.before); all.after = std::min(all.after, o.after);
      all.first = std::min(all.first, o.first); all.last = std::max(all.last, o.last);
      all.lost += o.lost; all.outside += o.outside;
      all.untimed.insert(all.untimed.end(), o.untimed.begin(), o.untimed.end());
    }
    if (!rows.empty()) state->batches.push_back(std::move(batch)); }
  std::free(buffer);
}
template<class Fn> Fn driver(const char* name) {
  static void* lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
  auto f = lib ? reinterpret_cast<Fn>(dlsym(lib, name)) : nullptr;
  if (!f) error(std::string("CUDA driver symbol unavailable: ") + name);
  return f;
}
void graph(CUgraph g) {
  if (!g) return;
  auto nodes_fn = driver<decltype(&cuGraphGetNodes)>("cuGraphGetNodes");
  auto type_fn = driver<decltype(&cuGraphNodeGetType)>("cuGraphNodeGetType");
  auto edges_fn = driver<CUresult (*)(CUgraph, CUgraphNode*, CUgraphNode*, CUgraphEdgeData*, size_t*)>("cuGraphGetEdges_v2");
  if (!nodes_fn || !type_fn || !edges_fn) return;
  size_t n = 0;
  if (nodes_fn(g, nullptr, &n) != CUDA_SUCCESS) { error("graph node count failed"); return; }
  std::vector<CUgraphNode> nodes(n);
  if (nodes_fn(g, nodes.data(), &n) != CUDA_SUCCESS) { error("graph nodes failed"); return; }
  std::vector<uint64_t> key; std::map<CUgraphNode, uint64_t> ids;
  std::ostringstream out; out << "{\"nodes\":[";
  for (size_t i = 0; i < n; ++i) {
    uint64_t id = 0; CUgraphNodeType type;
    if (!check(cuptiGetGraphNodeId(nodes[i], &id), "graph node id") || type_fn(nodes[i], &type) != CUDA_SUCCESS) return;
    key.push_back(id); ids[nodes[i]] = id;
    if (i) out << ','; out << '[' << id << ',' << int(type) << ']';
  }
  { std::lock_guard<std::mutex> lock(state->mu); if (state->graph_keys.count(key)) return; }
  size_t count = 0;
  if (edges_fn(g, nullptr, nullptr, nullptr, &count) != CUDA_SUCCESS) { error("graph edge count failed"); return; }
  std::vector<CUgraphNode> from(count), to(count); std::vector<CUgraphEdgeData> data(count);
  if (count && edges_fn(g, from.data(), to.data(), data.data(), &count) != CUDA_SUCCESS) { error("graph edges failed"); return; }
  out << "],\"edges\":[";
  for (size_t i = 0; i < count; ++i) {
    if (!ids.count(from[i]) || !ids.count(to[i])) { error("unknown graph edge endpoint"); return; }
    if (i) out << ',';
    out << '[' << ids[from[i]] << ',' << ids[to[i]] << ','
        << quote(data[i].type == 1 ? "programmatic" : "completion") << ']';
  }
  out << "]}";
  std::lock_guard<std::mutex> lock(state->mu);
  if (state->graph_keys.insert(key).second) state->graphs.push_back(out.str());
}
// A server hands the result of each step to the host. Only these calls have a callback, so a launch costs nothing more.
constexpr std::pair<CUpti_CallbackDomain, CUpti_CallbackId> COPIES[] = {
    {CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy_v3020},
    {CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy_ptds_v7000},
    {CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaMemcpyAsync_v3020},
    {CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaMemcpyAsync_ptsz_v7000},
    {CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoH_v2},
    {CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoH_v2_ptds},
    {CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoHAsync_v2},
    {CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoHAsync_v2_ptsz}};
struct CopyArguments { void* dst; const void* src; size_t count; int kind; };  // the head of all four runtime calls
void copy_call(CUpti_CallbackDomain domain, const void* data) {
  const auto* call = static_cast<const CUpti_CallbackData*>(data);
  if (call->callbackSite != CUPTI_API_ENTER) return;
  if (domain == CUPTI_CB_DOMAIN_RUNTIME_API && static_cast<const CopyArguments*>(call->functionParams)->kind != 2) return;  // device to host
  uint32_t device = UINT32_MAX;  // not known
  if (!call->context || cuptiGetDeviceId(call->context, &device) != CUPTI_SUCCESS) device = UINT32_MAX;
  std::lock_guard<std::mutex> lock(state->mu);
  auto& all = state->copies;
  if (!all.empty() && all.back().correlation == call->correlationId) return;  // the driver call inside a runtime call
  if (!state->begin.load() && all.size() >= 4096) all.erase(all.begin(), all.begin() + 2048);
  all.push_back({call->correlationId, device});
}
void CUPTIAPI callback(void*, CUpti_CallbackDomain domain, CUpti_CallbackId id, const void* data) {
  if (!state->saved.load() && (domain == CUPTI_CB_DOMAIN_RUNTIME_API || domain == CUPTI_CB_DOMAIN_DRIVER_API)) return copy_call(domain, data);
  if (domain != CUPTI_CB_DOMAIN_RESOURCE || state->saved.load()) return;
  if (id != CUPTI_CBID_RESOURCE_GRAPH_CLONED && id != CUPTI_CBID_RESOURCE_GRAPHEXEC_CREATED) return;
  const auto* resource = static_cast<const CUpti_ResourceData*>(data);
  const auto* gd = static_cast<const CUpti_GraphData*>(resource->resourceDescriptor);
  if (gd) { graph(gd->graph); graph(gd->originalGraph); }
}
std::string array(const std::vector<std::string>& values) {
  std::ostringstream out; out << '[';
  for (size_t i = 0; i < values.size(); ++i) { if (i) out << ','; out << values[i]; }
  return out.str() + ']';
}
// Unfinished kernels: by their start if they have one, else by the launch order on their stream.
// Any other may have run in the window, so the capture is not complete.
void judge(uint64_t& outside, uint64_t& possible) {
  outside = possible = 0;
  std::lock_guard<std::mutex> lock(state->mu);
  for (const auto& o : state->order) {
    outside += o.outside; possible += o.lost;
    for (uint32_t launch : o.untimed) ++(o.outside_window(launch) ? outside : possible);
  }
}
void save() {
  if (state->saved.exchange(true)) return;
  // A buffer that another thread is still reading may hold kernels of the window.
  for (int i = 0; state->reading.load() && i < 2000; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  if (state->reading.load()) error("an activity buffer was still being read when the capture was saved");
  uint64_t outside, possible;
  judge(outside, possible);
  if (possible) error("unfinished kernels that may belong to the window: " + std::to_string(possible) + " (still running at the flush after it, or not measured)");
  std::lock_guard<std::mutex> lock(state->mu);
  if (state->unreadable) add_error(std::to_string(state->unreadable) + " bytes of activity records not read");
  std::string pid = std::to_string(getpid());
  std::string head = "\"pid\":" + pid + ",\"collector\":\"native\",\"window_cupti_ns\":[" + std::to_string(state->begin.load()) + ',' +
                     std::to_string(state->end.load()) + "],\"dropped\":" + std::to_string(state->dropped);
  // Serialize only after the final activity flush, without constructing another full trace in memory.
  auto path = state->run + "/kernels-" + pid + ".json", tmp = path + ".tmp";
  std::ofstream out(tmp);
  out << "{\"schema\":\"ctamap.kernels/1\"," << head
      << ",\"fields\":[\"name\",\"start\",\"end\",\"correlation\",\"stream\",\"device\",\"graph_node\",\"grid\",\"block\"],\"records\":[";
  size_t count = 0;
  std::string chunk;
  chunk.reserve(65536);
  auto number = [&](auto value) {
    char digits[32];  // at most 20 decimal digits for any activity field
    chunk.append(digits, std::to_chars(digits, digits + sizeof digits, value).ptr);
  };
  for (const auto& batch : state->batches) {
    for (const auto& r : batch.rows) {
      if (count++) chunk += ',';
      chunk += '[';
      append_quoted(chunk, batch.names.data() + r.name_offset);
      for (uint64_t v : {r.start, r.end, uint64_t(r.correlation), uint64_t(r.stream), uint64_t(r.device), r.graph_node}) {
        chunk += ','; number(v);
      }
      chunk += ",["; number(r.gx); chunk += ','; number(r.gy); chunk += ','; number(r.gz);
      chunk += "],["; number(r.bx); chunk += ','; number(r.by); chunk += ','; number(r.bz);
      chunk += "]]";
      if (chunk.size() >= 65536) { out << chunk; chunk.clear(); }
    }
  }
  out << chunk;
  state->batches.clear();
  out << "],\"copies_to_host\":";  // null: not known
  if (!state->sees_copies) out << "null";
  for (size_t i = 0; state->sees_copies && i < state->copies.size(); ++i) {
    const auto [correlation, device] = state->copies[i];
    out << (i ? ",[" : "[[") << correlation << ',';
    if (device == UINT32_MAX) out << "null]"; else out << device << ']';
  }
  if (state->sees_copies) out << (state->copies.empty() ? "[]" : "]");
  out << '}';
  out.close();
  if (!out || rename(tmp.c_str(), path.c_str())) add_error("kernel trace write failed");
  if (!write("graphs-" + pid + ".json",
             "{\"schema\":\"ctamap.graphs/1\",\"pid\":" + pid + ",\"graphs\":" + array(state->graphs) + '}'))
    add_error("graph trace write failed");
  write("done-" + pid, '{' + head + ",\"records\":" + std::to_string(count) +
        ",\"untimed_outside\":" + std::to_string(outside) + ",\"untimed_possible\":" + std::to_string(possible) +
        ",\"unread_bytes\":" + std::to_string(state->unread) + ",\"error\":" + (state->error.empty() ? "null" : quote(state->error.c_str())) + '}');
}
// A CUPTI already loaded from another file. Two copies in one process fail to subscribe or stop the process.
std::string other_cupti(const std::string& own) {
  std::pair<const std::string*, std::string> found{&own, ""};
  dl_iterate_phdr([](dl_phdr_info* info, size_t, void* data) {
    auto& [mine, other] = *static_cast<std::pair<const std::string*, std::string>*>(data);
    const char* name = info->dlpi_name ? std::strrchr(info->dlpi_name, '/') : nullptr;
    if (!name || std::strncmp(name, "/libcupti.so", 12)) return 0;
    char path[PATH_MAX];
    std::string real = realpath(info->dlpi_name, path) ? path : info->dlpi_name;
    if (real == *mine) return 0;
    other = real; return 1;
  }, &found);
  return found.second;
}
std::string own_cupti() {
  Dl_info info; char path[PATH_MAX];
  if (!dladdr(reinterpret_cast<void*>(&cuptiGetVersion), &info) || !info.dli_fname) return "";
  return realpath(info.dli_fname, path) ? path : info.dli_fname;
}
// The parent may only judge this pid as ended if both count pids in the same namespace.
std::string seen() {
  char ns[64]; const ssize_t n = readlink("/proc/self/ns/pid", ns, sizeof ns - 1);
  return std::string("{\"collector\":\"native\",\"pidns\":") + (n > 0 ? '"' + std::string(ns, n) + '"' : "null") + '}';
}
// "seen" too: profile waits for processes it has seen, and this one will not finish.
void refuse(const std::string& text) {
  const std::string pid = std::to_string(getpid());
  write("seen-" + pid, seen());
  write("error-" + pid, "{\"error\":" + quote(text.c_str()) + '}');
}
void refuse_with_errors() {
  std::string why;
  { std::lock_guard<std::mutex> lock(state->mu); why = state->error; }
  refuse(why);
}
bool one_cupti() {
  std::string own = own_cupti(), other = own.empty() ? "" : other_cupti(own);
  if (other.empty()) return true;
  refuse("two CUPTI libraries in one process: the collector uses " + own + ", the process loaded " + other +
         "; set CUPTI_HOME to the one the process loads");
  return false;
}
void watch() {
  using namespace std::chrono_literals;
  while (!exists("arm")) std::this_thread::sleep_for(10ms);
  if (!one_cupti()) return;  // loaded after the injection
  // In manual mode the PM worker also wakes on arm. Do not acknowledge
  // readiness to the workload before all requested devices are sampling.
  if (exists("pm-ready")) {
    while (!exists("pm-started")) {
      if (exists("pm-error") || exists("disarm")) {
        write("error-" + std::to_string(getpid()), R"({"error":"PM did not start before disarm"})");
        return;
      }
      std::this_thread::sleep_for(1ms);
    }
  }
  if (state->window_activity &&
      !check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL), "arm kernel activity")) {
    refuse_with_errors();
    return;
  }
  uint64_t t = 0;
  if (!check(cuptiGetTimestamp(&t), "begin timestamp")) {
    refuse_with_errors();
    return;
  }
  state->begin = t;
  write("armed-" + std::to_string(getpid()), "{\"begin_ns\":" + std::to_string(t) + "}");
  while (!exists("disarm")) std::this_thread::sleep_for(10ms);
  check(cuptiGetTimestamp(&t), "end timestamp"); state->end = t;
  // The manual window handshake requires the caller to finish GPU work
  // before disarm. Keep the drain grace period for unsynchronized captures.
  if (!state->window_activity) std::this_thread::sleep_for(200ms);
  state->flushing = true;
  check(cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED), "final activity flush");
  if (state->window_activity)
    check(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL), "disarm kernel activity");
  save();
}
} // namespace
extern "C" int InitializeInjection() {
  static std::once_flag once;
  std::call_once(once, [] {
    const char* dir = std::getenv("CTAMAP_RUN_DIR"); if (!dir) return;
    state = new State; state->run = dir;
    if (!one_cupti()) return;
    uint32_t api = 0;
    if (!check(cuptiGetVersion(&api), "CUPTI version") || !same_records(api)) {
      refuse("CUPTI runtime API " + std::to_string(api) + " from " + own_cupti() + " does not match the collector build header " +
             std::to_string(CUPTI_API_VERSION) + "; the library may come from LD_LIBRARY_PATH");
      return;
    }
    // Graph creation can predate the requested window. Only defer kernel activity.
    state->window_activity = exists("window-activity");
    bool ok = check(cuptiActivityRegisterCallbacks(request, complete), "activity callbacks") &&
              check(cuptiSubscribe(&state->subscriber, callback, nullptr), "graph subscription") &&
              check(cuptiEnableDomain(1, state->subscriber, CUPTI_CB_DOMAIN_RESOURCE), "resource callbacks") &&
              (state->window_activity || check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL), "kernel activity")) &&
              check(cuptiActivityFlushPeriod(100), "flush period");
    if (!ok) { refuse(state->error); return; }
    state->sees_copies = true;
    for (auto [domain, id] : COPIES) state->sees_copies &= cuptiEnableCallback(1, state->subscriber, domain, id) == CUPTI_SUCCESS;
    write("seen-" + std::to_string(getpid()), seen());
    std::thread(watch).detach();
  });
  return 1;
}

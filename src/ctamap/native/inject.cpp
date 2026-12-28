// Package-owned CUDA injection collector. No Python runtime and no per-kernel host callback.
#include <cupti.h>
#include <cupti_activity.h>
#include <cupti_callbacks.h>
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
struct State {
  std::string run, error;
  std::mutex mu;
  std::atomic<uint64_t> begin{0}, end{0};
  std::atomic<bool> saved{false};
  bool window_activity = false;
  uint64_t dropped = 0;
  std::vector<Batch> batches;
  std::vector<std::string> graphs;
  std::set<std::vector<uint64_t>> graph_keys;
  CUpti_SubscriberHandle subscriber{};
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
void error(const std::string& text) {
  std::lock_guard<std::mutex> lock(state->mu);
  if (state->error.empty()) state->error = text;
}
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
void CUPTIAPI complete(CUcontext context, uint32_t stream, uint8_t* buffer, size_t size, size_t valid) {
  if (!state || state->saved.load()) { std::free(buffer); return; }
  Batch batch;
  auto& rows = batch.rows;
  CUpti_Activity* record = nullptr;
  CUptiResult result;
  while ((result = cuptiActivityGetNextRecord(buffer, valid, &record)) == CUPTI_SUCCESS) {
    if (record->kind != CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL && record->kind != CUPTI_ACTIVITY_KIND_KERNEL) continue;
    // The delivered record type is versioned; runtime must match the build header.
    auto* r = reinterpret_cast<KernelActivity*>(record);
    uint64_t begin = state->begin.load(), end = state->end.load();
    if (!begin || r->start < begin || (end && r->start > end)) continue;
    if (!r->end || r->end < r->start) { error("incomplete kernel activity record"); continue; }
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
  if (result != CUPTI_ERROR_MAX_LIMIT_REACHED) check(result, "activity records");
  size_t dropped = 0; check(cuptiActivityGetNumDroppedRecords(context, stream, &dropped), "dropped records");
  { std::lock_guard<std::mutex> lock(state->mu); state->dropped += dropped;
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
void CUPTIAPI callback(void*, CUpti_CallbackDomain domain, CUpti_CallbackId id, const void* data) {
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
void save() {
  if (state->saved.exchange(true)) return;
  std::lock_guard<std::mutex> lock(state->mu);
  std::string pid = std::to_string(getpid());
  std::string head = "\"pid\":" + pid + ",\"collector\":\"native\",\"dropped\":" + std::to_string(state->dropped);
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
  out << "]}";
  out.close();
  if ((!out || rename(tmp.c_str(), path.c_str())) && state->error.empty()) state->error = "kernel trace write failed";
  if (!write("graphs-" + pid + ".json",
             "{\"schema\":\"ctamap.graphs/1\",\"pid\":" + pid + ",\"graphs\":" + array(state->graphs) + '}') &&
      state->error.empty()) state->error = "graph trace write failed";
  write("done-" + pid, '{' + head + ",\"records\":" + std::to_string(count) +
        ",\"error\":" + (state->error.empty() ? "null" : quote(state->error.c_str())) + '}');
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
// "seen" too: profile waits for processes it has seen, and this one will not finish.
void refuse(const std::string& text) {
  const std::string pid = std::to_string(getpid());
  write("seen-" + pid, "{\"collector\":\"native\"}");
  write("error-" + pid, "{\"error\":" + quote(text.c_str()) + '}');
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
    write("error-" + std::to_string(getpid()), "{\"error\":\"cannot enable window activity\"}");
    return;
  }
  uint64_t t = 0;
  if (!check(cuptiGetTimestamp(&t), "begin timestamp")) {
    write("error-" + std::to_string(getpid()), R"({"error":"cannot get begin timestamp"})");
    return;
  }
  state->begin = t;
  write("armed-" + std::to_string(getpid()), "{\"begin_ns\":" + std::to_string(t) + "}");
  while (!exists("disarm")) std::this_thread::sleep_for(10ms);
  check(cuptiGetTimestamp(&t), "end timestamp"); state->end = t;
  // The manual window handshake requires the caller to finish GPU work
  // before disarm. Keep the drain grace period for unsynchronized captures.
  if (!state->window_activity) std::this_thread::sleep_for(200ms);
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
    write("seen-" + std::to_string(getpid()), "{\"collector\":\"native\"}");
    std::thread(watch).detach();
  });
  return 1;
}

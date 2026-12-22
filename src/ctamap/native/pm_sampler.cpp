// License: pending approval (Apache-2.0 proposed), see LICENSE
// CUPTI PM sampling (hardware performance-monitor counters sampled at a fixed GPU-time interval) behind a small C
// API for ctypes (ctamap/counters.py). Built on the GPU machine against the CUPTI headers of the CUDA toolkit (or of
// the nvidia-cuda-cupti wheel) and linked to the same libcupti that cupti-python loads, so kernel activity tracing
// (ctamap/cupti.py) and PM sampling share one CUPTI in one process.
//
// Use: pms_open(device, "m1,m2,...", interval_ns, hw_buffer_bytes, max_samples) -> handle (>= 0) or -1
//      pms_start(h); ... GPU work ...; pms_stop(h); pms_decode(h)  (decodes everything recorded, evaluates every
//      completed sample into the handle's table); pms_count(h); pms_read(h, t0, t1, values, n); pms_close(h).
// Errors: every call returns < 0 on failure and pms_error() gives the message of the last failure.
// Sample timestamps are CUPTI's (start/end of each sample, ns); counters.py / align.py put them on the map's axis.
#include <cupti.h>
#include <cupti_pmsampling.h>
#include <cupti_profiler_host.h>
#include <cupti_profiler_target.h>
#include <cupti_target.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

namespace {
std::string g_err;
std::mutex g_mu;

#define CK(call)                                                                       \
  do {                                                                                 \
    CUptiResult r_ = (call);                                                           \
    if (r_ != CUPTI_SUCCESS) {                                                         \
      const char* s_ = nullptr;                                                        \
      cuptiGetResultString(r_, &s_);                                                   \
      g_err = std::string(#call) + ": " + (s_ ? s_ : "?") + " (" + std::to_string((int)r_) + ")"; \
      return -1;                                                                       \
    }                                                                                  \
  } while (0)

struct Sampler {
  int device = 0;
  std::string chip;
  std::vector<std::string> names;
  std::vector<const char*> cnames;
  std::vector<uint8_t> avail, config;
  std::unique_ptr<uint8_t, decltype(&std::free)> data{nullptr, &std::free};
  size_t data_size = 0;
  CUpti_Profiler_Host_Object* host = nullptr;
  CUpti_PmSampling_Object* pm = nullptr;
  std::vector<uint64_t> t0, t1;
  std::vector<double> values;  // samples x metrics
  int overflow = 0;
  bool needs_reset = false;
  uint64_t chunks = 0, reset_ns = 0, decode_ns = 0, evaluate_ns = 0;
};
std::vector<Sampler*> g_s;
bool g_profiler_init = false;

int init_profiler() {
  if (g_profiler_init) return 0;
  CUpti_Profiler_Initialize_Params p = {CUpti_Profiler_Initialize_Params_STRUCT_SIZE};
  CK(cuptiProfilerInitialize(&p));
  g_profiler_init = true;
  return 0;
}

int chip_and_avail(int device, std::string& chip, std::vector<uint8_t>& avail) {
  if (init_profiler() < 0) return -1;
  CUpti_Device_GetChipName_Params cp = {CUpti_Device_GetChipName_Params_STRUCT_SIZE};
  cp.deviceIndex = device;
  CK(cuptiDeviceGetChipName(&cp));
  chip = cp.pChipName;
  CUpti_PmSampling_GetCounterAvailability_Params ap = {CUpti_PmSampling_GetCounterAvailability_Params_STRUCT_SIZE};
  ap.deviceIndex = device;
  CK(cuptiPmSamplingGetCounterAvailability(&ap));
  avail.assign(ap.counterAvailabilityImageSize, 0);
  ap.pCounterAvailabilityImage = avail.data();
  CK(cuptiPmSamplingGetCounterAvailability(&ap));
  return 0;
}

int host_init(const std::string& chip, std::vector<uint8_t>& avail, CUpti_Profiler_Host_Object** host) {
  CUpti_Profiler_Host_Initialize_Params hp = {CUpti_Profiler_Host_Initialize_Params_STRUCT_SIZE};
  hp.profilerType = CUPTI_PROFILER_TYPE_PM_SAMPLING;
  hp.pChipName = chip.c_str();
  hp.pCounterAvailabilityImage = avail.data();
  CK(cuptiProfilerHostInitialize(&hp));
  *host = hp.pHostObject;
  return 0;
}

void host_fini(CUpti_Profiler_Host_Object* host) {
  if (!host) return;
  CUpti_Profiler_Host_Deinitialize_Params dp = {CUpti_Profiler_Host_Deinitialize_Params_STRUCT_SIZE};
  dp.pHostObject = host;
  cuptiProfilerHostDeinitialize(&dp);
}

int write_out(const std::string& s, char* buf, size_t n) {
  if (!buf || n == 0) return (int)s.size() + 1;
  size_t k = s.size() < n - 1 ? s.size() : n - 1;
  memcpy(buf, s.data(), k);
  buf[k] = 0;
  return (int)s.size() + 1;
}

Sampler* get(int h) {
  if (h < 0 || h >= (int)g_s.size() || !g_s[h]) {
    g_err = "bad handle";
    return nullptr;
  }
  return g_s[h];
}

int evaluate_completed(Sampler* s) {
  CUpti_PmSampling_GetCounterDataInfo_Params ip = {CUpti_PmSampling_GetCounterDataInfo_Params_STRUCT_SIZE};
  ip.pCounterDataImage = s->data.get();
  ip.counterDataImageSize = s->data_size;
  CK(cuptiPmSamplingGetCounterDataInfo(&ip));
  const size_t m = s->cnames.size();
  std::vector<double> v(m);
  for (size_t i = 0; i < ip.numCompletedSamples; ++i) {
    CUpti_PmSampling_CounterData_GetSampleInfo_Params sp = {CUpti_PmSampling_CounterData_GetSampleInfo_Params_STRUCT_SIZE};
    sp.pPmSamplingObject = s->pm;
    sp.pCounterDataImage = s->data.get();
    sp.counterDataImageSize = s->data_size;
    sp.sampleIndex = i;
    CK(cuptiPmSamplingCounterDataGetSampleInfo(&sp));
    CUpti_Profiler_Host_EvaluateToGpuValues_Params ep = {CUpti_Profiler_Host_EvaluateToGpuValues_Params_STRUCT_SIZE};
    ep.pHostObject = s->host;
    ep.pCounterDataImage = s->data.get();
    ep.counterDataImageSize = s->data_size;
    ep.ppMetricNames = s->cnames.data();
    ep.numMetrics = m;
    ep.rangeIndex = i;
    ep.pMetricValues = v.data();
    CK(cuptiProfilerHostEvaluateToGpuValues(&ep));
    s->t0.push_back(sp.startTimestamp);
    s->t1.push_back(sp.endTimestamp);
    s->values.insert(s->values.end(), v.begin(), v.end());
  }
  return 0;
}

int reset_image(Sampler* s) {
  CUpti_PmSampling_CounterDataImage_Initialize_Params rp = {CUpti_PmSampling_CounterDataImage_Initialize_Params_STRUCT_SIZE};
  rp.pPmSamplingObject = s->pm;
  rp.counterDataSize = s->data_size;
  rp.pCounterData = s->data.get();
  CK(cuptiPmSamplingCounterDataImageInitialize(&rp));
  return 0;
}
}  // namespace

extern "C" {

const char* pms_error() { return g_err.c_str(); }

// chip name of a device (e.g. "GH100")
int pms_chip(int device, char* buf, size_t n) {
  std::lock_guard<std::mutex> lk(g_mu);
  std::string chip;
  std::vector<uint8_t> avail;
  if (chip_and_avail(device, chip, avail) < 0) return -1;
  return write_out(chip, buf, n);
}

// newline-separated base metrics of the device's chip for PM sampling (all metric types)
int pms_base_metrics(int device, char* buf, size_t n) {
  std::lock_guard<std::mutex> lk(g_mu);
  std::string chip;
  std::vector<uint8_t> avail;
  if (chip_and_avail(device, chip, avail) < 0) return -1;
  CUpti_Profiler_Host_Object* host = nullptr;
  if (host_init(chip, avail, &host) < 0) return -1;
  std::ostringstream os;
  for (int t = 0; t < (int)CUPTI_METRIC_TYPE__COUNT; ++t) {
    CUpti_Profiler_Host_GetBaseMetrics_Params bp = {CUpti_Profiler_Host_GetBaseMetrics_Params_STRUCT_SIZE};
    bp.pHostObject = host;
    bp.metricType = (CUpti_MetricType)t;
    CUptiResult r = cuptiProfilerHostGetBaseMetrics(&bp);
    if (r != CUPTI_SUCCESS) continue;
    for (size_t i = 0; i < bp.numMetrics; ++i) os << t << " " << bp.ppMetricNames[i] << "\n";
  }
  host_fini(host);
  return write_out(os.str(), buf, n);
}

// newline-separated sub-metrics (suffixes) of a base metric, then "# <description>"
int pms_sub_metrics(int device, const char* metric, char* buf, size_t n) {
  std::lock_guard<std::mutex> lk(g_mu);
  std::string chip;
  std::vector<uint8_t> avail;
  if (chip_and_avail(device, chip, avail) < 0) return -1;
  CUpti_Profiler_Host_Object* host = nullptr;
  if (host_init(chip, avail, &host) < 0) return -1;
  CUpti_Profiler_Host_GetMetricProperties_Params pp = {CUpti_Profiler_Host_GetMetricProperties_Params_STRUCT_SIZE};
  pp.pHostObject = host;
  pp.pMetricName = metric;
  CUptiResult r = cuptiProfilerHostGetMetricProperties(&pp);
  if (r != CUPTI_SUCCESS) {
    host_fini(host);
    g_err = std::string("no metric ") + metric;
    return -1;
  }
  CUpti_Profiler_Host_GetSubMetrics_Params sp = {CUpti_Profiler_Host_GetSubMetrics_Params_STRUCT_SIZE};
  sp.pHostObject = host;
  sp.pMetricName = metric;
  sp.metricType = pp.metricType;
  std::ostringstream os;
  if (cuptiProfilerHostGetSubMetrics(&sp) == CUPTI_SUCCESS)
    for (size_t i = 0; i < sp.numOfSubmetrics; ++i) os << sp.ppSubMetrics[i] << "\n";
  os << "# " << (pp.pDescription ? pp.pDescription : "") << "\n";
  host_fini(host);
  return write_out(os.str(), buf, n);
}

static int prepare(int device, const char* metrics, uint64_t interval_ns, size_t hw_buffer,
                   size_t max_samples, const Sampler* probe) {
  std::lock_guard<std::mutex> lk(g_mu);
  Sampler* s = new Sampler();
  s->device = device;
  {
    std::stringstream ss(metrics);
    std::string m;
    while (std::getline(ss, m, ','))
      if (!m.empty()) s->names.push_back(m);
  }
  for (auto& m : s->names) s->cnames.push_back(m.c_str());
  auto fail = [&]() {
    host_fini(s->host);
    delete s;
    return -1;
  };
  if (probe) {
    s->chip = probe->chip;
    s->avail = probe->avail;
  } else if (chip_and_avail(device, s->chip, s->avail) < 0) {
    return fail();
  }
  if (host_init(s->chip, s->avail, &s->host) < 0) return fail();
  {
    CUpti_Profiler_Host_ConfigAddMetrics_Params ap = {CUpti_Profiler_Host_ConfigAddMetrics_Params_STRUCT_SIZE};
    ap.pHostObject = s->host;
    ap.ppMetricNames = s->cnames.data();
    ap.numMetrics = s->cnames.size();
    if (cuptiProfilerHostConfigAddMetrics(&ap) != CUPTI_SUCCESS) {
      g_err = std::string("cuptiProfilerHostConfigAddMetrics refused [") + metrics + "]";
      return fail();
    }
    CUpti_Profiler_Host_GetConfigImageSize_Params zp = {CUpti_Profiler_Host_GetConfigImageSize_Params_STRUCT_SIZE};
    zp.pHostObject = s->host;
    if (cuptiProfilerHostGetConfigImageSize(&zp) != CUPTI_SUCCESS) { g_err = "config size"; return fail(); }
    s->config.assign(zp.configImageSize, 0);
    CUpti_Profiler_Host_GetConfigImage_Params gp = {CUpti_Profiler_Host_GetConfigImage_Params_STRUCT_SIZE};
    gp.pHostObject = s->host;
    gp.pConfigImage = s->config.data();
    gp.configImageSize = s->config.size();
    if (cuptiProfilerHostGetConfigImage(&gp) != CUPTI_SUCCESS) { g_err = "config image"; return fail(); }
    CUpti_Profiler_Host_GetNumOfPasses_Params np = {CUpti_Profiler_Host_GetNumOfPasses_Params_STRUCT_SIZE};
    np.pConfigImage = s->config.data();
    np.configImageSize = s->config.size();
    if (cuptiProfilerHostGetNumOfPasses(&np) != CUPTI_SUCCESS) { g_err = "num passes"; return fail(); }
    if (np.numOfPasses != 1) {
      g_err = "metrics need " + std::to_string(np.numOfPasses) + " passes; PM sampling takes one";
      return fail();
    }
  }
  // Probe compatibility without reserving PM hardware or allocating a counter image.
  if (probe) {
    host_fini(s->host);
    delete s;
    return 0;
  }
  {
    CUpti_PmSampling_Enable_Params ep = {CUpti_PmSampling_Enable_Params_STRUCT_SIZE};
    ep.deviceIndex = device;
    CUptiResult r = cuptiPmSamplingEnable(&ep);
    if (r != CUPTI_SUCCESS) {
      const char* e = nullptr;
      cuptiGetResultString(r, &e);
      g_err = std::string("cuptiPmSamplingEnable: ") + (e ? e : "?");
      return fail();
    }
    s->pm = ep.pPmSamplingObject;
  }
  auto fail_pm = [&]() {
    CUpti_PmSampling_Disable_Params dp = {CUpti_PmSampling_Disable_Params_STRUCT_SIZE};
    dp.pPmSamplingObject = s->pm;
    cuptiPmSamplingDisable(&dp);
    return fail();
  };
  {
    CUpti_PmSampling_SetConfig_Params cp = {CUpti_PmSampling_SetConfig_Params_STRUCT_SIZE};
    cp.pPmSamplingObject = s->pm;
    cp.configSize = s->config.size();
    cp.pConfig = s->config.data();
    cp.hardwareBufferSize = hw_buffer;
    cp.samplingInterval = interval_ns;
    cp.triggerMode = CUPTI_PM_SAMPLING_TRIGGER_MODE_GPU_TIME_INTERVAL;
    cp.hwBufferAppendMode = CUPTI_PM_SAMPLING_HARDWARE_BUFFER_APPEND_MODE_KEEP_OLDEST;
    CUptiResult r = cuptiPmSamplingSetConfig(&cp);
    if (r != CUPTI_SUCCESS) {
      const char* e = nullptr;
      cuptiGetResultString(r, &e);
      g_err = std::string("cuptiPmSamplingSetConfig: ") + (e ? e : "?");
      return fail_pm();
    }
  }
  {
    CUpti_PmSampling_GetCounterDataSize_Params zp = {CUpti_PmSampling_GetCounterDataSize_Params_STRUCT_SIZE};
    zp.pPmSamplingObject = s->pm;
    zp.numMetrics = s->cnames.size();
    zp.pMetricNames = s->cnames.data();
    zp.maxSamples = max_samples;
    if (cuptiPmSamplingGetCounterDataSize(&zp) != CUPTI_SUCCESS) { g_err = "counter data size"; return fail_pm(); }
    // Keep zero initialization without a separate write pass over fresh pages.
    s->data_size = zp.counterDataSize;
    s->data.reset(static_cast<uint8_t*>(std::calloc(s->data_size, 1)));
    if (!s->data) { g_err = "counter image allocation failed"; return fail_pm(); }
    if (reset_image(s) < 0) return fail_pm();
  }
  g_s.push_back(s);
  return (int)g_s.size() - 1;
}

// A selection owns one availability snapshot. Each candidate still gets
// an independent host config; opening the real session queries the device again.
Sampler* pms_probe_begin(int device) {
  std::lock_guard<std::mutex> lk(g_mu);
  auto* probe = new Sampler();
  probe->device = device;
  if (chip_and_avail(device, probe->chip, probe->avail) == 0) return probe;
  delete probe;
  return nullptr;
}

int pms_probe_config(const Sampler* probe, const char* metrics) {
  return prepare(probe->device, metrics, 0, 0, 0, probe);
}

void pms_probe_end(Sampler* probe) { delete probe; }

// open a sampler: metrics comma-separated full names; interval in ns (GPU time trigger)
int pms_open(int device, const char* metrics, uint64_t interval_ns, size_t hw_buffer, size_t max_samples) {
  return prepare(device, metrics, interval_ns, hw_buffer, max_samples, nullptr);
}

int pms_start(int h) {
  std::lock_guard<std::mutex> lk(g_mu);
  Sampler* s = get(h);
  if (!s) return -1;
  s->t0.clear();
  s->t1.clear();
  s->values.clear();
  s->overflow = 0;
  s->chunks = s->reset_ns = s->decode_ns = s->evaluate_ns = 0;
  CUpti_PmSampling_Start_Params p = {CUpti_PmSampling_Start_Params_STRUCT_SIZE};
  p.pPmSamplingObject = s->pm;
  CK(cuptiPmSamplingStart(&p));
  return 0;
}

int pms_stop(int h) {
  std::lock_guard<std::mutex> lk(g_mu);
  Sampler* s = get(h);
  if (!s) return -1;
  CUpti_PmSampling_Stop_Params p = {CUpti_PmSampling_Stop_Params_STRUCT_SIZE};
  p.pPmSamplingObject = s->pm;
  CK(cuptiPmSamplingStop(&p));
  return 0;
}

// decode what the hardware buffer holds (call after pms_stop, or periodically while sampling); returns the number
// of samples held so far
int pms_decode(int h) {
  std::lock_guard<std::mutex> lk(g_mu);
  Sampler* s = get(h);
  if (!s) return -1;
  for (int guard = 0; guard < 100000; ++guard) {
    // Reuse the image on another drain or full chunk, not after the final read.
    using Clock = std::chrono::steady_clock;
    using Ns = std::chrono::nanoseconds;
    const auto start = Clock::now();
    const bool reset = s->needs_reset;
    if (reset && reset_image(s) < 0) return -1;
    const auto ready = reset ? Clock::now() : start;
    s->reset_ns += std::chrono::duration_cast<Ns>(ready - start).count();
    CUpti_PmSampling_DecodeData_Params dp = {CUpti_PmSampling_DecodeData_Params_STRUCT_SIZE};
    dp.pPmSamplingObject = s->pm;
    dp.pCounterDataImage = s->data.get();
    dp.counterDataImageSize = s->data_size;
    s->needs_reset = true;
    CK(cuptiPmSamplingDecodeData(&dp));
    const auto decoded = Clock::now();
    s->decode_ns += std::chrono::duration_cast<Ns>(decoded - ready).count();
    s->overflow |= dp.overflow;
    if (evaluate_completed(s) < 0) return -1;
    s->evaluate_ns += std::chrono::duration_cast<Ns>(Clock::now() - decoded).count();
    ++s->chunks;
    if (dp.decodeStopReason != CUPTI_PM_SAMPLING_DECODE_STOP_REASON_COUNTER_DATA_FULL)
      return (int)s->t0.size();
  }
  g_err = "PM decode did not finish; refusing truncated samples";
  return -1;
}

// Host costs accumulated across all drains since start, not GPU work.
int pms_decode_stats(int h, uint64_t* out) {
  std::lock_guard<std::mutex> lk(g_mu);
  Sampler* s = get(h);
  if (!s) return -1;
  out[0] = s->chunks;
  out[1] = s->data_size;
  out[2] = s->reset_ns;
  out[3] = s->decode_ns;
  out[4] = s->evaluate_ns;
  return 0;
}

int pms_overflow(int h) {
  Sampler* s = get(h);
  return s ? s->overflow : -1;
}

int pms_num_metrics(int h) {
  Sampler* s = get(h);
  return s ? (int)s->cnames.size() : -1;
}

long long pms_count(int h) {
  Sampler* s = get(h);
  return s ? (long long)s->t0.size() : -1;
}

// copy up to n samples: t0[n], t1[n] (ns), values[n * metrics]
long long pms_read(int h, uint64_t* t0, uint64_t* t1, double* values, long long n) {
  std::lock_guard<std::mutex> lk(g_mu);
  Sampler* s = get(h);
  if (!s) return -1;
  long long k = (long long)s->t0.size() < n ? (long long)s->t0.size() : n;
  const size_t m = s->cnames.size();
  for (long long i = 0; i < k; ++i) {
    t0[i] = s->t0[i];
    t1[i] = s->t1[i];
  }
  memcpy(values, s->values.data(), sizeof(double) * k * m);
  return k;
}

uint64_t pms_timestamp() {
  uint64_t t = 0;
  cuptiGetTimestamp(&t);
  return t;
}

int pms_close(int h) {
  std::lock_guard<std::mutex> lk(g_mu);
  Sampler* s = get(h);
  if (!s) return -1;
  CUpti_PmSampling_Disable_Params dp = {CUpti_PmSampling_Disable_Params_STRUCT_SIZE};
  dp.pPmSamplingObject = s->pm;
  cuptiPmSamplingDisable(&dp);
  host_fini(s->host);
  delete s;
  g_s[h] = nullptr;
  return 0;
}
}

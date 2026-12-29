# Collecting a map

A map needs four inputs: the **layout** of the step's launches, the **raw stamp words** of one replay, the
**edges** between launches, and (for unstamped kernels and the perturbation numbers) **CUPTI kernel intervals**.
Counters are optional. `ctamap.build.build_map` turns them into the map document; `ctamap.Session` does the GPU side
with torch.

```
pip install -e .[gpu,png]          # torch, cuda-python, cupti-python (match your CUDA major), matplotlib
```

## One GPU

```python
import torch
from ctamap import Graph, Slot, Session, cupti, perturb
from ctamap.nvrtc import Kernel, ptr, i32

src = open("kernels.cu").read()
k_norm = Kernel.build(src, "my_kernel")                       # normal build
k_stmp = Kernel.build(src, "my_kernel", stamped=True, warps=8)   # -DCTAMAP=1 -DCTAMAP_WARPS=8

sess = Session([Slot("prep", grid=(64,), stamped=False),     # normal build: Level 0 (CUPTI only)
                Slot("main", kind="gemm", grid=(132,), warps=8, phases=("load", "mma"), roles=("loader", "mma"))])
stream = torch.cuda.current_stream().cuda_stream
tr = cupti.KernelTracer()
...warm up; then the unstamped pass (decides), then the stamped pass:
sess.zero()
prep.launch(...); k_stmp.launch(grid, block, [..., ptr(sess.ptr("main"))], stream)
torch.cuda.synchronize()
steps = cupti.match(tr.collect(), [("prep", "prep_kernel"), ("main", "my_kernel")])
m = sess.build(graph=Graph.chain(sess.layout.names), cupti=steps[-1], perturbation=..., meta={"key": "decode_B1"})
```

`examples/01_producer_consumer/run.py` is the complete version (three kernels, PDL, CUPTI, perturbation, counters).

### Edges without a graph IR

The walk needs, per launch, the launches it waits for:

- one stream, launches in issue order: explicitly pass `Graph.chain(names)`. Mark PDL consumers with
  `programmatic=[...]` (informational: the walk reads early residency from the stamps);
- several streams: `Graph.from_streams([(name, stream), ...], waits=[(src, dst), ...])`: each launch waits for the
  previous launch on its stream, plus every cross-stream event wait you list;
- a graph you already have (your own IR, `cudaGraphGetEdges` of a captured graph): `Graph(names).edge(src, dst)`;
- a CUDA graph replay, whatever built the graph (stream capture or the graph API): start
  `cupti.GraphEdgeRecorder()` before the graphs are instantiated; it reads each graph's nodes and edges once, when
  the graph is instantiated (H100: replay time unchanged, 429.2 vs 429.2 µs on a 300-kernel graph), in the CUPTI
  node ids kernel records carry. `graph.from_cuda_graphs(names, [r.graph_node_id for r in replay], rec.graphs)`
  returns the replay's edges (non-kernel nodes collapsed, PDL edges kept as programmatic), or None when no recorded
  graph matches or several do with different edges. CUDA assigns a replay's streams itself: the stream ids of graph
  kernels do not name the capture streams, so the edges, not the streams, tell the branches apart. CUPTI allows one
  callback subscriber per process: with another tool subscribed (e.g. the torch profiler), `rec.error` says so.

Edges matter: on a step with parallel branches a chain gives a different walk (the same span, a different split).
`tests/test_equivalence.py` shows it on a real map.
Multiple stamped launches without a graph are refused. For independent launches, pass an explicit graph with
zero edges; absence of edges is different from absence of dependency information. CLI `--streams` accepts a
complete single-stream declaration; multiple streams need explicit edges, including cross-stream waits.

### CUDA graphs

Capture the stamped launches with their stamp pointers (`sess.ptr(name)` is a fixed address). Each replay writes
the records again, but only the words it marks: **zero the buffer (`sess.zero()`) right before the replay you map.**
Without it, a phase a replay did not pass, an accumulated phase, or a warp that left without `CTAMAP_END` keeps an
older replay's value; the parser drops what it can detect (phase times outside the warp's own window, warp records
whose start is far outside the CTA's header window), but not accumulated values. CUPTI records of graph kernels carry the graph node id;
`cupti.match` matches by kernel name in start order, which works for one stream.

### Selective stamping

Stamp only the kernels you study: give the others `Slot(stamped=False)` and launch their normal build. Their bars come
from CUPTI (Level 0), so the walk still crosses them, and the rest of the step is not perturbed.

`ctamap profile` retains raw records even when collection or map construction fails. Read `profile.json.status`
before interpreting maps: a missing collector, unfinished collector, collector error, dropped activity records,
failed command in `--wait` mode, or failed build makes the run fail. A cancelled run exits 130. Partial maps remain
available for diagnosis, but are not a complete profile. The default launcher uses native CUDA injection;
`--collector python` explicitly selects Python startup injection.

The native collector flushes CUPTI 200 ms after the window. Kernels that have not finished by then have an incomplete
record. In `done-<pid>`, `untimed_outside` counts those that started outside the window, by their start time or by the
launch order on their stream; they do not matter. `untimed_possible` counts those that may have started in the window;
the capture then fails. There are two usual reasons. A kernel started in the window and ran longer than 200 ms past its
end: use a window that ends elsewhere. Or a stream was idle after its last kernel in the window and started one just
before the flush: nothing shows that it started after the window, so the capture fails although it may be whole.
Capture again.
One case is not detected: two threads share a stream, their launches are swapped by more than one place at the start of the
window, and the overtaken kernel runs from the window past the flush, or CUPTI gave it no times. It can count as outside. `unread_bytes` is what CUPTI returned but did not hand out as
records (the launch in progress during the flush).

## Several GPUs

Each GPU writes its own buffer; their `%globaltimer`s differ (by seconds on the same node). Stamp the send / receive of
a communication kernel (see the all-reduce template), then:

```python
from ctamap.build import build_maps
maps = build_maps({0: (layout, raw0), 1: (layout, raw1)}, graph,
                  send_phase="sent", recv_phase="arrive{src}")     # or pairs={(a, b): [(send_ns, recv_ns), ...]}
```

`build_maps` matches (send on GPU a, receive on GPU b) by (CTA, warp) of the same launch, fits **one latency and one
offset per GPU** by least squares (`clocks.fit_one_latency`, µSmith App. H), and reports the median |residual| over
every pair (the alignment error) and the receives that would land before their send. Every rank's map gets the shared
axis (`axis.shift_us`: 0 = the median GPU's first stamp), the per-GPU table and the arrival skew.

**Valid pairs only.** A receive time is the arrival only if the receiver was already waiting; stamp it only if the
first poll failed (example 2 and the template do). With one direction only, latency and offset cannot be separated
and the fit reports `latency_ns: null`.

`examples/02_two_gpu_sendrecv/run.py` runs it on two GPUs.

## Counters (CUPTI PM sampling)

`ctamap.counters.PmSampler` samples DRAM read/write, SM active, tensor pipe, warps active, L2 and NVLink rx/tx
(% of peak, device-wide) every `interval_ns` of GPU time, with no kernel replay. It needs CUPTI >= 12.6 headers (from
`$CUPTI_HOME` alone if set; else the `nvidia-cuda-cupti` wheel for torch's CUDA version, `$CUDA_HOME/extras/CUPTI` or
`$CUDA_HOME/targets/<arch>`, in that order) and a C++
compiler on the GPU machine; `counters.build()` compiles the small native wrapper once.

Pitfalls, measured on H100:

- **The hardware buffer fills at the sampling rate whether kernels run or not.** With 7 metrics at 2 µs a 512 MiB
  buffer held a ~100 ms window and overflowed at ~200 ms; an overflow makes `stop()` fail in
  `cuptiPmSamplingDecodeData` with `CUPTI_ERROR_OUT_OF_MEMORY` (CUPTI's code for a hardware-buffer overflow). Keep the
  sampled window to the step you map.
- **Opening a sampler takes seconds** (metric selection + configuration; ~7 s on H100). Open first, start right before
  the work, stop right after it. On several GPUs: open on every GPU, wait until all are open, then start them all;
  a GPU that starts sampling while another is still opening samples idle time and overflows.
- **Decode after stop.** Decoding while sampling reported overflows at every interval <= 20 µs.
- **PM/activity and `%globaltimer` are different clock domains.** Standalone collection preserves original
  CUPTI PM/activity timestamps. For a stamped map, construct `ctamap.nvrtc.ClockProbe` before capture, enqueue
  probes before and after the target kernel on its stream, and pass `extra={"clock_probes": probe.collect()}` to
  `Session.save_raw`. The builder matches process/device/probe records and intersects their enclosing activity
  intervals to bound the stamp offset. Inconsistent probes are rejected. The bound excludes CUPTI systematic
  error and PM sampling latency; neither is silently treated as zero. For a single-kernel stamp dump, set
  `meta.target` to its exact CUPTI kernel name. Automatic drill-down requires one matching enclosing invocation
  on the same GPU and process; ambiguous or unidentified maps remain available through the manual selector.

### Same-execution phases and counters

Use `ctamap profile --counter-devices 0 --counter-focus tensor --counter-interval-ns 2000
--window-ms 50 -- <command>` (on one shell line). The package-owned worker prepares counters before the command,
starts sampling before the activity window and stops every device before decoding. Mark only the kernel under
study at Level 3. `--counter-focus fma` prioritizes full FMA pipes instead of Tensor pipes; H100 cannot collect
both together in the tested PM configuration. Missing metrics remain explicit, including rejection reasons.

`counters-device-N.json` preserves samples; `capture.json` and the viewer use the same samples and time origin.
Samples crossing acquisition boundaries are excluded with their original values and reasons retained. Level 0
maps use raw activity time; stamped maps use the enclosing-probe offset. Check sample period and clock uncertainty
before interpreting short phases. See `docs/measurements/h100-20261222.json` for the measured H100 bounds and overhead.

Separate normal, stamped and PM-only runs remain useful for measuring perturbation. Legacy `align.kernel_warp`
and correlation utilities can compare separate executions, but cannot prove simultaneous warp/resource behavior.
Their output retains separate-pass provenance and unknown alignment error; do not use it as same-execution proof.
Decide improvements using normal, unstamped execution, and record whether CUPTI was enabled for that baseline.

## Perturbation

Every map should carry `perturbation` (`perturb.compare`): per stamped kernel the CUPTI duration in normal and stamped runs
(and, for PDL consumers, the time after the producer finished), the step delta, and the build's code-generation delta
(`codegen.compare`). `summary` prints it next to the decision rule; the viewer puts it in the header and outlines the
kernels moved by more than the threshold (5 %). Decide on the normal run's numbers.

## Raw files

`Session.save_raw(path)` writes `{"schema": "ctamap.raw/1", "layout", "words"}` (+ `cupti`, `perturbation`, `meta`,
`comm` if you add them); `ctamap build --raw path --edges edges.json -o map.json.gz` builds the map elsewhere.


## Dependency evidence in command profiles

`ctamap profile` requires a fresh output directory. Existing output is refused so maps,
markers and activity from earlier runs cannot be mistaken for a new collection.
A build error is saved in `profile.json` with `status: failed`; raw collection files remain.

For Level 0, captured CUDA graph edges define the dependency graph. If those edges are
unavailable, single-stream issue order is usable. Activity from multiple streams alone
does not establish cross-stream dependencies: the builder refuses to invent a serial
critical path. Collect the graph dependencies before using such a trace for critical-path
analysis. Level-0 node records preserve device, stream and correlation identifiers.

### Capture-wide viewer

`ctamap profile` writes `index.html` alongside its machine-readable records. For an existing capture,
`ctamap view <run-directory> -o capture.html` builds the same self-contained page. The top timeline groups raw
CUPTI intervals by GPU, process and stream; search, wheel zoom, drag pan and click inspection work across the
capture. The step selector below opens the existing critical-path, CTA and warp-phase viewer. A kernel selection links
only to a map with matching GPU, process and capture interval; another replay is not used as its detail. These selected
step maps retain their own time axes: independently selected steps are not presented as synchronized replays.
Failed captures show their collection errors, and raw activity remains visible when dependency evidence is
insufficient to build a path. Missing internal phases are not filled with invented work/wait attribution.

### Native collector design

The native collector uses CUDA's documented `CUDA_INJECTION64_PATH` / `InitializeInjection` entry point, so it
can observe native CUDA executables and Python engines through the same activity/graph callback path. A native
library belongs to the installed package and is compiled against the node's CUPTI headers. It writes the same
`kernels-<pid>.json`, `graphs-<pid>.json`, and collector receipts as the Python collector; building, analysis and the
viewer do not branch on engine language. The Python collector remains an explicit compatibility choice. Native
collection is not late attachment to an already-running PID and does not instrument an unmarked kernel's phases.

Alternatives considered: keep Python startup injection and add engine adapters, or use CUDA injection once for all
languages. CUDA injection avoids per-engine copies and Python/GIL dependence in activity delivery. Missing native
build prerequisites fail before the workload starts; they do not silently select another collector. GPU acceptance
must cover a native executable and a spawned Python CUDA-graph workload before native becomes the default.

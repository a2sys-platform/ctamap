# ctamap

**Per-CTA maps of GPU kernel steps.** Kernel durations cannot tell a kernel's work from its waits: at small batch a
kernel on the critical path often sits idle waiting for its producer, for the producer's data, or for a peer GPU.
ctamap records selected thread blocks (CTAs) and warps alongside activity and hardware counters. Where phase
marks and dependency edges are available, it walks the critical path and distinguishes **producer still working**
from **handoff**. Unmarked internal waits remain unknown. It is the per-CTA map of the µSmith paper (*µSmith: An Agentic Factory for the Fastest Specialized
LLM Serving Engines*, Y. Ding, Q. Su et al., arXiv:2612.02898, 2026; Appendix H, Figure 13) as a standalone,
runtime-agnostic tool.

![the viewer on example 1](docs/img/example1.png)

What a map shows (µSmith App. H item -> ctamap):

| µSmith App. H | ctamap |
|---|---|
| each CTA writes the global timer at the end of each phase | `ctamap.cuh` and `ctamap.cute` marks (Levels 1-3), `ctamap.triton` (Level 1); compiled out by default |
| rows = CTAs doing the same job | jobs = CTAs with the same warp roles, labelled `[CTAs a-b] (n)` |
| thick compute lane, thin loader lane | warp roles (Level 2): compute warps vs loader warps of the CTA on the path |
| critical path walked backward, µs per segment | `walk`: red path with µs labels; `summary` top segments |
| waits: producer still working vs handoff | gray vs orange hatch (+ SM slot and launch) |
| amber bands: no compute warp working | no-compute bands; µs and % per GPU |
| clocks of several GPUs aligned by one latency fitted to matched sends / receives | `clocks.fit_one_latency`; residual reported |
| DRAM / compute utilisation on the same axis (CUPTI samples) | counter strips from CUPTI PM sampling (DRAM, SM, tensor, NVLink, L2...); `summary` prints them per segment, kind and phase, plus the share of the step with DRAM nearly idle |
| what the map says about a kernel: work or waiting, on whom, how short it can get, what change fits | `ctamap diagnose`; finds the launch well, its cause often not: 1 of 51 on new kernels, see [bench/diagnosis](bench/diagnosis/README.md) |
| a map per version, compared segment by segment; proposals name the segment and the target | `ctamap store`, `ctamap diff`, `ctamap propose` |
| the timer writes slow the step: the measurement without them decides | perturbation block in every map, outlined in the viewer, printed by `summary` |

## Five-minute quick start

Install a pinned revision from GitHub and launch an engine or a native CUDA program:

```bash
pip install 'ctamap @ git+https://github.com/a2sys-platform/ctamap@<commit-or-tag>'
ctamap profile --out capture --delay-s 30 --window-ms 300 -- ./serve.sh
ctamap view capture
```

The default collector uses CUDA injection, including CUDA child processes. It requires Linux, a C++ compiler,
CUDA headers and CUPTI 12.8 or 13.0: `CUPTI_HOME` alone if set, else the CUPTI wheel (`nvidia-cuda-cupti`,
`nvidia-cuda-cupti-cu12`) of the Python that runs `ctamap` if it fits torch's CUDA version, else the CUDA toolkit. It must be the CUPTI the profiled
process loads: if that process uses another Python environment, set `CUPTI_HOME`. Other record ABIs fail explicitly;
the collector never guesses their layout. `--collector python` selects the separate Python startup collector.
For a slow-starting engine, use `--arm-when <ready-file>` instead of guessing a delay. The capture's `index.html`
contains GPU/process/stream lanes and links to step critical-path and CTA/warp details. `profile.json` records
collector completion and failures; a partial capture is not reported as complete. In-kernel marks use the installed
header: no profiler source needs to be copied into the engine.
For kernel times and phase shares of the same step, `ctamap pair -o DIR -- <command>` takes a light and an ordered
capture, joins them per kernel and states the overhead of both (docs/collecting.md).
For simultaneous compute/HBM samples, add `--counter-devices 0` (or `0 1 ...`) and use a short
window, for example `--window-ms 50 --counter-interval-ns 2000`. `--counter-focus tensor` (default)
prioritizes Tensor activity; `--counter-focus fma` prioritizes full FMA activity. On H100 these two
pipe counters cannot share one PM pass. FMA-lite may coexist with Tensor but is only part of FMA;
SM-active is not compute utilization. Missing metrics and their hardware rejection reasons remain
in JSON and viewer warnings. Counter values are device-wide, not per-CTA utilization. Raw samples
and activity share `capture.json` and the viewer; stamp overlays require same-capture clock probes.
Alignment uncertainty and overflow are retained rather than hidden or corrected by correlation.

For multi-launch stamp dumps, provide dependency edges explicitly. An empty edge list means independent launches;
missing dependency information is an error, including when rebuilding an existing map.

No GPU needed to look at maps:

```bash
git clone <this repository> ctamap && cd ctamap
pip install -e '.[test]'           # numpy, pytest, matplotlib (PNG without a browser); quote the brackets (zsh)
pytest -q                          # CPU tests, a few seconds
ctamap summary examples/data/example1_map.json.gz     # a map measured on an H100 by example 1
ctamap view examples/data/example1_map.json.gz -o map.html     # open map.html in a browser (works offline)
ctamap export examples/data/example1_map.json.gz --perfetto trace.json   # open in ui.perfetto.dev (docs/reading-a-map.md)
ctamap launches examples/data/example1_map.json.gz      # agents: question commands (docs/agent-guide.md)
```

On a GPU machine (Linux, H100 tested). The GPU extras pin `cuda-python` and `cupti-python` to the CUDA major version
of your torch build, so pick the one that matches it. Remove a preinstalled `cuda-python` first: older releases (NGC
PyTorch images ship 12.6) own files that `cuda-bindings` also installs, and upgrading in place deletes them
(`No module named 'cuda'`):

```bash
python -c "import torch; print(torch.version.cuda)"   # 12.x -> gpu-cu12, 13.x -> gpu-cu13
pip uninstall -y cuda-python cuda-bindings          # harmless when they are not installed
pip install -e '.[gpu-cu12]'       # CUDA 12 (e.g. NGC PyTorch 25.01); CUDA 13: pip install -e '.[gpu-cu13]'
python examples/01_producer_consumer/run.py --out out/ex1 --counters   # one GPU: map, viewer, PNG, Perfetto, summary
ctamap summary out/ex1/map.json.gz
ctamap check-kernel templates/cuda/ws_gemm.cu --build --sass --warps 9   # rules + both builds compared (NVRTC)
python examples/02_two_gpu_sendrecv/run.py --out out/ex2           # two GPUs: clocks aligned from sends/receives
```

`--counters` adds the hardware counter strips (DRAM, SM, tensor, L2, NVLink; CUPTI PM sampling) that the image above
and `summary`'s overlay show; it needs `g++` and CUPTI's headers (CUPTI 12.6 or later), found in `CUPTI_HOME`, the
`nvidia-cuda-cupti` wheel or the CUDA toolkit (`$CUDA_HOME/extras/CUPTI` or `$CUDA_HOME/targets/<arch>`), in that order. Without it the map has no counter strips. A machine without a browser gets `out/ex1/map.png` from
matplotlib; `map.html` is the interactive viewer.

Instrumenting your own kernel (CUDA C++). **A phase is named by the mark that ends it**: it runs from the previous
mark the warp passed to its own mark. So put `CTAMAP_PHASE(mainloop)` right after the main loop, not before it:

```cpp
#include <ctamap/ctamap.cuh>    // add -I<ctamap>/include (a link to src/ctamap/include, the header the package ships)
CTAMAP_PHASES(mainloop, epilogue);

extern "C" __global__ void my_kernel(const float* x, float* y, int n CTAMAP_PARAM) {
  CTAMAP_START();
  asm volatile("griddepcontrol.wait;" ::: "memory");   // wait for the producer kernel (PDL)
  CTAMAP_WAITED();
  float acc = 0.f;
  for (int t = 0; t < n; t += blockDim.x) {            // the main loop
    if (t + threadIdx.x < n) acc += x[blockIdx.x * n + t + threadIdx.x];
  }
  CTAMAP_PHASE_AFTER(mainloop, acc);                    // one mark, tied to the completed arithmetic
  if (threadIdx.x == 0) y[blockIdx.x] = acc;           // the epilogue
  CTAMAP_PHASE(epilogue);                              // phase "epilogue" = mainloop .. here
  CTAMAP_END();
}
```

```bash
ctamap check-kernel my_kernel.cu                    # the rules (any machine)
ctamap check-kernel my_kernel.cu --build --sass     # + both builds compared, off build == uninstrumented (Linux, NVRTC)
```

Then build it twice (normal, and with `-DCTAMAP=1`), give the stamped launch its slice of a
`ctamap.Session` buffer, and call `Session.build(...)` - see [docs/collecting.md](docs/collecting.md).

`include/` at the top of the repository is a symbolic link to `src/ctamap/include/`; tools that do not follow links
(some copy and archive tools on Windows) should take `src/ctamap/include/` instead. From an installed package:
`python -c "import ctamap, os; print(os.path.join(os.path.dirname(ctamap.__file__), 'include'))"`.

## Documentation

- [docs/instrumenting-kernels.md](docs/instrumenting-kernels.md): the instrumentation spec (Levels 0-3), macros,
  templates, overhead model and measured overhead.
- [docs/collecting.md](docs/collecting.md): one GPU, several GPUs, CUDA graphs, edges without a graph IR, PM sampling
  and its pitfalls, separate passes, perturbation.
- [docs/reading-a-map.md](docs/reading-a-map.md): every visual element, slow producer vs slow handoff, a worked example.
- [docs/schema.md](docs/schema.md): the versioned JSON schemas.
- [docs/agent-guide.md](docs/agent-guide.md): for coding agents (skill format): commands, a question -> command table, reading `summary`, proposing.
- [docs/overhead.md](docs/overhead.md): measured overhead per level and design choice.

## Layout

```
src/ctamap/            core (record, graph, walk, clocks, mapjson, info, summary, diff, store), outputs (view,
                       perfetto, png), GPU side (session, nvrtc, cupti, counters, align, perturb, codegen), front ends
                       (include/ctamap/ctamap.cuh, cute.py, triton.py), check.py, cli.py, adapters/
templates/             copy-paste instrumentation for common kernel patterns (CUDA C++, CuTe DSL)
examples/              runnable single-GPU and two-GPU examples
tests/                 CPU tests; tests/gpu/ GPU checks (examples, front ends, overhead, templates)
docs/                  documentation
```

## Status

0.2.3. Tested on H100 SXM with CUDA 13.0 and CUDA 12.8 (NGC PyTorch 25.01), driver 580. The core needs
only numpy; GPU features need torch, cuda-python and cupti-python of the same CUDA major version (the `gpu-cu12` /
`gpu-cu13` extras); PM sampling needs CUPTI's headers (12.6 or later) and a C++ compiler.
Current ordered timers were checked on H100 against independent timestamps at every recorded warp's phase
starts and ends. The optimized CUDA FIRST mark passed three single-GPU runs with a maximum observed
gap of 1.152 µs against an adjacent reference. Three earlier eight-GPU captures at commit f2016c0
passed combined warp, invocation and FMA/HBM checks at 20 µs sampling. PM systematic error remains unverified.
With full loop accumulation and FMA/HBM sampling, reading FIRST only in the owning lane until its first
timestamp reduced synthetic step overhead from 14.03% to 8.33% (20 compute iterations) and from 9.35% to
7.42% (200). Coarse phases plus sampling cost 6.77% and 3.90%, respectively. All percentages use the
same Level 0 activity baseline. In separate activity traces without PM, the instrumented kernel's own
duration still increased by 23.31% and 16.76%.
These are two synthetic workloads, not DSV end-to-end measurements. Start with Level 0 plus captured graph edges,
add coarse phases to the kernel under study, and use loop accumulation only when needed. Decide optimization
keeps on unstamped execution. See [measured evidence](docs/measurements/h100-20261222.json) and
[overhead details](docs/overhead.md); historical results are not interchangeable with this version.
License: Apache-2.0 proposed, **pending approval** (see LICENSE). Origins: see NOTICE.

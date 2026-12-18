# ctamap

**Per-CTA maps of GPU kernel steps.** Kernel durations cannot tell a kernel's work from its waits: at small batch a
kernel on the critical path often sits idle waiting for its producer, for the producer's data, or for a peer GPU.
ctamap records the phases of every thread block (CTA) and warp, walks the critical path backward from CTA to CTA, and
splits every wait into **producer still working** (speed up the producer) or **handoff** (change the
synchronization). It is the per-CTA map of the µSmith paper (*µSmith: An Agentic Factory for the Fastest Specialized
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
| DRAM / compute utilisation on the same axis (CUPTI samples) | counter strips from CUPTI PM sampling (DRAM, SM, tensor, NVLink, L2...); `summary` prints them per segment, kind and phase, plus HBM-idle time |
| a map per version, compared segment by segment; proposals name the segment and the target | `ctamap store`, `ctamap diff`, `ctamap propose` |
| the timer writes slow the step: the measurement without them decides | perturbation block in every map, outlined in the viewer, printed by `summary` |

## Five-minute quick start

No GPU needed to look at maps:

```bash
git clone <this repository> ctamap && cd ctamap
pip install -e .[test]             # numpy, pytest, matplotlib (PNG without a browser)
pytest -q                          # CPU tests, a few seconds
ctamap summary examples/data/example1_map.json.gz     # a map measured on an H100 by example 1
ctamap view examples/data/example1_map.json.gz -o map.html     # open map.html in a browser (works offline)
ctamap export examples/data/example1_map.json.gz --perfetto trace.json   # open in ui.perfetto.dev (docs/reading-a-map.md)
ctamap launches examples/data/example1_map.json.gz      # agents: question commands (docs/agent-guide.md)
```

On a GPU machine (CUDA 12.x/13.x, H100 tested):

```bash
pip install -e .[gpu]              # torch, cuda-python, cupti-python (match your CUDA major version)
python examples/01_producer_consumer/run.py --out out/ex1          # one GPU: map, viewer, PNG, Perfetto, summary
python examples/02_two_gpu_sendrecv/run.py --out out/ex2           # two GPUs: clocks aligned from sends/receives
ctamap summary out/ex1/map.json.gz
```

Instrumenting your own kernel (CUDA C++):

```cpp
#include <ctamap/ctamap.cuh>                       // add -I<ctamap>/include
CTAMAP_PHASES(mainloop, epilogue);

__global__ void my_kernel(const float* x, float* y CTAMAP_PARAM) {
  CTAMAP_START();
  asm volatile("griddepcontrol.wait;" ::: "memory");
  CTAMAP_WAITED();
  for (...) { ...; CTAMAP_PHASE_LAST(mainloop); }
  CTAMAP_PHASE(epilogue);
  ...
  CTAMAP_END();
}
```

```bash
ctamap check-kernel my_kernel.cu --build --sass    # rules + both builds compared + off build == uninstrumented
```

Then build it twice (normal, and with `-DCTAMAP=1 -DCTAMAP_WARPS=<n>`), give the stamped launch its slice of a
`ctamap.Session` buffer, and call `Session.build(...)` - see [docs/collecting.md](docs/collecting.md).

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

0.1.0, unreleased. Tested on H100 SXM (CUDA 13.0, driver 580). The core needs only numpy; GPU features need torch,
cuda-python and cupti-python; PM sampling needs the CUDA toolkit's CUPTI headers and a C++ compiler.
License: Apache-2.0 proposed, **pending approval** (see LICENSE). Origins: see NOTICE.

# Changelog

All notable changes are listed here. Versions follow semantic versioning; schemas are versioned separately
(`ctamap.map/1`, `ctamap.summary/1`, `ctamap.launch/1`, `ctamap.diff/1`, `ctamap.check/1`, `ctamap.raw/1`, `ctamap.launches/1`, `ctamap.path/1`, `ctamap.ctas/1`,
`ctamap.phases/1`).

## Unreleased

- Question commands for agents (docs/agent-guide.md "Question -> command"): `launches`, `path`, `ctas`, `phases`
  (schemas `ctamap.launches/1`, `ctamap.path/1`, `ctamap.ctas/1`, `ctamap.phases/1`), `summary --kernel RE`,
  `diff --by kind|op|node|layer|pair` and `diff --kernel RE`. Layers come from node names; draft (MTP) stages
  (`mtp0.`, `mtp.0.`, `mhc.mtp0.`) are their own layers `mtp0`, `mtp1`... (`--layer mtp0`, `--layer mtp`), never main
  layer indices.
- `export --perfetto` rebuilt as the human viewer: one process per GPU (counter tracks for every GPU of
  `rank_counters`, DRAM read first, "% of peak"), the critical path track first, one track per kernel on the path,
  CTA job and lane (compute / loader) with the path CTA's phases inside each launch, path flow arrows, other launches
  packed, `--launch` / `--window` for one interval, every file checked by `perfetto.check`. Behaviour changes:
  **trace times are now on the map's axis** (the µs the text commands print; before, `axis.shift_us` was added; it is
  now `metadata.axis_shift_us`), and **per-warp tracks are opt-in** (`--warps`; before, always written). stdout: the
  output path on the first line as before, then one line of counts.
- `summary` carries the counter overlay (`overlay` key, text tables): counters (mean/min, range over every GPU) during
  each top segment, each kernel kind's work on the path and each phase of the CTAs on the path; HBM-idle time (DRAM read
  below `--hbm-low` while nothing computes or the path waits) with its largest intervals.
- `summary --launch KERNEL[:N]`: one launch in detail, schema `ctamap.launch/1`.
- Viewer (µSmith Figures 5 and 13): launches packed into rows by time (no overlapping lanes), CTAs without warp
  records drawn with the one role set the recorded CTAs carry (no more "unrecorded" rows), labels that never overlap
  (path µs first, then launch names in the room left, truncated or dropped; hover has all), phases colored inside the
  thick / thin lanes of path CTAs, a critical-path ribbon, counter strips right under the lanes (DRAM read first, y
  scale 0-100 %, hover = every counter), every GPU's strips collapsible (collapsed: one DRAM-read heat row per GPU),
  warp rows below them and optional.
- `summary` clock line: GPU count from `ranks` / `rank_counters` when the clock block has no offsets.

## 0.1.0 - unreleased

First version, extracted from an internal engine's profiling tools and made runtime-agnostic.

- Kernel side: `ctamap.cuh` (CUDA C++; register-held warp records, one coalesced store per warp, no barrier, loop
  modes LAST / FIRST / ACC, `CTAMAP_LEVEL`, compiled out by default), `ctamap.cute` (CuTe DSL), `ctamap.triton`
  (Triton, Level 1).
- Host side: `Session` (torch stamp buffer), `nvrtc` (both builds with cuda-python), `cupti` (kernel intervals),
  `counters` (CUPTI PM sampling), `align` (separate passes on one axis), `perturb` + `codegen` (overhead and code
  generation deltas in every map).
- Core: record parser (`ctamap1`, `cta1`, legacy `stamp2`), edges without a graph IR (`Graph.chain`,
  `Graph.from_streams`, explicit), backward critical-path walk with producer-working / handoff / slot / launch, one-
  latency multi-GPU clock fit, no-compute bands, jobs and lanes, opaque hints.
- Outputs: interactive offline HTML viewer, PNG (browser or matplotlib), Chrome-trace / Perfetto JSON, `summary`
  text + JSON, per-segment `diff`, map store with proposals.
- Guarded loop marks (`CTAMAP_PHASE_IF`, `CTAMAP_ACC_*_IF`), runtime phase index (`CTAMAP_PHASE_AT`), measured
  overhead per level and design (docs/overhead.md, `tests/gpu/overhead.py`).
- `ctamap check-kernel`: static rules for instrumented CUDA C++ / CuTe DSL sources, build comparison (registers,
  spills, shared memory, occupancy) and the off-build identity check.
- Adapter for the engine the tool came from (`ctamap.adapters.legacy`, `ctamap import-legacy`).

# Changelog

All notable changes are listed here. Versions follow semantic versioning; schemas are versioned separately
(`ctamap.map/1`, `ctamap.summary/1`, `ctamap.launch/1`, `ctamap.diff/1`, `ctamap.check/1`, `ctamap.raw/1`, `ctamap.launches/1`, `ctamap.path/1`, `ctamap.ctas/1`,
`ctamap.phases/1`, `ctamap.comm/1`, `ctamap.pair/1`, `ctamap.diagnose/1`).

## Unreleased (branch comm-handoff)

- **Steps of stock vLLM** (#43): a step is what runs between two copies of a result to the host. Before, `profile` could map one kernel, one
  CUDA graph without the sampling after it, or the whole window, and call that complete. Pieces are now compared with each other, and a
  window that cannot be split safely gives no map and says why. **Refused now, mapped before**: kinds of steps that strictly take turns,
  graphs with plain launches beside them that take 0.5 % of the time or more and no copies to go by, a window without any gap, one piece
  that is an exact repetition (docs/collecting.md lists all). `--manual` windows are not judged. New in `meta`: `step_period_us`,
  `cut_by_window`, `step_in_doubt`; `steps_like_this` counts only steps with the same kernels; in `kernels-<pid>.json`: `copies_to_host`
  ([correlation, device]). A helper process whose collector failed and that ended before the window no longer fails the capture.
- **First score on kernels that the tool was not fitted to** (#46): `diagnose` named launch, cause and change right in 1 of 51 maps, and was certain and wrong in 8
  (bench/diagnosis/README.md). Marks on a decode step of gpt-oss-20b: +5.9 % in the default form, +2.0 % at Level 1 (docs/overhead.md).
- **Waits in loops cost less** (#42): `CTAMAP_ACC_*` of a phase named `wait_*` reads the plain timer. Two pipelined products went from
  +54 and +65 % to +9.5 and +5.5 %, a decode step from +17.5 to +2.1 % (docs/overhead.md). `CTAMAP_LOOPS=1` brings the ordered timer
  back. Sums of the two are not comparable (in the two products the ordered timer showed 1.5 and 4.7 times as much waiting), so the map names the plain ones (`plain_timer_acc`, bit 47 of the record word: an older
  ctamap shows such sums about 140000 µs too long). For a wait that is a barrier and not a poll use the new `CTAMAP_ACC_*_ORDERED`; `check-kernel` warns (W108).
- **`diagnose` on real maps** (#42): names two blocks of one launch that share an SM (`stacked_blocks`), says when an early launch
  did not start early, and calls uneven blocks `likely`, because times do not tell more work from a slower place.
- **`ctamap diagnose`** (#40): for each large piece of the path, where it is, work or waiting, on whom, the floor, and what kind of
  change fits, each with its evidence, and `unknown` where the map cannot tell. `Slot(needs=...)` and a measured peak give the floor.
  `--vs` says whether the last change only moved the time. `diff`, `diagnose` and `store` take two maps of one version as the noise limit;
  storing the same version and key again keeps both maps (`--replace` drops the old ones). `check-kernel --build` keeps the compiler's message about serialized wgmma.
  What a block does before its dependency wait now counts as its work, not as a slow handoff. Benchmark with known answers:
  `bench/diagnosis`.
- **One writer per block is the default** (#38), as in µSmith's map: start, end of wait, and the timer at the end of each
  phase. `CTAMAP_WRITERS=0,8` / `Slot(writers=(0, 8))` choose the warps, one per role; `summary` names them, and a record
  written by another warp is refused. Before, warps 0 to 3 recorded: `CTAMAP_WARPS=4` and `Slot(warps=4)` bring that back.
  Word 0 of a record now also holds the warp's number: a reader from before this change shows no roles for new records.
  Warps that do not write no longer read the timer at the start. `CTAMAP_ENDS_ONLY=1` measures the cost of start and wait.
- **Waits inside a kernel** (#35): phases named `wait_*` and `Slot(waits=...)`. Each is charged to the producer launch up to
  the moment it published the data, or to the handoff after it; else it is a `wait` segment. None counts as work any more,
  `received` and `arrive<peer>` included. A consumer released before its producer ended is no longer charged with the whole
  producer (`early_release` in `summary`). `check-kernel` warns about a poll without a wait mark (W107).
- **An engine can hand over its CUDA graphs** (#34): `graphs-<pid>-*.json` with `"source": "engine"` gives edges, running ids
  and a name per node (docs/collecting.md). A step cut by the window no longer wins a tie, and a helper process that ended
  before the window is not waited for. `check-kernel` takes `pdl_wait()` as the dependency wait.
- **`ctamap pair`** (#31): runs a command once per capture (normal build, light marks, ordered marks) and joins them per
  launch: times from the light capture, phase shares from the ordered one, measured overhead of both (`ctamap.pair/1`).
  Captures of different steps are refused. Programs follow `CTAMAP_PASS` through `nvrtc.Kernel`, `Session` or the new
  `ctamap.passes`. GPU check `tests/gpu/pair_step.py`, `run_gpu.sh pair`.
- **One CUPTI per process** (#24): the collectors take the CUPTI wheel that PyTorch loads before the CUDA toolkit's copy.
  Two copies made a profiled server fail to start or exit. If a second copy is loaded anyway, the native collector refuses,
  names both libraries, and the profiled program keeps running. `CUPTI_HOME`, when set, is the only place searched, and an
  unusable one is an error. `ctamap profile` prints why a collector failed instead of waiting for the full timeout.
- **`CUPTI_ERROR_INVALID_KIND` from the native collector**: the forced flush after the window also returns the record of a
  launch still in progress, and CUPTI's reader stops there. The collector now uses the start time, or else the launch order on each stream, to
  tell whether an unfinished kernel can belong to the window. If it cannot, the capture is complete; if it may, the
  capture fails. This also catches a kernel that started in the window and was still running at the flush: until now it
  was left out without a message. The receipt `done-<pid>` has the window (`window_cupti_ns`), `untimed_outside`,
  `untimed_possible` and `unread_bytes`. Every collector error and the number of dropped records are reported, not
  only the first.
- **Communication marks outside poll loops** (docs/instrumenting-kernels.md "Communication kernels"): `CTAMAP_SENT()`,
  `CTAMAP_WAIT()`, `CTAMAP_RECEIVED()` (+ `_IF`) in `ctamap.cuh`, `st.sent / wait / received` in `ctamap.cute`; Level 1.
  Per-peer marks inside a poll loop serialised the polls and made a stamped all-reduce report its transit + poll as
  rank skew.
- **Clocks from those marks alone** (`comm.fit_last_sender`): a receiver completes when the last other GPU's data
  lands; one latency (transit + poll) and one offset per GPU, the last sender re-chosen to a fixed point; clock-free
  check `last_rank_agree`; `latency_prior_ns` when one GPU is last in every launch.
- **Wait split** (`comm.split_path`): a comm launch's path work becomes work / `skew` (a new path segment kind: waiting
  for a late GPU, `producer_rank`) / `handoff` with `transit: true` (transit + poll) / work; `m["skew"]` now carries
  per launch the late GPU, how late, this GPU's skew / transit and the floors. `build_maps` does this when the
  launches stamp `sent` / `received`; per-peer `arrive<src>` maps keep the older pairs fit.
- `ctamap comm MAP [--by op|kind|layer|late]` (`ctamap.comm/1`): the facts per comm launch on the path.
- **`CTAMAP_PHASE_ISSUE` / `CTAMAP_ITER_ISSUE`**: marks without the ordering read, for submissions; enable them with
  `CTAMAP_ISSUE=1` (docs/instrumenting-kernels.md "ISSUE marks"). Such builds write the record magics `0xC7A7` to
  `0xC7A9`, which older readers skip as missing records. Each ISSUE stamp is marked in the record; maps carry
  `phase_clock: globaltimer_issue` and `issue_phases`, and summary, viewer, diff and `phases` show them.
  `ctamap check-kernel` E012 / W106: an ISSUE mark that runs / can run after a barrier, fence or wait with no ordered
  mark in between. W106 also when new `cp.async` copies were submitted after the barrier (#27).
- **Fixes to these checks** (#27): a `return` inside a lambda no longer ends the E012 check of the function around it; a
  loop with a fixed trip count counts as running; the `phases --vs` warning says for each phase how either side stamped
  it.
- `ctamap check-kernel` E011: a mark inside a loop that polls memory.
- Templates `allreduce_oneshot` (CUDA C++, CuTe DSL) use the new marks; GPU check `tests/gpu/comm_check.py` (overhead
  of the marks vs normal and vs per-peer marks; attribution with an injected producer delay), `run_gpu.sh comm`.

## 0.2.3

- **Viewer (`ctamap view`), laid out like Nsight Systems / Nsight Compute**; everything it showed stays, with the same
  meaning (docs/reading-a-map.md):
  - compact header: a summary bar (path µs and its work / handoff / slot / launch split, producer working, no compute,
    opaque share, launches) and a compact perturbation chip; the long sentences moved to "Legend & notes"; the kinds
    with the most path time as chips;
  - an overview strip of the whole step with a draggable view frame; a sticky time axis with the cursor's time;
    collapsible row groups (critical path, launches, GPU counters, every GPU, warp rows) with labels on the left;
  - navigation: wheel / pinch zoom at the cursor, drag or swipe to pan, shift-drag or drag on the axis selects a
    range (duration, path µs by kind and no compute inside it; Z zooms to it), W / S / A / D / F keys;
  - the zoomed-out step is readable: each kernel kind has one color (by path time, the same in every view of a map),
    a kernel ribbon on the path, launches narrower than 5 px drawn as kind-colored blocks per 3 px column, narrow work
    segments as a red top line, wait hatches and amber bands on the lanes only where wide enough (all of them stay in
    the ribbons);
  - a detail panel per launch (click it or a path segment): duration, grid, CTAs, its path time split, producers and
    consumers, phases, jobs, CTA timing (quantiles and histograms of start offset and work), counters during the
    launch, perturbation, edges;
  - the per-kind table sorts and highlights a kind's launches; the search box outlines every match and steps through
    them (Enter); light and dark theme (follows the system, toggle with T); PNG export includes the legend, overview
    and axis; URL `#` options (`theme`, `window`, `range`, `select`, `seg`, `q`, `kind`, `tracks`, `warps`, `gpus`,
    `info`) for links and scripted screenshots.
- **`view_model`**: per node `kernel`, `cta` (CTA timing: `view.cta_stats`) and `ctr` (counter means during the launch:
  `view.counter_means`); `kinds` (per-kind rows), `opaque_us`, `opaque_cupti_us`; kind colors from
  `view.kind_colors`. `render_html` / `view_model` signatures and the CLI are unchanged.

- **Perfetto export** (`ctamap export --perfetto`): path segments that overlap in time (a walk over parallel
  branches) go to a second "critical path #2" track instead of failing the export; no flow arrow that would end
  before it starts; the trace is shifted so no event is negative (Perfetto dropped 11 slices of the DSV TP8 decode
  map); `metadata.trace_zero_us` says where map time 0 is.

## 0.2.2

- **CUDA graph edges** (`cupti.GraphEdgeRecorder`, `graph.from_cuda_graphs`): the edges of every CUDA graph a
  process instantiates, read through CUPTI's resource callbacks and libcuda once per graph, matched to a replay's
  kernel records by graph node id; a replay with parallel branches walks the branch that ended last instead of a
  chain in issue order. H100 (`tests/gpu/graph_edges.py`): a torch fork / join graph walks the longer branch, a
  300-kernel graph gets its 299 edges, replay time unchanged with the recorder on. docs/collecting.md "Edges".

## 0.2.1

- **`templates/cuda/ws_gemm.cu`**: the producer copies each tile with cp.async into the freed stage (as a TMA /
  cp.async producer does) instead of through registers, and both ACC marks run on every 4th K tile
  (`CTAMAP_ACC_*_IF`). Level 3 on the template: +22 % -> +4 % (10 µs kernel: +0.4-0.5 µs). v0.2.0's +22 % came from
  the register copy: any mark in its loop, even one that never ran, changed how the compiler batched the global loads
  (docs/overhead.md "Level 3 in a K loop").
- **`tests/gpu/acc_loop.py`** (`run_gpu.sh ... acc`): the template's marks taken apart one at a time, sampling
  intervals, both copies, SASS per build and the recorded ACC values.

## 0.2.0

Kernel-side overhead (docs/overhead.md "v0.1 -> v0.2"; H100, CUDA 12.8, both headers in one process):

- **Where the cost was**: not the timers (`%globaltimer` and `%clock64` are both cheap `CS2R` reads) but the end of
  every warp: the CTA header (a shuffle, a lane-divergent `if`/`else` chain, 64-bit CTA-id math, a second store) and a
  lane-dependent store branch.
- **`ctamap.cuh`**: no CTA header; warp word 0 carries a magic, the CTA id mod 2^16 and `%smid` (role in bits 0..15);
  every lane stores its own word (one 256-byte store per warp, no shuffle, no branch); record address and identity
  computed at `CTAMAP_START()` (`CTAMAP_EARLY=1`, default; `0` moves them to the end), 32-bit address math; every keep
  is one PTX `selp`; ACC without an extra register. Level 1 per launch: `reduce_kernel` +0.51 -> +0.06 µs,
  `pc_kernel` +0.58 -> +0.16 µs, `pdl_consumer` / `splitk_gemm` +0.29 -> +0.10 µs, a 1.3 µs element-wise kernel
  +0.35 -> +0.19 µs. Level 3: `pc_kernel` +1.02 -> +0.51 µs, `ws_gemm` skeleton +11.1 -> +6.9 µs.
- **CTA mode**: `-DCTAMAP_WARPS=1 -DCTAMAP_GUARD=1` records warp 0 only and the other warps skip every mark (1.3 µs
  kernel: +0.06 µs); no warp lanes, and the CTA's end is warp 0's.
- **Host**: `record.parse` reads the header-less records and the v0.1 ones; a CTA's `main` is its lowest recorded
  warp's (`CTAMAP_HEADER_WARP` is ignored). `ctamap.cute` writes the header-less record (no thread-0 header stores).
- `tests/gpu/overhead_before_after.py` (`run_gpu.sh ... beforeafter`): any earlier ref against the tree, one process.

## Unreleased (released as 0.1.0)

Fixes from a fresh-user test (clone, quick start, GPU install on NGC PyTorch 25.01 / CUDA 12.8):

- **GPU install**: extras `gpu-cu12` / `gpu-cu13` pin `cuda-python` and `cupti-python` to the CUDA major version of
  torch and include matplotlib (`gpu` stays, as the CUDA 13 set). The unpinned `gpu` pulled 13.x packages onto CUDA 12
  torch images. README: every extras spec quoted (`'.[test]'`, zsh), a `pip uninstall -y cuda-python cuda-bindings`
  step first (the cuda-python 12.6 that NGC images ship owns files that `cuda-bindings` installs; upgrading in place
  deletes them: `No module named 'cuda'`), `--counters` in the GPU example, `check-kernel --build --sass` on a
  template. A failed `cuda.bindings` / `cupti` import now says what to install.
- **DRAM idle, two questions**: new `dram_low` (summary overlay): the share of the whole step (µs, %) with DRAM read,
  write and both below `--hbm-low`, whatever ran, plus a `rd<X%` column per top segment and kernel kind
  (`dram_read_low_pct`). The old figure keeps its JSON key `hbm_idle` (now with `scope`) and is printed as
  `hbm_idle_on_waits`: it only counts no-compute and path-wait times (example 1: 1.1 µs, while DRAM read is below
  10 % for 91 % of the step). Agent guide and skill say which to read.
- **Opaque kernels**: the hint is relative to the path (>= 5 %; the 50 µs floor is gone, `min_us` stays as an
  option), so a CUPTI-only kernel at half of a 67 µs path is listed. Top segments of CUPTI-only launches read
  `work <node> (opaque, CUPTI only)` with their own fix text; rows carry `source` and `opaque`. CUPTI-only launches show
  their grid's CTA count (viewer, PNG, `launches`, `summary --launch`) instead of "1 CTAs", and CTA `-1` prints as `-`.
  The viewer draws the documented dashed outline on every opaque work segment.
- **Phase names**: a phase is named by the mark that ends it. Example 1's main-loop mark is now `mainloop` (it was
  `epilogue`, so the 30 µs main loop read "epilogue"); the `ws_gemm` templates, the README snippet and
  docs/instrumenting-kernels.md place `mainloop` after the loop and `epilogue` after the epilogue, and state the rule.
  `examples/data/example1_map.json.gz` is regenerated on an H100 (CUDA 12.8) and `docs/img/example1.png` re-rendered from it.
- **PNG without a browser** (matplotlib) is readable: launch names and CTA counts, µs on path segments, phase colors
  and names, a legend, a time axis, counter strips with names (counters near 0 listed in one line), height fitted to
  the content. Browser PNGs are cut to the page height.
- **Viewer**: warp rows labelled (`<launch> CTA <c>` heading, `w<i> <role>` per row), blocks packed by time so labels
  of different CTAs never collide; counters below 1 % all step drawn as thin rows.
- `check-kernel`: `--build` / `--sass` without cuda-python prints what to install instead of a bare
  ModuleNotFoundError; E003 names a pasted `...` placeholder; the sm_90 occupancy estimate rounds the register-limited
  warps to the allocation granularity of 4 (80 registers x 160 threads: 4 CTAs per SM, as the driver says, not 5).
- Question commands print `map: <file>` (JSON `map.file`) instead of `map: None`; `store` keeps the map's meta in the
  index and the stored map (with `key` / `version`); Perfetto handoff slices are named `handoff <producer> -> <node>`
  like the CLI.
- README: the `include` link points to `src/ctamap/include` (and how to find it from an installed package).
- docs/overhead.md: per-kernel table measured on an H100 (CUDA 12.8; every shipped CUDA C++ kernel at Level 1 and its
  full level, CuTe DSL kernels and templates, CUPTI +0.2 %, PM sampling +0.4 %) and the overhead on a real 8 x H100 decode step; `tests/gpu/overhead_kernels.py`
  (run_gpu.sh step `kernels`) times every shipped kernel at Level 1 and full level, CuTe DSL kernels, CUPTI and PM
  sampling.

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
  below `--hbm-low` while nothing computes or the path waits; printed as `hbm_idle_on_waits` since the fixes above)
  with its largest intervals.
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

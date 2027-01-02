---
name: ctamap
description: Map where a GPU step's time goes, CTA by CTA - the critical path through the step's kernels, each wait split into "producer still working" vs "handoff", no-compute time, opaque kernels, multi-GPU clock alignment, hardware counters on the same axis - and compare maps across versions with proposals that name the segment they cut. Use when a latency-bound step (decode, small batches) must get faster and kernel durations alone cannot say whether a kernel is slow or waiting; when deciding between faster code and different synchronization; and to instrument a kernel you are optimizing. Not for deciding whether a change is kept (use the unstamped step time).
---

# ctamap for agents

## When to use

- A step is latency-bound and per-kernel durations (CUPTI, Nsight Systems) do not tell work from waiting.
- You need to choose the next change: faster code in a kernel (slow producer) or different synchronization between
  two kernels (slow handoff), or a grid that does not fit one wave (slot).
- You changed a kernel and want to know which segment of the path moved, and whether your proposal's target was met.

Rule: **the map explains, the unstamped measurement decides.** Never report stamped µs as a speed-up; quote the
unstamped step time (`summary` prints it as `decision:`).

## Commands

```bash
ctamap diagnose MAP.json.gz [--vs PREV.json.gz] [--same MAP2.json.gz]   # read this first: short answers (below)
ctamap summary MAP.json.gz                 # the path in full: compact text, stable keys
ctamap summary MAP.json.gz --json          # the same as ctamap.summary/1 JSON
ctamap summary MAP.json.gz --launch KERNEL[:N]   # one launch: row groups, phases per lane, counters (ctamap.launch/1)
ctamap view MAP.json.gz -o map.html [--launch KERNEL]     # for a human; --launch opens on one launch
                                                          # (--window=T0:T1 µs; use "=" when T0 is negative)
ctamap export MAP.json.gz --png map.png [--launch KERNEL] # a picture you can look at
ctamap export MAP.json.gz --perfetto trace.json [--launch NAME | --window T0:T1]   # for a person: ui.perfetto.dev
ctamap diff PREV.json.gz CUR.json.gz [--json d.json]      # what moved, per segment
ctamap store MAP.json.gz --root maps --version V --key decode_B1
ctamap propose --root maps --key decode_B1 --segment "work l3.attn" --target 40 --by me --note "split KV"
ctamap diff --root maps --key decode_B1                   # latest version vs the one before, with proposals
ctamap check-kernel kernel.cu [--build --sass]            # after instrumenting
ctamap validate MAP.json.gz
ctamap launches MAP.json.gz --kernel w13               # one row per launch: times, path µs, skew (below)
ctamap path MAP.json.gz --by op                        # the critical path aggregated / filtered
ctamap ctas MAP.json.gz --launch layers.10.ffn.moe.w13 # CTA distribution, the latest CTAs and why
ctamap phases MAP.json.gz --kernel mhc --by op         # warp phases over all warp records
```

## Question -> command

Answer profiling questions with these commands, not with Python against the map JSON: their output states the units
and what the map cannot tell, and `--json` gives the same as a versioned schema (docs/schema.md). Filters, on
`launches`, `path`, `ctas`, `phases`: `--kernel RE` (searched in the kernel kind), `--name RE` (node name),
`--layer 10|5-8|0,2` (main layer index from the node name: `l10.`, `layers.10.`, `mhc.l10.`), `--layer mtp0|mtp0-2|mtp`
(draft / MTP stages: `mtp0.`, `mtp.0.`, `mhc.mtp0.`; they are never main layers, `--by layer` lists them as `mtp0`,
`mtp1`...), `--window T0:T1` (µs, overlapping), `--on-path`; `--top N` rows (0: all). "op" = the node name with its
layer index replaced by `*` (`l*.wo_a`, `layers.*.ffn.moe.w13`, `mtp*.wo_a`), to sum one operation over all layers.
`--launch` (one launch) and `--around` (the path around one node) refuse `--kernel` / `--name` / `--layer`; a
`--sort` key the mode does not support is refused, not ignored.

| Question | Command |
|---|---|
| Where is the time, is it work or waiting, on whom, how short can it get, what kind of change fits | `diagnose MAP` |
| Did the last change only move the time to another kernel | `diagnose MAP --vs PREV --same MAP2` |
| Where does the step's time go, what kind of fix does each piece need | `summary MAP` |
| Path time / top segments / counters of kernel X only | `summary MAP --kernel RE` |
| How often are DRAM reads low (per segment / kind too) | `summary MAP`: `dram_low`, column `rd<10%` |
| Low DRAM activity during compute gaps or path waits | `summary MAP`: `hbm_idle_on_waits` |
| Which kernels on the path the map cannot see inside | `summary MAP`: `opaque`, `(opaque, CUPTI only)` on top segments |
| One launch in detail (row groups, phases per lane, counters) | `summary MAP --launch KERNEL[:N]` |
| Per-launch (per-layer) times of X: start, release, end, duration, CTAs, grid, on the path? | `launches MAP --kernel RE` (or `--name`, `--layer`) |
| The same summed / median / p90 per kernel kind, op or layer | `launches MAP --by kind\|op\|layer` |
| Gap between the end of A and the release of the next launch | `launches MAP --name 'attn_ar\|mhc'` (column `aft_prev`) |
| Counters (DRAM / SM / tensor %) during the launches of X | `launches MAP --kernel RE --counters [--by op]` |
| Per-rank skew at the collectives: spread, which rank arrived last | `launches MAP --kernel ar --by op` (or rows: `spread`, `last`) |
| Which share of this all-reduce is a late producer on this GPU, transit + poll, or a late GPU? | `comm MAP --name NAME` (columns `prodw` / `handoff_in`, `transit`, `skew` + `late`) |
| Is a collective's time mostly transit + poll or waiting for late GPUs, over all launches / per op? | `comm MAP [--by op]` (totals: `skew` vs `transit`) |
| Which GPU was late, how often, by how much | `comm MAP --by late` (`late_rank_counts`), rows: `late`, `late_us` |
| What is the transit floor (one-way transit + poll) of the comm kernels? | `comm MAP` (header: `transit+poll floor`, `clock-free floor`) |
| Why was the late GPU late (its producer or its own push)? | that GPU's map: `launches MAP_r --name NAME` (release vs the other GPUs' on the shared axis) |
| What else ran while X ran; which launches shared its SMs | `launches MAP --during NAME` |
| Path time per kernel kind x segment kind (work / handoff / slot / producer-working) | `path MAP --by kind [--kernel RE]` |
| Path time of one op over all layers; per layer; per node | `path MAP --by op\|layer\|node` |
| Which producer -> consumer handoffs cost most | `path MAP --by pair --seg handoff` |
| The path segments in a time window / around node X / of layer L | `path MAP --window T0:T1`, `--around NAME[:K]`, `--layer L` |
| CTA spread inside a launch (start / wait / work / end percentiles), per job, SM, grid coordinate | `ctas MAP --launch NAME [--group-by job\|sm\|gx\|gy\|mod:K]` |
| Which CTAs were late and why (started late: SM slot holder; released late; worked long) | `ctas MAP --launch NAME --late 10` |
| CTA spread over all launches of X (times relative to each launch) | `ctas MAP --kernel RE [--group-by node]` |
| Warp phase durations of X over its launches, per role (loader / compute lane) | `phases MAP --kernel RE [--by op\|node]` |
| Did a phase move between two versions | `phases CUR --kernel RE --vs PREV` |
| What moved between two maps, per segment / kind / op | `diff PREV CUR [--by kind\|op\|pair] [--kernel RE]` |

What they cannot tell: every time is from the stamped build (`note:` line; decide on the unstamped step time); warp
phases exist only for CTAs with warp records (the CTAs on the path and the last-ending CTA of each launch: `phases`
prints how many); a launch known only from CUPTI (`c` in `launches`) has no per-CTA rows; counters are device-wide,
one sample per 2 µs; a map is one rank (`launches` shows the skew the build measured across ranks).

Humans look at maps in the viewer (`ctamap view`) or in Perfetto (`ctamap export --perfetto`, ui.perfetto.dev);
agents use the text commands above (and their `--json`), not screenshots.

## Reading `diagnose`

One block per piece of the critical path, the largest first. Take its lines in this order:

1. **work or wait.** A piece is named after the launch that holds the path. If `b` waits while `a` still works, the piece is `a`'s work: make
   `a` faster. If `a` had already ended or published, the piece is `b`'s, a slow handoff: the time lies in how `b` learns that `a` is
   done, and the code of neither is slow. If `b` waits for another GPU or for other warps, go to whom the line names.
2. **cause.** Without a word before it, the times in the map show it. `likely:` something real was seen, but how much time it costs
   was not measured (a message of the compiler, blocks that share an SM). `possible:` it depends on a question that only the
   source answers, and the line names the question. Better shown causes come first. `unknown` is an answer too: the map shows where the time is, and not why.
   Read the source of that phase, or do what `not known` says, before you choose a change. `also:` names further causes.
3. **floor.** At the floor there is nothing to gain from faster code. Without `Slot(needs={"bytes": ...})` and a peak rate
   (`--peak-gbs`, measured on that GPU, or `meta.peak`) the floor is unknown, which is not the same as far away.
4. **change.** Each line says what kind of change fits and, if the map shows it, how much it can save at most. A condition in it
   ("if `table` does not need the data") is for you to check in the source.
5. **against the version before** (`--vs`). If the saved time came back elsewhere, the next change belongs there. Differences
   below the noise of one version are not listed. The noise needs the same version mapped twice (`--same`); `ctamap store` keeps
   both maps and `diagnose --root --key` uses them. Map both versions twice: with two maps of one version only, a step that did not
   change looks changed in about 1 of 5 comparisons; with two of each in 1 of 10; with three of each in 1 of 25.

Trust the launch, and check the cause: on 17 faults in kernels that the tool was not fitted to, it named the launch in 48 of 51 maps, the cause in 1, and was
certain and wrong in 8 (bench/diagnosis/README.md). Read the source, the grid and the launches beside it before you act.
Call a cause certain only if it has no `likely:` or `possible:`, or after you have settled the open question yourself. The unmarked step time decides whether a change is kept.

## Reading `summary`

```
path_us: 67.0 = work 65.9 + handoff 1.1 + slot 0.0 + launch 0.0; producer-working (overlapped, not added) 30.1
perturbation: step unstamped 67.632 µs, stamped 69.76 µs, delta 3.15%; kernels over 5.0%: pc, reduce
decision: stamped map explains; decide keeps on the unstamped step time (67.632 µs)
top_segments (on the path; fix it calls for):
      34.78 µs  51.9%  work scale (opaque, CUPTI only)  -> CUPTI interval only (no stamps), so any wait inside scale...
      29.76 µs  44.4%  work pc  -> the kernel's own work: faster code (or less work) in pc
       1.09 µs   1.6%  handoff pc -> reduce  -> producer finished, consumer not yet released: different synchronization...
overlapped_waits (consumer resident while producer worked; not on the span):
      28.70 µs  producer-working pc -> reduce
no_compute: 1.0 µs (1.5% of path) in 1 gaps, longest 1.0 µs
opaque (kernels on the path the map cannot see inside, >= 5% of the path; ...): elementwise 34.8 µs (51.9%, CUPTI only)
clock: 2 GPUs aligned by one latency 5340 ns over 64 pairs, median |residual| 522.5 ns      (example 2)
```

- `path_us` is the walked path; its parts sum to it. `producer-working` is waiting that overlapped the producer.
- `top_segments` are the largest pieces of the path with the kind of fix each calls for. Segment names are the ones
  `diff` and `propose` use.
- `by_kind` sums the path per kernel kind (the same kernel in every layer).
- A large `producer-working X -> Y` says: X is the bottleneck, not Y.
- `(opaque, CUPTI only)` after a work segment: the launch has no stamps, so its bar is the kernel's whole CUPTI
  interval and any wait inside it counts as work. Stamp it (Level 1) before deciding it is slow code.
  `(opaque, no named phases)`: stamped, but nothing inside the work is named. `opaque` lists the kernels whose opaque
  time is at least 5 % of the path (relative to the step, so short steps are covered too).
- `perturbation`: if the kernel you study is flagged (moved > 5 %), its stamped segments are less reliable; lower its
  level (`-DCTAMAP_LEVEL=1`) or stamp fewer kernels and compare.
- `clock` (several GPUs): compare `median |residual|` with the waits you reason about; sub-µs waits below it are noise.

### The counter overlay (maps with counter strips)

`summary` ends with what the hardware did during each item (CUPTI PM sampling, device-wide, % of peak, one sample per
`interval_ns`): `mean/min` on this GPU, and `GPUs lo-hi` = the range of every GPU's mean over the same interval.

```
dram_low (whole step, this GPU, whatever ran): DRAM read < 10% for 61.0 µs = 91.1% of the 67.0 µs step; DRAM write < 10% ...
overlay_top_segments:
  segment                        µs  rd<10% dram_rd dram_wr      sm  tensor   warps  nvl_rx  nvl_tx
  work scale                   34.8     94%   4/0    20/3    90/25    0/0    21/2     0/0     0/0
  work pc                      29.8     86%   5/0     6/0    98/79    0/0    26/13    0/0     0/0
overlay_phases (CTAs on the path; a phase runs from the previous mark to its own; ...):
  gemv_ws: 1 launches, 1 CTAs on the path; compute 4 warps (consumer), loader 1 warps (loader)
    compute mainloop        29.75   5/0     6/0    98/79    0/0    26/13    0/0     0/0
hbm_idle_on_waits: 1.1 µs (1.6% of path) with DRAM read < 10% (writes unknown) while no compute CTA works or the path waits, ...
```

Two DRAM-idle figures answer two different questions; pick the one that matches yours:

| Question | Read | Example 1 |
|---|---|---|
| How often is DRAM read traffic low? | `dram_low` (whole step), `rd<10%` column per segment / kind | 61.0 µs = 91 % of the step has low read bandwidth; check writes and individual phases before inferring a bottleneck |
| Which waits have low DRAM traffic? | `hbm_idle_on_waits` (JSON key `hbm_idle`, `scope` says so) and its largest intervals | 1.1 µs: check coverage and writes before proposing prefetch |

A small `hbm_idle_on_waits` does not mean HBM is busy: in example 1 it is 1.1 µs while DRAM read stays below 10 % for
91 % of the step.

- Check counter provenance, alignment error, overflow and missing metrics before using an overlay. Separate-run
  counters cannot prove that a sampled resource was busy during a particular warp phase in this execution.
- Low Tensor activity does not mean low compute utilization: an FMA/ALU kernel may not use Tensor cores at all.
  Select `profile --counter-focus fma` for full FMA activity or `--counter-focus tensor` for Tensor activity.
  H100 cannot sample both together in the tested configuration. `fmalite_pct` measures only FMA-lite, not all FMA
  pipes; `sm_active_pct` counts active SM cycles, not useful arithmetic throughput. Missing counters are unknown.
- Consider both DRAM reads and writes. Low reads alone do not mean idle HBM. High measured bandwidth supports a
  bandwidth-limit hypothesis; compare against an appropriate measured roofline and verify with an unstamped A/B.
  Low activity in the relevant compute pipes and HBM suggests checking dependency waits, instruction latency and
  parallelism, but cannot establish the cause without phase and dependency evidence.
- `dram_low` and the `rd<10%` column: the share of the step (or of one segment / kind) with DRAM read below the
  threshold, whatever ran. `hbm_idle_on_waits`: only compute gaps and path waits with both reads and writes low.
  Check `covered_us` against `eligible_us`. With no write strip, `basis: read_only_proxy` cannot establish idle HBM.
  `--hbm-low PCT` changes the threshold of both (default 10 %).
- A wide `GPUs` range shows different measured activity. Check clock alignment, workload differences and phase marks before calling it rank skew; compare `rank_counters` in the viewer.
- Phases shorter than one sample (see `interval_ns`) read their neighbours too; trust phases of several samples.

## Proposing

A proposal names the segment it cuts and how short it can get, before you implement it:

```bash
ctamap propose --root maps --key decode_B1 --segment "handoff l3.qkv -> l3.attn" --target 0.5 --by agent-7 \
  --note "PDL with trigger after the last K tile"
```

After the change: measure the unstamped step (decides), map the new version, `ctamap store` it, and
`ctamap diff --root maps --key decode_B1` reports the segment before -> after and whether the target was reached.

## Instrumenting a kernel you are optimizing

The default build compiles every mark to nothing (verified by `ctamap check-kernel --sass`), so add marks once and
never remove them.

Use the default form on every kernel that may be on the path: one writer per block, start, end of wait, and 2 to 5 phases that
end outside the loops. Name every wait inside a kernel `wait_<what>` and declare what it waits for. Record several warps or
counters only for the one kernel under study.

1. **Level 1** (selected kernels whose internal waits need explanation): `#include <ctamap/ctamap.cuh>`; `CTAMAP_PARAM` as the last parameter;
   `CTAMAP_START();` first; `CTAMAP_WAITED();` right after `griddepcontrol.wait` (or the dependency spin);
   `CTAMAP_END();` last and before every `return`.
2. **Level 2** (warp-specialized kernels): `CTAMAP_ROLES(loader, mma);` at file scope, `CTAMAP_ROLE(loader);` at the
   top of each warp role's branch (whole warp, not inside `elect_one`).
3. **Level 3** (the kernel under study): `CTAMAP_PHASES(fill, mainloop, epilogue);` - 3 to 5 coarse phases; inside
   loops use `CTAMAP_PHASE_FIRST`, `CTAMAP_PHASE_LAST` or `CTAMAP_ACC_BEGIN/END`. A phase is named by the mark that
   ends it (it runs from the previous mark to its own): put `CTAMAP_PHASE(mainloop)` right after the main loop and
   `CTAMAP_PHASE(epilogue)` after the epilogue's stores.
4. **Waits**: after a flag spin or any poll, `CTAMAP_PHASE(wait_tile)`; host `Slot(waits={"wait_tile": "<launch>"})`. An
   undeclared wait is printed as `on ?`, an unmarked one is read as work (W107).
5. Start from a template (`templates/cuda/*.cu`, `templates/cute/*.py`) for warp-specialized GEMM, split-K, PDL
   consumer, all-reduce.
6. Check: `ctamap check-kernel kernel.cu --build --sass` must print OK: every path reaches `CTAMAP_END`, `WAITED`
   follows the wait, names are declared, loop modes stated, the off build is byte-identical to the stripped source,
   and the stamped build keeps occupancy and shared memory.
7. Host: `Slot(name, grid=..., phases=(...), roles=(...))` in the same order as the macros;
   launch the stamped build with the slice pointer as the last argument (docs/collecting.md).

8. Numbers: `ctamap pair -o DIR --manual --wait -- <program>` gives kernel times from a light capture, phase shares from
   the ordered one and the overhead of both (docs/collecting.md). Quote those, not the times of a Level 3 map.

## Do not

- Do not put a mark inside a lane-divergent branch, or a plain `CTAMAP_PHASE` in a loop.
- Do not record several warps, or phases inside loops, on every kernel. The default form is for all, the rest for one.
- Do not compare a stamped step time with an unstamped one.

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
ctamap summary MAP.json.gz                 # read this first: compact text, stable keys
ctamap summary MAP.json.gz --json          # the same as ctamap.summary/1 JSON
ctamap summary MAP.json.gz --launch KERNEL[:N]   # one launch: row groups, phases per lane, counters (ctamap.launch/1)
ctamap view MAP.json.gz -o map.html [--launch KERNEL]     # for a human; --launch opens on one launch
                                                          # (--window=T0:T1 µs; use "=" when T0 is negative)
ctamap export MAP.json.gz --png map.png [--launch KERNEL] # a picture you can look at
ctamap export MAP.json.gz --perfetto trace.json           # ui.perfetto.dev
ctamap diff PREV.json.gz CUR.json.gz [--json d.json]      # what moved, per segment
ctamap store MAP.json.gz --root maps --version V --key decode_B1
ctamap propose --root maps --key decode_B1 --segment "work l3.attn" --target 40 --by me --note "split KV"
ctamap diff --root maps --key decode_B1                   # latest version vs the one before, with proposals
ctamap check-kernel kernel.cu [--build --sass]            # after instrumenting
ctamap validate MAP.json.gz
```

## Reading `summary`

```
path_us: 70.6 = work 69.5 + handoff 1.1 + slot 0.0 + launch 0.0; producer-working (overlapped, not added) 32.2
perturbation: step unstamped 68.544 µs, stamped 71.648 µs, delta 4.53%; kernels over 5.0%: pc, reduce
decision: stamped map explains; decide keeps on the unstamped step time (68.544 µs)
top_segments (on the path; fix it calls for):
      37.73 µs  53.5%  work scale  -> the kernel's own work: faster code (or less work) in scale
       1.06 µs   1.5%  handoff pc -> reduce  -> producer finished, consumer not yet released: different synchronization...
overlapped_waits (consumer resident while producer worked; not on the span):
      29.92 µs  producer-working pc -> reduce
no_compute: 1.0 µs (1.4% of path) in 1 gaps, longest 1.0 µs
opaque: none above the hint threshold
clock: 2 GPUs aligned by one latency 5340 ns over 64 pairs, median |residual| 522.5 ns      (example 2)
```

- `path_us` is the walked path; its parts sum to it. `producer-working` is waiting that overlapped the producer.
- `top_segments` are the largest pieces of the path with the kind of fix each calls for. Segment names are the ones
  `diff` and `propose` use.
- `by_kind` sums the path per kernel kind (the same kernel in every layer).
- A large `producer-working X -> Y` says: X is the bottleneck, not Y.
- `perturbation`: if the kernel you study is flagged (moved > 5 %), its stamped segments are less reliable; lower its
  level (`-DCTAMAP_LEVEL=1`) or stamp fewer kernels and compare.
- `clock` (several GPUs): compare `median |residual|` with the waits you reason about; sub-µs waits below it are noise.

### The counter overlay (maps with counter strips)

`summary` ends with what the hardware did during each item (CUPTI PM sampling, device-wide, % of peak, one sample per
`interval_ns`): `mean/min` on this GPU, and `GPUs lo-hi` = the range of every GPU's mean over the same interval.

```
overlay_by_kind (during the kind's work segments on the path):
  kind                µs dram_rd dram_wr      sm  tensor   warps  nvl_rx  nvl_tx  | GPUs  dram_rd       sm
  cu_moe_w13      1123.7  45/0     6/0    98/18    6/0    46/3     0/0     0/0    |         45-47    93-98
overlay_phases (CTAs on the path; a phase runs from the previous mark to its own; ...):
  cu_moe_w13: 43 launches, 3 CTAs on the path; compute 8 warps (compute+epilogue)
    compute mma     9.31  47/0     6/0    99/20    6/0    47/3     0/0     0/0    |         47-53    94-99
hbm_idle: 1569.6 µs (22.9% of path) with DRAM read < 10% while no compute CTA works or the path waits, ...
```

- A kernel on the path with low `dram_rd` and low `tensor` in its main phase is bound by neither HBM nor tensor pipes:
  latency, synchronization or too little parallelism (check `warps`).
- `dram_rd` near the HBM roofline (~80-90 % on H100) in a phase: that phase is bandwidth-bound; fewer bytes win.
- `hbm_idle` is time the HBM could be streaming the next weights: the largest intervals name the path work around them
  (prefetch / overlap candidates). `--hbm-low PCT` changes the threshold (default 10 %).
- A wide `GPUs` range on one item: the GPUs do not do the same thing then (skew; compare `rank_counters` in the viewer).
- Phases shorter than one sample (2 µs) read their neighbours too; trust phases of several samples.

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

1. **Level 1** (every kernel you own): `#include <ctamap/ctamap.cuh>`; `CTAMAP_PARAM` as the last parameter;
   `CTAMAP_START();` first; `CTAMAP_WAITED();` right after `griddepcontrol.wait` (or the dependency spin);
   `CTAMAP_END();` last and before every `return`.
2. **Level 2** (warp-specialized kernels): `CTAMAP_ROLES(loader, mma);` at file scope, `CTAMAP_ROLE(loader);` at the
   top of each warp role's branch (whole warp, not inside `elect_one`).
3. **Level 3** (the kernel under study): `CTAMAP_PHASES(fill, mainloop, epilogue);` - 3 to 5 coarse phases; inside
   loops use `CTAMAP_PHASE_FIRST`, `CTAMAP_PHASE_LAST` or `CTAMAP_ACC_BEGIN/END`.
4. Start from a template (`templates/cuda/*.cu`, `templates/cute/*.py`) for warp-specialized GEMM, split-K, PDL
   consumer, all-reduce.
5. Check: `ctamap check-kernel kernel.cu --build --sass` must print OK: every path reaches `CTAMAP_END`, `WAITED`
   follows the wait, names are declared, loop modes stated, the off build is byte-identical to the stripped source,
   and the stamped build keeps occupancy and shared memory.
6. Host: `Slot(name, grid=..., warps=<CTAMAP_WARPS>, phases=(...), roles=(...))` in the same order as the macros;
   launch the stamped build with the slice pointer as the last argument (docs/collecting.md).

## Do not

- Do not put a mark inside a lane-divergent branch, or a plain `CTAMAP_PHASE` in a loop.
- Do not stamp every kernel at Level 3; stamp the ones you study (selective stamping), the rest stay Level 0-1.
- Do not compare a stamped step time with an unstamped one.

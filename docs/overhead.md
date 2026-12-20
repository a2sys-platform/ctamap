# Measured overhead

Stamps change what they measure; this page says by how much, for each level and for the design choices behind the
kernel-side code. Every map also carries its own measurement (`perturbation`), so these numbers are a guide, not a
correction.

Setup: H100 SXM 80 GB, CUDA 13.0 (NVRTC, `sm_90`), driver 580; example 1's step (`scale_kernel` -> `pc_kernel` ->
`reduce_kernel`, PDL between them); `pc_kernel` = 264 CTAs of 1 loader + 4 compute warps, 8 tiles each, stamped with
`CTAMAP_WARPS=5`. Variants interleaved in 10 rounds of 20 steps (200 steps each); CUPTI kernel intervals; medians.
`pc own` = pc's end minus scale's end (its time after the producer finished). Reproduce:
`bash tests/gpu/run_gpu.sh OUT overhead` (writes `overhead_iters{200,20}.json`).

## Per level and design (pc_kernel)

`iters` = dependent FMAs per row per tile: 200 makes each tile compute-heavy, 20 makes the tile loop short so marks
inside it weigh more.

| Variant | What is stamped | regs | pc own, iters 200 | pc own, iters 20 | step, iters 200 | step, iters 20 |
|---|---|---|---|---|---|---|
| normal | nothing (the default build) | 60 | 29.82 µs | 24.16 µs | 68.77 µs | 63.10 µs |
| L1 | start / waited / end | 64 | +2.5 % | +2.4 % | +1.5 % | +1.4 % |
| L1, timer at start only | as L1, `%globaltimer` read once per warp | 64 | +3.1 % | +2.3 % | +1.7 % | +1.5 % |
| L2 | + roles | 64 | +4.8 % | +2.9 % | +2.6 % | +1.7 % |
| L3 | + 4 named phases; FIRST + ACC marks inside the tile loop | 60 | +6.7 % | +15.5 % | +3.3 % | +6.5 % |
| L3 without the ACC marks | FIRST in the loop, `mainloop` after it | 64 | +4.7 % | +3.4 % | +2.3 % | +1.9 % |
| L3, ACC on every 4th tile only | `CTAMAP_ACC_*_IF((t & 3) == 0)`, `CTAMAP_PHASE_IF(t == 0)` | 60 | +6.8 % | +15.7 % | +3.5 % | +6.6 % |
| L3, direct stores | every mark also stored to global memory at once (the older design) | 61 | +8.8 % | +18.4 % | +4.2 % | +7.5 % |

`reduce_kernel` (1.60 µs after its producer, 132 CTAs of 8 warps) at Level 1 (+ `MAIN`): +0.51 µs with 2 recorded
warps, +0.48 µs with the timer read at start only, +0.51 µs with 1 recorded warp; registers 26 -> 32, occupancy
unchanged. Occupancy and shared memory were unchanged in every variant (`ctamap check-kernel --build`).

Tools: CUPTI activity tracing changed the unstamped step by +0.0 to +0.3 % (CUDA events, 5 x 200 steps). PM sampling
runs in its own unstamped pass (see collecting.md) and is not stacked on the stamps.

## Per kernel

Each kernel's cost depends on its length and on where its marks sit. Measured on H100 SXM, CUDA 12.8 (NGC PyTorch
25.01), driver 580: example 1's map pass, stamped vs unstamped step, 30 steps each, CUPTI kernel intervals, medians
(`own` = the kernel's time after its producer finished). Registers and CTAs per SM: the loaded modules (example 1) or
`ctamap check-kernel --build` (ptxas, the templates at their full level).

| kernel | pattern | level | unstamped µs | delta µs | delta % | regs | CTAs/SM |
|---|---|---|---|---|---|---|---|
| `scale_kernel` (example 1) | element-wise, grid-stride, 264 CTAs | 0 (CUPTI only) | 36.27 | +0.19 | +0.5 (noise between passes) | - | - |
| `pc_kernel` (example 1) | warp-specialized: 1 loader + 4 compute warps, 264 CTAs, 8 tiles | 3 (roles, FIRST + ACC in the tile loop) | 29.41 own | +1.51 | +5.1 | 80 -> 88 | 4 -> 4 |
| `reduce_kernel` (example 1) | reduction, 132 CTAs x 8 warps | 1 (+ `MAIN`) | 1.76 own | +0.70 | +40 | 26 -> 32 | 8 -> 8 |
| example 1 step | the three above | as above | 67.63 | +2.13 | +3.2 | | |
| `ws_gemm` (template) | warp-specialized GEMM skeleton, 9 recorded warps | 3 | not timed | | | 32 -> 32 | 7 -> 7 |
| `splitk_gemm` (template) | split-K partials + ticket | 3 | not timed | | | 31 -> 32 | 16 -> 16 |
| `pdl_consumer` (template) | PDL consumer with prologue | 3 | not timed | | | 16 -> 24 | 8 -> 8 |
| `allreduce_oneshot` (template) | one-shot all-reduce, 8 peers | 3 | not timed | | | 26 -> 32 | 16 -> 16 |
| `exchange_kernel` (example 2) | send / receive with flags | 3 | not timed | | | 16 -> 24 | 16 -> 16 |

The fixed Level 1 cost (about 0.5-0.7 µs per stamped launch) dominates short kernels (`reduce_kernel`: +40 % of
1.8 µs) and fades on long ones (`pc_kernel`: +5 % of 29 µs, Level 3 included). `tests/gpu/overhead_kernels.py OUT`
times every kernel above alone at Level 1 and at its full level (the cross-GPU ones in loopback on one GPU), the CuTe
DSL kernels when `nvidia-cutlass-dsl` is installed, and the cost of CUPTI tracing and PM sampling on example 1's step;
the rows marked "not timed" are what it adds.

## On a real engine

An earlier version of the engine ctamap was extracted from, serving DeepSeek-V4.1-Flash on 8 x H100: one speculative
decode step, about 770 kernel launches of 14 kernel kinds, 6.037 ms unstamped (measured 2026-12-18).

| What is on | Step |
|---|---|
| CUPTI kernel tracing only (Level 0 for every kernel) | +0.5 % |
| every kernel stamped | +11.1 % (+12.8 % with CUPTI) |
| PM sampling (counter strips) | about 0 |
| selective stamping: the kernels under study stamped, the rest at their normal build | about +7 %; the unstamped kernels stay within +-2 % |

Per kernel with every kernel stamped: the large GEMM / MoE kernels move +6 % to +22 % (MoE w13 +16 %, MoE w2 +16 %,
attention projections +14 %, +19 %, +22 % and +6 %, all-reduce +12 %); small kernels move +37 % to +66 % (top-k
+37 %, combine +66 %), the fixed per-launch cost above. This is why a map's `perturbation` block is read before its
segments, and why only the kernels under study are stamped.

## What the numbers decided

- **Register-held records, one store per warp at the end** (kept): the same marks stored at once cost 2-3 points more
  (L3 vs L3 direct).
- **`%globaltimer` at start, waited and end** (kept): reading it only at start saved nothing measurable, and the end
  then has to come from `%clock64` through a fitted clock rate (less exact). Not offered as an option.
- **Level 1 costs a roughly fixed ~0.5-0.7 µs per stamped kernel** here (more warps recorded or fewer timer reads did
  not change it). On a 1.6 µs kernel that is 30 %; on a 30 µs kernel 2.5 %. Hence selective stamping: stamp the kernels
  you study, leave the rest at Level 0 (CUPTI only).
- **Marks inside a short inner loop are the expensive part** (+15 % at iters 20, of which ACC marks are ~12 points).
  Running them only on every 4th pass did not help: the cost comes from the marks' presence in the loop body (they
  constrain how the compiler schedules the loop), not from how often they run. Guidance: put loop marks at the
  granularity of a pipeline stage or around the whole loop, not inside the innermost loop; use Level 3 on the kernel
  under study only, and read its perturbation line.
- **No barrier, no fence, no atomic** was never in question; none of the variants adds one.

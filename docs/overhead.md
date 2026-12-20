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

Every CUDA C++ kernel the repository ships, launched alone (no producer before it), normal build vs Level 1
(`-DCTAMAP_LEVEL=1`: start / waited / main / end) vs its full level as written. H100 SXM, CUDA 12.8 (NVRTC, NGC PyTorch
25.01), driver 580; variants interleaved in 8 rounds of 30 launches; CUPTI kernel durations, medians; registers and
CTAs per SM from the driver. Cross-GPU kernels ran in loopback on one GPU (every peer is the same GPU, the other
ranks' flags already set), so their numbers are the kernel's own cost without a real wait. Reproduce:
`python tests/gpu/overhead_kernels.py OUT` (or `bash tests/gpu/run_gpu.sh OUT kernels`).

| kernel | pattern | level | unstamped µs | delta µs | delta % | regs | CTAs/SM |
|---|---|---|---|---|---|---|---|
| `scale_kernel` (example 1) | element-wise, grid-stride, 264 CTAs | 0 (CUPTI only) | 40.59 | 0 | 0 | 28 | 8 |
| `pc_kernel` (example 1) | warp-specialized: 1 loader + 4 compute warps, 264 CTAs, 8 tiles | 1 | 28.93 | +0.45 | +1.6 | 80 -> 84 | 4 -> 4 |
| `pc_kernel` (example 1) | same | 3 (roles, FIRST + ACC in the tile loop) | 28.93 | +1.31 | +4.5 | 80 -> 88 | 4 -> 4 |
| `reduce_kernel` (example 1) | reduction, 132 CTAs x 8 warps, independent prologue | 1 (its full level, + `MAIN`) | 6.34 | +0.35 | +5.6 | 26 -> 32 | 8 -> 8 |
| `pdl_consumer` (template) | PDL consumer: prologue, `griddepcontrol.wait`, grid-stride consume | 1 | 11.97 | +0.45 | +3.7 | 16 -> 24 | 8 -> 8 |
| `pdl_consumer` (template) | same | 3 (+ a prologue phase) | 11.97 | +0.45 | +3.7 | 16 -> 24 | 8 -> 8 |
| `splitk_gemm` (template) | split-K partials + ticket, the last CTA reduces, 528 CTAs | 1 | 7.87 | +0.35 | +4.5 | 31 -> 32 | 16 -> 16 |
| `splitk_gemm` (template) | same | 3 (3 phases) | 7.87 | +0.38 | +4.9 | 31 -> 32 | 16 -> 16 |
| `ws_gemm` (template) | warp-specialized GEMM skeleton: producer warp + 2 consumer warpgroups, 32 K tiles | 1 | 30.56 | +1.28 | +4.2 | 32 -> 32 | 4 -> 4 |
| `ws_gemm` (template) | same | 3 (roles, ACC + FIRST in the K loop) | 30.56 | +10.98 | +35.9 | 32 -> 32 | 4 -> 4 |
| `allreduce_oneshot` (template) | one-shot all-reduce, 8 peers (loopback) | 1 | 37.22 | +0.51 | +1.4 | 26 -> 32 | 16 -> 16 |
| `allreduce_oneshot` (template) | same | 3 (sent, arrive per peer, summed) | 37.22 | +0.42 | +1.1 | 26 -> 32 | 16 -> 16 |
| `exchange_kernel` (example 2) | send / receive with flags, compute between (loopback) | 1 | 23.10 | +0.38 | +1.7 | 16 -> 24 | 16 -> 16 |
| `exchange_kernel` (example 2) | same | 3 (role, 5 phases) | 23.10 | +0.61 | +2.6 | 16 -> 24 | 16 -> 16 |

CuTe DSL (`ctamap.cute`, nvidia-cutlass-dsl 4.9.0, same GPU and method; registers and occupancy not read from CuTe
modules). CuTe marks store at once (lane 0 of each recorded warp), so the cost grows with the number of marks and CTAs.
The templates are as written: their bodies are elided, so the delta is the absolute cost of their marks on a launch of
132 CTAs (one wave), not a share of real work.

| kernel | pattern | level | unstamped µs | delta µs | delta % |
|---|---|---|---|---|---|
| element-wise (`tests/gpu/overhead_kernels.py`) | 8448 CTAs x 4 warps (64 waves), a few FMAs per element | 1 | 6.18 | +0.99 | +16.1 |
| element-wise | same | 3 (role, 2 phases) | 6.18 | +2.94 | +47.7 |
| `pdl_consumer` (CuTe template) | marks only (1 phase) | 3 | 0.86 | +0.42 | - |
| `splitk_reduce` (CuTe template) | marks only (3 phases) | 3 | 0.86 | +0.45 | - |
| `ws_gemm` (CuTe template) | marks only (roles, 3 phases, 9 warps) | 3 | 0.86 | +0.67 | - |
| `allreduce_oneshot` (CuTe template) | marks only (sent, 8 arrive, summed) | 3 | 0.86 | +0.70 | - |

On CuTe the per-mark store makes short, many-wave kernels the worst case (+48 % for a 6 µs kernel of 64 waves at full
level); on a one-wave launch the marks cost 0.4-0.7 µs, comparable to Level 1 in CUDA C++. Stamp CuTe kernels at
Level 1 unless the phases are what you study, and keep marks out of loops (`phase_if`).

Tools on example 1's unstamped step (69.9 µs, CUDA events, 5 x 20 steps each): CUPTI kernel tracing (Level 0 for
every kernel) +0.2 %; PM sampling at 2 µs on top of it +0.4 %. Both are within the run-to-run spread here.

Reading the table:

- **Level 1 costs about 0.35-0.5 µs per launch** (1.3 µs for `ws_gemm`'s 9 recorded warps), whatever the kernel does:
  +1-2 % on 23-37 µs kernels, +4-6 % on 6-12 µs kernels. Occupancy never changed; registers grew by 0-8.
- **Level 3 costs little more where the marks sit outside short loops** (`pdl_consumer`, `splitk_gemm`,
  `allreduce_oneshot`, `exchange_kernel`: within 0.25 µs of Level 1).
- **ACC and FIRST marks inside a short loop are the expensive case**: `ws_gemm`'s skeleton stages copy and sum 4 KB, so
  the marks around each stage weigh much more than in a real GEMM, whose stages are much longer (+36 % here). The same
  effect is measured on `pc_kernel` above (ACC marks in a short tile loop). Put loop marks at pipeline-stage
  granularity on real stages, or use FIRST / LAST instead of ACC, and read the map's perturbation line.
- The CTAs per SM above come from the driver. `ctamap check-kernel --build` estimates occupancy from the ptxas report
  for both builds and compares the two; its estimate can differ from the driver's (`ws_gemm`: 7 estimated, 4 from the
  driver), but the same estimate is used on both sides of the comparison.

In a step, the map's own `perturbation` block measures the same thing for the kernels you stamped: example 1's map
pass (CUDA 12.8) moved `pc_kernel` +5.1 % after its producer (Level 3), `reduce_kernel` +0.7 µs (Level 1), and the step
+3.2 % (67.6 -> 69.8 µs).

## On a real engine

An earlier version of the engine ctamap was extracted from, serving a large MoE model on 8 x H100: one speculative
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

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
| L3 without the ACC marks | FIRST in the loop, epilogue after it | 64 | +4.7 % | +3.4 % | +2.3 % | +1.9 % |
| L3, ACC on every 4th tile only | `CTAMAP_ACC_*_IF((t & 3) == 0)`, `CTAMAP_PHASE_IF(t == 0)` | 60 | +6.8 % | +15.7 % | +3.5 % | +6.6 % |
| L3, direct stores | every mark also stored to global memory at once (the older design) | 61 | +8.8 % | +18.4 % | +4.2 % | +7.5 % |

`reduce_kernel` (1.60 µs after its producer, 132 CTAs of 8 warps) at Level 1 (+ `MAIN`): +0.51 µs with 2 recorded
warps, +0.48 µs with the timer read at start only, +0.51 µs with 1 recorded warp; registers 26 -> 32, occupancy
unchanged. Occupancy and shared memory were unchanged in every variant (`ctamap check-kernel --build`).

Tools: CUPTI activity tracing changed the unstamped step by +0.0 to +0.3 % (CUDA events, 5 x 200 steps). PM sampling
runs in its own unstamped pass (see collecting.md) and is not stacked on the stamps.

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

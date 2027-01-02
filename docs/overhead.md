# Measured overhead

## The default form (one writer per block, all phases)

H100 SXM 80GB, driver 580, 2027-01-02. Every form ran once per round in a new order, 24 rounds; median change against the normal
build of the same round, and the middle half of the rounds. Same results in every form.

**Kernels of an inference engine** (job `3b6e60c9`, ctamap `33fb289`). Both products are wgmma pipelines with a wait for memory marked in
their loop (`CTAMAP_ACC_*(wait_full)`).

| | normal | `CTAMAP_LEVEL=1` | default | default, every loop mark with the ordered timer (`CTAMAP_LOOPS=1`, the default before) |
|---|---|---|---|---|
| matrix product, 64 rows | 15.3 µs | +3.6 % (3.3 to 3.9) | +9.5 % (9.3 to 9.7) | +54.0 % (53.6 to 54.3) |
| matrix product, 2048 rows | 106.4 µs | +1.0 % (0.7 to 1.4) | +5.5 % (4.8 to 6.0) | +65.1 % (63.3 to 66.3) |
| decode step of a 4B model, 36 layers, 64 rows | 8312 µs | +1.5 % (1.3 to 1.8) | +2.1 % (1.8 to 2.5) | +17.5 % (17.3 to 17.8) |

**Steps of gpt-oss-20b** (job `1ec04fe0`, ctamap `1a9cc28`), 24 layers, experts in MXFP4, random weights, one CUDA graph, same results in every form:

| | normal | `CTAMAP_LEVEL=1` | default | phase ends only | default, ordered timer in loops |
|---|---|---|---|---|---|
| decode, 64 rows, 308 launches, 231 marked | 7323 µs | +2.0 % (1.9 to 2.2) | +5.9 % (5.8 to 6.0) | +6.2 % (6.1 to 6.3) | +16.6 % (16.4 to 16.7) |
| prompts, 2048 tokens, 358 launches, 232 marked | 31861 µs | +0.3 % (-0.3 to 1.2) | +1.7 % (0.1 to 2.9) | +1.2 % (0.2 to 2.8) | +6.0 % (4.9 to 6.4) |

The decode step is over the limit of 5 % with all marks on: it has many short launches. Take its times from Level 1.

**The collector itself**, without any marks: a server of stock vLLM 0.36.0 with and without the native collector attached, decode steps at the same fill of the
KV cache, by the engine's log (job `57f48d44`, one server each): Qwen3-4B with 64 rows +0.9 %, gpt-oss-20b with 64 rows +1.0 %, gpt-oss-20b with 4 rows +9 % (0.4 ms on a step
of 4 ms). Two starts of a server were not compared, so the small differences may be chance. Over the fills of the cache
the three cases go from +0.5 to +1.6 %, from -1.4 to +2.6 % and from +2 to +12 %.

The ordered timer loads a word from memory before it reads the clock. In a loop that runs in step with its loads this stalls every pass.
A wait needs no such order: it ends when a polled value has come. So marks of waits (`wait_*`) in loops read the plain timer. A delay
of 20 µs, put into ten waits of a loop, was found as 20.1 to 20.3 µs (24 of 24, `bench/diagnosis/marks.py`).

The two timers do not give the same sum. `wait_full` of both products, mean over the blocks, median of 8 runs of each form in turns, in brackets the
lowest and highest run (job `752e0970`, ctamap `3463f84`):

| | passes | plain timer | ordered timer |
|---|---|---|---|
| matrix product, 64 rows | 20 | 3.5 µs (3.3 to 3.6) | 5.3 µs (5.3 to 5.4) |
| matrix product, 2048 rows | 120 or 160 | 7.2 µs (7.1 to 7.2) | 33.8 µs (33.6 to 34.1) |

So maps made before this change, or with `CTAMAP_LOOPS=1`, show more waiting in such a loop than the plain timer: 1.5 and 4.7 times here.
The ordered marks also make the kernel itself slower, so the share of waiting goes from 21 to 23 % (64 rows) and from 6.5 to 20 % (2048 rows). The likely reason
is that the ordered mark's own memory read falls inside the sum. What the wait takes without any mark was not measured on these products.

**Kernels of `bench/diagnosis/step.cu`** (job `c674804d`, ctamap `00f4b3f`), no marks in loops:

| | normal | `CTAMAP_LEVEL=1` | default | phase ends only |
|---|---|---|---|---|
| embed | 19.4 µs | +4.5 % | +8.5 % | +5.4 % |
| blend (waits for embed) | 34.9 µs | +9.0 % | +8.0 % | +6.8 % |
| scale (waits for blend) | 43.6 µs | +7.6 % | +6.6 % | +5.7 % |
| update | 19.2 µs | +4.6 % | +5.4 % | +3.2 % |
| project (wgmma) | 21.5 µs | +3.1 % | +5.6 % | +4.5 % |
| the step | 93.5 µs | +5.5 % | +6.0 % (5.1 to 6.5) | +4.9 % |

`stats` takes 3 µs and gains about 1 µs (+33 %, 23 to 58). All marks of a
kernel without loop marks together add 1 to 3 µs here, which is too much for kernels of a few µs.

## Ordered against ISSUE marks on two short kernels

H100, 2026-12-29, job `fe524987`, ctamap `794b868`. Two 512-thread DSV indexer kernels, each launched alone (12-27 µs, one
CTA per SM, 128 registers) on synthetic keys. 12 interleaved rounds of 20 launches, CUPTI medians, no PM sampling.
Build options: `CTAMAP_LOCAL_HEADER=1 CTAMAP_EARLY=0 CTAMAP_WARPS=16`, `CTAMAP_ENTRY_CLOCK=1`, packed counted-loop marks;
`CTAMAP_ISSUE=1` for the ISSUE build.
Added kernel time at 4K / 153.6K context:

| marks | ratio-2 kernel | block-score kernel |
|---|---|---|
| all marks ordered | 19.3 / 15.9 % | 20.9 / 17.2 % |
| the three load-submission marks as `*_ISSUE`, the others ordered | 17.8 / 13.0 % | 11.9 / 9.9 % |
| `CTAMAP_LEVEL=1` | 6.4 / 2.2 % | 6.1 / 1.9 % |
| `CTAMAP_LEVEL=1`, CTA mode (`CTAMAP_WARPS=1 CTAMAP_GUARD=1`) | 1.4 / 0.4 % | 3.0 / 1.5 % |

Two controls ran in the same rounds. The header before ISSUE marks (`c605992`) compiles the ordered source to the same
machine code and measured within 0.3 points of it. ISSUE marks without a label or a magic of their own have the same
instruction count and measured within 0.3 points. Two earlier runs of the comparison (jobs `1bb16604`, `7cd9187e`)
differed from this one by up to 0.8 points per cell. Every build gave the same output.

ISSUE marks also change the phase shares: over all recorded warps, 2.8 to 4.2 % of the time sits in another phase than
with ordered marks (two halves of the ordered captures differ by 0.3 to 0.6 %). The share of `load_prefetch`, which ends
in an ISSUE mark, grew in all four cases, for example from 13.3 to 14.3 % on the ratio-2 kernel at 153.6K, where the
phase after it went from 37.4 to 34.0 %. Two effects are mixed here: the boundary moved to the submission, and the
kernel runs with less overhead. The capture cannot separate them. So quote shares together with the build they came
from, and never mix the two builds in one comparison.

For kernels this short, take times from the unstamped build or a Level 1 CTA-mode capture, and phase shares from a
second capture with all marks ordered. `ctamap pair` does this (docs/collecting.md). CTA mode records warp 0 only. Join the two per kernel, not per CTA: in three of
the four cases, two launches named the same last CTA at most 19 % of the time, even with the same build.

### What `ctamap pair` reports

H100, 2027-01-02, job `112a7783`, ctamap `199b75d`, 4 rounds of three captures. Change of the kernel's own time against
the normal build, median (range over the rounds):

| kernel | normal µs | light marks | ordered marks |
|---|---|---|---|
| ratio-2, 4K | 12.38 | +0.9 % (+0.8..+1.0) | +18.4 % (+18.1..+18.4) |
| ratio-2, 153.6K | 18.11 | -1.0 % (-1.2..-0.7) | +16.3 % (+15.7..+17.0) |
| block scores, 4K | 13.47 | +3.1 % (+2.8..+3.6) | +21.1 % (+20.9..+21.6) |
| block scores, 153.6K | 26.78 | +2.1 % (+1.7..+2.5) | +17.7 % (+17.6..+17.8) |
| GEMM 1 of a 5-kernel CUDA graph, 2 marks outside the K loop | 33.24 | +8.4 % (+8.1..+8.8) | +9.8 % (+9.5..+10.0) |
| GEMM 2 of that graph, same marks | 16.24 | +2.5 % (+2.2..+3.0) | +2.9 % (+2.6..+3.2) |
| GEMM 1, three ACC phases in every pass of the K loop | 33.25 | +8.4 % (+8.3..+8.5) | +92.3 % (+92.2..+92.5) |
| GEMM 2, same marks | 16.26 | +2.3 % (+2.0..+2.4) | +256.0 % (+255.9..+256.4) |

The range covers one job only. An earlier job (`1e235701`, ctamap `4b55a21`) gave values up to 1.9 points away, and 4
points for the +256 %.

The graph step is a norm, a GEMM, SiLU, a GEMM and a norm with programmatic edges. With ACC in the loop its output was the
same in all 12 runs; the output of the build with two marks was not compared. As a whole it slowed by 0.9 % with light
marks, 1.9 % with the two ordered marks and 109 % with ACC in the loop. The unmarked norm before GEMM 1 got 2.6 µs shorter
(-44 %) with light marks, about what GEMM 1 gained: part of GEMM 1's +8.4 % is time that moved between the two.

### One mark per build

Same kernels, 2027-01-02, job `673c772b`, 16 interleaved rounds of 20. The cost comes from the marks being in the loop's
code, not from how often they run, so one could build the kernel once per mark and join the boundaries. Added kernel
time at 4K / 153.6K:

| marks in the build | ratio-2 kernel | block-score kernel |
|---|---|---|
| all | 19.1 / 16.7 % | 21.3 / 18.0 % |
| one mark of the loop (five builds: least to most) | 11.3-13.4 / 7.5-9.9 % | 10.9-13.7 / 6.5-11.0 % |
| no named mark (Level 1) | 6.1 / 3.1 % | 5.1 / 3.7 % |

One mark alone costs 36 to 70 % of what all of them cost, and no such build gets below 5 %. It would also take one capture per
mark, with the boundaries of a warp coming from different launches. Not added.

### Marking fewer passes, warps or CTAs

These numbers come from an earlier job (`a12d60ac`, 2026-12-29, same kernels and method) and an experimental header that
was not merged (`44ad1f5`: ISSUE marks plus two further shortcuts). The sampling was an edit in the benchmark; **ctamap
has no option for it.** Against full marks with that same header, marking every 2nd, 4th or 8th loop pass saved at most
1.2 points. Marking one warp in four cost 1 to 10 points more, and one CTA in eight from 1.5 points less to 4 more.

### Ordered marks before and after this change

`tests/gpu/overhead.py` ran in the same job on `c605992` and `794b868`, in the order before, after, after, before (200 and
20 loop iterations, 19 builds each). Step overhead of a build changed by at most 0.3 points, and the instrumented
kernel's own time by at most 0.4; repeats of the same commit differ by up to 0.4 and 0.5. Level 3 marks cost 7.3 % of the
step before and 7.1 % after at 200 iterations, and 5.8 % before and 5.7 % after at 20. All 40 ordered and unmarked
kernel builds of the examples and CUDA templates have the same machine code with both headers.

## Ordered timer and shared boundaries

H100, 2026-12-22 (`j-6367feec1c23`, `445f3a1`). With Tensor/HBM sampling at 2 µs, CTA-scoped global
header reads reduced synthetic step overhead from 10.00% to 7.39% (20 iterations) and 8.44% to
5.15% (200) vs activity only. Each won 5/5 pairs. Both kept 33,792 bytes of static shared memory
and four CTAs per SM. The former 1 KiB shared scratch option has been removed.

H100, 2026-12-22 (`j-8b8a5ecb6a8e`, `shared_boundary` in the [raw timing evidence](measurements/h100-20261222.json)).
For coincident FIRST and ACC boundaries, one ordered read instead of two reduced synthetic step overhead
with FMA/HBM sampling from 9.50% to 8.82% (20 iterations) and 7.99% to 7.21% (200). Compare within this
run only. All ten pairs improved, including one baseline outlier; medians use five rounds. Kernel-only increases
without PM went from 22.18% to 20.85% and 16.31% to 14.27%. All 1,320 warps kept eight accumulations,
the maximum FIRST reference gap was 320 ns, and outputs matched bitwise. Omitting accumulation entirely cost
2.26% and 4.27% with PM, but loses per-loop totals. A separate cacheable-load trial failed timing and was rejected.

H100, 2026-12-22 (job `j-bc7d6793fea8`, installed header `9df33dd`).

With full loop accumulation and FMA/HBM sampling, reading FIRST only in the owning lane until its first
timestamp reduced synthetic step overhead from 14.03% to 8.33% (20 compute iterations) and from 9.35% to
7.42% (200). Coarse phases plus sampling cost 6.77% and 3.90%, respectively. All percentages use the
same Level 0 activity baseline. In separate activity traces without PM, the instrumented kernel's own
duration still increased by 23.31% and 16.76%.

Each variant ran in five interleaved rounds of 20 steps. The updated header was faster in all ten paired
comparisons. It used 62 registers instead of 60, with four resident CTAs per SM and no spills. The test
checked eight accumulations per warp and equal output across 1,320 warps. This benchmark covers a synthetic
producer-consumer step. It does not cover DSV kernels (see the first section).

A late reference read exceeded 2 µs even with the original FIRST implementation. The test now reads the
reference immediately after the mark, before the store predicate and repeated call. The maximum gap over
three runs was 1.152 µs against the same 2 µs limit. See [evidence](measurements/h100-20261222.json)
under `first_timer_validation` for controls and failures. Historical tables below predate the ordered timer.

Stamps change what they measure; this page says by how much, for each level and for the design choices behind the
kernel-side code. Every map also carries its own measurement (`perturbation`), so these numbers are a guide, not a
correction.

v0.2 rewrote the end of every stamped warp; the first section compares v0.1 and v0.2 on the same GPU in one process.
The sections after it were measured with the v0.1 header and are kept for the design decisions they record.

## v0.1 -> v0.2

Setup: H100 SXM 80 GB, CUDA 12.8 (NVRTC, NGC PyTorch 25.01), driver 580. Both headers built from the same sources
and interleaved in 16 rounds (20 steps of example 1, or 30 launches of a kernel alone, per round and variant); CUPTI
medians, so values move in 32 ns steps, and repeated runs moved single values by up to 0.1-0.2 µs. Example 1's kernels
in its step (own time = end minus the producer's end); templates launched alone. Reproduce:
`bash tests/gpu/run_gpu.sh OUT beforeafter` (`tests/gpu/overhead_before_after.py OUT v0.1.0`).

### Where Level 1's cost was

Not in the timers: `%globaltimer` and `%clock64` are both fixed-latency `CS2R` reads on sm_90 (23 cycles in a
dependent chain; `%smid`, `%clock` and `%globaltimer_lo` are `S2R` reads, 53 cycles), and replacing every timer read by
`%clock64` changed nothing. It was the end of every warp: v0.1 gathered a 16-word CTA header in the header warp with
a shuffle and a lane-divergent `if`/`else` chain (with `%smid` and 64-bit CTA-id arithmetic inside it), stored it
with a second store, and stored the warp record under a lane-dependent branch. Ablations of the v0.1 header, Level 1,
added time per launch:

| v0.1 header with | element-wise 1.3 µs | `pc_kernel` own (iters 200) | `reduce_kernel` own |
|---|---|---|---|
| everything (v0.1) | +0.35 µs | +0.51 µs | +0.51 µs |
| `%clock64` instead of every `%globaltimer` | +0.34 | +0.51 | +0.51 |
| no CTA header | +0.10 | +0.03 | +0.35 |
| no stores (values kept, stores never taken) | +0.13 | +0.29 | +0.32 |
| the stamp parameter only, no marks | 0.00 | 0.00 | 0.00 |

SASS instructions of the Level 1 build (normal -> v0.1 -> v0.2): element-wise 32 -> 152 -> 88, `pdl_consumer`
48 -> 176 -> 112, `reduce_kernel` 304 -> 480 -> 400, `pc_kernel` 680 -> 816 -> 736, `ws_gemm` 224 -> 368 -> 280.

### What v0.2 changed

- No CTA header. Lane 0's word carries a magic, the CTA id mod 2^16 and `%smid`; the host takes the CTA's start,
  released, main and end from its warps (and still reads v0.1 records).
- Every lane stores its own word: one 256-byte store per warp, no shuffle, no branch.
- The record address and the identity word are computed at `CTAMAP_START()` (`CTAMAP_EARLY=1`), in 32-bit arithmetic,
  so a warp's end is two timer reads, two selects and the store.
- Every keep is a compare and one PTX `selp`: the compiler had turned a chain of C++ conditionals into a lane-divergent
  branch at the warp's end.
- ACC keeps no extra register (begin subtracts the clock from the lane's word, end adds it back plus one count).

### Before / after (level = the marks compiled in; a kernel's full level is as written)

| kernel | level | unstamped µs | v0.1: delta µs (%) | v0.2: delta µs (%) | v0.1 / v0.2 | regs normal -> v0.1 / v0.2 | CTAs/SM |
|---|---|---|---|---|---|---|---|
| `reduce_kernel` own (ex. 1, PDL consumer) | 1 | 1.76 | +0.512 (+29.1 %) | +0.064 (+3.6 %) | 8.0x | 26 -> 32 / 32 | 8 -> 8 / 8 |
| element-wise, 264 CTAs x 8 warps | 1 | 1.34 | +0.352 (+26.2 %) | +0.192 (+14.3 %) | 1.8x | 14 -> 24 / 20 | 8 -> 8 / 8 |
| `pc_kernel` own, iters 20 (ex. 1) | 1 | 21.18 | +0.577 (+2.7 %) | +0.160 (+0.8 %) | 3.6x | 80 -> 84 / 84 | 4 -> 4 / 4 |
| `pc_kernel` own, iters 20 | 2 | 21.18 | +0.736 (+3.5 %) | +0.224 (+1.1 %) | 3.3x | 80 -> 84 / 84 | 4 -> 4 / 4 |
| `pc_kernel` own, iters 20 | 3 | 21.18 | +1.024 (+4.8 %) | +0.512 (+2.4 %) | 2.0x | 80 -> 88 / 86 | 4 -> 4 / 4 |
| `pc_kernel` own, iters 200 | 1 | 29.66 | +0.512 (+1.7 %) | +0.192 (+0.7 %) | 2.7x | 80 -> 84 / 84 | 4 -> 4 / 4 |
| `pc_kernel` own, iters 200 | 2 | 29.66 | +1.057 (+3.6 %) | +0.864 (+2.9 %) | 1.2x | 80 -> 84 / 84 | 4 -> 4 / 4 |
| `pc_kernel` own, iters 200 | 3 | 29.66 | +1.377 (+4.6 %) | +1.024 (+3.5 %) | 1.3x | 80 -> 88 / 86 | 4 -> 4 / 4 |
| `pdl_consumer` (template) | 1 | 12.13 | +0.288 (+2.4 %) | +0.113 (+0.9 %) | 2.6x | 16 -> 24 / 20 | 8 -> 8 / 8 |
| `pdl_consumer` (template) | 3 | 12.13 | +0.288 (+2.4 %) | +0.128 (+1.1 %) | 2.2x | 16 -> 24 / 20 | 8 -> 8 / 8 |
| `splitk_gemm` (template) | 1 | 8.00 | +0.288 (+3.6 %) | +0.096 (+1.2 %) | 3.0x | 31 -> 32 / 32 | 16 -> 16 / 16 |
| `splitk_gemm` (template) | 3 | 8.00 | +0.352 (+4.4 %) | +0.192 (+2.4 %) | 1.8x | 31 -> 32 / 32 | 16 -> 16 / 16 |
| `ws_gemm` (template) | 1 | 30.91 | +1.280 (+4.1 %) | +1.088 (+3.5 %) | 1.2x | 32 -> 32 / 32 | 4 -> 4 / 4 |
| `ws_gemm` (template) | 3 | 30.91 | +11.136 (+36.0 %) | +6.880 (+22.3 %) | 1.6x | 32 -> 32 / 32 | 4 -> 4 / 4 |
| example 1 step, `pc_kernel` stamped, iters 20 | 1 | 59.94 | +1.232 (+2.1 %) | +0.608 (+1.0 %) | 2.0x | | |
| example 1 step, `pc_kernel` stamped, iters 20 | 3 | 59.94 | +1.569 (+2.6 %) | +1.088 (+1.8 %) | 1.4x | | |
| example 1 step, `pc_kernel` stamped, iters 200 | 3 | 68.38 | +1.824 (+2.7 %) | +1.568 (+2.3 %) | 1.2x | | |

`pc_kernel` Level 1, iters 200, measured +0.00 µs in two earlier runs of nearly the same v0.2 code: at this size the
values are within the run-to-run spread. A second run of the released tree moved no value by more than 0.1 µs; the
largest moves were `splitk_gemm` (v0.1 +0.38, v0.2 +0.19 µs at Level 1, both up by the same amount) and `pc_kernel`
iters 20 v0.1 Level 1 (+0.67 µs). `allreduce_oneshot` is left out: in loopback on one GPU its 38 µs is
dominated by `__threadfence_system()` and moved by up to 14 µs between builds in both directions, independent of the
stamps. Every record of every variant parsed (all CTAs, start <= released <= end, roles, named phases, ACC counts 8
and 32 as expected), example 1's map and the front-end smoke test pass, and `check-kernel --build --sass` reports the
off build identical to the stripped source and unchanged occupancy for every template and example.

CuTe DSL (`ctamap.cute`; marks still store at once, now without the thread-0 header stores):

| kernel | level | unstamped µs | v0.1 | v0.2 |
|---|---|---|---|---|
| element-wise, 8448 CTAs x 4 warps | 1 | 6.18 | +0.99 (+16.1 %) | +0.86 (+14.0 %) |
| element-wise | 3 | 6.18 | +2.98 (+48.2 %) | +2.75 (+44.6 %) |
| `pdl_consumer` template (marks only) | 3 | 0.86 | +0.42 | +0.32 |
| `splitk_reduce` template (marks only) | 3 | 0.86 | +0.48 | +0.35 |
| `ws_gemm` template (marks only) | 3 | 0.86 | +0.67 | +0.77 |
| `allreduce_oneshot` template (marks only) | 3 | 0.86 | +0.70 | +0.61 |

### Lower-cost modes (Level 1, added µs per launch)

| kernel | v0.1 | v0.2 default | `CTAMAP_EARLY=0` | CTA mode (`CTAMAP_WARPS=1 CTAMAP_GUARD=1`) |
|---|---|---|---|---|
| `reduce_kernel` own (PDL consumer) | +0.51 | +0.06 | +0.29 | +0.16 |
| element-wise 1.3 µs, 8 warps per CTA | +0.35 | +0.19 | +0.10 | +0.06 |
| `pdl_consumer` | +0.29 | +0.11 | +0.22 | +0.13 |
| `splitk_gemm` | +0.29 | +0.10 | +0.06 | +0.10 |
| `pc_kernel` own, iters 20 | +0.58 | +0.16 | +0.13 | +0.13 |
| `ws_gemm` | +1.28 | +1.09 | +0.99 | +1.02 |

What each gives up: `CTAMAP_EARLY=0` nothing (the record is the same; it moves work from the warp's start to its end,
so it helps where the end is off the critical path and hurts PDL consumers). CTA mode records warp 0 only: no warp
lanes (Levels 2-3 have nothing to show), and the CTA's start / released / end are warp 0's, so a CTA whose other warps
finish after warp 0 ends early on the map by that much.

### What did not work, and what remains

- Keeping the start timers raw (4 registers) and filing them at the end: worse everywhere (`ws_gemm` Level 1 +5 to
  +15 µs); the extra live registers cost more than the selects they save.
- Fewer timer reads: no effect (they are cheap `CS2R` reads).
- The 10x target (Level 1 <= ~0.06 µs per launch) is met only by `reduce_kernel` (default) and the short element-wise
  kernel (CTA mode). What remains at Level 1 is about 30 extra instructions per recorded warp, issued by every warp,
  so a short kernel with 4 warps per scheduler pays about 0.1-0.2 µs; and in a latency-bound loop the stamp's 4 live
  registers change how the compiler orders the loop's loads and stores (`ws_gemm`'s producer: +1.1 µs on 31 µs with
  only start / waited / end marks). Level 3 marks inside a short loop (ACC per K tile) remain the expensive case
  (`pc_kernel` iters 20 +2.4 %; `ws_gemm` +22 % in v0.2.0, +4 % since 0.2.1, next section): place them at
  pipeline-stage granularity, or sample them.

## Level 3 in a K loop (`ws_gemm`, 0.2.1)

Setup as above (H100 SXM, CUDA 12.8, driver 580); `ws_gemm` = 132 CTAs x (1 producer + 8 consumer warps), 32 K tiles,
2 stages; 12 interleaved rounds x 30 launches, CUPTI medians. Reproduce: `bash tests/gpu/run_gpu.sh OUT acc`
(`tests/gpu/acc_loop.py`).

**Where v0.2.0's +22 % came from.** Taking the marks apart one at a time: the consumers' ACC cost nothing measurable
(+0.2 µs over L1), FIRST nothing; all of it was the producer's ACC, and within it the begin's clock read (begin read
alone +6.3 µs, end read alone +0.5 µs over no ACC; an ACC with no clock read at all costs nothing). It is not the
reads themselves: running the ACC on every 4th or 8th tile only cost the same, and so did `%globaltimer` instead of
`%clock64`, a non-volatile read, the begin before the stage wait, or the sum in its own register. The SASS shows why:
v0.2.0's template copied each tile through registers (`ring[s][i] = src[i]`, every lane), and the compiler batched
those global loads (some issued before the stage wait); any mark in that loop, even one that never runs, changed the
batching and added memory round trips per tile. That is a property of the placeholder copy, not of a real pipeline,
whose copy (TMA or cp.async) is one asynchronous instruction per chunk issued after the stage is free.

**0.2.1**: the template copies with cp.async into the freed stage (what a TMA / cp.async producer does), and its two
ACC marks run on every 4th K tile (`CTAMAP_ACC_*_IF(name, (k & 3) == 0)`; the record's count says how many passes
the sum covers, so the per-tile mean is still exact for those passes).

| variant | µs | delta µs | delta % | regs |
|---|---|---|---|---|
| cp.async template, normal | 10.21 | | | 27 |
| L1 | 9.86 | -0.35 | -3.4 % | 26 |
| L3 as shipped (ACC every 4th tile) | 10.69 | +0.48 | +4.7 % | 30 |
| L3, ACC every 8th tile | 10.66 | +0.45 | +4.4 % | 30 |
| L3, ACC every tile | 11.33 | +1.12 | +11.0 % | 26 |
| L3, no ACC | 9.76 | -0.45 | -4.4 % | 26 |
| v0.2.0's register copy, normal | 30.69 | | | 32 |
| its L1 | 31.74 | +1.06 | +3.4 % | 32 |
| its L3, ACC every tile (v0.2.0 as shipped) | 37.41 | +6.72 | +21.9 % | 32 |
| its L3, ACC every 4th tile | 37.54 | +6.85 | +22.3 % | 32 |
| its L3, no ACC | 31.97 | +1.28 | +4.2 % | 32 |

The per-kernel run (`tests/gpu/overhead_kernels.py`, 8 rounds x 30) gave `ws_gemm` L1 -0.38 µs (-3.8 %) and L3
+0.42 µs (+4.1 %) on the cp.async template. A negative delta is a real, repeatable schedule change (the stamped build
orders the loop differently), not a saving to count on. Guidance: in a loop whose stages are under a microsecond,
sample ACC marks (every 4th pass costs about as little as every 8th); if the stamped and unstamped builds of a
loop differ by more than the map's perturbation line allows, compare their SASS first (`ctamap check-kernel --sass`).

## Per level and design (pc_kernel, v0.1 header)

Setup: H100 SXM 80 GB, CUDA 13.0 (NVRTC, `sm_90`), driver 580; example 1's step (`scale_kernel` -> `pc_kernel` ->
`reduce_kernel`, PDL between them); `pc_kernel` = 264 CTAs of 1 loader + 4 compute warps, 8 tiles each, stamped with
`CTAMAP_WARPS=5`. Variants interleaved in 10 rounds of 20 steps (200 steps each); CUPTI kernel intervals; medians.
`pc own` = pc's end minus scale's end (its time after the producer finished). Reproduce:
`bash tests/gpu/run_gpu.sh OUT overhead` (writes `overhead_iters{200,20}.json`).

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

## Per kernel (v0.1 header)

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

## On a real engine (v0.1 header)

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
- **v0.1: Level 1 costs a roughly fixed ~0.5-0.7 µs per stamped kernel** here (more warps recorded or fewer timer reads did
  not change it). On a 1.6 µs kernel that is 30 %; on a 30 µs kernel 2.5 %. Hence selective stamping: stamp the kernels
  you study, leave the rest at Level 0 (CUPTI only).
- **Marks inside a short inner loop are the expensive part** (+15 % at iters 20, of which ACC marks are ~12 points).
  Running them only on every 4th pass did not help: the cost comes from the marks' presence in the loop body (they
  constrain how the compiler schedules the loop), not from how often they run. Guidance: put loop marks at the
  granularity of a pipeline stage or around the whole loop, not inside the innermost loop; use Level 3 on the kernel
  under study only, and read its perturbation line.
- **v0.2: no CTA header, one store per warp with no shuffle or branch, address at the start** (kept, the default):
  2-8x less at Level 1, see the first section. `CTAMAP_EARLY=0` and CTA mode are options, not defaults: the first
  hurts PDL consumers, the second drops the warp lanes.
- **No barrier, no fence, no atomic** was never in question; none of the variants adds one.

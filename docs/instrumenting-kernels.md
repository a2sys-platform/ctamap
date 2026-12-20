# Instrumenting kernels

This is the instrumentation spec: what to add to a kernel, where, at which level, and what it costs. The same rules
hold for CUDA C++ (`include/ctamap/ctamap.cuh`), CuTe DSL (`ctamap.cute`) and, at Level 1 only, Triton
(`ctamap.triton`). `ctamap check-kernel` enforces them.

**The default build is untouched.** Without `-DCTAMAP=1` every macro expands to nothing and the kernel's parameter
list is unchanged. `ctamap check-kernel --sass` compiles the instrumented source with stamps off and the same source
with every mark deleted, and requires the machine code of every kernel to be byte-identical. So instrumentation is
added once and never removed.

**Stamps perturb the kernel.** A stamped build runs extra instructions, may use a few more registers, and stores its
records. The map explains where time goes; the unstamped measurement decides whether a change is kept. Every map
carries the measured perturbation (see [Overhead model](#overhead-model)).

## Levels

| Level | What you add | What the map can show | Cost |
|---|---|---|---|
| 0 | nothing (closed or library kernels: cuBLAS, NCCL, ...) | the kernel's start and end from CUPTI, one bar on the critical path, counter strips on the same axis | none in the kernel; CUPTI activity tracing |
| 1 | `CTAMAP_START`, `CTAMAP_WAITED`, `CTAMAP_END` (+ optional `CTAMAP_MAIN`) | per CTA: start, released, end; the walk splits every wait into *producer still working* vs *handoff* and finds SM-slot waits; no-compute bands | 3 `%globaltimer` + 3 `%clock64` reads per warp, one 256-byte store per recorded warp |
| 2 | + `CTAMAP_ROLE(name)` per warp | CTAs grouped into jobs (Figure 13 rows), thick compute lane vs thin loader lane | one select per warp |
| 3 | + 3-5 named coarse phases `CTAMAP_PHASE*`, loop modes | what each warp does inside the kernel (warp lanes), time per phase, summed time + count for phases inside loops | one `%clock64` read + compare + select per mark, no memory access |

Pick the lowest level that answers your question. Start with Level 1 on every kernel you own (it is what the walk
needs), add Level 2 to warp-specialized kernels, and Level 3 only to the kernel you are optimizing. The same source
can be built at a lower level: `-DCTAMAP_LEVEL=1` compiles out the Level 2-3 marks.

## How phases are named

**A phase is named by the mark that ends it.** Each mark records when the warp passed it; the phase called `X` is the
time from the previous mark the warp passed up to the mark `X`. So name a mark after the work that comes *before* it,
and put it right *after* that work:

```cpp
CTAMAP_WAITED();
for (...) { ...; CTAMAP_PHASE_FIRST(first_k); ...; }   // first_k  = waited .. the first K tile is ready (pipeline fill)
CTAMAP_PHASE(mainloop);                                 // mainloop = first_k .. here: the main loop
...epilogue: convert, store...
CTAMAP_PHASE(epilogue);                                 // epilogue = mainloop .. here
CTAMAP_END();                                           // end      = epilogue .. here (near 0)
```

A mark called `epilogue` placed right after the main loop would label the main loop "epilogue": the mistake this rule
avoids. The base marks follow the same rule: `waited` = start .. released, `main` = the previous mark .. `CTAMAP_MAIN`,
`end` = the last mark .. the end. Accumulated phases (`CTAMAP_ACC_*`) are the exception: they are the summed time
between their BEGIN and END marks, under their own name.

## The macros (CUDA C++)

```cpp
#include <ctamap/ctamap.cuh>

CTAMAP_PHASES(load, mma, first_k, mainloop, epilogue);   // file scope: named phases, at most 24 (keep 3-5 per kernel)
CTAMAP_ROLES(producer, consumer);              // file scope: warp roles

extern "C" __global__ void k(const float* a, float* c, int n CTAMAP_PARAM) {   // CTAMAP_PARAM ends the list
  CTAMAP_START();                  // Level 1: the first statement
  ...prologue that does not need the producer...
  asm volatile("griddepcontrol.wait;" ::: "memory");
  CTAMAP_WAITED();                 // Level 1: right after the dependency wait
  if (warp == 8) {
    CTAMAP_ROLE(producer);         // Level 2
    for (...) { CTAMAP_ACC_BEGIN(load); ...loads...; CTAMAP_ACC_END(load); }      // Level 3, loop mode ACC
  } else {
    CTAMAP_ROLE(consumer);
    for (...) { ...wait stage...; CTAMAP_PHASE_FIRST(first_k); CTAMAP_ACC_BEGIN(mma); ...; CTAMAP_ACC_END(mma); }
    CTAMAP_PHASE(mainloop);        // ends the main loop (a phase is named by the mark that ends it)
    ...epilogue: convert, store...
    CTAMAP_PHASE(epilogue);        // ends the epilogue
  }
  CTAMAP_END();                    // Level 1: every warp, on every path out of the kernel
}
```

| Macro | Meaning |
|---|---|
| `CTAMAP_PARAM` / `CTAMAP_ARG(p)` | adds / passes the stamp pointer (last argument); nothing in the normal build |
| `CTAMAP_FWD_PARAM` / `CTAMAP_FWD` | the same for a `__device__` helper that contains marks |
| `CTAMAP_START()` | first statement: warp start (`%clock64` and `%globaltimer`) |
| `CTAMAP_WAITED()` | right after the dependency wait (`griddepcontrol.wait`, `cudaGridDependencySynchronize`, a flag spin) |
| `CTAMAP_MAIN(dep)` | optional: after the main loads were consumed; `dep` is a float computed from them (the read cannot be hoisted above it) |
| `CTAMAP_ROLE(name)` | this warp's role; roles whose name contains `load`, `tma`, `producer`, `dma`, `copy` or `prefetch` form the thin loader lane |
| `CTAMAP_PHASE(name)` | the warp passed mark `name` (outside loops): phase `name` = previous mark .. here |
| `CTAMAP_PHASE_LAST(name)` | in a loop: keep the last pass |
| `CTAMAP_PHASE_FIRST(name)` | in a loop: keep the first pass |
| `CTAMAP_ACC_BEGIN(name)` / `CTAMAP_ACC_END(name)` | in a loop: sum the time between the two marks over all passes, and count the passes |
| `CTAMAP_PHASE_IF(name, cond)` | the mark runs only where the warp-uniform `cond` holds: FIRST once (`i == 0`), LAST once (`i == n - 1`), every Nth |
| `CTAMAP_ACC_BEGIN_IF(name, cond)` / `CTAMAP_ACC_END_IF(name, cond)` | ACC on sampled passes only (e.g. `(i & 3) == 0`); the count says how many were summed |
| `CTAMAP_PHASE_AFTER(name, dep)` | a phase whose read cannot be hoisted above the computation of `dep` |
| `CTAMAP_PHASE_AT(name0, i)` | phase `name0 + i` of consecutively declared names (`arrive0..arrive7`) for a runtime `i` |
| `CTAMAP_END()` | the warp's end; writes the warp's record (and the CTA header from warp `CTAMAP_HEADER_WARP`, default 0) |

Build flags of the stamped build: `-DCTAMAP=1 -DCTAMAP_WARPS=<recorded warps per CTA>` (warps beyond it record
nothing; the host `Slot(warps=...)` must match), optionally `-DCTAMAP_LEVEL=1|2|3`, `-DCTAMAP_HEADER_WARP=<w>` (the
warp that writes the CTA header; `CTAMAP_MAIN` is read from this warp). `-DCTAMAP_DIRECT=1` is a measurement knob
only (each mark also stored at once, the older design; see overhead.md).

One `CTAMAP_PHASES` / `CTAMAP_ROLES` list per translation unit: every kernel of the file numbers its phases by that
list, so the host `Slot` of each kernel gives the whole list, in the same order.

## Where to put the marks

- **Start**: the first statement, before any load.
- **Waited**: the statement right after the wait for the producer. For a PDL consumer that is
  `griddepcontrol.wait`; for a cross-GPU kernel the spin on the peer's flag (use a named phase per peer instead, see the
  all-reduce template); for a kernel launched normally (no early launch) you may omit it and start is used.
- **End**: the last statement, and right before every `return`: `{ CTAMAP_END(); return; }`. A warp that leaves
  without it records nothing (the CTA's end then comes from the other warps). Never inside a lane-divergent branch.
- **Marks are warp-collective.** Each lane keeps one word of the warp's record, so a mark must be executed by the whole
  warp: put it outside `if (lane == 0)` / `elect_one` blocks (right before or after them). `CTAMAP_END()` uses one warp
  shuffle and needs the warp converged.
- **Phases are coarse.** 3-5 per kernel, at the boundaries you would draw on a whiteboard: pipeline fill, main loop,
  epilogue, a handshake. Not one per inner-loop iteration; inside a loop state the loop mode (LAST, FIRST, ACC).
- **Cross-GPU kernels**: stamp `sent` right before the push and `arrive<src>` when the data from GPU `src` is seen, but
  only if the warp had to wait (the first poll failed): a receive stamped after the data was already there measures
  when the receiver came to look, not when the data arrived, and biases the clock fit.

## Templates

Copy-paste starting points, each passing `ctamap check-kernel`:

| Pattern | CUDA C++ | CuTe DSL |
|---|---|---|
| Warp-specialized GEMM: TMA / cp.async producer warp + MMA consumer warpgroups | `templates/cuda/ws_gemm.cu` | `templates/cute/ws_gemm.py` |
| Split-K with a cross-CTA reduction (ticket, last CTA reduces) | `templates/cuda/splitk_reduce.cu` | `templates/cute/splitk_reduce.py` |
| PDL consumer (prologue, `griddepcontrol.wait`, consume) | `templates/cuda/pdl_consumer.cu` | `templates/cute/pdl_consumer.py` |
| Cross-GPU send / receive (one-shot all-reduce over peer-mapped buffers) | `templates/cuda/allreduce_oneshot.cu` | `templates/cute/allreduce_oneshot.py` |

## CuTe DSL

```python
from ctamap.cute import Stamp

def build(stamp=None):          # None: the normal build (nothing is emitted); dict: the stamped build
    st = Stamp(stamp)           # {"warps": 9, "phases": ["first_k", "mainloop"], "roles": ["producer", "consumer"]}

    @cute.kernel
    def k(mA: cute.Tensor, gS: cute.Tensor):     # gS: the launch's int64 slice of the stamp buffer
        st.start(gS)
        cute.arch.griddepcontrol_wait()
        st.waited(gS)
        st.role(gS, "consumer")
        for i in cute.range(n):
            st.phase_if(gS, "first_k", i == 0)  # predicated: one store, not one per iteration
        st.phase(gS, "mainloop")                # ends the main loop: first_k .. here
        st.end(gS)
```

The record is the same as CUDA C++'s. CuTe DSL has no portable way to keep one register alive across the DSL's
control flow, so each mark stores at once (lane 0 of each recorded warp): keep marks out of hot loops or predicate them
with `phase_if` (FIRST: `i == 0`, LAST once: `i == n - 1`, every Nth: `i % N == 0`). ACC is CUDA C++ only.

## Triton (Level 1)

`ctamap.triton` writes the 16-word CTA record (start, waited, main, end per CTA; `Slot(fmt="cta1")`). See its
docstring for the `if STAMP:` pattern. Triton has no warp-level control, so Levels 2-3 are not available.

## Overhead model

How the stamped build is kept cheap (CUDA C++):

1. **Registers, not memory, while the kernel runs.** Each recorded warp keeps its whole 32-word record in one 64-bit
   register per thread: lane L holds word L. A mark reads `%clock64` in every lane and keeps it in the one lane that
   owns the slot (a compare and a select). No store, fence or atomic on the hot path.
2. **One coalesced store per warp at the end.** `CTAMAP_END()` writes the record with one 256-byte warp-wide store; the
   header warp adds one 128-byte store for the CTA header (gathered with one shuffle). No `__syncthreads()`: warps that
   exit early just call `CTAMAP_END()` first.
3. **`%globaltimer` only where it is needed** (start, waited, end of each warp): it is the only clock comparable across
   SMs and GPUs. Everything else is `%clock64`, placed on the timer axis through the warp's own start.
4. **Loop modes instead of per-iteration stores.** LAST / FIRST / ACC keep the information of a mark inside a loop in
   the register. What remains is the marks' effect on how the compiler schedules the loop (measured: it does not go
   away when the guarded forms `CTAMAP_PHASE_IF` / `CTAMAP_ACC_*_IF` run them on fewer passes), so place loop marks
   at pipeline-stage granularity, not in the innermost loop.
5. **Selective stamping.** Only the kernels under study run their stamped build; the rest run their normal build and
   appear from CUPTI (Level 0), so the rest of the step is not perturbed.
6. **Level gating.** `-DCTAMAP_LEVEL=1` builds the same source with only the Level 1 marks.

`ctamap check-kernel --build` compiles both builds and reports registers, spills (stack), shared memory and CTAs per
SM; a change of occupancy or of shared memory is an error. Every map's `perturbation` block holds, per stamped
kernel, the CUPTI duration with and without stamps (and the time after its producer finished, for PDL consumers), the
whole-step delta, and the code-generation delta; kernels moved by more than 5 % are flagged in `summary` and outlined
in the viewer.

### Measured (H100 SXM, example 1, `tests/gpu/overhead.py`)

Full tables and the decisions they drove: [overhead.md](overhead.md). In short, on a 30 µs warp-specialized kernel:

| Level | Kernel time | Step time |
|---|---|---|
| 1 | +2.4-2.5 % (about 0.6 µs per stamped kernel) | +1.4-1.5 % |
| 2 | +2.9-4.8 % | +1.7-2.6 % |
| 3, marks around a pipeline stage | +3.4-4.7 % | +1.9-2.3 % |
| 3, ACC marks inside a short tile loop | +6.7-15.5 % | +3.3-6.5 % |

Registers changed by 0-4 (60 -> 60/64) and occupancy never changed. The same marks stored to memory at once (the older
design) cost 2-3 points more than the register-held record.

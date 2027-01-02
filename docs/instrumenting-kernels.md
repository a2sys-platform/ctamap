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

For a fused launch, pass `Slot(..., grid=(4,), cta_jobs=("input+query",)*2 + ("query",)*2)`
to label the work of each linear CTA independently of compute/loader warp roles. This is host metadata;
no extra kernel marks are needed. Without labels, groups use recorded warp roles.
Open **CTA map** from a launch or use `ctamap view MAP --launch NAME`. The axis starts at the first
recorded CTA on this GPU. Each job shows a representative CTA; red segments follow the actual path CTAs.

## Levels

| Level | What you add | What the map can show | Cost |
|---|---|---|---|
| 0 | nothing (closed or library kernels: cuBLAS, NCCL, ...) | the kernel's start and end from CUPTI, one bar on the critical path, counter strips on the same axis | none in the kernel; CUPTI activity tracing |
| 1 | `CTAMAP_START`, `CTAMAP_WAITED`, `CTAMAP_END` (+ optional `CTAMAP_MAIN`) | per CTA: start, released, end; the walk splits every wait into *producer still working* vs *handoff* and finds SM-slot waits; no-compute bands | ordered timers at start/waited/end, cycle anchors, one 256-byte store per recorded warp; measure the current build |
| 2 | + `CTAMAP_ROLE(name)` per warp | CTAs grouped into jobs (Figure 13 rows), thick compute lane vs thin loader lane | one select per warp |
| 3 | + 3-5 named coarse phases `CTAMAP_PHASE*`, loop modes | what each warp does inside the kernel (warp lanes), time per phase, summed time + count for phases inside loops | one ordered header-word load + dependent `%globaltimer` read + compare/select per mark |

**The default form** is the one of µSmith's map: one warp of each block writes the global timer at the end of each phase. Two
marks are added to it: the start and the end of the dependency wait, because without them a wait and work look the same. Put
it on every kernel that may be on the critical path, with 2 to 5 phases outside the loops, and name every wait inside a kernel
([Waits inside a kernel](#waits-inside-a-kernel)).

Record several warps, or phases inside loops, or hardware counters, only for the one kernel under study. They cost more and
change what they measure. A kernel without marks (Level 0) is one bar: the map cannot tell its work from its waits. The same
source can be built at a lower level: `-DCTAMAP_LEVEL=1` compiles out the Level 2-3 marks.

## Who writes

`CTAMAP_WRITERS` lists the warps that record, by default `0`. Every other warp skips every mark.

- The block's start, end of wait and end are those of its writers. **Choose a warp that ends last.** If another warp ends
  later, the block seems to end early, and so does the path through it.
- A kernel with different warps (a loader and compute warps) needs one writer of each kind, or the map cannot say who waited
  for whom: `CTAMAP_WRITERS=0,8` and `Slot(..., roles=("compute", "loader"), writers=(0, 8))`.
- nvcc splits the value of `-D` at a comma. Write `'-DCTAMAP_WRITERS=0\,8'` there, or `#define CTAMAP_WRITERS 0, 8` before
  the include.
- The record holds the number of the warp that wrote it. If the slot names another warp, or one that wrote nothing, the map is
  refused. **The slot must name as many warps as the build records.** A build that records more than its slot has room for
  writes behind its slice; the map then shows missing records, or for one block nothing at all. `summary` prints the
  writers of each kernel (`written by`).

```python
K = Kernel.build(src, "gemm", stamped=True, writers=(0, 8))
S = Slot("gemm", grid=(132,), phases=("wait_full", "mainloop", "store"), roles=("compute", "loader"), writers=(0, 8),
         waits={"wait_full": "@self:loader"})
```

## Counted loop (CUDA C++, Level 3)

For one warp-uniform loop, see `tests/gpu/counted_loop.py`. Put one `/*CTAMAP_LOOP ... */` JSON declaration
in the CUDA source. Each entry in `each` must execute once per iteration; a list means exactly one alternative.
Declare dependencies using unsuffixed repeated names for every pass, or indexed names for a particular pass.
Use `CTAMAP_LOOP_BEGIN()`, `CTAMAP_ITERATION()` at the start of each pass, `CTAMAP_ITER(name)` after each phase,
and `CTAMAP_LOOP_END()` even on zero trips. The installed NVRTC launcher adds `Loop(source).defines()` automatically;
external launchers pass these as -D options and use the same source for `Loop(source).slot(...)`.
The device counts all passes. Only the prefix fitting in 46 packed marks has individual timings; `loop_tail`
covers the rest. The decoder rejects mismatched source fingerprints, missing/extra iteration marks and inversions.
It cannot infer whether the declared data dependencies still describe the algorithm.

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

Use `Slot(flow=...)` or `ctamap build --raw run.json --flow flows.json -o map.json` (launch name → flow).
For example, `{"series":{"tile":["done0","done1"]},"overflow":{"tile":"more"},"requires":[["ready","done0"]]}`
declares distinct per-iteration marks and a same-warp data dependency. Mark every occurrence or mark overflow;
a FIRST/LAST stamp alone is not a trip count. ACC counts are modulo 32768 and count only instrumented passes.
`parallel` pairs two [role, begin, end] intervals; overlaps use their unions within one CTA.
Each `windows` entry names `issue`, `wait_begin`, `wait_end`, `work_begin`, `work_end` marks on the same warp.
Set `movable: true` only for work known to be independent and ready by wait entry. The cap is the smaller of
the wait and subsequent work, zero for a declared dependency, unknown without mobility evidence. It ignores
resource contention. See `phase_flow` in summary JSON and the launch panel.

For up to 48 timestamp-only CUDA phases, define `CTAMAP_PACKED 1` before the include and use
`Slot(..., fmt="ctamap1-packed")`. Each word holds two timestamps; a presence bit distinguishes missing
marks from rollover. Duration must be below 2³¹ ns per warp. ACC and direct stores require the normal format.
`CTAMAP_ENTRY_CLOCK=1` skips the ordering load at START only; use only before any work, barrier or PDL wait.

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
    for (...) { ...wait stage...; CTAMAP_ACC_BEGIN_FIRST(mma, first_k); ...; CTAMAP_ACC_END(mma); }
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
| `CTAMAP_ACC_BEGIN_ORDERED(name)` / `CTAMAP_ACC_END_ORDERED(name)` | the same with the ordered timer, for a wait that is a barrier and not a poll |
| `CTAMAP_ACC_BEGIN_FIRST(name, first)` / `CTAMAP_ACC_END_FIRST(name, first)` | reuse one ordered timestamp for an ACC boundary and a distinct FIRST phase at exactly that point; still accumulate every pass |
| `CTAMAP_ACC_BEGIN_IF(name, cond)` / `CTAMAP_ACC_END_IF(name, cond)` | ACC on sampled passes only (e.g. `(i & 3) == 0`); the count says how many were summed |
| `CTAMAP_PHASE_AFTER(name, dep)` | a phase whose read cannot be hoisted above the computation of `dep` |
| `CTAMAP_PHASE_AT(name0, i)` | phase `name0 + i` of consecutively declared names (`arrive0..arrive7`) for a runtime `i` |
| `CTAMAP_PHASE_ISSUE(name)` / `CTAMAP_ITER_ISSUE(name)` | `CTAMAP_PHASE` / `CTAMAP_ITER` without the ordering read: when the warp got here, not when the work before it finished; see [ISSUE marks](#issue-marks) |
| `CTAMAP_END()` | the warp's end; writes the warp's record (every lane its own word, one 256-byte store) |
| `CTAMAP_SENT()` / `CTAMAP_WAIT()` / `CTAMAP_RECEIVED()` | communication kernels, Level 1: this warp's data is out / it starts polling (optional) / everything it waits for has arrived; phases `sent`, `wait`, `received`; `_IF(cond)` forms; see [Communication kernels](#communication-kernels) |

Build flags of the stamped build: `-DCTAMAP=1`, optionally:

- `CTAMAP_WRITERS=<warp>[,<warp>...]`: the warps that record ([Who writes](#who-writes)). The host slot has the same list.
- `-DCTAMAP_WARPS=<n>` instead: warps 0 to n-1 record, and the host slot says `warps=n`. For the kernel under study.

- `-DCTAMAP_LEVEL=1|2|3`: compile out the marks above that level.
- `-DCTAMAP_LOCAL_HEADER=1` (CUDA C++): use a CTA-scoped read of the CTA's reserved global
  header. No shared memory is allocated. Validate timing before using it with grid or peer synchronization.
- `-DCTAMAP_ISSUE=1` (CUDA C++): allow [ISSUE marks](#issue-marks). It changes only the magic in the record.
- `-DCTAMAP_EARLY=0`: compute the record address at `CTAMAP_END()` instead of `CTAMAP_START()`. The default (1) keeps
  the warp's end short, which is what counts when the end is on the critical path (PDL consumers, reductions:
  `reduce_kernel` +0.06 µs vs +0.29 µs with 0); 0 starts the kernel's own work sooner and suits short kernels launched
  without PDL (the 1.3 µs element-wise kernel: +0.10 µs vs +0.19 µs).
- `-DCTAMAP_GUARD=1` with `CTAMAP_WARPS`: the warps that do not record skip the marks, one branch per mark. With
  `CTAMAP_WRITERS` it is on. (`CTAMAP_WARPS=1 CTAMAP_GUARD=1`, "CTA mode" in overhead.md, is the same as the default.)
- `-DCTAMAP_LOOPS=0|1|2`: the `CTAMAP_ACC_*` marks. 2 (default): those of waits (`wait_*`) read the plain timer. That is right for a
  wait that polls: it ends when the value has come and the branch on it is taken. Behind a barrier use the `_ORDERED` marks. Other
  phases use the ordered timer, which first loads a word from memory. 1: all use the ordered timer. 0: none, for measuring only, because the map then counts such waits as work.
- `-DCTAMAP_ENDS_ONLY=1` is a measurement knob only: no start and no end-of-wait mark. Its records are not maps.
- `-DCTAMAP_DIRECT=1` is a measurement knob only (each mark also stored at once, the older design; see overhead.md).

A CTA's `main` is taken from the lowest recorded warp that passed `CTAMAP_MAIN` (v0.1 read it from
`CTAMAP_HEADER_WARP`, now ignored).

One `CTAMAP_PHASES` / `CTAMAP_ROLES` list per translation unit: every kernel of the file numbers its phases by that
list, so the host `Slot` of each kernel gives the whole list, in the same order.

## ISSUE marks

An ordinary mark first reads the CTA's reserved header word, so its time is taken after the barriers and memory
operations before it. `CTAMAP_PHASE_ISSUE` and `CTAMAP_ITER_ISSUE` leave that read out. They cost less
([overhead.md](overhead.md)) and record the time of **submission**: loads, stores, copies and barriers before the mark
may still be running. Enable them per translation unit with `#define CTAMAP_ISSUE 1` before the include, or
`-DCTAMAP_ISSUE=1`; without it they do not compile at Level 3. A kernel and the separately compiled device functions it
passes its stamps to need the same value; the parser refuses a record that mixes them.

**An ISSUE mark moves the boundary between two phases** to where the work was submitted, so work still in flight there
is timed in the phases after it. It also changes how much the marks disturb the kernel, which moves every phase. A phase
can come out longer or shorter than with an ordered mark: in the four measured cases of overhead.md the share of
the phase that ends in an ISSUE mark grew. Do not read such a difference as a change of the kernel.

Use one only where submission is what you want to know: right after `cp.async` copies were issued and committed, when an
ordered mark closes the wait for them later. Do not use one

- after `__syncthreads`, a store followed by `__threadfence`, `griddepcontrol.wait` or any other wait, unless an ordered
  mark comes first. The timer does not wait for them and can be read before they release. `ctamap check-kernel` reports
  this as E012, or as the warning W106 if it depends on a branch, a loop that may not run or an `_IF` mark. It is also
  only W106 when new `cp.async` copies are submitted between the barrier and the mark: no measurement shows yet that
  this order is wrong. It reads the source as text: it does not see a barrier inside an included header, nor that two
  conditions are related. It takes a loop as running at least once if its first test is on numbers written in the
  header or in a `constexpr` that is visible there and whose name the file declares only once, and its body has no
  `goto`.
- to end a phase whose duration you will quote, or to compare a phase with a capture that used an ordered mark there.

There is no ISSUE form of `START`, `WAITED`, `MAIN` and `END`, so CTA times, the walked path and Level 1 results do not
depend on this choice, except for the change in overhead.

Each ISSUE stamp is marked in the record itself. A node with any has `phase_clock: globaltimer_issue` and
`issue_phases`, which names them; a node may mix both kinds. `ctamap summary` and the viewer print a warning with the
phase names. `ctamap phases` and `summary --launch` mark the rows with `*` (`~` if only some stamps are ISSUE stamps),
`phases --vs` warns when the two sides differ, and `ctamap diff` lists `clock` and `issue_phases` under changed
measurement fields. ISSUE stamps limit a warp to 4.29 s from start to end (2.15 s with packed marks, as for ordered
packed marks); a longer one is refused.

## Where to put the marks

- **Start**: the first statement, before any load.
- **Waited**: the statement right after the wait for the producer. For a PDL consumer that is
  `griddepcontrol.wait`; for a cross-GPU kernel the spin on the peer's flag (use a named phase per peer instead, see the
  all-reduce template); for a kernel launched normally (no early launch) you may omit it and start is used.
- **End**: the last statement, and right before every `return`: `{ CTAMAP_END(); return; }`. A warp that leaves
  without it records nothing (the CTA's end then comes from the other warps; if the slot names that warp as a writer, the
  map is refused). Never inside a lane-divergent branch.
- **Marks are warp-collective.** Each lane keeps one word of the warp's record, so a mark must be executed by the whole
  warp: put it outside `if (lane == 0)` / `elect_one` blocks (right before or after them). `CTAMAP_END()` has every
  lane store its own word, so a lane that skips it loses that word (lane 0's word identifies the record).
- **Phases are coarse.** 3-5 per kernel, at the boundaries you would draw on a whiteboard: pipeline fill, main loop,
  epilogue, a handshake. Not one per inner-loop iteration; inside a loop state the loop mode (LAST, FIRST, ACC).
- **Cross-GPU kernels**: the three communication marks below, never a mark inside a spin / poll loop.

## Waits inside a kernel

A kernel can wait after its dependency wait too: for a tile's flag that an earlier kernel sets, for its own loader warp, for
another GPU. Without a mark the map counts such a wait as the kernel's own work, and the work gets optimised in place of the
wait. `ctamap check-kernel` warns (W107) about a loop that polls memory without a wait mark behind it.

End the wait with a phase whose name begins with `wait_`, right after the loop, and say on the host what it waits for:

```cpp
CTAMAP_PHASE(setup);                          // what came before the wait
while (ld_acquire(&ready[tile]) < epoch) {}   // no mark inside the loop
CTAMAP_PHASE(wait_tile);                      // the wait
```

```python
Slot("down", grid=(132,), phases=("setup", "wait_tile", "mainloop"),
     waits={"wait_tile": {"on": "up", "until": "store", "match": "same"}})
```

| `waits` entry | Meaning |
|---|---|
| `"up"` or `{"on": "up"}` | waits for the launch `up`. The map takes the last CTA of `up` that ended before the wait did |
| `"until": "store"` | the data is there at the end of that phase of `up`, not at the end of its CTA |
| `"match": "same"` | CTA i waits for CTA i of `up` only |
| `"@self:loader"` | waits for warps of this role in the same CTA. The map says what they did meanwhile |
| `"@peers"` | waits for other GPUs. `received` and `arrive<peer>` mean this without an entry |
| no entry | the map prints the wait with its length and `on ?`. It does not guess |

What the walk does with it:

- The producer still worked when the wait began: the path goes on in the producer, at the moment it published the data. The
  rest of the wait is handoff. What the producer did after that moment is not on the path.
- The data was there before the wait began: the whole wait is handoff. Making the producer faster gains nothing.
- No producer launch explains it: a `wait` segment. It is never work.

In a loop use `CTAMAP_ACC_BEGIN(wait_x)` / `CTAMAP_ACC_END(wait_x)` around the poll. Around a barrier (`bar.sync`, `__syncthreads`,
a wgmma wait, a dependency wait) use `CTAMAP_ACC_BEGIN_ORDERED(wait_x)` / `CTAMAP_ACC_END_ORDERED(wait_x)`: the plain timer can run
before the barrier is done. `check-kernel` says so (W108). The plain timer at the begin does not wait for earlier work either: what is
still running then counts as waiting. The map then knows how long the passes waited together,
not when. That time leaves the work and is listed as wait. If only a part of the block's work is on the path, the map says how
much of the waiting may be in that part. With the `_IF` forms the sum covers the sampled passes only.

With several recorded warps the one that ended last decides. Waits of the others do not hold the CTA back.

A launch whose `waited` mark comes more than 1 µs before its producer's end did not wait for all of it. What it did before
that end is on the path as its work, and the path then goes on in a block of the producer that ran at the release. If no wait phase names that producer, `summary` lists the launch under `early_release`.

## How short a kernel can get

`Slot(needs={"bytes": B, "flops": F})` declares what a launch cannot avoid: bytes that must come from or go to the GPU's
memory, and floating-point operations. With a peak rate, `ctamap diagnose` gives the floor and says when there is nothing left to
gain. Measure the rate on the same GPU, with a long run of a plain copy or product, and give it as `--peak-gbs` / `--peak-tflops` or in
`meta.peak` (`bytes_per_s`, `flops_per_s`, `source`). Count only what the algorithm needs: if the kernel reads something twice, the second
read does not belong to the floor.

## Communication kernels

A kernel that sends to other GPUs and waits for their data (all-reduce, all-gather, send / receive, a fused kernel
that polls a peer buffer) marks three points of each warp that moves data, all **outside** its poll loop:

| Mark | Where | Phase |
|---|---|---|
| `CTAMAP_SENT()` | right after the warp's last store to its peers (data and flags issued); in a chunk loop the last pass is kept | `sent` |
| `CTAMAP_WAIT()` | optional: right before its first poll, when that is not right after `sent` (first pass kept) | `wait` |
| `CTAMAP_RECEIVED()` | right after the poll loop has exited for every peer (in a chunk loop: after each gather, last kept) | `received` |

Declare them in `CTAMAP_PHASES(sent, received, ...)` (`wait` when used). Use the `_IF(cond)` forms with a warp-uniform
condition when some warps move no data (a warp without a chunk must not record: its "receive" would not wait). They
are Level 1 marks (kept with `-DCTAMAP_LEVEL=1`): the cross-GPU clocks and the wait split need them.

**Why outside the loop.** Marks per poll pass, per peer, turn a parallel poll into a serial one: the stamped kernel
waits longer than the unstamped one, and the stamps describe the slower kernel (an 8-GPU all-reduce whose per-peer
arrival stamps inflated its wait made a map report transit + poll as rank skew). `ctamap check-kernel` reports a mark
inside a loop that polls memory as E011.

**What the map gets from them.**

- **Clocks of all GPUs on one axis** (`comm.fit_last_sender`): a receiver completes when the *last* other GPU's data
  has landed, so on the common axis `received_b = max over a != b of sent_a + L` (L: one-way transit plus the poll pass
  that sees it). One L and one offset per GPU are fitted over every (launch, CTA, warp) event, choosing the last
  sender with the current offsets and iterating to a fixed point. Receivers that started waiting after the data could
  have landed are left out (they measure their own poll). The map's `clock` reports L (`latency_ns`), the median
  |residual| and the share of events where the GPU with the smallest `received - wait` on its own clock is the last
  sender on the aligned axis (`last_rank_agree`, a clock-free check). If one GPU is the last sender of every launch,
  its offset and L are not separable: pass `latency_prior_ns` (a measured floor) or stamp more launches.
- **Each wait split** (`comm.split_path`, on every GPU's path): the launch's work becomes `work` (release -> sent),
  `skew` (waiting while the last peer had not sent: real lateness of that GPU, `producer_rank` names it), `handoff`
  with `transit: true` (after the last peer sent: transit + poll) and `work` (received -> end).
- **Facts per launch** (`m["skew"]`): how late each GPU sent versus the median GPU, this GPU's median skew and
  transit, the floors (`transit_poll_us` = L; `clockfree_min_wait_us` = the smallest `received - wait` over GPUs on
  their own clocks, a lower bound of L). `ctamap comm MAP` lists them.

**Matching.** Warp (cta, w) of a launch on GPU b must wait for the data that warp (cta, w) of the same launch sends on
every other GPU (striped one-shot all-reduce, all-gather). For another pattern pass explicit pairs
(`build_maps(pairs=...)`, the older per-peer model).

**Older instrumentation.** Per-peer `arrive<src>` marks (a phase per peer when its data was seen) are still read
(`clocks.pairs_from_phases`), but they sit inside or between poll passes; prefer the three marks.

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

Each warp's record stays in one 64-bit register per lane until `CTAMAP_END()` writes its 32 words in one coalesced
store. The address and identity can be prepared at `CTAMAP_START()` (`CTAMAP_EARLY`). No new CTA barrier is added.

Phase times and accumulated intervals use globaltimer nanoseconds. By default every timer depends on a volatile read of its
CTA’s reserved zero header word (`Session.zero()` keeps it zero). This prevents a timer from running ahead of a deferred
CTA barrier; a compiler memory clobber alone did not suffice on H100. `PHASE_AFTER` also depends on its arithmetic
result. Cycle anchors are retained for diagnostics and legacy parsing, not for converting current phase times.
Across GPUs, use measured clock offsets rather than raw timer subtraction.

The ordered read has a cost and can change scheduling. Put a few coarse marks on each kernel that may be on the
critical path ([the default form](#levels)), and no more than that outside the kernel under study. For loops, use explicit first/last-pass guards when possible, and sample ACC only
when iteration timing is needed. In register mode, FIRST reads the ordered timer only in its owning lane and only
while that lane has no timestamp; subsequent calls skip the read.
LAST still reads at each call, so use an explicit last-pass guard when the final iteration is known.
Compare the instrumented build with the unstamped build; the old register-only timer costs do not apply.

`ctamap check-kernel --build` compiles both builds and reports registers, spills (stack), shared memory and CTAs per
SM; a change of occupancy or of shared memory is an error. Every map's `perturbation` block holds, per stamped
kernel, the CUPTI duration with and without stamps (and the time after its producer finished, for PDL consumers), the
whole-step delta, and the code-generation delta; kernels moved by more than 5 % are flagged in `summary` and outlined
in the viewer.

### Installed-package check (H100, CUPTI 13, 2026-12-22)

Pinned package `374c457`, job `j-fdf3c9ddc1f3`: native CUDA and multi-process Python injection passed,
as did one process on each of eight GPUs (eight maps and eight collector receipts). The capture viewer was
checked with those eight GPU lanes, kernel interval inspection and switching the selected GPU map.

`tests/gpu/overhead.py` interleaves variants over 200 samples each. These are **synthetic producer-consumer**
results, not DSV measurements; `scale_kernel` stays at Level 0 even in the paired variants.
[Raw measurements and code-generation deltas](measurements/h100-20261222.json):

| Instrumentation | Step delta, 200 loop iterations | Step delta, 20 loop iterations |
| --- | ---: | ---: |
| Target only, Level 1 | +1.12% | +1.06% |
| Target only, Level 3 | +3.20% | +5.92% |
| Target and reduce, Level 1 | +1.63% | +1.47% |
| Target and reduce, Level 3 | +3.43% | +6.66% |

CUPTI-only CUDA-event time rose 0.24% in each case. The target kernel's own Level 3 time rose 5.00% and
13.40%, respectively: a small whole-step change does not prove its internal timing is unperturbed.
These results support measuring the selected target against its unstamped build. They do not establish that
a whole-step CTA map is necessary, nor replace the full-engine decision/overhead acceptance.

### Measured (H100 SXM, CUDA 12.8, `tests/gpu/overhead_before_after.py`)

Full tables, what the cost was made of and the decisions: [overhead.md](overhead.md). v0.1 -> v0.2, added time per
launch (CUPTI medians, both headers interleaved in one process):

| Kernel | Level 1 | Level 3 |
|---|---|---|
| `reduce_kernel` (1.76 µs after its producer, PDL) | +0.51 -> +0.06 µs (29 % -> 3.6 %) | - |
| element-wise, 1.3 µs, 8 warps per CTA | +0.35 -> +0.19 µs (+0.10 with `CTAMAP_EARLY=0`, +0.06 in CTA mode) | - |
| `pc_kernel` (21 µs, short tile loop) | +0.58 -> +0.16 µs | +1.02 -> +0.51 µs |
| `pdl_consumer`, `splitk_gemm` (8-12 µs) | +0.29 -> +0.10-0.11 µs | +0.29-0.35 -> +0.13-0.19 µs |
| `ws_gemm` skeleton (ACC in a short K loop) | +1.28 -> +1.09 µs | +11.1 -> +6.9 µs; 0.2.1 (cp.async copy, ACC every 4th tile, 10 µs): +0.4-0.5 µs (+4 %) |

Occupancy never changed; registers changed by 0-6 (`pc_kernel` 80 -> 84 at Level 1, 86 at Level 3; v0.1: 84 / 88).
What remains: about 30 extra instructions per recorded warp at Level 1 (in v0.2 every warp issued them, so short kernels
with many warps per scheduler paid most; now only the writers do), the stamp's 4 live registers changing how a latency-bound loop is scheduled
(`ws_gemm`'s producer), and marks inside short loops: sample those (`CTAMAP_ACC_BEGIN_IF(x, (k & 3) == 0)` ...
`CTAMAP_ACC_END_IF(x, (k & 3) == 0)`, as `templates/cuda/ws_gemm.cu` does; docs/overhead.md "Level 3 in a K loop").

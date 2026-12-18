# Reading a map

A map answers one question about a GPU step: **what does each kernel on the critical path wait for, and therefore
what kind of fix does it need?** CUPTI only records when a kernel starts and ends, so a kernel's waits for its
producer look like its own time. The map records the phases of every CTA and walks the critical path backward through
them, charging every wait either to a producer that is still working or to the handoff after it finished (µSmith,
Appendix H, Figure 13).

The map explains; it does not decide. Stamped kernels run slower than their normal build (the header says by how
much). Decide whether a change is kept on the unstamped step time.

## The elements

![example 1](img/example1.png)

| Element | Meaning |
|---|---|
| time axis | µs; 0 = this GPU's first CTA start, or on several GPUs the median GPU's first stamp after the clock fit |
| critical path ribbon | the top strip: every path segment in time, red work, orange handoff, purple slot, dark launch (readable when zoomed out) |
| row / lane | one lane per launch; launches that overlap in time go to different rows (packed by time; "rows ≤" caps the count). The launch name and CTA count sit above the lane, truncated or dropped where there is no room (hover for all of it) |
| row inside a lane | one **job**: CTAs whose warps have the same roles (hover: `[CTAs a-b] (n)`). Without a stored `jobs` field, CTAs without warp records are drawn with the one role set the recorded CTAs carry |
| light band | the job's CTAs from the first release to the last end |
| gray box | a CTA resident but not yet released (start to `waited`) |
| colored box | the CTA's work (kind color); darker until `main`, lighter after |
| thick / thin lane | compute warps / loader warps of the CTA on the path (Level 2 roles); on CTAs with warp records colored by phase (median over the lane's warps, a phase from the previous mark to its own), names inside where they fit |
| red outline | the critical path; each segment's µs in red above the lane where it fits (labels never overlap: µs first, then names); dashed = opaque (no named phases) |
| gray hatch | **producer still working**: the CTA was resident and waiting while its producer worked (overlapped: not part of the span) |
| orange hatch | **handoff**: the producer finished, the consumer was not released yet (launch / release latency, data in flight) |
| purple hatch | **SM slot**: the CTA waited for a CTA of another launch to leave its SM |
| dark hatch | **launch**: before the first kernel started |
| amber band | no compute warp on the GPU works (communication kernels do not count) |
| purple outline | a perturbed kernel: its stamped duration moved more than the threshold |
| counter strips | right under the lanes on the same axis, DRAM read first (taller), then DRAM write, SM active, tensor pipe, warps active, L2, NVLink; y scale 0-100 % of peak; hover a sample for every counter at that time |
| every GPU | collapsed: one DRAM-read heat row per GPU (darker = higher); expanded (checkbox or click the heading): DRAM read, SM active, tensor per GPU |
| warp rows | one row per warp of the CTAs on the path; color = phase (from the previous mark to its own); names where they fit; checkbox hides them |
| per-GPU table | walked µs, no-compute µs and %, opaque kernels, per GPU |

Hover anything for its numbers. Click a path segment: its **producer chain** (the path from the start to it) stays,
the rest dims, and the line above the map gives the chain's µs by kind. Click a lane: the launches it depends on
(edges) stay. Wheel zooms around the cursor, drag pans, double-click shows the whole step, the search box jumps to a
launch, PNG saves the view.

## In Perfetto

`ctamap export MAP --perfetto trace.json` writes a Chrome trace that ui.perfetto.dev (or chrome://tracing) opens;
`--launch KERNEL[:N]` or `--window T0:T1` keeps one launch or one interval (a whole prefill map with 8 GPUs' counters
is ~50 MB; one launch is under 100 kB). Times are on the map's axis, the µs that `ctamap launches` / `path` print.

| Track | Meaning |
|---|---|
| process `GPU r (key version)` | the map's GPU; `GPU r (counters only)`: another GPU's counter strips (its kernels are in its own map) |
| `critical path` | one slice per path segment, `<kind> <node> <µs>` (work, handoff, slot, launch); args: CTA, producer, producer-working µs |
| `no compute` | the amber intervals: no compute CTA on the GPU works |
| `<kind> [<job>] compute lane` | per kernel on the path and CTA job: one slice per launch (first start .. last end of the job's CTAs); inside it the phases of the CTA on the path (median over its compute warps; without warp records its `wait` and `work`); `#2` = a second track for launches that overlap in time |
| `<kind> [<job>] loader lane` | the same launch's loader-warp phases (Level 2 roles whose name says load / TMA / producer) |
| flow arrows | the critical path from launch to launch |
| `other launches` | launches with no path segment, packed by time |
| `1. DRAM read % of peak`, `2. ...` | counter strips per GPU (DRAM read first), % of peak, one sample per `interval_ns` |
| `warps ...` | with `--warps`: one track per warp of the CTAs on the path |

## Slow producer or slow handoff?

The split says what kind of change can shorten a segment:

- **work** on the path: the kernel itself. Faster code: better tiles, fewer bytes, more overlap of its phases (Level 3
  shows which phase), or less work.
- **producer still working** (gray, before a consumer's release): the consumer was ready, the producer was not. Speed up
  the *producer*; the consumer's wait goes away with it. Starting the consumer earlier gains nothing.
- **handoff** (orange): the producer was done and the consumer still waited: launch latency, the grid-completion
  release of a dependency, data in flight, a flag not yet visible. Change the *synchronization*: programmatic
  dependent launch with an early trigger, a per-tile flag instead of grid completion, fusing the two kernels.
- **slot** (purple): the grid is larger than one wave, or occupancy is low; fewer / larger CTAs or more CTAs per SM.
- **no compute** (amber): nothing computes - communication, launch gaps, a serial tail. On several GPUs compare the
  per-GPU table and the arrival skew: a late GPU holds every GPU's all-reduce.

## Worked example (example 1, H100)

`examples/data/example1_map.json.gz` (`ctamap summary` / `ctamap view` it): a step of three kernels on one stream.
`scale` (elementwise, normal build: its bar comes from CUPTI), then `pc` (a warp-specialized kernel: one loader warp
fills shared-memory tiles for four compute warps; Level 3) launched with PDL, then `reduce` (Level 1) launched with
PDL; `pc` triggers its dependents right after its own wait, so `reduce` becomes resident early.

```
path_us: 70.6 = work 69.5 + handoff 1.1 + slot 0.0 + launch 0.0; producer-working (overlapped, not added) 32.2
perturbation: step unstamped 68.544 µs, stamped 71.648 µs, delta 4.53%; kernels over 5.0%: pc, reduce
top_segments:   37.73 µs  work scale | 30.69 µs  work pc | 1.09 µs  work reduce | 1.06 µs  handoff pc -> reduce
overlapped_waits: 29.92 µs  producer-working pc -> reduce | 2.30 µs  producer-working scale -> pc
no_compute: 1.0 µs (1.4% of path)
```

Reading it:

1. The path is `scale` -> `pc` -> `reduce`, almost all **work** (69.5 of 70.6 µs). The step is bound by the two big
   kernels' own code; there is little synchronization to win.
2. `reduce` sat resident for 29.9 µs while `pc` still worked (gray hatch, **producer still working**). That is not
   `reduce`'s problem: making `reduce` start earlier gains nothing; making `pc` faster shortens the step.
3. After `pc` finished, `reduce` still needed 1.06 µs to be released (orange, **handoff**): the grid-completion release
   of a PDL dependency plus the memory flush. A per-tile flag or fusing `reduce` into `pc`'s epilogue is the kind of
   change that removes it; a proposal would name `handoff pc -> reduce` with a target near 0.
4. `pc`'s warp lanes (below the tracks) show the loader warp's thin lane ending before the compute warps' lanes: the
   compute warps, not the loads, bound each tile; the ACC phases in the map (`acc`) give the summed load and compute
   time per warp.
5. The header says `pc` and `reduce` ran 7 % / 8 % longer stamped (reduce's own time +0.5 µs): read their segment
   lengths with that in mind, and quote 68.5 µs (unstamped) as the step time.

## Several GPUs

Each GPU has its own map on a shared axis. The header gives the clock fit: one latency over N matched send / receive
pairs and the median |residual| (the alignment error; compare it with the segments you care about). The skew table
lists, per communication launch, the GPU that arrived last: that GPU's work before the communication is on every
GPU's critical path.

## Opaque kernels

A kernel on the path without named phases (Level 0-1) is one bar: the map cannot say what the time inside it is. The
header lists the opaque kernels above 5 % of the path and 50 µs; add Level 2-3 marks to the largest ones.

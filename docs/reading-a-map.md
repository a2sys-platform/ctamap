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
| track / lane | one lane per launch, packed into tracks (launch i in track i mod N; the selector changes N) |
| row inside a lane | one **job**: CTAs whose warps have the same roles, labelled `[CTAs a-b] (n)` |
| light band | the job's CTAs from the first release to the last end |
| gray box | a CTA resident but not yet released (start to `waited`) |
| colored box | the CTA's work (kind color); darker until `main`, lighter after |
| thick / thin lane | compute warps / loader warps of the CTA on the path (Level 2 roles) |
| red outline | the critical path, labelled with each segment's µs where it is wide enough; dashed = opaque (no named phases) |
| gray hatch | **producer still working**: the CTA was resident and waiting while its producer worked (overlapped: not part of the span) |
| orange hatch | **handoff**: the producer finished, the consumer was not released yet (launch / release latency, data in flight) |
| purple hatch | **SM slot**: the CTA waited for a CTA of another launch to leave its SM |
| dark hatch | **launch**: before the first kernel started |
| amber band | no compute warp on the GPU works (communication kernels do not count) |
| purple outline | a perturbed kernel: its stamped duration moved more than the threshold |
| warp lanes | one row per warp of the CTAs on the path; color = the interval after each phase; names where they fit |
| counter strips | DRAM read / write, SM active, tensor pipe, warps active, L2, NVLink, % of peak, same axis |
| per-GPU table | walked µs, no-compute µs and %, opaque kernels, per GPU |

Hover anything for its numbers. Click a path segment: its **producer chain** (the path from the start to it) stays,
the rest dims, and the line above the map gives the chain's µs by kind. Click a lane: the launches it depends on
(edges) stay. Wheel zooms around the cursor, drag pans, double-click shows the whole step, the search box jumps to a
launch, PNG saves the view.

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

<!-- WORKED-EXAMPLE -->

## Several GPUs

Each GPU has its own map on a shared axis. The header gives the clock fit: one latency over N matched send / receive
pairs and the median |residual| (the alignment error; compare it with the segments you care about). The skew table
lists, per communication launch, the GPU that arrived last: that GPU's work before the communication is on every
GPU's critical path.

## Opaque kernels

A kernel on the path without named phases (Level 0-1) is one bar: the map cannot say what the time inside it is. The
header lists the opaque kernels above 5 % of the path and 50 µs; add Level 2-3 marks to the largest ones.

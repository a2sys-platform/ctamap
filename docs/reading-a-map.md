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
| summary bar | top of the page: walked path µs and its work / handoff / slot / launch split (bar and µs), producer-working µs (overlapped), no compute µs and %, the share of the path in opaque kernels (and in CUPTI-only ones), launches and path segments; the perturbation chip (red when not measured or when kernels moved over the threshold). The chips under it are the kernel kinds with the most path time (click: highlight their launches). "Legend & notes" opens the full sentences: meta, timer step, missing records, time axis and clock fit, opaque kernels, perturbation, controls |
| kind color | one color per kernel kind, the same in every view of a map; kinds with the most path time get the first colors of the palette (no red, orange or purple: those mean path, handoff and slot / perturbed) |
| overview | the strip above the time axis: the whole step (path by kernel kind, launches, DRAM read, amber no compute) with the current view framed; drag the frame or click to move it |
| row / lane | the "Launches" row group: one lane per launch; launches that overlap in time go to different rows (packed by time; "rows ≤" caps the count). The launch name and CTA count sit above the lane, truncated or dropped where there is no room (hover for all of it); a launch known only from CUPTI shows its grid's CTA count and "CUPTI only". A launch narrower than 5 px is one block in its kind color; such blocks share 3 px columns, each drawn in the kind with the most time in it (fainter when the column is mostly empty), so a zoomed-out step reads as kernel kinds, not a barcode |
| rank / worker rows | with few launches in view (at most 12) the lanes are nested as in Figure 13: the GPU (rank) with every launch in view and its no-compute time, then a worker row per launch (`worker` label, else the launch name) with one row per CTA job under it. Click a rank or worker label to collapse it. Zoomed out, the "Launches" group is used instead |
| row inside a lane | one **job**: CTAs whose warps have the same roles (hover: `[CTAs a-b] (n)`). Without a stored `jobs` field, CTAs without warp records get their own `role unknown` row |
| light band | the job's CTAs from the first release to the last end |
| gray box | a CTA resident but not yet released (start to `waited`) |
| colored box | the CTA's work (kind color); darker until `main`, lighter after |
| thick / thin lane | compute warps / loader warps of the CTA on the path (Level 2 roles); on CTAs with warp records colored by phase (median over the lane's warps, a phase from the previous mark to its own), names inside where they fit |
| red outline | the critical path on the CTA lane; segment µs inside the outline in launch detail, above it in step view where space allows (labels never overlap: µs first, then names); dashed = opaque: no named phases, or a CUPTI-only launch (its bar is the whole kernel interval, waits included). A work segment narrower than 12 px is a red line on top of the lane (dashed = opaque) |
| gray hatch | **producer still working**: the CTA was resident and waiting while its producer worked (overlapped: not part of the span); drawn on the lane where at least 3 px wide and the launch is not a narrow block |
| orange hatch | **handoff**: the producer finished, the consumer was not released yet (launch / release latency, data in flight); inside a comm launch (`transit`): after the last peer sent, its data in flight + the poll that sees it |
| teal hatch | **skew**: inside a comm launch, waiting while another GPU had not sent yet (real lateness of that GPU; the segment names it) |
| ochre hatch | **wait in the kernel**: a marked wait that no producer launch explains (own loader, other GPUs, or unknown: `on ?`). Not work |
| purple hatch | **SM slot**: prior CTA end on this SM to release; includes time after CTA start, often within one launch |
| dark hatch | **launch**: from map start to the first tracked release, including initial CTA waits |
| amber band | no compute warp on the GPU works (communication kernels do not count); over the lanes and strips where at least 3 px wide |
| purple outline | a perturbed kernel: its stamped duration moved more than the threshold |
| counter strips | right under the lanes on the same axis, DRAM read first (taller), then DRAM write, SM active, tensor pipe, warps active, L2, NVLink; y scale 0-100 % of peak; a counter below 1 % over the whole step is a thin row marked "<1% all step"; hover a sample for every counter at that time |
| every GPU | collapsed: one DRAM-read heat row per GPU (darker = higher); expanded (checkbox or click the heading): DRAM read, SM active, tensor per GPU |
| warp rows | one block per CTA on the path (heading `<launch> CTA <c>`), one row per warp labelled `w<i> <role>` on its left; color = phase (named by the mark that ends it); blocks that do not overlap in time share a band; the checkbox or the heading shows / hides them (hidden at first when more than 24 CTAs are on the path) |
| blue outline | a launch matching the search box or the clicked kind |
| per-GPU table | walked µs, no-compute µs and %, opaque kernels, per GPU |
| per-kind table | per kernel kind: launches, summed kernel µs, path µs and its work / handoff / slot / launch / producer-working split; click a heading to sort, a row to highlight the kind's launches |

The rows come in groups (critical path, launches, GPU counters, every GPU, warp rows) under headings that collapse on a
click; the labels on the left and the time axis stay in place while the page scrolls.

### Detail panel

Click a launch (its lane, block, name or one of its warp rows) or a path segment: a panel opens on the right with
the launch's name, kind, source (stamped / CUPTI only) and flags (on the path, opaque, communication, perturbed);
the selected segment; duration, start, end, CTAs, grid, jobs; its **critical path time** split into work / handoff /
slot / launch and producer working (overlapped), with its producers and the launches it feeds on the path; its
**phases** (per CTA on the path, or its longest CTA: wait, then the compute and loader phases, median over the lane's
warps); its jobs; its **CTA timing** (start after the first CTA, wait = start to released, work = released to end:
min / p10 / median / p90 / max, a histogram of work per CTA and one of start offsets, which shows waves); the
**counters during the launch** (time-weighted mean and max % of peak of each strip over its first start .. last end);
its perturbation row; its edges (click a name to go there). Esc or × closes it.

### Controls

| Action | Does |
|---|---|
| hover | the numbers of anything under the cursor; the axis shows the cursor's time |
| wheel / pinch over the timeline, axis or overview | zoom around the cursor (W / S: zoom in / out, around the cursor) |
| drag, horizontal swipe | pan (A / D or ← / →: pan) |
| shift + drag, or drag on the time axis | select a time range: its duration on the axis, and in the toolbar the path µs by kind and the no-compute µs inside it; "Zoom to range" or Z zooms to it, Esc clears |
| F, double-click, "Fit" | the whole step |
| shift + wheel, wheel over the labels | scroll the page |
| click a path segment | its **producer chain** (the path from the start to it) stays, the rest dims, the line under the toolbar gives the chain's µs by kind; the detail panel opens |
| click a launch | the launches it depends on (edges) stay; the detail panel opens |
| click a kind (chips, table, panel) | its launches are outlined blue, the rest dim; the line under the toolbar gives the kind's path split; click again to clear |
| search box (/ focuses it) | every launch whose name or kind contains the text is outlined; Enter / shift + Enter (or ‹ ›) jumps to the next / previous one and opens its panel |
| "rows ≤", "every GPU's strips", "warp rows" | launch rows cap, per-GPU strips expanded, warp rows shown |
| "PNG" | saves the legend, overview, axis and rows as one image |
| "Theme", T | light / dark (the first view follows the system setting) |
| "Legend & notes", ? | the legend and the long notes |

The page reads options from the URL after `#` (joined by `&`), for links and scripted screenshots: `theme=dark`,
`window=T0:T1` (µs on the axis), `range=T0:T1`, `select=<launch name or index>`, `seg=<path segment index>`,
`q=<search>`, `kind=<kind>`, `tracks=<rows>`, `warps=1`, `gpus=1`, `info=1`.

## In Perfetto

`ctamap export MAP --perfetto trace.json` writes a Chrome trace that ui.perfetto.dev (or chrome://tracing) opens;
`--launch KERNEL[:N]` or `--window T0:T1` keeps one launch or one interval (a whole prefill map with 8 GPUs' counters
is ~50 MB; one launch is under 100 kB). Times are on the map's axis, the µs that `ctamap launches` / `path` print.

| Track | Meaning |
|---|---|
| process `GPU r (key version)` | the map's GPU; `GPU r (counters only)`: another GPU's counter strips (its kernels are in its own map) |
| `critical path` | one slice per path segment, named as `summary` / `path` name it: `work <node> <µs>`, `handoff <producer> -> <node> <µs>`, `slot <node> <µs>`, `launch <node> <µs>`; args: CTA, producer, producer-working µs |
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
- **wait** (ochre): a marked wait inside the kernel. `on @self:loader`: look at what the loader did. `on @peers`: map all GPUs
  to split it. `on ?`: the map does not know; declare what it waits for (instrumenting-kernels.md "Waits inside a kernel").
- **slot** (purple): check `by_kind[].slot_detail` for same-launch predecessors and pre-start vs resident time. Neither proves an occupancy limit.
- **no compute** (amber): nothing computes - communication, launch gaps, a serial tail. On several GPUs compare the
  per-GPU table and the arrival skew: a late GPU holds every GPU's all-reduce.

## Worked example (example 1, H100)

`examples/data/example1_map.json.gz` (`ctamap summary` / `ctamap view` it): a step of three kernels on one stream.
`scale` (elementwise, normal build: its bar comes from CUPTI), then `pc` (a warp-specialized kernel: one loader warp
fills shared-memory tiles for four compute warps; Level 3) launched with PDL, then `reduce` (Level 1) launched with
PDL; `pc` triggers its dependents right after its own wait, so `reduce` becomes resident early. `pc`'s compute warps
mark `first_full` when the first tile is ready and `mainloop` right after the tile loop, so the phase `mainloop` is the
main loop (a phase is named by the mark that ends it).

```
path_us: 67.0 = work 65.9 + handoff 1.1 + slot 0.0 + launch 0.0; producer-working (overlapped, not added) 30.1
perturbation: step unstamped 67.632 µs, stamped 69.76 µs, delta 3.15%; kernels over 5.0%: pc, reduce
top_segments:   34.78 µs  work scale (opaque, CUPTI only) | 29.76 µs  work pc | 1.38 µs  work reduce
                1.09 µs  handoff pc -> reduce
overlapped_waits: 28.70 µs  producer-working pc -> reduce | 1.44 µs  producer-working scale -> pc
no_compute: 1.0 µs (1.5% of path)
dram_low: DRAM read < 10% for 61.0 µs = 91.1% of the 67.0 µs step
hbm_idle_on_waits: 1.1 µs (1.6% of path)
```

Reading it:

1. The path is `scale` -> `pc` -> `reduce`, almost all **work** (65.9 of 67.0 µs). The step is bound by the two big
   kernels' own code; there is little synchronization to win.
2. `scale` is **opaque, CUPTI only**: it runs its normal build, so its 34.8 µs bar is its whole kernel interval. Here
   it is the first kernel and waits for nothing, but in general stamp such a kernel (Level 1) before calling it slow.
3. `reduce` sat resident for 28.7 µs while `pc` still worked (gray hatch, **producer still working**). That is not
   `reduce`'s problem: making `reduce` start earlier gains nothing; making `pc` faster shortens the step.
4. After `pc` finished, `reduce` still needed 1.09 µs to be released (orange, **handoff**): the grid-completion release
   of a PDL dependency plus the memory flush. A per-tile flag or fusing `reduce` into `pc`'s epilogue is the kind of
   change that removes it; a proposal would name `handoff pc -> reduce` with a target near 0.
5. `pc`'s warp rows show the compute warps in `mainloop` for 29.8 µs and the loader warp's lane ending earlier: the
   compute warps, not the loads, bound each tile; the ACC phases in the map (`acc`) give the summed load and compute
   time per warp.
6. DRAM read stays below 10 % for 91 % of the step (`dram_low`): check writes and phase peaks too. `hbm_idle_on_waits`
   is only 1.1 µs because it counts just the times nothing computes or the path waits; do not read it as "HBM busy".
7. The header says `pc` and `reduce` moved more than 5 % stamped (reduce's own time +0.7 µs): read their segment
   lengths with that in mind, and quote 67.6 µs (unstamped) as the step time.

## Several GPUs

Each GPU has its own map on a shared axis. The header gives the clock fit: one latency over N matched send / receive
pairs and the median |residual| (the alignment error; compare it with the segments you care about). The skew table
lists, per communication launch, the GPU that arrived last: that GPU's work before the communication is on every
GPU's critical path.

## Opaque kernels

A kernel on the path without named phases (Level 0-1) is one bar: the map cannot say what the time inside it is. A
CUPTI-only kernel (Level 0) is the strongest case: its bar is the kernel's whole interval, so a wait inside it reads as
work (`summary` marks it `work <node> (opaque, CUPTI only)`). The header and `summary` list the opaque kernels whose
opaque time is at least 5 % of the walked path, relative to the step, so a short step's unstamped kernel is listed as
readily as a long step's. Stamp CUPTI-only kernels (Level 1) and add Level 2-3 marks to the largest stamped ones.

---
name: ctamap
description: Use when a latency-bound GPU step (decode, speculative verify, a prefill chunk) must get faster and you need to know where its time goes and what each kernel on its critical path is doing - its own work, waiting for a producer that is still working, waiting after the producer finished (handoff), waiting for an SM slot - and what the hardware (HBM, SMs, tensor pipes, NVLink, every GPU) did over the same interval. Also to see which segment moved between two versions. Why one kernel alone is slow on the same input belongs to ncu; how streams and host launches interleave belongs to nsys. Never decide a keep from map times.
---

# Where does this step's time go, and what is each kernel waiting for?

A map is one serving step recorded CTA by CTA: every block's phases on the GPU's own timer, the critical path walked
backward through them, and the hardware counters sampled on the same axis. It answers what kernel durations cannot:
whether a kernel on the path is slow or waiting, and for what.

How to use this skill:
1. Start with `ctamap diagnose MAP`. For each large piece of the path it says where it is, work or waiting, on whom, the
   floor, and what kind of change fits. It says `unknown` where the map cannot tell: then do not choose a change yet, do
   what its `not known` line says ([reading diagnose](../../docs/agent-guide.md#reading-diagnose)).
2. For anything more, find the question in the table of [the agent guide](../../docs/agent-guide.md) ("Question -> command") and run that
   command; every command prints its units and what the map cannot tell, and `--json` gives a versioned schema.
3. Open [reading a map](../../docs/reading-a-map.md) when an output term is unclear, [collecting](../../docs/collecting.md)
   to take a map, [instrumenting kernels](../../docs/instrumenting-kernels.md) to see inside your own kernel.
4. If the question is why one kernel is slow on the same input, go to ncu with the launch the map named.

## What the split means

Read **work** as elapsed time that may include stalls. Separate a still-working producer (overlapped time)
from **handoff** after it finished. **Slot** spans prior CTA end to release. Check `slot_detail`: a same-launch predecessor is not a different kernel, and resident time is after admission. **Launch** can include initial CTA
waits and does not measure host latency. Compare the relevant compute pipes with both DRAM directions.
`rd<10%` measures reads only. `hbm_idle_on_waits` looks at waits and compute gaps. Check its `basis` and
coverage before proposing prefetch. A read-only proxy cannot establish idle HBM. A phase shorter than one
device-wide sample cannot be isolated. Check synchronization and workload before inferring skew.

Before choosing an experiment, compare internal phases and repeated transitions across launches
(`communication.boundaries_us` where available). For each, separate measured path cost, reduction required
for the target, and evidence for achievable savings. Phase `us` is per CTA; `path_work_overlap_us` is summed
overlap, not recoverable time. For a profile-only ranking, name the events bracketing the exposed
interval, check what overlapped it and specify a falsifying measurement. Required reduction alone
does not rank experiments. A phase name or device utilization cannot time an unmarked stall.

## What a map cannot tell

A work segment marked `(opaque, CUPTI only)` is a kernel without stamps: its bar is its whole interval, waits
included; stamp it before calling it slow code. Its times come from a stamped build: they rank and explain, the unstamped measurement decides (`summary` prints the
perturbation when it was measured). Warp phases exist only for the CTAs that carry warp records; counters are
device-wide samples every few µs, so a phase shorter than one sample reads its neighbours. A map is one step on one
rank; say which step and shapes it was taken at. For the time of a short kernel next to its phase shares, use
`ctamap pair` (docs/collecting.md): a light capture gives the times, the ordered one only the shares.

What you hand on: the map, the segment and its kind with its µs, what the counters showed over it, the change it calls
for and the target length (`ctamap propose`); after the change, the diff of the two maps for that segment.

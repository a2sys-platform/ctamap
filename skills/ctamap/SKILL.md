---
name: ctamap
description: Use when a latency-bound GPU step (decode, speculative verify, a prefill chunk) must get faster and you need to know where its time goes and what each kernel on its critical path is doing - its own work, waiting for a producer that is still working, waiting after the producer finished (handoff), waiting for an SM slot - and what the hardware (HBM, SMs, tensor pipes, NVLink, every GPU) did over the same interval. Also to see which segment moved between two versions. Why one kernel alone is slow on the same input belongs to ncu; how streams and host launches interleave belongs to nsys. Never decide a keep from map times.
---

# Where does this step's time go, and what is each kernel waiting for?

A map is one serving step recorded CTA by CTA: every block's phases on the GPU's own timer, the critical path walked
backward through them, and the hardware counters sampled on the same axis. It answers what kernel durations cannot:
whether a kernel on the path is slow or waiting, and for what.

How to use this skill:
1. Find the question in the table of [the agent guide](../../docs/agent-guide.md) ("Question -> command") and run that
   command; every command prints its units and what the map cannot tell, and `--json` gives a versioned schema.
2. Open [reading a map](../../docs/reading-a-map.md) when an output term is unclear, [collecting](../../docs/collecting.md)
   to take a map, [instrumenting kernels](../../docs/instrumenting-kernels.md) to see inside your own kernel.
3. If the question is why one kernel is slow on the same input, go to ncu with the launch the map named.

## What the split means

Every piece of the path is one of: **work** (the kernel computes: faster code or less work), **handoff** (the
producer finished, the consumer is not yet released: different synchronization), **producer still working** (the
consumer waits on a slow producer: the producer is the bottleneck), **slot** (no SM free: grid shape or overlap),
**launch** (nothing started yet). Read the counters over the same interval before choosing a change: a main phase
with low DRAM read and low tensor use is bound by latency, synchronization or too little parallelism; DRAM read near
its roofline means fewer bytes win. Two DRAM-idle figures answer different questions: `dram_low` is the share of the
whole step (and `rd<10%` of each segment) with DRAM nearly idle, whatever ran - is the step bandwidth-bound at all;
`hbm_idle_on_waits` counts only the times nothing computes or the path waits - room to stream the next weights. A small
`hbm_idle_on_waits` does not mean HBM is busy. A wide spread
across GPUs on one item means the GPUs are not doing the same thing then (skew).

## What a map cannot tell

A work segment marked `(opaque, CUPTI only)` is a kernel without stamps: its bar is its whole interval, waits
included; stamp it before calling it slow code. Its times come from a stamped build: they rank and explain, the unstamped measurement decides (`summary` prints the
perturbation when it was measured). Warp phases exist only for the CTAs that carry warp records; counters are
device-wide samples every few µs, so a phase shorter than one sample reads its neighbours. A map is one step on one
rank; say which step and shapes it was taken at.

What you hand on: the map, the segment and its kind with its µs, what the counters showed over it, the change it calls
for and the target length (`ctamap propose`); after the change, the diff of the two maps for that segment.

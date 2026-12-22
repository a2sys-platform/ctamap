"""Measure PM/activity clock agreement in one execution, without correlation or time warping.

Uses the installed ctamap package. Writes raw evidence even when the clock check fails.
This is a profiler diagnostic, not an engine accuracy or performance benchmark.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

import torch

from ctamap.counters import PmSampler, save
from ctamap.cupti import KernelTracer
from ctamap.clocks import bound_stamp_offset
from ctamap.nvrtc import Kernel, ptr
from ctamap.overlay import Strips


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_device(args.device)
    a = torch.randn((2048, 2048), dtype=torch.float16, device="cuda")
    b = torch.randn_like(a)
    c = torch.empty_like(a)
    source = torch.randn(32 * 1024 * 1024, device="cuda")
    target = torch.empty_like(source)

    def compute():
        for _ in range(12):
            torch.mm(a, b, out=c)

    def memory():
        for _ in range(12):
            torch.add(source, 1, out=target)

    compute()
    memory()
    torch.cuda.synchronize()
    probe = Kernel.build(r"""extern "C" __global__ void ctamap_clock_probe(unsigned long long* out) {
        unsigned long long t;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
        if (threadIdx.x == 0) *out = t;
    }""", "ctamap_clock_probe")
    stamps = torch.zeros(32, dtype=torch.int64, device="cuda")
    sampler = PmSampler(args.device, interval_ns=2000)
    tracer = KernelTracer()
    report = {"device": args.device, "gpu": torch.cuda.get_device_name(),
              "metrics": sampler.metrics, "alignment": "unmodified CUPTI timestamps", "runs": []}
    try:
        for i in range(32):
            probe.launch((1,), (32,), [ptr(stamps.data_ptr()+8*i)], torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        activity = sorted((k for k in tracer.collect() if "ctamap_clock_probe" in k.name), key=lambda k: k.start)
        raw_stamps = stamps.cpu().tolist()
        if len(activity) != len(raw_stamps):
            raise RuntimeError(f"clock probe records: {len(activity)} of {len(raw_stamps)}")
        points = [(stamp, k.start, k.end) for stamp, k in zip(raw_stamps, activity)]
        report["stamp_clock"] = bound_stamp_offset(points)
        report["stamp_clock"]["points"] = points
        print(json.dumps({"stamp_clock": report["stamp_clock"]}), flush=True)
        for repetition in range(3):
            tracer.collect()
            begin = sampler.timestamp()
            sampler.start()
            phases = []
            for name, operation in (("compute", compute), ("memory", memory)):
                time.sleep(0.002)
                lo = sampler.timestamp()
                operation()
                torch.cuda.synchronize()
                phases.append({"name": name, "begin_ns": lo, "end_ns": sampler.timestamp()})
            timeline = sampler.stop()
            end = sampler.timestamp()
            kernels = [asdict(k) for k in tracer.collect() if begin <= k.start <= end]
            save(timeline, str(out / f"samples-{repetition}.json"))
            (out / f"kernels-{repetition}.json").write_text(json.dumps(kernels))
            row = {"begin_ns": begin, "end_ns": end, "phases": phases,
                   "samples": len(timeline), "overflow": timeline.overflow,
                   "sample_first_ns": min(timeline.t0, default=0),
                   "sample_last_ns": max(timeline.t1, default=0), "kernels": len(kernels)}
            row["same_clock_bounds"] = bool(timeline.t0) and all(
                begin <= lo < hi <= end for lo, hi in zip(timeline.t0, timeline.t1))
            strips = Strips(timeline.strips(begin, end-begin))
            for phase in phases:
                intervals = [(k["start"], k["end"]) for k in kernels
                             if phase["begin_ns"] <= k["start"] < phase["end_ns"]]
                phase["kernel_mean_pct"] = strips.stats([((a-begin)/1000, (b-begin)/1000)
                                                         for a, b in intervals])
                phase["kernel_us"] = sum(b-a for a, b in intervals)/1000
                phase["mean_pct"] = dict(zip(timeline.labels, timeline.mean_in(
                    phase["begin_ns"] - begin, phase["end_ns"] - begin, base_ns=begin)))
            tensor_index = timeline.labels.index("tensor_pct")
            compute_phase = phases[0]
            compute_kernels = [(k["start"], k["end"]) for k in kernels
                               if compute_phase["begin_ns"] <= k["start"] < compute_phase["end_ns"]]
            leakage = {}
            for pad in (0, timeline.interval_ns, 2*timeline.interval_ns):
                total = outside = 0
                for a, b, values in zip(timeline.t0, timeline.t1, timeline.values):
                    if values[tensor_index] < 10:
                        continue
                    width = b-a
                    total += width
                    overlap = sum(max(0, min(b, ke+pad)-max(a, ks-pad)) for ks, ke in compute_kernels)
                    outside += max(0, width-overlap)
                leakage[str(pad)] = outside/total if total else None
            row["tensor_hot_time_outside_compute_kernels"] = leakage
            row["excluded_samples"] = timeline.meta.get("excluded_samples", [])
            report["runs"].append(row)
            print(json.dumps(row), flush=True)
    finally:
        tracer.close()
        sampler.close()
        (out / "report.json").write_text(json.dumps(report, indent=2))
    assert all(r["samples"] > 0 and r["kernels"] >= 24 and not r["overflow"]
               and r["same_clock_bounds"] for r in report["runs"]), report
    assert {"dram_read_pct", "dram_write_pct", "sm_active_pct", "tensor_pct"} <= {
        label for label, _ in sampler.metrics}, report["metrics"]
    assert report["stamp_clock"]["consistent"], report["stamp_clock"]
    for row in report["runs"]:
        compute, memory = [p["kernel_mean_pct"] for p in row["phases"]]
        assert compute["tensor_pct"]["mean"] > memory["tensor_pct"]["mean"] + 10, row
        assert memory["dram_read_pct"]["mean"] > compute["dram_read_pct"]["mean"] + 10, row
        leakage = row["tensor_hot_time_outside_compute_kernels"]["2000"]
        assert leakage is not None and leakage < .01, row
    print("PM_ACTIVITY_SAME_CLOCK_BOUNDS_PASS")


if __name__ == "__main__":
    main()

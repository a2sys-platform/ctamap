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
    sampler = PmSampler(args.device, interval_ns=2000)
    tracer = KernelTracer()
    report = {"device": args.device, "gpu": torch.cuda.get_device_name(),
              "metrics": sampler.metrics, "alignment": "unmodified CUPTI timestamps", "runs": []}
    try:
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
            for phase in phases:
                phase["mean_pct"] = dict(zip(timeline.labels, timeline.mean_in(
                    phase["begin_ns"] - begin, phase["end_ns"] - begin, base_ns=begin)))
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
    print("PM_ACTIVITY_SAME_CLOCK_BOUNDS_PASS")


if __name__ == "__main__":
    main()

"""Example 1: map a three-kernel step on one GPU.

    python examples/01_producer_consumer/run.py --out out/ex1 [--counters]

Passes (docs/collecting.md, "separate passes"):
  U  unstamped normal builds + CUPTI kernel tracing: the decision numbers (step and kernel durations)
  S  pc_kernel and reduce_kernel stamped, scale_kernel normal (selective stamping) + CUPTI: the map
  C  (--counters) unstamped + CUPTI + PM sampling: counter strips, aligned onto pass S through kernel boundaries
Writes map.json.gz, map.html, map.png, trace.json (Perfetto), summary.txt / summary.json, report.json.
Needs: torch, cuda-python, cupti-python (and a C++ compiler + CUPTI headers for --counters).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))

from ctamap import Graph, Slot  # noqa: E402
from ctamap import align, codegen, cupti, perturb  # noqa: E402
from ctamap import mapjson, perfetto, summary  # noqa: E402
from ctamap.build import strip_private  # noqa: E402
from ctamap.nvrtc import Kernel, f32, i32, ptr, u64  # noqa: E402
from ctamap.session import Session  # noqa: E402

TILE_ROWS, K = 16, 256
PC_WARPS, RED_WARPS = 5, 2


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out/ex1")
    ap.add_argument("--ctas", type=int, default=264)
    ap.add_argument("--tiles", type=int, default=8)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--pre-iters", type=int, default=2000)
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--counters", action="store_true", help="PM sampling pass (needs CUPTI headers + g++)")
    ap.add_argument("--interval-ns", type=int, default=2000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    import torch

    torch.cuda.init()
    dev = torch.device("cuda:0")
    torch.zeros(1, device=dev)
    report: dict = {"gpu": torch.cuda.get_device_name(0), "args": vars(a)}
    src = open(os.path.join(HERE, "kernels.cu")).read()

    # ---------------------------------------------------------------- builds + code-generation checks
    scale = Kernel.build(src, "scale_kernel")
    pc_n, pc_s = Kernel.build(src, "pc_kernel"), Kernel.build(src, "pc_kernel", True, warps=PC_WARPS)
    rd_n, rd_s = Kernel.build(src, "reduce_kernel"), Kernel.build(src, "reduce_kernel", True, warps=RED_WARPS)
    cg = {"pc": codegen.compare(pc_n.attrs(160), pc_s.attrs(160)),
          "reduce": codegen.compare(rd_n.attrs(256), rd_s.attrs(256))}
    report["codegen"] = cg
    report["off_identity"] = codegen.off_identity(src, ["scale_kernel", "pc_kernel", "reduce_kernel"])
    print("codegen", json.dumps(cg), "\noff build == stripped source:", report["off_identity"]["identical"],
          flush=True)

    # ---------------------------------------------------------------- data
    rows = a.ctas * a.tiles * TILE_ROWS
    x = torch.randn(rows * K, device=dev)
    w = torch.randn(K, device=dev)
    y = torch.zeros(rows, device=dev)
    red_ctas = 132
    part = torch.zeros(red_ctas, device=dev)
    sess = Session([Slot("scale", kind="elementwise", grid=(264,), stamped=False),
                    Slot("pc", kind="gemv_ws", grid=(a.ctas,), warps=PC_WARPS, phases=("load", "compute", "first_full",
                                                                                       "mainloop"),
                         roles=("loader", "consumer"),
                         flow={"parallel": [[["loader", "waited", "end"],
                                             ["consumer", "first_full", "mainloop"]]]}),
                    Slot("reduce", kind="reduce", grid=(red_ctas,), warps=RED_WARPS)], device=dev)
    launches = [("scale", "scale_kernel"), ("pc", "pc_kernel"), ("reduce", "reduce_kernel")]
    stream = torch.cuda.current_stream().cuda_stream

    def step(stamped: bool) -> None:
        scale.launch((264,), (256,), [ptr(x), u64(x.numel()), f32(1.0)], stream)
        if stamped:
            pc_s.launch((a.ctas,), (160,), [ptr(x), ptr(w), ptr(y), i32(a.tiles), i32(a.iters), ptr(sess.ptr("pc"))],
                        stream, pdl=True)
            rd_s.launch((red_ctas,), (256,), [ptr(y), ptr(part), u64(rows), i32(a.pre_iters),
                                              ptr(sess.ptr("reduce"))], stream, pdl=True)
        else:
            pc_n.launch((a.ctas,), (160,), [ptr(x), ptr(w), ptr(y), i32(a.tiles), i32(a.iters)], stream, pdl=True)
            rd_n.launch((red_ctas,), (256,), [ptr(y), ptr(part), u64(rows), i32(a.pre_iters)], stream, pdl=True)

    tr = cupti.KernelTracer()
    # ---------------------------------------------------------------- pass U (unstamped: decides)
    for _ in range(5):
        step(False)
    torch.cuda.synchronize()
    tr.collect()
    for _ in range(a.reps):
        step(False)
    torch.cuda.synchronize()
    u_steps = cupti.match(tr.collect(), launches)
    # ---------------------------------------------------------------- pass S (stamped pc + reduce)
    for _ in range(5):
        step(True)
    torch.cuda.synchronize()
    tr.collect()
    for r in range(a.reps):
        if r == a.reps - 1:
            torch.cuda.synchronize()
            sess.zero()
        step(True)
    torch.cuda.synchronize()
    raw = sess.raw()
    s_steps = cupti.match(tr.collect(), launches)
    order = [n for n, _ in launches]
    pert = perturb.compare(cupti.durations(u_steps), cupti.durations(s_steps), cupti.step_spans(u_steps),
                           cupti.step_spans(s_steps), stamped_kernels=["pc", "reduce"], codegen=cg,
                           own_unstamped=cupti.own_durations(u_steps, order),
                           own_stamped=cupti.own_durations(s_steps, order))
    report["perturbation"] = pert
    print("perturbation", json.dumps(pert["step"]), pert["flagged"], flush=True)
    last = s_steps[-1]

    # ---------------------------------------------------------------- pass C (counters on unstamped steps)
    counters = None
    if a.counters:
        try:
            from ctamap import counters as PM

            t0 = time.time()
            s = PM.PmSampler(0, interval_ns=a.interval_ns)  # open first (seconds), start right before the work
            report["pm_open_s"] = round(time.time() - t0, 2)
            tr.collect()
            torch.cuda.synchronize()
            s.start()
            for _ in range(8):
                step(False)
            torch.cuda.synchronize()
            tl = s.stop()
            s.close()
            c_steps = cupti.match(tr.collect(), launches)
            report["pm_samples"] = len(tl)
            report["pm_overflow"] = tl.overflow
            # PM clock -> CUPTI clock (correlation with kernel occupancy), then pass C -> pass S kernel warp
            base = min(st[k][0] for st in c_steps for k in st)
            ivs = [(float(st[k][0] - base), float(st[k][1] - base)) for st in c_steps for k in st]
            pm = align.pm_to_kernels(tl, ivs, base_ns=base)
            c4 = c_steps[len(c_steps) // 2]
            m0 = sess.build(raw=raw, cupti=last)  # the map's own times (CUPTI-only kernels placed) for the warp
            dst = {n["name"]: (1000.0 * min(r[2] for r in n["ctas"]), 1000.0 * max(r[5] for r in n["ctas"]))
                   for n in m0["nodes"] if n["ctas"]}
            src_iv = {k: (float(v[0] - base), float(v[1] - base)) for k, v in c4.items() if k in dst}
            warp = align.kernel_warp(src_iv, dst)
            span = max(e for _, e in dst.values())
            counters = align.strips_on_map(tl, warp, base, span, pm_offset_ns=pm["offset_ns"] - 0.0)
            counters["alignment"] = {"pm_to_cupti": pm, "kernel_warp": {k: v for k, v in warp.items()
                                                                        if k != "points"}}
            report["counters_alignment"] = counters["alignment"]
        except Exception:  # noqa: BLE001
            report["counters_error"] = traceback.format_exc()[-2000:]
            print(report["counters_error"], flush=True)
    tr.close()

    # ---------------------------------------------------------------- the map
    g = Graph.chain(sess.layout.names, programmatic=["pc", "reduce"])
    m = sess.build(graph=g, raw=raw, cupti=last, counters=counters, perturbation=pert,
                   meta={"example": "01_producer_consumer", "gpu": report["gpu"], "ctas": a.ctas, "tiles": a.tiles})
    m = strip_private(m)
    errs = mapjson.validate(m)
    report["validate"] = errs
    mapjson.save(m, os.path.join(a.out, "map.json.gz"))
    from ctamap.view import render_html

    with open(os.path.join(a.out, "map.html"), "w") as f:
        f.write(render_html(m, title="ctamap example 1: producer/consumer step on one GPU"))
    perfetto.save(m, os.path.join(a.out, "trace.json"))
    with open(os.path.join(a.out, "summary.txt"), "w") as f:
        f.write(summary.summary(m) + "\n")
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        f.write(summary.summary(m, fmt="json") + "\n")
    try:
        from ctamap.png import matplotlib_png

        matplotlib_png(m, os.path.join(a.out, "map.png"), title="ctamap example 1")
    except Exception as ex:  # noqa: BLE001
        report["png_error"] = repr(ex)
    report["path_us"] = m["span_us"]
    report["totals_us"] = m["totals_us"]
    report["missing_records"] = m["missing_records"]
    with open(os.path.join(a.out, "report.json"), "w") as f:
        json.dump(report, f, indent=1, default=str)
    print(summary.summary(m))
    ok = (not errs and m["missing_records"] == 0 and report["off_identity"]["identical"]
          and all(v["ok"] for v in cg.values()))
    print("EX1_OK" if ok else "EX1_FAIL", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

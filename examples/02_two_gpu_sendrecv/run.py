"""Example 2: two GPUs, one exchange kernel each, clocks aligned from the matched sends / receives.

    python examples/02_two_gpu_sendrecv/run.py --out out/ex2

The local work is heavier on GPU 0 for even CTAs and on GPU 1 for odd CTAs (``--skew``), so on every CTA one GPU waits
for the other: both directions give pairs whose receiver was already waiting (the only valid ones), and the map shows
the waits as late ``arrive`` marks.
Writes map_rank0/1.json.gz + .html, trace_rank0.json, summary_rank0.txt, report.json.
Needs: torch, cuda-python, cupti-python, two GPUs with peer access.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))

from ctamap import Graph, Slot  # noqa: E402
from ctamap import codegen, cupti, perturb, mapjson, perfetto, summary  # noqa: E402
from ctamap.build import build_maps, strip_private  # noqa: E402
from ctamap.nvrtc import Kernel, _ck, i32, ptr  # noqa: E402
from ctamap.session import Session  # noqa: E402
from ctamap.view import render_html  # noqa: E402

WARPS, WORDS = 4, 32
PHASES = ("wait_start", "compute", "sent", "arrive0", "arrive1", "combine")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out/ex2")
    ap.add_argument("--ctas", type=int, default=16)
    ap.add_argument("--iters", type=int, default=4000)
    ap.add_argument("--skew", type=float, default=1.5,
                    help="the heavy side (GPU 0 on even CTAs, GPU 1 on odd CTAs) does this many times the work")
    ap.add_argument("--reps", type=int, default=20)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    import torch
    from cuda.bindings import driver as cu

    assert torch.cuda.device_count() >= 2, "needs two GPUs"
    _ck(cu.cuInit(0))
    ctx = {}
    for d in (0, 1):
        torch.zeros(1, device=f"cuda:{d}")
        dev = _ck(cu.cuDeviceGet(d))
        ctx[d] = _ck(cu.cuDevicePrimaryCtxRetain(dev))
    for d, p in ((0, 1), (1, 0)):
        _ck(cu.cuCtxSetCurrent(ctx[d]))
        r = cu.cuCtxEnablePeerAccess(ctx[p], 0)
        if int(r[0]) not in (0, int(cu.CUresult.CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED)):
            raise RuntimeError(f"peer access {d}->{p}: {r[0]}")
    src = open(os.path.join(HERE, "kernels.cu")).read()
    n_slots = a.ctas * WARPS
    K, x, out, pay, flag, sess, streams = {}, {}, {}, {}, {}, {}, {}
    for d in (0, 1):
        _ck(cu.cuCtxSetCurrent(ctx[d]))
        torch.cuda.set_device(d)
        K[d] = (Kernel.build(src, "exchange_kernel"), Kernel.build(src, "exchange_kernel", True, warps=WARPS))
        x[d] = torch.randn(n_slots * WORDS, device=f"cuda:{d}")
        out[d] = torch.zeros_like(x[d])
        pay[d] = torch.zeros_like(x[d])
        flag[d] = torch.zeros(n_slots, dtype=torch.int32, device=f"cuda:{d}")
        sess[d] = Session([Slot("exchange", kind="exchange", grid=(a.ctas,), warps=WARPS, phases=PHASES,
                                roles=("worker",))], device=f"cuda:{d}")
        streams[d] = torch.cuda.current_stream(d).cuda_stream
    report: dict = {"args": vars(a)}
    _ck(cu.cuCtxSetCurrent(ctx[0]))
    report["codegen"] = codegen.compare(K[0][0].attrs(WARPS * 32), K[0][1].attrs(WARPS * 32))
    report["off_identity"] = codegen.off_identity(src, ["exchange_kernel"])
    epoch = [0]

    def step(stamped: bool) -> None:
        epoch[0] += 1
        for d in (0, 1):
            p = 1 - d
            _ck(cu.cuCtxSetCurrent(ctx[d]))
            args = [ptr(x[d]), ptr(out[d]), ptr(pay[p]), ptr(flag[p]), ptr(pay[d]), ptr(flag[d]),
                    (epoch[0], ctypes.c_uint), i32(a.iters), i32(int(a.iters * a.skew)), i32(d), i32(p)]
            if stamped:
                args.append(ptr(sess[d].ptr("exchange")))
            K[d][1 if stamped else 0].launch((a.ctas,), (WARPS * 32,), args, streams[d])

    def sync():
        for d in (0, 1):
            torch.cuda.synchronize(d)

    tr = cupti.KernelTracer()
    launches = [("exchange", "exchange_kernel")]
    for _ in range(5):
        step(False)
    sync()
    tr.collect()
    for _ in range(a.reps):
        step(False)
    sync()
    recs = tr.collect()
    u = {d: cupti.match(recs, launches, device=d) for d in (0, 1)}
    for _ in range(5):
        step(True)
    sync()
    tr.collect()
    for r in range(a.reps):
        if r == a.reps - 1:
            sync()
            for d in (0, 1):
                sess[d].zero()
            sync()
        step(True)
    sync()
    recs = tr.collect()
    tr.close()
    s = {d: cupti.match(recs, launches, device=d) for d in (0, 1)}
    pert = {d: perturb.compare(cupti.durations(u[d]), cupti.durations(s[d]), cupti.step_spans(u[d]),
                               cupti.step_spans(s[d]), stamped_kernels=["exchange"],
                               codegen={"exchange": report["codegen"]}) for d in (0, 1)}
    per_rank = {d: (sess[d].layout, sess[d].raw()) for d in (0, 1)}
    g = Graph.chain(["exchange"])
    maps = build_maps(per_rank, g, send_phase="sent", recv_phase="arrive{src}",
                      meta={"example": "02_two_gpu_sendrecv", "gpu": torch.cuda.get_device_name(0)},
                      perturbation=pert)
    report["clock"] = maps[0]["clock"]
    report["skew"] = maps[0].get("skew")
    report["perturbation"] = {d: pert[d]["step"] for d in pert}
    ok = report["off_identity"]["identical"] and report["codegen"]["ok"]
    for d, m in maps.items():
        m = strip_private(m)
        errs = mapjson.validate(m)
        ok = ok and not errs and m["missing_records"] == 0
        mapjson.save(m, os.path.join(a.out, f"map_rank{d}.json.gz"))
        with open(os.path.join(a.out, f"map_rank{d}.html"), "w") as f:
            f.write(render_html(m, title=f"ctamap example 2: GPU {d} of 2 (send/recv, clocks aligned)"))
        perfetto.save(m, os.path.join(a.out, f"trace_rank{d}.json"))
        with open(os.path.join(a.out, f"summary_rank{d}.txt"), "w") as f:
            f.write(summary.summary(m) + "\n")
        with open(os.path.join(a.out, f"summary_rank{d}.json"), "w") as f:
            f.write(summary.summary(m, fmt="json") + "\n")
    c = report["clock"]
    ok = ok and c.get("latency_ns") is not None and c.get("recv_before_send") == 0
    report["ok"] = bool(ok)
    with open(os.path.join(a.out, "report.json"), "w") as f:
        json.dump(report, f, indent=1, default=str)
    print(json.dumps({k: c.get(k) for k in ("offset_ns", "latency_ns", "residual_mad_ns", "pairs",
                                            "recv_before_send", "max_diff_vs_pairwise_ns")}))
    print(summary.summary(strip_private(maps[0])))
    print("EX2_OK" if ok else "EX2_FAIL", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

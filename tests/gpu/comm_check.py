"""GPU checks of the communication marks (docs/instrumenting-kernels.md "Communication kernels"), one process, 2-8 GPUs
with peer access (tests/gpu/comm_kernels.cu). Prints ==COMM lines, writes <out>/comm_check.json; COMM_OK / COMM_FAIL.

  python tests/gpu/comm_check.py OUT [overhead,attrib] [--gpus N] [--chunks C] [--k K] [--reps R]

overhead  Per GPU a CUDA graph of K ops, each a spinning producer (``--prod-ns``) then the all-reduce, PDL between them;
          the all-reduce built normal / comm (sent + received outside the poll loop) / perpeer (the older per-peer
          arrive marks inside the poll loop, plus sent + received). Per op µs = replay time / K, max over GPUs, median
          of rounds (builds interleaved, order reversed every other round). overhead = build - normal.
attrib    The stamped (comm) graph with GPU ``--late`` producer spinning ``--delay-ns`` longer in front of every other
          all-reduce (even ops), and without a delay. One replay's records of every GPU -> build_maps: the clock fit
          from sent / received alone, then per all-reduce the late GPU and the wait split. Checks: delayed ops name
          GPU --late with late_us ~ the delay and skew ~ the delay on the other GPUs; undelayed ops and the no-delay
          run have skew below 25 % of the wait (the rest transit + poll). The per-peer build's legacy fit (per-peer
          pairs) is reported next to it on the same scenario.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))

from ctamap import Graph, Slot  # noqa: E402
from ctamap import clocks as C  # noqa: E402
from ctamap.build import build_maps, strip_private  # noqa: E402
from ctamap.nvrtc import Kernel, _ck, i32, ptr  # noqa: E402
from ctamap.record import parse  # noqa: E402
from ctamap.session import Session  # noqa: E402

SRC = os.path.join(HERE, "comm_kernels.cu")
WARPS = 2
PHASES = ("sent", "received") + tuple(f"arrive{i}" for i in range(8))


def emit(rec, f=None):
    print("==COMM " + json.dumps(rec, default=str), flush=True)
    if f is not None:
        f.write(json.dumps(rec, default=str) + "\n")
        f.flush()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("steps", nargs="?", default="overhead,attrib")
    ap.add_argument("--gpus", type=int, default=0)
    ap.add_argument("--chunks", default="640,3840,5120", help="chunks (8-byte words per GPU) per all-reduce: T1/T6/T8 of H=5120 at 8 values per chunk")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--prod-ns", type=int, default=3000)
    ap.add_argument("--late", type=int, default=1)
    ap.add_argument("--delay-ns", type=int, default=2000)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    outf = open(os.path.join(a.out, "comm_check.jsonl"), "w")
    import torch
    from cuda.bindings import driver as cu

    G = a.gpus or min(8, torch.cuda.device_count())
    assert G >= 2, "needs two GPUs"
    _ck(cu.cuInit(0))
    ctx = {}
    for d in range(G):
        torch.zeros(1, device=f"cuda:{d}")
        ctx[d] = _ck(cu.cuDevicePrimaryCtxRetain(_ck(cu.cuDeviceGet(d))))
    for d in range(G):
        _ck(cu.cuCtxSetCurrent(ctx[d]))
        for p in range(G):
            if p != d:
                r = cu.cuCtxEnablePeerAccess(ctx[p], 0)
                if int(r[0]) not in (0, int(cu.CUresult.CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED)):
                    raise RuntimeError(f"peer access {d}->{p}: {r[0]}")
    src = open(SRC).read()
    builds = ("normal", "comm", "perpeer")
    K = a.k
    maxc = max(int(c) for c in a.chunks.split(","))
    kern, bufs, streams = {}, {}, {}
    for d in range(G):
        _ck(cu.cuCtxSetCurrent(ctx[d]))
        torch.cuda.set_device(d)
        kern[d] = {"normal": Kernel.build(src, "ar_k"), "comm": Kernel.build(src, "ar_k", True, WARPS),
                   "perpeer": Kernel.build(src, "ar_k", True, WARPS, defines=["PERPEER=1"]),
                   "prod": Kernel.build(src, "prod_k"), "bump": Kernel.build(src, "bump_k")}
        bufs[d] = {"x": torch.zeros(maxc, device=f"cuda:{d}"), "out": torch.zeros(maxc, device=f"cuda:{d}"),
                   "mine": torch.zeros(2 * 8 * maxc, dtype=torch.int64, device=f"cuda:{d}"),
                   "ep": torch.zeros(1, dtype=torch.int32, device=f"cuda:{d}"),
                   "err": torch.zeros(1, dtype=torch.int32, device=f"cuda:{d}")}
        streams[d] = torch.cuda.Stream(device=d)
    for d in range(G):
        bufs[d]["peers"] = torch.tensor([bufs[p]["mine"].data_ptr() for p in range(G)], dtype=torch.int64,
                                        device=f"cuda:{d}")
    report = {"gpus": G, "args": vars(a), "overhead": [], "attrib": []}

    def session(d, chunks):
        ctas = -(-chunks // 64)
        return Session([Slot(f"ar{k}", kind="ar", grid=(ctas,), warps=WARPS, phases=PHASES) for k in range(K)],
                       device=f"cuda:{d}")

    def capture(build, chunks, delay=None, sess=None):
        """Per GPU a graph: bump, then K x (prod, ar). delay: {gpu: ns} added to even ops' producers."""
        ctas = -(-chunks // 64)
        graphs = {}
        for d in range(G):
            _ck(cu.cuCtxSetCurrent(ctx[d]))
            torch.cuda.set_device(d)
            g = torch.cuda.CUDAGraph()
            b = bufs[d]
            with torch.cuda.graph(g, stream=streams[d]):
                s = streams[d].cuda_stream
                kern[d]["bump"].launch((1,), (32,), [ptr(b["ep"]), i32(K)], s)
                for k in range(K):
                    ns = a.prod_ns + ((delay or {}).get(d, 0) if k % 2 == 0 else 0)
                    kern[d]["prod"].launch((132,), (256,), [ptr(b["x"]), i32(chunks), (ns, ctypes.c_longlong),
                                                           i32(k + d)], s, pdl=True)
                    args = [ptr(b["x"]), ptr(b["out"]), ptr(b["peers"]), ptr(b["mine"]), ptr(b["ep"]), ptr(b["err"]),
                            i32(d), i32(G), i32(chunks), i32(k), i32(K)]
                    if build != "normal":
                        args.append(ptr(sess[d].ptr(f"ar{k}")))
                    kern[d][build].launch((ctas,), (64,), args, s, pdl=True)
            graphs[d] = g
        return graphs

    def replay(graphs, n):
        ev = {}
        for d in range(G):
            torch.cuda.set_device(d)
            ev[d] = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            ev[d][0].record(streams[d])
        for _ in range(n):
            for d in range(G):
                torch.cuda.set_device(d)
                with torch.cuda.stream(streams[d]):  # replay on the stream the events time
                    graphs[d].replay()
        for d in range(G):
            ev[d][1].record(streams[d])
        for d in range(G):
            torch.cuda.synchronize(d)
        return max(ev[d][0].elapsed_time(ev[d][1]) for d in range(G)) * 1e3 / n / K

    def errs():
        return sum(int(bufs[d]["err"].item()) for d in range(G))

    ok = True
    steps = set(a.steps.split(","))
    if "overhead" in steps:
        for chunks in [int(c) for c in a.chunks.split(",")]:
            sess = {d: session(d, chunks) for d in range(G)}
            gr = {b: capture(b, chunks, sess=sess if b != "normal" else None) for b in builds}
            for b in builds:
                replay(gr[b], 5)
            rows = {b: [] for b in builds}
            for rnd in range(a.rounds):
                for b in (builds if rnd % 2 == 0 else builds[::-1]):
                    rows[b].append(replay(gr[b], a.reps))
            med = {b: statistics.median(v) for b, v in rows.items()}
            rec = {"check": "overhead", "chunks": chunks, "us_per_op": {b: round(v, 3) for b, v in med.items()},
                   "overhead_us": {b: round(med[b] - med["normal"], 3) for b in builds if b != "normal"},
                   "rounds": {b: [round(x, 3) for x in v] for b, v in rows.items()}, "spin_errors": errs()}
            oc, op = med["comm"] - med["normal"], med["perpeer"] - med["normal"]
            rec["perpeer_over_comm"] = round(op / oc, 2) if oc > 0 else "comm<=normal"
            ok = ok and rec["spin_errors"] == 0
            emit(rec, outf)
            report["overhead"].append(rec)
    if "attrib" in steps:
        chunks = int(a.chunks.split(",")[min(1, len(a.chunks.split(",")) - 1)])
        names = [f"ar{k}" for k in range(K)]
        for case, delay in (("delay", {a.late: a.delay_ns}), ("none", {})):
            for b in ("comm", "perpeer"):
                sess = {d: session(d, chunks) for d in range(G)}
                gr = capture(b, chunks, delay, sess)
                replay(gr, 5)
                for d in range(G):
                    torch.cuda.set_device(d)
                    sess[d].zero()
                    torch.cuda.synchronize(d)
                replay(gr, 1)
                per_rank = {d: (sess[d].layout, sess[d].raw()) for d in range(G)}
                if b == "comm":
                    maps = build_maps(per_rank, Graph.chain(names), meta={"test": "comm_check", "case": case})
                else:  # the older per-peer instrumentation, read the older way (per-peer pairs)
                    sets = {d: parse(raw, lay) for d, (lay, raw) in per_rank.items()}
                    pairs = C.pairs_from_phases(sets, "sent", "arrive{src}")
                    maps = build_maps(per_rank, Graph.chain(names), pairs=pairs,
                                      meta={"test": "comm_check", "case": case, "build": "perpeer"})
                m0 = strip_private(maps[0])
                rec = {"check": "attribution", "case": case, "build": b, "chunks": chunks,
                       "late_true": a.late if delay else None, "delay_us": a.delay_ns / 1000.0 if delay else 0.0,
                       "clock": {k: m0.get("clock", {}).get(k) for k in ("latency_ns", "residual_mad_ns", "pairs",
                                                                           "last_rank_agree", "offset_ns")},
                       "spin_errors": errs()}
                if b == "comm":
                    sk = {x["node"]: x for x in m0.get("skew", [])}
                    for par, label in ((0, "delayed"), (1, "undelayed")):
                        xs = [sk[f"ar{k}"] for k in range(K) if k % 2 == par and f"ar{k}" in sk]
                        if not xs:
                            continue
                        lr = [x["late_rank"] for x in xs]
                        skew_other = [x["skew_us"] for x in xs]
                        rec[label] = {"n": len(xs), "late_rank_counts": {str(r): lr.count(r) for r in sorted(set(lr))},
                                      "late_us_med": round(statistics.median(x["late_us"] for x in xs), 3),
                                      "rank0_skew_us_med": round(statistics.median(skew_other), 3),
                                      "rank0_transit_us_med": round(statistics.median(x["handoff_us"] for x in xs), 3),
                                      "rank0_wait_us_med": round(statistics.median(x["wait_us"] for x in xs), 3)}
                    tot = m0.get("totals_us", {})
                    rec["path_totals_rank0"] = {k: tot.get(k) for k in ("work", "handoff", "skew")}
                    if delay:
                        dl = rec.get("delayed", {})
                        good = (dl.get("late_rank_counts", {}).get(str(a.late), 0) >= 0.8 * dl.get("n", 1)
                                and abs((dl.get("late_us_med") or 0) - a.delay_ns / 1000.0) < 0.35 * a.delay_ns / 1000.0
                                and (a.late == 0 or abs(dl.get("rank0_skew_us_med", 0) - a.delay_ns / 1000.0)
                                     < 0.35 * a.delay_ns / 1000.0))
                        ud = rec.get("undelayed", {})
                        good = good and ud.get("rank0_skew_us_med", 9) < 0.25 * max(ud.get("rank0_wait_us_med", 0), 1e-9)
                    else:
                        al = [rec.get(x, {}) for x in ("delayed", "undelayed")]
                        good = all(x.get("rank0_skew_us_med", 9) < 0.25 * max(x.get("rank0_wait_us_med", 0), 1e-9)
                                   for x in al if x)
                    rec["ok"] = bool(good)
                    ok = ok and good
                else:
                    rec["legacy_skew"] = [{k: x.get(k) for k in ("node", "last_rank", "spread_us")}
                                          for x in (m0.get("skew") or [])][:K]
                ok = ok and rec["spin_errors"] == 0
                emit(rec, outf)
                report["attrib"].append(rec)
    report["ok"] = bool(ok)
    with open(os.path.join(a.out, "comm_check.json"), "w") as f:
        json.dump(report, f, indent=1, default=str)
    print("COMM_OK" if ok else "COMM_FAIL", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

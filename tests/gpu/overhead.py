"""Stamp overhead on H100, measured (docs/instrumenting-kernels.md "Overhead model" quotes these numbers).

Example 1's step (scale -> pc_kernel -> reduce) with pc_kernel built as:
  normal | L1 (start/waited/end) | L1-t1 (%globaltimer at start only) | L2 (+ roles) | L3 (+ 4 named phases,
  FIRST/ACC in the tile loop; register record, one store per warp at the end) | L3-t1 | L3-noacc (the ACC marks
  removed) | L3-if (ACC on every 4th tile, FIRST as a t == 0 guard: marks run only on those passes) | L3-direct (the
  same marks as L3, each also stored to global memory at once: the older design, one store per mark per warp, i.e. per
  loop iteration for marks in loops)
and reduce_kernel normal vs L1, plus both instrumented kernels at L1 or L3. scale_kernel remains at Level 0.
Variants are interleaved in rounds to limit drift; per variant: pc's own time (end -
max(start, scale end)) and the step span, medians over all reps, from CUPTI. Also the cost of the tools themselves:
the unstamped step by CUDA events without CUPTI and with CUPTI activity tracing. Prints a table and OVERHEAD_OK."""
import json
import os
import sys
from statistics import median
from time import perf_counter_ns

HERE = os.path.dirname(os.path.abspath(__file__))
if not os.environ.get("CTAMAP_TEST_INSTALLED"):
    sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))

import torch  # noqa: E402

from ctamap import codegen, cupti  # noqa: E402
from ctamap.nvrtc import Kernel, f32, i32, ptr, u64  # noqa: E402

EX = os.path.join(HERE, "..", "..", "examples", "01_producer_consumer", "kernels.cu")
CTAS, TILES, TR, K = 264, 8, 16, 256


def pm_window(timeline, previous, reopened):
    meta = timeline.meta
    begin, end = meta["acquisition_begin_ns"], meta["acquisition_end_ns"]
    index = 1 if reopened or not previous else previous["acquisition_index"] + 1
    if meta["acquisition_index"] != index or ("sampler_setup_ns" in meta) != (index == 1):
        raise RuntimeError("PM session accounting mismatch")
    if previous and begin < previous["end_ns"]:
        raise RuntimeError("PM acquisition overlaps previous window")
    cursor = begin
    if len(timeline.t0) != len(timeline.t1):
        raise RuntimeError("PM sample timestamp count mismatch")
    for a, b in zip(timeline.t0, timeline.t1):
        if not cursor <= a < b <= end:
            raise RuntimeError("PM samples overlap or escape acquisition")
        cursor = b
    excluded = len(meta.get("excluded_samples", []))
    dropped = meta.get("dropped_samples", 0)
    if (timeline.overflow or not len(timeline)
            or meta["native_decode"]["raw_samples"] != len(timeline) + excluded + dropped):
        raise RuntimeError("PM overhead capture incomplete")
    return {"acquisition_index": index, "begin_ns": begin, "end_ns": end,
            "samples": len(timeline), "overflow": timeline.overflow,
            "excluded_samples": excluded, "dropped_samples": dropped,
            "native_decode": meta["native_decode"], "sampler_setup_ns": meta.get("sampler_setup_ns")}


def main(out_dir: str, iters: int = 200, rounds: int = 10, per: int = 20) -> int:
    fused = open(EX).read()
    src = fused.replace("CTAMAP_ACC_END_FIRST(load, first_full);",
                         "CTAMAP_ACC_END(load); CTAMAP_PHASE_FIRST(first_full);").replace(
        "CTAMAP_ACC_BEGIN_FIRST(compute, first_full);", "CTAMAP_PHASE_FIRST(first_full); CTAMAP_ACC_BEGIN(compute);")
    assert src.count("CTAMAP_PHASE_FIRST(first_full);") == 2
    local = "#define CTAMAP_LOCAL_HEADER 1\n" + fused
    torch.zeros(1, device="cuda")
    scale = Kernel.build(src, "scale_kernel")
    no_acc = src.replace("CTAMAP_ACC_BEGIN(load);", "").replace("CTAMAP_ACC_END(load);", "") \
        .replace("CTAMAP_ACC_BEGIN(compute);", "").replace("CTAMAP_ACC_END(compute);", "")
    coarse = no_acc.replace("CTAMAP_PHASE_FIRST(first_full);", "CTAMAP_PHASE_IF(first_full, t == 0);")
    first_guard = src.replace("CTAMAP_PHASE_FIRST(first_full);", "CTAMAP_PHASE_IF(first_full, t == 0);")
    # Before optimization: every FIRST call reads the clock even after its word is filled.
    legacy_first = src.replace("#include <ctamap/ctamap.cuh>", """#include <ctamap/ctamap.cuh>
#if CTAMAP
#undef CTAMAP_PHASE_FIRST
#define CTAMAP_PHASE_FIRST(name) CTAMAP_ON_(ctamap::keep_first(ctamap_buf, ctamap_s, 1 + (ctamap_ph_##name), ctamap::now(ctamap_buf)))
#endif
""")
    guarded = src  # Sampled ACC loses per-pass coverage; FIRST still records the same first boundary.
    for a_, b_ in (("CTAMAP_ACC_BEGIN(load);", "CTAMAP_ACC_BEGIN_IF(load, (t & 3) == 0);"),
                   ("CTAMAP_ACC_END(load);", "CTAMAP_ACC_END_IF(load, (t & 3) == 0);"),
                   ("CTAMAP_ACC_BEGIN(compute);", "CTAMAP_ACC_BEGIN_IF(compute, (t & 3) == 0);"),
                   ("CTAMAP_ACC_END(compute);", "CTAMAP_ACC_END_IF(compute, (t & 3) == 0);"),
                   ("CTAMAP_PHASE_FIRST(first_full);", "CTAMAP_PHASE_IF(first_full, t == 0);")):
        assert a_ in guarded
        guarded = guarded.replace(a_, b_)
    pcs = {"normal": Kernel.build(src, "pc_kernel"),
           "L1": Kernel.build(src, "pc_kernel", True, 5, defines=["CTAMAP_LEVEL=1"]),
           "L1-t1": Kernel.build(src, "pc_kernel", True, 5, defines=["CTAMAP_LEVEL=1", "CTAMAP_TIMER=1"]),
           "L2": Kernel.build(src, "pc_kernel", True, 5, defines=["CTAMAP_LEVEL=2"]),
           "L3": Kernel.build(src, "pc_kernel", True, 5),
           "L3-local": Kernel.build(local, "pc_kernel", True, 5),
           "L3-fused": Kernel.build(fused, "pc_kernel", True, 5),
           "L3-firstguard": Kernel.build(first_guard, "pc_kernel", True, 5),
           "L3-before": Kernel.build(legacy_first, "pc_kernel", True, 5),
           "L3-t1": Kernel.build(src, "pc_kernel", True, 5, defines=["CTAMAP_TIMER=1"]),
           "L3-noacc": Kernel.build(no_acc, "pc_kernel", True, 5),
           "L3-coarse": Kernel.build(coarse, "pc_kernel", True, 5),
           "L3-if": Kernel.build(guarded, "pc_kernel", True, 5),
           "L3-direct": Kernel.build(src, "pc_kernel", True, 5, defines=["CTAMAP_DIRECT=1"])}
    rds = {"normal": Kernel.build(src, "reduce_kernel"),
           "L1": Kernel.build(src, "reduce_kernel", True, 2, defines=["CTAMAP_LEVEL=1"]),
           "L3": Kernel.build(src, "reduce_kernel", True, 2),
           "L1-t1": Kernel.build(src, "reduce_kernel", True, 2, defines=["CTAMAP_TIMER=1"]),
           "L1-w1": Kernel.build(src, "reduce_kernel", True, 1)}
    cg = {k: codegen.compare(pcs["normal"].attrs(160), v.attrs(160)) for k, v in pcs.items() if k != "normal"}
    for k in ("L1", "L1-t1", "L1-w1"):
        cg[f"reduce {k}"] = codegen.compare(rds["normal"].attrs(256), rds[k].attrs(256))
    for name, change in cg.items():
        assert not change["smem_changed"], (name, change["static_smem"])
    rows = CTAS * TILES * TR
    x = torch.randn(rows * K, device="cuda")
    w = torch.randn(K, device="cuda")
    y = torch.zeros(rows, device="cuda")
    part = torch.zeros(132, device="cuda")
    buf = torch.zeros(CTAS * (16 + 5 * 32) + 132 * (16 + 2 * 32) + 64, dtype=torch.int64, device="cuda")
    pbuf, rbuf = buf.data_ptr(), buf.data_ptr() + 8 * CTAS * (16 + 5 * 32)
    st = torch.cuda.current_stream().cuda_stream

    def step(pv: str, rv: str = "normal") -> None:
        scale.launch((264,), (256,), [ptr(x), u64(x.numel()), f32(1.0)], st)
        a = [ptr(x), ptr(w), ptr(y), i32(TILES), i32(iters)] + ([ptr(pbuf)] if pv != "normal" else [])
        pcs[pv].launch((CTAS,), (160,), a, st, pdl=True)
        b = [ptr(y), ptr(part), u64(rows), i32(2000)] + ([ptr(rbuf)] if rv != "normal" else [])
        rds[rv].launch((132,), (256,), b, st, pdl=True)

    # Validate the information retained by the full-detail candidates, outside the timed section.
    from ctamap.record import Layout, Slot, parse
    layout = Layout((Slot("pc", grid=(CTAS,), warps=5,
                          phases=("load", "compute", "first_full", "mainloop"), roles=("loader", "consumer")),))
    original_x = x.clone()
    records = {}
    expected_y = None
    first_errors = {}
    # Separate correctness builds add a first-pass reference immediately after FIRST.
    # Timed builds above retain exactly the original number of records.
    for name, source in (("L3", src), ("L3-local", local), ("L3-fused", fused),
                         ("L3-firstguard", first_guard), ("L3-before", legacy_first)):
        marked = source.replace("first_full, mainloop);", "first_full, mainloop, first_reference);")
        call = "CTAMAP_PHASE_IF(first_full, t == 0);" if name == "L3-firstguard" else "CTAMAP_PHASE_FIRST(first_full);"
        marked = marked.replace(call, call + " CTAMAP_PHASE_IF(first_reference, t == 0);")
        if name in ("L3-local", "L3-fused"):
            for boundary in ("CTAMAP_ACC_END_FIRST(load, first_full);", "CTAMAP_ACC_BEGIN_FIRST(compute, first_full);"):
                marked = marked.replace(boundary, boundary + " CTAMAP_PHASE_IF(first_reference, t == 0);")
        reference_kernel = Kernel.build(marked, "pc_kernel", True, 5)
        buf.zero_()
        reference_kernel.launch((CTAS,), (160,), [ptr(x), ptr(w), ptr(y), i32(TILES), i32(iters), ptr(pbuf)], st, pdl=True)
        torch.cuda.synchronize()
        reference_layout = Layout((Slot("pc", grid=(CTAS,), warps=5,
            phases=("load", "compute", "first_full", "mainloop", "first_reference")),))
        reference = parse(buf.cpu().tolist(), reference_layout)
        assert not reference.missing and len(reference.ctas[0]) == CTAS
        errors = [warp.t[8] - warp.t[6] for cta in reference.ctas[0] for warp in cta.warps]
        assert len(errors) == CTAS * 5 and min(errors) >= 0 and max(errors) < 2000, (name, min(errors), max(errors))
        first_errors[name] = max(errors)
    for pv in ("normal", "L3", "L3-local", "L3-fused", "L3-firstguard", "L3-before"):
        x.copy_(original_x)
        buf.zero_()
        step(pv)
        torch.cuda.synchronize()
        if expected_y is None:
            expected_y = y.clone()
        else:
            torch.testing.assert_close(y, expected_y, rtol=0, atol=0)
            stamps = parse(buf.cpu().tolist(), layout)
            assert not stamps.missing and len(stamps.ctas[0]) == CTAS
            for cta in stamps.ctas[0]:
                assert len(cta.warps) == 5
                for warp in cta.warps:
                    assert warp.t[0] <= warp.t[1] <= warp.t[6] <= warp.t[3]
                    assert len(warp.acc) == 1 and warp.acc[0][2] == TILES
                    assert warp.acc[0][1] > 0
                    if warp.warp != 4:
                        assert warp.t[6] <= warp.t[7] <= warp.t[3]
            records[pv] = {"ctas": CTAS, "warps": CTAS * 5, "acc_count_per_warp": TILES,
                           "missing": 0, "output_bitwise_equal": True,
                           "first_reference_max_error_ns": first_errors[pv]}
    del original_x, expected_y

    print(f"RECORDS_OK iters={iters}: {json.dumps(records)}", flush=True)

    # tools: events without and with CUPTI (unstamped)
    def ev_time(n=200, pv="normal", pm=None):
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        for _ in range(20):
            step(pv)
        if pm is not None:
            # Do not spend hardware buffer space on warmup or queued setup work.
            torch.cuda.synchronize()
            pm.start()
        e0.record()
        for _ in range(n):
            step(pv)
        e1.record()
        torch.cuda.synchronize()
        if pm is not None:
            pm.stop_sampling()
        return e0.elapsed_time(e1) * 1000.0 / n
    no_tracer = [ev_time() for _ in range(5)]
    tr = cupti.KernelTracer()
    with_tracer = [ev_time() for _ in range(5)]
    tr.collect()
    variants = [(p, "normal") for p in pcs] + [("normal", k) for k in ("L1", "L1-t1", "L1-w1")]
    variants += [("L1", "L1"), ("L3", "L3")]
    res = {f"{p}|{r}": {"own": [], "span": [], "reduce_own": []} for p, r in variants}
    order = ["scale", "pc", "reduce"]
    launches = [("scale", "scale_kernel"), ("pc", "pc_kernel"), ("reduce", "reduce_kernel")]
    for round_id in range(rounds):
        # Rotate and reverse to avoid assigning one variant a fixed thermal position.
        ordered = variants[round_id % len(variants):] + variants[:round_id % len(variants)]
        if round_id % 2:
            ordered = list(reversed(ordered))
        for p, r in ordered:
            for _ in range(5):
                step(p, r)
            torch.cuda.synchronize()
            tr.collect()
            for _ in range(per):
                step(p, r)
            torch.cuda.synchronize()
            steps = cupti.match(tr.collect(), launches)
            if len(steps) != per:
                raise RuntimeError(f"Incomplete trace for {p}|{r}: {len(steps)} of {per} steps")
            own = cupti.own_durations(steps, order)
            d = res[f"{p}|{r}"]
            d["own"] += own["pc"]
            d["reduce_own"] += own["reduce"]
            d["span"] += cupti.step_spans(steps)
    pm_overhead = None
    if os.environ.get("CTAMAP_PM_OVERHEAD") == "1":
        from ctamap.counters import PmSampler
        def open_pm():
            return PmSampler(0, interval_ns=2000, hw_buffer=1 << 30,
                             focus=os.environ.get("CTAMAP_PM_FOCUS", "tensor"))
        sampler = open_pm()
        pm_variants = ("normal", "L3-coarse", "L3-noacc", "L3", "L3-local", "L3-fused", "L3-firstguard", "L3-before")
        samples = {f"{pv}|pm={enabled}": [] for pv in pm_variants for enabled in (False, True)}
        captures = []
        try:
            for round_id in range(5):
                variants_pm = [(pv, enabled) for pv in pm_variants for enabled in (False, True)]
                if round_id % 2:
                    variants_pm.reverse()
                for pv, enabled in variants_pm:
                    for attempt in range(2):
                        duration = ev_time(n=20, pv=pv, pm=sampler if enabled else None)
                        if not enabled:
                            break
                        try:
                            read_start = perf_counter_ns()
                            timeline = sampler.read_samples()
                            read_ns = perf_counter_ns() - read_start
                            break
                        except RuntimeError as exc:
                            if attempt or "cuptiPmSamplingDecodeData" not in str(exc) or "CUPTI_ERROR_OUT_OF_MEMORY" not in str(exc):
                                raise
                            print(f"PM overflow: discarding {pv} and repeating with a fresh buffer", flush=True)
                            sampler.close()
                            tr.collect()
                            sampler = open_pm()
                    samples[f"{pv}|pm={enabled}"].append(duration)
                    if enabled:
                        window = pm_window(timeline, captures[-1] if captures else None, attempt)
                        captures.append({"variant": pv, "retries": attempt, "read_ns": read_ns, **window})
                    tr.collect()
        finally:
            sampler.close()
        base_event = median(samples["normal|pm=False"])
        pm_overhead = {"interval_ns": 2000, "events_us_per_step": samples, "captures": captures,
                       "control": "sampler open, sampling stopped",
                       "activity_tracing": True, "instrumented_kernel": "pc_kernel",
                       "summary": {name: {"median_us": median(values),
                                          "delta_pct": 100*(median(values)/base_event-1)}
                                   for name, values in samples.items()}}
    tr.close()
    base = res["normal|normal"]
    table = {}
    for k, d in res.items():
        o, s, ro = median(d["own"]), median(d["span"]), median(d["reduce_own"])
        table[k] = {"pc_own_us": round(o / 1000, 3), "pc_own_delta_pct": round(100 * (o / median(base["own"]) - 1), 2),
                    "reduce_own_us": round(ro / 1000, 3),
                    "reduce_own_delta_pct": round(100 * (ro / median(base["reduce_own"]) - 1), 2),
                    "step_us": round(s / 1000, 3), "step_delta_pct": round(100 * (s / median(base["span"]) - 1), 2),
                    "n": len(d["own"])}
    out = {"iters": iters, "table": table, "codegen": cg, "pm_overhead": pm_overhead, "record_validation": records,
           "scope": {"workload": "synthetic producer-consumer", "always_level0": ["scale_kernel"],
                     "instrumented": ["pc_kernel", "reduce_kernel"], "full_engine": False},
           "tools": {"step_us_events_no_cupti": round(median(no_tracer), 3),
                     "step_us_events_with_cupti": round(median(with_tracer), 3),
                     "cupti_tracing_delta_pct": round(100 * (median(with_tracer) / median(no_tracer) - 1), 2)}}
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"overhead_iters{iters}.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(f"iters={iters}  (pc own time = end - scale end; medians over {rounds * per} steps per variant)")
    print(f"{'variant (pc|reduce)':<22}{'pc own us':>10}{'d%':>8}{'red own':>9}{'d%':>8}{'step us':>9}{'d%':>8}  regs")
    for k, v in table.items():
        p = k.split("|")[0]
        rv = k.split("|")[1]
        regs = cg[p]["regs"] if p in cg else (cg[f"reduce {rv}"]["regs"] if rv != "normal" else "")
        print(f"{k:<22}{v['pc_own_us']:>10.3f}{v['pc_own_delta_pct']:>8.2f}{v['reduce_own_us']:>9.3f}"
              f"{v['reduce_own_delta_pct']:>8.2f}{v['step_us']:>9.3f}{v['step_delta_pct']:>8.2f}  {regs}")
    print("tools:", json.dumps(out["tools"]))
    print("OVERHEAD_OK")
    return 0


if __name__ == "__main__":
    o = sys.argv[1] if len(sys.argv) > 1 else "out/overhead"
    rc = 0
    for it in (int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "200,20").split(",")):
        rc |= main(o, it)
    sys.exit(rc)

"""Where Level 3 costs in a short K loop (templates/cuda/ws_gemm.cu) and what each alternative mark costs.

    python tests/gpu/acc_loop.py OUT [ROUNDS]

Builds the ws_gemm template (132 CTAs x 9 warps, 32 K tiles, cp.async copy into the freed stage) as: normal, L1, L2,
L3 as shipped (ACC on every 4th K tile), every tile, every 8th tile, no ACC; and v0.2's register-staged copy, where
the marks changed how the compiler batches the producer's loads (ACC on every tile +22 %; begin / end clock alone).
Interleaved rounds, CUPTI medians; registers; SASS of each build in OUT/sass; the ACC values recorded (CTA 0).
Writes OUT/acc_loop.json and prints a markdown table.
"""
import json
import os
import re
import subprocess
import sys
from statistics import median

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "..", "..")
sys.path.insert(0, os.path.join(REPO, "src"))
import torch  # noqa: E402

from ctamap import cupti  # noqa: E402
from ctamap.nvrtc import Kernel, compile_cubin, i32, ptr  # noqa: E402
from ctamap.record import Layout, Slot, parse  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else "out"
ROUNDS = int(sys.argv[2]) if len(sys.argv) > 2 else 12
PER = 30
os.makedirs(os.path.join(OUT, "sass"), exist_ok=True)

S = open(os.path.join(REPO, "templates/cuda/ws_gemm.cu")).read()
H = open(os.path.join(REPO, "src/ctamap/include/ctamap/ctamap.cuh")).read()
INC = "#include <ctamap/ctamap.cuh>"


def drop(src, *pats):
    return "\n".join(ln for ln in src.splitlines() if not any(p in ln for p in pats))


ACC_B = "#define CTAMAP_ACC_BEGIN(name) CTAMAP_ON_(ctamap::acc_begin(ctamap_s, 1 + (ctamap_ph_##name), ctamap::clk()))"
ACC_E = ("#define CTAMAP_ACC_END(name) CTAMAP_ON_(ctamap::acc_end(ctamap_buf, ctamap_s, 1 + (ctamap_ph_##name), "
         "ctamap::clk()))")
assert ACC_B in H and ACC_E in H


def every(src, n):
    """ACC on every n-th K tile (n = 1: every tile, plain ACC_BEGIN / ACC_END)."""
    out = src
    for nm in ("load", "mma"):
        for m in ("BEGIN", "END"):
            new = f"CTAMAP_ACC_{m}({nm});" if n == 1 else f"CTAMAP_ACC_{m}_IF({nm}, (k & {n - 1}) == 0);"
            out = out.replace(f"CTAMAP_ACC_{m}_IF({nm}, (k & 3) == 0);", new)
    return out


def clocks(src, b, e):
    """the ACC marks with their begin / end clock read replaced (0ll: no read)."""
    h = H.replace(ACC_B, ACC_B.replace("ctamap::clk()", b)).replace(ACC_E, ACC_E.replace("ctamap::clk()", e))
    return src.replace(INC, h)


# v0.2's template: a register-staged copy (every lane loads and stores its words); the compiler batches its global
# loads, and any mark in the loop (even one that never runs) changed that batching
CPA_COPY = """      for (int i = lane * 4; i < TILE; i += 128) {                          // cp.async.bulk + mbarrier instead
        const unsigned d = (unsigned)__cvta_generic_to_shared(&ring[s][i]);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(d), "l"(src + i) : "memory");
      }
      asm volatile("cp.async.commit_group;\\n\\tcp.async.wait_group 0;" ::: "memory");
"""
assert CPA_COPY in S, "template copy changed"
REG = S.replace(CPA_COPY, "      for (int i = lane; i < TILE; i += 32) ring[s][i] = src[i];\n")

VARIANTS = {  # label -> (stamped, source, defines)
    "normal": (False, S, []),
    "L1": (True, S, ["CTAMAP_LEVEL=1"]),
    "L2": (True, S, ["CTAMAP_LEVEL=2"]),
    "L3 (as shipped: ACC every 4th tile)": (True, S, []),
    "L3 ACC every tile": (True, every(S, 1), []),
    "L3 ACC every 8th tile": (True, every(S, 8), []),
    "L3 no ACC": (True, drop(S, "CTAMAP_ACC_"), []),
    "reg-copy normal": (False, REG, []),
    "reg-copy L1": (True, REG, ["CTAMAP_LEVEL=1"]),
    "reg-copy L3 ACC every tile": (True, every(REG, 1), []),
    "reg-copy L3 ACC every 4th tile": (True, REG, []),
    "reg-copy L3 no ACC": (True, drop(REG, "CTAMAP_ACC_"), []),
    "reg-copy L3 ACC begin clock only": (True, clocks(every(REG, 1), "ctamap::clk()", "0ll"), []),
    "reg-copy L3 ACC end clock only": (True, clocks(every(REG, 1), "0ll", "ctamap::clk()"), []),
}

KT, GRID, BLOCK, WARPS = 32, 132, 288, 9
dev = torch.device("cuda")
GA = torch.randn(GRID * KT * 1024, device=dev)
GC = torch.zeros(GRID * 256, device=dev)
NW = GRID * (16 + WARPS * 32) + 1024
SP = torch.zeros(NW, dtype=torch.int64, device=dev)
stream = torch.cuda.current_stream().cuda_stream

RESULT = {"gpu": torch.cuda.get_device_name(0), "rows": [], "sass": {}, "acc": {}, "errors": []}
ks = {}
for v, (st, src, d) in VARIANTS.items():
    try:
        ks[v] = Kernel.build(src, "ws_gemm", st, WARPS, defines=d)
        tag = re.sub(r"[^A-Za-z0-9]+", "_", v)
        cub, _ = compile_cubin(src, d + (["CTAMAP=1", f"CTAMAP_WARPS={WARPS}"] if st else []))
        p = os.path.join(OUT, "sass", f"{tag}.cubin")
        open(p, "wb").write(cub)
        sass = subprocess.run(["cuobjdump", "-sass", p], capture_output=True, text=True).stdout
        open(os.path.join(OUT, "sass", f"{tag}.sass"), "w").write(sass)
        ins = [ln for ln in sass.splitlines() if re.match(r"\s+/\*[0-9a-f]{4}\*/\s+(?!NOP|BRA 0x)", ln)]
        RESULT["sass"][v] = {"instructions": len(ins), "clock_reads": sum("SR_CLOCK" in ln for ln in ins),
                             "globaltimer_reads": sum("GLOBALTIMER" in ln for ln in ins)}
    except Exception as ex:  # noqa: BLE001
        RESULT["errors"].append(f"{v}: build: {ex!r}"[:600])
        print("BUILD FAIL", v, repr(ex)[:600], flush=True)


def launcher(k):
    return lambda: k.launch((GRID,), (BLOCK,), [ptr(GA), ptr(GC), i32(KT)] + ([ptr(SP)] if k.stamped else []), stream)


# the recorded ACC values of CTA 0 (producer warp 8, consumer warp 0) for every stamped build
slot = Slot("ws", grid=(GRID,), warps=WARPS, phases=("load", "mma", "first_k", "mainloop", "epilogue"),
            roles=("producer", "consumer"))
for v, k in ks.items():
    if not k.stamped:
        continue
    try:
        SP.zero_()
        launcher(k)()
        torch.cuda.synchronize()
        stp = parse(SP.cpu().tolist(), Layout((slot,)))
        cs = stp.ctas[0]
        c0 = cs[0]
        w = {x.warp: x for x in c0.warps}
        RESULT["acc"][v] = {"ctas": len(cs), "missing": len(stp.missing),
                            "producer_acc": [(a, round(ns, 1), n) for a, ns, n in w.get(8).acc] if w.get(8) else None,
                            "consumer_acc": [(a, round(ns, 1), n) for a, ns, n in w.get(0).acc] if w.get(0) else None,
                            "mean_cta_us": round(sum(c.e - c.s for c in cs) / len(cs) / 1000, 3)}
    except Exception as ex:  # noqa: BLE001
        RESULT["acc"][v] = {"error": repr(ex)[:300]}

tr = cupti.KernelTracer()
fns = {v: launcher(k) for v, k in ks.items()}
res = {v: [] for v in fns}
for _ in range(ROUNDS):
    for v, fn in fns.items():
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        tr.collect()
        for _ in range(PER):
            fn()
        torch.cuda.synchronize()
        res[v] += [(r.end - r.start) / 1000.0 for r in tr.collect() if "ws_gemm" in r.name]
med = {v: median(x) for v, x in res.items() if x}
base0 = med["normal"]
print(f"\nGPU {RESULT['gpu']}, ws_gemm {GRID} CTAs x {WARPS} warps, {KT} K tiles, {ROUNDS} rounds x {PER}\n")
print("| variant | µs | delta µs | delta % | regs | SASS instr | clock reads |")
print("|---|---|---|---|---|---|---|")
for v, m in med.items():
    base = med.get("reg-copy normal", base0) if v.startswith("reg-copy") else base0
    at = ks[v].attrs(BLOCK)
    row = {"variant": v, "us": round(m, 3), "delta_us": round(m - base, 3), "delta_pct": round(100 * (m / base - 1), 2),
           "regs": at.get("regs"), **RESULT["sass"].get(v, {})}
    RESULT["rows"].append(row)
    print(f"| {v} | {m:.3f} | {m - base:+.3f} | {100 * (m / base - 1):+.1f} % | {row['regs']} | "
          f"{row.get('instructions')} | {row.get('clock_reads')} |")
print()
for v, a in RESULT["acc"].items():
    print("acc", v, json.dumps(a))
json.dump(RESULT, open(os.path.join(OUT, "acc_loop.json"), "w"), indent=1)
print("errors:", RESULT["errors"])

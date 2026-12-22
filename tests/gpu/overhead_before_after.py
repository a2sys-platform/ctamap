"""Before / after stamp overhead on one GPU, same process, interleaved rounds (tests/gpu/overhead.py's method).

    python tests/gpu/overhead_before_after.py OUT [BEFORE]       (ROUNDS=16 in the environment for 16 rounds)

after = this tree's ctamap.cuh / ctamap.cute; before = BEFORE: a git ref of this repository (default v0.1.0) or a
directory holding its ctamap.cuh and cute.py. docs/overhead.md quotes the output.
Cases:
  ex1     example 1's step (scale -> pc -> reduce, PDL): pc own / reduce own / step, iters 200 and 20;
          pc at L1 / L2 / L3, reduce at L1 (+ MAIN)
  alone   tiny (264 CTAs x 8 warps, ~1.3 us) and every templates/cuda kernel launched alone back to back
  cute    CuTe DSL element-wise kernel with real work (L1, full) and the templates/cute kernels as written
Per variant: CUPTI median, regs, CTAs/SM; record checks (every CTA parsed, s <= w <= e, roles / phases / ACC seen);
example 1 maps built from both headers and compared (path totals by kind, CTA rows).
Writes OUT/bench.json and prints markdown tables.
"""
import ctypes
import importlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import traceback
from statistics import median

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("REPO", os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
import torch  # noqa: E402

from ctamap import Graph, cupti  # noqa: E402
from ctamap.build import build_map  # noqa: E402
from ctamap.nvrtc import Kernel, _ck, _cu, compile_cubin, f32, i32, ptr, u64  # noqa: E402
from ctamap.record import Layout, Slot, parse  # noqa: E402

try:
    import cutlass  # noqa: F401
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack
except Exception:  # noqa: BLE001
    cutlass = cute = from_dlpack = None

OUT = sys.argv[1] if len(sys.argv) > 1 else "out"
ROUNDS = int(os.environ.get("ROUNDS", "10"))
os.makedirs(os.path.join(OUT, "sass"), exist_ok=True)
BEFORE = sys.argv[2] if len(sys.argv) > 2 else "v0.1.0"


def before_file(name, path):
    if os.path.isdir(BEFORE):
        return open(os.path.join(BEFORE, name)).read()
    return subprocess.run(["git", "-C", REPO, "show", f"{BEFORE}:{path}"], check=True, capture_output=True,
                          text=True).stdout


OLD = before_file("ctamap.cuh", "src/ctamap/include/ctamap/ctamap.cuh")
INC = "#include <ctamap/ctamap.cuh>"
RESULT = {"gpu": None, "rows": [], "checks": [], "errors": [], "sass": {}, "maps": {}}


def rd(rel):
    return open(os.path.join(REPO, rel)).read()


def names(src, what):
    m = re.search(rf"^\s*CTAMAP_{what}\s*\(([^)]*)\)", src, re.M)
    return tuple(x.strip() for x in m.group(1).split(",")) if m else ()


def build(src, name, hdr, warps, level=None, extra=()):
    """hdr: 'normal' | 'before' | 'after'."""
    if hdr == "normal":
        return Kernel.build(src, name)
    if hdr == "before" and "CTAMAP_ACC_BEGIN_FIRST" not in OLD:
        src = src.replace("CTAMAP_ACC_END_FIRST(load, first_full);",
                          "CTAMAP_ACC_END(load); CTAMAP_PHASE_FIRST(first_full);").replace(
            "CTAMAP_ACC_BEGIN_FIRST(compute, first_full);", "CTAMAP_PHASE_FIRST(first_full); CTAMAP_ACC_BEGIN(compute);")
    s = src.replace(INC, OLD) if hdr == "before" else src
    d = ([f"CTAMAP_LEVEL={level}"] if level else []) + list(extra)
    return Kernel.build(s, name, True, warps, defines=d)


def variants_for(full_level, warps, more=True):
    """label -> (hdr, level, extra defines, warps)."""
    v = {"normal": ("normal", None, (), warps)}
    levels = [1] + ([2] if full_level >= 2 else []) + ([3] if full_level >= 3 else [])
    for L in levels:
        lv = None if L == full_level else L
        v[f"before L{L}"] = ("before", lv, (), warps)
        v[f"after L{L}"] = ("after", lv, (), warps)
    if more:
        F = f"L{full_level}"
        v["after L1 late"] = ("after", 1, ("CTAMAP_EARLY=0",), warps)
        if warps > 1:
            v["after L1 cta"] = ("after", 1, ("CTAMAP_GUARD=1",), 1)
        if full_level > 1:
            v[f"after {F} late"] = ("after", None, ("CTAMAP_EARLY=0",), warps)
    return v


def measure(fns, rounds, per, tr, pick):
    res = {v: {} for v in fns}
    for _ in range(rounds):
        for v, fn in fns.items():
            for _ in range(3):
                fn()
            torch.cuda.synchronize()
            tr.collect()
            for _ in range(per):
                fn()
            torch.cuda.synchronize()
            for key, vals in pick(tr.collect()).items():
                res[v].setdefault(key, []).extend(vals)
    return {v: {k: median(x) / 1000.0 for k, x in d.items() if x} for v, d in res.items()}


def check(raw, slot, label, case):
    """Parse one launch's records: every CTA present, ordered, roles / phases / ACC seen."""
    try:
        st = parse(raw, Layout((slot,)))
        cs = st.ctas[0]
        bad = sum(1 for c in cs if not (c.s <= c.w <= c.e))
        ws = [w for c in cs for w in c.warps]
        r = {"case": case, "variant": label, "ctas": len(cs), "expected": slot.ctas, "missing": len(st.missing),
             "bad_order": bad, "warps": len(ws), "roles_set": sum(1 for w in ws if w.role >= 0),
             "named_phases_seen": sum(1 for w in ws for t in w.t[4:] if t is not None),
             "acc": sum(len(w.acc) for w in ws), "acc_counts": sorted({n for w in ws for _, _, n in w.acc})[:6],
             "main": sum(1 for c in cs if c.m is not None), "sms": len({c.sm for c in cs}),
             "clock_ghz": round(st.clock_ghz, 3),
             "mean_cta_us": round(sum(c.e - c.s for c in cs) / max(1, len(cs)) / 1000, 3)}
    except Exception as ex:  # noqa: BLE001
        r = {"case": case, "variant": label, "error": repr(ex)[:300]}
    RESULT["checks"].append(r)
    print("check", json.dumps(r), flush=True)
    return r


def add_rows(case, pattern, med, ks, block, key, base_key="normal"):
    base = med["normal"][key]
    for v, d in med.items():
        k = ks.get(v)
        at = k.attrs(block) if k is not None else {}
        RESULT["rows"].append({"case": case, "pattern": pattern, "variant": v, "metric": key,
                               "us": round(d[key], 4), "unstamped_us": round(base, 4),
                               "delta_us": round(d[key] - base, 4), "delta_pct": round(100 * (d[key] / base - 1), 2),
                               "regs": at.get("regs"), "occupancy": at.get("occupancy")})


def sass_count(src, name, defines, tag):
    try:
        cub, _ = compile_cubin(src, defines)
        p = os.path.join(OUT, "sass", f"{tag}.cubin")
        open(p, "wb").write(cub)
        s = subprocess.run(["cuobjdump", "-sass", "-fun", name, p], capture_output=True, text=True).stdout
        open(os.path.join(OUT, "sass", f"{tag}.sass"), "w").write(s)
        RESULT["sass"][tag] = sum(1 for ln in s.splitlines() if re.match(r"\s+/\*[0-9a-f]{4}\*/\s+(?!NOP|BRA 0x)", ln))
    except Exception as ex:  # noqa: BLE001
        RESULT["sass"][tag] = repr(ex)[:200]


# ------------------------------------------------------------------------------------------------ example 1
EX1 = rd("examples/01_producer_consumer/kernels.cu")
CT, TI, TR, K = 264, 8, 16, 256


def ex1(tr, st):
    x = torch.randn(CT * TI * TR * K, device="cuda")
    wv = torch.randn(K, device="cuda")
    y = torch.zeros(CT * TI * TR, device="cuda")
    part = torch.zeros(132, device="cuda")
    pslot_w = 5
    buf = torch.zeros(CT * (16 + pslot_w * 32) + 132 * (16 + 8 * 32) + 64, dtype=torch.int64, device="cuda")
    pbuf, roff = buf.data_ptr(), CT * (16 + pslot_w * 32)
    rbuf = buf.data_ptr() + 8 * roff
    scale = Kernel.build(EX1, "scale_kernel")
    pv = variants_for(3, 5)
    rv = {k: v for k, v in variants_for(1, 2).items()}
    pcs = {k: build(EX1, "pc_kernel", h, w, lv, ex) for k, (h, lv, ex, w) in pv.items()}
    rds = {k: build(EX1, "reduce_kernel", h, w, lv, ex) for k, (h, lv, ex, w) in rv.items()}
    order = ["scale", "pc", "reduce"]
    launches = [("scale", "scale_kernel"), ("pc", "pc_kernel"), ("reduce", "reduce_kernel")]

    def step(pk, rk, iters):
        scale.launch((264,), (256,), [ptr(x), u64(x.numel()), f32(1.0)], st)
        pk.launch((CT,), (160,), [ptr(x), ptr(wv), ptr(y), i32(TI), i32(iters)] + ([ptr(pbuf)] if pk.stamped else []),
                  st, pdl=True)
        rk.launch((132,), (256,), [ptr(y), ptr(part), u64(y.numel()), i32(2000)] + ([ptr(rbuf)] if rk.stamped else []),
                  st, pdl=True)

    def pick(recs):
        steps = cupti.match(recs, launches)
        own = cupti.own_durations(steps, order)
        return {"pc_own": own.get("pc", []), "reduce_own": own.get("reduce", []), "step": cupti.step_spans(steps)}

    phases, roles = names(EX1, "PHASES"), names(EX1, "ROLES")
    for iters in (200, 20):
        fns = {f"pc {k}": (lambda k=k, iters=iters: step(pcs[k], rds["normal"], iters)) for k in pcs}
        fns.update({f"reduce {k}": (lambda k=k, iters=iters: step(pcs["normal"], rds[k], iters))
                    for k in rds if k != "normal"})
        med = measure(fns, ROUNDS, 20, tr, pick)
        med["normal"] = med["pc normal"]
        ks = {f"pc {k}": v for k, v in pcs.items()}
        pmed = {k[3:] if k.startswith("pc ") else k: v for k, v in med.items() if k.startswith("pc ") or k == "normal"}
        pmed["normal"] = med["pc normal"]
        add_rows(f"ex1 pc_kernel iters {iters}", "warp-specialized: 1 loader + 4 compute warps", pmed,
                 {k: pcs[k] for k in pcs}, 160, "pc_own")
        add_rows(f"ex1 step (pc varied) iters {iters}", "scale -> pc -> reduce", pmed, {k: pcs[k] for k in pcs}, 160,
                 "step")
        rmed = {k[7:]: v for k, v in med.items() if k.startswith("reduce ")}
        rmed["normal"] = med["pc normal"]
        add_rows(f"ex1 reduce_kernel iters {iters}", "reduction, 132 CTAs x 8 warps, PDL prologue", rmed,
                 {k: rds[k] for k in rds}, 256, "reduce_own")
        add_rows(f"ex1 step (reduce varied) iters {iters}", "scale -> pc -> reduce", rmed, {k: rds[k] for k in rds},
                 256, "step")
    # record checks + maps from both headers (L3 pc + L1 reduce)
    for lab in [k for k in pcs if k != "normal"]:
        buf.zero_()
        step(pcs[lab], rds["normal"], 200)
        torch.cuda.synchronize()
        raw = buf.cpu().tolist()
        check(raw[:roff], Slot("pc", grid=(CT,), warps=pv[lab][3], phases=phases, roles=roles), lab, "ex1 pc_kernel")
    for lab in [k for k in rds if k != "normal"]:
        buf.zero_()
        step(pcs["normal"], rds[lab], 200)
        torch.cuda.synchronize()
        raw = buf.cpu().tolist()
        check(raw[roff:], Slot("reduce", grid=(132,), warps=rv[lab][3], phases=phases, roles=roles), lab,
              "ex1 reduce_kernel")
    for hdr in ("before", "after"):
        try:
            lay = Layout((Slot("scale", grid=(264,), stamped=False),
                          Slot("pc", grid=(CT,), warps=5, phases=phases, roles=roles),
                          Slot("reduce", grid=(132,), warps=2, phases=phases, roles=roles)), align_words=1,
                         fixed_offsets=(0, 0, roff))
            tr.collect()
            buf.zero_()
            step(pcs[f"{hdr} L3"], rds[f"{hdr} L1"], 200)
            torch.cuda.synchronize()
            recs = tr.collect()
            s1 = cupti.match(recs, launches)[-1]
            m = build_map(lay, buf.cpu().tolist(), Graph.chain(["scale", "pc", "reduce"]), cupti=s1)
            RESULT["maps"][hdr] = {"span_us": m.get("span_us"), "totals_us": m.get("totals_us"),
                                   "path": [(p["kind"], p["node"], p["cta"], p["start"], p["end"]) for p in m["path"]],
                                   "keys": sorted(m.keys())[:40],
                                   "nodes": [{"name": n["name"], "ctas": len(n.get("ctas", [])),
                                              "keys": sorted(n.keys())[:20]} for n in m["nodes"]]}
            import gzip
            with gzip.open(os.path.join(OUT, f"ex1_map_{hdr}.json.gz"), "wt") as f:
                json.dump({k: v for k, v in m.items() if not k.startswith("_")}, f)
            print("map", hdr, json.dumps(RESULT["maps"][hdr])[:600], flush=True)
        except Exception:  # noqa: BLE001
            RESULT["errors"].append({"case": f"ex1 map {hdr}", "error": traceback.format_exc()[-1500:]})
            print("ERROR map", traceback.format_exc()[-800:], flush=True)
    for name, w, extra in (("pc_kernel", 5, ()), ("reduce_kernel", 2, ("CTAMAP_LEVEL=1",))):
        sass_count(EX1, name, ["CTAMAP=1", f"CTAMAP_WARPS={w}", "CTAMAP_LEVEL=1", "CTAMAP_EARLY=0"], f"{name}_after_L1_late")
        sass_count(EX1, name, [], f"{name}_normal")
        sass_count(EX1.replace(INC, OLD), name, ["CTAMAP=1", f"CTAMAP_WARPS={w}", "CTAMAP_LEVEL=1"], f"{name}_before_L1")
        sass_count(EX1, name, ["CTAMAP=1", f"CTAMAP_WARPS={w}", "CTAMAP_LEVEL=1"], f"{name}_after_L1")
        if name == "pc_kernel":
            sass_count(EX1.replace(INC, OLD), name, ["CTAMAP=1", "CTAMAP_WARPS=5"], f"{name}_before_L3")
            sass_count(EX1, name, ["CTAMAP=1", "CTAMAP_WARPS=5"], f"{name}_after_L3")


# ------------------------------------------------------------------------------------------------ kernels alone
TINY = r'''
#include <ctamap/ctamap.cuh>
extern "C" __global__ void __launch_bounds__(256) tiny(const float4* __restrict__ x, float4* __restrict__ y, int n4
                                                        CTAMAP_PARAM) {
  CTAMAP_START();
  asm volatile("griddepcontrol.wait;" ::: "memory");
  CTAMAP_WAITED();
  int i = blockIdx.x * 256 + threadIdx.x;
  if (i < n4) { float4 v = x[i]; v.x = v.x * 1.5f + 1.f; v.y = v.y * 1.5f + 1.f; v.z = v.z * 1.5f + 1.f;
                v.w = v.w * 1.5f + 1.f; y[i] = v; }
  CTAMAP_END();
}
'''


def alone_cases(st):
    dev = "cuda"
    S = torch.zeros(132 * 64 * (16 + 9 * 32) + 1024, dtype=torch.int64, device=dev)
    out = []
    n4 = 264 * 256
    tx, ty = torch.randn(n4 * 4, device=dev), torch.zeros(n4 * 4, device=dev)
    out.append(dict(name="tiny", pattern="element-wise, 264 CTAs x 8 warps (~1.3 us)", src=TINY, block=256, warps=8,
                    level=1, grid=(264,),
                    launch=lambda k, sp: k.launch((264,), (256,), [ptr(tx), ptr(ty), i32(n4)] + ([ptr(sp)] if sp else []),
                                                  st)))
    n = 132 * 256 * 64
    pw, px, py = torch.randn(256, device=dev), torch.randn(n, device=dev), torch.zeros(132 * 256, device=dev)
    out.append(dict(name="pdl_consumer", pattern="PDL consumer: prologue, wait, grid-stride consume", block=256,
                    warps=8, level=3, grid=(132,), src=rd("templates/cuda/pdl_consumer.cu"),
                    launch=lambda k, sp: k.launch((132,), (256,), [ptr(pw), ptr(px), ptr(py), i32(n)]
                                                  + ([ptr(sp)] if sp else []), st)))
    tiles, splits, kps = 132, 4, 4096
    A = torch.randn(tiles * splits * kps, device=dev)
    P = torch.zeros(tiles * splits * 128, device=dev)
    C = torch.zeros(tiles * 128, device=dev)
    T = torch.zeros(tiles, dtype=torch.int32, device=dev)
    out.append(dict(name="splitk_gemm", pattern="split-K partials + ticket, the last CTA reduces", block=128, warps=4,
                    level=3, grid=(tiles * splits,), src=rd("templates/cuda/splitk_reduce.cu"),
                    launch=lambda k, sp: k.launch((tiles * splits,), (128,), [ptr(A), ptr(P), ptr(C), ptr(T),
                                                  i32(splits), i32(kps)] + ([ptr(sp)] if sp else []), st)))
    kt = 32
    GA, GC = torch.randn(132 * kt * 1024, device=dev), torch.zeros(132 * 256, device=dev)
    out.append(dict(name="ws_gemm", pattern="warp-specialized GEMM skeleton, 1 producer + 8 consumer warps, 32 K tiles",
                    block=288, warps=9, level=3, grid=(132,), src=rd("templates/cuda/ws_gemm.cu"),
                    launch=lambda k, sp: k.launch((132,), (288,), [ptr(GA), ptr(GC), i32(kt)] + ([ptr(sp)] if sp else []),
                                                  st)))
    chunks, NR = 528, 8
    ax, aout = torch.randn(chunks * 32, device=dev), torch.zeros(chunks * 32, device=dev)
    data = torch.zeros(NR * chunks * 32, device=dev)
    flag = torch.zeros(NR * chunks, dtype=torch.int32, device=dev)
    epoch = [0]

    class Peers(ctypes.Structure):
        _fields_ = [("data", ctypes.c_void_p * NR), ("flag", ctypes.c_void_p * NR)]

    peers = Peers()
    for p in range(NR):
        peers.data[p] = data.data_ptr()
        peers.flag[p] = flag.data_ptr()

    def ar_launch(k, sp):
        epoch[0] += 1
        flag.fill_(epoch[0])
        vals = [ctypes.c_void_p(ax.data_ptr()), ctypes.c_void_p(aout.data_ptr()), peers,
                ctypes.c_void_p(data.data_ptr()), ctypes.c_void_p(flag.data_ptr()), ctypes.c_int(0),
                ctypes.c_int(chunks), ctypes.c_uint(epoch[0])] + ([ctypes.c_void_p(sp)] if sp else [])
        arr = (ctypes.c_void_p * len(vals))(*[ctypes.addressof(v) for v in vals])
        cu = _cu()
        _ck(cu.cuLaunchKernel(k.func, chunks // 4, 1, 1, 128, 1, 1, 0, cu.CUstream(int(st)), ctypes.addressof(arr), 0),
            "launch allreduce_oneshot")
        ar_launch.keep = (vals, arr)

    out.append(dict(name="allreduce_oneshot", pattern="one-shot all-reduce, 8 peers (loopback: no real wait)",
                    block=128, warps=4, level=3, grid=(chunks // 4,), src=rd("templates/cuda/allreduce_oneshot.cu"),
                    launch=ar_launch))
    return out, S


def alone(tr, st):
    cases, S = alone_cases(st)
    sp = S.data_ptr()
    for c in cases:
        try:
            vs = variants_for(c["level"], c["warps"])
            ks = {k: build(c["src"], c["name"], h, w, lv, ex) for k, (h, lv, ex, w) in vs.items()}
            fns = {k: (lambda k=k: c["launch"](ks[k], None if k == "normal" else sp)) for k in ks}
            nm = c["name"]
            med = measure(fns, ROUNDS, 30, tr, lambda recs: {"dur": [r.end - r.start for r in recs
                                                                     if cupti._is(r.name, nm)]})
            add_rows(c["name"], c["pattern"], med, ks, c["block"], "dur")
            ph, ro = names(c["src"], "PHASES"), names(c["src"], "ROLES")
            for k in ks:
                if k == "normal":
                    continue
                S.zero_()
                c["launch"](ks[k], sp)
                torch.cuda.synchronize()
                g = c["grid"][0]
                check(S[:g * (16 + vs[k][3] * 32)].cpu().tolist(),
                      Slot(c["name"], grid=(g,), warps=vs[k][3], phases=ph, roles=ro), k, c["name"])
            if c["name"] in ("tiny", "ws_gemm", "pdl_consumer"):
                nm_, w_ = c["name"], c["warps"]
                sass_count(c["src"].replace(INC, OLD), nm_, ["CTAMAP=1", f"CTAMAP_WARPS={w_}", "CTAMAP_LEVEL=1"],
                           f"{nm_}_before_L1")
                sass_count(c["src"], nm_, [], f"{nm_}_normal")
                for tag, d in (("after_L1", []), ("after_L1_late", ["CTAMAP_EARLY=0"]),
                               ):
                    sass_count(c["src"], nm_, ["CTAMAP=1", f"CTAMAP_WARPS={w_}", "CTAMAP_LEVEL=1"] + d, f"{nm_}_{tag}")
                sass_count(c["src"], nm_, ["CTAMAP=1", "CTAMAP_WARPS=1", "CTAMAP_LEVEL=1", "CTAMAP_GUARD=1"],
                           f"{nm_}_after_L1_cta")
            print("done", c["name"], flush=True)
        except Exception:  # noqa: BLE001
            RESULT["errors"].append({"case": c["name"], "error": traceback.format_exc()[-1500:]})
            print("ERROR", c["name"], traceback.format_exc()[-1200:], flush=True)


# ------------------------------------------------------------------------------------------------ CuTe DSL
def cute_part(tr):
    if cute is None:
        RESULT["errors"].append({"case": "cute", "error": "nvidia-cutlass-dsl not importable"})
        return
    from ctamap import cute as new_mod
    old_py = os.path.join(OUT, "cute_before.py")
    with open(old_py, "w") as f:
        f.write(before_file("cute.py", "src/ctamap/cute.py"))
    spec = importlib.util.spec_from_file_location("cute_before", old_py)
    old_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old_mod)
    Stamps = {"before": old_mod.Stamp, "after": new_mod.Stamp}
    n = 128 * 132 * 64
    x = torch.randn(n, device="cuda")
    y = torch.empty_like(x)
    stamp = torch.zeros(132 * 64 * (16 + 9 * 32) + 1024, dtype=torch.int64, device="cuda")
    dummy = torch.zeros(16, dtype=torch.int64, device="cuda")

    def ew(StampCls, cfg, level1):
        """Two kernel bodies, not a Python `if` in one (the DSL traces both sides of such an `if`)."""
        st = StampCls(cfg)

        @cute.kernel
        def k_full(gX: cute.Tensor, gY: cute.Tensor, gS: cute.Tensor):
            st.start(gS)
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            st.role(gS, "worker")
            st.waited(gS)
            i = bidx * 128 + tidx
            v = gX[i]
            v = v * 0.999 + 0.001
            v = v * 0.999 + 0.001
            v = v * 0.999 + 0.001
            v = v * 0.999 + 0.001
            st.phase(gS, "loaded")
            gY[i] = v
            st.phase(gS, "stored")
            st.end(gS)

        @cute.kernel
        def k_l1(gX: cute.Tensor, gY: cute.Tensor, gS: cute.Tensor):
            st.start(gS)
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            st.waited(gS)
            i = bidx * 128 + tidx
            v = gX[i]
            v = v * 0.999 + 0.001
            v = v * 0.999 + 0.001
            v = v * 0.999 + 0.001
            v = v * 0.999 + 0.001
            gY[i] = v
            st.end(gS)

        k = k_l1 if level1 else k_full

        @cute.jit
        def launch(mX: cute.Tensor, mY: cute.Tensor, mS: cute.Tensor):
            k(mX, mY, mS).launch(grid=[mX.shape[0] // 128, 1, 1], block=[128, 1, 1])

        return launch

    args = lambda s: (from_dlpack(x), from_dlpack(y), from_dlpack(s))  # noqa: E731
    full = {"warps": 4, "phases": ["loaded", "stored"], "roles": ["worker"]}
    l1 = {"warps": 4, "phases": [], "roles": []}
    try:
        f = {"normal": cute.compile(ew(new_mod.Stamp, None, False), *args(dummy))}
        for h in ("before", "after"):
            f[f"{h} L1"] = cute.compile(ew(Stamps[h], l1, True), *args(stamp))
            f[f"{h} L3"] = cute.compile(ew(Stamps[h], full, False), *args(stamp))
        fns = {k: (lambda k=k: f[k](*args(dummy if k == "normal" else stamp))) for k in f}
        med = measure(fns, ROUNDS, 30, tr, lambda recs: {"dur": [r.end - r.start for r in recs]})
        add_rows("cute elementwise", "CuTe DSL element-wise, 8448 CTAs x 4 warps", med, {}, 128, "dur")
        for k in ("after L1", "after L3", "before L3"):
            stamp.zero_()
            f[k](*args(stamp))
            torch.cuda.synchronize()
            cfg = full if k.endswith("L3") else l1
            check(stamp[:8448 * (16 + 4 * 32)].cpu().tolist(),
                  Slot("ew", grid=(8448,), warps=4, phases=tuple(cfg["phases"]), roles=tuple(cfg["roles"])), k,
                  "cute elementwise")
    except Exception:  # noqa: BLE001
        RESULT["errors"].append({"case": "cute elementwise", "error": traceback.format_exc()[-1500:]})
        print("ERROR cute ew", traceback.format_exc()[-1200:], flush=True)
    sys.path.insert(0, os.path.join(REPO, "templates", "cute"))
    t32 = torch.zeros(4096, device="cuda")
    for mod, block, extra, nt in (("pdl_consumer", 256, None, 3), ("splitk_reduce", 128, None, 4),
                                  ("ws_gemm", 288, 4, 3), ("allreduce_oneshot", 128, None, 2)):
        try:
            M = importlib.import_module(mod)

            def jit_for(cfg, StampCls, M=M, block=block, extra=extra, nt=nt):
                M.Stamp = StampCls
                kern = M.build(cfg)
                if nt == 4:
                    @cute.jit
                    def L(a: cute.Tensor, b: cute.Tensor, c: cute.Tensor, d: cute.Tensor, s: cute.Tensor):
                        kern(a, b, c, d, s).launch(grid=[132, 1, 1], block=[block, 1, 1])
                elif nt == 3 and extra is None:
                    @cute.jit
                    def L(a: cute.Tensor, b: cute.Tensor, c: cute.Tensor, s: cute.Tensor):
                        kern(a, b, c, s).launch(grid=[132, 1, 1], block=[block, 1, 1])
                elif nt == 3:
                    @cute.jit
                    def L(a: cute.Tensor, b: cute.Tensor, c: cute.Tensor, s: cute.Tensor):
                        kern(a, b, c, extra, s).launch(grid=[132, 1, 1], block=[block, 1, 1])
                else:
                    @cute.jit
                    def L(a: cute.Tensor, b: cute.Tensor, s: cute.Tensor):
                        kern(a, b, s).launch(grid=[132, 1, 1], block=[block, 1, 1])
                return L

            ta = [from_dlpack(t32) for _ in range(nt)]
            f = {"normal": cute.compile(jit_for(None, new_mod.Stamp), *ta, from_dlpack(dummy))}
            for h in ("before", "after"):
                f[f"{h} full"] = cute.compile(jit_for(M.STAMPED, Stamps[h]), *ta, from_dlpack(stamp))
            fns = {k: (lambda k=k: f[k](*ta, from_dlpack(dummy if k == "normal" else stamp))) for k in f}
            med = measure(fns, ROUNDS, 30, tr, lambda recs: {"dur": [r.end - r.start for r in recs]})
            add_rows(f"cute {mod} (template)", "CuTe template as written: bodies elided, marks only", med, {}, block,
                     "dur")
            stamp.zero_()
            f["after full"](*ta, from_dlpack(stamp))
            torch.cuda.synchronize()
            cfg = M.STAMPED
            check(stamp[:132 * (16 + cfg["warps"] * 32)].cpu().tolist(),
                  Slot(mod, grid=(132,), warps=cfg["warps"], phases=tuple(cfg["phases"]), roles=tuple(cfg["roles"])),
                  "after full", f"cute {mod}")
        except Exception:  # noqa: BLE001
            RESULT["errors"].append({"case": f"cute {mod}", "error": traceback.format_exc()[-1500:]})
            print("ERROR cute", mod, traceback.format_exc()[-1200:], flush=True)


def table():
    print("\n| case | variant | unstamped µs | µs | delta µs | delta % | regs | CTAs/SM |")
    print("|---|---|---|---|---|---|---|---|")
    for r in RESULT["rows"]:
        print(f"| {r['case']} ({r['metric']}) | {r['variant']} | {r['unstamped_us']:.3f} | {r['us']:.3f} | "
              f"{r['delta_us']:+.3f} | {r['delta_pct']:+.2f} | {r['regs']} | {r['occupancy']} |")
    print("\nSASS instructions:", json.dumps(RESULT["sass"]))


def main():
    torch.zeros(1, device="cuda")
    RESULT["gpu"] = torch.cuda.get_device_name(0)
    RESULT["cuda"] = torch.version.cuda
    st = torch.cuda.current_stream().cuda_stream
    tr = cupti.KernelTracer()
    for part in (ex1, alone):
        try:
            part(tr, st)
        except Exception:  # noqa: BLE001
            RESULT["errors"].append({"case": part.__name__, "error": traceback.format_exc()[-2000:]})
            print("ERROR", part.__name__, traceback.format_exc()[-1500:], flush=True)
        json.dump(RESULT, open(os.path.join(OUT, "bench.json"), "w"), indent=1)
    try:
        cute_part(tr)
    except Exception:  # noqa: BLE001
        RESULT["errors"].append({"case": "cute", "error": traceback.format_exc()[-2000:]})
    tr.close()
    json.dump(RESULT, open(os.path.join(OUT, "bench.json"), "w"), indent=1)
    table()
    print("ERRORS:", len(RESULT["errors"]))
    for e in RESULT["errors"]:
        print(e["case"], e["error"][-600:])
    print("BENCH_DONE")


if __name__ == "__main__":
    main()

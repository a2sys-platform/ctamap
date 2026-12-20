"""Stamp overhead per kernel on one GPU (docs/overhead.md "Per kernel" quotes these numbers).

Every CUDA C++ kernel the repository ships (templates/cuda/*.cu, examples 1 and 2) is built three ways - normal, Level 1
(``-DCTAMAP_LEVEL=1``: start / waited / main / end) and its full level (as written: roles, named phases, loop modes) -
and launched alone, back to back on one stream. Variants are interleaved in rounds (drift cancels); per variant the
kernel's CUPTI duration, median over all launches. Registers and CTAs per SM come from the loaded modules.

Kernels that need other GPUs run in loopback on this one: ``allreduce_oneshot`` with every peer pointer on this GPU
and the other ranks' flags set before each launch (as if they had arrived), ``exchange_kernel`` with this GPU as its
own peer. Their numbers are the kernel's own cost without a real wait. CuTe DSL kernels (``nvidia-cutlass-dsl``, when
installed): an element-wise kernel with real work at Level 1 and full level, and the CuTe templates as written (their
bodies are elided, so the delta is the absolute cost of the marks per launch, not a percentage of real work).

Also the cost of the tools on example 1's step (CUDA events, no stamps): without CUPTI, with CUPTI kernel tracing
(Level 0 for every kernel), with CUPTI + PM sampling at 2 µs.

    python tests/gpu/overhead_kernels.py OUT_DIR [ROUNDS] [PER] [PARTS: cuda,cute,tools]
"""
import ctypes
import json
import os
import sys
import traceback
from statistics import median

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "..", "..")
sys.path.insert(0, os.path.join(REPO, "src"))

import torch  # noqa: E402

from ctamap import cupti  # noqa: E402
from ctamap.nvrtc import Kernel, _ck, _cu, f32, i32, ptr, u64  # noqa: E402

try:  # kernel annotations are evaluated in module globals: import the DSL here
    import cutlass  # noqa: E402,F401
    import cutlass.cute as cute  # noqa: E402
    from cutlass.cute.runtime import from_dlpack  # noqa: E402
except ImportError:
    cutlass = cute = from_dlpack = None


def src_of(rel: str) -> str:
    return open(os.path.join(REPO, rel)).read()


class Case:
    """One kernel: name, pattern, source, block, warps, full level, launch(kernel, stamp_ptr | None)."""

    def __init__(self, name, pattern, rel, block, warps, level, launch, prep=None, levels=("L1", "full")):
        self.name, self.pattern, self.rel, self.block, self.warps = name, pattern, rel, block, warps
        self.level, self.launch, self.prep, self.levels = level, launch, prep, levels
        self.k = {}

    def build(self):
        s = src_of(self.rel)
        self.k["normal"] = Kernel.build(s, self.name)
        if "L1" in self.levels:
            self.k["L1"] = Kernel.build(s, self.name, True, self.warps, defines=["CTAMAP_LEVEL=1"])
        if "full" in self.levels:
            self.k["full"] = Kernel.build(s, self.name, True, self.warps)


def cases(stream):
    dev = "cuda"
    out = []
    stamp = torch.zeros(132 * 64 * (16 + 9 * 32) + 1024, dtype=torch.int64, device=dev)  # big enough for every grid
    S = stamp.data_ptr()

    # example 1 ------------------------------------------------------------------------------------------------
    CT, TI, TR, K = 264, 8, 16, 256
    x = torch.randn(CT * TI * TR * K, device=dev)
    w = torch.randn(K, device=dev)
    y = torch.zeros(CT * TI * TR, device=dev)
    part = torch.zeros(132, device=dev)
    out.append(Case("scale_kernel", "element-wise, grid-stride (normal build only: Level 0 from CUPTI)",
                    "examples/01_producer_consumer/kernels.cu", 256, 0, "0",
                    lambda k, sp: k.launch((264,), (256,), [ptr(x), u64(x.numel()), f32(1.0)], stream), levels=()))
    out.append(Case("pc_kernel", "warp-specialized: 1 loader + 4 compute warps, shared-memory double buffer",
                    "examples/01_producer_consumer/kernels.cu", 160, 5, "3",
                    lambda k, sp: k.launch((CT,), (160,), [ptr(x), ptr(w), ptr(y), i32(TI), i32(200)]
                                           + ([ptr(sp)] if sp else []), stream)))
    out.append(Case("reduce_kernel", "reduction, 132 CTAs x 8 warps, independent prologue",
                    "examples/01_producer_consumer/kernels.cu", 256, 2, "1",
                    lambda k, sp: k.launch((132,), (256,), [ptr(y), ptr(part), u64(y.numel()), i32(2000)]
                                           + ([ptr(sp)] if sp else []), stream), levels=("L1",)))
    # templates ------------------------------------------------------------------------------------------------
    n = 132 * 256 * 64
    pw, px, py = torch.randn(256, device=dev), torch.randn(n, device=dev), torch.zeros(132 * 256, device=dev)
    out.append(Case("pdl_consumer", "PDL consumer: prologue, griddepcontrol.wait, grid-stride consume",
                    "templates/cuda/pdl_consumer.cu", 256, 8, "3",
                    lambda k, sp: k.launch((132,), (256,), [ptr(pw), ptr(px), ptr(py), i32(n)]
                                           + ([ptr(sp)] if sp else []), stream)))
    tiles, splits, kps = 132, 4, 4096
    A = torch.randn(tiles * splits * kps, device=dev)
    P = torch.zeros(tiles * splits * 128, device=dev)
    C = torch.zeros(tiles * 128, device=dev)
    T = torch.zeros(tiles, dtype=torch.int32, device=dev)
    out.append(Case("splitk_gemm", "split-K partials + ticket, the last CTA reduces",
                    "templates/cuda/splitk_reduce.cu", 128, 4, "3",
                    lambda k, sp: k.launch((tiles * splits,), (128,), [ptr(A), ptr(P), ptr(C), ptr(T), i32(splits),
                                                                       i32(kps)] + ([ptr(sp)] if sp else []), stream)))
    kt = 32
    GA = torch.randn(132 * kt * 1024, device=dev)
    GC = torch.zeros(132 * 256, device=dev)
    out.append(Case("ws_gemm", "warp-specialized GEMM skeleton: producer warp + 2 consumer warpgroups, 32 K tiles",
                    "templates/cuda/ws_gemm.cu", 288, 9, "3",
                    lambda k, sp: k.launch((132,), (288,), [ptr(GA), ptr(GC), i32(kt)] + ([ptr(sp)] if sp else []),
                                           stream)))
    # allreduce_oneshot in loopback: every peer is this GPU; other ranks' flags preset to the epoch
    chunks, NR = 528, 8
    ax = torch.randn(chunks * 32, device=dev)
    aout = torch.zeros(chunks * 32, device=dev)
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
        _ck(cu.cuLaunchKernel(k.func, chunks // 4, 1, 1, 128, 1, 1, 0, cu.CUstream(int(stream)),
                              ctypes.addressof(arr), 0), "launch allreduce_oneshot")
        ar_launch.keep = (vals, arr)

    out.append(Case("allreduce_oneshot", "one-shot all-reduce, 8 peers (loopback on one GPU: no real wait)",
                    "templates/cuda/allreduce_oneshot.cu", 128, 4, "3", ar_launch))
    # example 2's exchange_kernel in loopback (this GPU is its own peer)
    ex_ctas, ex_iters = 16, 4000
    ex_x = torch.randn(ex_ctas * 4 * 32, device=dev)
    ex_out = torch.zeros_like(ex_x)
    ex_pay = torch.zeros_like(ex_x)
    ex_flag = torch.zeros(ex_ctas * 4, dtype=torch.int32, device=dev)
    ex_epoch = [0]

    def ex_launch(k, sp):
        ex_epoch[0] += 1
        k.launch((ex_ctas,), (128,), [ptr(ex_x), ptr(ex_out), ptr(ex_pay), ptr(ex_flag), ptr(ex_pay), ptr(ex_flag),
                                      (ex_epoch[0], ctypes.c_uint), i32(ex_iters), i32(int(ex_iters * 1.5)), i32(0),
                                      i32(0)] + ([ptr(sp)] if sp else []), stream)

    out.append(Case("exchange_kernel", "send / receive with flags, compute between (loopback: no real wait)",
                    "examples/02_two_gpu_sendrecv/kernels.cu", 128, 4, "3", ex_launch))
    return out, S


def measure(fns: dict, kname: str, rounds: int, per: int, tr) -> dict:
    """fns: variant -> launch(); medians of the CUPTI durations (µs) of kernels whose name contains kname."""
    res = {v: [] for v in fns}
    for _ in range(rounds):
        for v, fn in fns.items():
            for _ in range(3):
                fn()
            torch.cuda.synchronize()
            tr.collect()
            for _ in range(per):
                fn()
            torch.cuda.synchronize()
            recs = tr.collect()
            names = {}
            for r in recs:
                names[r.name] = names.get(r.name, 0) + 1
            if kname:
                ds = [(r.end - r.start) / 1000.0 for r in recs if kname in r.name]
            else:  # the launch's own kernel: the name launched `per` times (fills etc. excluded)
                top = max(names, key=lambda k: (names[k] == per, names[k]))
                ds = [(r.end - r.start) / 1000.0 for r in recs if r.name == top]
            res[v] += ds
    return {v: round(median(d), 3) if d else None for v, d in res.items()}


def cute_cases():
    """CuTe DSL: an element-wise kernel with real work (normal / Level 1 / full) and the templates as written."""
    if cute is None:
        raise ImportError("nvidia-cutlass-dsl is not installed")
    from ctamap.cute import Stamp

    sys.path.insert(0, os.path.join(REPO, "templates", "cute"))
    out = []
    n = 128 * 132 * 64
    x = torch.randn(n, device="cuda")
    y = torch.empty_like(x)
    stamp = torch.zeros(132 * 64 * (16 + 9 * 32) + 1024, dtype=torch.int64, device="cuda")
    dummy = torch.zeros(16, dtype=torch.int64, device="cuda")

    def ew(cfg, level1):
        """Two kernel bodies, not a Python `if` inside one: the DSL turns such an `if` into a device branch and traces
        both sides."""
        st = Stamp(cfg)

        @cute.kernel
        def k_full(gX: cute.Tensor, gY: cute.Tensor, gS: cute.Tensor):
            st.start(gS)
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            st.role(gS, "worker")
            st.waited(gS)
            i = bidx * 128 + tidx
            v = gX[i]
            v = v * 0.999 + 0.001  # a little work per element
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
        f = {"normal": cute.compile(ew(None, False), *args(dummy)), "L1": cute.compile(ew(l1, True), *args(stamp)),
             "full": cute.compile(ew(full, False), *args(stamp))}
        out.append(("cute elementwise", "CuTe DSL element-wise, 8448 CTAs x 4 warps", "3",
                    {"normal": lambda: f["normal"](*args(dummy)), "L1": lambda: f["L1"](*args(stamp)),
                     "full": lambda: f["full"](*args(stamp))}))
    except Exception:  # noqa: BLE001
        out.append(("cute elementwise", "not run: " + traceback.format_exc(limit=1).splitlines()[-1][:160], "3", None))
    # templates as written (bodies elided): marks on an empty kernel
    import importlib

    t32 = torch.zeros(4096, device="cuda")
    for mod, block, extra in (("pdl_consumer", 256, None), ("splitk_reduce", 128, None), ("ws_gemm", 288, 4),
                              ("allreduce_oneshot", 128, None)):
        try:
            M = importlib.import_module(mod)

            def jit_for(cfg, M=M, block=block, extra=extra):
                kern = M.build(cfg)
                if extra is None:
                    if mod == "splitk_reduce":
                        @cute.jit
                        def L(a: cute.Tensor, b: cute.Tensor, c: cute.Tensor, d: cute.Tensor, s: cute.Tensor):
                            kern(a, b, c, d, s).launch(grid=[132, 1, 1], block=[block, 1, 1])
                        return L, 4
                    if mod == "pdl_consumer":
                        @cute.jit
                        def L(a: cute.Tensor, b: cute.Tensor, c: cute.Tensor, s: cute.Tensor):
                            kern(a, b, c, s).launch(grid=[132, 1, 1], block=[block, 1, 1])
                        return L, 3

                    @cute.jit
                    def L(a: cute.Tensor, b: cute.Tensor, s: cute.Tensor):
                        kern(a, b, s).launch(grid=[132, 1, 1], block=[block, 1, 1])
                    return L, 2

                @cute.jit
                def L(a: cute.Tensor, b: cute.Tensor, c: cute.Tensor, s: cute.Tensor):
                    kern(a, b, c, extra, s).launch(grid=[132, 1, 1], block=[block, 1, 1])
                return L, 3

            Ln, nt = jit_for(None)
            Ls, _ = jit_for(M.STAMPED)
            ta = [from_dlpack(t32) for _ in range(nt)]
            fn = cute.compile(Ln, *ta, from_dlpack(dummy))
            fs = cute.compile(Ls, *ta, from_dlpack(stamp))
            out.append((f"cute {mod} (template)", "CuTe template as written: bodies elided, marks only",
                        "3", {"normal": lambda fn=fn, ta=ta: fn(*ta, from_dlpack(dummy)),
                              "full": lambda fs=fs, ta=ta: fs(*ta, from_dlpack(stamp))}))
        except Exception:  # noqa: BLE001
            out.append((f"cute {mod} (template)", "not run: " + traceback.format_exc(limit=1).splitlines()[-1][:160],
                        "3", None))
    return out


def tools_cost(stream, rounds: int = 5) -> dict:
    """Example 1's unstamped step by CUDA events: no CUPTI, CUPTI kernel tracing, CUPTI + PM sampling (2 µs)."""
    src = src_of("examples/01_producer_consumer/kernels.cu")
    sc, pc, rd = (Kernel.build(src, n) for n in ("scale_kernel", "pc_kernel", "reduce_kernel"))
    CT, TI, TR, K = 264, 8, 16, 256
    x = torch.randn(CT * TI * TR * K, device="cuda")
    w = torch.randn(K, device="cuda")
    y = torch.zeros(CT * TI * TR, device="cuda")
    part = torch.zeros(132, device="cuda")

    def step():
        sc.launch((264,), (256,), [ptr(x), u64(x.numel()), f32(1.0)], stream)
        pc.launch((CT,), (160,), [ptr(x), ptr(w), ptr(y), i32(TI), i32(200)], stream, pdl=True)
        rd.launch((132,), (256,), [ptr(y), ptr(part), u64(y.numel()), i32(2000)], stream, pdl=True)

    def ev(n=20):
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        for _ in range(5):
            step()
        e0.record()
        for _ in range(n):
            step()
        e1.record()
        torch.cuda.synchronize()
        return e0.elapsed_time(e1) * 1000.0 / n

    out = {"none": [], "cupti": [], "cupti+pm": [], "none_after": []}
    for _ in range(rounds):
        out["none"].append(ev())
    tr = cupti.KernelTracer()
    pm = None
    try:
        from ctamap import counters as PM

        pm = PM.PmSampler(0, interval_ns=2000)
    except Exception as ex:  # noqa: BLE001
        out["pm_error"] = repr(ex)
    for _ in range(rounds):
        out["cupti"].append(ev())
        tr.collect()
        if pm is not None:
            pm.start()
            out["cupti+pm"].append(ev())
            pm.stop()
        tr.collect()
    if pm is not None:
        pm.close()
    tr.close()
    for _ in range(rounds):
        out["none_after"].append(ev())
    r = {k: round(median(v), 3) for k, v in out.items() if isinstance(v, list) and v}
    base = median(out["none"] + out["none_after"])
    r["cupti_delta_pct"] = round(100 * (r["cupti"] / base - 1), 2)
    if "cupti+pm" in r:
        r["pm_delta_pct_vs_cupti"] = round(100 * (r["cupti+pm"] / r["cupti"] - 1), 2)
    if "pm_error" in out:
        r["pm_error"] = out["pm_error"]
    return r


def main(out_dir: str, rounds: int = 8, per: int = 30, parts: str = "cuda,cute,tools") -> int:
    torch.zeros(1, device="cuda")
    stream = torch.cuda.current_stream().cuda_stream
    rows, errs = [], []
    parts = set(parts.split(","))
    cs, S = cases(stream) if "cuda" in parts else ([], 0)
    tr = cupti.KernelTracer()
    for c in cs:
        try:
            c.build()
            fns = {v: (lambda k=k, v=v: c.launch(k, None if v == "normal" else S)) for v, k in c.k.items()}
            med = measure(fns, c.name, rounds, per, tr)
            at = {v: k.attrs(c.block) for v, k in c.k.items()}
            base = med["normal"]
            for v in [x for x in ("L1", "full") if x in med] or ["normal"]:
                lvl = "1" if v == "L1" else (c.level if v == "full" else "0")
                rows.append({"kernel": c.name, "pattern": c.pattern, "level": lvl, "frontend": "CUDA C++",
                             "unstamped_us": base, "us": med[v],
                             "delta_us": round(med[v] - base, 3) if v != "normal" else 0.0,
                             "delta_pct": round(100 * (med[v] / base - 1), 2) if v != "normal" else 0.0,
                             "regs": [at["normal"]["regs"], at[v]["regs"]],
                             "occupancy": [at["normal"].get("occupancy"), at[v].get("occupancy")]})
            print(json.dumps(rows[-1]), flush=True)
        except Exception:  # noqa: BLE001
            errs.append({"kernel": c.name, "error": traceback.format_exc()[-1500:]})
            print("ERROR", c.name, errs[-1]["error"], flush=True)
    try:
        for name, pattern, lvl, fns in (cute_cases() if "cute" in parts else []):
            if fns is None:
                errs.append({"kernel": name, "error": pattern})
                continue
            med = measure(fns, "", rounds, per, tr)
            base = med["normal"]
            for v in [x for x in ("L1", "full") if x in med]:
                rows.append({"kernel": name, "pattern": pattern, "level": "1" if v == "L1" else lvl,
                             "frontend": "CuTe DSL", "unstamped_us": base, "us": med[v],
                             "delta_us": round(med[v] - base, 3), "delta_pct": round(100 * (med[v] / base - 1), 2),
                             "regs": None, "occupancy": None})
                print(json.dumps(rows[-1]), flush=True)
    except Exception:  # noqa: BLE001
        errs.append({"kernel": "cute", "error": traceback.format_exc()[-1500:]})
        print("CUTE not measured:", errs[-1]["error"][-400:], flush=True)
    tr.close()
    tools = None
    try:
        tools = tools_cost(stream) if "tools" in parts else None
        print("tools", json.dumps(tools), flush=True)
    except Exception:  # noqa: BLE001
        errs.append({"kernel": "tools", "error": traceback.format_exc()[-1500:]})
    res = {"gpu": torch.cuda.get_device_name(0), "torch_cuda": torch.version.cuda, "rounds": rounds, "per": per,
           "rows": rows, "tools": tools, "errors": errs}
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"overhead_kernels_{'_'.join(sorted(parts))}.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("| kernel | pattern | level | unstamped µs | delta µs | delta % | regs | CTAs/SM |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        rg = f"{r['regs'][0]} -> {r['regs'][1]}" if r["regs"] else "-"
        oc = f"{r['occupancy'][0]} -> {r['occupancy'][1]}" if r["occupancy"] else "-"
        print(f"| {r['kernel']} | {r['pattern']} | {r['level']} | {r['unstamped_us']} | {r['delta_us']:+.3f} | "
              f"{r['delta_pct']:+.1f} | {rg} | {oc} |")
    print("OVERHEAD_KERNELS_OK" if not errs else f"OVERHEAD_KERNELS_PARTIAL ({len(errs)} errors)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "out/overhead_kernels",
                  int(sys.argv[2]) if len(sys.argv) > 2 else 8, int(sys.argv[3]) if len(sys.argv) > 3 else 30,
                  sys.argv[4] if len(sys.argv) > 4 else "cuda,cute,tools"))

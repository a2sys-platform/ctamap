"""GPU smoke test of the Triton (Level 1, cta1 records) and CuTe DSL (Levels 1-3, ctamap1 records) front ends: run a
stamped elementwise kernel, parse the records, check every CTA wrote a record with ordered times. Prints FRONTENDS_OK.
Each front end is skipped (and reported) if its package is missing."""
import argparse
import json
import os
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
if os.environ.get("CTAMAP_TEST_INSTALLED") != "1":
    sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))

import torch  # noqa: E402

try:  # kernel annotations are evaluated in module globals: import the DSLs here
    import triton  # noqa: E402
    import triton.language as tl  # noqa: E402

    from ctamap import triton as ctt  # noqa: E402  (a module global: Triton resolves names in fn.__globals__)
except ImportError:
    triton = tl = ctt = None
try:
    import cutlass  # noqa: E402,F401
    import cutlass.cute as cute  # noqa: E402
    from cutlass.cute.runtime import from_dlpack  # noqa: E402
except ImportError:
    cutlass = cute = from_dlpack = None

from ctamap import Slot, Graph  # noqa: E402
from ctamap.session import Session  # noqa: E402
from ctamap.walk import walk  # noqa: E402


def check(st, name):
    cs = st.ctas[0]
    bad = [c for c in cs if not (c.s <= c.w <= c.e)]
    return {"ctas": len(cs), "missing": len(st.missing), "bad_order": len(bad), "clock_ghz": round(st.clock_ghz, 3),
            "span_us": round((max(c.e for c in cs) - min(c.s for c in cs)) / 1000, 3) if cs else None,
            "warp_rows": sum(len(c.warps) for c in cs), "name": name}


def triton_test():
    if triton is None:
        raise ImportError("triton")

    @triton.jit
    def add(x, y, n, BLOCK: tl.constexpr, stamp, STAMP: tl.constexpr):
        if STAMP:
            st_g0 = ctt.now()
            st_c0 = ctt.clk()
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        if STAMP:
            st_g1 = ctt.now()
            st_c1 = ctt.clk()
        v = tl.load(x + offs, mask=offs < n, other=0.0)
        s = tl.sum(v, axis=0)
        if STAMP:
            st_g2 = ctt.now_after(s)
            st_c2 = ctt.clk_after(s)
        tl.store(y + offs, v * 2.0, mask=offs < n)
        if STAMP:
            ctt.write(stamp, st_g0, st_c0, st_g1, st_c1, st_g2, st_c2)

    n, B = 1 << 22, 1024
    grid = (n // B,)
    x = torch.randn(n, device="cuda")
    y = torch.empty_like(x)
    sess = Session([Slot("add", grid=grid, fmt="cta1")])
    dummy = torch.zeros(1, dtype=torch.int64, device="cuda")  # the normal build ignores it (STAMP=False)
    add[grid](x, y, n, BLOCK=B, stamp=dummy, STAMP=False)
    add[grid](x, y, n, BLOCK=B, stamp=sess.view("add"), STAMP=True)
    torch.cuda.synchronize()
    assert torch.allclose(y, x * 2)
    st = sess.collect()
    m = sess.build(Graph(["add"]))
    return {**check(st, "triton"), "path_us": m["span_us"]}


def cute_test():
    if cute is None:
        raise ImportError("cutlass")
    from ctamap.cute import Stamp

    W = 4
    cfg = {"warps": W, "phases": ["loaded", "stored"], "roles": ["worker"]}

    def make(stamp):
        st = Stamp(stamp)

        @cute.kernel
        def k(gX: cute.Tensor, gY: cute.Tensor, gS: cute.Tensor):
            st.start(gS)
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            st.role(gS, "worker")
            st.waited(gS)
            i = bidx * 128 + tidx
            v = gX[i]
            st.phase(gS, "loaded")
            gY[i] = v * 2.0
            st.phase(gS, "stored")
            st.end(gS)

        @cute.jit
        def launch(mX: cute.Tensor, mY: cute.Tensor, mS: cute.Tensor):
            k(mX, mY, mS).launch(grid=[mX.shape[0] // 128, 1, 1], block=[128, 1, 1])

        return launch

    n = 128 * 512
    x = torch.randn(n, device="cuda")
    y = torch.empty_like(x)
    sess = Session([Slot("cute_add", grid=(n // 128,), warps=W, phases=("loaded", "stored"), roles=("worker",))])
    dummy = torch.zeros(16, dtype=torch.int64, device="cuda")
    f0 = cute.compile(make(None), from_dlpack(x), from_dlpack(y), from_dlpack(dummy))
    f0(from_dlpack(x), from_dlpack(y), from_dlpack(dummy))
    f1 = cute.compile(make(cfg), from_dlpack(x), from_dlpack(y), from_dlpack(sess.buf))
    f1(from_dlpack(x), from_dlpack(y), from_dlpack(sess.buf))
    torch.cuda.synchronize()
    assert torch.allclose(y, x * 2)
    st = sess.collect()
    m = sess.build(Graph(["cute_add"]))
    roles = {w.role for c in st.ctas[0] for w in c.warps}
    phases_seen = sum(1 for c in st.ctas[0] for w in c.warps if w.t[4] is not None and w.t[5] is not None)
    return {**check(st, "cute"), "roles": sorted(roles), "warps_with_named_phases": phases_seen,
            "path_us": m["span_us"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frontend", choices=("all", "cute", "triton"), default="all")
    selected = parser.parse_args().frontend
    out = {}
    ok = True
    for name, fn in (("triton", triton_test), ("cute", cute_test)):
        if selected not in ("all", name):
            continue
        try:
            r = fn()
            out[name] = r
            ok = ok and r["missing"] == 0 and r["bad_order"] == 0 and r["ctas"] > 0
        except ImportError as ex:
            out[name] = {"skipped": repr(ex)}
            if selected != "all":
                ok = False
        except Exception:  # noqa: BLE001
            out[name] = {"error": traceback.format_exc()[-3000:]}
            ok = False
    print(json.dumps(out, indent=1))
    print("FRONTENDS_OK" if ok else "FRONTENDS_FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

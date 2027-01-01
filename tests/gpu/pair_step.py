"""`ctamap pair` on the GPU: example 1's three kernels as a CUDA graph with programmatic edges and as plain launches.

    python tests/gpu/pair_step.py OUT_DIR

Checks that the captures join, that the edges stay programmatic in every pass and that the phases are there. A
program whose grid changes in one pass, or that replays two graphs with the same kernels, has to be refused. Prints RES
lines and PAIR_OK / PAIR_FAIL. The same file is the program that is captured (``--step``).
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

KERNELS = Path(__file__).parents[2] / "examples/01_producer_consumer/kernels.cu"


def until(path, seconds=90):
    end = time.monotonic() + seconds
    while not path.exists():
        if time.monotonic() > end:
            raise TimeoutError(str(path))
        time.sleep(0.002)


def program(how, steps, ctas):
    import torch

    from ctamap import Slot, passes
    from ctamap.nvrtc import Kernel, f32, i32, ptr, u64
    from ctamap.session import Session

    run = Path(os.environ["CTAMAP_RUN_DIR"])
    torch.zeros(1, device="cuda")
    src = KERNELS.read_text()
    scale = Kernel.build(src, "scale_kernel")
    pc = Kernel.build(src, "pc_kernel", stamped=True, warps=5)
    reduce = Kernel.build(src, "reduce_kernel", stamped=True, warps=2)
    s = Session(
        [
            Slot("scale", kind="scale_kernel", grid=(264,), stamped=False),
            Slot(
                "pc",
                kind="pc_kernel",
                grid=(ctas,),
                warps=5,
                phases=("load", "compute", "first_full", "mainloop"),
                roles=("loader", "consumer"),
            ),
            Slot("reduce", kind="reduce_kernel", grid=(132,), warps=2),
        ]
    )
    rows = ctas * 8 * 16
    x, w = torch.randn(rows * 256, device="cuda"), torch.randn(256, device="cuda")
    y, part = torch.zeros(rows, device="cuda"), torch.zeros(132, device="cuda")

    def launches():
        stream = torch.cuda.current_stream().cuda_stream
        scale.launch((264,), (256,), [ptr(x), u64(x.numel()), f32(1)], stream)
        pc.launch((ctas,), (160,), [ptr(x), ptr(w), ptr(y), i32(8), i32(20), ptr(s.ptr("pc"))], stream, pdl=True)
        reduce.launch((132,), (256,), [ptr(y), ptr(part), u64(rows), i32(2000), ptr(s.ptr("reduce"))], stream, pdl=True)

    step = launches
    if how == "graph":
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            launches()
        step = graph.replay
    if how == "two-graphs":  # the same launches captured twice
        two = [torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()]
        for g in two:
            with torch.cuda.graph(g):
                launches()

        def step():
            two.append(two.pop(0))
            two[0].replay()

    for _ in range(20):
        step()
    torch.cuda.synchronize()
    (run / "arm").touch()
    until(run / f"armed-{os.getpid()}")
    for i in range(steps):
        if i == steps - 1:
            s.zero()  # only the last step's records are read
            torch.cuda.synchronize()
        step()
        torch.cuda.synchronize()
        time.sleep(0.0002)
    (run / "disarm").touch()
    s.save_raw(
        str(run / "step.raw.json"), extra={"meta": {"key": f"{how}_{rows}", "device": 0, "pass": passes.current()}}
    )
    until(run / f"done-{os.getpid()}")


def pair(out, *args, options=()):
    cmd = [sys.executable, "-m", "ctamap.cli", "pair", "-o", str(out), "--manual", "--wait", *options]
    cmd += ["--", sys.executable, __file__, *args]
    done = subprocess.run(cmd, capture_output=True, text=True)
    print(done.stdout[-6000:], done.stderr[-2500:], flush=True)
    return done


def main(out):
    ok = True
    for how in ("graph", "plain"):
        done = pair(out / how, "--step", how, options=["--json"] if how == "plain" else [])
        ok &= done.returncode == 0
        if done.returncode:
            continue
        (d,) = json.loads((out / how / "pair.json").read_text())["devices"]
        if how == "plain":
            ok &= json.loads(done.stdout)["schema"] == "ctamap.pair/1"  # nothing else on stdout
        by = {k["name"]: k for k in d["launches"] if k["name"]}
        # the normal pass is checked too
        ok &= not any("name its input" in w or "without marks" in w for w in d["warnings"])
        print(
            "RES",
            json.dumps(
                {
                    "how": how,
                    "step": d["step"],
                    "noise_pct": d["unstamped_change_pct"],
                    **{
                        n: {
                            x: k[x]
                            for x in (
                                "normal_own_us",
                                "light_own_us",
                                "light_overhead_pct_rounds",
                                "ordered_overhead_pct_rounds",
                            )
                        }
                        for n, k in by.items()
                    },
                }
            ),
        )
        phases = {(p["role"], p["phase"]) for p in by["pc"]["phases"]}
        ok &= {("loader", "load"), ("consumer", "compute"), ("consumer", "mainloop")} <= phases and d["step"][
            "launches"
        ] == 3
        if how == "graph":
            kinds = {
                e[2]
                for p in (out / how).glob("*/graphs-*.json")
                for g in json.loads(p.read_text())["graphs"]
                for e in g["edges"]
            }
            print("RES", json.dumps({"edge_kinds": sorted(kinds)}))
            ok &= kinds == {"programmatic"}
    done = pair(out / "other", "--step", "graph", "--other-grid-in", "ordered", "--steps", "20")
    ok &= done.returncode == 1 and "has grid" in done.stderr and not (out / "other/pair.json").exists()
    done = pair(out / "two-graphs", "--step", "two-graphs", "--steps", "40")
    ok &= done.returncode == 1 and "2 CUDA graphs with the same kernels" in done.stderr
    print("PAIR_OK" if ok else "PAIR_FAIL")
    return not ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", type=Path)
    ap.add_argument("--step", choices=("graph", "plain", "two-graphs"))
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--other-grid-in", default="", help="pass that runs a step of another size: pair has to refuse it")
    a = ap.parse_args()
    if a.step:
        program(a.step, a.steps, 132 if a.other_grid_in == os.environ.get("CTAMAP_PASS") else 264)
    else:
        sys.exit(main(a.out))

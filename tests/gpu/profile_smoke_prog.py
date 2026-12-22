"""Toy program for `ctamap profile` (tests/gpu/profile_smoke.sh): a parent and two spawned worker processes, each
replaying a captured CUDA graph on two streams for --seconds. With --gpus N,
use one process per GPU and signal readiness after every graph is captured."""
import argparse
import os
from pathlib import Path
import time

import torch
import torch.multiprocessing as mp


def work(rank, seconds, gpus=1, ready=None):
    torch.cuda.set_device((rank + 1) % gpus)
    a = torch.randn(1024, 1024, device="cuda")
    b = torch.randn(1024, 1024, device="cuda")
    s1 = torch.cuda.Stream()
    g = torch.cuda.CUDAGraph()
    for _ in range(3):
        (torch.relu(a @ b) + 1).sum()
    torch.cuda.synchronize()
    with torch.cuda.graph(g):
        x = torch.relu(a @ b)
        s1.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s1):
            y = a * 2
        torch.cuda.current_stream().wait_stream(s1)
        z = x + y
    if ready is not None:
        ready.wait(timeout=90)
        if rank == -1:
            Path(os.environ["CTAMAP_RUN_DIR"], "ready").write_text("ready\n")
    end = time.time() + seconds
    while time.time() < end:
        g.replay()
        torch.cuda.synchronize()
        time.sleep(0.0005)
    print(f"worker {rank} done", float(z.sum()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--gpus", type=int, default=1)
    a = ap.parse_args()
    if not 1 <= a.gpus <= torch.cuda.device_count():
        ap.error("--gpus exceeds the available CUDA devices")
    ctx = mp.get_context("spawn")
    workers = 2 if a.gpus == 1 else a.gpus - 1
    ready = ctx.Barrier(a.gpus) if a.gpus > 1 else None
    ps = [ctx.Process(target=work, args=(r, a.seconds, a.gpus, ready)) for r in range(workers)]
    for p in ps:
        p.start()
    try:
        work(-1, a.seconds, a.gpus, ready)
    finally:
        for p in ps:
            p.join(timeout=a.seconds + 10)
            if p.is_alive():
                p.terminate()
                p.join()
    if any(p.exitcode != 0 for p in ps):
        raise RuntimeError("a GPU worker failed")

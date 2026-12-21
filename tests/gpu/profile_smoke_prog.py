"""Toy program for `ctamap profile` (tests/gpu/profile_smoke.sh): a parent and two spawned worker processes, each
replaying a captured CUDA graph (matmul -> relu -> add on two streams) on one GPU for --seconds."""
import argparse
import time

import torch
import torch.multiprocessing as mp


def work(rank, seconds):
    torch.cuda.set_device(0)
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
    end = time.time() + seconds
    while time.time() < end:
        g.replay()
        torch.cuda.synchronize()
        time.sleep(0.0005)
    print(f"worker {rank} done", float(z.sum()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=20)
    a = ap.parse_args()
    ctx = mp.get_context("spawn")
    ps = [ctx.Process(target=work, args=(r, a.seconds)) for r in range(2)]
    for p in ps:
        p.start()
    work(-1, a.seconds)
    for p in ps:
        p.join()

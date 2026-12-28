"""Installed CLI fixture: selective warp marks plus PM, using the existing producer/consumer kernels."""
import argparse
import os
from pathlib import Path
import time

import torch
import torch.multiprocessing as mp

from ctamap import Slot
from ctamap.session import Session
from ctamap.nvrtc import ClockProbe, Kernel, ptr, i32, u64, f32


def wait(path, seconds=90):
    until = time.monotonic()+seconds
    while not path.exists():
        if time.monotonic() >= until:
            raise TimeoutError(str(path))
        time.sleep(.002)


def main(device=0, ready=None, paired=False):
    run = Path(os.environ['CTAMAP_RUN_DIR'])
    torch.cuda.set_device(device)
    torch.zeros(1, device='cuda')  # loading a module needs a current context; set_device alone can leave it null
    source = (Path(__file__).parents[2]/'examples/01_producer_consumer/kernels.cu').read_text()
    scale = Kernel.build(source, 'scale_kernel')
    pc = Kernel.build(source, 'pc_kernel', True, warps=5)
    reduce = Kernel.build(source, 'reduce_kernel')
    normal = Kernel.build(source, 'pc_kernel')
    session = Session([Slot('pc', grid=(264,), warps=5,
                            phases=('load', 'compute', 'first_full', 'mainloop'), roles=('loader', 'consumer'))])
    probes = [ClockProbe(32, window=i) for i in range(2)] if paired else [ClockProbe(32)]
    rows = 264*8*16
    x = torch.randn(rows*256, device='cuda')
    weights = torch.randn(256, device='cuda')
    y = torch.zeros(rows, device='cuda')
    partial = torch.zeros(132, device='cuda')
    stream = torch.cuda.current_stream().cuda_stream

    def step(stamped):
        scale.launch((264,), (256,), [ptr(x), u64(x.numel()), f32(1)], stream)
        args = [ptr(x), ptr(weights), ptr(y), i32(8), i32(200)]
        if stamped:
            args.append(ptr(session.ptr('pc')))
        (pc if stamped else normal).launch((264,), (160,), args, stream, pdl=True)
        reduce.launch((132,), (256,), [ptr(y), ptr(partial), u64(rows), i32(2000)], stream, pdl=True)

    for _ in range(3):
        step(False)
    session.zero()
    torch.cuda.synchronize()
    if ready is not None:
        ready.wait(timeout=120)
    if device == 0:
        (run/'ready').touch()
    if paired:
        (run/'arm').touch()
    wait(run/f'armed-{os.getpid()}')
    for index, probe in enumerate(probes):
        if paired:
            path = run/f'pm-{index}'
            wait(path/'pm-ready')
            (path/'arm').touch()
            wait(path/'pm-started')
        probe.enqueue(stream, 0, 16)
        step(True)
        probe.enqueue(stream, 16, 16)
        torch.cuda.synchronize()
        if paired:
            (path/'disarm').touch()
            if index + 1 == len(probes):
                (run/'disarm').touch()
        name = 'focused.raw.json' if ready is None else f'focused.gpu{device}.raw.json'
        if index + 1 < len(probes):
            name = f'window{index}.raw.json'
        session.save_raw(str(run/name), extra={
            'clock_probes': probe.collect(), 'meta': {'device': device, 'target': 'pc_kernel', 'level': 3}})
        if index + 1 < len(probes):
            session.zero()
            torch.cuda.synchronize()
    wait(run/'disarm')
    wait(run/f'done-{os.getpid()}')
    print('SELECTIVE_STAMP_WORKLOAD_PASS')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpus', type=int, default=1)
    parser.add_argument('--paired', action='store_true')
    args = parser.parse_args()
    if args.paired and args.gpus != 1:
        parser.error('--paired requires one GPU')
    if not 1 <= args.gpus <= torch.cuda.device_count():
        parser.error('--gpus exceeds available CUDA devices')
    if args.gpus == 1:
        main(paired=args.paired)
    else:
        ctx = mp.get_context('spawn')
        ready = ctx.Barrier(args.gpus)
        workers = [ctx.Process(target=main, args=(device, ready)) for device in range(1, args.gpus)]
        for worker in workers:
            worker.start()
        try:
            main(0, ready)
        finally:
            for worker in workers:
                worker.join(timeout=120)
                if worker.is_alive():
                    worker.terminate()
                    worker.join()
        if any(worker.exitcode != 0 for worker in workers):
            raise RuntimeError('a stamped GPU worker failed')

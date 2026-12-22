"""Package-owned PM worker for arbitrary profiled commands; reuses counters.PmSampler."""
from __future__ import annotations

import ctypes
import json
from pathlib import Path
import sys
import time

from .counters import PmSampler, save


def _write(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data))
    temporary.replace(path)


def collect(run: Path, devices: list[int], interval_ns: int, manual: bool = False, focus: str = "tensor"):
    samplers, contexts, active = [], {}, []
    driver = None
    try:
        driver = ctypes.CDLL('libcuda.so.1')
        driver.cuDevicePrimaryCtxRetain.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int]
        driver.cuCtxSetCurrent.argtypes = [ctypes.c_void_p]

        def check(result):
            if result:
                raise RuntimeError(f'CUDA driver returned {result}')

        check(driver.cuInit(0))
        for device in devices:
            context = ctypes.c_void_p()
            check(driver.cuDevicePrimaryCtxRetain(ctypes.byref(context), device))
            contexts[device] = context
            check(driver.cuCtxSetCurrent(context))
            samplers.append(PmSampler(device, interval_ns=interval_ns, focus=focus))
            missing = {'dram_read_pct', 'dram_write_pct', 'tensor_pct' if focus == 'tensor' else 'fma_pct'} - {
                label for label, _ in samplers[-1].metrics}
            if missing:
                raise RuntimeError(f'device {device}: required counters unavailable: {sorted(missing)}')
        _write(run / 'pm-ready', {'devices': devices})
        trigger = 'arm' if manual else 'pm-start'
        while not (run / trigger).exists():
            if (run / 'disarm').exists():
                raise RuntimeError('capture ended before PM sampling started')
            time.sleep(.002)
        for sampler in samplers:
            check(driver.cuCtxSetCurrent(contexts[sampler.device]))
            begin = sampler.timestamp()
            sampler.start()
            active.append((sampler, begin))
        _write(run / 'pm-started', {'devices': devices})
        while not (run / 'disarm').exists():
            time.sleep(.002)
        files, errors = [], []
        stopped = []
        for sampler, begin in active:
            check(driver.cuCtxSetCurrent(contexts[sampler.device]))
            sampler.stop_sampling()
            stopped.append((sampler, begin, sampler.timestamp()))
        for sampler, begin, end in stopped:
            check(driver.cuCtxSetCurrent(contexts[sampler.device]))
            timeline = sampler.read_samples()
            timeline.meta.update({'pass': 'same', 'begin_ns': begin, 'end_ns': end,
                                  'clock': 'CUPTI PM sample timestamps',
                                  'alignment': {'method': 'unmodified timestamps', 'verified': False,
                                                'error_ns': None}})
            name = f'counters-device-{sampler.device}.json'
            save(timeline, str(run / name))
            files.append(name)
            if timeline.overflow or not len(timeline):
                errors.append(f'device {sampler.device}: overflow or empty counter capture')
        active.clear()
        _write(run / 'pm-done', {'files': files, 'errors': errors})
    except Exception as exc:
        _write(run / 'pm-error', {'error': f'{type(exc).__name__}: {exc}'})
        return 1
    finally:
        for sampler in samplers:
            driver.cuCtxSetCurrent(contexts[sampler.device])
            sampler.close()
        if driver is not None:
            for device in contexts:
                driver.cuDevicePrimaryCtxRelease(device)
    return 0


if __name__ == '__main__':
    sys.exit(collect(Path(sys.argv[1]), [int(x) for x in sys.argv[2].split(',')],
                     int(sys.argv[3]), sys.argv[4] == 'manual', sys.argv[5] if len(sys.argv) > 5 else 'tensor'))

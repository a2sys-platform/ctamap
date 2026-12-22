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


def collect(run: Path, devices: list[int], interval_ns: int, manual: bool = False, focus: str = "tensor",
            image_samples: int | None = None, following=()):
    windows = (run, *following)
    if any((path / 'pm-stopped').exists() for path in windows):
        raise ValueError("PM window already stopped")
    if len(set(windows)) != len(windows):
        raise ValueError("PM windows require distinct directories")
    samplers, contexts = [], {}
    driver = None
    # Worker wall time only. These are neither GPU timestamps nor workload slowdown.
    clock = time.monotonic_ns
    start = clock()
    failure = None
    cleanup_errors = []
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
            options = {} if image_samples is None else {"max_samples": image_samples}
            samplers.append(PmSampler(device, interval_ns=interval_ns, focus=focus, **options))
            missing = {'dram_read_pct', 'dram_write_pct', 'tensor_pct' if focus == 'tensor' else 'fma_pct'} - {
                label for label, _ in samplers[-1].metrics}
            if missing:
                raise RuntimeError(f'device {device}: required counters unavailable: {sorted(missing)}')
        for index, run in enumerate(windows):
            active = []
            if index:
                start = clock()
            ready = clock()
            _write(run / 'pm-ready', {'devices': devices})
            trigger = 'arm' if manual else 'pm-start'
            while not (run / trigger).exists():
                if (run / 'disarm').exists():
                    raise RuntimeError('capture ended before PM sampling started')
                time.sleep(.002)
            trigger_seen = clock()
            for sampler in samplers:
                check(driver.cuCtxSetCurrent(contexts[sampler.device]))
                begin = sampler.timestamp()
                sampler.start()
                active.append((sampler, begin))
            started = clock()
            _write(run / 'pm-started', {'devices': devices})
            while not (run / 'disarm').exists():
                time.sleep(.002)
            disarmed = clock()
            files, errors = [], []
            stopped = []
            for sampler, begin in active:
                check(driver.cuCtxSetCurrent(contexts[sampler.device]))
                sampler.stop_sampling()
                stopped.append((sampler, begin, sampler.timestamp()))
            stopped_at = clock()
            # Safe to copy stamp buffers now. Decode can still fail; wait for saved/done before publishing.
            _write(run / 'pm-stopped', {'devices': devices, 'stopped_monotonic_ns': stopped_at})
            decode_ns = save_ns = 0
            for sampler, begin, end in stopped:
                check(driver.cuCtxSetCurrent(contexts[sampler.device]))
                before = clock()
                timeline = sampler.read_samples()
                decoded = clock()
                decode_ns += decoded - before
                # CPU offsets from pm-stopped, never the GPU sample clock.
                timeline.meta['decode_from_stop_ns'] = [before - stopped_at, decoded - stopped_at]
                if image_samples is not None:
                    timeline.meta["native_decode"]["image_samples"] = image_samples
                timeline.meta.update({'pass': 'same', 'begin_ns': begin, 'end_ns': end,
                                      'clock': 'CUPTI PM sample timestamps',
                                      'alignment': {'method': 'unmodified timestamps', 'verified': False,
                                                    'error_ns': None}})
                name = f'counters-device-{sampler.device}.json'
                before = clock()
                save(timeline, str(run / name))
                save_ns += clock() - before
                files.append(name)
                if timeline.overflow or not len(timeline):
                    errors.append(f'device {sampler.device}: overflow or empty counter capture')
            cleanup = clock()
            timings = {'setup': ready - start, 'wait_for_trigger': trigger_seen - ready,
                       'start': started - trigger_seen,
                       'sampling_window': disarmed - started, 'stop': stopped_at - disarmed,
                       'decode': decode_ns, 'save': save_ns,
                       'postprocess': cleanup - stopped_at - decode_ns - save_ns,
                       'cleanup': 0}
            if index + 1 < len(windows):
                if errors:
                    raise RuntimeError('; '.join(errors))
                # Data saved; context intentionally still resident until final pm-done.
                _write(run / 'pm-saved', {'files': files, 'errors': [], 'worker_wall_ns': timings})
    except Exception as exc:
        failure = f'{type(exc).__name__}: {exc}'
    finally:
        for sampler in samplers:
            try:
                check(driver.cuCtxSetCurrent(contexts[sampler.device]))
                sampler.close()
            except Exception as exc:
                cleanup_errors.append(f'close device {sampler.device}: {exc}')
        for device in contexts:
            try:
                check(driver.cuDevicePrimaryCtxRelease(device))
            except Exception as exc:
                cleanup_errors.append(f'release device {device}: {exc}')
    if failure or cleanup_errors:
        _write(run / 'pm-error', {'error': '; '.join(filter(None, [failure, *cleanup_errors]))})
        return 1
    # Publish only after context release: the caller can start its next request immediately.
    # Disjoint stages: waiting for the caller to arm may include model loading.
    timings['cleanup'] = clock() - cleanup
    _write(run / 'pm-done', {'files': files, 'errors': errors, 'worker_wall_ns': timings})
    return 0


if __name__ == '__main__':
    sys.exit(collect(Path(sys.argv[1]), [int(x) for x in sys.argv[2].split(',')],
                     int(sys.argv[3]), sys.argv[4] == 'manual', sys.argv[5] if len(sys.argv) > 5 else 'tensor',
                     int(sys.argv[6]) if len(sys.argv) > 6 else None, tuple(map(Path, sys.argv[7:]))))

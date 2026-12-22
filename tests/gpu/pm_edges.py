"""Measure apparent PM edge lag from phase_alignment.py artifacts, without shifting samples."""
import json
from pathlib import Path
import sys

from ctamap.counters import Timeline


def measure(run, row, phase, label, fraction=0.5):
    clock = row['clock']
    assert clock['consistent'] and not run.overflow and not run.offset_ns
    index = run.labels.index(label)
    level = row['phases'][phase]['mean_pct'][label]
    assert level > 10
    bounds = row['boundaries_globaltimer']
    for edge in (0, 1):
        times = sorted(b[2 * phase + edge] for b in bounds)
        # Subtract the epoch in integers before interpolation.
        center = times[len(times)//2]
        ref = center + clock['offset_ns']
        samples = [(a-ref, b-ref, v[index]) for a,b,v in zip(run.t0,run.t1,run.values)
                   if times[0]-20000 <= a-clock['offset_ns'] <= times[-1]+20000]
        hot = [i for i, (_,_,v) in enumerate(samples) if v >= level*fraction]
        if not hot:
            raise ValueError(f'{label}: no crossing at phase {phase}, edge {edge}')
        i = hot[-1] if edge else hot[0]
        if not 0 < i < len(samples)-1:
            raise ValueError('edge outside search window')
        j = i+1 if edge else i-1
        a,b,v = samples[i]
        c,d,w = samples[j]
        if (edge and b != c) or (not edge and d != a):
            raise ValueError('sample gap at transition')
        lag = (a+b)/2 + ((c+d)-(a+b))/2 * (v-level*fraction)/(v-w)
        # Include the full bracketing bins and the earliest/latest warp times.
        # This is not a bound on systematic CUPTI error or memory drain time.
        bracket = [min(a,c) + center-times[-1] - clock['error_bound_ns'],
                   max(b,d) + center-times[0] + clock['error_bound_ns']]
        yield dict(bracket_ns=bracket, metric=label, phase=phase, edge='end' if edge else 'start',
                   lag_ns=round(lag), spread_ns=times[-1]-times[0],
                   sample_ns=b-a, clock_bound_ns=clock['error_bound_ns'])


def analyze(root, fraction=0.5):
    rows = json.loads((root/'report.json').read_text())['runs']
    for n,row in enumerate(rows):
        if row['overflow'] or row['warp_boundary_max_error_ns'] >= 2000:
            raise ValueError('overflow or unreliable timing boundaries')
        run = Timeline.from_json(json.loads((root/str(n)/'counters-device-0.json').read_text()))
        compute = 'tensor_pct' if 'tensor_pct' in run.labels else 'fma_pct'
        for phase in range(4):
            for label in (('dram_read_pct','dram_write_pct') if phase%2 else (compute,)):
                for item in measure(run,row,phase,label,fraction):
                    yield dict(run=n, **item)


if __name__ == '__main__':
    print(json.dumps(list(analyze(Path(sys.argv[1]))), indent=2))

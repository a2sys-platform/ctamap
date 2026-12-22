"""Ground truth for the offline transition diagnostic, including epoch precision."""
import pytest

from ctamap.counters import Timeline
from gpu.pm_edges import measure


@pytest.mark.parametrize("delay", [-4000, 0, 4000])
def test_edge_sign_and_gap(delay):
    epoch = 1_800_000_000_000_000_027
    row = dict(clock=dict(consistent=True, offset_ns=137, error_bound_ns=32),
               phases=[dict(mean_pct=dict(tensor_pct=80))],
               boundaries_globaltimer=[[epoch-137, epoch-137+100000]])
    times = list(range(-30000, 130000, 2000))
    samples = Timeline([], ["tensor_pct"], [epoch+t for t in times],
                       [epoch+t+2000 for t in times],
                       [[80 if delay <= t < delay+100000 else 0] for t in times])
    result = list(measure(samples, row, 0, 'tensor_pct'))
    assert [x['lag_ns'] for x in result] == [delay, delay]
    samples.t0[times.index(delay)] += 500
    with pytest.raises(ValueError, match='gap'):
        list(measure(samples, row, 0, 'tensor_pct'))

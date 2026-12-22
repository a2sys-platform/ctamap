"""Counter evidence must survive selection and conversion to viewer data."""
from ctamap import counters


def test_missing_and_incompatible_metrics_remain_explained(monkeypatch):
    def accepts(metrics, device):
        assert device == 3
        if 'unsupported' in metrics:
            return 'metric unavailable'
        if len(metrics) > 1:
            return 'requires two passes'
        return None

    monkeypatch.setattr(counters, 'accepts', accepts)
    diagnostics = {}
    selected = counters.pick_metrics(3, [('compute', ['good']),
                                         ('hbm', ['unsupported']),
                                         ('l2', ['other'])], diagnostics)
    assert selected == [('compute', 'good')]
    assert diagnostics['requested_labels'] == ['compute', 'hbm', 'l2']
    assert diagnostics['missing_metrics']['hbm']['candidates'][0]['reason'] == 'metric unavailable'
    assert diagnostics['missing_metrics']['l2']['detail'] == 'requires two passes'


def test_viewer_strips_preserve_overflow_and_measurement_provenance():
    timeline = counters.Timeline(['metric'], ['compute'], [1000], [2000], [[30]],
                                overflow=True, meta={'scope': 'device', 'missing_metrics': {'hbm': 'unavailable'},
                                                     'alignment': {'method': 'separate-pass'}})
    restored = counters.Timeline.from_json(timeline.to_json())
    strips = restored.strips(1000, 1000)
    assert strips['samples'] == [[0.0, 1.0, 30]]
    assert strips['overflow'] is True
    assert strips['meta'] == timeline.meta


def test_summary_overlay_and_view_share_counter_provenance():
    from common import small_map
    from ctamap import overlay, summary, view

    m = small_map()
    m['counters'] = {'labels': ['sm_active_pct'], 'samples': [[0, 10, 40]],
                     'interval_ns': 2000, 'overflow': True,
                     'meta': {'missing_metrics': {'tensor_pct': {'reason': 'unavailable'}}}}
    expected = counters.evidence(m['counters'])
    assert expected['pass'] == 'unknown'
    assert len(expected['warnings']) == 4
    for result in (summary.summarize(m)['counters'], overlay.Overlay(m).meta(),
                   view.view_model(m)['counters']['evidence']):
        assert all(result[k] == v for k, v in expected.items())
    assert 'Counter evidence' in view.render_html(m)
    m['counters']['pass'] = 'separate'
    m['counters']['meta']['alignment'] = {'method': 'kernel-warp', 'error_ns': None}
    assert counters.evidence(m['counters'])['pass'] == 'separate'
    assert 'separate execution' in counters.evidence(m['counters'])['warnings'][0]


def test_separate_pass_warp_retains_overflow_and_does_not_claim_accuracy():
    from ctamap import align
    timeline = counters.Timeline(['metric'], ['compute'], [1000], [2000], [[30]],
                                overflow=True, meta={'missing_metrics': {'hbm': 'unavailable'}})
    warp = align.kernel_warp({'a': (0, 1000)}, {'a': (0, 2000)})
    strips = align.strips_on_map(timeline, warp, 1000, 2000)
    result = counters.evidence(strips)
    assert result['pass'] == 'separate' and result['overflow']
    assert result['alignment']['error_ns'] is None
    assert result['alignment']['warp']['stretch'] == 2
    assert result['missing_metrics'] == timeline.meta['missing_metrics']


def test_cli_counter_worker_reuses_sampler_and_preserves_raw_clock(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from ctamap import counter_capture
    events = []
    driver = SimpleNamespace(**{name: (lambda *args: 0) for name in (
        'cuInit', 'cuDevicePrimaryCtxRetain', 'cuCtxSetCurrent', 'cuDevicePrimaryCtxRelease')})
    monkeypatch.setattr(counter_capture.ctypes, 'CDLL', lambda name: driver)

    class Sampler:
        metrics = [(label, label) for label in ('dram_read_pct', 'dram_write_pct', 'tensor_pct')]
        def __init__(self, device, interval_ns):
            self.device = device
        def timestamp(self):
            return 10000
        def start(self):
            events.append('start')
        def stop_sampling(self):
            events.append('stop')
        def read_samples(self):
            events.append('decode')
            return counters.Timeline(['m'], ['dram_read_pct'], [1200], [1400], [[55]])
        def close(self):
            events.append('close')
    monkeypatch.setattr(counter_capture, 'PmSampler', Sampler)
    (tmp_path/'pm-start').touch()
    (tmp_path/'disarm').touch()
    assert counter_capture.collect(tmp_path, [0, 1], 2000) == 0
    timeline = counters.load(str(tmp_path/'counters-device-0.json'))
    assert timeline.t0 == [1200] and timeline.t1 == [1400]
    assert timeline.meta['pass'] == 'same'
    assert timeline.meta['alignment']['verified'] is False
    assert events == ['start', 'start', 'stop', 'stop', 'decode', 'decode', 'close', 'close']
    assert (tmp_path/'counters-device-1.json').exists()


def test_stale_first_pm_sample_is_excluded_not_clipped_or_hidden():
    # Observed H100/CUPTI13: first sample starts at the previous capture's end,
    # spans a 2.2-second decode gap, then ordinary 2us samples follow.
    timeline = counters.Timeline(['m'], ['tensor_pct'], [1000, 2200002000, 2200004000],
                                [2200002000, 2200004000, 2200006000], [[99], [20], [40]])
    timeline.trim_to_acquisition(2200000000, 2200010000)
    assert timeline.t0 == [2200002000, 2200004000]
    assert timeline.mean_in(0, 10000, base_ns=2200000000) == [30]
    rejected = timeline.meta['excluded_samples']
    assert rejected == [{'index': 0, 'start_ns': 1000, 'end_ns': 2200002000, 'values': [99],
                         'reason': 'outside acquisition bounds'}]
    assert counters.Timeline.from_json(timeline.to_json()).meta['excluded_samples'] == rejected

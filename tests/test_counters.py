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

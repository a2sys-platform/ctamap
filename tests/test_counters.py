"""Counter evidence must survive selection and conversion to viewer data."""
import json

import pytest

from ctamap import counters


def test_invalid_pm_timestamps_retain_original_indices_and_values():
    tl = counters.Timeline(["m"], ["read"], [0, 10, 20, 30, 40], [10, 20, 19, 40, 50],
                           [[float("nan")], [1], [2], [3], [4]])
    assert tl.clean() == 2 and tl.clean() == 0
    assert tl.t0 == [10, 30, 40] and tl.meta["dropped_samples"] == 2
    assert [(r["index"], r["start_ns"], r["end_ns"], r["values"]) for r in tl.meta["invalid_samples"]] == [
        (0, 0, 10, [None]), (2, 20, 19, [2])]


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


@pytest.mark.parametrize("reject", [False, True])
def test_host_selection_opens_only_final_set_unless_device_rejects(monkeypatch, reject):
    from types import SimpleNamespace

    opened = []
    def open_session(device, names, interval, size, capacity):
        opened.append(names)
        return -1 if reject and b"fast" in names else 0

    probes = []
    native = SimpleNamespace(pms_probe_begin=lambda device: 123, pms_probe_end=probes.append,
                             pms_probe_config=lambda handle, names: 0, pms_open=open_session,
                             pms_close=lambda handle: None)
    monkeypatch.setattr(counters._Lib, "_inst", SimpleNamespace(L=native, err=lambda: "incompatible config"))
    monkeypatch.setattr(counters, "STRIPS", [("a", ["fast", "safe"]), ("b", ["read"]), ("c", ["write"])])
    ticks = iter([0, 4, 10, 18, 31, 43])
    monkeypatch.setattr(counters, "perf_counter_ns", lambda: next(ticks))
    sampler = counters.PmSampler()
    assert probes == [123]
    assert sampler.selection["sampler_setup_ns"] == {
        "library": 4, "selection": 19 if reject else 6, "open": 20 if reject else 8}
    if reject:
        assert sampler.selection["config_retry"] == "incompatible config"
        assert opened[-1] == b"safe,read,write"
    else:
        assert opened == [b"fast,read,write"]
    assert [label for label, _ in sampler.metrics] == ["a", "b", "c"]
    sampler.close()


def test_reload_saturated_image_even_when_driver_reported_no_overflow():
    tl = counters.Timeline(["m"], ["read"], [10], [20], [[0]])
    tl.meta["native_decode"] = dict(image_samples=2, raw_samples=2, chunks=2)
    loaded = counters.Timeline.from_json(tl.to_json())
    assert loaded.overflow and len(loaded) == 1
    assert any("capacity" in msg for msg in counters.evidence(loaded.to_json())["warnings"])
    tl.meta["native_decode"]["periodic"] = True
    assert not counters.Timeline.from_json(tl.to_json()).overflow


def test_reused_sampler_isolates_windows_and_charges_setup_once(monkeypatch):
    from types import SimpleNamespace

    clock = iter([100, 200, 300, 400, 500, 600])
    windows = iter([[(110, 120, 7)], [(190, 310, 9), (320, 330, 0)], []])

    def read(handle, starts, ends, values, count):
        rows = next(windows)
        for i, (a, b, v) in enumerate(rows):
            starts[i], ends[i], values[i] = a, b, v
        return len(rows)

    counts = iter([1, 2, 1])
    native = SimpleNamespace(pms_open=lambda *args: 0, pms_timestamp=lambda: next(clock),
                             pms_start=lambda h: 0, pms_stop=lambda h: 0, pms_decode=lambda h: 0,
                             pms_read=read, pms_count=lambda h: next(counts), pms_overflow=lambda h: 0,
                             pms_decode_stats=lambda h, stats: 0, pms_close=lambda h: None)
    monkeypatch.setattr(counters._Lib, "_inst", SimpleNamespace(L=native, err=lambda: "short read"))
    sampler = counters.PmSampler(metrics=[("test", "m")], max_samples=2)
    sampler.start()
    first = sampler.stop()
    sampler.start()
    second = sampler.stop()
    assert first.values == [[7]] and second.values == [[0]]
    assert not first.overflow
    assert second.overflow and second.meta["image_capacity_reached"]
    assert first.meta["acquisition_index"] == 1 and "sampler_setup_ns" in first.meta
    assert second.meta["acquisition_index"] == 2 and "sampler_setup_ns" not in second.meta
    assert second.meta["excluded_samples"][0]["start_ns"] == 190
    sampler.start()
    with pytest.raises(RuntimeError, match="expected 1 PM samples, read 0"):
        sampler.stop()
    sampler.close()


def test_batch_probe_preserves_priority_and_retries_incompatible_tail(monkeypatch):
    calls = []
    def probe(metrics, device):
        calls.append(tuple(metrics))
        if 'x' in metrics and 'a' in metrics:
            return 'incompatible'
    monkeypatch.setattr(counters, 'accepts', probe)
    strips = [(k, [k]) for k in 'abcdef']
    assert counters.pick_metrics(strips=strips) == [(k, k) for k in 'abcdef']
    assert len(calls) == 2
    strips[4] = ('e', ['x', 'e'])
    assert counters.pick_metrics(strips=strips) == [(k, k) for k in 'abcdef']
    strips[1] = ('b', [])
    assert counters.pick_metrics(strips=strips) == [(k, k) for k in 'acdef']


def test_viewer_strips_preserve_overflow_and_measurement_provenance():
    timeline = counters.Timeline(['metric'], ['compute'], [1000], [2000], [[30]],
                                overflow=True, meta={'scope': 'device', 'missing_metrics': {'hbm': 'unavailable'},
                                                     'alignment': {'method': 'separate-pass'}})
    restored = counters.Timeline.from_json(timeline.to_json())
    strips = restored.strips(1000, 1000)
    assert strips['samples'] == [[0.0, 1.0, 30]]
    assert strips['overflow'] is True
    assert strips['meta'] == timeline.meta


def test_counter_gaps_clip_padding_and_distinguish_zero_from_missing():
    c = {"labels": ["a", "b"], "samples": [[4, 7, 0, None], [-1, 1, 0, 0], [1, 3, None, 0], [2, 4, None, 0]]}
    assert counters.evidence(c, 5)["unmeasured_us"] == {"a": [[1, 4]], "b": [[4, 5]]}


def test_summary_overlay_and_view_share_counter_provenance():
    from common import small_map
    from ctamap import overlay, summary, view

    m = small_map()
    m['counters'] = {'labels': ['sm_active_pct'], 'samples': [[0, 10, 40]],
                     'interval_ns': 2000, 'overflow': True,
                     'meta': {'missing_metrics': {'tensor_pct': {'reason': 'unavailable'}}}}
    m['counters']['meta'].update(dropped_samples=2, excluded_samples=[{'index': 0}])
    expected = counters.evidence(m['counters'], m['span_us'])
    assert expected['dropped_samples'] == 2 and expected['excluded_sample_count'] == 1
    assert any('2 invalid timestamps' in msg for msg in expected['warnings'])
    assert expected['pass'] == 'unknown'
    assert expected['unmeasured_us'] == {'sm_active_pct': [[10, 1000]]}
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


@pytest.mark.parametrize("n", [0, 4096, 4097])
def test_saved_samples_match_in_memory_json_across_batches(tmp_path, n):
    starts = [10**18 + 2000 * i for i in range(n)]
    rows = [[1.25, None] for _ in starts]
    if rows:
        rows[-1] = [float("nan"), float("inf")]
    timeline = counters.Timeline(["a", "b"], ["tensor", "read"], starts,
                                 [t + 2000 for t in starts], rows, 2000, -0.5, True,
                                 {"note": 'µs "quoted"\n', "device": 0})
    path = tmp_path / "samples.json"
    counters.save(timeline, path)
    assert json.loads(path.read_text()) == timeline.to_json()
    assert counters.load(path).to_json() == timeline.to_json()


@pytest.mark.parametrize("release_code,reuse", [(0, False), (201, False), (0, True), (201, True), (0, "abort")])
def test_cli_counter_worker_reuses_sampler_and_preserves_raw_clock(tmp_path, monkeypatch, release_code, reuse):
    from types import SimpleNamespace
    from ctamap import counter_capture
    events = []
    driver = SimpleNamespace(**{name: (lambda *args: 0) for name in (
        'cuInit', 'cuDevicePrimaryCtxRetain', 'cuCtxSetCurrent', 'cuDevicePrimaryCtxRelease')})
    current = None
    def retain(pointer, device):
        pointer._obj.value = device + 1
        return 0
    def select(context):
        nonlocal current
        current = context.value - 1
        return 0
    def release(device):
        assert not (tmp_path/'pm-done').exists()
        events.append(f'release {device}')
        return release_code if device == 0 else 0
    driver.cuDevicePrimaryCtxRelease = release
    driver.cuDevicePrimaryCtxRetain = retain
    driver.cuCtxSetCurrent = select
    monkeypatch.setattr(counter_capture.ctypes, 'CDLL', lambda name: driver)

    class Sampler:
        metrics = [(label, label) for label in ('dram_read_pct', 'dram_write_pct', 'tensor_pct')]
        def __init__(self, device, interval_ns, focus="tensor"):
            assert current == device
            self.device = device
        def timestamp(self):
            assert current == self.device
            return 10000
        def start(self):
            assert current == self.device
            events.append('start')
        def stop_sampling(self):
            assert current == self.device
            window = first if events.count('start') == 2 else tmp_path
            assert not (window/'pm-stopped').exists()
            events.append('stop')
        def read_samples(self):
            assert current == self.device
            window = first if events.count('start') == 2 else tmp_path
            stopped = json.loads((window/'pm-stopped').read_text())
            assert stopped['devices'] == [0, 1] and stopped['stopped_monotonic_ns'] in ticks[:-1]
            assert events.count('start') == events.count('stop')
            assert not (window/'pm-saved').exists() and not (window/'pm-done').exists()
            events.append('decode')
            return counters.Timeline(['m'], ['dram_read_pct'], [1200], [1400], [[55]])
        def close(self):
            assert current == self.device
            events.append('close')
    monkeypatch.setattr(counter_capture, 'PmSampler', Sampler)
    (tmp_path/'pm-start').touch()
    (tmp_path/'disarm').touch()
    ticks = []
    def clock():
        ticks.append(len(ticks) * 123)
        return ticks[-1]
    monkeypatch.setattr(counter_capture.time, 'monotonic_ns', clock)
    first = tmp_path / 'first' if reuse else tmp_path
    if reuse:
        first.mkdir()
        (first/'pm-start').touch()
        (first/'disarm').touch()
    if reuse == "abort":
        (tmp_path/'pm-start').unlink()
    result = counter_capture.collect(first, [0, 1], 2000, following=(tmp_path,) if reuse else ())
    if reuse:
        assert not (first/'pm-done').exists()
        initial = json.loads((first/'pm-saved').read_text())
        assert initial['worker_wall_ns']['cleanup'] == 0
        assert all((first/name).exists() for name in initial['files'])
    assert events[-2:] == ['release 0', 'release 1']
    if reuse == "abort":
        assert result == 1 and not (tmp_path/'pm-done').exists()
        assert "ended before" in json.loads((tmp_path/'pm-error').read_text())['error']
        assert events.count('start') == 2 and events.count('close') == 2
        return
    if release_code:
        assert result == 1 and not (tmp_path/'pm-done').exists()
        assert 'release device 0' in json.loads((tmp_path/'pm-error').read_text())['error']
        return
    assert result == 0
    times = json.loads((tmp_path/'pm-done').read_text())['worker_wall_ns']
    if reuse:
        assert sum(times.values()) + sum(initial['worker_wall_ns'].values()) == ticks[-1] - ticks[0] - 123
    else:
        assert sum(times.values()) == ticks[-1] - ticks[0]
    assert times['wait_for_trigger'] == 123
    assert times['decode'] == times['save'] == 246
    assert times['postprocess'] > 0
    assert min(times.values()) >= 0
    timeline = counters.load(str(tmp_path/'counters-device-0.json'))
    assert timeline.t0 == [1200] and timeline.t1 == [1400]
    assert timeline.meta['pass'] == 'same'
    assert timeline.meta['alignment']['verified'] is False
    a, b = timeline.meta['decode_from_stop_ns']
    c, d = counters.load(str(tmp_path/'counters-device-1.json')).meta['decode_from_stop_ns']
    assert 0 <= a < b <= c < d and (b - a) + (d - c) == times['decode']
    capture = ['start', 'start', 'stop', 'stop', 'decode', 'decode']
    assert events[:-2] == capture * (2 if reuse else 1) + ['close', 'close']
    assert (tmp_path/'counters-device-1.json').exists()


def test_acquisition_preserves_sparse_samples_and_raw_rejection_indices():
    t = 150_000_000_000
    tl = counters.Timeline(["m"], ["read"], [0, 1, 100, t, t+5], [1, 20, 110, t+1, t+4],
                           [[None], [90], [35], [70], [25]])
    tl.trim_to_acquisition(100, t+10)
    assert tl.t0 == [100, t] and tl.values == [[35], [70]]
    assert tl.meta["dropped_samples"] == 2
    assert [r["index"] for r in tl.meta["invalid_samples"]] == [0, 4]
    assert [r["index"] for r in tl.meta["excluded_samples"]] == [1]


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
    info = counters.evidence(timeline.to_json())
    assert info["excluded_start_crossing"] and info["excluded_sample_count"] == 1
    assert any("crossed the capture start" in msg for msg in info["warnings"])
    rejected[0]["end_ns"] = 2200000000
    assert not counters.evidence(timeline.to_json())["excluded_start_crossing"]


def test_stamp_overlay_uses_matching_process_device_and_bounded_offset(tmp_path):
    import pytest
    from ctamap.profile_build import attach_sampled_counters
    base = 1_700_000_000_000_000_000
    timeline = counters.Timeline(['m'], ['tensor_pct'], [base+1100], [base+2100], [[75]],
                                meta={'pass': 'same', 'device': 1})
    counters.save(timeline, str(tmp_path/'counters-device-1.json'))
    probes = {'device': 1, 'pid': 7, 'kernel': 'probe', 'stamps': [100]}
    activity = {1: [{'pid': 7, 'name': 'probe', 'start': base, 'end': base+200},
                    {'pid': 8, 'name': 'probe', 'start': base+9000, 'end': base+9200}]}
    doc = {'_origin_ns': 1000, 'span_us': 2}
    attach_sampled_counters(tmp_path, doc, probes, activity)
    assert doc['counters']['samples'] == [[.1, 1.1, 75]]
    assert doc['capture_axis']['origin_ns'] == base+1000
    assert doc['capture_axis']['stamp_clock']['error_bound_ns'] == 100
    probes['pid'] = 99
    with pytest.raises(ValueError, match='activity records'):
        attach_sampled_counters(tmp_path, {}, probes, activity)


def test_incompatible_pipe_does_not_discard_other_counters(monkeypatch):
    def accepts(metrics, device):
        if 'wide_pipe' in metrics and 'tensor' in metrics:
            return 'requires two passes'
        return None
    monkeypatch.setattr(counters, 'accepts', accepts)
    selected = counters.pick_metrics(strips=[('tensor', ['tensor']),
        ('fma', ['wide_pipe', 'narrow_pipe']), ('l2', ['l2'])])
    assert selected == [('tensor', 'tensor'), ('fma', 'narrow_pipe'), ('l2', 'l2')]
    selected = counters.pick_metrics(strips=[('tensor', ['tensor']),
        ('fma', ['wide_pipe']), ('l2', ['l2'])])
    assert selected == [('tensor', 'tensor'), ('l2', 'l2')]


def test_level0_counter_window_keeps_raw_clock_and_provenance(tmp_path):
    from ctamap.profile_build import attach_pm_window
    base = 1_700_000_000_000_000_000
    tl = counters.Timeline(['dram'], ['dram_read_pct'], [base+1000], [base+3000], [[72]],
                           meta={'pass': 'same', 'device': 2,
                                 'alignment': {'method': 'raw', 'verified': False}})
    counters.save(tl, str(tmp_path/'counters-device-2.json'))
    doc = {'span_us': 5}
    attach_pm_window(tmp_path, doc, 2, base)
    assert doc['counters']['samples'] == [[1, 3, 72]]
    assert doc['counters']['meta']['alignment'] == tl.meta['alignment']


def test_stamped_target_identity_requires_unique_enclosing_activity(tmp_path):
    from ctamap.profile_build import attach_sampled_counters
    probes = {'device': 0, 'pid': 7, 'kernel': 'probe', 'stamps': [100]}
    rows = [{'pid': 7, 'name': 'probe', 'start': 1000, 'end': 1200},
            {'pid': 7, 'name': 'target', 'start': 1900, 'end': 4100, 'correlation': 42, 'stream': 5, 'graph_node': 81},
            {'pid': 8, 'name': 'target', 'start': 1900, 'end': 4100, 'correlation': 99}]
    def doc():
        return {'_origin_ns': 1000, 'span_us': 2, 'meta': {'target': 'target'}}
    m = doc()
    attach_sampled_counters(tmp_path, m, probes, {0: rows})
    assert m['capture_axis']['correlations'] == [42]
    from ctamap.capture_view import map_window
    window = map_window(m, 1000)
    assert (window['stream'], window['graph_node'], window['launch_start'], window['launch_end']) == (5, 81, .9, 3.1)
    rows.append(dict(rows[1], correlation=43))
    m = doc()
    attach_sampled_counters(tmp_path, m, probes, {0: rows})
    assert 'correlations' not in m['capture_axis']
    assert '2 matching' in m['capture_axis']['invocation_warning']


def test_alignment_method_without_validation_is_not_verified():
    result = counters.evidence({'meta': {'pass': 'same', 'alignment': {'method': 'correlation'}}})
    assert 'Counter alignment has not been validated.' in result['warnings']


def test_bracket_clocks_without_tracing_workload(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import pytest
    from ctamap import nvrtc
    from ctamap.cupti import KernelRec
    from ctamap.profile_build import attach_sampled_counters

    monkeypatch.delenv('CUDA_INJECTION64_PATH', raising=False)
    monkeypatch.setattr(nvrtc, '_cu', lambda: SimpleNamespace(CUstream=int, cuStreamSynchronize=lambda _: (0,)))
    probe = object.__new__(nvrtc.ClockProbe)
    probe.stamps = SimpleNamespace(numel=lambda: 2, device=SimpleNamespace(index=0))
    probe.kernel = SimpleNamespace(name='probe')
    probe.collect = lambda: dict(pid=1, device=0, kernel='probe', stamps=[100, 4000])
    base = 1_700_000_000_000_000_000
    events = []
    tracer = SimpleNamespace(enabled=False, start=lambda: events.append('start'), close=lambda: events.append('stop'))
    times = iter([base+100, base+4000])
    def records():
        t = next(times)
        return [KernelRec('probe', t-50, t+50), KernelRec('other', t, t+50)]
    tracer.collect = records
    probe.enqueue = lambda stream, start, size: events.append((start, size))
    with probe.bracket(tracer, 0) as probes:
        events.append('workload')
    assert events == ['start', (0, 1), 'stop', 'workload', 'start', (1, 1), 'stop']
    timeline = counters.Timeline(['m'], ['tensor_pct'], [base+1000], [base+3000], [[75]],
                                 meta={'pass': 'same', 'device': 0})
    counters.save(timeline, str(tmp_path/'counters-device-0.json'))
    doc = {'_origin_ns': 1000, 'span_us': 2, 'meta': {'target': 'op'}}
    attach_sampled_counters(tmp_path, doc, probes, {})
    assert doc['capture_axis']['stamp_clock']['error_bound_ns'] == 50
    assert 'correlations' not in doc['capture_axis']
    assert doc['counters']['samples'] == [[0, 2, 75]]
    assert not doc['counters']['meta']['alignment']['verified']
    with pytest.raises(ValueError, match='bracket'):
        attach_sampled_counters(tmp_path, dict(doc, _origin_ns=5000), probes, {})
    with pytest.raises(ValueError, match='consistent offset'):
        attach_sampled_counters(tmp_path, doc, dict(probes, stamps=[100, 5000]), {})


def test_probe_bound_is_distinguished_from_unverified_pm_latency():
    alignment = {'method': 'enclosing same-capture stamp probes', 'verified': False,
                 'stamp_clock': {'consistent': True, 'error_bound_ns': 427}}
    data = {'meta': {'pass': 'same', 'alignment': alignment}}
    result = counters.evidence(data)
    assert result['alignment']['verified'] is False
    assert '±427 ns' in result['warnings'][0]
    assert 'PM sampling latency and systematic timing error remain unverified' in result['warnings'][0]
    for bound in (None, -1, float('nan'), float('inf'), True):
        alignment['stamp_clock']['error_bound_ns'] = bound
        assert counters.evidence(data)['warnings'] == ['Counter alignment has not been validated.']


def test_touching_samples_and_missing_metrics_are_not_observations(tmp_path):
    import json
    from ctamap import view, summary
    from common import small_map
    import pytest
    from ctamap.profile_build import attach_pm_window
    tl = counters.Timeline(["read", "write"], ["dram_read_pct", "dram_write_pct"],
                           [1000, 2000, 3000], [2000, 3000, 4000],
                           [[99, 0], [None, 80], [20, float("nan")]], meta={"device": 0, "pass": "same"})
    assert tl.mean_in(2000, 4000) == [20, 80]
    assert tl.strips(2000, 1000)["samples"] == [[0, 1, None, 80]]
    assert view.counter_means(tl.strips(1000, 3000), 3, 4) is None
    path = tmp_path / "counters-device-0.json"
    counters.save(tl, path)
    assert counters.load(path).values[-1] == [20, None]
    with pytest.raises(ValueError, match="do not overlap"):
        attach_pm_window(tmp_path, {"span_us": 1}, 0, 4000)
    m = small_map()
    attach_pm_window(tmp_path, m, 0, 2000)
    result = summary.summarize(m)
    json.dumps(result, allow_nan=False)
    assert result["counters"]["coverage_pct"]["dram_read_pct"] == 0.1
    gaps = {"dram_read_pct": [[0, 1], [2, 1000]], "dram_write_pct": [[1, 1000]]}
    assert result["counters"]["unmeasured_us"] == view.view_model(m)["counters"]["evidence"]["unmeasured_us"] == gaps
    assert result["overlay"]["hbm_idle"] is None
    low = result["overlay"]["dram_low"]
    assert low["covered_us_by_metric"]["read_and_write"] == 0
    assert "read_and_write" not in low
    assert all(r["dram_read_low_pct"] is None for r in result["overlay"]["top_segments"])


def test_device_mismatch_rejected_by_both_capture_paths(tmp_path):
    import pytest
    from ctamap.capture_view import capture_model
    from ctamap.profile_build import attach_pm_window
    t = counters.Timeline(["m"], ["fma_pct"], [1000], [2000], [[81]], meta={"device": 1, "pass": "same"})
    counters.save(t, tmp_path / "counters-device-0.json")
    with pytest.raises(ValueError, match="device mismatch"):
        attach_pm_window(tmp_path, {"span_us": 1}, 0, 1000)
    model = capture_model(tmp_path)
    assert not model["counters"] and "device mismatch" in model["errors"][0]


def test_target_needs_one_feasible_clock_offset_at_both_edges(tmp_path):
    from ctamap.profile_build import attach_sampled_counters
    probes = dict(device=0, pid=7, kernel="probe", stamps=[100])
    rows = [dict(pid=7, name="probe", start=1000, end=1201),
            dict(pid=7, name="target", start=2050, end=3950, correlation=11),
            dict(pid=7, name="target", start=1899, end=3899, correlation=12)]
    # Probe offsets are [900, 1101]. First target is shorter than the
    # stamped span, second requires 899 (outside the asymmetric interval).
    doc = dict(_origin_ns=1000, span_us=2, meta=dict(target="target"))
    attach_sampled_counters(tmp_path, doc, probes, {0: rows})
    assert "0 matching" in doc["capture_axis"]["invocation_warning"]
    rows.append(dict(pid=7, name="target", start=2101, end=4101, correlation=13))
    attach_sampled_counters(tmp_path, doc, probes, {0: rows})
    assert doc["capture_axis"]["correlations"] == [13]


def test_pm_windows_refuse_aliases_and_saved_results(tmp_path):
    from ctamap.counter_capture import collect
    second = tmp_path/'second'
    second.mkdir()
    with pytest.raises(ValueError, match='distinct'):
        collect(tmp_path, [0], 2000, following=(second/'..',))
    saved = second/'pm-saved'
    saved.write_text('prior capture')
    with pytest.raises(ValueError, match='fresh'):
        collect(tmp_path, [0], 2000, following=(second,))
    assert saved.read_text() == 'prior capture'


@pytest.mark.parametrize("bad", ["overlap", "order", "receipt", "edge", "shape"])
def test_pm_windows_reject_invalid_data_before_publishing(tmp_path, bad):
    import json
    from ctamap.counter_capture import combine_windows
    name = 'counters-device-0.json'
    windows = [tmp_path/'first', tmp_path/'second']
    for i, path in enumerate(windows):
        path.mkdir()
        t = 1000 + i * 3000
        meta = dict(device=0, acquisition_index=i+1, acquisition_begin_ns=t-100, acquisition_end_ns=t+2200)
        meta['pass'] = 'same'
        if i and bad == 'order':
            meta['acquisition_index'] = 1
        if i and bad == 'edge':
            meta['acquisition_begin_ns'] = t-900  # captures overlap even though samples do not
        values = [[1]] if i and bad == 'shape' else [[1], [2]]
        starts = [t, t+999 if i and bad == 'overlap' else t+1000]
        counters.save(counters.Timeline(['m'], ['M'], starts, [t+1000, t+2000], values, meta=meta), str(path/name))
        receipt = dict(files=[name], errors=[], complete=not (i and bad == 'receipt'))
        (path/('pm-done' if i else 'pm-saved')).write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="PM"):
        combine_windows(tmp_path, windows, [0])
    assert not (tmp_path/name).exists()


def test_same_process_clock_probes_do_not_cross_windows(tmp_path, monkeypatch):
    import os
    import sys
    from types import SimpleNamespace
    from ctamap.nvrtc import ClockProbe, Kernel
    from ctamap.profile_build import attach_sampled_counters

    stamps = SimpleNamespace(device=SimpleNamespace(index=0), cpu=lambda: SimpleNamespace(tolist=lambda: [100]))
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(int64=int, zeros=lambda *a, **kw: stamps))

    def build(source, name):
        assert f'void {name}(' in source
        return SimpleNamespace(name=name)

    monkeypatch.setattr(Kernel, 'build', staticmethod(build))
    probes = [ClockProbe(1, window=i).collect() for i in range(2)]
    rows = [dict(pid=os.getpid(), name=p['kernel'], start=100+i*5000, end=120+i*5000)
            for i, p in enumerate(probes)]
    timeline = counters.Timeline(['m'], ['M'], [200, 5200], [300, 5300], [[1], [2]],
                                 meta={'pass': 'same', 'device': 0})
    counters.save(timeline, str(tmp_path/'counters-device-0.json'))
    for i, p in enumerate(probes):
        doc = {'_origin_ns': 190, 'span_us': .1}
        attach_sampled_counters(tmp_path, doc, p, {0: rows})
        assert doc['counters']['samples'] == [[0, .1, i+1]]
        with pytest.raises(ValueError, match='activity records'):
            attach_sampled_counters(tmp_path, {}, p, {0: [rows[1-i]]})


def test_rank_strips_distinguish_missing_metric_empty_rank_and_zero():
    from common import small_map
    from ctamap import view
    m = small_map()
    m["rank_counters"] = {"0": {"labels": ["dram_read_pct"], "samples": [[0, 1000, 0]]},
                          "1": {"labels": ["tensor_pct"], "samples": [[0, 1000, 0]]}, "2": {}}
    model = view.view_model(m)
    ranks = model["rank_counters"]
    assert ranks["1"]["samples"] == [[0, 1000, 0]]
    assert "dram_read_pct" not in ranks["0"]["evidence"]["unmeasured_us"]
    assert ranks["1"]["evidence"]["unmeasured_us"] == {
        "dram_read_pct": [[0, 1000]], "sm_active_pct": [[0, 1000]]}
    assert ranks["2"]["samples"] == []
    assert set(ranks["2"]["evidence"]["unmeasured_us"]) == set(model["rank_labels"])


def test_tensor_variants_and_fmalite_do_not_imply_total_throughput():
    from common import small_map
    from ctamap import query, summary, view

    m = small_map()
    for metric, expected in zip(dict(counters.STRIPS)["tensor_pct"],
                                ["HMMA active cycles", "Tensor pipe active cycles", "HMMA instruction rate"]):
        m["counters"] = {"labels": ["tensor_pct", "fmalite_pct"], "samples": [[0, 10, 25, 80]],
                         "metrics": [metric, dict(counters.STRIPS)["fmalite_pct"][0]]}
        d = summary.summarize(m)
        meanings = d["counters"]["compute_metrics"]
        assert meanings["tensor_pct"] == expected
        assert "not the full FMA" in meanings["fmalite_pct"]
        assert view.view_model(m)["counters"]["evidence"]["compute_metrics"] == meanings
        assert expected in query.render_phases(query.phase_table(m, query.Filter(), counters=True))
        assert expected in summary.render_text(d)

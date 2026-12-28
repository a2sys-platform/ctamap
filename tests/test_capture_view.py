import json
from ctamap.capture_view import capture_model, render_capture
from ctamap.cli import main


def test_capture_preserves_parallel_streams_and_absolute_offsets(tmp_path):
    for pid, gpu, start in [(11, 0, 1000), (22, 1, 1500)]:
        rows = [["kernel</script>", start, start + 2000, 7, 3, gpu, 1, [2, 1, 1], [32, 1, 1]],
                ["other", start + 200, start + 500, 8, 9, gpu, 2, [1, 1, 1], [32, 1, 1]]]
        (tmp_path / f"kernels-{pid}.json").write_text(json.dumps({"pid": pid, "records": rows}))
    (tmp_path / "profile.json").write_text('{"status":"failed","collection_errors":["partial capture"]}')
    model = capture_model(tmp_path)
    assert model["gpus"] == 2 and len(model["lanes"]) == 4
    assert model["lanes"][2]["rows"][0][0] == .5
    assert model["lanes"][0]["rows"][0][1] > model["lanes"][1]["rows"][0][0]
    assert model["status"] == "failed" and model["errors"] == ["partial capture"]
    page = render_capture(tmp_path)
    assert "kernel</script>" not in page and "kernel\\u003c/script\\u003e" in page
    assert "No step map was built" in page and "<iframe" in page
    assert main(["view", str(tmp_path)]) == 0
    snapshot = tmp_path / "capture.json"
    assert json.loads(snapshot.read_text()) == model
    timings = {'sampling_window': 1234567, 'decode': 89000}
    (tmp_path / "profile.json").write_text(json.dumps({'status': 'complete', 'counters': {'worker_wall_ns': timings}}))
    assert main(["view", str(tmp_path), "--out", str(tmp_path / "export.html")]) == 0
    assert json.loads(snapshot.read_text()) == model
    assert main(["view", str(tmp_path)]) == 0
    page = (tmp_path / "index.html").read_text()
    embedded, _ = json.JSONDecoder().raw_decode(page.split("const D=", 1)[1])
    assert embedded == json.loads(snapshot.read_text())
    assert embedded["status"] == "complete"
    assert embedded["pm_worker_wall_ns"] == timings


def test_pm_tracks_use_raw_timestamps_and_keep_alignment_uncertainty(tmp_path):
    from ctamap.counters import Timeline, save
    base = 1_700_000_000_000_000_000
    (tmp_path/'kernels-1.json').write_text(json.dumps({'pid': 1, 'records': [
        ['compute', base, base+10000, 1, 2, 0, 0, [1,1,1], [32,1,1]]]}))
    timeline = Timeline(['dram'], ['dram_read_pct'], [base+2000], [base+4000], [[71]],
                        interval_ns=2000, meta={'device': 0, 'pass': 'same',
                          'alignment': {'method': 'unmodified timestamps', 'verified': False, 'error_ns': None}})
    save(timeline, str(tmp_path/'counters-device-0.json'))
    model = capture_model(tmp_path)
    assert model['counters'][0]['samples'] == [[2.0, 4.0, 71]]
    assert model['counters'][0]['evidence']['pass'] == 'same'
    assert model['counters'][0]['evidence']['unmeasured_us'] == {'dram_read_pct': [[0, 2], [4, 10]]}
    assert 'not total HBM' in model['counters'][0]['evidence']['scope_note']
    assert any('not been validated' in error for error in model['errors'])
    page = render_capture(tmp_path, model=model)
    assert 'let tracks=D.counters.flatMap' in page
    assert model['maps'] == []  # rendering does not mutate the JSON model
    (tmp_path/'profile.json').write_text(json.dumps({'status': 'complete', 'counter_devices': [0]}))
    assert capture_model(tmp_path)['status'] == 'complete'  # a limited PM window is supported
    timeline.values = [[None]]
    save(timeline, str(tmp_path/'counters-device-0.json'))
    model = capture_model(tmp_path)
    assert model['status'] == 'partial'
    assert any('no valid samples' in e for e in model['errors'])
    timeline.values = [[71]]
    timeline.t0 = [base-1000000]
    timeline.t1 = [base-998000]
    save(timeline, str(tmp_path/'counters-device-0.json'))
    model = capture_model(tmp_path)
    assert model['status'] == 'partial'
    assert model['counters'][0]['samples'] == []
    assert model['counters'][0]['evidence']['unmeasured_us'] == {'dram_read_pct': [[0, 10]]}
    assert any('no offset inferred' in error for error in model['errors'])


def test_map_link_uses_exact_capture_origin_process_and_device():
    from ctamap.capture_view import map_window
    base = 1_700_000_000_000_000_000
    m = {'span_us': 2, 'capture_axis': {'origin_ns': base+1234, 'device': 7, 'pid': 99,
                                      'stamp_clock': {'error_bound_ns': 432}}}
    assert map_window(m, base) == {'gpu': 7, 'pid': 99, 'start': 1.234, 'end': 3.234,
                                          'error_us': .432, 'correlations': []}
    assert map_window({'span_us': 2}, base) is None


def test_incomplete_pm_is_not_a_zero_or_a_sampling_gap(tmp_path):
    (tmp_path/'kernels-1.json').write_text(json.dumps({'pid': 1, 'records': [
        ['compute', 100, 200, 1, 2, 0, 0, [1,1,1], [32,1,1]]]}))
    report = {'status': 'complete', 'counter_devices': [0, 1, 2]}
    raw = dict(metrics=['dram'], labels=['dram_read_pct'], t0=[100], t1=[200], values=[[0]],
               meta={'pass': 'same', 'device': 0})
    (tmp_path/'counters-device-0.json').write_text(json.dumps(raw))
    raw['meta']['device'] = 1
    raw['values'] = []
    (tmp_path/'counters-device-1.json').write_text(json.dumps(raw))
    (tmp_path/'profile.json').write_text(json.dumps(report))
    model = capture_model(tmp_path)
    assert model['status'] == 'partial'
    assert model['missing_counter_devices'] == [2]
    assert [c['gpu'] for c in model['counters']] == [0]
    assert model['counters'][0]['samples'] == [[0, .1, 0]]
    assert any('inconsistent PM' in e for e in model['errors'])
    assert 'GPU 2: requested PM file missing.' in render_capture(tmp_path, model=model)
    report.update(status='failed', counters={'complete': False, 'errors': ['worker exited 3']})
    (tmp_path/'profile.json').write_text(json.dumps(report))
    model = capture_model(tmp_path)
    assert model['status'] == 'failed' and 'worker exited 3' in model['errors']


def test_kernel_gaps_merge_streams_and_processes_but_not_other_devices(tmp_path):
    base = 1_700_000_000_000_000_000
    for pid, spans in [(11, [(0, 3, 0, 5000), (0, 4, 4000, 7000), (0, 3, 10000, 11000)]),
                       (12, [(0, 3, 6000, 8123), (1, 4, 7000, 10000)])]:
        rows = [["op", base+a, base+b, 1, stream, gpu, 1, [1]*3, [32, 1, 1]]
                for gpu, stream, a, b in spans]
        (tmp_path/f"kernels-{pid}.json").write_text(json.dumps(dict(pid=pid, records=rows)))
    model = capture_model(tmp_path)
    assert model["kernel_gaps_us"] == {"0": [[8.123, 10.0]], "1": []}


def test_overlapping_graph_launches_keep_one_stream_and_original_row_indices(tmp_path):
    rows = [[name, start, end, 5, 7, 0, node, [1]*3, [32, 1, 1]]
            for node, (name, start, end) in enumerate([
                ("a", 100, 500), ("b", 200, 300), ("c", 250, 400), ("d", 300, 350), ("e", 500, 600)], 1)]
    (tmp_path/"kernels-1.json").write_text(json.dumps(dict(pid=1, records=rows[::-1])))
    model = capture_model(tmp_path)
    lane, = model["lanes"]
    assert lane["stream"] == 7 and lane["depth"] == 3
    assert lane["levels"] == [0, 1, 2, 1, 0]
    assert [row[4] for row in lane["rows"]] == [1, 2, 3, 4, 5]
    assert model["kernel_gaps_us"]["0"] == []


def test_pm_without_kernel_activity_uses_one_device_counter_axis(tmp_path):
    from ctamap.counters import Timeline, save
    base = 1_700_000_000_000_000_001
    for gpu, delta in [(0, 1234), (2, 0)]:
        t = Timeline(['dram'], ['dram_read_pct'], [base+delta], [base+delta+2000], [[0]],
                     meta={'device': gpu, 'pass': 'same'})
        save(t, str(tmp_path/f'counters-device-{gpu}.json'))
    model = capture_model(tmp_path)
    assert model['axis_source'] == 'pm' and model['origin_ns'] == base
    assert model['gpus'] == 2 and model['span'] == 3.234
    assert not model['lanes'] and not model['kernel_gaps_us']
    assert [c['samples'] for c in model['counters']] == [[[1.234, 3.234, 0]], [[0, 2, 0]]]


def test_truncated_pm_only_capture_preserves_unmeasured_tail(tmp_path):
    from ctamap.counters import Timeline, save
    base = 1_700_000_000_000_000_001
    t = Timeline(['dram'], ['dram_read_pct'], [base+1000], [base+3000], [[0]], overflow=True,
                 meta={'device': 0, 'pass': 'same', 'acquisition_begin_ns': base,
                       'acquisition_end_ns': base+10000})
    save(t, str(tmp_path/'counters-device-0.json'))
    model = capture_model(tmp_path)
    assert model['status'] == 'partial' and model['span'] == 10
    c, = model['counters']
    assert c['samples'] == [[1, 3, 0]]
    assert c['evidence']['unmeasured_us']['dram_read_pct'] == [[0, 1], [3, 10]]


def test_standalone_worker_map_index_matches_view_without_inventing_launch(tmp_path):
    from common import small_map
    from ctamap import mapjson
    from ctamap.counters import Timeline, save

    base = 1_700_000_000_000_000_001
    setup = {'library': 0, 'selection': 4000000, 'open': 1200000}
    save(Timeline(['dram'], ['dram_read_pct'], [base], [base+2000], [[42]],
                  meta={'device': 2, 'pass': 'same', 'sampler_setup_ns': setup}), str(tmp_path/'counters-device-2.json'))
    (tmp_path/'pm-done').write_text(json.dumps({'worker_wall_ns': {'decode': 1234}, 'errors': []}))
    m = small_map()
    m['capture_axis'] = {'device': 2, 'pid': 19, 'origin_ns': base+333,
                         'stamp_clock': {'error_bound_ns': 75, 'bracket_split': 16}}
    mapjson.save(m, str(tmp_path/'example.map.json.gz'))
    m['capture_axis']['origin_ns'] = base+1300
    mapjson.save(m, str(tmp_path/'earlier-name.map.json.gz'))
    assert main(['view', str(tmp_path)]) == 0
    snapshot = json.loads((tmp_path/'capture.json').read_text())
    assert snapshot == capture_model(tmp_path)
    assert snapshot['pm_worker_wall_ns'] == {'decode': 1234}
    assert snapshot['pm_worker_marker'] == 'pm-done'
    assert snapshot['counters'][0]['meta']['sampler_setup_ns'] == setup
    assert snapshot['status'] == 'unknown'
    page = (tmp_path/'index.html').read_text()
    embedded, _ = json.JSONDecoder().raw_decode(page.split('const D=', 1)[1])
    assert [e['window']['start'] for e in embedded['maps']] == [.333, 1.3]
    for entry in embedded['maps']:
        assert entry['name'] in entry.pop('html')
    assert snapshot == embedded
    window = snapshot['maps'][0]['window']
    assert window['start'] == .333 and window['error_us'] == .075 and not window['correlations']


def test_saved_window_is_not_worker_completion(tmp_path):
    (tmp_path/'pm-saved').write_text(json.dumps({'worker_wall_ns': {'cleanup': 0, 'decode': 50}}))
    saved = capture_model(tmp_path)
    assert saved['pm_worker_marker'] == 'pm-saved' and saved['status'] == 'unknown'
    assert saved['pm_worker_wall_ns'] == {'cleanup': 0, 'decode': 50}
    (tmp_path/'pm-error').write_text(json.dumps({'error': 'context release failed'}))
    failed = capture_model(tmp_path)
    assert failed['status'] == 'failed' and 'context release failed' in failed['errors']
    assert not failed['pm_worker_wall_ns']


def test_map_only_device_is_selectable_without_claiming_activity(tmp_path):
    from common import small_map
    from ctamap import mapjson

    for i, gpu in enumerate((7, 1, 7)):
        m = small_map()
        m.setdefault("meta", {})["device"] = gpu
        mapjson.save(m, str(tmp_path / f"{i}.map.json.gz"))
    model = capture_model(tmp_path)
    assert model["devices"] == [1, 7] and model["gpus"] == 2
    assert len(model["maps"]) == 3 and not model["lanes"] and model["axis_source"] is None
    assert all(m["window"] is None for m in model["maps"])


def test_counter_gaps_during_kernel_union_exclude_idle_and_other_devices(tmp_path):
    from ctamap.counters import Timeline, save
    rows = [['k', a, b, 1, stream, gpu, 0, [1]*3, [32,1,1]]
            for stream, (a, b, gpu) in enumerate([(1000, 4000, 0), (3000, 5000, 0),
                                                  (5000, 9000, 1), (9000, 11000, 0)])]
    (tmp_path/'kernels-1.json').write_text(json.dumps(dict(pid=1, records=rows)))
    save(Timeline(['a','b'], ['A','B'], [2000, 9000], [4000, 11000], [[0, None], [1, 2]],
                  meta={'device': 0, 'pass': 'same'}), str(tmp_path/'counters-device-0.json'))
    e = capture_model(tmp_path)['counters'][0]['evidence']
    assert e['kernel_union_us'] == 6
    assert e['kernel_unmeasured_us'] == {'A': 2, 'B': 4}


def test_other_gpu_activity_cannot_substitute_for_local_pm_coverage(tmp_path):
    from ctamap.counters import Timeline, save
    rows = [['k', a, b, 1, 1, gpu, 0, [1]*3, [32,1,1]]
            for a, b, gpu in [(1000, 2000, 0), (2000, 4000, 1)]]
    (tmp_path/'kernels-1.json').write_text(json.dumps(dict(pid=1, records=rows)))
    for device in range(3):
        save(Timeline(['m'], ['M'], [2000], [4000], [[0]], meta={'device': device, 'pass': 'same'}),
             str(tmp_path/f'counters-device-{device}.json'))
    idle, active, absent = [c['evidence'] for c in capture_model(tmp_path)['counters']]
    assert idle['kernel_unmeasured_us'] == {'M': 1}
    assert any("No valid PM samples overlap" in w for w in idle['warnings'])
    assert active['kernel_unmeasured_us'] == {'M': 0}
    assert absent['recorded_launches'] == 0 and 'kernel_unmeasured_us' not in absent
    assert any("No kernel records" in w for w in absent['warnings'])


def test_pm_worker_costs_exclude_trigger_wait_and_sampling(tmp_path):
    stages = dict(setup=10, start=2, wait_for_trigger=500, sampling_window=900,
                  stop=3, decode=4, save=5, postprocess=6, cleanup=0)
    marker = tmp_path/'pm-saved'
    marker.write_text(json.dumps(dict(worker_wall_ns=stages)))
    costs = capture_model(tmp_path)['pm_worker_cost_ns']
    assert costs == dict(before_sampling=12, after_sampling=18, trigger_wait=500, sampling=900)
    del stages['decode']
    marker.write_text(json.dumps(dict(worker_wall_ns=stages)))
    assert capture_model(tmp_path)['pm_worker_cost_ns'] is None


def test_multi_window_worker_costs_preserve_order_and_incomplete_receipts(tmp_path):
    stages = dict(setup=100, start=2, wait_for_trigger=50, sampling_window=60,
                  stop=3, decode=10, save=2, postprocess=4, cleanup=0)
    windows = [dict(worker_wall_ns=stages), {}, dict(worker_wall_ns=dict(stages, setup=0, cleanup=7))]
    parent = dict(collector_env=50, pm_ready_wait=5, pm_drain=7)
    (tmp_path/'profile.json').write_text(json.dumps(dict(parent_wall_ns=parent, pm_worker_startup_ns=40, pm_start_to_arm_ns=9, counters=dict(windows=windows))))
    model = capture_model(tmp_path)
    assert model['parent_wall_ns'] == parent and model['pm_worker_startup_ns'] == 40
    assert model['pm_start_to_arm_ns'] == 9
    first, missing, final = model['pm_worker_windows']
    assert first['pm_worker_cost_ns']['before_sampling'] == 102
    assert missing['pm_worker_cost_ns'] is None
    assert final['pm_worker_cost_ns']['before_sampling'] == 2
    assert final['pm_worker_cost_ns']['after_sampling'] == 26
    assert model['pm_worker_cost_ns'] is None


def test_map_pm_window_requires_unique_device_and_clock_enclosure():
    from ctamap.capture_view import map_window
    base = 1_700_000_000_000_000_001
    windows = [dict(acquisition_begin_ns=base+i, acquisition_end_ns=base+i+3000) for i in (0, 5000)]
    meta = {'device': 3, 'pass': 'same', 'windows': windows}
    axis = dict(origin_ns=base+5100, device=3, pid=1, stamp_clock=dict(error_bound_ns=100))
    m = dict(capture_axis=axis, span_us=1, counters=dict(meta=meta))
    assert map_window(m, base)['pm_window_index'] == 1
    axis['origin_ns'] -= 1
    assert 'pm_window_index' not in map_window(m, base)
    axis.update(origin_ns=base+5100, device=2)
    assert 'pm_window_index' not in map_window(m, base)
    axis['device'] = 3
    windows.append(windows[-1])
    assert 'pm_window_index' not in map_window(m, base)


def test_capture_tracks_whole_samples_by_sorted_invocation(tmp_path):
    from ctamap.counters import Timeline, save
    rows = [['op', a, b, i, stream, dev, 0, [1,1,1], [32,1,1]]
            for i, (a, b, stream, dev) in enumerate([
                (4000, 6000, 7, 0), (1000, 3000, 7, 0), (1500, 2000, 8, 0), (1000, 1100, 7, 1)])]
    (tmp_path/'kernels-1.json').write_text(json.dumps({'pid': 1, 'records': rows}))
    timeline = Timeline(['dram'], ['dram_read_pct'], [1000, 3500], [3000, 5500], [[0], [50]],
                        interval_ns=2000, meta={'device': 0, 'pass': 'same'})
    save(timeline, str(tmp_path/'counters-device-0.json'))
    model = capture_model(tmp_path)
    assert model['counters'][0]['evidence']['no_full_sample_rows'] == {'1:7': [1], '1:8': [0]}


def test_capture_link_resolves_device_like_detail_without_guessing_from_rank():
    import pytest
    from ctamap.capture_view import map_window

    axis = dict(origin_ns=1000, pid=12, device=None)
    m = dict(meta=dict(rank=7), capture_axis=axis, span_us=4)
    assert map_window(m, 1000) is None
    m["meta"]["device"] = 0
    assert map_window(m, 1000)["gpu"] == 0
    axis["device"] = 7
    with pytest.raises(ValueError, match="device mismatch"):
        map_window(m, 1000)
    axis.update(device=0, pid=None)
    assert map_window(m, 1000) is None

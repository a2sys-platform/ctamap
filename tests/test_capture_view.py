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
    assert (tmp_path / "index.html").is_file()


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
    assert any('not been validated' in error for error in model['errors'])
    page = render_capture(tmp_path, model=model)
    assert 'let tracks=D.counters.flatMap' in page
    assert 'maps' not in model  # rendering does not mutate the JSON model
    timeline.t0 = [base-1000000]
    timeline.t1 = [base-998000]
    save(timeline, str(tmp_path/'counters-device-0.json'))
    model = capture_model(tmp_path)
    assert model['counters'][0]['samples'] == []
    assert any('no offset inferred' in error for error in model['errors'])


def test_map_link_uses_exact_capture_origin_process_and_device():
    from ctamap.capture_view import map_window
    base = 1_700_000_000_000_000_000
    m = {'span_us': 2, 'capture_axis': {'origin_ns': base+1234, 'device': 7, 'pid': 99,
                                      'stamp_clock': {'error_bound_ns': 432}}}
    assert map_window(m, base) == {'gpu': 7, 'pid': 99, 'start': 1.234, 'end': 3.234,
                                          'error_us': .432, 'correlations': []}
    assert map_window({'span_us': 2}, base) is None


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

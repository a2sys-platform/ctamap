"""Level-0 maps must not invent dependencies between independent CUDA streams."""
import gzip
import json
import re
from pathlib import Path

import pytest
from ctamap.profile_build import graph_edges, level0_map, main, pick, span_ns


def kernel(name, stream, start, end):
    return dict(name=name, stream=stream, start=start, end=end, device=0,
                correlation=1, graph_node=0, grid=[1, 1, 1], block=[32, 1, 1])


def test_missing_multistream_dependencies_are_refused():
    # A slow producer on stream 1 overlaps a short independent kernel on stream 2.
    # A synthetic chain would claim that the short kernel depends on the long one.
    with pytest.raises(ValueError, match="multiple CUDA streams without graph edges"):
        level0_map([kernel("slow", 1, 1000, 10000), kernel("short", 2, 2000, 3000)], "step", {})


def test_single_stream_map_keeps_device_and_stream_identity():
    doc = level0_map([kernel("a", 7, 1000, 2000), kernel("b", 7, 2500, 3000)], "step", {})
    assert doc["span_us"] == 2
    assert len(doc["edges"]) == 1
    assert all(n["stream"] == 7 and n["device"] == 0 for n in doc["nodes"])
    assert all(s["end"] >= s["start"] for s in doc["path"])


def test_graph_launch_stream_is_not_a_serial_dependency():
    rows = [dict(kernel('slow', 7, 1000, 10000), graph_node=1),
            dict(kernel('short', 7, 2000, 3000), graph_node=2)]
    with pytest.raises(ValueError, match='missing or ambiguous graph dependencies'):
        level0_map(rows, 'step', {})
    doc = level0_map(rows, 'step', {}, graphs=[{'nodes': [[1, 0], [2, 0]], 'edges': []}])
    assert doc['edges'] == []
    assert doc['span_us'] == 9


def test_representative_parallel_step_uses_last_completion_not_last_start():
    steps = [[kernel('slow', 1, 0, end), kernel('short', 2, 1, short_end)]
             for end, short_end in [(100, 2), (50, 4), (10, 3)]]
    assert span_ns(steps[0]) == 100
    chosen, count, repetitions = pick(steps)
    assert chosen is steps[1]
    assert (count, repetitions) == (2, 3)


def test_step_between_two_pm_windows_is_not_selected():
    steps = [[kernel('a', 1, t, t + n)] for t, n in [(10, 30), (150, 35), (310, 40)]]
    assert pick(steps)[0] is steps[1]
    chosen, count, repetitions = pick(steps, [(0, 50), (50, 100), (300, 400)])
    assert chosen is steps[2] and (count, repetitions) == (1, 3)
    assert pick(steps, [(500, 600)])[0] is steps[1]


def test_unreadable_pm_capture_does_not_stop_step_selection(tmp_path):
    from ctamap.profile_build import pm_intervals
    assert pm_intervals(tmp_path, 0) == []
    (tmp_path / 'counters-device-0.json').write_text(
        '{"metrics": ["m"], "labels": ["m"], "t0": [Infinity], "t1": [Infinity], "values": [[1]], "meta": {}}')
    assert pm_intervals(tmp_path, 0) == []


def test_rewalk_preserves_explicitly_independent_kernels(tmp_path):
    from ctamap import mapjson
    from ctamap.cli import main
    rows = [dict(kernel('slow', 7, 1000, 10000), graph_node=1),
            dict(kernel('short', 7, 2000, 3000), graph_node=2)]
    doc = level0_map(rows, 'step', {}, graphs=[{'nodes': [[1, 0], [2, 0]], 'edges': []}])
    before, after = str(tmp_path / 'before.json'), str(tmp_path / 'after.json')
    mapjson.save(doc, before)
    assert main(['build', '--rewalk', before, '-o', after]) == 0
    result = mapjson.load(after)
    assert result['edges'] == []
    assert result['path'] == doc['path']


def test_missing_stamp_dependencies_cannot_become_a_serial_chain():
    from ctamap.build import build_map
    from ctamap.record import Layout, Slot
    layout = Layout((Slot('a', stamped=False), Slot('b', stamped=False)))
    with pytest.raises(ValueError, match='explicit dependency edges'):
        build_map(layout, [])


def test_partial_or_multistream_declarations_are_not_dependency_evidence():
    from ctamap.graph import Graph, infer
    for streams, message in [({'a': 0}, 'every launch'),
                             ({'a': 0, 'b': 1}, 'explicit dependency edges')]:
        with pytest.raises(ValueError, match=message):
            infer(['a', 'b'], streams=streams)
    assert len(infer(['a', 'b'], streams={'a': 0, 'b': 0}).edges) == 1
    for index in (-1, 2):
        with pytest.raises(ValueError, match='outside'):
            Graph(['a', 'b']).edge(index, 1)


def test_failed_stamp_dump_makes_partial_capture_fail(tmp_path, monkeypatch):
    import ctamap.profile_build as builder
    (tmp_path / 's_rank0_broken.layout.json').write_text('{}')
    monkeypatch.setattr(builder, 'records', lambda run: {0: [dict(kernel('a', 1, 1000, 2000), pid=1)]})
    monkeypatch.setattr(builder, 'outputs', lambda *args: None)

    def bad_dump(*args):
        raise ValueError('missing dependency graph')

    monkeypatch.setattr(builder, 'build_engine_dump', bad_dump)
    assert builder.main(['profile_build', str(tmp_path)]) == 1


def test_profile_saves_one_summary_as_text_and_json(tmp_path):
    import json
    from ctamap.profile_build import outputs
    from ctamap.summary import render_text
    doc = level0_map([kernel('a', 7, 1000, 2000)], 'step', {})
    outputs(tmp_path, 'step', doc)
    report = json.loads((tmp_path / 'step.summary.json').read_text())
    assert (tmp_path / 'step.summary.txt').read_text() == render_text(report) + '\n'
    assert report['map']['stamped_nodes'] == 0
    assert report['top_segments'][0]['opaque']
    assert (tmp_path / 'step.html').is_file()
    assert (tmp_path / 'step.perfetto.json').is_file()


def test_summary_failure_cannot_be_reported_as_a_successful_profile(tmp_path, monkeypatch):
    import ctamap.summary as summary
    from ctamap.profile_build import outputs

    def fail(*args, **kwargs):
        raise ValueError('incomplete analysis')

    monkeypatch.setattr(summary, 'summarize', fail)
    with pytest.raises(ValueError, match='incomplete analysis'):
        outputs(tmp_path, 'step', level0_map([kernel('a', 7, 1000, 2000)], 'step', {}))
    assert (tmp_path / 'step.map.json.gz').is_file()  # evidence retained
    assert not (tmp_path / 'step.summary.json').exists()


def test_process_local_stream_ids_cannot_create_cross_process_edges():
    from ctamap.profile_build import steps_of
    rows = [dict(kernel('a', 7, 1000, 4000), pid=10),
            dict(kernel('b', 7, 1100, 2000), pid=20),
            dict(kernel('c', 7, 4100, 5000), pid=10, correlation=2)]
    _, steps = steps_of(rows, 20000)
    assert [[r['name'] for r in step] for step in steps] == [['a', 'c'], ['b']]
    with pytest.raises(ValueError, match='multiple processes'):
        level0_map(rows, 'step', {})


def test_two_adjacent_graph_replays_keep_separate_edges():
    from ctamap.profile_build import steps_of
    rows = [dict(kernel(str(node), 1, start, start + 10), pid=9, graph_node=node, correlation=replay)
            for start, (replay, node) in enumerate([(1, 10), (1, 20), (2, 10), (2, 20)])]
    _, groups = steps_of(rows, 20000)
    assert [[r["correlation"] for r in group] for group in groups] == [[1, 1], [2, 2]]


def test_missing_edges_leave_other_gpu_maps_available(tmp_path, monkeypatch):
    from ctamap import profile_build as builder, summary, query, view, perfetto
    import json
    rows = [dict(kernel("slow", 1, 0, 100), pid=9), dict(kernel("fast", 2, 5, 90), pid=9)]
    good = dict(kernel("good", 7, 1500, 2500), pid=10, device=5)
    monkeypatch.setattr(builder, "records", lambda _: {0: rows, 5: [good]})
    docs = {}
    monkeypatch.setattr(builder, "outputs", lambda run, key, doc: docs.update({key: doc}))
    with pytest.raises(ValueError, match="GPU 0"):
        builder.main(["build", str(tmp_path)])
    assert list(docs) == ["step.gpu5"]
    doc = docs["step.gpu5"]
    doc["counters"] = {"labels": ["fma_pct"], "samples": [[0, 1, 25]]}
    assert query.map_head(doc)["rank"] is None
    assert view.view_model(doc)["device"] == 5
    assert "GPU 5" in json.dumps(perfetto.to_trace(doc))
    text = summary.render_text(summary.summarize(doc))
    assert "GPU 5" in text and "rank 0" not in text


def test_step_excludes_calibration_without_removing_raw_clock_evidence(tmp_path, monkeypatch):
    import ctamap.profile_build as builder
    names = ['ctamap_clock_probe', 'ctamap_clock_probe_w12', 'ctamap_clock_probe_work']
    raw = {0: [dict(kernel(name, 1, i*1000, i*1000+500), pid=1, correlation=i+1)
               for i, name in enumerate(names)]}
    saved = []
    monkeypatch.setattr(builder, 'records', lambda run: raw)
    monkeypatch.setattr(builder, 'outputs', lambda run, key, doc: saved.append(doc))
    assert builder.main(['profile_build', str(tmp_path)]) == 0
    assert saved[0]['capture_axis']['correlations'] == [3]
    assert len(raw[0]) == 3
    assert 'excluded 2 clock probes' in (tmp_path/'window.txt').read_text()


def test_equal_counts_do_not_imply_same_launch_sequence(tmp_path, monkeypatch):
    import ctamap.profile_build as builder
    from ctamap import summary, view
    rows = [dict(kernel(name, 7, t, t+duration), pid=1, correlation=i)
            for i, (name, t, duration) in enumerate([('x', 0, 100), ('y', 30000, 300), ('x', 60000, 200)])]
    saved = []
    monkeypatch.setattr(builder, 'records', lambda run: {0: rows})
    monkeypatch.setattr(builder, 'outputs', lambda run, key, doc: saved.append(doc))
    assert builder.main(['profile_build', str(tmp_path)]) == 0
    meta = summary.summarize(saved[0])['map']['meta']
    assert meta['steps_like_this'] == 2 and meta['same_kernel_name_order'] == 2  # y is another kind of piece
    assert meta['selected_group_1based'] == 3 and 'idle gap' in meta['split']
    assert view.view_model(saved[0])['meta']['selection'] == meta['selection']


def test_broken_pm_keeps_activity_and_other_devices(tmp_path, monkeypatch):
    import json
    from ctamap import profile_build as builder, query, mapjson
    rows = {d: [dict(kernel('op', 1, 1000, 3000), device=d, pid=d+1)] for d in range(3)}
    monkeypatch.setattr(builder, 'records', lambda _: rows)
    (tmp_path/'counters-device-0.json').write_text('{}')
    with pytest.raises(ValueError, match='GPU 0'):
        builder.main(['build', str(tmp_path)], report={'counter_devices': [0, 1], 'counters': {'complete': False}})
    for d in range(3):
        name = f'step.gpu{d}'
        doc = mapjson.load(str(tmp_path/f'{name}.map.json.gz'))
        head = query.map_head(doc)
        if d == 2:
            assert 'pm_warning' not in head
            continue
        warning = head['pm_warning']
        assert 'PM worker incomplete' in warning
        assert warning in query.map_text(head)
        assert warning == json.loads((tmp_path/f'{name}.summary.json').read_text())['map']['meta']['pm_warning']
        assert warning in (tmp_path/f'{name}.summary.txt').read_text()
        assert warning in (tmp_path/f'{name}.html').read_text()
    assert 'requested PM file missing' in (tmp_path/'window.txt').read_text()


def test_replay_durations_match_full_ids_across_parallel_branches():
    import pytest
    from ctamap.profile_build import replay_durations

    a, b = (1 << 32) + 7, (2 << 32) + 7
    nodes = {a: "left", b: "right"}
    rows = [dict(pid=5, device=1, name="same", correlation=c, graph_node=g, start=t, end=t+d)
            for c, g, t, d in [(9, a, 1, 4), (9, b, 2, 7), (8, b, 12, 3), (8, a, 13, 2)]]
    assert replay_durations(reversed(rows), nodes, 2) == {"left": [4, 2], "right": [7, 3]}
    for change in (dict(correlation=8), dict(graph_node=b), dict(device=0), dict(pid=6),
                   dict(correlation=0), dict(end=1), dict(name="replacement"),
                   dict(grid=[2, 1, 1]), dict(block=[32, 1, 1])):
        with pytest.raises(ValueError):
            replay_durations([dict(rows[0], **change), *rows[1:]], nodes, 2)
    with pytest.raises(ValueError):
        replay_durations(rows, {a: "same", b: "same"}, 2)


def _steps(*names):
    return [[{"name": n, "start": 1000 * k + 10 * i, "end": 1000 * k + 10 * i + 5} for i, n in enumerate(s)]
            for k, s in enumerate(names)]


@pytest.mark.parametrize("names, want", [
    (("cde", "abcde"), 5),                       # the head of the window is missing
    (("abcde", "abc"), 5),
    (("cde", "abcde", "abc"), 5),                # both ends cut to the same length
    (("cd", "abcd"), 4),
    (("ab", "abab"), 4),                         # a graph that repeats itself
    (("abcde", "xyz", "abcde"), 5),              # a window that fits the steps: the small graph is another one
    (("abcde", "xyz", "xyz", "abcde"), 5),
    (("abcde", "x", "abcde", "x", "abcde"), 5),
    (("abcde", "xyz", "xyz", "xyz"), 3),
])
def test_a_replay_cut_by_the_window_is_not_the_step(names, want):
    got, count, _ = pick(_steps(*names), replay=True)
    assert len(got) == count == want


def test_a_cut_replay_is_known_by_its_nodes_when_branches_changed_order():
    steps = _steps("ced", "abcde", "acb")
    for s in steps:
        for r in s:
            r["graph_node"] = (7 << 32) + ord(r["name"])
    assert pick(steps, replay=True)[1] == 5


def test_two_steps_without_a_gap_are_not_taken_for_one():
    assert pick(_steps("abc", "abcabc"))[1] == 3


def test_a_broken_graph_file_is_named_and_the_others_are_read(tmp_path):
    good = {"pid": "9", "source": "engine", "graphs": [{"graph": 1, "nodes": [[1, 0, "a"]], "edges": []}]}
    (tmp_path / "graphs-9-a.json").write_text(json.dumps(good))
    (tmp_path / "graphs-9-b.json").write_text('{"pid": 9, "graphs": [{"nodes": [[1, 0]]}]}')
    (tmp_path / "graphs-9-c.json").write_text('{"pid": 9, "gra')
    errors = []
    got = graph_edges(tmp_path, errors)
    assert [g["source"] for g in got[9]] == ["engine"]
    assert [e.split()[0] for e in errors] == ["graphs-9-b.json", "graphs-9-c.json"]



def test_a_real_window_with_a_cut_and_a_whole_step_gives_the_whole_one(tmp_path):
    """The kernel and graph records of a real capture (names replaced): 118 kernels of a cut step, then a whole one."""
    d = json.loads(gzip.decompress((Path(__file__).parent / "data/cut_step.json.gz").read_bytes()))
    for kind, doc in d.items():
        (tmp_path / f"{kind}-1.json").write_text(json.dumps(doc))
    assert main(["profile_build", str(tmp_path)]) == 0
    m = json.loads(gzip.decompress(next(tmp_path.glob("*.json.gz")).read_bytes()))
    assert len(m["nodes"]) == 265 and m["meta"]["kernels"] == 265


# ---- steps of an engine whose launches are not one CUDA graph


def _served(tmp_path, steps, copies=True, window=None, gap=1000, stream=13, graphs=(), **more):
    """``steps``: kernel names per step, with a copy to the host after each. A name "g3" is node 3 of a CUDA graph. The launches run
    back to back. Returns what main() did: the map, or the refusal."""
    rows, call, t, told = [], 100, 10_000_000, []
    for s in steps:
        replay = None
        for name in s:
            node = int(name[1:]) if name[0] == "g" and name[1:].isdigit() else 0
            replay = (replay or call) if node else None
            call += 1
            rows.append([name, t, t + 5000, replay or call, stream, 0, node, [1, 1, 1], [32, 1, 1]])
            t += 5000 + gap
        call += 1
        told.append(call)
    doc = {"pid": 7, "records": rows, "copies_to_host": told[:-1] if copies else None, "window_cupti_ns": window or [10_000_000 - 5, t - gap], **more}
    (tmp_path / "kernels-7.json").write_text(json.dumps(doc))
    (tmp_path / "graphs-7.json").write_text(json.dumps({"pid": 7, "graphs": list(graphs)}))
    try:
        assert main(["profile_build", str(tmp_path)]) == 0
    except ValueError as e:
        assert not list(tmp_path.glob("*.map.json.gz"))
        return str(e)
    return json.loads(gzip.decompress(next(tmp_path.glob("*.map.json.gz")).read_bytes()))


STEP = ["embed", *["attention", "mlp"] * 3, "head", "sample"]


def test_steps_without_gaps_are_split_where_results_go_to_the_host(tmp_path):
    """Stock vLLM with async scheduling: the next step is queued before the last one ends, and kernels never pause."""
    m = _served(tmp_path, [STEP[4:], STEP, STEP, [*STEP, "admit"], STEP, STEP[:3]])
    assert [n["kind"] for n in m["nodes"]] == STEP
    assert m["meta"]["steps_in_window"] == 4 and m["meta"]["steps_like_this"] == 3 and m["meta"]["cut_by_window"] == 2
    assert m["meta"]["step_period_us"] == pytest.approx(54) and "copies" in m["meta"]["split"]


def test_a_graph_that_is_only_a_part_of_the_step_is_not_the_step(tmp_path):
    step = ["prepare", "g1", "g2", "g3", "head", "g4", "sample"]
    graphs = [{"nodes": [[1, 0], [2, 0], [3, 0]], "edges": [[1, 2], [1, 3]]}, {"nodes": [[4, 0]], "edges": []}]
    m = _served(tmp_path, [step] * 5, graphs=graphs)
    assert len(m["nodes"]) == 7
    got = {(a[4:], b[4:]) for a, b, _ in m["edges"]}
    assert got == {("prepare", "g1"), ("g1", "g2"), ("g1", "g3"), ("g2", "head"), ("g3", "head"), ("head", "g4"), ("g4", "sample")}
    (tmp_path / "b").mkdir()
    assert "ambiguous graph dependencies" in _served(tmp_path / "b", [step] * 5, graphs=graphs[1:])


@pytest.mark.parametrize("steps, more, why", [
    ([STEP, STEP, STEP], {}, "holds 1 whole step "),
    ([STEP, STEP], {}, "holds 0 whole steps"),
    ([STEP] * 5, {"copies": False}, "no whole step is known"),  # the whole window as one step
    ([STEP * 3] * 5, {}, "3 times the same 9"),
    ([STEP, ["a", "b", "c"]] * 4, {}, "take turns in a fixed order of 2"),
])
def test_a_window_that_cannot_be_split_says_so(tmp_path, steps, more, why):
    assert why in _served(tmp_path, steps, **more)


def test_small_gaps_inside_steps_are_not_steps(tmp_path):
    """One kernel between two gaps is the most frequent piece, and no step."""
    from ctamap.profile_build import split_steps
    rows, t = [], 0
    for step in range(6):
        for n in (1, 1, 40, 1):
            for _ in range(n):
                rows.append(dict(kernel("k", 1, t, t + 1000), pid=1))
                t += 1100
            t += 50_000
    with pytest.raises(ValueError, match="take turns in a fixed order of 4"):
        split_steps(rows, 20_000)


def test_replays_stay_the_steps_of_an_engine_that_copies_less_often(tmp_path):
    graphs = [{"nodes": [[1, 0], [2, 0]], "edges": [[1, 2]]}]
    rows = [[f"g{n}", t := 1000 * (10 * r + n), t + 500, r + 1, 1, 0, n, [1, 1, 1], [32, 1, 1]] for r in range(9) for n in (1, 2)]
    (tmp_path / "kernels-7.json").write_text(json.dumps({"pid": 7, "records": rows, "copies_to_host": [4, 7], "window_cupti_ns": [1, 200_000]}))
    (tmp_path / "graphs-7.json").write_text(json.dumps({"pid": 7, "graphs": graphs}))
    assert main(["profile_build", str(tmp_path)]) == 0
    m = json.loads(gzip.decompress(next(tmp_path.glob("*.map.json.gz")).read_bytes()))
    assert len(m["nodes"]) == 2 and m["meta"]["split"] == "cuda-graph replay" and m["meta"]["steps_in_window"] == 9


# ---- windows in which a part of a step could pass for a step (review of #43)


C, GAP = "copy", "gap"
LAYERS = ["attention", "norm", "mlp", "add"]
DRAFT = ["embed", "attention", "mlp", "head"]
PAIR = [{"nodes": [[1, 0], [2, 0]], "edges": [[1, 2]]}]


def _window(tmp_path, events, known=True, graphs=(), lead=500_000, tail=500_000, manual=False, device=True):
    """``events``: a kernel name, (name, GPU), a list of graph nodes that one call replays, C (a copy from GPU 0), (C, GPU), GAP.
    Returns {GPU: map}, or the refusal."""
    rows, copies, t, call = [], [], 10_000_000, 100
    begin = t - lead
    for e in events:
        call += 1
        name, gpu = e if isinstance(e, tuple) else (e, 0)
        if name == C:
            copies.append([call, gpu] if device else call)
        elif name == GAP:
            t += 100_000
        else:
            for node in name if isinstance(name, list) else [0]:
                rows.append([f"g{node}" if node else name, t, t + 5000, call, 13, gpu, node, [1, 1, 1], [32, 1, 1]])
                t += 6000
    (tmp_path / "kernels-7.json").write_text(json.dumps({"pid": 7, "records": rows, "copies_to_host": copies if known else None,
                                                         "window_cupti_ns": [begin, t + tail]}))
    (tmp_path / "graphs-7.json").write_text(json.dumps({"pid": 7, "graphs": list(graphs)}))
    (tmp_path / "profile.json").write_text(json.dumps({"manual": manual}))
    try:
        assert main(["profile_build", str(tmp_path)]) == 0
    except ValueError as e:
        return str(e)
    return {m["meta"]["device"]: m for m in (json.loads(gzip.decompress(f.read_bytes())) for f in tmp_path.glob("*.map.json.gz"))}


def _random_copies():
    import random
    pick, out = random.Random(1), []
    for _ in range(20):
        at = pick.randrange(1, 9)
        out += [*STEP[:at], C, *STEP[at:], C]
    return out


def _two_gpus(step, at, times=8):
    return [e for _ in range(times) for j, n in enumerate(step) for e in ((n, 0), (n, 1), *(((C, 1),) if j == at else ()), *(((C, 0),) if j == len(step) - 1 else ()))]


@pytest.mark.parametrize("events, more, why", [
    ([*STEP[:-1], C, "sample", C] * 2, {}, "nearly all different"),
    ([*STEP, C, "isfinite", C, "isfinite", C] * 5, {}, "fixed order of 3"),
    ([*STEP[:5], C, *STEP[5:], C] * 5, {}, "fixed order of 2"),
    (["embed", *LAYERS * 3, C, *LAYERS * 3, "head", C] * 6, {}, "fixed order of 2"),
    ([*[*DRAFT, C] * 3, *STEP, C] * 5, {}, "fixed order of 4"),
    (_random_copies(), {}, "nearly all different"),
    ([e for i, n in enumerate(STEP * 30) for e in ([n, C] if i % 7 == 6 else [n])], {}, "fixed order of 9"),
    (["argmax", C] * 8, {}, "one kernel"),
    ([*STEP[:3], C, *STEP[3:5], C, *STEP[5:7], C, *STEP[7:], C], {}, "no part of any of them"),
    (["prepare", [1, 2], "sample"] * 5, {"known": False, "graphs": PAIR}, "only a part of the step"),
    (["prepare", [1, 2], "sample"] * 5, {"known": False, "graphs": PAIR, "lead": 5, "tail": 0}, "only a part of the step"),
    (STEP * 6, {}, "6 times the same 9"),  # a rank without copies, a pause on both sides
    (_two_gpus(STEP, 3), {"device": False}, "6 times the same 9|8 times the same 9"),
])
def test_a_part_of_a_step_is_not_reported_as_the_step(tmp_path, events, more, why):
    said = _window(tmp_path, events, **more)
    assert isinstance(said, str) and re.search(why, said), said


@pytest.mark.parametrize("step", [STEP, ["embed", *LAYERS * 4, "head"]])
def test_copies_of_one_gpu_do_not_cut_the_steps_of_another(tmp_path, step):
    got = _window(tmp_path, _two_gpus(step, 3))
    assert {d: m["meta"]["kernels"] for d, m in got.items()} == {0: len(step), 1: len(step)}


def test_a_gpu_with_another_number_in_its_copies(tmp_path):
    """One GPU: the number does not matter."""
    assert _window(tmp_path, [*STEP, (C, 5)] * 6)[0]["meta"]["kernels"] == 9


def test_a_graph_twice_in_a_step_with_launches_around(tmp_path):
    m = _window(tmp_path, ["prepare", [1, 2], [1, 2], "sample", C] * 6, graphs=PAIR)[0]
    assert [n["kind"] for n in m["nodes"]] == ["prepare", "g1", "g2", "g1", "g2", "sample"] and "step_in_doubt" not in m["meta"]


@pytest.mark.parametrize("events", [
    [*STEP[:5], C, *STEP[5:], C],
    [*STEP[:3], C, *STEP[3:5], C, *STEP[5:7], C, *STEP[7:], C],
    [*STEP, C],
    ["prepare", [1, 2], "a", [1, 2], "b", [1, 2], "c", "d", C],
])
@pytest.mark.parametrize("edge", [5, 500_000])
def test_a_window_marked_around_one_step_is_that_step(tmp_path, events, edge):
    m = _window(tmp_path, events, manual=True, lead=edge, tail=edge, graphs=PAIR)[0]
    assert m["meta"]["kernels"] == sum(len(e) if isinstance(e, list) else e != C for e in events)


def _layers(n, nodes=4):
    """A graph for the embedding, one for each of n equal layers, one for the head."""
    graphs = [list(range(1 + nodes * i, 1 + nodes * (i + 1))) for i in range(n)]
    ends = [[1001], [1002]]
    return [ends[0], *graphs, ends[1]], [{"nodes": [[x, 0] for x in g], "edges": [[a, b] for a, b in zip(g, g[1:])]} for g in [*graphs, *ends]]


def _same_names(tmp_path, monkeypatch):
    """The kernels of all graphs of layers have the names of one layer."""
    import ctamap.profile_build as builder
    read = builder.records

    def records(run):
        out = read(run)
        for r in (r for rows in out.values() for r in rows):
            if 0 < r["graph_node"] < 1000:
                r["name"] = LAYERS[(r["graph_node"] - 1) % 4]
        return out
    monkeypatch.setattr(builder, "records", records)


@pytest.mark.parametrize("layers", [4, 32])
def test_the_graph_of_one_layer_is_not_reported_as_the_step(tmp_path, monkeypatch, layers):
    _same_names(tmp_path, monkeypatch)
    step, graphs = _layers(layers)
    run = lambda name, *a, **k: ((tmp_path / name).mkdir(), _window(tmp_path / name, *a, graphs=graphs, **k))[1]  # noqa: E731
    assert f"{layers + 2} different graphs take turns" in run("no copies", step * 6, known=False)[0]["meta"]["step_in_doubt"]
    assert "holds 1 whole step" in run("one whole", [*step[3:], C, *step, C, *step[:3]])
    assert "times the same 4" in run("only layers", [*step[1:-1], C] * 6)
    assert run("copies", [*step, C] * 6)[0]["meta"]["kernels"] == 4 * layers + 2
    assert run("manual", step, manual=True)[0]["meta"]["kernels"] == 4 * layers + 2


def test_a_small_graph_that_runs_many_times_beside_others_is_in_doubt(tmp_path):
    graphs = [{"nodes": [[x, 0] for x in g], "edges": [[a, b] for a, b in zip(g, g[1:])]} for g in (range(1, 7), range(101, 343), [501], [502])]
    draft, target, embed, head = ([n for n, _ in g["nodes"]] for g in graphs)
    for name, events in {"draft": [e for i in range(8) for e in [*[draft] * (10 + i % 6), target]],
                         "one layer": [*[draft] * 8, head, embed, *[draft] * 32, head, embed, *[draft] * 8]}.items():
        (tmp_path / name).mkdir()
        m = _window(tmp_path / name, events, known=False, graphs=graphs)[0]
        assert m["meta"]["kernels"] == 6 and "other graphs" in m["meta"]["step_in_doubt"]


def test_half_a_step_with_a_varying_other_half_is_in_doubt(tmp_path):
    import random
    vary = random.Random(3)
    events = [e for _ in range(12) for e in ["embed", *LAYERS * 30, C, *LAYERS * 30, *["sample"] * vary.randrange(5), "head", C]]
    m = _window(tmp_path, events)
    assert isinstance(m, str) or "take turns" in m[0]["meta"]["step_in_doubt"]


def test_good_steps_are_still_found(tmp_path):
    def kernels(name, events, **more):
        (tmp_path / name).mkdir()
        m = _window(tmp_path / name, events, **more)
        return (m[0]["meta"]["kernels"], m[0]["meta"].get("step_in_doubt")) if isinstance(m, dict) else m
    good = [*STEP, C]
    assert kernels("odd piece", [*good * 3, "fill", "fill", C, *good * 3])[0] == 9
    assert kernels("two equal kernels", ["gemm", "gemm", C] * 6) == (2, None)
    assert kernels("three with pauses", [*good, GAP] * 3) == (9, None)
    assert kernels("growing", [e for n in (0, 1, 2, 3, 0) for e in [*STEP, *["x"] * n, GAP]], known=False)[0] == 9
    n, doubt = kernels("tail", [*STEP[5:], GAP, *STEP[:4]], known=False, lead=100_000, tail=0)
    assert n == 4 and "nothing shows that it is whole" in doubt
    n, doubt = kernels("halves", ["embed", *LAYERS * 7, C, *LAYERS * 7, "head", C] * 6)
    assert n == 29 and "2 pieces that are not quite equal take turns" in doubt
    draft = {"nodes": [[3, 0]], "edges": []}
    n, doubt = kernels("draft graph", [[3], [3], [3], [1, 2]] * 5, known=False, graphs=[*PAIR, draft])
    assert "4 different graphs take turns" in doubt
    steady = [*STEP, C]
    prompt = [*DRAFT, "pad", C]
    assert kernels("two prompts", [*steady * 40, *prompt, *steady * 7, *prompt, *steady * 50])[0] == 9
    n, doubt = kernels("two prompts, short", [*steady * 5, *prompt, *steady * 7, *prompt, *steady * 7])
    assert n == 9 and "8 pieces that are not quite equal take turns" in doubt
    n, doubt = kernels("helpers", [[1, 2], [1, 2], "write", *[[1, 2]] * 300], known=False, graphs=PAIR)
    assert n == 2 and "1 launches of the window are in no graph" in doubt

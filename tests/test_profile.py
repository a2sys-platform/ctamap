"""`ctamap profile -- cmd` on CPU: the injector reaches every Python process of the command (children too), chains the
environment's own sitecustomize, and the window / collection / stop logic works with a fake hook (no CUDA)."""
import json
import os
import subprocess
import sys
import textwrap
import time

import pytest

from ctamap import profile as P


def test_child_env_and_injector_chain(tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    (other / "sitecustomize.py").write_text("import os\nos.environ['OTHER_SITE'] = '1'\n")
    env = P.child_env(str(tmp_path / "run"), {"PYTHONPATH": str(other), "PATH": os.environ.get("PATH", "")})
    assert env["PYTHONPATH"].split(os.pathsep)[0] == P.INJECT
    assert env["CTAMAP_RUN_DIR"] == str(tmp_path / "run")
    code = ("import os, sys, subprocess; print(os.environ.get('OTHER_SITE'), 'ctamap.hook' in sys.modules); "
            "print(subprocess.run([sys.executable, '-c', \"import sys; print('ctamap.hook' in sys.modules)\"], "
            "capture_output=True, text=True).stdout.strip())")
    (tmp_path / "run").mkdir()
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    lines = out.stdout.split()
    # the hook is imported in the parent and the child (it fails softly without cupti: an error file then)
    assert lines[0] == "1" and lines[1] == "True" and lines[2] == "True", (out.stdout, out.stderr)


def test_profile_window_and_stop(tmp_path, monkeypatch):
    """A fake 'engine': two processes; each writes seen-<pid>, waits for arm / disarm, writes done-<pid>; one keeps
    running (a server) until ctamap profile stops it."""
    from ctamap import native_inject
    monkeypatch.setattr(native_inject, "child_env", lambda run: dict(os.environ, CTAMAP_RUN_DIR=run))
    prog = tmp_path / "srv.py"
    prog.write_text(textwrap.dedent('''
        import os, sys, time, json, subprocess
        run = os.environ["CTAMAP_RUN_DIR"]
        def hook():
            pid = os.getpid()
            open(os.path.join(run, f"seen-{pid}"), "w").close()
            while not os.path.exists(os.path.join(run, "disarm")):
                time.sleep(0.05)
            with open(os.path.join(run, f"done-{pid}"), "w") as f:
                json.dump({"records": 1, "dropped": 0}, f)
        if len(sys.argv) > 1:
            hook(); sys.exit(0)
        child = subprocess.Popen([sys.executable, __file__, "child"])
        hook()
        while True:
            time.sleep(0.1)
    '''))
    run = tmp_path / "run"
    rc = P.run_profile([sys.executable, str(prog)], str(run), delay_s=0.5, window_ms=100, collect_timeout_s=20,
                       build=False)
    assert rc == 0
    rep = json.loads((run / "profile.json").read_text())
    assert rep['collector'] == 'native'
    h = rep["hook"]
    assert len(h["seen"]) == 2 and set(h["seen"]) <= set(h["done"]) | set(h["errors"])  # no cupti here: error-<pid>
    assert rep["exit"] != 0 and "arm_ns" in rep and rep["disarm_ns"] > rep["arm_ns"]


def test_existing_output_cannot_masquerade_as_a_new_profile(tmp_path):
    (tmp_path / "old.map.json.gz").write_bytes(b"old evidence")
    assert P.run_profile(["never-start-this-command"], str(tmp_path)) == 2
    assert (tmp_path / "old.map.json.gz").read_bytes() == b"old evidence"


def test_build_failure_is_recorded_with_raw_evidence(tmp_path, monkeypatch):
    from ctamap import profile_build

    def refuse(argv, *, report):
        assert report["collector"] == "python" and "collection_errors" in report
        raise ValueError("missing stream dependencies")

    monkeypatch.setattr(profile_build, "main", refuse)
    run = tmp_path / "run"
    assert P.run_profile([sys.executable, "-c", "pass"], str(run), delay_s=0,
                         window_ms=1, collect_timeout_s=0, collector='python') == 1
    report = json.loads((run / "profile.json").read_text())
    assert report["status"] == "failed"
    assert "missing stream dependencies" in report["build_error"]
    assert report["parent_wall_ns"]["map_build"] > 0
    assert report["parent_wall_ns"]["capture_export"] > 0
    capture = json.loads((run / "capture.json").read_text())
    assert capture["status"] == "failed"
    assert report["build_error"] in capture["errors"]
    assert (run / "command.log").exists()


def test_stamps_only_collects_raw_without_activity_injection(tmp_path):
    import synth
    from ctamap.cli import main
    from ctamap.record import Layout, Slot

    lay = Layout((Slot("work", grid=(1,), warps=1),))
    words = synth.ctamap1(lay, {(0, 0): dict(sm=0, warps={0: dict(start=1000, waited=1100, end=4500)})})
    data = json.dumps({"schema": "ctamap.raw/1", "layout": lay.to_json(), "words": words})
    run = tmp_path / "run"
    code = ("import os,sys,pathlib; assert 'ctamap.hook' not in sys.modules; "
            "p=pathlib.Path(os.environ['CTAMAP_RUN_DIR']); "
            f"(p/'work.raw.json').write_text({data!r})")
    args = ["profile", "--collector", "stamps", "--manual", "--wait", "--out"]
    assert main(args + [str(run), "--", sys.executable, "-c", code]) == 0
    report = json.loads((run / "profile.json").read_text())
    assert not report["hook"]["seen"] and report["maps"] == ["work.map.json.gz"]
    assert main(args + [str(tmp_path / "empty"), "--", sys.executable, "-c", "pass"]) == 1


def test_stamp_pm_requires_device_coverage_and_alignment(tmp_path):
    from common import small_map
    from ctamap import mapjson

    name = "counters-device-0.json"
    report = {"counter_devices": [0], "counters": {"files": [name]}, "maps": ["a.map.json.gz"]}
    path = str(tmp_path / report["maps"][0])
    m = small_map()
    m["meta"]["device"] = 0
    m["counters"] = {"samples": [[0, 1, 12]], "labels": ["tensor_pct"]}
    mapjson.save(m, path)
    errors = P.stamp_counter_errors(tmp_path, report)
    assert any("missing requested PM" in e for e in errors)
    assert any("clock probes" in e for e in errors)
    (tmp_path / name).touch()
    m["capture_axis"] = {"device": 0, "stamp_clock": {"consistent": True}}
    mapjson.save(m, path)
    assert not P.stamp_counter_errors(tmp_path, report)
    report["counter_devices"].append(1)
    assert any("GPU 1: no stamped map" in e for e in P.stamp_counter_errors(tmp_path, report))


def test_successful_build_cannot_hide_missing_collector(tmp_path, monkeypatch):
    from ctamap import profile_build

    monkeypatch.setattr(P, "child_env", lambda run: dict(os.environ, CTAMAP_RUN_DIR=run))
    monkeypatch.setattr(profile_build, "main", lambda argv: 0)
    run = tmp_path / "run"
    assert P.run_profile([sys.executable, "-c", "pass"], str(run), delay_s=0,
                         window_ms=1, collect_timeout_s=0, collector='python') == 1
    report = json.loads((run / "profile.json").read_text())
    assert report["status"] == "failed"
    assert report["collection_errors"] == ["no collector attached"]


def test_collection_rejects_partial_and_dropped_records(tmp_path):
    (tmp_path / "done-1").write_text('{"dropped": 2}')
    errors = P.collection_errors(str(tmp_path), {"seen": ["1", "2"], "done": ["1"], "errors": ["3"]})
    assert any("did not finish: 2" in e for e in errors)
    assert any("collector 3 failed" in e for e in errors)
    assert any("dropped activity" in e for e in errors)


def test_a_collector_error_does_not_hide_dropped_records(tmp_path):
    (tmp_path / "done-1").write_text('{"error": "activity records: X", "dropped": 4096}')
    errors = P.collection_errors(str(tmp_path), {"seen": ["1"], "done": ["1"], "errors": []})
    assert errors == ["collector 1: activity records: X", "collector 1: 4096 dropped activity records"]


def test_start_failure_is_recorded(tmp_path):
    run = tmp_path / "run"
    assert P.run_profile([str(tmp_path / "missing-executable")], str(run), build=False, collector='python') == 1
    report = json.loads((run / "profile.json").read_text())
    assert report["status"] == "failed" and "FileNotFoundError" in report["error"]


@pytest.mark.parametrize("mode", ["manual", "arm", "window", "collect", "wait"])
def test_deadline_bounds_every_wait(tmp_path, monkeypatch, mode):
    monkeypatch.setattr(P, "child_env", lambda run: dict(os.environ, CTAMAP_RUN_DIR=run))
    run = tmp_path / "run"
    code = "import time; time.sleep(60)"
    if mode == "wait":
        code = ("import os,json,time; from pathlib import Path; "
                "p=Path(os.environ['CTAMAP_RUN_DIR']); pid=os.getpid(); "
                "(p/f'seen-{pid}').touch(); "
                "(p/f'done-{pid}').write_text(json.dumps({'dropped':0})); time.sleep(60)")
    started = time.monotonic()
    rc = P.run_profile([sys.executable, "-c", code], str(run),
                       manual=mode == "manual", arm_when=str(tmp_path / "never") if mode == "arm" else "",
                       delay_s=0, window_ms=60000 if mode == "window" else 1,
                       wait=mode == "wait", collect_timeout_s=60, max_s=0.5,
                       build=False, collector="python")
    assert rc == 124
    assert time.monotonic() - started < 5
    report = json.loads((run / "profile.json").read_text())
    assert report["timed_out"] and report["status"] == "failed"
    assert report["exit"] is not None
    assert (run / "disarm").exists()


@pytest.mark.parametrize("failure", [None, "before", "after"])
def test_counter_worker_is_ready_before_command_and_starts_before_arm(tmp_path, monkeypatch, failure):
    from ctamap import native_inject
    monkeypatch.setattr(native_inject, 'child_env', lambda run: dict(os.environ, CTAMAP_RUN_DIR=run))
    worker = tmp_path / 'pm.py'
    worker.write_text('''import pathlib, sys, time, json
r=pathlib.Path(sys.argv[1])
(r/'pm-ready').write_text('{}')
while not (r/'pm-start').exists(): time.sleep(.005)
assert not (r/'arm').exists()
(r/'pm-started').write_text(json.dumps({'started_monotonic_ns':time.monotonic_ns()}))
while not (r/'disarm').exists(): time.sleep(.005)
(r/'counters-device-0.json').write_text('{}')
(r/'pm-done').write_text(json.dumps({'files':['counters-device-0.json'], 'errors':[], 'worker_wall_ns':{'decode':65536}}))
''')
    if failure == "after":
        worker.write_text(worker.read_text() + "time.sleep(.15)\nsys.exit(3)\n")
    elif failure == "before":
        worker.write_text(worker.read_text().replace(
            "(r/'pm-done').write_text(json.dumps({'files':['counters-device-0.json'], 'errors':[], 'worker_wall_ns':{'decode':65536}}))",
            "while not list(r.glob('done-*')): time.sleep(.005)\nsys.exit(3)"))
    engine = tmp_path / 'engine.py'
    engine.write_text('''import os, pathlib, time
r=pathlib.Path(os.environ['CTAMAP_RUN_DIR'])
assert (r/'pm-ready').exists()
pid=str(os.getpid())
(r/('seen-'+pid)).write_text('{}')
(r/'engine-ready').write_text('{}')
while not (r/'disarm').exists(): time.sleep(.005)
assert (r/'pm-started').exists()
(r/('done-'+pid)).write_text('{}')
time.sleep(.1)
''')
    original = subprocess.Popen
    def launch(argv, **kwargs):
        if argv[1:3] == ['-m', 'ctamap.counter_capture']:
            assert argv[-2:] == ['fma', '40000']
            argv = [sys.executable, str(worker), *argv[3:]]
        return original(argv, **kwargs)
    monkeypatch.setattr(subprocess, 'Popen', launch)
    run = tmp_path / 'run'
    assert P.run_profile([sys.executable, str(engine)], str(run), arm_when=str(run/'engine-ready'), window_ms=30,
                         collect_timeout_s=2, max_s=5, build=False, counter_devices=[0], counter_focus="fma", counter_image_samples=40000) == (1 if failure else 0)
    result = json.loads((run/'profile.json').read_text())
    assert result['counters']['files'] == ['counters-device-0.json']
    assert result['counter_devices'] == [0]
    assert result['counter_focus'] == 'fma'
    assert result['counter_image_samples'] == 40000
    assert 0 <= result['pm_start_to_arm_ns'] < result['parent_wall_ns']['command_to_disarm_or_exit']
    assert result['hook']['seen'] == result['hook']['done'] and result['hook']['done']
    assert not result['collection_errors']
    if failure:
        assert result['status'] == 'failed' and not result['counters']['complete']
        assert 'counter worker exited 3' in result['error']
        if failure == "after":
            assert result['counters']['errors'] == [result['error']]
            assert result['counters']['worker_wall_ns'] == {'decode': 65536}


def test_invalid_counter_devices_never_start_workload(tmp_path):
    for devices, size in [([], 40000), ([0], 0), ([0], 2**32)]:
        assert P.run_profile(['must-not-run'], str(tmp_path/'run'), counter_devices=devices,
                             counter_image_samples=size) == 2
    assert P.run_profile(['must-not-run'], str(tmp_path/'run'), counter_devices=[0, 0]) == 2
    assert not (tmp_path/'run').exists()


@pytest.mark.parametrize("exited", [True, False])
def test_stop_permission_error_requires_confirmed_child_exit(monkeypatch, exited):
    class Child:
        pid = 12345
        returncode = None
        def poll(self):
            return None
        def wait(self, timeout):
            assert 0 <= timeout <= .1
            if not exited:
                raise subprocess.TimeoutExpired("child", timeout)
            self.returncode = 0
            return 0
    calls = []
    def denied(pid, sig):
        calls.append((pid, sig))
        raise PermissionError("group unavailable")
    monkeypatch.setattr(P.os, "killpg", denied)
    if exited:
        assert P.stop(Child()) == 0
    else:
        with pytest.raises(PermissionError):
            P.stop(Child())
    assert len(calls) == 1  # no alternative signal or retry against a denied group


@pytest.mark.parametrize("manual,collector", [(False, "native"), (True, "python")])
def test_window_activity_requires_explicit_native_handshake(tmp_path, manual, collector):
    assert P.run_profile(["never-start"], str(tmp_path), manual=manual, collector=collector,
                         window_activity=True) == 2
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("failure", ["before-arm", "after-arm"])
def test_manual_capture_surfaces_pm_failure_while_command_waits(tmp_path, monkeypatch, failure):
    from ctamap import native_inject
    monkeypatch.setattr(native_inject, "child_env", lambda run: dict(os.environ, CTAMAP_RUN_DIR=run))
    worker = tmp_path / "worker.py"
    worker.write_text("""import pathlib, sys, time
r = pathlib.Path(sys.argv[1])
(r / 'pm-ready').touch()
while not (r / sys.argv[2]).exists(): time.sleep(.005)
(r / 'pm-error').write_text('{"error":"PM device lost"}')
sys.exit(1)
""")
    original = subprocess.Popen

    def launch(argv, **kwargs):
        if argv[1:3] == ["-m", "ctamap.counter_capture"]:
            trigger = "arm" if failure == "after-arm" else "started"
            argv = [sys.executable, str(worker), argv[3], trigger]
        return original(argv, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", launch)
    run = tmp_path / "run"
    trigger = "arm" if failure == "after-arm" else "started"
    cmd = [sys.executable, "-c", "import pathlib,sys,time; pathlib.Path(sys.argv[1]).touch(); time.sleep(30)",
           str(run / trigger)]
    assert P.run_profile(cmd, str(run), manual=True, build=False, counter_devices=[0], max_s=4) == 1
    report = json.loads((run / "profile.json").read_text())
    assert "PM device lost" in report["error"] and (run / "disarm").exists()


@pytest.mark.parametrize("failure", [False, True])
def test_manual_pm_windows_share_worker_and_keep_clock_gaps(tmp_path, monkeypatch, failure):
    from ctamap import counters, native_inject
    def prepare(run):
        assert worker_launched
        (tmp_path/'env-ready').touch()
        return dict(os.environ, CTAMAP_RUN_DIR=run)

    worker_launched = False
    monkeypatch.setattr(native_inject, 'child_env', prepare)
    worker = tmp_path/'worker.py'
    worker.write_text("""import json, pathlib, sys, time
for i, folder in enumerate([sys.argv[1], sys.argv[7]]):
    d = pathlib.Path(folder)
    while not (d.parent.parent/'env-ready').exists(): time.sleep(.002)
    (d/'pm-ready').write_text(json.dumps(dict(setup_start_monotonic_ns=time.monotonic_ns())))
    while not (d/'arm').exists(): time.sleep(.002)
    if i and sys.argv[8]=='True':
        (d/'pm-error').write_text(json.dumps(dict(error='second failed')))
        sys.exit(1)
    (d/'pm-started').touch()
    while not (d/'disarm').exists(): time.sleep(.002)
    t = 1000 + i*5000
    name = 'counters-device-0.json'
    (d/name).write_text(json.dumps(dict(metrics=['m'],labels=['sm'],values=[[i]],t0=[t],t1=[t+1000],
                                       meta={'pass':'same','device':0,'acquisition_index':i+1,
                                             'acquisition_begin_ns':t-100,'acquisition_end_ns':t+1100})))
    (d/('pm-done' if i else 'pm-saved')).write_text(json.dumps(dict(files=[name],errors=[])))
""")
    engine = tmp_path/'engine.py'
    engine.write_text("""import os, pathlib, time
r = pathlib.Path(os.environ['CTAMAP_RUN_DIR'])
(r/'seen-1').touch()
(r/'arm').touch()
for i in range(2):
    d = r/f'pm-{i}'
    while not (d/'pm-ready').exists(): time.sleep(.002)
    (d/'arm').touch()
    while not (d/'pm-started').exists(): time.sleep(.002)
    (d/'disarm').touch()
(r/'disarm').touch()
(r/'done-1').write_text('{}')
""")
    original = subprocess.Popen
    def launch(argv, **kwargs):
        if argv[1:3] == ['-m', 'ctamap.counter_capture']:
            nonlocal worker_launched
            worker_launched = True
            argv = [sys.executable, str(worker), *argv[3:], str(failure)]
        return original(argv, **kwargs)
    monkeypatch.setattr(subprocess, 'Popen', launch)
    run = tmp_path/'run'
    rc = P.run_profile([sys.executable, str(engine)], str(run), manual=True, wait=True, max_s=5,
                       build=False, counter_devices=[0], counter_windows=2)
    report = json.loads((run/'profile.json').read_text())
    assert (run/'pm-0'/'pm-saved').exists()
    if failure:
        assert rc == 1 and 'second failed' in report['error']
        assert report['counters']['complete'] is False
    else:
        assert rc == 0 and len(report['counters']['windows']) == 2
        stages = report['parent_wall_ns']
        assert 0 < report['pm_worker_startup_ns'] <= sum(stages.values())
        assert all(stages[k] > 0 for k in ('collector_env', 'pm_ready_wait', 'pm_drain', 'pm_combine', 'command_exit'))
        assert 'map_build' not in stages
        t = counters.load_capture(run/'counters-device-0.json', 0)
        assert t.strips(1000, 6000)['samples'] == [[0, 1, 0], [5, 6, 1]]


def _ended_process(run, *marks):
    """A process that loaded the hook and is gone."""
    child = subprocess.Popen([sys.executable, "-c", ""])
    child.wait()
    (run / f"seen-{child.pid}").write_text(json.dumps({"pid": child.pid, "pidns": P.pid_namespace()}))
    for m in marks:
        (run / f"{m}-{child.pid}").write_text("{}")
    return str(child.pid)


def _finished(run, records=5):
    (run / "seen-1").write_text("{}")
    (run / "done-1").write_text(json.dumps({"records": records}))


def test_a_helper_that_exited_before_the_window_is_not_waited_for(tmp_path):
    """An engine may run a short Python process while it starts. It loads the hook and is gone before the window."""
    pid = _ended_process(tmp_path)
    P.note_gone(str(tmp_path))
    _finished(tmp_path)
    (tmp_path / "arm").touch()
    began = time.monotonic()
    hook = P.wait_collected(str(tmp_path), 30)
    assert time.monotonic() - began < 5
    assert P.collection_errors(str(tmp_path), hook) == []
    assert hook["gone_before_window"] == [pid]  # said, not hidden


@pytest.mark.parametrize("marks", [("armed",), ()])
def test_a_process_that_ended_after_the_window_opened_is_missed_at_once(tmp_path, marks):
    """Also one that had not begun to record yet: the hook looks for the window every 10 to 20 ms."""
    (tmp_path / "arm").touch()
    pid = _ended_process(tmp_path, *marks)
    P.note_gone(str(tmp_path))
    _finished(tmp_path)
    began = time.monotonic()
    hook = P.wait_collected(str(tmp_path), 30)
    assert time.monotonic() - began < 5
    assert P.collection_errors(str(tmp_path), hook) == [f"collectors did not finish: {pid}"]


@pytest.mark.parametrize("launcher", [False, True])
def test_a_capture_without_any_record_is_not_complete(tmp_path, launcher):
    """The GPU worker ended early; what is left is a launcher without kernels, or nobody."""
    pid = _ended_process(tmp_path)
    P.note_gone(str(tmp_path))
    if launcher:
        _finished(tmp_path, records=0)
    hook = P.wait_collected(str(tmp_path), 5)
    assert P.collection_errors(str(tmp_path), hook) == [
        f"no kernel was recorded, and these processes ended before the window opened: {pid}"]


def test_a_pid_used_again_or_of_another_namespace_is_not_gone(tmp_path):
    pid = _ended_process(tmp_path)
    P.note_gone(str(tmp_path))
    (tmp_path / f"armed-{pid}").write_text("{}")  # a new process with the number of the helper
    (tmp_path / "seen-999999").write_text(json.dumps({"pid": 999999, "pidns": "pid:[1]"}))  # lives in a container
    P.note_gone(str(tmp_path))
    _finished(tmp_path)
    hook = P.wait_collected(str(tmp_path), 0.5)
    assert P.collection_errors(str(tmp_path), hook) == [f"collectors did not finish: {', '.join(sorted([pid, '999999']))}"]


@pytest.mark.parametrize("name", ["rank0", "999999"])
def test_an_engines_own_ids_are_waited_for(tmp_path, name):
    (tmp_path / f"seen-{name}").write_text("{}")
    P.note_gone(str(tmp_path))
    _finished(tmp_path)
    hook = P.wait_collected(str(tmp_path), 0.5)
    assert P.collection_errors(str(tmp_path), hook) == [f"collectors did not finish: {name}"]


def test_a_helper_whose_collector_failed_before_the_window_does_not_spoil_the_capture(tmp_path):
    """Seen with stock vLLM: CUPTI did not start in a short process that the command ran first."""
    pid = _ended_process(tmp_path)
    (tmp_path / f"error-{pid}").write_text('{"error": "activity callbacks: CUPTI_ERROR_UNKNOWN"}')
    alive = str(os.getpid())
    (tmp_path / f"seen-{alive}").write_text(json.dumps({"pid": int(alive), "pidns": P.pid_namespace()}))
    (tmp_path / f"error-{alive}").write_text('{"error": "x"}')
    P.note_gone(str(tmp_path))
    _finished(tmp_path)
    hook = P.hook_state(str(tmp_path))
    assert hook["gone_before_window"] == [pid] and hook["errors"] == sorted([pid, alive])  # said, not hidden
    assert P.collection_errors(str(tmp_path), hook) == [f"collector {alive} failed: x"]


def test_a_hook_that_failed_before_it_was_seen_and_is_gone_does_not_spoil_the_capture(tmp_path):
    """The Python hook writes seen-<pid> last, so a failure leaves only error-<pid>."""
    pid = _ended_process(tmp_path)
    (tmp_path / f"seen-{pid}").rename(tmp_path / f"error-{pid}")
    P.note_gone(str(tmp_path))
    assert (tmp_path / f"gone-{pid}").exists()

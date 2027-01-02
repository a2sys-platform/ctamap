"""`ctamap profile [options] -- <command> [args...]`: run a command with ctamap attached, as `nsys profile -- cmd`.

The default native collector uses CUDA injection for the command and CUDA child processes. The optional Python
collector installs ``ctamap.hook`` through a chained sitecustomize. Both record kernel activity and CUDA graph edges
(Level 0). Kernels built with ctamap marks write their own records (Levels 1-3); a program saves them into
``CTAMAP_RUN_DIR`` with ``Session.save_raw`` or as an engine stamp dump. Same-capture clock probes are required to
place stamped phases beside the standalone hardware-counter samples.

The window: the run directory's `arm` file starts it and `disarm` ends it. By default `ctamap profile` arms it
`--delay-s` after the start (or when `--arm-when FILE` appears) and disarms it `--window-ms` later; `--manual` leaves
both to the program or the user (`touch <run>/arm`, `touch <run>/disarm`). After the window each process writes
`kernels-<pid>.json` (records whose start falls in the window), `graphs-<pid>.json` and `done-<pid>`; a process that
could not enable CUPTI writes `error-<pid>`.

When every process that loaded the hook is done (or `--collect-timeout-s` passed), the command is stopped
(`--stop`, the default for servers: SIGTERM to its process group, SIGKILL after 30 s) or waited for (`--wait`), and the
maps are built (`ctamap.profile_build`: Level 0 per GPU from the window's steps, Levels 1-3 from the raw records and
engine dumps). Writes `<run>/profile.json` (what ran). Exit status is zero only for a complete requested capture; a partial map does not make collection errors successful.
Usage errors return 2. `--max-s` bounds all command/capture waits; expiration stops the command group
(with up to 30 seconds of termination grace), preserves partial evidence and exits 124.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Optional

HERE = os.path.dirname(os.path.abspath(__file__))
INJECT = os.path.join(HERE, "inject")


def child_env(run: str, base=None) -> dict:
    """The environment of the profiled command: the injector first on PYTHONPATH, ctamap importable, the run dir."""
    env = dict(base if base is not None else os.environ)
    pkg_parent = os.path.dirname(HERE)
    parts = [INJECT, pkg_parent] + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
    seen, path = set(), []
    for p in parts:
        if p not in seen:
            seen.add(p)
            path.append(p)
    env["PYTHONPATH"] = os.pathsep.join(path)
    env["CTAMAP_RUN_DIR"] = run
    env["CTAMAP_OASIS_DIR"] = run  # older engines' name for the same directory
    return env


def _pids(run: str, prefix: str) -> set:
    return {n.split("-", 1)[1] for n in os.listdir(run) if n.startswith(prefix + "-")}


def pid_namespace() -> Optional[str]:
    try:
        return os.readlink("/proc/self/ns/pid")
    except OSError:
        return None


def _ended(run: str, pid: str) -> bool:
    """The process of seen-<pid> or error-<pid> is gone. Only for files a hook wrote: an engine may use the same names with its own id
    (seen-rank0) for what it still has to deliver, and such an id says nothing about a process."""
    try:
        name = next((n for n in (f"seen-{pid}", f"error-{pid}") if os.path.exists(os.path.join(run, n))), f"seen-{pid}")
        with open(os.path.join(run, name)) as f:  # a hook that could not start wrote only the second
            doc = json.load(f)
        if not isinstance(doc, dict) or not (str(doc.get("pid")) == pid or doc.get("collector") == "native"):
            return False
        if doc.get("pidns") != pid_namespace():  # in a container its number means nothing here
            return False
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return True
    except (OSError, ValueError, OverflowError):
        return False
    try:                                    # a zombie still has its pid
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] == "Z"
    except OSError:
        return False


def _unfinished(run: str) -> set:
    return _pids(run, "seen") - _pids(run, "done") - _pids(run, "error")


def note_gone(run: str) -> None:
    """Mark (gone-<pid>) the processes that loaded the hook and ended before the window opened: helpers the command ran
    while starting. They have no records of the window. ``arm`` is looked at last, so a process is marked only if it was
    gone before the window; one that ends later is missed, whether it had begun to record or not. One whose collector could
    not start counts too: it has nothing to say about the window either."""
    ended = [pid for pid in (_unfinished(run) | _pids(run, "error")) - _pids(run, "armed") - _pids(run, "gone") if _ended(run, pid)]
    if not os.path.exists(os.path.join(run, "arm")):
        for pid in ended:
            open(os.path.join(run, f"gone-{pid}"), "w").close()


def wait_collected(run: str, timeout_s: float, proc=None) -> dict:
    """Until every process that loaded the hook wrote done-<pid> (or error-<pid>) or ended, the command exited, or
    timeout. Nobody is left to write for a process that ended; ``collection_errors`` says whether it is missed."""
    end = time.time() + timeout_s
    while time.time() < end:
        if _pids(run, "seen") and all(_ended(run, pid) for pid in _unfinished(run)):
            break
        if proc is not None and proc.poll() is not None:
            break
        time.sleep(0.2)
    return hook_state(run)


def hook_state(run: str) -> dict:
    return {"seen": sorted(_pids(run, "seen")), "done": sorted(_pids(run, "done")),
            "errors": sorted(_pids(run, "error")),
            "gone_before_window": sorted((_pids(run, "gone") & (_unfinished(run) | _pids(run, "error"))) - _pids(run, "armed"))}


def _records(run: str, pid: str) -> int:
    try:
        with open(os.path.join(run, f"done-{pid}")) as f:
            return int(json.load(f).get("records") or 0)
    except (OSError, ValueError, TypeError, AttributeError):
        return 0


def collection_errors(run: str, hook: dict) -> list:
    """A partial capture is useful evidence, but cannot certify a complete profile."""
    errors = []
    if not hook["seen"]:
        errors.append("no collector attached")
    gone = set(hook.get("gone_before_window", ()))
    if gone and not set(hook["errors"]) - gone and not any(_records(run, pid) for pid in hook["done"]):
        errors.append("no kernel was recorded, and these processes ended before the window opened: "
                      + ", ".join(sorted(gone)))
    missing = set(hook["seen"]) - set(hook["done"]) - set(hook["errors"]) - gone
    if missing:
        errors.append("collectors did not finish: " + ", ".join(sorted(missing)))
    for pid in hook["errors"]:
        if pid in gone:
            continue
        try:
            with open(os.path.join(run, f"error-{pid}")) as f:
                why = json.load(f).get("error")
        except (OSError, ValueError, AttributeError):
            why = None
        errors.append(f"collector {pid} failed: {why}" if why else f"collector {pid} failed (error-{pid})")
    for pid in hook["done"]:
        try:
            with open(os.path.join(run, f"done-{pid}")) as f:
                diag = json.load(f)
            if diag.get("error"):
                errors.append(f"collector {pid}: {diag['error']}")
            if diag.get("dropped"):
                errors.append(f"collector {pid}: {diag['dropped']} dropped activity records")
        except (OSError, ValueError, AttributeError) as exc:
            errors.append(f"invalid collector receipt {pid}: {exc}")
    return errors


def stamp_counter_errors(run, report):
    """A PM worker receipt alone does not place a device's samples on a stamped timeline."""
    from . import mapjson

    receipt = report.get("counters")
    if not isinstance(receipt, dict) or not isinstance(receipt.get("files"), list):
        return ["missing or invalid PM file list"]
    devices = set(report["counter_devices"])
    errors, mapped = [], set()
    for device in sorted(devices):
        name = f"counters-device-{device}.json"
        if name not in receipt["files"] or not os.path.isfile(os.path.join(run, name)):
            errors.append(f"GPU {device}: missing requested PM capture")
    if "maps" not in report:  # --no-build only promises the raw files.
        return errors
    for name in report["maps"]:
        try:
            doc = mapjson.load(os.path.join(run, name))
            axis = doc.get("capture_axis") or {}
            device = axis.get("device", (doc.get("meta") or {}).get("device"))
            if device is not None and device not in devices:
                continue
            if device not in devices or not (axis.get("stamp_clock") or {}).get("consistent"):
                errors.append(f"{name}: PM alignment requires enclosing clock probes and device ID")
            elif not (doc.get("counters") or {}).get("samples"):
                errors.append(f"{name}: no PM samples on stamp timeline")
            else:
                mapped.add(device)
        except (ValueError, TypeError, OSError, AttributeError, EOFError, KeyError) as exc:
            errors.append(f"{name}: invalid stamp map: {exc}")
    errors.extend(f"GPU {d}: no stamped map with PM samples" for d in sorted(devices - mapped))
    return errors


def stop(proc, grace_s: float = 30.0) -> int:
    if proc.poll() is not None:
        return proc.returncode
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return proc.wait()
    except PermissionError as denied:
        # The child may have exited during signal delivery; confirm that before accepting the error.
        # Only accept a confirmed exit; never bypass a denial for a still-running process.
        try:
            return proc.wait(timeout=min(grace_s, 0.1))
        except subprocess.TimeoutExpired:
            raise denied from None
    try:
        return proc.wait(timeout=grace_s)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        return proc.wait()


def run_profile(cmd, out: str = "", delay_s: float = 10.0, window_ms: float = 300.0, arm_when: str = "",
                manual: bool = False, wait: bool = False, collect_timeout_s: float = 900.0, key: str = "step",
                build: bool = True, max_s: float = 0.0, collector: str = "native",
                counter_devices=(), counter_interval_ns: int = 20000, counter_focus: str = "tensor",
                window_activity: bool = False, counter_image_samples: int | None = None,
                counter_windows: int = 1, env=None, stdout=None) -> int:
    if window_activity and (collector != "native" or not manual):
        print("ctamap profile: --window-activity requires --manual and native collection", file=sys.stderr)
        return 2
    if not cmd:
        print("ctamap profile: give the command after --", file=sys.stderr)
        return 2
    if counter_windows < 1 or counter_windows > 1 and not (manual and wait and counter_devices):
        print("ctamap profile: multiple PM windows require --manual --wait and --counter-devices", file=sys.stderr)
        return 2
    if counter_image_samples is not None and (not counter_devices or not 0 < counter_image_samples <= 2**32 - 1):
        print("ctamap profile: PM image capacity requires counter devices and a positive uint32", file=sys.stderr)
        return 2
    if counter_focus not in ("tensor", "fma"):
        print("ctamap profile: counter focus must be tensor or fma", file=sys.stderr)
        return 2
    if counter_interval_ns <= 0 or any(d < 0 for d in counter_devices) or len(set(counter_devices)) != len(counter_devices):
        print("ctamap profile: counter devices must be distinct nonnegative indices and interval positive", file=sys.stderr)
        return 2
    if collector == "stamps" and not (manual and wait):
        print("ctamap profile: --collector stamps requires --manual --wait", file=sys.stderr)
        return 2
    run = os.path.abspath(out or os.path.join("ctamap-runs", time.strftime("%Y%m%dT%H%M%S") + f"-{os.getpid()}"))
    if os.path.exists(run) and os.listdir(run):
        print(f"ctamap profile: output directory is not empty: {run}", file=sys.stderr)
        return 2
    os.makedirs(run, exist_ok=True)
    report = {"schema": "ctamap.profile/1", "command": list(cmd), "run": run, "delay_s": delay_s,
              "window_ms": window_ms, "manual": manual, "start_ns": time.time_ns()}
    # Disjoint parent intervals. Worker durations overlap these; never add them.
    report["parent_wall_ns"] = {}
    checkpoint = time.monotonic_ns()

    def elapsed(stage):
        nonlocal checkpoint
        now = time.monotonic_ns()
        report["parent_wall_ns"][stage] = now - checkpoint
        checkpoint = now

    log = open(os.path.join(run, "command.log"), "ab")
    proc = None
    pm_proc = None
    windows = [Path(run)]
    t0 = time.monotonic()
    deadline = t0 + max_s if max_s > 0 else None

    def remaining():
        if deadline is None:
            return None
        budget = deadline - time.monotonic()
        if budget <= 0:
            raise TimeoutError("profile exceeded --max-s")
        return budget

    def pause(seconds):
        budget = remaining()
        time.sleep(seconds if budget is None else min(seconds, budget))
        remaining()

    def pm_wait(name, timeout, folder):
        until = time.monotonic() + timeout
        while not os.path.exists(os.path.join(folder, name)):
            error = os.path.join(folder, "pm-error")
            if os.path.exists(error):
                with open(error) as f:
                    raise RuntimeError(json.load(f)["error"])
            code = pm_proc.poll()
            if code is not None:
                # The worker can atomically publish its receipt between exists() and poll().
                if os.path.exists(os.path.join(folder, name)) or os.path.exists(error):
                    continue
                for window in windows:
                    if (window / "pm-error").exists():
                        raise RuntimeError(json.loads((window / "pm-error").read_text())["error"])
                raise RuntimeError(f"counter worker exited {code} before producing {name}")
            if time.monotonic() >= until:
                raise RuntimeError(f"counter worker exceeded {timeout:g}s waiting for {name}")
            # PM already consumes its finite image while waiting to arm Activity.
            pause(0.0005 if name == "pm-started" else 0.02)
        if name == "pm-done":
            # Preserve diagnostics even if the worker fails after publishing.
            with open(os.path.join(folder, name)) as f:
                receipt = json.load(f)
            if not isinstance(receipt, dict) or not isinstance(receipt.get("errors"), list):
                raise RuntimeError("invalid PM completion receipt")
            if counter_windows == 1:
                report["counters"] = receipt
            try:
                while pm_proc.poll() is None:
                    if time.monotonic() >= until:
                        raise RuntimeError(f"counter worker exceeded {timeout:g}s waiting for exit")
                    pause(0.01)
                if pm_proc.returncode:
                    raise RuntimeError(f"counter worker exited {pm_proc.returncode} after producing {name}")
            except (Exception, KeyboardInterrupt) as exc:
                receipt["complete"] = False
                receipt["errors"].append(f"{type(exc).__name__}: {exc}")
                raise

    previous_term = signal.getsignal(signal.SIGTERM)

    def cancelled(signum, frame):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        raise KeyboardInterrupt()

    signal.signal(signal.SIGTERM, cancelled)
    try:
        report["collector"] = collector
        if window_activity:
            report["window_activity"] = True
            open(os.path.join(run, "window-activity"), "x").close()
        if collector == "native":
            from .native_inject import child_env as injected_env
        elif collector == "stamps":
            def injected_env(run):
                return dict(os.environ, CTAMAP_RUN_DIR=run, CTAMAP_OASIS_DIR=run)
        elif collector == "python":
            injected_env = child_env
        else:
            raise ValueError(f"unknown collector: {collector}")
        if counter_devices:
            report["counter_devices"] = list(counter_devices)
            report["counter_focus"] = counter_focus
            capacity = []
            if counter_image_samples is not None:
                report["counter_image_samples"] = counter_image_samples
                capacity.append(str(counter_image_samples))
            if counter_windows > 1:
                windows = [Path(run) / f"pm-{i}" for i in range(counter_windows)]
                report["counter_windows"] = [p.name for p in windows]
                for folder in windows:
                    folder.mkdir()
                capacity = [str(counter_image_samples or ""), *map(str, windows[1:])]
            spawn_ns = time.monotonic_ns()
            pm_proc = subprocess.Popen(
                [sys.executable, "-m", "ctamap.counter_capture", str(windows[0]),
                 ",".join(map(str, counter_devices)), str(counter_interval_ns), "manual" if manual else "auto", counter_focus, *capacity],
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        elapsed("prepare")
        # Build the injection library while the PM worker initializes. Neither
        # startup cost should consume the target command's warm-up delay.
        child = dict(injected_env(run), **(env or {}))
        elapsed("collector_env")
        if pm_proc is not None:
            pm_wait("pm-ready", 120, windows[0])
            elapsed("pm_ready_wait")
            # Same host monotonic clock. This precedes CUDA setup and overlaps
            # collector_env; older workers may only publish a readiness marker.
            ready = json.loads((windows[0] / "pm-ready").read_text() or "{}")
            setup_ns = ready.get("setup_start_monotonic_ns")
            if type(setup_ns) is int and spawn_ns <= setup_ns <= checkpoint:
                report["pm_worker_startup_ns"] = setup_ns - spawn_ns
        remaining()
        command_start = time.monotonic()
        proc = subprocess.Popen(list(cmd), env=child, stdout=stdout if wait else log,
                                stderr=subprocess.STDOUT if not wait else None, start_new_session=True)
        if not manual:
            while proc.poll() is None:
                if arm_when:
                    if os.path.exists(arm_when):
                        break
                    pause(0.002)
                else:
                    delay_left = delay_s - (time.monotonic() - command_start)
                    if delay_left <= 0:
                        break
                    pause(min(delay_left, 0.1))
            if proc.poll() is None:
                note_gone(run)
                if pm_proc is not None:
                    open(os.path.join(run, "pm-start"), "w").close()
                    pm_wait("pm-started", 30, windows[0])
                arm_begin = time.monotonic_ns()
                open(os.path.join(run, "arm"), "w").close()
                report["arm_ns"] = time.time_ns()
                pause(window_ms / 1000.0)
                open(os.path.join(run, "disarm"), "w").close()
                report["disarm_ns"] = time.time_ns()
                if pm_proc is not None:
                    # Host lead before issuing arm, not a GPU clock or step overhead.
                    info = json.loads((windows[0] / "pm-started").read_text() or "{}")
                    started = info.get("started_monotonic_ns")
                    if type(started) is int and spawn_ns <= started <= arm_begin:
                        report["pm_start_to_arm_ns"] = arm_begin - started
        else:
            while proc.poll() is None and not os.path.exists(os.path.join(run, "disarm")):
                if not os.path.exists(os.path.join(run, "arm")):
                    note_gone(run)
                if pm_proc is not None:
                    if any((w / "pm-error").exists() for w in windows) or pm_proc.poll() is not None and (
                            pm_proc.returncode or not (windows[-1] / "pm-done").exists()):
                        break  # pm_wait below propagates the worker error even if the engine is waiting
                    if counter_windows == 1 and os.path.exists(os.path.join(run, "arm")):
                        pm_wait("pm-started", 30, windows[0])
                pause(0.02)
        elapsed("command_to_disarm_or_exit")
        if pm_proc is not None:
            for folder in windows:
                (folder / "disarm").touch()
            pm_wait("pm-done", collect_timeout_s, windows[-1])
            elapsed("pm_drain")
            if counter_windows > 1:
                from .counter_capture import combine_windows
                report["counters"] = combine_windows(Path(run), windows, counter_devices)
                elapsed("pm_combine")
            if report["counters"]["errors"]:
                raise RuntimeError("; ".join(report["counters"]["errors"]))
        budget = remaining()
        if collector != "stamps":
            report["hook"] = wait_collected(
                run, collect_timeout_s if budget is None else min(collect_timeout_s, budget), proc)
            elapsed("collector_wait")
        budget = remaining()
        if wait:
            report["exit"] = proc.wait(timeout=budget)
        else:
            report["exit"] = stop(proc)
        elapsed("command_exit")
    except (TimeoutError, subprocess.TimeoutExpired):
        report["timed_out"] = True
        report["error"] = "profile exceeded --max-s"
        # Let collectors flush partial evidence before stopping our process group.
        open(os.path.join(run, "disarm"), "w").close()
        report["disarm_ns"] = time.time_ns()
        if proc is not None:
            report["exit"] = stop(proc)
        report["hook"] = hook_state(run)
    except KeyboardInterrupt:
        report["cancelled"] = True
        if proc is not None:
            report["exit"] = stop(proc)
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if pm_proc is not None:
            open(os.path.join(run, "disarm"), "w").close()
            if pm_proc.poll() is None:
                for folder in windows:
                    (folder / "disarm").touch()
                stop(pm_proc)
        if proc is not None and proc.poll() is None:
            stop(proc)
        signal.signal(signal.SIGTERM, previous_term)
        log.close()
    # A PM failure may occur before wait_collected; retain the actual collector
    # receipts instead of claiming no collector attached.
    hook = report["hook"] = hook_state(run)
    if counter_devices and "counters" not in report:
        report["counters"] = {"files": sorted(n for n in os.listdir(run)
                                             if n.startswith("counters-device-") and n.endswith(".json")),
                              "errors": ["PM completion receipt missing"], "complete": False}
    if collector == "stamps":
        raw = [name for name in os.listdir(run) if name.endswith(".raw.json")]
        report["collection_errors"] = [] if raw else ["stamps collector requires *.raw.json in CTAMAP_RUN_DIR"]
    else:
        report["collection_errors"] = collection_errors(run, hook)
    elapsed("cleanup" if "command_exit" in report["parent_wall_ns"] else "interrupted_and_cleanup")
    rc = 0
    if build:
        from . import profile_build

        argv = ["ctamap.profile_build", run, "--key", key]
        try:
            rc = profile_build.main(argv, report=report)
        except SystemExit as e:  # noqa: PERF203
            rc = int(e.code or 0)
        except Exception as exc:  # retain raw data and a machine-readable failure
            rc = 1
            report["build_error"] = f"{type(exc).__name__}: {exc}"
            print(f"ctamap profile: {report['build_error']}", file=sys.stderr)
        elapsed("map_build")
        report["maps"] = sorted(n for n in os.listdir(run) if n.endswith(".map.json.gz"))
    if collector == "stamps" and counter_devices:
        report["collection_errors"].extend(stamp_counter_errors(run, report))
    if report.get("error") or report["collection_errors"] or (wait and report.get("exit")):
        rc = rc or 1
    if report.get("timed_out"):
        rc = 124
    if report.get("cancelled"):
        rc = 130
    report["status"] = "cancelled" if rc == 130 else ("complete" if rc == 0 else "failed")
    report["end_ns"] = time.time_ns()
    with open(os.path.join(run, "profile.json"), "w") as f:
        json.dump(report, f, indent=1)
    if build:
        try:
            from .capture_view import write_capture
            write_capture(run)
        except Exception as exc:
            report["viewer_error"] = f"{type(exc).__name__}: {exc}"
            report["status"] = "failed"
            rc = rc or 1
        # The page can only show pre-export timings. Keep the complete cost in
        # the final receipt without rendering the page a second time.
        elapsed("capture_export")
        report["end_ns"] = time.time_ns()
        pending = Path(run) / "profile.json.tmp"
        pending.write_text(json.dumps(report, indent=1))
        pending.replace(Path(run) / "profile.json")
    print(f"ctamap profile: {run} ({len(report.get('maps', []))} maps)")
    if hook.get("gone_before_window"):
        print("ctamap profile: ended before the window opened, so without records: "
              + ", ".join(hook["gone_before_window"]), file=sys.stderr)
    for error in ([report["error"]] if report.get("error") else []) + report["collection_errors"]:
        print(f"ctamap profile: {error}", file=sys.stderr)
    return rc

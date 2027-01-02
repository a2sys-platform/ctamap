"""CUPTI kernel records of one window, from every Python process of a profiled command (ctamap Level 0).

`ctamap profile -- <command>` puts `ctamap/inject` first on PYTHONPATH; its `sitecustomize.py` imports this module at
the start of every Python process the command starts (and then the environment's own sitecustomize, if any). It does
nothing unless CTAMAP_RUN_DIR (or the older CTAMAP_OASIS_DIR) is set.
Then it enables CUPTI kernel activity before the process's first CUDA work (records of kernels inside CUDA graphs
need the activity enabled before the graphs exist) and records the edges of every CUDA graph the process instantiates
(ctamap.cupti.GraphEdgeRecorder, once per graph, nothing per replay), keeps only the records whose start falls between the driver's
`arm` and `disarm` files in that directory, and writes them as `kernels-<pid>.json` (and the graph edges as
`graphs-<pid>.json`), then `done-<pid>`. Each
process writes `seen-<pid>` when the hook is active, or `error-<pid>` with the reason when CUPTI cannot be enabled.
Never raises into the engine.
"""
import json
import os
import sys
import threading
import time

_DIR = os.environ.get("CTAMAP_RUN_DIR") or os.environ.get("CTAMAP_OASIS_DIR")
_POLL_S = 0.02
# CUPTI delivers buffers from its own thread every _FLUSH_MS (activity_flush_period). The hook never calls
# activity_flush_all: called from the hook's thread it hung an engine's scheduler process (mini-sglang: no done
# file, the engine stopped answering until it was torn down).
_FLUSH_MS = 100
_SETTLE_LIMIT_S = 60


def _write(name, value):
    path = os.path.join(_DIR, name)
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        json.dump(value, f)
    os.replace(tmp, path)


def _pidns():
    try:
        return os.readlink("/proc/self/ns/pid")
    except OSError:
        return None


def _start():
    from cupti import cupti  # cupti-python (ctamap[gpu-cu12] / [gpu-cu13])

    pid = os.getpid()
    lock = threading.Lock()
    state = {"t0": None, "t1": None, "rows": [], "copies": set(), "seen": 0, "busy": 0, "past": False}
    # What CUPTI delivered, for the done file: a window with no record says why.
    diag = {"callbacks": 0, "window_callbacks": 0, "activities": 0, "kinds": {}, "start_min": None,
            "start_max": None, "error": None}
    kinds = {int(cupti.ActivityKind.CONCURRENT_KERNEL), int(cupti.ActivityKind.KERNEL)}

    copies_kind = int(cupti.ActivityKind.MEMCPY)

    def requested():
        return 4 * 1024 * 1024, 0

    def completed(activities):
        try:
            _completed(activities)
        except Exception as exc:  # noqa: BLE001 - kept for the done file; CUPTI's thread must not raise
            diag["error"] = f"{type(exc).__name__}: {exc}"

    def _completed(activities):
        rows = []
        with lock:
            t0, t1, closed = state["t0"], state["t1"], state.get("closed")
            diag["callbacks"] += 1
        if t0 is None or closed:      # outside the window: return at once, the engine's process shares the GIL
            return
        diag["window_callbacks"] += 1
        with lock:
            state["busy"] += 1
        try:
            _scan(activities, t0, t1, rows)
        finally:
            with lock:
                state["rows"].extend(rows)
                state["seen"] += len(rows)
                state["busy"] -= 1

    def _scan(activities, t0, t1, rows):
        # Read in CUPTI's delivery thread (a record does not outlive its buffer), which shares the GIL with the
        # engine's own threads: the host side of the window is perturbed, the GPU side of each step is not.
        for a in activities:
            diag["activities"] += 1
            kind = int(a.kind)
            diag["kinds"][str(kind)] = diag["kinds"].get(str(kind), 0) + 1
            if kind == copies_kind:
                if int(getattr(a, "copy_kind", 0) or 0) == 2:  # device to host: a step ends with one
                    state["copies"].add((int(getattr(a, "correlation_id", 0) or 0), int(getattr(a, "device_id", 0) or 0)))
                continue
            if kind not in kinds:
                continue
            start = int(a.start)
            if t1 is not None and start > t1:
                state["past"] = True      # a kernel that started after the window: its buffers have arrived
            diag["start_min"] = start if diag["start_min"] is None else min(diag["start_min"], start)
            diag["start_max"] = start if diag["start_max"] is None else max(diag["start_max"], start)
            if t0 is None or start < t0 or (t1 is not None and start > t1):
                continue
            rows.append([str(a.name), start, int(a.end), int(getattr(a, "correlation_id", 0) or 0),
                         int(getattr(a, "stream_id", 0) or 0), int(getattr(a, "device_id", 0) or 0),
                         int(getattr(a, "graph_node_id", 0) or 0),
                         [int(getattr(a, f"grid_{x}", 0) or 0) for x in "xyz"],
                         [int(getattr(a, f"block_{x}", 0) or 0) for x in "xyz"]])

    # CUDA graph edges (ctamap.cupti.GraphEdgeRecorder): read once per graph when it is instantiated, so the map of a
    # graph replay walks the graph's real branches instead of a chain in issue order. Optional: on any failure the
    # maps fall back to the chain and graphs-<pid>.json says why.
    recorder, recorder_error = None, None
    try:
        from ctamap.cupti import GraphEdgeRecorder

        recorder = GraphEdgeRecorder()
        recorder_error = recorder.error
    except Exception as exc:  # noqa: BLE001
        recorder_error = f"{type(exc).__name__}: {exc}"

    cupti.activity_register_callbacks(requested, completed)
    cupti.activity_enable(cupti.ActivityKind.CONCURRENT_KERNEL)
    cupti.activity_enable(cupti.ActivityKind.MEMCPY)
    cupti.activity_flush_period(_FLUSH_MS)
    _write(f"seen-{pid}", {"pid": pid, "argv": sys.argv[:4], "ns": time.time_ns(), "pidns": _pidns()})

    def watch():
        arm, disarm = os.path.join(_DIR, "arm"), os.path.join(_DIR, "disarm")
        while not os.path.exists(arm):
            time.sleep(_POLL_S)
        if os.path.exists(os.path.join(_DIR, "pm-ready")):
            while not os.path.exists(os.path.join(_DIR, "pm-started")):
                if os.path.exists(os.path.join(_DIR, "pm-error")) or os.path.exists(disarm):
                    _write(f"error-{pid}", {"error": "PM did not start before disarm"})
                    return
                time.sleep(.001)
        with lock:
            state["t0"] = int(cupti.get_timestamp())
        _write(f"armed-{pid}", {"begin_ns": state["t0"]})
        while not os.path.exists(disarm):
            time.sleep(_POLL_S)
        with lock:
            state["t1"] = int(cupti.get_timestamp())
        # The window's records are in: a kernel that started after it was delivered and no delivery is still being
        # read (reading a buffer in Python takes ~1 s per 20k records). A process without kernels stops at the limit.
        limit = time.time() + _SETTLE_LIMIT_S
        while time.time() < limit:
            time.sleep(_FLUSH_MS / 1000.0)
            with lock:
                if state["busy"] == 0 and (state["past"] or (diag["callbacks"] == 0 and time.time() > limit - 50)):
                    break
        with lock:
            rows = list(state["rows"])
            state["closed"] = True
        dropped = None
        try:
            dropped = int(cupti.activity_get_num_dropped_records(0, 0))
        except Exception:  # noqa: BLE001 - optional figure
            pass
        if rows:
            _write(f"kernels-{pid}.json", {"schema": "ctamap.kernels/1", "pid": pid, "argv": sys.argv[:4],
                                           "window_cupti_ns": [state["t0"], state["t1"]], "dropped": dropped,
                                           "fields": ["name", "start", "end", "correlation", "stream", "device",
                                                      "graph_node", "grid", "block"],
                                           "records": rows,
                                           "copies_to_host": sorted(state["copies"])})
        if rows:
            _write(f"graphs-{pid}.json", {"schema": "ctamap.graphs/1", "pid": pid,
                                          "error": recorder_error,
                                          "errors": list(recorder.errors) if recorder is not None else [],
                                          "graphs": list(recorder.graphs) if recorder is not None else []})
        _write(f"done-{pid}", {"pid": pid, "records": len(rows), "window_cupti_ns": [state["t0"], state["t1"]],
                               "dropped": dropped, **diag})

    threading.Thread(target=watch, name="ctamap-hook", daemon=True).start()


if _DIR:
    try:
        _start()
    except Exception as exc:  # noqa: BLE001 - the engine must run on regardless
        try:
            _write(f"error-{os.getpid()}", {"pid": os.getpid(), "argv": sys.argv[:4], "pidns": _pidns(),
                                            "error": f"{type(exc).__name__}: {exc}"})
        except OSError:
            pass

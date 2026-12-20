"""CUPTI kernel intervals (Level 0 of the instrumentation spec: every kernel, instrumented or not, gets its start and
end from CUPTI's activity records) and the matching of records to the step's launches.

Needs ``cupti-python`` (``pip install cupti-python``; it must match the CUDA major version of the driver bindings you
use, e.g. ``cupti-python==13.*`` with ``cuda-python`` 13). Imported lazily: the core never needs it.

Use::

    tr = KernelTracer()        # before the launches
    ... launches (or graph replays) ..., synchronize
    recs = tr.collect()        # list[KernelRec], times in ns on CUPTI's clock
    tr.close()
    times = match(recs, [("producer", "pc_kernel"), ("consumer", "consumer_kernel")])   # node -> [(start, end)...]
"""
from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class KernelRec:
    name: str  # kernel symbol (often mangled)
    start: int  # ns, CUPTI clock
    end: int
    correlation: int = 0
    stream: int = 0
    device: int = 0
    graph_node_id: int = 0


class KernelTracer:
    def __init__(self, buffer_bytes: int = 32 * 1024 * 1024):
        try:
            from cupti import cupti  # noqa: PLC0415 - optional dependency
        except ImportError as ex:
            raise ModuleNotFoundError(f"{ex}: CUPTI kernel tracing needs cupti-python of your CUDA major version: "
                                      "pip install -e '.[gpu-cu12]' (CUDA 12) or '.[gpu-cu13]' (CUDA 13)") from ex

        self.cupti = cupti
        self.records: list = []
        self._lock = threading.Lock()
        self._buffer_bytes = buffer_bytes
        kinds = {int(cupti.ActivityKind.CONCURRENT_KERNEL), int(cupti.ActivityKind.KERNEL)}

        def requested():
            return self._buffer_bytes, 0

        def completed(activities):
            rows = []
            for a in activities:
                if int(a.kind) in kinds:
                    rows.append(KernelRec(str(a.name), int(a.start), int(a.end), int(a.correlation_id),
                                          int(getattr(a, "stream_id", 0) or 0), int(getattr(a, "device_id", 0) or 0),
                                          int(getattr(a, "graph_node_id", 0) or 0)))
            with self._lock:
                self.records.extend(rows)

        cupti.activity_register_callbacks(requested, completed)
        cupti.activity_enable(cupti.ActivityKind.CONCURRENT_KERNEL)
        self.enabled = True

    def collect(self) -> list:
        self.cupti.activity_flush_all(1)
        with self._lock:
            out, self.records = self.records, []
        return out

    def close(self) -> None:
        if self.enabled:
            self.cupti.activity_flush_all(1)
            self.cupti.activity_disable(self.cupti.ActivityKind.CONCURRENT_KERNEL)
            self.enabled = False


def _is(sym: str, want: str) -> bool:
    """The record's symbol is the wanted kernel: equal, a C++ signature of it (``want(``), its mangled form
    (``_Z<len><want>``), or - for a substring the caller chose - contains it after a non-identifier character."""
    if sym == want or sym.startswith(want + "(") or sym.startswith(f"_Z{len(want)}{want}"):
        return True
    i = sym.find(want)
    while i >= 0:
        before = sym[i - 1] if i else " "
        after = sym[i + len(want)] if i + len(want) < len(sym) else " "
        if not (before.isalnum() or before == "_") and not (after.isalnum() or after == "_"):
            return True
        i = sym.find(want, i + 1)
    return False


def match(records: Sequence[KernelRec], launches: Sequence[tuple], device: int = None) -> list:
    """Records -> repeats of the launch sequence. ``launches``: [(node name, symbol or substring), ...] in issue order
    of one step. Records (of ``device`` if given) are sorted by start and matched greedily in order; a record that
    does not fit the next expected launch starts a new attempt. Returns a list of steps, each {node: (start, end)}
    (incomplete steps are dropped)."""
    recs = sorted((r for r in records if device is None or r.device == device), key=lambda r: (r.start, r.end))
    out, cur, k = [], {}, 0
    for r in recs:
        name, sym = launches[k]
        if _is(r.name, sym):
            cur[name] = (r.start, r.end)
            k += 1
            if k == len(launches):
                out.append(cur)
                cur, k = {}, 0
        elif _is(r.name, launches[0][1]):
            cur, k = {launches[0][0]: (r.start, r.end)}, 1
            if k == len(launches):
                out.append(cur)
                cur, k = {}, 0
        else:
            cur, k = {}, 0
    return out


def durations(steps: Sequence[dict]) -> dict:
    """node -> [end - start, ...] over matched steps (ns)."""
    out: dict = {}
    for s in steps:
        for k, (a, b) in s.items():
            out.setdefault(k, []).append(b - a)
    return out


def own_durations(steps: Sequence[dict], order: Sequence[str]) -> dict:
    """node -> [end - max(start, previous launch's end), ...] (ns): a PDL consumer's time after its producer finished,
    without the time it sat resident waiting (its plain duration includes that wait)."""
    out: dict = {}
    for s in steps:
        prev = None
        for k in order:
            if k not in s:
                continue
            a, b = s[k]
            out.setdefault(k, []).append(b - max(a, prev) if prev is not None else b - a)
            prev = b
    return out


def step_spans(steps: Sequence[dict]) -> list:
    """First start to last end of each matched step (ns)."""
    return [max(b for _, b in s.values()) - min(a for a, _ in s.values()) for s in steps]

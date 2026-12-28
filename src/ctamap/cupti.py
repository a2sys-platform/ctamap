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
    def __init__(self, buffer_bytes: int = 32 * 1024 * 1024, *, enabled: bool = True):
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
        self.enabled = False
        if enabled:
            self.start()

    def start(self) -> None:
        if not self.enabled:
            self.cupti.activity_enable(self.cupti.ActivityKind.CONCURRENT_KERNEL)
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


class GraphEdgeRecorder:
    """Node ids and edges of every CUDA graph this process creates, for the walk of a graph replay.

    Subscribes to CUPTI's resource callbacks; when a graph is instantiated (and when CUPTI reports the copy it
    instantiates), reads its nodes and edges through the driver (libcuda, no extra package) and keeps them in CUPTI
    graph node ids, the ids kernel records carry (``KernelRec.graph_node_id``). Start it before the graphs are built
    (stream capture or graph API alike); ``graph.from_cuda_graphs`` turns the entries into a step's edges. Costs
    nothing while graphs replay: it runs only when a graph is created (H100: ~0.4 ms for a 3-node graph). CUPTI
    allows one callback subscriber per process: if another tool holds it, ``error`` says so and ``graphs`` stays
    empty.

    Use::

        rec = GraphEdgeRecorder()     # before capture / instantiate
        ... build graphs ...
        rec.graphs                    # [{"graph": id, "nodes": [[node id, type], ...], "edges": [[src, dst, kind]]}]
    """

    _GRAPH_CLONED, _GRAPHEXEC_CREATED = 11, 18  # CUpti_CallbackIdResource

    def __init__(self, libcuda: str = "libcuda.so.1"):
        import ctypes  # noqa: PLC0415

        from cupti import cupti  # noqa: PLC0415 - optional dependency

        self.cupti, self._c = cupti, ctypes
        self._lib = ctypes.CDLL(libcuda)
        self._v2 = hasattr(self._lib, "cuGraphGetEdges_v2")
        self.graphs: list = []
        self.errors: list = []
        self.error = None
        self._seen: set = set()
        self._lock = threading.Lock()
        self._sub = None
        try:
            self._sub = cupti.subscribe(self._callback, None)
            cupti.enable_domain(1, self._sub, cupti.CallbackDomain.RESOURCE)
        except Exception as ex:  # noqa: BLE001 - e.g. another subscriber holds CUPTI's callbacks
            self.error = f"{type(ex).__name__}: {ex}"

    def _callback(self, userdata, domain, cbid, cbdata):  # noqa: ARG002 - CUPTI's signature
        try:
            if int(cbid) not in (self._GRAPH_CLONED, self._GRAPHEXEC_CREATED):
                return
            gd = self.cupti.GraphData.from_ptr(int(cbdata.resource_descriptor))
            for h in (int(gd.graph or 0), int(getattr(gd, "original_graph", 0) or 0)):
                if h:
                    self._read(h)
        except Exception as ex:  # noqa: BLE001 - never raise into the driver
            if len(self.errors) < 20:
                self.errors.append(f"{type(ex).__name__}: {ex}")

    def _read(self, handle: int) -> None:
        c, lib = self._c, self._lib
        g = c.c_void_p(handle)
        n = c.c_size_t(0)
        if lib.cuGraphGetNodes(g, None, c.byref(n)) != 0:
            raise RuntimeError("cuGraphGetNodes failed")
        nodes = (c.c_void_p * n.value)()
        if n.value and lib.cuGraphGetNodes(g, nodes, c.byref(n)) != 0:
            raise RuntimeError("cuGraphGetNodes failed")
        ids, rows = {}, []
        for nd in nodes[: n.value]:
            t = c.c_int(-1)
            lib.cuGraphNodeGetType(c.c_void_p(nd), c.byref(t))
            ids[int(nd or 0)] = int(self.cupti.get_graph_node_id(int(nd or 0)))
            rows.append([ids[int(nd or 0)], int(t.value)])
        key = tuple(sorted(i for i, _ in rows))
        with self._lock:
            if key in self._seen:
                return
        m = c.c_size_t(0)
        if self._v2:
            lib.cuGraphGetEdges_v2(g, None, None, None, c.byref(m))
        else:
            lib.cuGraphGetEdges(g, None, None, c.byref(m))
        frm, to = (c.c_void_p * m.value)(), (c.c_void_p * m.value)()
        data = (c.c_ubyte * (8 * max(1, m.value)))()  # CUgraphEdgeData: from_port, to_port, type, reserved[5]
        if m.value:
            rc = (lib.cuGraphGetEdges_v2(g, frm, to, data, c.byref(m)) if self._v2
                  else lib.cuGraphGetEdges(g, frm, to, c.byref(m)))
            if rc != 0:
                raise RuntimeError("cuGraphGetEdges failed")
        edges = [[ids[int(frm[i] or 0)], ids[int(to[i] or 0)],
                  "programmatic" if self._v2 and data[8 * i + 2] == 1 else "completion"]
                 for i in range(m.value)]
        with self._lock:
            if key not in self._seen:
                self._seen.add(key)
                self.graphs.append({"graph": (key[0] >> 32) if key else 0, "nodes": rows, "edges": edges})

    def close(self) -> None:
        if self._sub is not None:
            try:
                self.cupti.unsubscribe(self._sub)
            except Exception:  # noqa: BLE001
                pass
            self._sub = None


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
        for i, k in enumerate(order):
            if k not in s:
                continue
            a, b = s[k]
            # A missing producer must not silently turn resident wait into own time.
            producer = s.get(order[i - 1]) if i else None
            own = b - max(a, producer[1]) if producer else (None if i else b - a)
            out.setdefault(k, []).append(own)
    return out


def step_spans(steps: Sequence[dict]) -> list:
    """First start to last end of each matched step (ns)."""
    return [max(b for _, b in s.values()) - min(a for a, _ in s.values()) for s in steps]

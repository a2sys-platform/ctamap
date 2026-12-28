"""Hardware-counter timeline of a GPU (CUPTI PM sampling) for the counter strips of the map (µSmith §3.2: "overlay
these stamps on hardware counters sampled by Nsight Compute or CUPTI").

PM sampling reads the GPU's performance monitors every ``interval_ns`` of GPU time, device-wide (not per SM or per
kernel), with no kernel replay: the work runs once and the samples are a time series that lines up with the stamps.
``native/pm_sampler.cpp`` wraps CUPTI's PM sampling and profiler-host APIs behind a C API; ``build()`` compiles it on
the GPU machine against the CUPTI headers it finds (``$CUPTI_HOME``, ``$CUDA_HOME/extras/CUPTI``, or the
``nvidia-cuda-cupti`` wheel).

Use (GPU machine)::

    s = PmSampler(device=0, metrics=pick_metrics(0), interval_ns=2000)   # seconds: build BEFORE the work
    s.start(); ... the step ...; synchronize; tl = s.stop()
    s.close()

Pitfall (measured on H100, CUPTI 12.8, 7 metrics at 2 µs): the hardware buffer (512 MiB, KEEP_OLDEST) holds only
~100-200 ms of samples, busy or idle; a longer window makes ``stop`` fail with ``cuptiPmSamplingDecodeData``:
CUPTI_ERROR_OUT_OF_MEMORY (hardware-buffer overflow). Opening a sampler takes seconds, so open first, start right
before the work, stop right after it. On several GPUs open every sampler first and only then start them all.

``Timeline`` (CPU-testable) holds the samples; ``strips`` cuts them to a window and converts times to the map's µs
axis. Sample timestamps are on CUPTI's clock, not %globaltimer. The standalone builder uses enclosing
same-execution clock probes for stamped maps. Legacy correlation helpers are exploratory fits, not evidence
of simultaneous warp/resource behavior or a calibrated timing-error bound.
"""
from __future__ import annotations

import ctypes
import json
import math
import os
import re
import subprocess
from dataclasses import dataclass, field
from time import perf_counter_ns
from typing import Mapping, Optional, Sequence

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.join(HERE, "native", "pm_sampler.cpp")

# What the strips show, as (label, candidate metric names in preference order). The first candidate the chip's
# PM sampling accepts is used (pick_metrics); the names were checked on H100 (GH100).
STRIPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("dram_read_pct", ("dram__read_throughput.avg.pct_of_peak_sustained_elapsed",
                       "dramc__read_throughput.avg.pct_of_peak_sustained_elapsed")),
    ("dram_write_pct", ("dram__write_throughput.avg.pct_of_peak_sustained_elapsed",
                        "dramc__write_throughput.avg.pct_of_peak_sustained_elapsed")),
    ("sm_active_pct", ("sm__cycles_active.avg.pct_of_peak_sustained_elapsed",)),
    ("tensor_pct", ("sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_elapsed",
                    "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
                    "sm__inst_executed_pipe_tensor_op_hmma.avg.pct_of_peak_sustained_elapsed")),
    ("fma_pct", ("sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_elapsed",)),
    ("fmalite_pct", ("sm__pipe_fmalite_cycles_active.avg.pct_of_peak_sustained_elapsed",)),
    ("sm_throughput_pct", ("sm__throughput.avg.pct_of_peak_sustained_elapsed",)),
    ("alu_pct", ("sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_elapsed",)),
    ("fp64_pct", ("sm__pipe_fp64_cycles_active.avg.pct_of_peak_sustained_elapsed",)),
    ("warps_active_pct", ("sm__warps_active.avg.pct_of_peak_sustained_elapsed",)),
    ("l2_pct", ("lts__t_sectors.avg.pct_of_peak_sustained_elapsed",
                "lts__t_bytes.avg.pct_of_peak_sustained_elapsed")),
    ("nvlink_rx_pct", ("nvlrx__bytes.avg.pct_of_peak_sustained_elapsed",
                       "nvlrx__bytes_data_user.avg.pct_of_peak_sustained_elapsed")),
    ("nvlink_tx_pct", ("nvltx__bytes.avg.pct_of_peak_sustained_elapsed",
                       "nvltx__bytes_data_user.avg.pct_of_peak_sustained_elapsed")),
)


# ------------------------------------------------------------------------------------------- timeline (CPU)


def evidence(c: Mapping, span_us=None, *, ranks: Optional[Mapping] = None) -> dict:
    """Shared provenance for summaries and viewers; missing provenance is not same-pass proof."""
    meta = c.get("meta") or {}
    capture_pass = c.get("pass", meta.get("pass", "unknown"))
    alignment = c.get("alignment", meta.get("alignment"))
    missing = meta.get("missing_metrics") or {}
    warnings = []
    if capture_pass != "same":
        warnings.append("Counters are from a separate execution." if capture_pass == "separate"
                        else "Counter execution provenance is unverified.")
    if not alignment:
        warnings.append("Counter alignment method and error are unreported.")
    elif not isinstance(alignment, Mapping) or alignment.get("verified") is not True:
        stamp = alignment.get("stamp_clock") if isinstance(alignment, Mapping) else None
        bound = stamp.get("error_bound_ns") if isinstance(stamp, Mapping) else None
        if isinstance(stamp, Mapping) and stamp.get("consistent") is True and type(bound) in (int, float) and 0 <= bound < float("inf"):
            warnings.append(f"Stamp-clock probe bound ±{bound:g} ns; PM sampling latency and systematic timing error remain unverified.")
        else:
            warnings.append("Counter alignment has not been validated.")
    metrics = dict(zip(c.get("labels") or [], c.get("metrics") or []))
    incompatible, excluded_ranks, unverified_ranks = {}, {}, []
    scope = meta.get("scope", "device")
    for rank, strip in (ranks or {}).items():
        if not strip.get("samples"):
            continue
        sources = dict(zip(strip.get("labels") or [], strip.get("metrics") or []))
        remote = strip.get("meta") or {}
        remote_scope = remote.get("scope", "device")
        origin = strip.get("pass", remote.get("pass", "unknown"))
        clock = strip.get("alignment", remote.get("alignment"))
        stamp = clock.get("stamp_clock") if isinstance(clock, Mapping) else None
        if strip.get("overflow"):
            excluded_ranks[str(rank)] = "counter overflow"
        elif origin == "separate":
            excluded_ranks[str(rank)] = "separate execution"
        elif isinstance(stamp, Mapping) and stamp.get("consistent") is False:
            excluded_ranks[str(rank)] = "inconsistent stamp clock"
        elif origin != "same" or not isinstance(clock, Mapping) or clock.get("verified") is not True:
            unverified_ranks.append(str(rank))
        if str(rank) in excluded_ranks:
            continue
        for label in strip.get("labels") or []:
            if label in c.get("labels", []) and (not metrics.get(label) or metrics[label] != sources.get(label)
                                                  or scope != remote_scope):
                incompatible.setdefault(label, {})[str(rank)] = {"metric": sources.get(label), "scope": remote_scope}
    if excluded_ranks:
        warnings.append("Excluded from rank ranges: " + ", ".join(f"{r} ({why})" for r, why in excluded_ranks.items()))
    if unverified_ranks:
        warnings.append("Rank execution or alignment unverified: " + ", ".join(unverified_ranks))
    if incompatible:
        warnings.append("Rank ranges omitted for different or unknown metrics or scopes: " + ", ".join(incompatible))
    if "hmma" in (metrics.get("tensor_pct") or ""):
        warnings.append("Tensor samples cover HMMA only. Other Tensor instructions are unmeasured.")
    if meta.get("image_capacity_reached"):
        warnings.append("PM decode image reached capacity; the end of the capture may be missing.")
    elif c.get("overflow"):
        warnings.append("Counter buffer overflow: samples are incomplete.")
    dropped = meta.get("dropped_samples", 0)
    rejected = meta.get("excluded_samples") or []
    excluded = len(rejected)
    first = rejected[0] if rejected and isinstance(rejected[0], dict) else {}
    bounds = first.get("start_ns"), meta.get("acquisition_begin_ns"), first.get("end_ns")
    crosses_start = (first.get("index") == 0 and all(type(t) is int for t in bounds)
                     and 0 < bounds[0] < bounds[1] < bounds[2])
    if crosses_start and excluded == 1 and not dropped:
        warnings.append("First PM sample crossed the capture start and was excluded in full.")
    elif dropped or excluded:
        warnings.append(f"PM capture: {dropped} invalid timestamps, {excluded} samples outside acquisition bounds "
                        "removed before slicing.")
    if missing:
        warnings.append("Unavailable counters: " + ", ".join(missing))
    gaps = {}
    if span_us and c.get("labels"):
        from .info import _union, interval_gaps
        for i, label in enumerate(c["labels"], 2):
            valid = _union([(r[0], r[1]) for r in c.get("samples", [])
                            if len(r) > i and r[0] is not None and r[1] is not None and _finite(r[i]) is not None])
            missing_us = interval_gaps(valid, span_us)
            if missing_us:
                gaps[label] = [list(pair) for pair in missing_us]
        if gaps:
            warnings.append("PM coverage is partial. Hatched counter intervals are unmeasured, not zero.")
    return {"unmeasured_us": gaps, "metrics_by_label": metrics, "pass": capture_pass, "scope": scope,
            "scope_note": ("Device-wide samples, not per CTA. SM active is not compute throughput. "
                           "Tensor and FMA pipes cover only their own operations. "
                           "DRAM read and write percentages are separate, not total HBM utilization."),
            "incompatible_rank_metrics": incompatible,
            "excluded_ranks": excluded_ranks, "unverified_ranks": unverified_ranks,
            "alignment": alignment, "overflow": bool(c.get("overflow")),
            "dropped_samples": dropped, "excluded_sample_count": excluded,
            "excluded_start_crossing": crosses_start,
            "compute_metrics": _compute_metrics(c, metrics),
            "missing_metrics": missing, "warnings": warnings}


def _compute_metrics(c, metrics):
    labels = set(c.get("labels") or ())
    compute = {}
    if "sm_active_pct" in labels:
        compute["sm_active_pct"] = "active SM cycles, not compute throughput"
    if "tensor_pct" in labels:
        source = metrics.get("tensor_pct") or ""
        if "hmma" in source:
            tensor = "HMMA instruction rate" if "inst_executed" in source else "HMMA active cycles"
        elif "pipe_tensor_cycles_active" in source:
            tensor = "Tensor pipe active cycles"
        else:
            tensor = "Tensor metric; instruction coverage unknown"
        compute["tensor_pct"] = tensor
    if "fma_pct" in labels:
        compute["fma_pct"] = "FMA pipe active cycles"
    if "fmalite_pct" in labels:
        compute["fmalite_pct"] = "FMA-lite active cycles, not the full FMA pipe"
    return compute


def sample_values(row):
    return [round(x, 2) if _finite(x) is not None else None for x in row]


def _finite_rows(rows):
    return [[_finite(x) for x in row] for row in rows]


def _finite(x):
    return float(x) if x is not None and math.isfinite(x) else None


@dataclass
class Timeline:
    """Samples of one device: per sample [t0, t1) ns on the sampler's clock and one value per metric."""

    metrics: list[str]
    labels: list[str]
    t0: list[int]
    t1: list[int]
    values: list[list[Optional[float]]]  # samples x metrics
    interval_ns: int = 0
    offset_ns: float = 0.0  # added to t0/t1 to put them on %globaltimer (align)
    overflow: bool = False
    meta: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.t0)

    def clean(self, max_dev_ns: float = 60e9) -> int:
        """Drop samples without a valid time (t0 == 0, t1 <= t0, or more than ``max_dev_ns`` from the median start:
        seen with CUPTI 13 for the first sample of a window). Returns the number dropped."""
        if not self.t0:
            return 0
        from statistics import median as _med

        m = _med(self.t0)
        keep = []
        for i, (a, b) in enumerate(zip(self.t0, self.t1)):
            if a > 0 and b > a and abs(a - m) <= max_dev_ns:
                keep.append(i)
                continue
            # Keep raw evidence without copying an unbounded broken capture into every map.
            rejected = self.meta.setdefault("invalid_samples", [])
            if len(rejected) < 16:
                rejected.append({"index": i, "start_ns": a, "end_ns": b,
                                 "values": [_finite(x) for x in self.values[i]],
                                 "reason": "invalid timestamp" if a <= 0 or b <= a else "outside median window"})
        dropped = len(self.t0) - len(keep)
        self.t0 = [self.t0[i] for i in keep]
        self.t1 = [self.t1[i] for i in keep]
        self.values = [self.values[i] for i in keep]
        self.meta["dropped_samples"] = self.meta.get("dropped_samples", 0) + dropped
        return dropped

    def _fields(self) -> dict:
        return {"metrics": self.metrics, "labels": self.labels, "t0": self.t0, "t1": self.t1,
                "values": self.values, "interval_ns": self.interval_ns, "offset_ns": self.offset_ns,
                "overflow": self.overflow, "meta": self.meta}

    def to_json(self) -> dict:
        return {**self._fields(), "values": _finite_rows(self.values)}

    def trim_to_acquisition(self, begin_ns: int, end_ns: int) -> None:
        """Exclude samples crossing known acquisition bounds, retaining their original data as evidence.

        CUPTI can return a first sample spanning the idle gap since the previous acquisition.
        Clipping its interval would falsely attribute the whole sample's counter value to this run.
        """
        # Known capture bounds supersede clean()'s median heuristic, which can
        # discard valid samples at either end of a long or sparse capture.
        rejected = []
        invalid = 0
        keep = None
        for i, (a, b) in enumerate(zip(self.t0, self.t1)):
            if a > 0 and begin_ns <= a < b <= end_ns:
                if keep is not None:
                    keep.append(i)
                continue
            if keep is None:
                keep = list(range(i))
            bad = a <= 0 or b <= a
            if bad:
                invalid += 1
                if len(self.meta.setdefault("invalid_samples", [])) >= 16:
                    continue
            target = self.meta["invalid_samples"] if bad else rejected
            target.append({"index": i, "start_ns": a, "end_ns": b,
                           "values": [_finite(x) for x in self.values[i]],
                           "reason": "invalid timestamp" if bad else "outside acquisition bounds"})
        self.meta.update(acquisition_begin_ns=begin_ns, acquisition_end_ns=end_ns,
                         dropped_samples=self.meta.get("dropped_samples", 0) + invalid,
                         excluded_samples=rejected)
        if keep is not None:
            self.t0 = [self.t0[i] for i in keep]
            self.t1 = [self.t1[i] for i in keep]
            self.values = [self.values[i] for i in keep]

    @classmethod
    def from_json(cls, d: Mapping) -> "Timeline":
        tl = cls(list(d["metrics"]), list(d["labels"]), [int(x) for x in d["t0"]], [int(x) for x in d["t1"]],
                   [list(map(_finite, v)) for v in d["values"]], int(d.get("interval_ns", 0)),
                   float(d.get("offset_ns", 0.0)), bool(d.get("overflow", False)), dict(d.get("meta", {})))
        tl.check_capacity()
        return tl

    def check_capacity(self) -> None:
        """Reject saturated one-shot decodes, including older captures with overflow unset."""
        stats = self.meta.get("native_decode") or {}
        capacity = stats.get("image_samples")
        if not capacity or stats.get("periodic"):
            return
        # CUPTI can report DATA_FULL then an empty chunk. Check before trimming.
        if stats.get("chunks", 0) > 1 or stats.get("raw_samples", len(self)) >= capacity:
            self.overflow = True
            self.meta["image_capacity_reached"] = True

    def strips(self, origin_ns: int, span_ns: float, pad_ns: float = 0.0) -> dict:
        """The samples that overlap [origin - pad, origin + span + pad] on %globaltimer, as the map's strips:
        ``{"labels", "metrics", "samples": [[t0_us, t1_us, v...], ...]}`` with times relative to ``origin_ns``."""
        lo, hi = -pad_ns, span_ns + pad_ns  # relative to origin; integer differences first (float64 step at 1e18)
        rows = []
        for a, b, v in zip(self.t0, self.t1, self.values):
            a2, b2 = float(a - origin_ns) + self.offset_ns, float(b - origin_ns) + self.offset_ns
            if b2 <= lo or a2 >= hi or b2 <= a2:
                continue
            rows.append([round(a2 / 1000.0, 3), round(b2 / 1000.0, 3)] + sample_values(v))
        return {"labels": list(self.labels), "metrics": list(self.metrics), "interval_ns": self.interval_ns,
                "offset_ns": self.offset_ns, "samples": rows,
                "overflow": self.overflow, "meta": dict(self.meta)}

    def mean_in(self, start_ns: float, end_ns: float, base_ns: int = 0) -> list[Optional[float]]:
        """Overlap-weighted mean of each metric over [start, end] (%globaltimer ns, relative to ``base_ns``); None
        without samples."""
        acc = [0.0] * len(self.metrics)
        wsum = [0.0] * len(self.metrics)
        for a, b, v in zip(self.t0, self.t1, self.values):
            a2, b2 = float(a - base_ns) + self.offset_ns, float(b - base_ns) + self.offset_ns
            w = min(b2, end_ns) - max(a2, start_ns)
            if w <= 0:
                continue
            for i, x in enumerate(v):
                if _finite(x) is not None:
                    acc[i] += w * x
                    wsum[i] += w
        return [x / weight if weight else None for x, weight in zip(acc, wsum)]


def align_offset(tl: Timeline, label: str, windows: Sequence[tuple[float, float]], search_ns: float = 200_000,
                 step_ns: float = 250.0) -> tuple[float, float]:
    """The offset (ns, added to sample times) that best lines the metric ``label`` up with known busy
    ``windows`` on %globaltimer (marker kernels): maximises mean(inside) - mean(outside) over a grid of offsets
    around the coarse guess (the difference of the first window's start and the first sample whose value is above
    half the series' max). Returns (offset, contrast at that offset)."""
    if label not in tl.labels:
        raise KeyError(label)
    k = tl.labels.index(label)
    valid = [((a + b) / 2.0, v[k]) for a, b, v in zip(tl.t0, tl.t1, tl.values) if _finite(v[k]) is not None]
    if not valid:
        raise ValueError("no samples")
    mids, ser = zip(*valid)
    hi = max(ser)
    first_hot = next((m for m, x in zip(mids, ser) if x >= hi / 2), mids[0])
    guess = windows[0][0] - first_hot

    def contrast(off: float) -> float:
        ins, outs = [], []
        for m, x in zip(mids, ser):
            t = m + off
            (ins if any(a <= t <= b for a, b in windows) else outs).append(x)
        if not ins or not outs:
            return -1e30
        return sum(ins) / len(ins) - sum(outs) / len(outs)

    best = (guess, contrast(guess))
    n = int(search_ns / step_ns)
    for i in range(-n, n + 1):
        off = guess + i * step_ns
        c = contrast(off)
        if c > best[1]:
            best = (off, c)
    return best


def occupancy_series(intervals: Sequence[tuple[float, float]], t0: float, dt: float, n: int,
                     sms: int = 132):
    """Mean number of resident CTAs / ``sms`` (capped at 1) in each of ``n`` bins of ``dt`` ns from ``t0``, from CTA
    [start, end] intervals (%globaltimer ns): the stamp-side estimate of the SM-active strip. Uses the integral of
    the coverage, I(x) = sum over a_i < x of (x - a_i) - sum over b_i < x of (x - b_i), at the bin edges."""
    import numpy as np

    iv = [(a, b) for a, b in intervals if b > a]
    A = np.sort(np.array([a for a, _ in iv], dtype=np.float64))
    B = np.sort(np.array([b for _, b in iv], dtype=np.float64))
    cA, cB = np.concatenate([[0.0], np.cumsum(A)]), np.concatenate([[0.0], np.cumsum(B)])
    E = t0 + dt * np.arange(n + 1, dtype=np.float64)
    ka, kb = np.searchsorted(A, E), np.searchsorted(B, E)
    I = (ka * E - cA[ka]) - (kb * E - cB[kb])
    return np.minimum(np.diff(I) / dt / sms, 1.0)


def align_to_stamps(tl: Timeline, intervals: Sequence[tuple[float, float]], label: str = "sm_active_pct",
                    dt: float = 250.0, sms: int = 132, base_ns: int = 0) -> dict:
    """The offset (ns, sample clock -> %globaltimer) that best lines the ``label`` strip up with the stamps'
    occupancy (``occupancy_series`` of the CTA intervals of one stamped step, on %globaltimer): cross-correlation
    over every shift that keeps the step inside the sampled window, on a ``dt`` grid. CUPTI's PM sample clock is not
    %globaltimer (about 7.8 s apart on H100, measured on H100), and two clocks drift: align per window. Use a step that
    occurs once in the window (a prefill), then apply the offset to the other steps of the same window. Returns
    {"offset_ns", "corr" (Pearson at the best shift), "second_corr" (best shift more than 20 µs away)}.
    ``intervals`` are relative to ``base_ns`` (an int: the step's origin), so no float64 holds a ~1e18 ns value."""
    import numpy as np

    if label not in tl.labels or not len(tl) or not intervals:
        raise ValueError("no samples or no stamps")
    k = tl.labels.index(label)
    T0, T1 = int(min(tl.t0)), int(max(tl.t1))
    npm = int((T1 - T0) / dt) + 1
    pm = np.zeros(npm)
    cnt = np.zeros(npm)
    for a, b, v in zip(tl.t0, tl.t1, tl.values):  # ints: exact differences
        i0, i1 = int((a - T0) / dt), max(int((b - T0) / dt), int((a - T0) / dt) + 1)
        if _finite(v[k]) is None:
            continue
        pm[i0:i1] += v[k]
        cnt[i0:i1] += 1
    if not cnt.any():
        raise ValueError("no valid samples for " + label)
    pm = np.where(cnt > 0, pm / np.maximum(cnt, 1), np.nan)
    pm = np.where(np.isnan(pm), np.nanmean(pm), pm)
    G0 = min(a for a, _ in intervals)
    G1 = max(b for _, b in intervals)
    no = int((G1 - G0) / dt) + 1
    if no >= npm:
        raise ValueError("the step is longer than the sampled window")
    occ = occupancy_series(intervals, G0, dt, no, sms)
    o = occ - occ.mean()
    if not np.any(o):
        raise ValueError("flat occupancy")
    # Pearson correlation for every shift s (pm[s:s+no] against occ)
    c = np.correlate(pm, o, "valid")  # sum_k pm[s+k] * o[k]
    w = np.ones(no)
    s1 = np.correlate(pm, w, "valid")
    s2 = np.correlate(pm * pm, w, "valid")
    var = np.maximum(s2 - s1 * s1 / no, 1e-12)
    r = c / np.sqrt(var * float((o * o).sum()))
    best = int(np.nanargmax(r))
    far = np.abs(np.arange(len(r)) - best) * dt > 20_000
    second = float(np.nanmax(r[far])) if far.any() else None
    # sample time T0 + s*dt lines up with base + G0: offset = base + G0 - (T0 + s*dt)
    return {"offset_ns": float(base_ns - T0) + G0 - best * dt, "corr": float(r[best]), "second_corr": second,
            "shifts": int(len(r))}


# ------------------------------------------------------------------------------------------- native (GPU)


def _cupti_wheels() -> list[str]:
    """Roots of the installed CUPTI wheels."""
    roots = []
    try:
        import nvidia.cuda_cupti as cc  # noqa: PLC0415

        roots.extend(cc.__path__)
    except ImportError:
        pass
    try:
        import nvidia.cu13 as cu13  # noqa: PLC0415

        roots.extend(cu13.__path__)
    except ImportError:
        pass
    return roots


def _torch_cuda() -> Optional[str]:
    """CUDA major version of the installed torch, from its version file: importing torch would load CUPTI here."""
    from importlib import util  # noqa: PLC0415

    try:
        spec = util.find_spec("torch")
    except ValueError:  # a stand-in module without a spec
        return None
    for folder in (spec.submodule_search_locations or []) if spec else []:
        try:
            with open(os.path.join(folder, "version.py")) as f:
                m = re.search(r"^cuda\b[^=\n]*=\s*['\"](\d+)\.", f.read(), re.M)
        except OSError:
            continue
        if m:
            return m[1]
    return None


def _cupti_api(inc: str) -> Optional[int]:
    try:
        with open(os.path.join(inc, "cupti_version.h")) as f:
            m = re.search(r"^#define\s+CUPTI_API_VERSION\s+(\d+)", f.read(), re.M)
    except OSError:
        return None
    return int(m[1]) if m else None


def cupti_dirs(apis: Optional[tuple] = None) -> tuple[str, str]:
    """(include dir, lib dir) of CUPTI: ``$CUPTI_HOME`` alone when set, else the CUPTI wheel of this Python, then the
    CUDA toolkit (``$CUDA_HOME/extras/CUPTI`` or ``$CUDA_HOME/targets/<arch>``), then wheels for another CUDA version
    than torch's. ``apis``: skip a wheel or toolkit whose CUPTI API version the caller cannot read.

    The wheel comes first because PyTorch loads it: a second CUPTI in the same process fails or stops the process."""
    home = os.environ.get("CUPTI_HOME")
    if home:
        cands = [home]
    else:
        major = _torch_cuda()
        fits = {r: major is None or os.path.exists(os.path.join(r, "lib", f"libcupti.so.{major}"))
                for r in _cupti_wheels()}
        cuda_home = os.environ.get("CUDA_HOME", "/usr/local/cuda")
        cands = [r for r in fits if fits[r]] + [os.path.join(cuda_home, "extras", "CUPTI")]
        for t in ("x86_64-linux", "sbsa-linux", "aarch64-linux"):  # CUDA 13 toolkits keep CUPTI under targets/
            cands.append(os.path.join(cuda_home, "targets", t))
        cands += [r for r in fits if not fits[r]]
    for root in cands:
        inc = os.path.join(root, "include")
        if apis and root != home and _cupti_api(inc) not in apis:
            continue
        for lib in (os.path.join(root, "lib64"), os.path.join(root, "lib")):
            if os.path.exists(os.path.join(inc, "cupti_pmsampling.h")) and os.path.isdir(lib) \
                    and any(x.startswith("libcupti.so") for x in os.listdir(lib)):
                return inc, lib
    raise RuntimeError(f"no usable CUPTI (12.6 or later, with cupti_pmsampling.h{f', API {apis}' if apis else ''}) in "
                       f"{cands}; " + ("fix or unset CUPTI_HOME" if home else "set CUPTI_HOME"))


def _libcupti(lib: str) -> str:
    names = sorted(x for x in os.listdir(lib) if x.startswith("libcupti.so"))
    if not names:
        raise RuntimeError(f"no libcupti.so in {lib}")
    return min(names, key=len)  # libcupti.so if present, else libcupti.so.<major>


def build(out_dir: Optional[str] = None, cuda_home: Optional[str] = None) -> str:
    """Compile native/pm_sampler.cpp into a shared library (cached by source content); returns its path."""
    import hashlib

    inc, lib = cupti_dirs()
    cuda_home = cuda_home or os.environ.get("CUDA_HOME", "/usr/local/cuda")
    with open(SOURCE, "rb") as f:
        h = hashlib.sha256(f.read() + inc.encode() + str(_cupti_api(inc)).encode()).hexdigest()[:12]
    out_dir = out_dir or os.environ.get("CTAMAP_NATIVE_CACHE", os.path.join(os.path.expanduser("~"), ".cache",
                                                                            "ctamap"))
    os.makedirs(out_dir, exist_ok=True)
    so = os.path.join(out_dir, f"libctamap_pms_{h}.so")
    if os.path.exists(so):
        return so
    cxx = os.environ.get("CXX", "g++")
    tmp = f"{so}.tmp{os.getpid()}"  # several ranks may build at once: each its own file, one rename wins
    cmd = [cxx, "-O2", "-shared", "-fPIC", "-std=c++17", f"-I{inc}", f"-I{cuda_home}/include", SOURCE, "-o",
           tmp, f"-L{lib}", f"-l:{_libcupti(lib)}", f"-Wl,-rpath,{lib}"]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if p.returncode != 0:
        raise RuntimeError(f"pm_sampler build failed: {' '.join(cmd)}\n{p.stderr[-4000:]}")
    os.replace(tmp, so)
    return so


class _Lib:
    _inst = None

    def __init__(self, path: str):
        L = ctypes.CDLL(path)
        L.pms_error.restype = ctypes.c_char_p
        for fn in ("pms_chip", "pms_base_metrics"):
            getattr(L, fn).argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t]
        L.pms_sub_metrics.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
        L.pms_probe_begin.argtypes = [ctypes.c_int]
        L.pms_probe_begin.restype = ctypes.c_void_p
        L.pms_probe_end.argtypes = [ctypes.c_void_p]
        L.pms_probe_end.restype = None
        L.pms_probe_config.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        L.pms_open.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_uint64, ctypes.c_size_t, ctypes.c_size_t]
        L.pms_decode_stats.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_uint64)]
        L.pms_count.restype = ctypes.c_longlong
        L.pms_read.restype = ctypes.c_longlong
        L.pms_read.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
                               ctypes.POINTER(ctypes.c_double), ctypes.c_longlong]
        L.pms_timestamp.restype = ctypes.c_uint64
        self.L = L

    @classmethod
    def get(cls) -> "_Lib":
        if cls._inst is None:
            cls._inst = cls(build())
        return cls._inst

    def err(self) -> str:
        return self.L.pms_error().decode(errors="replace")

    def text(self, fn, *args) -> str:
        n = fn(*args, None, 0)
        if n < 0:
            raise RuntimeError(self.err())
        buf = ctypes.create_string_buffer(n + 16)
        if fn(*args, buf, len(buf)) < 0:
            raise RuntimeError(self.err())
        return buf.value.decode(errors="replace")


def chip(device: int = 0) -> str:
    lib = _Lib.get()
    return lib.text(lib.L.pms_chip, device)


def base_metrics(device: int = 0) -> list[tuple[int, str]]:
    """(metric type, base name) of every PM-sampling metric of the device's chip."""
    lib = _Lib.get()
    out = []
    for ln in lib.text(lib.L.pms_base_metrics, device).splitlines():
        t, _, name = ln.partition(" ")
        if name:
            out.append((int(t), name))
    return out


def sub_metrics(base: str, device: int = 0) -> tuple[list[str], str]:
    lib = _Lib.get()
    lines = lib.text(lib.L.pms_sub_metrics, device, base.encode()).splitlines()
    desc = next((ln[2:] for ln in lines if ln.startswith("# ")), "")
    return [ln for ln in lines if ln and not ln.startswith("# ")], desc


def accepts(metrics: Sequence[str], device: int = 0) -> Optional[str]:
    """None if PM sampling accepts this metric set in one pass, else CUPTI's reason."""
    lib = _Lib.get()
    h = lib.L.pms_open(device, ",".join(metrics).encode(), 100_000, 16 << 20, 16)
    if h < 0:
        return lib.err()
    lib.L.pms_close(h)
    return None


def pick_metrics(device: int = 0, strips: Sequence[tuple[str, Sequence[str]]] = STRIPS,
                 diagnostics: Optional[dict] = None, *, probe=None) -> list[tuple[str, str]]:
    """Choose metrics in priority order, testing each candidate with the accepted set.

    An incompatible strip must not discard later compatible strips. Alternative candidates
    are tested with the complete set, not merely accepted in isolation.
    """
    probe = accepts if probe is None else probe
    chosen, missing = [], {}
    # Each successful probe opens and tears down a hardware session. Try the
    # high-priority prefix and the L2/link tail in batches; never skip a
    # preferred alternative after a failed batch (including on another chip).
    skip_until = 0
    for i, (label, cands) in enumerate(strips):
        if i < skip_until:
            continue
        if i == 0 or i == len(strips) - 3:
            group = strips[i:i + 3]
            if len(group) == 3 and all(options for _, options in group):
                batch = [(name, options[0]) for name, options in group]
                if probe([m for _, m in chosen + batch], device) is None:
                    chosen.extend(batch)
                    skip_until = i + len(batch)
                    continue
        reasons = []
        for metric in cands:
            reason = probe([m for _, m in chosen] + [metric], device)
            if reason is None:
                chosen.append((label, metric))
                break
            reasons.append({"metric": metric, "reason": reason})
        else:
            missing[label] = {"reason": "no candidate compatible with selected metrics",
                              "candidates": reasons,
                              "detail": reasons[-1]["reason"] if reasons else "no candidates"}
    if diagnostics is not None:
        diagnostics.update({"requested_labels": [label for label, _ in strips],
                            "missing_metrics": missing})
    return chosen


class PmSampler:
    """One PM sampling session on one device (the process's CUDA context must exist).

    The hardware buffer fills at the sampling rate whether kernels run or not: with the map's 7 strip metrics at
    2 µs, 512 MiB held a 101 ms window and overflowed at 200 ms, busy or idle (H100, CUPTI 12.8). An
    overflow makes ``stop`` fail with ``cuptiPmSamplingDecodeData``: CUPTI_ERROR_OUT_OF_MEMORY (CUPTI's documented
    meaning: hardware-buffer record overflow). Construction (``pick_metrics`` + open) takes seconds: build first,
    start right before the work (on several GPUs: open all, then start all)."""

    def __init__(self, device: int = 0, metrics: Optional[Sequence[tuple[str, str]]] = None,
                 interval_ns: int = 1000, hw_buffer: int = 512 << 20, max_samples: int = 200_000, focus: str = "tensor"):
        begin = perf_counter_ns()
        self.lib = _Lib.get()
        loaded = perf_counter_ns()
        open_ns = 0
        self.selection = {}
        self._acquisition = 0
        self._image_samples = max_samples
        if focus not in ("tensor", "fma"):
            raise ValueError(f"unknown counter focus: {focus}")
        strips = list(STRIPS)
        if focus == "fma":
            # Full FMA and tensor/SM-active cannot share one PM pass on H100.
            strips.sort(key=lambda item: 0 if item[0].startswith("dram_") else
                        1 if item[0] == "fma_pct" else 2)
        def config(names, device):
            if self.lib.L.pms_probe_config(snapshot, ",".join(names).encode()) < 0:
                return self.lib.err()
            return None

        self.device, self.interval_ns = device, int(interval_ns)
        # Try host configuration first. Drivers can still reject a valid single-pass
        # config at enable/set-config time, so retain the full device selection path.
        for probe in (config, accepts):
            snapshot = None
            if metrics is None and probe is config:
                snapshot = self.lib.L.pms_probe_begin(device)
                if not snapshot:
                    raise RuntimeError(self.lib.err())
            try:
                self.metrics = list(metrics) if metrics is not None else pick_metrics(
                    device, strips=strips, diagnostics=self.selection, probe=probe)
            finally:
                if snapshot:
                    self.lib.L.pms_probe_end(snapshot)
            self.selection["focus"] = focus
            if not self.metrics:
                raise RuntimeError("no PM sampling metric accepted on this device")
            names = ",".join(m for _, m in self.metrics).encode()
            opening = perf_counter_ns()
            self.h = self.lib.L.pms_open(device, names, self.interval_ns, hw_buffer, max_samples)
            opened = perf_counter_ns()
            open_ns += opened - opening
            if self.h >= 0:
                break
            error = self.lib.err()
            if metrics is not None or probe is accepts or error.startswith("cuptiPmSamplingEnable:"):
                raise RuntimeError(error)
            self.selection["config_retry"] = error
        # Nested in worker setup. Selection includes fallback probes, open includes failed attempts.
        self.selection["sampler_setup_ns"] = {"library": loaded - begin,
                                              "selection": opened - loaded - open_ns,
                                              "open": open_ns}

    def start(self, drain_ms: float = 0.0) -> None:
        """Start sampling. ``drain_ms`` > 0: a thread decodes the hardware buffer every ``drain_ms`` while sampling;
        0 (default): decode only at ``stop``. On H100 (CUPTI 12.8, driver 580) decoding while sampling made the
        decode report a hardware-buffer overflow at every interval <= 20 µs , while one decode after
        ``stop`` took 5448 samples of an 11 ms window at 2 µs: keep sampled windows short (one step)."""
        import threading

        self._begin_ns = self.timestamp()
        if self.lib.L.pms_start(self.h) < 0:
            raise RuntimeError(self.lib.err())
        self._acquisition += 1
        self._periodic = drain_ms > 0
        self._stop_evt = threading.Event()
        self._drain_err = None
        self._thread = None
        if drain_ms > 0:
            def drain():
                while not self._stop_evt.wait(drain_ms / 1000.0):
                    if self.lib.L.pms_decode(self.h) < 0:
                        self._drain_err = self.lib.err()
                        return
            self._thread = threading.Thread(target=drain, daemon=True)
            self._thread.start()

    def stop(self) -> Timeline:
        """Stop, decode everything recorded, return the samples (call after the GPU work synchronized)."""
        self.stop_sampling()
        return self.read_samples()

    def stop_sampling(self) -> None:
        """End hardware acquisition without decoding, so all GPUs can stop before any slow decode."""
        L = self.lib.L
        if getattr(self, "_thread", None) is not None:
            self._stop_evt.set()
            self._thread.join()
            self._thread = None
        if getattr(self, "_drain_err", None):
            L.pms_stop(self.h)
            raise RuntimeError(f"decode while sampling: {self._drain_err}")
        if L.pms_stop(self.h) < 0:
            raise RuntimeError(self.lib.err())
        self._end_ns = self.timestamp()

    def read_samples(self) -> Timeline:
        """Decode a stopped session. Most callers should use stop()."""
        L = self.lib.L
        if L.pms_decode(self.h) < 0:
            raise RuntimeError(self.lib.err())
        n = L.pms_count(self.h)
        if n < 0:
            raise RuntimeError(self.lib.err())
        m = len(self.metrics)
        t0 = (ctypes.c_uint64 * max(n, 1))()
        t1 = (ctypes.c_uint64 * max(n, 1))()
        vals = (ctypes.c_double * max(n * m, 1))()
        k = L.pms_read(self.h, t0, t1, vals, n)
        if k != n:
            raise RuntimeError(f"expected {n} PM samples, read {k}: {self.lib.err()}")
        tl = Timeline([x for _, x in self.metrics], [x for x, _ in self.metrics], list(t0[:k]), list(t1[:k]),
                      [list(vals[i * m:(i + 1) * m]) for i in range(k)], self.interval_ns,
                      overflow=bool(L.pms_overflow(self.h)),
                      meta={"device": self.device, "scope": "device", **self.selection})
        tl.meta["acquisition_index"] = self._acquisition
        if self._acquisition > 1:
            tl.meta.pop("sampler_setup_ns", None)
        fields = ("chunks", "image_bytes", "reset_ns", "decode_ns", "evaluate_ns")
        stats = (ctypes.c_uint64 * len(fields))()
        if L.pms_decode_stats(self.h, stats) < 0:
            raise RuntimeError(self.lib.err())
        tl.meta["native_decode"] = dict(zip(fields, stats), raw_samples=k, image_samples=self._image_samples,
                                        periodic=self._periodic)
        tl.check_capacity()
        tl.trim_to_acquisition(self._begin_ns, self._end_ns)
        return tl

    def timestamp(self) -> int:
        """cuptiGetTimestamp (ns), for comparing clocks."""
        return int(self.lib.L.pms_timestamp())

    def close(self) -> None:
        if self.h >= 0:
            self.lib.L.pms_close(self.h)
            self.h = -1


def save(tl: Timeline, path: str) -> None:
    with open(path, "w") as f:
        # dumps uses the fast encoder. Bound its working set for long captures.
        encode = json.JSONEncoder(separators=(",", ":")).encode
        f.write("{")
        for i, (key, value) in enumerate(tl._fields().items()):
            f.write(("," if i else "") + encode(key) + ":")
            if key not in ("t0", "t1", "values"):
                f.write(encode(value))
                continue
            f.write("[")
            for start in range(0, len(value), 4096):
                batch = value[start:start + 4096]
                if start:
                    f.write(",")
                f.write(encode(_finite_rows(batch) if key == "values" else batch)[1:-1])
            f.write("]")
        f.write("}")


def load_capture(path, device: int) -> Timeline:
    """Validate identity and provenance before putting PM data on a live capture axis."""
    timeline = load(path)
    if not (len(timeline.t0) == len(timeline.t1) == len(timeline.values)):
        raise ValueError("inconsistent PM timestamp and sample counts")
    if len(timeline.metrics) != len(timeline.labels) or any(len(v) != len(timeline.labels) for v in timeline.values):
        raise ValueError("inconsistent PM metric and value counts")
    if any(a >= b or (i and timeline.t1[i - 1] > a)
           for i, (a, b) in enumerate(zip(timeline.t0, timeline.t1))):
        raise ValueError("invalid or overlapping PM sample intervals")
    if timeline.meta.get("device") != device:
        raise ValueError(f"counter device mismatch for GPU {device}")
    if timeline.offset_ns != 0 or timeline.meta.get("pass") != "same":
        raise ValueError("capture PM samples must retain unmodified same-execution timestamps")
    return timeline


def load(path: str) -> Timeline:
    with open(path) as f:
        return Timeline.from_json(json.load(f))

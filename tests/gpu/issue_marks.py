"""CTAMAP_*_ISSUE on the current GPU: the same kernel with ordered and with ISSUE marks, in both record layouts, must give
the same phases in the same order, and the map must label exactly the ISSUE ones. No timing claim here."""
import json
import os
from pathlib import Path

import torch
from ctamap import diff, info
from ctamap.build import build_map
from ctamap.check import check_cuda
from ctamap.codegen import off_identity
from ctamap.nvrtc import Kernel, i32, ptr
from ctamap.record import Layout, Slot

if __package__:
    from .counted_loop import Loop, src as LOOP
else:
    from counted_loop import Loop, src as LOOP

FLAT = r"""
#include <ctamap/ctamap.cuh>
CTAMAP_PHASES(submit, loaded);
extern "C" __global__ void copy_rows(int *data, int n CTAMAP_PARAM) {
  CTAMAP_START();
  CTAMAP_WAITED();
  int v = data[threadIdx.x + 32 * (n - 1)];
  CTAMAP_PHASE(submit);
  data[threadIdx.x] = v + n;
  __syncthreads();
  CTAMAP_PHASE(loaded);
  CTAMAP_END();
}
"""


def capture(source, name, slot, n=3):
    report = check_cuda(source)
    assert report.ok, [str(f) for f in report.findings]
    assert off_identity(source, [name])["identical"]
    layout = Layout((slot,))
    buf = torch.zeros(layout.words, dtype=torch.int64, device="cuda")
    data = torch.ones(n * 32, dtype=torch.int32, device="cuda")
    Kernel.build(source, name, True, warps=1).launch((1,), (32,), [ptr(data), i32(n), ptr(buf)],
                                                      stream=torch.cuda.current_stream().cuda_stream)
    m = build_map(layout, buf.tolist())
    (_, _, *t), = m["nodes"][0]["warps"]["0"]
    return m, {p: x for p, x in zip(slot.all_phases, t) if x is not None}, data[:32].tolist()


def run():
    torch.zeros(1, device="cuda")
    out = {}
    for kind, source, name, a, b, label in (
            ("flat", FLAT, "copy_rows", "CTAMAP_PHASE(submit)", "CTAMAP_PHASE_ISSUE(submit)", "submit"),
            ("loop", LOOP, "sum_rows", "CTAMAP_ITER(fetch)", "CTAMAP_ITER_ISSUE(fetch)", "fetch")):
        maps = []
        for s in (source, "#define CTAMAP_ISSUE 1\n" + source.replace(a, b)):
            slot = Loop(s).slot(name, warps=1) if kind == "loop" else Slot(name, warps=1, phases=("submit", "loaded"))
            maps.append(capture(s, name, slot))
        (ordered, t0, d0), (issue, t1, d1) = maps
        assert d0 == d1 and list(t0) == list(t1), (t0, t1)
        for t in (t0, t1):  # every named stamp lies between waited and end, in program order
            named = [t[p] for p in t if p not in ("start", "waited", "main", "end")]
            if kind == "loop":  # storage order = program order here
                assert len(named) == 7
            assert [t["waited"], *named, t["end"]] == sorted([t["waited"], *named, t["end"]]), t
        x, y = ordered["nodes"][0], issue["nodes"][0]
        assert (x["phase_clock"], x.get("issue_phases")) == ("globaltimer_ordered", None)
        assert (y["phase_clock"], y.get("issue_phases")) == ("globaltimer_issue", {label: "all"})
        assert not info.phase_clock_evidence(ordered)["warnings"] and label in info.phase_clock_evidence(issue)["warnings"][0]
        changed = diff.compare(ordered, issue)["measurement_changes"][0]["changed"]
        assert changed[:2] == ["clock", "issue_phases"], changed
        out[kind] = dict(ordered=t0, issue=t1, label=y["issue_phases"], changed=changed)
    print("issue marks", json.dumps(out))
    if os.getenv("OASIS_OUT_DIR"):
        (Path(os.environ["OASIS_OUT_DIR"]) / "issue.json").write_text(json.dumps(out))


if __name__ == "__main__":
    run()

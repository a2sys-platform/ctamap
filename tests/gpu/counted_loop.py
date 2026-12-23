"""Portable loop smoke: cross-compile off/on, run zero, short and truncated on the current device."""
import json
import os
from pathlib import Path

import torch
from ctamap.codegen import off_identity
from ctamap.loop import Loop
from ctamap.nvrtc import Kernel, i32, ptr, target_arch
from ctamap.record import Layout, parse

src = r"""
/*CTAMAP_LOOP
{"before":[], "each":["fetch","update"], "after":["write"], "jobs":{"worker":"sum"},
 "requires":[["fetch","update"]], "windows":[]}
*/
#include <ctamap/ctamap.cuh>
extern "C" __global__ void sum_rows(int *data, int n CTAMAP_PARAM) {
  CTAMAP_START();
  CTAMAP_WAITED();
  CTAMAP_ROLE(worker);
  int sum = 0;
  CTAMAP_LOOP_BEGIN();
  for (int i = 0; i < n; ++i) {
    CTAMAP_ITERATION();
    int value = data[threadIdx.x + 32 * i];
    CTAMAP_ITER(fetch);
    sum += value;
    CTAMAP_ITER_RESULT(update, float(sum));
  }
  CTAMAP_LOOP_END();
  data[threadIdx.x] = sum;
  CTAMAP_PHASE_MAIN_END(write, float(sum));
}
"""


def run():
    loop = Loop(src)
    layout = Layout((loop.slot("sum_rows", warps=1),))
    # The driver needs a current context; lazy torch.cuda.init() alone can leave it null.
    buf = torch.empty(layout.words, dtype=torch.int64, device="cuda")
    result = dict(device=target_arch(), compiled=[], capacity=loop.capacity, counts=[])
    for arch in ("sm_90", "sm_100", "sm_120"):
        assert off_identity(src, ["sum_rows"], arch)["identical"]
        assert Kernel.build(src, "sum_rows", True, warps=1, arch=arch, load=False).cubin
        result["compiled"].append(arch)
    plain, marked = [Kernel.build(src, "sum_rows", s, warps=1) for s in (False, True)]
    for key in ("occupancy", "static_smem"):
        assert plain.attrs(32)[key] == marked.attrs(32)[key]
    for n in (0, 3, loop.capacity, loop.capacity + 7):
        data = torch.ones(max(n, 1) * 32, dtype=torch.int32, device="cuda")
        buf.zero_()
        marked.launch((1,), (32,), [ptr(data), i32(n), ptr(buf)], stream=torch.cuda.current_stream().cuda_stream)
        assert data[:32].tolist() == [n] * 32
        w = parse(buf.tolist(), layout).ctas[0][0].warps[0]
        assert w.iterations == n
        assert w.t[-1] is not None and w.t[-1] == w.t[2] == w.t[3]
        result["counts"].append(w.iterations)
    print("counted loop", result)
    if os.getenv("OASIS_OUT_DIR"):
        (Path(os.environ["OASIS_OUT_DIR"]) / "loop.json").write_text(json.dumps(result))


if __name__ == "__main__":
    run()

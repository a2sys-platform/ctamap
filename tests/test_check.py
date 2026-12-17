"""The kernel checker on good and bad sources, and the stripped source of the off-build identity check."""
import os

from ctamap.check import check_cuda, check_cute, check_file, occupancy_sm90
from ctamap.codegen import strip_source

EX = os.path.join(os.path.dirname(__file__), "..", "examples")
TPL = os.path.join(os.path.dirname(__file__), "..", "templates")

BAD = r'''
#include <ctamap/ctamap.cuh>
CTAMAP_PHASES(load, mma);
CTAMAP_ROLES(loader);
__device__ __forceinline__ void my_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ void helper(float* x) { CTAMAP_PHASE(load); }
extern "C" __global__ void k(float* x, int n) {
  int i = threadIdx.x;
  CTAMAP_START();
  CTAMAP_WAITED();
  my_wait();
  if (i > n) return;
  for (int t = 0; t < n; ++t) { CTAMAP_PHASE(mma); CTAMAP_ACC_BEGIN(load); }
  CTAMAP_ROLE(compute);
  CTAMAP_PHASE(epilogue);
  if ((threadIdx.x & 31) == 0) { CTAMAP_END(); return; }
  x[i] = 0;
}
'''


def codes(rep):
    return sorted({f.code for f in rep.findings})


def test_examples_and_templates_pass():
    paths = [os.path.join(EX, d, "kernels.cu") for d in ("01_producer_consumer", "02_two_gpu_sendrecv")]
    paths += [os.path.join(TPL, "cuda", f) for f in sorted(os.listdir(os.path.join(TPL, "cuda")))]
    paths += [os.path.join(TPL, "cute", f) for f in sorted(os.listdir(os.path.join(TPL, "cute")))]
    for p in paths:
        r = check_file(p)
        assert r.ok and r.kernels, (p, [str(f) for f in r.findings])
    r = check_file(paths[0])
    assert r.levels == {"scale_kernel": 0, "pc_kernel": 3, "reduce_kernel": 1}


def test_bad_source_reports_each_rule():
    r = check_cuda(BAD, "bad.cu")
    c = codes(r)
    for code in ("E001", "E002", "E003", "E004", "E005", "E006", "E007", "E008", "E009"):
        assert code in c, (code, [str(f) for f in r.findings])
    assert not r.ok
    msgs = " ".join(f.msg for f in r.findings)
    assert "'compute'" in msgs and "'epilogue'" in msgs


def test_wait_rules():
    ok = r'''
CTAMAP_PHASES(a);
extern "C" __global__ void k(int* x CTAMAP_PARAM) {
  CTAMAP_START();
  cudaGridDependencySynchronize();
  CTAMAP_WAITED();
  if (x[0] > 0) { CTAMAP_END(); return; }
  CTAMAP_END();
}'''
    assert check_cuda(ok).findings == []
    nowait = ok.replace("  CTAMAP_WAITED();\n", "")
    assert codes(check_cuda(nowait)) == ["W101"]
    late = ok.replace("  CTAMAP_WAITED();\n", "  x[1] = 0;\n  CTAMAP_WAITED();\n")
    assert codes(check_cuda(late)) == ["W105"]
    nodep = ok.replace("  cudaGridDependencySynchronize();\n", "")
    assert codes(check_cuda(nodep)) == ["W102"]


def test_cute_checker():
    good = '''
cfg = {"warps": 4, "phases": ["loaded"], "roles": ["w"]}
@cute.kernel
def k(gX, gS):
    st.start(gS)
    st.role(gS, "w")
    for i in range(4):
        st.phase_if(gS, "loaded", i == 0)
    st.end(gS)
'''
    r = check_cute(good)
    assert r.ok and r.levels == {"k": 3}
    bad = good.replace('st.phase_if(gS, "loaded", i == 0)', 'st.phase(gS, "lodaed")').replace("    st.end(gS)\n", "")
    assert codes(check_cute(bad)) == ["E003", "E005", "E006"]


def test_strip_source():
    src = open(os.path.join(EX, "01_producer_consumer", "kernels.cu")).read()
    from ctamap.check import _blank

    s = strip_source(src)
    assert "CTAMAP" not in _blank(s) and "ctamap.cuh" not in s
    assert "int iters )" in s and "gdc_wait();" in s


def test_occupancy_sm90():
    assert occupancy_sm90(32, 0, 256) == 8
    assert occupancy_sm90(128, 0, 256) == 2
    assert occupancy_sm90(60, 33792, 160) == 6


def test_guarded_loop_marks():
    src = r'''
CTAMAP_PHASES(a, b);
extern "C" __global__ void k(int* x, int n CTAMAP_PARAM) {
  CTAMAP_START();
  for (int t = 0; t < n; ++t) {
    CTAMAP_PHASE_IF(a, t == 0);
    CTAMAP_ACC_BEGIN_IF(b, (t & 3) == 0);
    x[t] = t;
    CTAMAP_ACC_END_IF(b, (t & 3) == 0);
  }
  CTAMAP_END();
}'''
    r = check_cuda(src)
    assert r.findings == [] and r.levels == {"k": 3}
    assert "E007" in codes(check_cuda(src.replace("    CTAMAP_ACC_END_IF(b, (t & 3) == 0);\n", "")))


def test_review_regressions():
    # the canonical asm wait right before WAITED: no W105; templates and examples have no findings at all
    for p in [os.path.join(TPL, "cuda", f) for f in os.listdir(os.path.join(TPL, "cuda"))]:
        assert check_file(p).findings == [], p
    split = r'''
CTAMAP_ROLES(producer);
__global__ void k(int* x CTAMAP_PARAM) {
  CTAMAP_START();
  if (threadIdx.x < 128) { CTAMAP_ROLE(producer); CTAMAP_END(); return; }
  if (lane_id() == 0) { x[0] = 1; } else if (x[1]) { CTAMAP_END(); return; }
  CTAMAP_END();
}'''
    c = codes(check_cuda(split))
    assert c == ["E008"]  # only the else-if branch of the lane condition, not the warpgroup split
    assert "E003" not in codes(check_cuda(split.replace("CTAMAP_START();", "CTAMAP_START(); // exit;")))
    loop = "CTAMAP_PHASES(a);\n__global__ void k(int* x CTAMAP_PARAM) {\n  CTAMAP_START();\n" \
           "  for (int i = 0; i < 4; ++i) { CTAMAP_PHASE_AFTER(a, x[i]); }\n  CTAMAP_END();\n}"
    assert codes(check_cuda(loop)) == ["E006"]


def test_strip_keeps_meaning_and_skips_preprocessor():
    src = "#if defined(CTAMAP_DIRECT)\n#endif\n// CTAMAP_END() in a comment\nvoid f(int c, int* y) {\n" \
          "  if (c) CTAMAP_PHASE(x);\n  y[0] = 1;\n}\n"
    s = strip_source(src)
    assert "if (c) ;\n  y[0] = 1;" in s
    assert "#if defined(CTAMAP_DIRECT)" in s and "// CTAMAP_END() in a comment" in s

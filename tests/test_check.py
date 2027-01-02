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


def test_a_wait_helper_counts_by_its_name_only_if_its_body_is_elsewhere():
    kernel = ('extern "C" __global__ void f(int n CTAMAP_PARAM) {\n  CTAMAP_START();\n  pdl_wait();\n'
              '  CTAMAP_WAITED();\n  CTAMAP_END();\n}\n')
    assert codes(check_cuda(kernel)) == []
    wait = '__device__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }\n'
    assert codes(check_cuda(wait + kernel)) == []
    assert codes(check_cuda("__device__ void pdl_wait() { }\n" + kernel)) == ["W102"]
    assert codes(check_cuda("#define pdl_wait()\n" + kernel)) == ["W102"]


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
    # measured on an H100 (CUDA 12.8, example 1's pc_kernel): 80 and 88 registers, 160 threads -> 4 CTAs per SM
    assert occupancy_sm90(80, 33792, 160) == 4 and occupancy_sm90(88, 33792, 160) == 4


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


def test_shared_acc_boundary():
    src = """CTAMAP_PHASES(load, first);
    __global__ void k(int* x CTAMAP_PARAM) {
        CTAMAP_START();
        CTAMAP_ACC_BEGIN(load);
        x[0] = 1;
        CTAMAP_ACC_END_FIRST(load, first);
        CTAMAP_END();
    }"""
    assert check_cuda(src).levels == {"k": 3} and not check_cuda(src).findings
    for phase in ("load", "missing"):
        assert "E005" in codes(check_cuda(src.replace("END_FIRST(load, first)", f"END_FIRST(load, {phase})")))
    assert "E007" in codes(check_cuda(src.replace("CTAMAP_ACC_BEGIN(load);", "")))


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


def test_readme_snippet_passes_and_placeholders_are_named(tmp_path):
    """The README's instrumentation snippet is real code: it passes the rules as pasted. A '...' placeholder pasted into
    a kernel gets a message that names it instead of a bare E003."""
    import re

    readme = open(os.path.join(os.path.dirname(__file__), "..", "README.md")).read()
    snippet = re.search(r"```cpp\n(.*?)```", readme, re.S).group(1)
    rep = check_cuda(snippet, "README.md")
    assert rep.ok and rep.kernels == ["my_kernel"], [str(f) for f in rep.findings]
    ph = snippet.replace("  CTAMAP_END();\n}", "  ...\n  CTAMAP_END();\n}")
    msgs = [str(f) for f in check_cuda(ph, "x.cu").findings]
    assert any("E003" in x and "placeholder" in x for x in msgs)


def test_build_without_cuda_python_prints_a_hint(tmp_path, monkeypatch):
    import ctamap.check as C

    def no_nvrtc(*a, **k):
        raise ModuleNotFoundError("No module named 'cuda'")

    monkeypatch.setattr(C, "build_check", no_nvrtc)
    p = tmp_path / "k.cu"
    p.write_text(open(os.path.join(TPL, "cuda", "pdl_consumer.cu")).read())
    rep = check_file(str(p), build=True, sass=True)
    assert not rep.ok and "cuda-python" in rep.build["error"] and "gpu-cu12" in rep.build["error"]
    assert "No module named" in C.render(rep)


def test_comm_marks_and_poll_loops():
    """E011: a mark inside a spin / poll loop (also through a loop-free load wrapper); marks after the loop and
    around a call of a whole-wait function are fine; comm marks need their phases declared."""
    src = r"""
#include <ctamap/ctamap.cuh>
CTAMAP_PHASES(sent, received);
__device__ __forceinline__ unsigned ld_acq(const unsigned* p) {
  unsigned v; asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ void wait_all(const unsigned* f, unsigned e CTAMAP_FWD_PARAM) { while (ld_acq(f) < e) { } }
extern "C" __global__ void good(const unsigned* f, unsigned e, int n CTAMAP_PARAM) {
  CTAMAP_START();
  CTAMAP_SENT();
  for (int i = 0; i < n; ++i) {
    while (ld_acq(f + i) < e) { }
    CTAMAP_RECEIVED();
  }
  CTAMAP_END();
}
extern "C" __global__ void bad(const unsigned* f, unsigned e CTAMAP_PARAM) {
  CTAMAP_START();
  unsigned v;
  do { v = ld_acq(f); CTAMAP_PHASE_LAST(sent); } while (v < e);
  CTAMAP_RECEIVED_IF(v == e);
  CTAMAP_END();
}
extern "C" __global__ void undeclared(int n CTAMAP_PARAM) {
  CTAMAP_START();
  CTAMAP_WAIT();
  CTAMAP_END();
}
"""
    from ctamap.check import check_cuda
    r = check_cuda(src)
    codes = {(f.kernel, f.code) for f in r.findings}
    assert ("bad", "E011") in codes and not any(k == "good" for k, _ in codes), r.findings
    assert ("undeclared", "E005") in codes
    assert r.levels["good"] == 1


def test_usage_does_not_borrow_another_kernel_or_invent_zero_registers():
    from ctamap import codegen
    from ctamap.codegen import ptxas_info

    log = """Compiling entry function 'sum_long' for 'sm_90'
    Used 80 registers, 1024 bytes smem
    Compiling entry function 'sum' for 'sm_90'
    Used 32 registers
    Compiling entry function 'next' for 'sm_90'
    Used 96 registers, 4096 bytes smem"""
    usage = ptxas_info(log, 'sum')
    assert usage == {"regs": 32, "static_smem": 0}
    row = codegen.compare(dict(usage, occupancy=4), ptxas_info(log, 'missing'))
    assert row["regs_added"] is None and row["occupancy_changed"] is None and row["smem_changed"] is None
    line = codegen.resource_line(row)
    assert "regs/thread 32 → —" in line and "static shared B/CTA 0 → —" in line
    assert "max CTAs/SM 4 → —" in line and "— unavailable" in line


def test_build_symbol_matches_cpp_but_rejects_overloads():
    import pytest
    from ctamap.codegen import ptxas_info

    log = "Compiling entry function '_Z3sumPi' for 'sm_90'\nUsed 42 registers\n"
    assert ptxas_info(log, "sum")["regs"] == 42
    log += "Compiling entry function '_Z3sumPf' for 'sm_90'\nUsed 51 registers\n"
    with pytest.raises(ValueError, match="several mangled"):
        ptxas_info(log, "sum")
    assert ptxas_info(log, "_Z3sumPf")["regs"] == 51


def test_ptxas_stack_is_not_local_allocation_or_spill_traffic():
    from ctamap import codegen

    log = """Compiling entry function 'op' for 'sm_100'
    Function properties for op
        64 bytes stack frame, 0 bytes spill stores, 8 bytes spill loads
    Used 128 registers
    Function properties for helper
        32 bytes stack frame, 24 bytes spill stores, 24 bytes spill loads"""
    diagnostics = []
    info = codegen.ptxas_info(log, "op", diagnostics=diagnostics)
    assert len(diagnostics) == 4 and "helper" not in str(diagnostics)
    assert info == dict(stack_frame=64, spill_stores=0, spill_loads=8, regs=128, static_smem=0)
    row = codegen.compare(dict(local_bytes=0), dict(info, local_bytes=96))
    assert {"stack_frame", "spill_stores", "spill_loads"} <= set(row["unavailable"])
    assert row["local_bytes_delta"] == 96 and row["spill_stores"] == [None, 0]
    line = codegen.resource_line(row)
    assert "ptxas stack B — → 64" in line and "ptxas spill loads B — → 8" in line

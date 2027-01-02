"""CTAMAP_*_ISSUE marks: the real header runs on the CPU (32 lanes in turn), and its record goes through the parser."""
import copy
import os
import re
import shutil
import subprocess

import pytest
import synth

from ctamap import diff, info, overlay, query, record as R, summary
from ctamap.build import build_map
from ctamap.check import check_cuda
from ctamap.loop import Loop
from ctamap.record import Layout, Slot, parse
from ctamap.view import render_html, view_model

HDR = os.path.join(os.path.dirname(__file__), "..", "src", "ctamap", "include", "ctamap", "ctamap.cuh")
CXX = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
START, STEP = synth.BASE, 100  # ordered timer reads and ISSUE reads both advance one shared clock by 100 ns
LOOP = '''/*CTAMAP_LOOP {"before":["setup"],"each":["fetch","add"],"after":["store"],"jobs":{"worker":"sum"},
"requires":[["fetch","add"]],"windows":[]} */
'''

SHIM = r'''
#include <cstdint>
#include <cstdio>
#define __device__
#define __forceinline__ inline
#define __restrict__
struct D { unsigned x, y, z; };
static D threadIdx, blockIdx{0, 0, 0}, blockDim{32, 1, 1}, gridDim{1, 1, 1};
static long long T;
static int __float_as_int(float) { return 0; }
'''


def host_header():
    """The header with only its inline-PTX functions replaced; the marks, lanes and packing are the shipped text."""
    s = open(HDR).read()

    def body(name, new):
        nonlocal s
        s, n = re.subn(rf"(__forceinline__ [\w ]+ {name}\([^)]*\) \{{[^\n]*\n).*?\n\}}", lambda m: m.group(1) + new + "\n}", s,
                       count=1, flags=re.S)
        assert n == 1, name
    body("ordered_now", "return T += 100;")
    body("clk", "return T * 2 % (1ll << 40);")
    body("lane", "return threadIdx.x % 32;")
    body("smid", "return 7;")
    body("sel", "return ln == L ? v : r;")
    s, n = re.subn(r'asm volatile\("mov\.u64 %0, %%globaltimer;" : "=l"\(g\) :: "memory"\);', "g = T += 100;", s)
    assert n == 3 and "asm" not in re.sub(r"//.*", "", s)  # ENTRY_CLOCK, ISSUE and waits in loops; nothing else reads hardware
    return s


def capture(tmp_path, body, phases=None, loop=None, defines=(), start=START):
    """Run ``body`` as one warp's kernel -> (layout, raw words)."""
    if not CXX:
        pytest.skip("no C++ compiler")
    slot = loop.slot("k", warps=1) if loop else Slot(
        "k", warps=1, phases=phases, fmt="ctamap1-packed" if "CTAMAP_PACKED=1" in defines else "ctamap1")
    lay = Layout((slot,))
    names = "" if loop else f"CTAMAP_PHASES({', '.join(phases)});"
    src = f'''{SHIM}{host_header()}
{names}
void k(int n CTAMAP_PARAM) {{ {body} }}
int main() {{
  static long long buf[{lay.words}];
  for (unsigned l = 0; l < 32; ++l) {{ threadIdx.x = l; T = {start}ll; k(3, buf); }}
  for (long long x : buf) printf("%lld\\n", x);
}}'''
    (tmp_path / "k.cpp").write_text(src)
    args = ["CTAMAP=1", "CTAMAP_WARPS=1", *(["CTAMAP_ISSUE=1"] if "_ISSUE(" in body else []), *defines, *(loop.defines() if loop else ())]
    subprocess.run([CXX, "-std=c++17", "-w", *["-D" + a for a in args], "-o", tmp_path / "k", tmp_path / "k.cpp"], check=True)
    return lay, [int(x) for x in subprocess.run([tmp_path / "k"], capture_output=True, text=True, check=True).stdout.split()]


STRAIGHT = "CTAMAP_START(); CTAMAP_WAITED(); CTAMAP_PHASE(a); %s(b); CTAMAP_PHASE(c); CTAMAP_END();"
PACKED = tuple(f"p{i}" for i in range(48))


def times(lay, raw):
    w = parse(raw, lay).ctas[0][0].warps[0]
    return {n: t for n, t in zip(lay.slots[0].all_phases, w.t) if t is not None}


@pytest.mark.parametrize("start", [START, START - START % (1 << 32) + (1 << 32) - 350])  # and across a low-word rollover
@pytest.mark.parametrize("packed", [False, True])
def test_issue_mark_stamps_its_own_phase_with_the_same_time(tmp_path, packed, start):
    kw = dict(phases=("a", "b", "c"), defines=["CTAMAP_PACKED=1"] if packed else [], start=start)
    ordered = capture(tmp_path, STRAIGHT % "CTAMAP_PHASE", **kw)
    issue = capture(tmp_path, STRAIGHT % "CTAMAP_PHASE_ISSUE", **kw)
    assert times(*issue) == times(*ordered)
    assert times(*issue) == {"start": 0, "waited": 100, "a": 200, "b": 300, "c": 400, "end": 500}
    a, b = parse(ordered[1], ordered[0]), parse(issue[1], issue[0])
    assert (a.phase_clocks, a.issue_phases) == (["globaltimer_ordered"], [{}])
    assert (b.phase_clocks, b.issue_phases) == (["globaltimer_issue"], [{"b": "all"}])
    # besides the magic only the word of phase b (lane 6) differs: every ordered word is written exactly as before
    assert [i - R.HDR_WORDS for i, (x, y) in enumerate(zip(ordered[1], issue[1])) if x != y] == [0, 6]
    magic = [(x[R.HDR_WORDS] >> 48) & 0xFFFF for x in (ordered[1], issue[1])]
    assert magic == ([R.PACKED_MAGIC, 0xC7A8] if packed else [R.WARP_MAGIC, 0xC7A7]) and R.ISSUE_MAGICS[magic[1]] == magic[0]
    # an ISSUE stamp under the ordered magic (a device function built with another CTAMAP_ISSUE) is refused
    issue[1][R.HDR_WORDS] = ordered[1][R.HDR_WORDS]
    with pytest.raises(ValueError, match="invalid packed phase" if packed else "without CTAMAP_ISSUE"):
        parse(issue[1], issue[0])


def test_issue_marks_do_not_compile_without_the_option(tmp_path):
    with pytest.raises(subprocess.CalledProcessError):
        capture(tmp_path, STRAIGHT % "CTAMAP_PHASE_ISSUE", phases=("a", "b", "c"), defines=["CTAMAP_ISSUE=0"])
    # below Level 3 the marks are gone and the record is the ordered one
    _, raw = capture(tmp_path, STRAIGHT % "CTAMAP_PHASE_ISSUE", phases=("a", "b", "c"), defines=["CTAMAP_LEVEL=1"])
    assert (raw[R.HDR_WORDS] >> 48) & 0xFFFF == R.WARP_MAGIC


@pytest.mark.parametrize("name", ["p0", "p23", "p24", "p47"])
def test_packed_issue_mark_reaches_both_banks_and_keeps_the_partner(tmp_path, name):
    partner = PACKED[(PACKED.index(name) + 24) % 48]
    lay, raw = capture(tmp_path, f"CTAMAP_START(); CTAMAP_PHASE({partner}); CTAMAP_PHASE_ISSUE({name}); CTAMAP_END();",
                       phases=PACKED, defines=["CTAMAP_PACKED=1"])
    assert times(lay, raw) == {"start": 0, partner: 100, name: 200, "end": 300}
    assert parse(raw, lay).issue_phases == [{name: "all"}]


def loop_capture(tmp_path, fetch="CTAMAP_ITER", setup="CTAMAP_PHASE"):
    return capture(tmp_path, f'''CTAMAP_START(); CTAMAP_WAITED(); CTAMAP_ROLE(worker); {setup}(setup); CTAMAP_LOOP_BEGIN();
      for (int i = 0; i < n; ++i) {{ CTAMAP_ITERATION(); {fetch}(fetch); CTAMAP_ITER(add); }}
      CTAMAP_LOOP_END(); CTAMAP_PHASE(store); CTAMAP_END();''', loop=Loop(LOOP))


def test_iteration_issue_marks_stamp_every_pass(tmp_path):
    ordered, issue = loop_capture(tmp_path), loop_capture(tmp_path, "CTAMAP_ITER_ISSUE")
    assert times(*issue) == times(*ordered)
    assert [times(*issue)[f"{n}{i}"] for i in range(3) for n in ("fetch", "add")] == [300, 400, 500, 600, 700, 800]
    st = parse(issue[1], issue[0])
    assert st.issue_phases == [{"fetch": "all"}] and st.ctas[0][0].warps[0].iterations == 3


def test_summary_viewer_and_diff_name_the_issue_phases(tmp_path):
    a, b = (build_map(*loop_capture(tmp_path, f)) for f in ("CTAMAP_ITER", "CTAMAP_ITER_ISSUE"))
    c = build_map(*loop_capture(tmp_path, "CTAMAP_ITER_ISSUE", "CTAMAP_PHASE_ISSUE"))
    assert a["nodes"][0]["phase_clock"] == "globaltimer_ordered" and "issue_phases" not in a["nodes"][0]
    assert not info.phase_clock_evidence(a)["warnings"] and "submission" not in summary.render_text(summary.summarize(a))
    assert b["nodes"][0]["phase_clock"] == "globaltimer_issue" and b["nodes"][0]["issue_phases"] == {"fetch": "all"}
    line = "k: stamped at submission, not completion (CTAMAP_*_ISSUE): fetch."
    assert line in summary.render_text(summary.summarize(b))
    assert line in view_model(b)["warp_clock"]["warnings"][0] and line in render_html(b)
    # the ordered intervals do not depend on the kind of the named marks
    assert b["nodes"][0]["compute_warp_intervals_us"] == a["nodes"][0]["compute_warp_intervals_us"]
    row, = diff.compare(a, b)["measurement_changes"]
    assert row["changed"] == ["clock", "issue_phases"]
    text = diff.render_text(diff.compare(a, b))
    assert "globaltimer_ordered → globaltimer_issue" in text and "submission: none → fetch. This alone moves the end" in text
    # one more phase switched in a kernel that already had ISSUE marks
    row, = diff.compare(b, c)["measurement_changes"]
    assert row["changed"] == ["issue_phases"]
    assert "submission: fetch → fetch, setup." in diff.render_text(diff.compare(b, c))
    assert not diff.compare(b, copy.deepcopy(b))["measurement_changes"]


def rows_of(table, *keys):
    return {r["phase"]: tuple(r[k] for k in keys) for r in table["rows"]}


def test_phase_tables_label_issue_rows_and_warn_when_the_sides_differ(tmp_path):
    a, b = (build_map(*loop_capture(tmp_path, f)) for f in ("CTAMAP_ITER", "CTAMAP_ITER_ISSUE"))
    ta, tb = (query.phase_table(m, query.Filter()) for m in (a, b))
    assert set(rows_of(ta, "issue").values()) == {(None,)} and "submission" not in query.render_phases(ta)
    kinds = {k: v for k, (v,) in rows_of(tb, "issue").items() if v}
    assert kinds == {f"fetch{i}": "all" for i in range(3)}
    text = query.render_phases(tb)
    assert " fetch0* " in text and " add0 " in text and "* = the mark that ends this phase" in text
    # a launch whose warp rows were pruned keeps the label through its medians
    pruned = copy.deepcopy(b)
    pruned["nodes"][0]["warps"] = {}
    assert rows_of(query.phase_table(pruned, query.Filter()), "issue")["fetch0"] == ("all",)

    vs = query.compare_phases(tb, ta)
    assert rows_of(vs, "issue", "prev_issue")["fetch1"] == ("all", None)
    assert [r["phase"] for r in vs["vs"]["issue_differences"]] == ["fetch0", "fetch1", "fetch2"]
    text = query.render_phases(vs)
    assert "WARNING: the two maps stamped these phases differently: " in text and " fetch0*! " in text
    assert "fetch0 (at submission, vs ordered)" in text
    for r in ta["rows"]:  # some warps at submission, some ordered: neither side is "ordered"
        r["issue"] = "some" if r["issue"] is None and r["phase"] == "fetch0" else r["issue"]
    text = query.render_phases(query.compare_phases(tb, ta))
    assert "fetch0 (at submission, vs some at submission), " in text and "fetch1 (at submission, vs ordered)" in text
    same = query.compare_phases(tb, tb)
    assert not same["vs"]["issue_differences"] and "WARNING" not in query.render_phases(same)

    detail = overlay.launch_detail(b, "k")
    assert detail["phase_clock"] == "globaltimer_issue" and detail["issue_phases"] == {"fetch": "all"}
    lane, = detail["jobs"][0]["lanes"]
    assert rows_of(lane, "issue")["fetch2"] == ("all",) and rows_of(lane, "issue")["add2"] == (None,)
    text = overlay.render_launch(detail)
    assert "phases stamped at submission: fetch;" in text and "fetch0* " in text and "add0* " not in text
    assert "submission" not in overlay.render_launch(overlay.launch_detail(a, "k"))
    kind, = overlay.kind_phases(b, overlay.Overlay(b), ["k"])
    assert rows_of(kind, "issue")["fetch0"] == ("all",) and rows_of(kind, "issue")["store"] == (None,)


def test_one_phase_stamped_both_ways_is_labelled_so(tmp_path):
    lay, raw = capture(tmp_path, STRAIGHT % "CTAMAP_PHASE_ISSUE", phases=("a", "b", "c"))
    _, other = capture(tmp_path, STRAIGHT % "CTAMAP_PHASE", phases=("a", "b", "c"))
    two = Layout((Slot("k", warps=2, phases=("a", "b", "c")),))
    second = other[R.HDR_WORDS:R.HDR_WORDS + R.WARP_WORDS]
    second[0] += 1 << 8  # written by warp 1
    m = build_map(two, raw + second)
    assert m["nodes"][0]["issue_phases"] == {"b": "some"} and m["nodes"][0]["phase_clock"] == "globaltimer_issue"
    assert "b (some stamps)" in info.phase_clock_evidence(m)["warnings"][0]


def test_issue_stamps_refuse_an_ambiguous_range(tmp_path):
    lay, raw = capture(tmp_path, STRAIGHT % "CTAMAP_PHASE_ISSUE", phases=("a", "b", "c"))
    raw[R.HDR_WORDS + R.LANE_GT_END] += 1 << 32
    with pytest.raises(ValueError, match="ambiguous ISSUE"):
        parse(raw, lay)
    # other magics never carry the tag: a legacy cycle count that looks like it stays a cycle count
    raw[R.HDR_WORDS] = synth._s64((R.LEGACY_WARP_MAGIC << 48) | (7 << 16))
    assert parse(raw, lay).issue_phases == [{}]


def test_header_tag_matches_parser():
    assert int(re.search(r"#define CTAMAP_ISSUE_TAG (\w+)", open(HDR).read()).group(1), 0) == R.ISSUE_TAG


# ------------------------------------------------------------------------------------------------ check-kernel

KERNEL = '''CTAMAP_PHASES(a, b);
__device__ void sync_all() { __syncthreads(); }
__global__ void k(float* x, int n CTAMAP_PARAM) {
CTAMAP_START();
%s
CTAMAP_END();
}'''


def found(body, code="E012"):
    return [f for f in check_cuda(KERNEL % body).findings if f.code == code]


@pytest.mark.parametrize("sync", [
    "__syncthreads();", "x[0] = 1; __threadfence();", 'asm volatile("griddepcontrol.wait;" ::: "memory");',
    "cudaGridDependencySynchronize();", "sync_all();", "__syncthreads(); x[1] = x[0];",
    'asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");'])
def test_issue_mark_after_a_completion_is_an_error(sync):
    f, = found(sync + "\nCTAMAP_PHASE_ISSUE(a);")
    assert f.error and f.line == 5 + sync.count("\n") + 1 and "CTAMAP_PHASE_ISSUE(a)" in f.msg
    assert not found(sync + "\nCTAMAP_PHASE(a);")
    assert not found(sync + "\nCTAMAP_PHASE(a); x[2] = x[1]; CTAMAP_PHASE_ISSUE(b);")  # the ordered mark saw it


def test_issue_mark_after_the_previous_pass_barrier():
    loop = "for (int i = 0; i < n; ++i) { %s x[i] = 0; CTAMAP_ITER_ISSUE(a); %s __syncthreads(); %s }"
    assert found(loop % ("", "", ""))
    assert found(loop % ("", "CTAMAP_ITER(b);", ""))
    assert not found(loop % ("", "", "CTAMAP_ITER(b);")) and not found(loop % ("CTAMAP_ITER(b);", "", ""))
    assert not found("x[0] = 1; CTAMAP_PHASE_ISSUE(a); __syncthreads();")  # the barrier is later
    assert not found("/* __syncthreads(); */ CTAMAP_PHASE_ISSUE(a);")


@pytest.mark.parametrize("body, code", [
    ("h(x CTAMAP_FWD); CTAMAP_PHASE_ISSUE(b);", None),  # the helper's own ordered mark follows its barrier
    ("late(x CTAMAP_FWD); CTAMAP_PHASE_ISSUE(b);", "E012"),  # its barrier comes last
    ("early(x CTAMAP_FWD); CTAMAP_PHASE_ISSUE(b);", "W106"),  # it can return right after its barrier
    ("__syncthreads(); plain(x); CTAMAP_PHASE_ISSUE(b);", "E012"),  # a helper without either changes nothing
    ("if (n) { __syncthreads(); } else { CTAMAP_PHASE_ISSUE(b); }", None),
    ("if (n) __syncthreads(); else CTAMAP_PHASE_ISSUE(b);", None),
    ("if (n) { __syncthreads(); CTAMAP_END(); return; } CTAMAP_PHASE_ISSUE(b);", None),
    ("if (n) { __syncthreads(); } CTAMAP_PHASE_ISSUE(b);", "W106"),
    ("__syncthreads(); if (n) { CTAMAP_PHASE(a); } CTAMAP_PHASE_ISSUE(b);", "W106"),
    ("__syncthreads(); if (n) CTAMAP_PHASE(a); else CTAMAP_PHASE(b); CTAMAP_PHASE_ISSUE(b);", None),
    ("__syncthreads(); if (n) { x[0] = 1; } else if (x[1]) { x[2] = 1; } CTAMAP_PHASE_ISSUE(b);", "E012"),
    ("__syncthreads(); CTAMAP_PHASE_IF(a, n == 0); CTAMAP_PHASE_ISSUE(b);", "W106"),
    ("__syncthreads(); for (int i = 0; i < n; ++i) { CTAMAP_PHASE_LAST(a); } CTAMAP_PHASE_ISSUE(b);", "W106"),
    ("__syncthreads(); do { CTAMAP_PHASE_LAST(a); } while (--n); CTAMAP_PHASE_ISSUE(b);", None),
    ("while (n--) { if (x[0]) { __syncthreads(); break; } CTAMAP_PHASE_LAST(a); } CTAMAP_PHASE_ISSUE(b);", "W106"),
    ("switch (n) { case 0: __syncthreads(); break; default: CTAMAP_PHASE_ISSUE(b); }", None),
    ("switch (n) { case 0: __syncthreads(); case 1: CTAMAP_PHASE_ISSUE(b); }", "W106"),
    # new copies between the barrier and the mark: not measured, so not an error
    ('__syncthreads(); asm volatile("cp.async.ca.shared.global [%0], [%1], 4;"); CTAMAP_PHASE_ISSUE(b);', "W106"),
    ("__syncthreads(); ns::cp_async16(x, x + 4); ns::cp_async_commit(); CTAMAP_PHASE_ISSUE(b);", "W106"),
    ("__syncthreads(); copy(x); CTAMAP_PHASE_ISSUE(b);", "W106"),  # submitted in a helper
    ("sync_copy(x); CTAMAP_PHASE_ISSUE(b);", "W106"),
    ('asm volatile("cp.async.commit_group;"); __syncthreads(); CTAMAP_PHASE_ISSUE(b);', "E012"),
    ('__syncthreads(); asm volatile("cp.async.commit_group;"); CTAMAP_PHASE_ISSUE(b);', "E012"),  # no copy
    ('copy(x); asm volatile("cp.async.wait_group 0;"); CTAMAP_PHASE_ISSUE(b);', "E012"),  # the wait came last
    ("__syncthreads(); copy(x); __syncthreads(); CTAMAP_PHASE_ISSUE(b);", "E012"),
    ("__syncthreads(); CTAMAP_PHASE(a); copy(x); CTAMAP_PHASE_ISSUE(b);", None),
    ("if (n) { __syncthreads(); copy(x); } else { __syncthreads(); } CTAMAP_PHASE_ISSUE(b);", "W106"),
    # a return in a lambda leaves the lambda, not the kernel
    ("auto f = [&](int i) { if (i) return 1; return i + 2; };\n__syncthreads(); CTAMAP_PHASE_ISSUE(b);", "E012"),
    ("auto f = [=] __device__ (int i) mutable -> int { return i; }; __syncthreads(); CTAMAP_PHASE_ISSUE(b);", "E012"),
    ("auto f = [&] { return 1; }; __syncthreads(); CTAMAP_PHASE(a); CTAMAP_PHASE_ISSUE(b);", None),
    ("__syncthreads(); if (n) each([&](int i) { x[i] = 0; return; });"
     " else CTAMAP_PHASE(a); CTAMAP_PHASE_ISSUE(b);", "W106"),
    ("__syncthreads(); if (x[0]) { CTAMAP_END(); return; } CTAMAP_PHASE_ISSUE(b);", "E012"),  # an index is no lambda
    # a loop with a fixed trip count runs
    ("__syncthreads(); for (int i = 0; i < 4; ++i) { CTAMAP_PHASE_LAST(a); } CTAMAP_PHASE_ISSUE(b);", None),
    ("__syncthreads(); for (unsigned i = 4u; i > 0; --i) { CTAMAP_PHASE_LAST(a); } CTAMAP_PHASE_ISSUE(b);", None),
    ("__syncthreads(); for (int i = 0; i < ROWS; ++i) { CTAMAP_PHASE_LAST(a); } CTAMAP_PHASE_ISSUE(b);", None),
    ("__syncthreads(); for (int i = 0; i < 0; ++i) { CTAMAP_PHASE_LAST(a); } CTAMAP_PHASE_ISSUE(b);", "W106"),
    ("__syncthreads(); for (int i = blockIdx.x; i < 4; ++i) { CTAMAP_PHASE_LAST(a); } CTAMAP_PHASE_ISSUE(b);", "W106"),
    ("__syncthreads(); for (int i = 0; i < 4; ++i) { if (x[i]) break; CTAMAP_PHASE_LAST(a); }"
     " CTAMAP_PHASE_ISSUE(b);", "W106"),
    ("for (int i = 0; i < 4; ++i) { CTAMAP_PHASE_LAST(a); __syncthreads(); } CTAMAP_PHASE_ISSUE(b);", "E012"),
    # only a name that can be nothing else is a constant, and a goto can leave before the mark
    ("__syncthreads(); for (int i = 0; i < n; ++i) { CTAMAP_PHASE_LAST(a); } CTAMAP_PHASE_ISSUE(b);", "W106"),
    ("__syncthreads(); for (int i = 0; i < LOCAL; ++i) { CTAMAP_PHASE_LAST(a); } CTAMAP_PHASE_ISSUE(b);", "W106"),
    ("constexpr int Q = 3; __syncthreads(); for (int i = 0; i < Q; ++i) { CTAMAP_PHASE_LAST(a); }"
     " x[3] = i * Q; CTAMAP_PHASE_ISSUE(b);", None),
    *[(f"constexpr int Q = 3; {{ {other} __syncthreads(); for (int i = 0; i < Q; ++i) {{ CTAMAP_PHASE_LAST(a); }}"
       " CTAMAP_PHASE_ISSUE(b); }", "W106") for other in (
        "int Q = n;", "int c = 1, Q = n;", "int c, Q;", "const int& Q = n;", "auto [c, Q] = two(n);",
        "auto [Q, c] = two(n);",
        "int Q{n};", "int Q(n);", "unsigned\n Q = n;", "\n#define Q n\n")],
    ("__syncthreads(); for (int i = 0; i < 4; ++i) { if (x[i]) goto out; CTAMAP_PHASE_LAST(a); } out:"
     " CTAMAP_PHASE_ISSUE(b);", "W106"),
    ("__syncthreads(); while (true) { if (x[0]) goto out; CTAMAP_PHASE_LAST(a); } out: CTAMAP_PHASE_ISSUE(b);", "W106"),
    ("__syncthreads(); do { if (x[0]) goto out; CTAMAP_PHASE_LAST(a); } while (--n); out:"
     " CTAMAP_PHASE_ISSUE(b);", "W106"),
    # a name or a string that only looks like a submission leaves the error an error
    ("__syncthreads(); cp_async_done(x); CTAMAP_PHASE_ISSUE(b);", "E012"),
    ("__syncthreads(); my_cp_async16(x); CTAMAP_PHASE_ISSUE(b);", "E012"),
    ('__syncthreads(); printf("cp.async.cg.shared.global"); CTAMAP_PHASE_ISSUE(b);', "E012"),
    ("__syncthreads(); cp_async4(x); CTAMAP_PHASE_ISSUE(b);", "E012"),  # defined here, and it copies nothing
    ('__syncthreads(); asm volatile("cp.async.bulk.tensor.2d.shared.global::cluster [%0];");'
     " CTAMAP_PHASE_ISSUE(b);", "W106"),
    *[(f'__syncthreads(); asm volatile("{op} [%0];"); CTAMAP_PHASE_ISSUE(b);', code) for op, code in (
        ("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes", "W106"),
        ("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes", "W106"),
        ("cp.async.bulk.prefetch.L2.global", "E012"), ("cp.async.commit_group", "E012"))],
    ("__syncthreads(); while (true) { CTAMAP_PHASE_LAST(a); if (x[0]) break; } CTAMAP_PHASE_ISSUE(b);", None),
    ("__syncthreads();\n#if defined(X)\nCTAMAP_PHASE(a);\n#endif\nCTAMAP_PHASE_ISSUE(b);", None)])
def test_issue_mark_follows_branches_and_helpers(body, code):
    src = KERNEL.replace("__global__", """__device__ void h(float* x CTAMAP_FWD_PARAM) { __syncthreads(); CTAMAP_PHASE(a); }
__device__ void late(float* x CTAMAP_FWD_PARAM) { CTAMAP_PHASE(a); __syncthreads(); }
__device__ void early(float* x CTAMAP_FWD_PARAM) { __syncthreads(); if (x[0]) return; CTAMAP_PHASE(a); }
__device__ void plain(float* x) { x[0] = 1; }
constexpr int ROWS = 8;
__device__ void consts(float* x) { constexpr int n = 4; constexpr int LOCAL = 4; x[0] = n + LOCAL; }
__device__ void cp_async4(float* x) { x[0] = 1; }
__device__ void copy(float* x) { asm volatile("cp.async.cg.shared.global [%%0], [%%1], 16;" :: "r"(x)); }
__device__ void sync_copy(float* x) { __syncthreads(); copy(x); }
__global__""") % body
    assert [f.code for f in check_cuda(src).findings if f.code in ("E012", "W106")] == ([code] if code else [])


def test_issue_mark_in_a_device_helper_is_checked():
    src = "CTAMAP_PHASES(a);\n__device__ void h(float* x CTAMAP_FWD_PARAM) { __syncthreads(); CTAMAP_PHASE_ISSUE(a); }"
    assert [f.code for f in check_cuda(src).findings] == ["E012"]
    lam = src.replace("{ __sync", "{ auto f = [&] { return x[0]; }; __sync")
    assert lam != src and [f.code for f in check_cuda(lam).findings] == ["E012"]


def test_issue_marks_follow_the_loop_and_name_rules():
    f, = found("for (int i = 0; i < n; ++i) { CTAMAP_PHASE_ISSUE(a); }", "E006")
    assert "CTAMAP_PHASE_ISSUE(a) inside a loop" in f.msg
    assert found("CTAMAP_PHASE_ISSUE(typo);", "E005")
    src = LOOP + '''__global__ void k(int n CTAMAP_PARAM) { CTAMAP_START(); CTAMAP_LOOP_BEGIN();
    for (int i = 0; i < n; ++i) { CTAMAP_ITERATION(); CTAMAP_ITER_ISSUE(fetch); CTAMAP_ITER(add); }
    CTAMAP_LOOP_END(); CTAMAP_END(); }'''
    assert not check_cuda(src).findings
    assert "disagree" in check_cuda(src.replace("CTAMAP_ITER_ISSUE(fetch);", "")).findings[0].msg


def test_a_template_argument_is_not_the_constant_of_another_function():
    src = """CTAMAP_PHASES(a, b);
__device__ void f(float* x) { constexpr int M = 8; x[M] = 0; }
template <int M> __global__ void k(float* x CTAMAP_PARAM) { CTAMAP_START(); __syncthreads();
for (int i = 0; i < M; ++i) { CTAMAP_PHASE_LAST(a); } CTAMAP_PHASE_ISSUE(b); CTAMAP_END(); }"""
    assert [f.code for f in check_cuda(src).findings] == ["W106"]
    assert [f.code for f in check_cuda(src.replace("template <int M> ", "")).findings] == ["W106"]  # out of scope
    shared = src.replace("template <int M> ", "").replace("{ constexpr int M = 8; x[M]", "{ x[M]")
    assert not check_cuda("namespace n { constexpr int M = 8; }\n" + shared).findings

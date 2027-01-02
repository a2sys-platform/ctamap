"""Who writes: one warp per CTA unless told otherwise, and the map says which. The real header runs on the CPU."""
import subprocess

import pytest
from test_issue_marks import CXX, SHIM, host_header

from ctamap import passes, summary
from ctamap.build import build_map
from ctamap.diff import compare
from ctamap.record import Layout, Slot, parse

PHASES = ("fetch", "main")
BODY = """CTAMAP_START();
  if (threadIdx.x / 32 == 2) { CTAMAP_ROLE(loader); CTAMAP_PHASE(fetch); }
  else { CTAMAP_ROLE(compute); CTAMAP_WAITED(); CTAMAP_PHASE(main); }
  CTAMAP_END();"""


def run(tmp_path, slot, *defines):
    """One CTA of 3 warps: 0 and 1 compute, 2 loads."""
    if not CXX:
        pytest.skip("no C++ compiler")
    lay = Layout((slot,))
    (tmp_path / "k.cpp").write_text(f"""{SHIM}{host_header()}
CTAMAP_PHASES({', '.join(PHASES)}); CTAMAP_ROLES(loader, compute);
void k(int n CTAMAP_PARAM) {{ {BODY} }}
int main() {{
  static long long buf[4096]; long long reads[3];
  for (unsigned w = 0; w < 3; ++w)
    for (unsigned l = 0; l < 32; ++l) {{ threadIdx.x = 32 * w + l; blockDim.x = 96; T = 1700000000000000000ll + w; k(3, buf); reads[w] = T % 1000; }}
  for (long long x : reads) fprintf(stderr, "%lld ", x / 100);
  for (long long x : buf) printf("%lld\\n", x);
}}""")
    subprocess.run([CXX, "-std=c++17", "-w", "-DCTAMAP=1", *["-D" + d for d in defines], "-o", tmp_path / "k", tmp_path / "k.cpp"],
                   check=True, capture_output=True)
    done = subprocess.run([tmp_path / "k"], capture_output=True, text=True, check=True)
    words = [int(x) for x in done.stdout.split()]
    assert not any(words[lay.words:]), "wrote outside its slice"
    return lay, words[:lay.words], [int(x) for x in done.stderr.split()]


def slot(**kw):
    return Slot("k", phases=PHASES, roles=("loader", "compute"), **kw)


def test_the_default_is_one_writer_and_the_others_do_not_read_the_timer(tmp_path):
    lay, raw, reads = run(tmp_path, slot())
    warps = parse(raw, lay).ctas[0][0].warps
    assert [(w.warp, lay.slots[0].roles[w.role]) for w in warps] == [(0, "compute")]
    assert reads == [4, 0, 0]  # start, waited, main, end


def test_a_writer_per_role(tmp_path):
    lay, raw, reads = run(tmp_path, slot(writers=(1, 2)), "CTAMAP_WRITERS=1,2")
    warps = parse(raw, lay).ctas[0][0].warps
    assert [(w.warp, lay.slots[0].roles[w.role]) for w in warps] == [(1, "compute"), (2, "loader")]
    assert reads == [0, 4, 3]
    m = build_map(lay, raw)
    assert m["nodes"][0]["writers"] == [1, 2] and [r[0] for r in m["nodes"][0]["warps"]["0"]] == [1, 2]
    assert "warp 1 (compute), warp 2 (loader): k" in summary.summary(m)


def test_a_slot_that_names_another_writer_is_refused(tmp_path):
    _, raw, _ = run(tmp_path, slot(), "CTAMAP_WRITERS=1")
    with pytest.raises(ValueError, match="written by warp 1, the slot says warp 0"):
        parse(raw, Layout((slot(),)))


def test_a_named_writer_that_wrote_nothing_is_refused(tmp_path):
    lay, raw, _ = run(tmp_path, slot(writers=(0, 8)), "CTAMAP_WRITERS=0,8")
    with pytest.raises(ValueError, match="no record of warp 8"):
        parse(raw, lay)


@pytest.mark.parametrize("who", ["0,0", "40", "0,32"])
def test_impossible_writers_do_not_compile(tmp_path, who):
    with pytest.raises(subprocess.CalledProcessError):
        run(tmp_path, slot(), f"CTAMAP_WRITERS={who}")


def test_a_kernel_whose_only_writer_is_a_loader_is_not_shown_as_idle(tmp_path):
    lay, raw, _ = run(tmp_path, slot(writers=(2,)), "CTAMAP_WRITERS=2")
    assert "compute_warp_intervals_us" not in build_map(lay, raw)["nodes"][0]


def test_diff_and_summary_tell_writers_apart(tmp_path):
    a, b = (build_map(*run(tmp_path, slot(writers=(w,)), f"CTAMAP_WRITERS={w}")[:2]) for w in (0, 1))
    assert compare(a, b)["measurement_changes"][0]["writers"] == {"prev": [0], "cur": [1]}
    a["nodes"].append({**b["nodes"][0], "name": "k2"})
    assert summary.summarize(a)["writers"]["k"] == "warp 0 (compute); in other launches warp 1 (compute)"


def test_several_warps_stay_possible(tmp_path):
    lay, raw, _ = run(tmp_path, slot(warps=3), "CTAMAP_WARPS=3")
    assert [w.warp for w in parse(raw, lay).ctas[0][0].warps] == [0, 1, 2]
    with pytest.raises(subprocess.CalledProcessError):
        run(tmp_path, slot(), "CTAMAP_WARPS=1", "CTAMAP_WRITERS=0")


def test_ends_only_reads_no_timer_at_start_and_wait(tmp_path):
    assert run(tmp_path, slot(), "CTAMAP_ENDS_ONLY=1")[2] == [2, 0, 0]


def test_passes_and_slots_agree(monkeypatch):
    s = slot(writers=(0, 8))
    assert s.warps == 2 and Layout.from_json(Layout((s,)).to_json()).slots[0] == s
    monkeypatch.delenv(passes.ENV, raising=False)
    assert passes.macros() == {"CTAMAP": 1, "CTAMAP_WRITERS": "0"}
    assert passes.macros(writers=(0, 8)) == {"CTAMAP": 1, "CTAMAP_WRITERS": "0,8"}
    assert passes.macros(4) == {"CTAMAP": 1, "CTAMAP_WARPS": 4}
    monkeypatch.setenv(passes.ENV, "light")
    assert passes.macros(writers=(0, 8)) == {"CTAMAP": 1, "CTAMAP_LEVEL": 1, "CTAMAP_WRITERS": "0,8"}
    assert passes.slot(s).writers == (0, 8)
    for bad in ((0, 0), (-1,), (32,)):
        with pytest.raises(ValueError, match="writers"):
            slot(writers=bad)
    with pytest.raises(ValueError, match="not both"):
        passes.macros(4, (0,))

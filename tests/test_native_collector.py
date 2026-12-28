"""native/inject.cpp against a CUPTI made for the test (tests/native): which captures it calls complete."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from ctamap import native_inject, profile

HERE = Path(__file__).parent / "native"
CXX = os.environ.get("CXX", "g++")
KERNEL, WRITING = 10, 10 | 1 << 31      # a record; the record of a launch still in progress, as CUPTI 12.8 leaves it
pytestmark = pytest.mark.skipif(not shutil.which(CXX) or sys.platform == "win32", reason="needs a C++ compiler")


@pytest.fixture(scope="session")
def program(tmp_path_factory):
    out = tmp_path_factory.mktemp("native") / "collector"
    source = Path(native_inject.__file__).parent / "native/inject.cpp"
    extra = [f"-I{HERE / 'darwin'}"] if sys.platform == "darwin" else []
    p = subprocess.run([CXX, "-std=c++17", "-pthread", f'-DINJECT="{source}"', f"-I{HERE / 'fake'}", *extra,
                        str(HERE / "collector.cpp"), "-o", str(out), *([] if extra else ["-ldl"])], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    return out


def capture(program, run, final, early=(), opening=(), dropped=0):
    """(what the collector wrote on completion, launches it kept, errors `ctamap profile` reports, record size)."""
    lines = [f"dropped {dropped}"]
    for name, records in (("opening", opening), ("early", early), ("final", final)):
        lines += [f"buffer {name}", *(" ".join(map(str, r)) for r in records)]
    (run / "buffers").write_text("\n".join(lines))
    (run / "arm").touch()
    (run / "disarm").touch()
    p = subprocess.run([str(program)], env={**os.environ, "CTAMAP_RUN_DIR": str(run)}, capture_output=True, text=True, timeout=30)
    receipt, = run.glob("done-*")
    pid = receipt.name.split("-")[1]
    kept = [r[3] for r in json.loads((run / f"kernels-{pid}.json").read_text())["records"]]
    errors = profile.collection_errors(str(run), {"seen": [pid], "done": [pid], "errors": []})
    return json.loads(receipt.read_text()), kept, errors, int(p.stdout)


# launch, stream, start, end; the window is 1000 to 2000
BEFORE, INSIDE, AFTER = (KERNEL, 1, 7, 900, 950), (KERNEL, 2, 7, 1500, 1600), (KERNEL, 3, 7, 2100, 2200)


def test_a_launch_in_progress_after_the_window_is_harmless(program, tmp_path):
    receipt, kept, errors, size = capture(program, tmp_path, [BEFORE, INSIDE, AFTER, (KERNEL, 4, 7, 0, 0), (WRITING, 5, 7, 0, 0)])
    assert (kept, errors, receipt["error"]) == ([2], [], None)
    assert (receipt["untimed_outside"], receipt["untimed_possible"], receipt["unread_bytes"]) == (2, 0, size)
    assert receipt["window_cupti_ns"] == [1000, 2000]


def test_records_behind_the_stop_are_judged_too(program, tmp_path):
    _, _, errors, _ = capture(program, tmp_path, [INSIDE, AFTER, (WRITING, 5, 7, 0, 0), (KERNEL, 6, 8, 1500, 1600)])
    assert len(errors) == 1 and "may belong to the window: 1 " in errors[0]


@pytest.mark.parametrize("record", [
    (KERNEL, 1, 8, 0, 0),       # another stream: nothing says when it started
    (WRITING, 1, 8, 0, 0),
    (KERNEL, 3, 7, 0, 0),       # the same launch as the first kernel after the window (a graph): its order is not known
    (KERNEL, 2, 7, 1500, 0),    # started in the window, no end
])
def test_a_kernel_that_may_have_run_in_the_window_is_an_error(program, tmp_path, record):
    receipt, kept, errors, _ = capture(program, tmp_path, [INSIDE, AFTER, record])
    assert kept == [2] and receipt["untimed_possible"] == 1
    assert len(errors) == 1 and "may belong to the window" in errors[0]


def test_a_kernel_without_times_before_the_window_is_harmless(program, tmp_path):
    receipt, _, errors, _ = capture(program, tmp_path, [(KERNEL, 1, 7, 0, 0), (KERNEL, 2, 7, 900, 950), (KERNEL, 3, 7, 1500, 1600)])
    assert not errors and receipt["untimed_outside"] == 1


def test_order_is_known_across_buffers(program, tmp_path):
    receipt, kept, errors, _ = capture(program, tmp_path, [(KERNEL, 9, 7, 0, 0), AFTER], early=[BEFORE, INSIDE])
    assert not errors and kept == [2] and receipt["untimed_outside"] == 1


@pytest.mark.parametrize("tail", [[("bytes", 24)], [(0, 0, 0, 0, 0)], [(77, 5, 7, 0, 0)]])
def test_unreadable_bytes_stay_an_error_with_their_size(program, tmp_path, tail):
    receipt, _, errors, size = capture(program, tmp_path, [INSIDE, AFTER, *tail])
    size = 24 if tail[0][0] == "bytes" else size
    assert receipt["unread_bytes"] == size
    assert len(errors) == 1 and "activity records: CUPTI_ERROR_" in errors[0] and f"({size} bytes of records not read)" in errors[0]


@pytest.mark.parametrize("when", ["opening", "early"])
def test_a_stop_before_the_forced_flush_stays_an_error(program, tmp_path, when):
    receipt, _, errors, size = capture(program, tmp_path, [AFTER], **{when: [BEFORE, (WRITING, 5, 7, 0, 0)]})
    assert receipt["unread_bytes"] == size and "CUPTI_ERROR_INVALID_KIND" in errors[0]


def test_no_error_hides_another(program, tmp_path):
    _, _, errors, _ = capture(program, tmp_path, [INSIDE, (KERNEL, 1, 8, 0, 0), ("bytes", 24)], dropped=4096)
    assert len(errors) == 2 and "CUPTI_ERROR_INVALID_KIND" in errors[0] and "may belong to the window" in errors[0]
    assert "4096 dropped activity records" in errors[1]

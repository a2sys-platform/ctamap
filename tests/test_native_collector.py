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
CUT = ("buffer", "final")                # what follows arrives in another buffer
pytestmark = pytest.mark.skipif(not shutil.which(CXX) or sys.platform == "win32", reason="needs a C++ compiler")


@pytest.fixture(scope="session")
def program(tmp_path_factory):
    out = tmp_path_factory.mktemp("native") / "collector"
    text = (Path(native_inject.__file__).parent / "native/inject.cpp").read_text()
    look = "if (state->saved.load()) { std::free(buffer); return; }"
    assert text.count(look) == 1
    source = out.with_name("inject.cpp")        # the one change: "late" can pause between this look and what follows
    source.write_text(text.replace(look, look.replace("state->saved.load()", "fake::looked(state->saved.load())")))
    extra = [f"-I{HERE / 'darwin'}"] if sys.platform == "darwin" else []
    p = subprocess.run([CXX, "-std=c++17", "-pthread", f'-DINJECT="{source}"', f"-I{HERE / 'fake'}", *extra,
                        str(HERE / "collector.cpp"), "-o", str(out), *([] if extra else ["-ldl"])], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    return out


def start(program, run, buffers, extra=()):
    lines = [*extra]
    for name, records in buffers:
        lines += [f"buffer {name}", *(" ".join(map(str, (*r, *(0, 1)[len(r) - 5:]) if len(r) >= 5 else r)) for r in records)]
    (run / "buffers").write_text("\n".join(lines))
    (run / "arm").touch()
    (run / "disarm").touch()
    return subprocess.run([str(program)], env={**os.environ, "CTAMAP_RUN_DIR": str(run)}, capture_output=True, text=True, timeout=30)


def capture(program, run, final, early=(), opening=(), dropped=0, **more):
    """(what the collector wrote on completion, launches it kept, errors `ctamap profile` reports, record size)."""
    p = start(program, run, [("opening", opening), ("early", early), ("final", final), *more.items()], [f"dropped {dropped}"])
    receipt, = run.glob("done-*")
    pid = receipt.name.split("-")[1]
    kept = [r[3] for r in json.loads((run / f"kernels-{pid}.json").read_text())["records"]]
    errors = profile.collection_errors(str(run), {"seen": [pid], "done": [pid], "errors": []})
    return json.loads(receipt.read_text()), kept, errors, int(p.stdout)


# kind, launch, stream, start, end (, device, context: 0, 1); the window is 1000 to 2000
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
    assert len(errors) == 1 and "activity records: CUPTI_ERROR_" in errors[0] and f"{size} bytes of activity records not read" in errors[0]


def test_a_record_cut_short_is_not_read(program, tmp_path):
    receipt, _, errors, size = capture(program, tmp_path, [INSIDE, AFTER, (WRITING, 5, 7, 0, 0), ("cut", 8)])
    assert receipt["unread_bytes"] == size - 8 and f"{size - 8} bytes of activity records not read" in errors[0]


def test_a_launch_in_progress_without_a_number_is_not_read(program, tmp_path):
    receipt, _, errors, size = capture(program, tmp_path, [INSIDE, AFTER, (WRITING, 0, 7, 0, 0)])
    assert receipt["untimed_possible"] == 0 and f"{size} bytes of activity records not read" in errors[0]


def test_a_launch_in_progress_that_starts_after_the_window_is_harmless(program, tmp_path):
    receipt, _, errors, _ = capture(program, tmp_path, [INSIDE, AFTER, (WRITING, 5, 7, 2100, 0)])
    assert not errors and receipt["untimed_outside"] == 1


@pytest.mark.parametrize("starts, unfinished", [
    ([(11, 990), (10, 1005), (12, 1500), (20, 2100)], [21, 22]),
    ([(2, 1500), (11, 1990), (10, 2005), (20, 2100)], [21]),
    ([(4, 900), (11, 990), (10, 1005), (12, 1500)], [3]),
])
def test_neighbours_swapped_at_an_edge_of_the_window_are_harmless(program, tmp_path, starts, unfinished):
    records = [(KERNEL, n, 7, t, t + 5) for n, t in starts] + [(KERNEL, n, 7, 0, 0) for n in unfinished]
    receipt, kept, errors, _ = capture(program, tmp_path, records)
    assert kept == [n for n, t in starts if 1000 <= t <= 2000] and not errors
    assert receipt["untimed_outside"] == len(unfinished)


@pytest.mark.parametrize("when", ["opening", "early"])
def test_a_stop_before_the_forced_flush_stays_an_error(program, tmp_path, when):
    receipt, _, errors, size = capture(program, tmp_path, [AFTER], **{when: [BEFORE, (WRITING, 5, 7, 0, 0)]})
    assert receipt["unread_bytes"] == size and "CUPTI_ERROR_INVALID_KIND" in errors[0]


def test_no_error_hides_another(program, tmp_path):
    _, _, errors, _ = capture(program, tmp_path, [INSIDE, (KERNEL, 1, 8, 0, 0), ("bytes", 24)], dropped=4096)
    assert len(errors) == 2 and "CUPTI_ERROR_INVALID_KIND" in errors[0] and "may belong to the window" in errors[0]
    assert "4096 dropped activity records" in errors[1]


@pytest.mark.parametrize("records, kept", [
    ([(KERNEL, 5, 7, 900, 950), (KERNEL, 4, 7, 1500, 0)], []),              # its own start says it ran in the window
    ([(KERNEL, 3, 7, 2100, 2200), (KERNEL, 5, 7, 0, 0), (KERNEL, 6, 7, 1500, 1600)], [6]),      # started out of order:
    ([(KERNEL, 5, 7, 900, 950), (KERNEL, 4, 7, 0, 0), (KERNEL, 3, 7, 1500, 1600)], [3]),        # launch order proves nothing
    ([(KERNEL, 5, 7, 900, 950), (KERNEL, 6, 7, 0, 0), (KERNEL, 3, 7, 2100, 2200)], []),
    ([(KERNEL, 2, 7, 900, 950), (KERNEL, 2, 7, 0, 0)], []),                 # one graph launch across the window's begin
    ([(KERNEL, 2, 7, 900, 950), (KERNEL, 2, 7, 1000, 1100), (KERNEL, 2, 7, 0, 0)], [2]),
    ([AFTER, (WRITING, 5, 7, 1500, 0)], []),
    ([(KERNEL, 11, 7, 990, 995), (KERNEL, 10, 7, 0, 0)], []),               # overtaken by 11, and may run since the window began
])
def test_possible_loss(program, tmp_path, records, kept):
    receipt, rows, errors, _ = capture(program, tmp_path, records)
    assert (rows, receipt["untimed_possible"], len(errors)) == (kept, 1, 1) and "may belong to the window: 1 " in errors[0]


@pytest.mark.parametrize("record", [(KERNEL, 9, 8, 2100, 0), (KERNEL, 9, 8, 900, 0)])
def test_a_start_outside_the_window_is_enough(program, tmp_path, record):
    receipt, _, errors, _ = capture(program, tmp_path, [INSIDE, record])
    assert not errors and (receipt["untimed_outside"], receipt["untimed_possible"]) == (1, 0)


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("records", [
    [(KERNEL, 5, 7, 900, 950), (KERNEL, 3, 7, 800, 850), (KERNEL, 4, 7, 0, 0), (KERNEL, 6, 7, 1500, 1600)],         # the last launch before the window counts
    [(KERNEL, 6, 7, 2100, 2200), (KERNEL, 8, 7, 2300, 2400), (KERNEL, 7, 7, 0, 0)],     # the first one after it counts
])
def test_records_in_any_sequence(program, tmp_path, records, split):
    receipt, _, errors, _ = capture(program, tmp_path, [records[0], CUT, *records[1:]] if split else records)
    assert not errors and receipt["untimed_outside"] == 1


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("records", [
    [(KERNEL, 4, 7, 2100, 2200), (KERNEL, 6, 7, 1500, 1600), (KERNEL, 2, 7, 1200, 1300), (KERNEL, 5, 7, 0, 0)],
    [(KERNEL, 4, 7, 900, 950), (KERNEL, 2, 7, 1200, 1300), (KERNEL, 6, 7, 1500, 1600), (KERNEL, 3, 7, 0, 0)],
])
def test_out_of_order_is_seen_in_any_sequence(program, tmp_path, records, split):
    # the launch that breaks the order is followed by one that does not
    receipt, _, errors, _ = capture(program, tmp_path, [*records[:2], CUT, *records[2:]] if split else records)
    assert receipt["untimed_possible"] == 1 and len(errors) == 1


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("stream, device, context", [(8, 0, 1), (7, 1, 1), (7, 0, 2)])
def test_another_stream_proves_nothing(program, tmp_path, stream, device, context, split):
    other = (KERNEL, 5, stream, 0, 0, device, context)
    receipt, _, errors, _ = capture(program, tmp_path, [AFTER, CUT, other] if split else [AFTER, other])
    assert receipt["untimed_possible"] == 1 and len(errors) == 1


def test_graph_launches_across_both_ends_of_the_window_are_in_order(program, tmp_path):
    receipt, kept, errors, _ = capture(program, tmp_path, [(KERNEL, 2, 7, 900, 950), (KERNEL, 2, 7, 1000, 1100), (KERNEL, 3, 7, 1900, 1950),
                                                           (KERNEL, 3, 7, 2100, 2200), (KERNEL, 4, 7, 0, 0)])
    assert kept == [2, 3] and not errors and receipt["untimed_outside"] == 1


@pytest.mark.parametrize("records", [
    [(KERNEL, 5, 7, 900, 950), (KERNEL, 4, 7, 0, 0), (KERNEL, 6, 7, 2100, 2200)],       # nothing of the stream in the window
    [(KERNEL, 3, 7, 900, 950), (KERNEL, 3, 7, 2100, 2200), (KERNEL, 4, 7, 0, 0)],       # one graph launch longer than the window
])
def test_a_stream_without_a_start_in_the_window(program, tmp_path, records):
    receipt, kept, errors, _ = capture(program, tmp_path, records)
    assert not kept and not errors and receipt["untimed_outside"] == 1


def test_records_delivered_before_the_window_are_left_out(program, tmp_path):
    receipt, kept, errors, _ = capture(program, tmp_path, [INSIDE], opening=[BEFORE, (KERNEL, 1, 8, 0, 0)])
    assert kept == [2] and not errors and (receipt["untimed_outside"], receipt["untimed_possible"]) == (0, 0)


def test_a_buffer_still_being_read_is_waited_for(program, tmp_path):
    _, kept, errors, _ = capture(program, tmp_path, [BEFORE], slow=[INSIDE])
    assert kept == [2] and not errors


def test_a_buffer_about_to_be_read_is_waited_for(program, tmp_path):
    _, kept, errors, _ = capture(program, tmp_path, [BEFORE], late=[INSIDE])
    assert kept == [2] and not errors


def test_a_buffer_that_is_never_read_to_the_end_is_an_error(program, tmp_path):
    _, _, errors, _ = capture(program, tmp_path, [BEFORE], stuck=[INSIDE])
    assert len(errors) == 1 and "still being read" in errors[0]


@pytest.mark.parametrize("name, what", [("kernels", "kernel"), ("graphs", "graph")])
def test_a_failed_write_is_reported_next_to_other_errors(program, tmp_path, name, what):
    start(program, tmp_path, [("final", [INSIDE, (KERNEL, 1, 8, 0, 0)])], [f"blocked {name}"])
    error = json.loads(next(tmp_path.glob("done-*")).read_text())["error"]
    assert "may belong to the window" in error and f"{what} trace write failed" in error


def test_a_failed_start_says_why(program, tmp_path):
    start(program, tmp_path, [], ["noclock"])
    assert json.loads(next(tmp_path.glob("error-*")).read_text())["error"] == "begin timestamp: CUPTI_ERROR_UNKNOWN"


def test_copies_to_the_host_are_kept_by_their_launch_number(program, tmp_path):
    """A server's step ends with one. Host to device (1) is another thing; the driver call inside a runtime call is the same copy."""
    def kept(run, *extra):
        run.mkdir()
        start(program, run, [("final", [INSIDE])], extra)
        return json.loads(next(run.glob("kernels-*.json")).read_text())["copies_to_host"]
    assert kept(tmp_path / "a", "copy 5 2 2 0", "copy 5 2 1 0", "copy 6 1 2 0", "copy 9 0 1 1", "copy 10 2 2 -1") == [[5, 0], [9, 1], [10, None]]
    assert kept(tmp_path / "b") == []
    assert kept(tmp_path / "c", "nocopies", "copy 5 2 2 0") is None

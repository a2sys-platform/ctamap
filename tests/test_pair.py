"""`ctamap pair`: the join of a light and an ordered capture, and what it refuses."""

import json

import pytest
from synth import BASE, cta1, ctamap1

from ctamap import pair, passes, profile
from ctamap.cli import main
from ctamap.record import HDR_WORDS, LEGACY_WARP_MAGIC, WARP_MAGIC, WARP_WORDS, Layout, Slot

LIGHT, ORDERED = 1.01, 1.20  # how much the marks slow the stamped kernel
PHASES = ("load", "mma")


def layout_for(which, **kw):
    a = Slot("gemm", kind="gemm_kernel", grid=(2, 1, 1), warps=2, phases=PHASES, roles=("loader", "compute"))
    slots = (Slot("prep", kind="prep_kernel", grid=(4, 1, 1), stamped=False), a)
    with pytest.MonkeyPatch.context() as m:
        m.setenv(passes.ENV, which)
        return Layout(tuple(map(passes.slot, slots)), **kw)


def warp(w, start, waited, main, end, *phases):
    d = dict(
        role=w, start=start, waited=waited, end=end, phases={4 + i: t for i, t in enumerate(phases) if t is not None}
    )
    return d if main is None else {**d, "main": main}


def ordered(layout, ctas):
    """Records as ctamap.cuh writes them now: named phases are ordered %globaltimer values."""
    raw = ctamap1(layout, ctas, header=False)
    for (j, c), d in ctas.items():
        for w, x in d["warps"].items():
            b = layout.offsets[j] + c * layout.slots[j].rec_words + HDR_WORDS + w * WARP_WORDS
            raw[b] += (WARP_MAGIC - LEGACY_WARP_MAGIC) << 48
            for k, t in x["phases"].items():
                raw[b + 1 + k] = BASE + t
    return raw


def words(layout, which, marks=True):
    warps = range(layout.slots[1].warps)
    scale = {"light": LIGHT, "ordered": ORDERED}[which]
    # start, waited, main, end, load, mma: load is a quarter of the warp, mma half, the rest is the end
    t = [0, 0, None, 1000, *((250, 750) if marks and which == "ordered" else (None, None))]
    t = [None if x is None else round(x * scale) + 100 for x in t]
    return ordered(layout, {(1, c): dict(sm=c, warps={w: warp(w, *t) for w in warps}) for c in range(2)})


def write(
    run,
    number,
    which,
    *,
    steps=12,
    gemm=10_000,
    grid=(2, 1, 1),
    symbol=None,
    launches=1,
    edge="programmatic",
    prep=5_000,
    meta=None,
    raw=True,
    marks=True,
    layout=None,
    noise=0,
    graph=True,
):
    d = run / f"{number}-{which}"
    d.mkdir(parents=True)
    (d / "profile.json").write_text(json.dumps({"status": "complete", "collection_errors": []}))
    took = round(gemm * {"normal": 1, "light": LIGHT, "ordered": ORDERED}[which]) + noise
    symbol = symbol or ("_Z11gemm_kernelPf" if which == "normal" else "_Z11gemm_kernelPfPx")
    rows, t = [], 1_000_000
    for s in range(steps):
        names = [("prep_kernel", (4, 1, 1), prep)] + [(symbol, grid, took)] * launches
        for i, (name, g, ns) in enumerate(names):
            # the consumer starts 1 us before its producer ends
            start = t - 1000 * bool(i)
            t = start + ns
            rows.append(
                [
                    name,
                    start,
                    t,
                    7 + s if graph else 7 + 10 * s + i,
                    7,
                    0,
                    (5 << 32) + i + 1 if graph else 0,
                    list(g),
                    [64, 1, 1],
                ]
            )
        t += 100_000
    (d / "kernels-9.json").write_text(json.dumps({"pid": 9, "records": rows}))
    nodes = [[(5 << 32) + i + 1, 0] for i in range(launches + 1)]
    (d / "graphs-9.json").write_text(
        json.dumps(
            {"pid": 9, "graphs": [{"nodes": nodes, "edges": [[a[0], b[0], edge] for a, b in zip(nodes, nodes[1:])]}]}
        )
    )
    if raw and which != "normal":
        lay = layout or layout_for(which)
        lay.save_raw(str(d / "step.raw.json"), words(lay, which, marks), {"meta": meta or {"key": "B1"}})
    elif raw:  # as Session.save_raw in the normal pass: no records, but the input
        layout_for("normal").save_raw(str(d / "step.raw.json"), [], {"meta": meta or {"key": "B1"}})
    return d


def add_graph(d, steps, ns, edge="programmatic"):
    """A second CUDA graph with the same kernels and grids in an existing capture."""
    doc, graphs = (json.loads((d / f"{n}-9.json").read_text()) for n in ("kernels", "graphs"))
    old = [r for r in doc["records"] if r[3] == 7]
    end = max(r[2] for r in doc["records"])
    for s in range(steps):
        for r in old:
            start = r[1] + end + s * 1_000_000
            doc["records"].append([r[0], start, start + ns, 1000 + s, *r[4:6], r[6] + (1 << 32), *r[7:]])
    shift = 1 << 32
    g = graphs["graphs"][0]
    graphs["graphs"].append(
        {
            "nodes": [[n + shift, t] for n, t in g["nodes"]],
            "edges": [[a + shift, b + shift, edge] for a, b, _ in g["edges"]],
        }
    )
    (d / "kernels-9.json").write_text(json.dumps(doc))
    (d / "graphs-9.json").write_text(json.dumps(graphs))


def captures(run, rounds=1, reference=True, **per):
    """per: {"ordered": {...}} changes one capture."""
    for r in range(1, rounds + 1):
        for which in passes.PASSES if reference else passes.PASSES[1:]:
            write(run, r, which, **per.get(which, {}))
    return run


def test_times_come_from_the_light_and_shares_from_the_ordered_capture(tmp_path, capsys):
    run = captures(tmp_path, rounds=2)
    assert main(["pair", "--join", str(run)]) == 0
    text = capsys.readouterr().out
    doc = json.loads((run / "pair.json").read_text())
    (d,) = doc["devices"]
    prep, gemm = d["launches"]
    assert gemm["name"] == "gemm" and gemm["stamped"] and not prep["stamped"]
    assert gemm["time_us"] == gemm["light_us"] == 10.1 and gemm["normal_us"] == 10
    # it waits 1 us for its producer: overheads are of its own 9 us
    assert gemm["normal_own_us"] == 9
    assert gemm["light_overhead_pct"] == pytest.approx(100 / 90, abs=0.01)
    assert gemm["ordered_overhead_pct"] == pytest.approx(2000 / 90, abs=0.01)
    assert prep["ordered_overhead_pct"] == 0 == d["unstamped_change_pct"]
    for role in ("loader", "compute"):
        got = {p["phase"]: p["share_pct"] for p in gemm["phases"] if p["role"] == role}
        assert got == {"waited": 0, "load": 25, "mma": 50, "end": 25}
    # the slowed time is in neither output
    assert "12.0" not in text and "12.0" not in (run / "pair.json").read_text()
    assert "off by up to about 18 points" in text and "WARNING" not in text
    assert d["step"]["light_us"] == 14.1 and d["step"]["normal_us"] == 14


@pytest.mark.parametrize(
    "which,change,message",
    [
        ("ordered", dict(symbol="_Z5otherPfPx"), "launch 1 is _Z5otherPfPx against _Z11gemm_kernelPf"),
        ("light", dict(symbol="_Z11gemm_kernelPdPx"), "launch 1 is _Z11gemm_kernelPfPx against _Z11gemm_kernelPdPx"),
        ("ordered", dict(launches=2), "3 launches against 2"),
        ("light", dict(grid=(3, 1, 1)), r"grid \[2, 1, 1\] against \[3, 1, 1\]"),
        (
            "normal",
            dict(edge="completion"),
            "edge from launch 0 to 1 is programmatic in the ordered capture, round 1 and completion",
        ),
        ("light", dict(graph=False), "in a CUDA graph in one of them only"),
        ("light", dict(meta={"key": "B8"}), "meta.key is 'B8' in the light capture, round 1 and 'B1' in the ordered"),
        ("normal", dict(meta={"key": "B8"}), "meta.key is 'B1' in the light capture, round 1 and 'B8' in the normal"),
        ("normal", dict(symbol="_Z11gemm_kernelPfPx"), "so this is not the normal build"),
        ("light", dict(raw=False), "no \\*.raw.json"),
        ("ordered", dict(marks=False), "no named phase"),
        ("light", dict(layout=layout_for("ordered")), "2 warps per CTA. The program has to build"),
    ],
)
def test_captures_of_different_steps_are_refused(tmp_path, capsys, which, change, message):
    (tmp_path / "pair.json").write_text("{}")  # of an earlier join
    captures(tmp_path, **{which: change})
    with pytest.raises(pair.Mismatch, match=message):
        pair.join(tmp_path)
    assert main(["pair", "--join", str(tmp_path)]) == 1
    assert "not joined" in capsys.readouterr().err
    assert not (tmp_path / "pair.json").exists()


def test_a_normal_capture_with_records_is_refused(tmp_path):
    captures(tmp_path)
    lay = layout_for("ordered")
    lay.save_raw(str(tmp_path / "1-normal/step.raw.json"), words(lay, "ordered"))
    with pytest.raises(pair.Mismatch, match="this is not the normal build"):
        pair.join(tmp_path)


def test_a_light_capture_with_phase_marks_is_refused(tmp_path):
    captures(tmp_path)
    lay = Layout(tuple(layout_for("light").slots))
    raw = ordered(lay, {(1, c): dict(sm=c, warps={0: warp(0, 1, 1, None, 900, 200, 700)}) for c in range(2)})
    lay.save_raw(str(tmp_path / "1-light/step.raw.json"), raw, {"meta": {"key": "B1"}})
    with pytest.raises(pair.Mismatch, match="records the phases load, mma"):
        pair.join(tmp_path)


def test_an_incomplete_capture_is_refused(tmp_path):
    captures(tmp_path)
    (tmp_path / "1-light/profile.json").write_text(
        json.dumps({"status": "failed", "collection_errors": ["collector 9: 3 dropped activity records"]})
    )
    with pytest.raises(pair.Mismatch, match="1-light is not a complete capture: collector 9: 3 dropped"):
        pair.join(tmp_path)


def test_weak_evidence_is_said(tmp_path):
    captures(tmp_path, reference=False, ordered=dict(steps=4, prep=6_000), light=dict(meta={"x": 1}))
    with pytest.raises(pair.Mismatch, match="meta.key is None"):
        pair.join(tmp_path)
    other = captures(
        tmp_path / "b", reference=False, ordered=dict(steps=4, prep=6_000, meta={"x": 1}), light=dict(meta={"x": 1})
    )
    doc = pair.join(other)
    text = pair.render(doc)
    for part in (
        "the overhead of the light capture is unknown",
        "one round",
        "do not name their input",
        "only 4 steps",
        "launches without marks moved by 20.0 %",
        "light unknown, ordered",
    ):
        assert part in text, part
    assert "normal_us" not in doc["devices"][0]["kernels"][0]


def test_marks_that_make_another_kernel_are_said(tmp_path):
    captures(tmp_path, ordered=dict(noise=9_000, prep=5_400), reference=False)
    doc = pair.join(tmp_path)
    text = pair.render(doc)
    assert ": the ordered marks add 1" in text and "a much slower kernel. Use fewer marks" in text
    assert "prep_kernel: no marks, and its own time still moved by +0.0 % (light) and +8.0 % (ordered)" in text
    o = doc["devices"][0]["launches"][1]["ordered_overhead_pct"]
    assert o > 100 and f"off by up to about {100 * o / (100 + o):.0f} points" in text


def test_a_light_capture_that_is_not_light_enough_is_said(tmp_path):
    captures(tmp_path, light=dict(noise=900))
    assert any("take its time from the normal build" in w for w in pair.join(tmp_path)["devices"][0]["warnings"])


def test_steps_without_a_graph_and_a_layout_of_the_stamped_launch_only(tmp_path):
    def only(which):
        return Layout(layout_for(which).slots[1:])

    def raw(lay, which):
        t = [100, 100, None, 1100, *((350, 850) if which == "ordered" else (None, None))]
        return ordered(
            lay, {(0, c): dict(sm=c, warps={w: warp(w, *t) for w in range(lay.slots[0].warps)}) for c in range(2)}
        )

    captures(tmp_path, **{w: dict(graph=False) for w in passes.PASSES})
    for which in ("light", "ordered"):
        lay = only(which)
        lay.save_raw(str(tmp_path / f"1-{which}/step.raw.json"), raw(lay, which), {"meta": {"key": "B1"}})
    prep, gemm = pair.join(tmp_path)["devices"][0]["launches"]
    assert gemm["stamped"] and gemm["phases"] and not prep["stamped"]


def test_a_triton_kernel_has_times_but_no_phases(tmp_path):
    tri = Slot("prep", kind="prep_kernel", grid=(4, 1, 1), fmt="cta1")
    captures(tmp_path)
    for which in ("light", "ordered"):
        lay = Layout((tri, layout_for(which).slots[1]))
        raw = words(lay, which)
        raw[: lay.offsets[1]] = cta1(lay, {(0, c): (c, 0, 0, 0, 900) for c in range(4)})[: lay.offsets[1]]
        lay.save_raw(str(tmp_path / f"1-{which}/step.raw.json"), raw, {"meta": {"key": "B1"}})
    (d,) = pair.join(tmp_path)["devices"]
    assert [(k["label"] == k["kernel"], k["names"]) for k in d["kernels"]] == [(True, ["prep"]), (True, ["gemm"])]
    assert d["launches"][0]["stamped"] and not d["launches"][0]["phases"] and d["launches"][1]["phases"]
    assert not any("not ordered" in w for w in d["warnings"])


def test_each_gpu_is_joined_with_its_own_records(tmp_path):
    captures(tmp_path)
    for run in tmp_path.iterdir():
        doc = json.loads((run / "kernels-9.json").read_text())
        doc["records"] += [[*r[:5], 1, *r[6:]] for r in doc["records"]]
        (run / "kernels-9.json").write_text(json.dumps(doc))
    with pytest.raises(pair.Mismatch, match="does not say its GPU"):
        pair.join(tmp_path)
    for run in tmp_path.glob("*-[lo]*"):
        raw = json.loads((run / "step.raw.json").read_text())
        for gpu in (0, 1):
            raw["meta"]["device"] = gpu
            (run / f"{gpu}.raw.json").write_text(json.dumps(raw))
        (run / "step.raw.json").unlink()
    devices = pair.join(tmp_path)["devices"]
    assert [(d["device"], d["launches"][1]["light_us"]) for d in devices] == [(0, 10.1), (1, 10.1)]


def test_two_launches_need_two_slots(tmp_path):
    lay = {w: Layout(layout_for(w).slots) for w in ("light", "ordered")}
    captures(tmp_path, reference=False, **{w: dict(launches=2, layout=lay[w]) for w in lay})
    with pytest.raises(pair.Mismatch, match="launches _Z11gemm_kernelPfPx 2 times, the layout has 1"):
        pair.join(tmp_path)


@pytest.mark.parametrize(
    "a,b,same",
    [
        ("gemm", "gemm", True),
        ("_Z3foov", "_Z3fooPx", True),
        ("_Z3fooPx", "_Z3fooPxS_", True),
        ("_Z3fooPfPx", "_Z3fooPfPxS0_", True),
        ("_Z3fooPf", "_Z3fooPfi", False),
        ("foo", "fooPx", False),
        ("_Z3fooPf", "_Z3fooPfPxi", False),
    ],
)
def test_symbols_differ_by_the_stamp_pointer_only(a, b, same):
    assert pair.same_symbol(a, b) is pair.same_symbol(b, a) is same


def test_the_command_runs_every_capture_in_turn(tmp_path, monkeypatch, capsys):
    seen = []

    def fake(cmd, out, build, env, **kw):
        folder = tmp_path / "run" / out.rsplit("/", 1)[1]
        number, which = folder.name.split("-")
        assert env == {passes.ENV: which} and not build and kw["wait"] and kw["window_ms"] == 50
        seen.append(folder.name)
        write(folder.parent, number, which)
        return 0

    monkeypatch.setattr(profile, "run_profile", fake)
    assert main(["pair", "-o", str(tmp_path / "run"), "--wait", "--window-ms", "50", "--", "prog"]) == 0
    assert seen == ["1-normal", "1-light", "1-ordered", "2-ordered", "2-light", "2-normal"]
    assert main(["pair", "-o", str(tmp_path / "run"), "--", "prog"]) == 2  # not empty
    monkeypatch.setattr(profile, "run_profile", lambda *a, **k: 3)
    assert main(["pair", "-o", str(tmp_path / "other"), "--", "prog"]) == 3
    assert "the normal capture of round 1 failed" in capsys.readouterr().err


def test_the_command_gets_the_pass_in_its_environment(tmp_path):
    import sys

    code = (
        "import os, pathlib as p; "
        "p.Path(os.environ['CTAMAP_RUN_DIR'], 'x.raw.json').write_text(os.environ['CTAMAP_PASS'])"
    )
    assert (
        profile.run_profile(
            [sys.executable, "-c", code],
            str(tmp_path / "r"),
            manual=True,
            wait=True,
            build=False,
            collector="stamps",
            env={passes.ENV: "light"},
        )
        == 0
    )
    assert (tmp_path / "r/x.raw.json").read_text() == "light"


def test_builds_and_slots_follow_the_pass(monkeypatch):
    from ctamap import nvrtc

    built = []
    monkeypatch.setattr(nvrtc, "compile_cubin", lambda src, d, *a: (built.append(d), (b"", ""))[1])
    slot = Slot("k", grid=(2,), warps=8, phases=PHASES)
    args = dict(stamped=True, warps=8, defines=["N=3", "CTAMAP_LEVEL=2"], load=False)
    assert passes.current() is None and passes.slot(slot) is slot
    k = nvrtc.Kernel.build("", "k", **args)
    assert built.pop() == ["N=3", "CTAMAP_LEVEL=2", "CTAMAP=1", "CTAMAP_WARPS=8"] and k.stamped and not k.drop_stamp
    monkeypatch.setenv(passes.ENV, "ordered")
    nvrtc.Kernel.build("", "k", **args)
    assert built.pop() == ["N=3", "CTAMAP_LEVEL=2", "CTAMAP=1", "CTAMAP_WARPS=8"]
    monkeypatch.setenv(passes.ENV, "light")
    k = nvrtc.Kernel.build("", "k", **args)
    assert built.pop() == ["N=3", "CTAMAP=1", "CTAMAP_LEVEL=1", "CTAMAP_WARPS=1", "CTAMAP_GUARD=1"] and k.stamped
    assert passes.slot(slot).warps == 1
    monkeypatch.setenv(passes.ENV, "normal")
    k = nvrtc.Kernel.build("", "k", **args)
    assert built.pop() == ["N=3"] and not k.stamped and k.drop_stamp
    assert not passes.slot(slot).stamped
    monkeypatch.setenv(passes.ENV, "fast")
    with pytest.raises(ValueError, match="one of normal, light, ordered"):
        passes.current()


def test_rounds_with_another_input_are_refused(tmp_path):
    captures(tmp_path)
    for which in passes.PASSES:  # round 2 agrees with itself
        write(tmp_path, 2, which, gemm=40_000, meta={"key": "B8"})
    with pytest.raises(pair.Mismatch, match="'B1' in the light capture, round 1 and 'B8' in the light .*round 2"):
        pair.join(tmp_path)


def test_two_graphs_with_the_same_kernels_are_refused(tmp_path):
    captures(tmp_path)
    add_graph(tmp_path / "1-light", 20, 30_000)
    with pytest.raises(pair.Mismatch, match=r"light capture, round 1 has 2 CUDA graphs .*\(12, 20 steps\)"):
        pair.join(tmp_path)
    for which in ("normal", "ordered"):  # an edge that differs in the second graph only
        add_graph(tmp_path / f"1-{which}", 20, 30_000, edge="completion" if which == "ordered" else "programmatic")
    with pytest.raises(pair.Mismatch, match="2 CUDA graphs with the same kernels"):
        pair.join(tmp_path)


def test_two_processes_with_the_same_step_are_refused(tmp_path):
    captures(tmp_path, **{w: dict(graph=False) for w in passes.PASSES})
    doc = json.loads((tmp_path / "1-light/kernels-9.json").read_text())
    (tmp_path / "1-light/kernels-10.json").write_text(json.dumps({**doc, "pid": 10}))
    with pytest.raises(pair.Mismatch, match="2 processes with the same kernels"):
        pair.join(tmp_path)


@pytest.mark.parametrize("report", [None, "", "{}", "[]", '{"status": "running"}', '{"status": "failed"}'])
def test_only_a_complete_capture_counts(tmp_path, report):
    captures(tmp_path)
    p = tmp_path / "1-light/profile.json"
    p.unlink() if report is None else p.write_text(report)
    with pytest.raises(pair.Mismatch, match="1-light is not a complete capture"):
        pair.join(tmp_path)


def test_a_normal_capture_that_shows_nothing_is_said(tmp_path):
    captures(tmp_path, normal=dict(raw=False))
    doc = pair.join(tmp_path)
    (w,) = doc["devices"][0]["warnings"]
    assert "does not name its input" in w and len(doc["warnings"]) == 1  # only "one round"
    plain = {w: dict(symbol="gemm_kernel") for w in passes.PASSES}  # extern "C": the name does not show the marks
    plain["normal"]["raw"] = False
    (tmp_path / "c").mkdir()
    found = pair.join(captures(tmp_path / "c", **plain))["devices"][0]["warnings"]
    assert any("nothing shows that it was built without marks" in w for w in found) and len(found) == 2
    plain["normal"]["raw"] = True  # Session and Kernel follow the pass together
    (tmp_path / "d").mkdir()
    assert not pair.join(captures(tmp_path / "d", **plain))["devices"][0]["warnings"]


@pytest.mark.parametrize("which", ["light", "ordered"])
def test_lost_ctas_are_said_for_both_captures(tmp_path, which):
    captures(tmp_path)
    lay = layout_for(which)
    raw = words(lay, which)
    b = lay.offsets[1] + lay.slots[1].rec_words
    raw[b : b + lay.slots[1].rec_words] = [0] * lay.slots[1].rec_words
    lay.save_raw(str(tmp_path / f"1-{which}/step.raw.json"), raw, {"meta": {"key": "B1"}})
    warnings = pair.join(tmp_path)["devices"][0]["warnings"]
    assert warnings == [f"{which} capture, round 1: gemm: 1 of 2 CTAs wrote no record"]


def test_a_slot_placed_by_position_is_said(tmp_path):
    captures(tmp_path)
    for which in passes.PASSES:
        p = tmp_path / f"1-{which}/step.raw.json"
        raw = json.loads(p.read_text())
        raw["layout"]["slots"][1].update(name="mine", kind="custom")
        p.write_text(json.dumps(raw))
    (w,) = pair.join(tmp_path)["devices"][0]["warnings"]
    assert "no kernel name fits slot mine. It was placed by its position" in w


@pytest.mark.parametrize("change", [dict(layout=[]), dict(layout={"slots": [1]}), dict(layout=None), dict(meta=[1])])
def test_a_raw_file_of_another_shape_is_refused(tmp_path, capsys, change):
    captures(tmp_path)
    (tmp_path / "pair.json").write_text("{}")
    p = tmp_path / "1-light/step.raw.json"
    p.write_text(json.dumps({**json.loads(p.read_text()), **change}))
    assert main(["pair", "--join", str(tmp_path)]) == 1
    assert "1-light/step.raw.json" in capsys.readouterr().err and not (tmp_path / "pair.json").exists()


def test_no_failure_leaves_an_earlier_result(tmp_path, monkeypatch):
    (tmp_path / "pair.json").write_text("{}")
    monkeypatch.setattr(pair, "join", lambda *a: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        pair.finish(tmp_path, 20, False, 5)
    assert not (tmp_path / "pair.json").exists()


def test_the_session_saves_its_input_in_the_normal_pass(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from ctamap.session import Session

    monkeypatch.setenv(passes.ENV, "normal")
    s = Session([Slot("k", grid=(2,), phases=PHASES)], device="cpu")
    s.save_raw(str(tmp_path / "x.raw.json"), extra={"meta": {"key": "B1"}})
    doc = json.loads((tmp_path / "x.raw.json").read_text())
    assert doc["meta"] == {"key": "B1"} and doc["words"] == [] and not doc["layout"]["slots"][0]["stamped"]

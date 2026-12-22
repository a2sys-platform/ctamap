"""The CLI an agent drives, end to end on files (no GPU): build from raw words, summary, view, export, diff, store,
propose, validate, import-legacy, check-kernel."""
import gzip
import json
import os

import synth
from common import small_map

from ctamap import mapjson
from ctamap.cli import main
from ctamap.record import Layout, Slot

FX = os.path.join(os.path.dirname(__file__), "data", "legacy_map_anon.json.gz")


def test_build_summary_view_export(tmp_path, capsys):
    lay = Layout((Slot("a", grid=(2,), warps=1, phases=("x",)), Slot("u", stamped=False)))
    W = lambda s, w, e: dict(start=s, waited=w, end=e)  # noqa: E731
    raw = synth.ctamap1(lay, {(0, 0): dict(sm=0, warps={0: W(1000, 1100, 5000)}),
                              (0, 1): dict(sm=1, warps={0: W(1000, 1200, 4000)})})
    rp = tmp_path / "raw.json"
    rp.write_text(json.dumps({"schema": "ctamap.raw/1", "layout": lay.to_json(), "words": raw,
                              "cupti": {"a": [10_000, 14_000], "u": [14_500, 16_000]}}))
    mp = str(tmp_path / "m.json.gz")
    ep = tmp_path / "edges.json"
    ep.write_text(json.dumps([["a", "u"]]))
    assert main(["build", "--raw", str(rp), "--edges", str(ep), "--meta", "key=t", "-o", mp]) == 0
    m = mapjson.load(mp)
    assert m["meta"]["key"] == "t" and m["nodes"][1]["source"] == "cupti" and m["span_us"] == 6.0
    assert main(["validate", mp]) == 0
    assert main(["summary", mp]) == 0 and "path_us: 6.0" in capsys.readouterr().out
    assert main(["summary", mp, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["schema"] == "ctamap.summary/1"
    assert main(["view", mp, "-o", str(tmp_path / "v.html"), "--window", "0:3"]) == 0
    assert main(["export", mp, "--perfetto", str(tmp_path / "t.json"), "--png", str(tmp_path / "p.png"),
                 "--renderer", "matplotlib"]) == 0
    assert os.path.getsize(tmp_path / "p.png") > 1000


def test_diff_store_propose(tmp_path, capsys):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    m2 = small_map()
    m2["path"][0]["end"] = 250.0
    mapjson.save(small_map(), str(a))
    mapjson.save(m2, str(b))
    assert main(["diff", str(a), str(b), "--json", str(tmp_path / "d.json")]) == 0
    assert json.load(open(tmp_path / "d.json"))["schema"] == "ctamap.diff/1"
    root = str(tmp_path / "maps")
    assert main(["store", str(a), "--root", root, "--version", "v1", "--key", "k"]) == 0
    assert main(["propose", "--root", root, "--key", "k", "--segment", "work l0.gemm", "--target", "260",
                 "--by", "me"]) == 0
    assert main(["store", str(b), "--root", root, "--version", "v2", "--key", "k"]) == 0
    capsys.readouterr()
    assert main(["diff", "--root", root, "--key", "k"]) == 0
    out = capsys.readouterr().out
    assert "k: v1 -> v2" in out and "work l0.gemm: 300.0 -> 240.0 µs, target 260.0 µs (reached)" in out


def test_import_legacy_and_rewalk(tmp_path, capsys):
    with gzip.open(FX, "rt") as f:
        fx = json.load(f)
    lm, ep = tmp_path / "legacy.json", tmp_path / "edges.json"
    lm.write_text(json.dumps(fx["map"]))
    ep.write_text(json.dumps({"edges": fx["edges"]}))
    out = str(tmp_path / "m.json.gz")
    assert main(["import-legacy", str(lm), "--edges", str(ep), "-o", out]) == 0
    rw = str(tmp_path / "rw.json.gz")
    assert main(["build", "--rewalk", out, "-o", rw]) == 0
    assert mapjson.load(rw)["path"] == mapjson.load(out)["path"]


def test_check_kernel_cli(tmp_path, capsys):
    ex = os.path.join(os.path.dirname(__file__), "..", "examples", "01_producer_consumer", "kernels.cu")
    assert main(["check-kernel", ex]) == 0
    capsys.readouterr()
    bad = tmp_path / "bad.cu"
    bad.write_text('#include <ctamap/ctamap.cuh>\n__global__ void k(int* x CTAMAP_PARAM) { CTAMAP_START(); '
                   'if (x[0]) return; CTAMAP_END(); }\n')
    assert main(["check-kernel", str(bad), "--json"]) == 1
    rep = json.loads(capsys.readouterr().out)[0]
    assert rep["schema"] == "ctamap.check/1" and not rep["ok"]
    assert {f["code"] for f in rep["findings"]} == {"E003"}

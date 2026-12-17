"""Equivalence with the tools ctamap was extracted from, on a real stored map (anonymized: 703 launches of one GPU's
decode step, stored by the original tools, with the edges of that engine's graph IR and the original tools' outputs
on it).

- re-walking the stored CTA rows with the stored edges gives the stored path, segment for segment (same walk);
- the per-segment split, the no-compute bands and the opaque hints equal the original tools' outputs;
- with a chain instead of the real edges (no graph IR) the walk is different where the step has parallel branches:
  edges matter, which is why the API asks for them.
"""
import gzip
import json
import os

import pytest

from ctamap import diff, info, mapjson
from ctamap.adapters.legacy import from_legacy_map
from ctamap.graph import Graph
from ctamap.walk import ctas_from_map, walk

FX = os.path.join(os.path.dirname(__file__), "data", "legacy_map_anon.json.gz")


@pytest.fixture(scope="module")
def fx():
    with gzip.open(FX, "rt") as f:
        return json.load(f)


def test_rewalk_reproduces_the_stored_path(fx):
    m = from_legacy_map(fx["map"], fx["edges"])
    names = [n["name"] for n in m["nodes"]]
    p = walk(Graph.from_json(names, m["edges"]), ctas_from_map(m))
    got = [(s.kind, names[s.node], s.cta, round(s.start / 1000, 3), round(s.end / 1000, 3)) for s in p.segments]
    want = [(s["kind"], s["node"], s["cta"], s["start"], s["end"]) for s in m["path"]]
    assert got == want and len(got) == 1377
    assert round(p.span / 1000, 3) == fx["expected_legacy"]["span_us"]
    re = mapjson.path_from_rows(m, p)
    for k, v in fx["expected_legacy"]["totals_us"].items():
        assert re["totals_us"][k] == pytest.approx(v, abs=2e-3)


def test_segments_gaps_opaque_match_the_original_tools(fx):
    m = from_legacy_map(fx["map"], fx["edges"])
    exp = fx["expected_legacy"]
    seg = diff.segments(m)
    assert seg.keys() == exp["segments"].keys()
    assert all(seg[k] == pytest.approx(v, abs=1e-6) for k, v in exp["segments"].items())
    g = info.compute_gaps(m)
    assert g == exp["gaps"]
    o = info.opaque(m)
    assert [(h["kernel"], h["opaque_us"]) for h in o["hints"]] == [tuple(x) for x in exp["opaque_hints"]]
    assert o["opaque_us_total"] == exp["opaque_total_us"]
    assert mapjson.validate(m) == []


def test_chain_without_edges_differs_on_branches(fx):
    m = from_legacy_map(fx["map"])
    names = [n["name"] for n in m["nodes"]]
    p = walk(Graph.chain(names), ctas_from_map(m))
    assert round(p.span / 1000, 3) == fx["expected_legacy"]["span_us"]  # the span is the same either way
    assert len(p.segments) != len(m["path"])  # the split is not: this step has parallel branches

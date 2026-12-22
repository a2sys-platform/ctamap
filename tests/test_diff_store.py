"""Per-segment diff, the map store, proposals (µSmith App. H: a map per version, proposals name a segment)."""
from common import small_map

from ctamap import diff, store


def test_segments_and_compare():
    a = small_map()
    b = small_map()
    b["path"][0]["end"] = 250.0
    b["span_us"] = 940.0
    s = diff.segments(a)
    assert s["work l0.gemm"] == 300.0 and s["handoff l0.gemm -> l0.attn"] == 10.0
    assert s["producer-working l0.gemm -> l0.attn"] == 10.0
    d = diff.compare(a, b)
    assert d["span_us"]["delta"] == -60.0 and d["segments"][0]["segment"] == "work l0.gemm"
    assert "unstamped" in diff.render_text(d)
    assert diff.segment_value(a, "kind attn handoff") == 10.0 and diff.segment_value(a, "span") == 1000.0
    assert diff.segment_value(a, "total work") == 890.0 and diff.segment_value(a, "work nope") is None


def test_store_previous_and_proposals(tmp_path):
    root = str(tmp_path)
    store.store(root, "v1", "decode_B1", small_map(), "<html>")
    e = store.propose(root, "decode_B1", "work l0.gemm", 200.0, "agent-1", note="split K")
    assert e["base_us"] == 300.0 and e["base_version"] == "v1"
    m2 = small_map()
    m2["path"][0]["end"] = 190.0
    store.store(root, "v2", "decode_B1", m2)
    cur = store.latest(root, "decode_B1")
    prev = store.previous(root, "decode_B1", cur["version"])
    # the map's meta is kept, in the index line and in the stored map (with key / version added)
    assert cur["meta"]["key"] == "decode_B1" and cur["meta"]["version"] == "v2"
    stored = store.load(root, cur)
    assert stored["meta"] == {"key": "decode_B1", "version": "v2"} and small_map()["meta"] == {"key": "t"}
    e3 = store.store(root, "v3", "decode_B1", {**small_map(), "meta": {"gpu": "H100", "rank": 0}}, meta={"by": "x"})
    assert e3["meta"] == {"gpu": "H100", "rank": 0, "key": "decode_B1", "version": "v3", "by": "x"}
    assert (prev["version"], cur["version"]) == ("v1", "v2")
    props = [p for p in store.proposals(root, "decode_B1") if p["base_version"] == "v1"]
    chk = diff.check_proposals(props, store.load(root, prev), store.load(root, cur))
    assert chk[0]["cur_us"] == 180.0 and chk[0]["reached"] is True
    with open(tmp_path / "proposals.jsonl", "a") as f:
        f.write("{torn\n")
    assert len(store.proposals(root)) == 1


def test_diff_distinguishes_measurement_changes_from_timing():
    a, b = small_map(), small_map()
    for m, source in [(a, "lower_bound"), (b, "device_counter")]:
        m["nodes"][0]["phase_flow"] = {
            "counts": [dict(phase="tiles", source=source, warps_by_count={"4": 32})]}
    b["nodes"][0]["phase_flow"]["declared_dependencies"] = [
        dict(producer="copy", consumer="wait", observed=10)]
    d = diff.compare(a, b)
    assert d["span_us"]["delta"] == 0
    assert d["measurement_changes"][0]["changed"] == ["dependencies", "dependency_coverage", "counts"]
    assert "changed measurement fields" in diff.render_text(d)
    assert not diff.compare(a, b, kernel="^no_match$")["measurement_changes"]


def test_diff_detects_reassigned_iterations_without_treating_missing_as_zero():
    a, b = small_map(), small_map()
    a["nodes"][0]["warp_iterations"] = {"0": {"0": 3, "1": 5}, "1": {"0": 0}}
    b["nodes"][0]["warp_iterations"] = {"0": {"0": 5, "1": 3}, "2": {"0": 0}}
    d = diff.compare(a, b)
    row, = d["measurement_changes"]
    it = row["warp_iterations"]
    assert it["changed"] == it["matched"] == 2
    assert it["added_records"] == it["removed_records"] == 1
    assert it["examples"][-1] == {"cta": 1, "warp": 0, "prev": 0, "cur": None}
    assert "2/2 matched CTA/warp IDs" in diff.render_text(d)


def test_diff_reports_overlap_scope_changes_but_ignores_timing_and_order():
    a, b = small_map(), small_map()
    for m, duration in [(a, 2), (b, 4)]:
        m["nodes"][0]["phase_flow"] = dict(
            population="all recorded warps",
            declared_dependencies=[dict(producer="issue", consumer="ready", observed=2, reversed=0)],
            windows=[dict(issue="issue", movable=True, observed=2, median_us={"wait": duration})],
            parallel=[dict(intervals=[[role, "start", "end"], ["reader", "start", "end"]],
                           observed_ctas=2, partial_ctas=0, median_overlap_us=duration)
                      for role in ("writer", "loader")])
    f = b["nodes"][0]["phase_flow"]
    f["parallel"].reverse()
    assert not diff.compare(a, b)["measurement_changes"]
    f["population"] = "retained map warps only: 1/792 map CTAs"
    f["parallel"][0]["partial_ctas"] = 1
    f["windows"][0]["movable"] = False
    f["declared_dependencies"][0]["reversed"] = 1
    d = diff.compare(a, b)
    row, = d["measurement_changes"]
    assert set(row["changed"]) == {"population", "dependency_coverage", "parallel", "windows"}
    assert "1/792 map CTAs" in diff.render_text(d)


def test_warp_diff_uses_map_identity_and_displays_cross_rank_path_scope():
    a, b = small_map(), small_map()
    for m, rank in [(a, 0), (b, 1)]:
        m["meta"]["rank"] = rank
        m["capture_axis"] = {"device": 0}
        m["nodes"][0]["warp_iterations"] = {"0": {"0": rank + 1}}
    d = diff.compare(a, b)
    assert not d["measurement_changes"]
    assert "rank 0 → GPU 0 · rank 1" in diff.render_text(d)
    b["meta"]["rank"] = "0"
    b["capture_axis"]["device"] = 1
    assert not diff.compare(a, b)["measurement_changes"]
    b["nodes"][0].update(device=0, rank=0)
    row, = diff.compare(a, b)["measurement_changes"]
    assert row["rank"] == row["device"] == 0
    assert row["warp_iterations"]["changed"] == 1
    del a["meta"]["rank"]
    assert not diff.compare(a, b)["measurement_changes"]


def test_diff_exposes_changed_workload_before_path_time():
    a, b = small_map(), small_map()
    a["meta"].update(version="a", shape=[16, 32], context=153600)
    b["meta"].update(version="b", shape=[16, 32], context=4096, batch=1)
    d = diff.compare(a, b)
    assert set(d["changed_conditions"]) == {"context", "batch"}
    first = diff.render_text(d).splitlines()[0]
    assert "context 153600 → 4096" in first and "batch unspecified → 1" in first

import json
from ctamap.capture_view import capture_model, render_capture
from ctamap.cli import main


def test_capture_preserves_parallel_streams_and_absolute_offsets(tmp_path):
    for pid, gpu, start in [(11, 0, 1000), (22, 1, 1500)]:
        rows = [["kernel</script>", start, start + 2000, 7, 3, gpu, 1, [2, 1, 1], [32, 1, 1]],
                ["other", start + 200, start + 500, 8, 9, gpu, 2, [1, 1, 1], [32, 1, 1]]]
        (tmp_path / f"kernels-{pid}.json").write_text(json.dumps({"pid": pid, "records": rows}))
    (tmp_path / "profile.json").write_text('{"status":"failed","collection_errors":["partial capture"]}')
    model = capture_model(tmp_path)
    assert model["gpus"] == 2 and len(model["lanes"]) == 4
    assert model["lanes"][2]["rows"][0][0] == .5
    assert model["lanes"][0]["rows"][0][1] > model["lanes"][1]["rows"][0][0]
    assert model["status"] == "failed" and model["errors"] == ["partial capture"]
    page = render_capture(tmp_path)
    assert "kernel</script>" not in page and "kernel\\u003c/script\\u003e" in page
    assert "No step map was built" in page and "<iframe" in page
    assert main(["view", str(tmp_path)]) == 0
    assert (tmp_path / "index.html").is_file()

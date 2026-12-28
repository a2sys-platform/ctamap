"""Which CUPTI the collectors link: it has to be the one the profiled process loads."""
import json
import sys
import types
from importlib import util
from types import SimpleNamespace

import pytest

from ctamap import counters, native_inject, profile


def cupti(root, lib="lib", api=26, so="libcupti.so.12"):
    (root / "include").mkdir(parents=True)
    (root / "include/cupti_pmsampling.h").touch()
    (root / "include/cupti_version.h").write_text(f"#define CUPTI_API_VERSION {api}\n")
    (root / lib).mkdir()
    (root / lib / so).touch()
    return root


@pytest.fixture
def machine(tmp_path, monkeypatch):
    """A CUDA toolkit with CUPTI; wheels are added by each test."""
    monkeypatch.delenv("CUPTI_HOME", raising=False)
    monkeypatch.setenv("CUDA_HOME", str(tmp_path / "cuda"))
    cupti(tmp_path / "cuda/extras/CUPTI", "lib64")
    monkeypatch.setattr(counters, "_cupti_wheels", lambda: [])
    return tmp_path


def test_wheel_wins_over_toolkit(machine, monkeypatch):
    wheel = cupti(machine / "wheel")
    monkeypatch.setattr(counters, "_cupti_wheels", lambda: [str(wheel)])
    assert counters.cupti_dirs() == (str(wheel / "include"), str(wheel / "lib"))


def test_cupti_home_wins_over_wheel(machine, monkeypatch):
    chosen = cupti(machine / "chosen")
    monkeypatch.setattr(counters, "_cupti_wheels", lambda: [str(cupti(machine / "wheel"))])
    monkeypatch.setenv("CUPTI_HOME", str(chosen))
    assert counters.cupti_dirs()[0] == str(chosen / "include")


def test_toolkit_without_a_usable_wheel(machine, monkeypatch):
    old = machine / "old"                       # a wheel older than 12.6 has no PM sampling header
    (old / "include").mkdir(parents=True)
    (old / "lib").mkdir()
    monkeypatch.setattr(counters, "_cupti_wheels", lambda: [str(old)])
    assert counters.cupti_dirs()[1] == str(machine / "cuda/extras/CUPTI/lib64")


def test_native_skips_a_wheel_it_cannot_read(machine, monkeypatch):
    wheel = cupti(machine / "wheel", api=24)    # CUPTI 12.6: usable for counters, unknown record layout for native
    monkeypatch.setattr(counters, "_cupti_wheels", lambda: [str(wheel)])
    assert counters.cupti_dirs()[0] == str(wheel / "include")
    assert counters.cupti_dirs(native_inject.APIS)[1] == str(machine / "cuda/extras/CUPTI/lib64")


def test_an_explicit_cupti_home_is_never_skipped(machine, monkeypatch):
    chosen = cupti(machine / "chosen", api=24)
    monkeypatch.setenv("CUPTI_HOME", str(chosen))
    assert counters.cupti_dirs(native_inject.APIS)[0] == str(chosen / "include")


def test_native_versions_match_the_collector_source():
    source = (native_inject.Path(native_inject.__file__).parent / "native/inject.cpp").read_text()
    assert all(f"CUPTI_API_VERSION == {api}" in source for api in native_inject.APIS)


@pytest.mark.parametrize("version, first", [("cuda: Optional[str] = '12.8'", "cuda_cupti"), ("cuda = '13.0'", "cu13"),
                                            ("cuda = None", "cuda_cupti")])
def test_with_two_wheels_torch_decides(tmp_path, monkeypatch, version, first):
    parent = types.ModuleType("nvidia")
    monkeypatch.setitem(sys.modules, "nvidia", parent)
    for name, so in (("cuda_cupti", "libcupti.so.12"), ("cu13", "libcupti.so.13")):
        m = types.ModuleType(f"nvidia.{name}")
        m.__path__ = [str(cupti(tmp_path / name, so=so))]
        monkeypatch.setattr(parent, name, m, raising=False)
        monkeypatch.setitem(sys.modules, f"nvidia.{name}", m)
    (tmp_path / "torch").mkdir()
    (tmp_path / "torch/version.py").write_text(f"__version__ = '2.9.1'\n{version}\n")
    monkeypatch.setattr(util, "find_spec", lambda name: SimpleNamespace(submodule_search_locations=[str(tmp_path / name)]))
    roots = counters._cupti_wheels()
    assert roots[0] == str(tmp_path / first) and len(roots) == 2


def test_the_report_says_why_a_collector_failed(tmp_path):
    (tmp_path / "error-7").write_text(json.dumps({"error": "two CUPTI libraries in one process: a, b"}))
    (tmp_path / "error-8").write_text("cut o")
    errors = profile.collection_errors(str(tmp_path), {"seen": ["7", "8"], "done": [], "errors": ["7", "8"]})
    assert errors == ["collector 7 failed: two CUPTI libraries in one process: a, b", "collector 8 failed (error-8)"]

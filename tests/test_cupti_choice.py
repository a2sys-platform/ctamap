"""Which CUPTI the collectors link: it has to be the one the profiled process loads."""
from importlib import metadata

import pytest

from ctamap import counters


def cupti(root, lib="lib"):
    (root / "include").mkdir(parents=True)
    (root / "include/cupti_pmsampling.h").touch()
    (root / lib).mkdir()
    (root / lib / "libcupti.so.12").touch()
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


@pytest.mark.parametrize("needs, first", [("nvidia-cuda-cupti==12.8.90; platform_system == 'Linux'", "cuda_cupti"),
                                          ("nvidia-cuda-cupti-cu13==13.0.85", "cu13")])
def test_with_two_wheels_the_one_torch_needs_comes_first(tmp_path, monkeypatch, needs, first):
    import sys
    import types
    parent = types.ModuleType("nvidia")
    monkeypatch.setitem(sys.modules, "nvidia", parent)
    for name in ("cuda_cupti", "cu13"):
        m = types.ModuleType(f"nvidia.{name}")
        m.__path__ = [str(tmp_path / name)]
        monkeypatch.setattr(parent, name, m, raising=False)
        monkeypatch.setitem(sys.modules, f"nvidia.{name}", m)
    monkeypatch.setattr(metadata, "requires", lambda name: ["numpy", needs])
    roots = counters._cupti_wheels()
    assert roots[0] == str(tmp_path / first) and len(roots) == 2

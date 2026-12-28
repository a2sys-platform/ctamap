"""Build the package-owned CUDA injection collector; no engine source is involved."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys

from .counters import cupti_dirs, _libcupti


APIS = (26, 130000, 130001)  # the record layouts native/inject.cpp knows: CUPTI 12.8 and 13.0


def build(out_dir=None):
    if not sys.platform.startswith("linux"):
        raise RuntimeError("native CUDA injection requires Linux")
    inc, lib = cupti_dirs(APIS)
    cuda_home = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))
    source = Path(__file__).parent / "native/inject.cpp"
    version = Path(inc, "cupti_version.h").read_bytes()
    digest = hashlib.sha256(source.read_bytes() + version + str(cuda_home).encode() + lib.encode()).hexdigest()[:16]
    cache = Path(out_dir or os.environ.get("CTAMAP_NATIVE_CACHE", Path.home() / ".cache/ctamap"))
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / f"libctamap_inject_{digest}.so"
    if target.exists():
        return str(target.resolve())
    tmp = target.with_suffix(f".tmp{os.getpid()}.so")
    cmd = [os.environ.get("CXX", "g++"), "-O2", "-std=c++17", "-shared", "-fPIC", "-pthread",
           f"-I{inc}", f"-I{cuda_home / 'include'}", str(source), "-o", str(tmp),
           f"-L{lib}", f"-l:{_libcupti(lib)}", f"-Wl,-rpath,{lib}", "-ldl"]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if p.returncode:
            raise RuntimeError(f"native collector build failed: {p.stderr[-5000:]}")
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)
    return str(target.resolve())


def child_env(run, base=None):
    env = dict(os.environ if base is None else base)
    if env.get("CUDA_INJECTION64_PATH"):
        raise RuntimeError("CUDA_INJECTION64_PATH already belongs to another collector")
    env.update(CUDA_INJECTION64_PATH=build(), CTAMAP_RUN_DIR=run, CTAMAP_OASIS_DIR=run)
    return env

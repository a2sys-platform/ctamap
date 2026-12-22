"""Loaded by every Python process started under `ctamap profile` (this directory is first on PYTHONPATH): starts the
CUPTI hook (ctamap.hook; inert without CTAMAP_RUN_DIR), then runs the sitecustomize the environment had, if any."""
import importlib.util
import os
import sys

try:
    import ctamap.hook  # noqa: F401
except Exception as _exc:  # noqa: BLE001 - the profiled program must run regardless
    sys.stderr.write(f"ctamap profile: hook not loaded: {type(_exc).__name__}: {_exc}\n")

_here = os.path.dirname(os.path.abspath(__file__))
for _d in sys.path:
    if not _d or os.path.abspath(_d) == _here:
        continue
    _p = os.path.join(_d, "sitecustomize.py")
    if os.path.isfile(_p):
        _spec = importlib.util.spec_from_file_location("_ctamap_next_sitecustomize", _p)
        try:
            _spec.loader.exec_module(importlib.util.module_from_spec(_spec))
        except Exception as _exc:  # noqa: BLE001
            sys.stderr.write(f"ctamap profile: {_p}: {type(_exc).__name__}: {_exc}\n")
        break

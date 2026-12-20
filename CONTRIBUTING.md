# Contributing

Thank you for helping. The license is pending approval (see LICENSE); until it is granted the repository does not
take outside contributions. This note describes how changes are made.

- **Tests first.** `pip install -e '.[test]'` and `pytest` must pass on a CPU-only machine. GPU checks live in
  `tests/gpu/` (`bash tests/gpu/run_gpu.sh OUT templates ex1 overhead frontends`, and `ex2` on two GPUs); run them
  for any change to the kernel-side code, the parser or the examples.
- **The record layout is a contract** between `ctamap.cuh`, `ctamap/cute.py`, `ctamap/triton.py` and
  `ctamap/record.py`; `tests/test_record.py` checks the constants. Change all of them together and bump the magic.
- **Schemas are versioned.** Add fields freely; renaming or removing a field of `ctamap.map/1` (or another schema)
  needs a new major version and a reader for the old one.
- **The default build must stay free of instrumentation**: `ctamap check-kernel --sass` on the examples and templates.
- **Overhead is a feature.** A kernel-side change reports `tests/gpu/overhead.py` before / after in the pull request.
- Style: Python 3.9+, line length 120, no new required dependencies (optional extras are fine).
- Documentation: docs/ in plain Markdown; examples use placeholders, never internal names, hosts or paths.

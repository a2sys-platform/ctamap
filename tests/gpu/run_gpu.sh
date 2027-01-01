#!/usr/bin/env bash
# GPU checks on an H100 machine with an NGC PyTorch image (torch, cuda-python, triton, nvcc): installs the optional
# packages into $DEPS, then runs the given step(s): ex1 | ex2 | frontends | overhead | kernels | acc | beforeafter |
# templates | issue (CTAMAP_*_ISSUE labels) | pair (ctamap pair) | comm (communication marks: overhead and attribution, 2-8 GPUs) | cpu.
# Usage: bash tests/gpu/run_gpu.sh OUT_DIR STEP...
set -uo pipefail
OUT=$1; shift
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DEPS=${DEPS:-/tmp/ctamap-deps}
mkdir -p "$OUT" "$DEPS"
export PYTHONPATH="$DEPS:$REPO/src${PYTHONPATH:+:$PYTHONPATH}" CTAMAP_NATIVE_CACHE=/tmp/ctamap-native
CUDA_MAJOR=$(python3 -c "import torch; print(torch.version.cuda.split('.')[0])")
# cupti-python needs a cuda-pathfinder that knows libcupti; take a matching cuda-bindings with it
pip install -q --no-deps --target "$DEPS" "cupti-python==${CUDA_MAJOR}.*" pyelftools cuda-pathfinder \
  "cuda-bindings==${CUDA_MAJOR}.*" 2>&1 | tail -2
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export LD_LIBRARY_PATH="$CUDA_HOME/targets/x86_64-linux/lib:$CUDA_HOME/extras/CUPTI/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python3 -c "import cupti.cupti as c; print('cupti-python ok')" || true
nvidia-smi --query-gpu=index,name,driver_version --format=csv,noheader
rc=0
for step in "$@"; do
  case $step in
    ex1) python3 "$REPO/examples/01_producer_consumer/run.py" --out "$OUT/ex1" --counters || rc=1;;
    ex2) python3 "$REPO/examples/02_two_gpu_sendrecv/run.py" --out "$OUT/ex2" || rc=1;;
    frontends)
      pip install -q --target "$DEPS/cute" nvidia-cutlass-dsl 2>&1 | tail -2
      # --target skips .pth files: add the directory that holds the cutlass package itself
      CP=$(dirname "$(find "$DEPS/cute" -maxdepth 5 -type f -path '*/cutlass/__init__.py' | head -1)" 2>/dev/null)
      echo "cutlass package: $CP"
      PYTHONPATH="$PYTHONPATH:$(dirname "$CP"):$DEPS/cute" python3 "$REPO/tests/gpu/smoke_frontends.py" || rc=1;;
    overhead) python3 "$REPO/tests/gpu/overhead.py" "$OUT/overhead" "200,20" || rc=1;;
    kernels) python3 "$REPO/tests/gpu/overhead_kernels.py" "$OUT/overhead_kernels" 8 30 || rc=1;;
    edges) python3 "$REPO/tests/gpu/graph_edges.py" || rc=1;;
    acc) python3 "$REPO/tests/gpu/acc_loop.py" "$OUT/acc_loop" "${ROUNDS:-12}" || rc=1;;
    beforeafter) ROUNDS=${ROUNDS:-16} python3 "$REPO/tests/gpu/overhead_before_after.py" "$OUT/before_after" \
      "${BEFORE:-v0.1.0}" || rc=1;;
    templates) python3 -c "
import sys, glob; sys.path.insert(0, '$REPO/src')
from ctamap.check import check_file, render
ok = True
for p in sorted(glob.glob('$REPO/templates/cuda/*.cu')) + sorted(glob.glob('$REPO/examples/*/kernels.cu')):
    r = check_file(p, build=True, sass=True, warps=9 if 'ws_gemm' in p else 4)
    print(render(r)); ok = ok and r.ok
print('TEMPLATES_OK' if ok else 'TEMPLATES_FAIL'); sys.exit(0 if ok else 1)" || rc=1;;
    cupti-find) find /usr/local -name 'cupti_pmsampling.h' 2>/dev/null; find /usr/local -name 'libcupti.so*' 2>/dev/null;;
    issue) OASIS_OUT_DIR="$OUT" python3 "$REPO/tests/gpu/issue_marks.py" || rc=1;;
    pair) python3 "$REPO/tests/gpu/pair_step.py" "$OUT/pair" || rc=1;;
    comm) python3 "$REPO/tests/gpu/comm_check.py" "$OUT/comm" overhead,attrib || rc=1;;
    cpu) python3 -m pytest -q "$REPO/tests" || rc=1;;
  esac
done
echo "RC=$rc"
exit $rc

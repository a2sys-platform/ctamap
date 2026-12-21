#!/usr/bin/env bash
# 1-GPU smoke of `ctamap profile -- <cmd>` on a toy multi-process CUDA-graph program: every process's kernels in the
# window, the graph edges, Level 0 maps. Needs torch + cupti-python (+ libcupti on LD_LIBRARY_PATH).
# Usage: bash tests/gpu/profile_smoke.sh OUT_DIR [python]
set -uo pipefail
OUT=$1; PY=${2:-python3}
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"
"$PY" -m ctamap.cli profile -o "$OUT/run" --delay-s 8 --window-ms 300 --key smoke -- \
  "$PY" "$REPO/tests/gpu/profile_smoke_prog.py" --seconds 25
rc=$?
ls "$OUT/run"; cat "$OUT/run/profile.json" | head -40
n=$(ls "$OUT"/run/kernels-*.json 2>/dev/null | wc -l)
m=$(ls "$OUT"/run/*.map.json.gz 2>/dev/null | wc -l)
echo "PROFILE_SMOKE kernels_files=$n maps=$m rc=$rc"
[ "$n" -ge 2 ] && [ "$m" -ge 1 ] && echo PROFILE_SMOKE_OK || { echo PROFILE_SMOKE_FAIL; exit 1; }

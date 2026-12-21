#!/usr/bin/env bash
# Run against the installed ctamap package. Both commands must report complete, not only build a map.
set -euo pipefail
OUT=${1:?}; PY=${2:-python3}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
mkdir -p "$OUT"
"${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -O2 -std=c++17 "$REPO/tests/gpu/native_smoke.cu" -o "$OUT/native-smoke"
"$PY" -m ctamap.cli profile --arm-when "$OUT/native/ready" --window-ms 200 --collect-timeout-s 20 --wait --out "$OUT/native" -- "$OUT/native-smoke"
"$PY" -m ctamap.cli profile --collector native --delay-s 8 --window-ms 300 --collect-timeout-s 30 --out "$OUT/python" -- "$PY" "$REPO/tests/gpu/profile_smoke_prog.py" --seconds 25
"$PY" - "$OUT" <<'PY'
import gzip,json,sys
from pathlib import Path
root=Path(sys.argv[1])
for name,min_procs in [('native',1),('python',3)]:
 run=root/name; report=json.loads((run/'profile.json').read_text())
 assert report['status']=='complete', report
 assert len(report['hook']['done']) >= min_procs, report
 assert report['maps'] and (run/'index.html').stat().st_size > 0
 for path in run.glob('graphs-*.json'):
  assert json.loads(path.read_text())['graphs'], path
native=json.load(gzip.open(root/'native/step.gpu0.map.json.gz'))
fills={n['name'] for n in native['nodes'] if 'fill' in n['name']}
assert len(fills)==2, fills
assert not any(a in fills and b in fills for a,b,*_ in native['edges']), native['edges']
assert len(native['edges'])==2, native['edges']
print('NATIVE_AND_PYTHON_INJECTION_PASS')
PY

#!/usr/bin/env bash
# Every GPU must deliver records, a graph map, and its collector receipt.
set -euo pipefail
OUT=${1:?}; PY=${2:-python3}; GPUS=${3:-8}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
"$PY" -m ctamap.cli profile --arm-when "$OUT/ready" --window-ms 300 --collect-timeout-s 30 --wait --out "$OUT" -- "$PY" "$REPO/tests/gpu/profile_smoke_prog.py" --gpus "$GPUS" --seconds 4
"$PY" - "$OUT" "$GPUS" <<'CHECK'
import gzip,json,sys
from pathlib import Path
run=Path(sys.argv[1]); count=int(sys.argv[2])
report=json.loads((run/'profile.json').read_text())
assert report['status']=='complete', report
assert len(report['hook']['done']) >= count, report
assert len(report['maps']) == count, report
assert (run/'index.html').stat().st_size > 0
devices=set()
for name in report['maps']:
 doc=json.load(gzip.open(run/name))
 found={node['device'] for node in doc['nodes']}
 assert len(found)==1, (name,found)
 assert doc['edges'], name
 devices.update(found)
assert devices==set(range(count)), devices
print('MULTI_GPU_INJECTION_PASS', count)
CHECK

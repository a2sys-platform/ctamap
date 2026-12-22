#!/usr/bin/env bash
# Every GPU must deliver records, a graph map, and its collector receipt.
set -euo pipefail
OUT=${1:?}; PY=${2:-python3}; GPUS=${3:-8}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
pm_args=()
window_ms=300
if [[ ${CTAMAP_TEST_PM_MULTIGPU:-0} == 1 ]]; then
  devices=()
  for ((device=0; device<GPUS; device++)); do devices+=("$device"); done
  pm_args=(--counter-devices "${devices[@]}" --counter-interval-ns 20000)
  window_ms=50
fi
"$PY" -m ctamap.cli profile "${pm_args[@]}" --max-s 240 --arm-when "$OUT/ready" --window-ms "$window_ms" --collect-timeout-s 30 --wait --out "$OUT" -- "$PY" "$REPO/tests/gpu/profile_smoke_prog.py" --gpus "$GPUS" --seconds 4
"$PY" - "$OUT" "$GPUS" <<'CHECK'
import gzip,json,sys,os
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
if os.environ.get('CTAMAP_TEST_PM_MULTIGPU') == '1':
 from ctamap.counters import load
 model=json.loads((run/'capture.json').read_text())
 assert len(report['counters']['files'])==count, report
 tracks={c['gpu']:c for c in model['counters']}
 assert set(tracks)==devices, tracks.keys()
 for device in devices:
  timeline=load(str(run/f'counters-device-{device}.json'))
  assert len(timeline)>10 and not timeline.overflow, device
  assert timeline.meta['pass']=='same' and timeline.meta['device']==device
  assert tracks[device]['samples'], f'GPU {device}: no PM/activity overlap'
  assert {'dram_read_pct','dram_write_pct','tensor_pct'} <= set(timeline.labels)
 print('MULTI_GPU_SAME_EXECUTION_PM_PASS', count, '(fine alignment not certified)')
print('MULTI_GPU_INJECTION_PASS', count)
CHECK

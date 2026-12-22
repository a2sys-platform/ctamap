#!/usr/bin/env bash
# Every GPU must deliver records, a graph map, and its collector receipt.
set -euo pipefail
OUT=${1:?}; PY=${2:-python3}; GPUS=${3:-8}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
pm_args=()
window_ms=300
workload=("$REPO/tests/gpu/profile_smoke_prog.py" --gpus "$GPUS" --seconds 4)
if [[ ${CTAMAP_TEST_STAMPED_MULTIGPU:-0} == 1 ]]; then
  workload=("$REPO/tests/gpu/stamped_profile.py" --gpus "$GPUS")
  export CTAMAP_TEST_PM_MULTIGPU=1
fi
if [[ ${CTAMAP_TEST_PM_MULTIGPU:-0} == 1 ]]; then
  devices=()
  for ((device=0; device<GPUS; device++)); do devices+=("$device"); done
  pm_args=(--counter-devices "${devices[@]}" --counter-interval-ns 20000)
  window_ms=80
  if [[ ${CTAMAP_TEST_STAMPED_MULTIGPU:-0} == 1 ]]; then
    pm_args+=(--counter-focus fma)
  fi
fi
"$PY" -m ctamap.cli profile "${pm_args[@]}" --max-s 240 --arm-when "$OUT/ready" --window-ms "$window_ms" --collect-timeout-s 120 --wait --out "$OUT" -- "$PY" "${workload[@]}"
"$PY" - "$OUT" "$GPUS" <<'CHECK'
import gzip,json,sys,os
from pathlib import Path
run=Path(sys.argv[1]); count=int(sys.argv[2])
report=json.loads((run/'profile.json').read_text())
assert report['status']=='complete', report
assert len(report['hook']['done']) >= count, report
stamped = os.environ.get('CTAMAP_TEST_STAMPED_MULTIGPU') == '1'
assert len(report['maps']) == count * (2 if stamped else 1), report
assert (run/'index.html').stat().st_size > 0
devices=set()
focused={}
for name in report['maps']:
 doc=json.load(gzip.open(run/name))
 if name.startswith('focused.'):
  focused[doc['capture_axis']['device']] = doc
  continue
 found={node['device'] for node in doc['nodes']}
 assert len(found)==1, (name,found)
 if stamped:
  # Direct launches may split at host scheduling gaps; a one-kernel step
  # legitimately has no edges. Validate the complete issue-order chain.
  assert doc['meta']['edges']=='single-stream issue order', (name,doc['meta'])
  names=[node['name'] for node in doc['nodes']]
  assert [(e[0],e[1]) for e in doc['edges']]==list(zip(names,names[1:])), name
 else:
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
  assert {'dram_read_pct','dram_write_pct','fma_pct' if stamped else 'tensor_pct'} <= set(timeline.labels)
 print('MULTI_GPU_SAME_EXECUTION_PM_PASS', count, '(fine alignment not certified)')
if stamped:
 from ctamap.profile_build import records
 activity=records(run)
 assert set(focused)==devices, focused.keys()
 pids=set()
 for device, doc in focused.items():
  axis=doc['capture_axis']; fit=axis['stamp_clock']
  assert axis['device']==doc['meta']['device']==device
  assert fit['consistent'] and fit['error_bound_ns'] < 2000, (device,fit)
  assert 'invocation_warning' not in axis and len(axis['correlations'])==1, axis
  assert len(doc['nodes'])==1 and doc['nodes'][0]['warps']
  assert doc['nodes'][0]['phase_clock']=='globaltimer_ordered'
  matches=[r for r in activity[device] if r['pid']==axis['pid']
           and r['correlation']==axis['correlations'][0] and r['name']=='pc_kernel']
  assert len(matches)==1, (device,axis,matches)
  start=axis['origin_ns']; end=start+round(doc['span_us']*1000)
  assert matches[0]['start'] <= start+fit['error_bound_ns']
  assert matches[0]['end'] >= end-fit['error_bound_ns']
  counters=doc['counters']
  assert counters['samples'] and not counters['overflow'], device
  assert counters['meta']['device']==device and counters['meta']['pass']=='same'
  assert counters['meta']['alignment']['verified'] is False
  fma=counters['labels'].index('fma_pct')+2
  assert max(row[fma] for row in counters['samples'])>10, device
  pids.add(axis['pid'])
  print('GPU_STAMP_PM_IDENTITY', device, axis['pid'], json.dumps(fit))
 assert len(pids)==count, pids
 print('MULTI_GPU_SELECTIVE_WARPS_AND_PM_PASS', count)
print('MULTI_GPU_INJECTION_PASS', count)
CHECK

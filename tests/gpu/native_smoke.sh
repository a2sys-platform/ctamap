#!/usr/bin/env bash
# Run against the installed ctamap package. Both commands must report complete, not only build a map.
set -euo pipefail
OUT=${1:?}; PY=${2:-python3}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
mkdir -p "$OUT"
"${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -O2 -std=c++17 "$REPO/tests/gpu/native_smoke.cu" -o "$OUT/native-smoke"
"$PY" -m ctamap.cli profile --arm-when "$OUT/native/ready" --window-ms 200 --collect-timeout-s 20 --wait --out "$OUT/native" -- "$OUT/native-smoke"
"$PY" -m ctamap.cli profile --collector native --arm-when "$OUT/python/ready" --max-s 150 --window-ms 300 --collect-timeout-s 30 --out "$OUT/python" -- "$PY" "$REPO/tests/gpu/profile_smoke_prog.py" --seconds 25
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
if [[ ${CTAMAP_TEST_PM_CLI:-0} == 1 ]]; then
  "$PY" -m ctamap.cli profile --counter-devices 0 --counter-interval-ns 20000 \
    --arm-when "$OUT/pm-native/ready" --window-ms 50 --collect-timeout-s 30 --max-s 150 \
    --wait --out "$OUT/pm-native" -- "$OUT/native-smoke"
  "$PY" - "$OUT/pm-native" <<'PY'
import json, sys
from pathlib import Path
run = Path(sys.argv[1])
report = json.loads((run / 'profile.json').read_text())
assert report['status'] == 'complete', report
assert report['counters']['files'] == ['counters-device-0.json'], report
samples = json.loads((run / report['counters']['files'][0]).read_text())
assert len(samples['t0']) > 10 and not samples['overflow'], samples
assert samples['meta']['pass'] == 'same', samples['meta']
assert samples['meta']['alignment']['verified'] is False
print('STANDALONE_PM_COLLECTION_PASS (alignment not yet certified)')
PY
fi
if [[ ${CTAMAP_TEST_PM_STAMPS:-0} =~ ^(1|paired)$ ]]; then
  window=(--arm-when "$OUT/stamped/ready" --window-ms 80)
  workload=("$PY" "$REPO/tests/gpu/stamped_profile.py")
  if [[ $CTAMAP_TEST_PM_STAMPS == paired ]]; then
    window=(--manual --counter-windows 2 --counter-image-samples 12000)
    workload+=(--paired)
  fi
  "$PY" -m ctamap.cli profile --counter-devices 0 --counter-focus fma --counter-interval-ns 2000 \
    "${window[@]}" --collect-timeout-s 30 --max-s 180 --wait --out "$OUT/stamped" -- "${workload[@]}"
  "$PY" - "$OUT/stamped" "$CTAMAP_TEST_PM_STAMPS" <<'PY'
import gzip, json, sys
from pathlib import Path
run = Path(sys.argv[1])
report = json.loads((run/'profile.json').read_text())
assert report['status'] == 'complete', report
paired = sys.argv[2] == "paired"
names = ["window0", "focused"] if paired else ["focused"]
seen = set()
for index, name in enumerate(names):
    m = json.load(gzip.open(run/f"{name}.map.json.gz"))
    assert len(m['nodes']) == 1 and m['nodes'][0]['warps'], m['nodes']
    assert m['counters']['samples'] and not m['counters']['overflow']
    fit = m['capture_axis']['stamp_clock']
    assert fit['consistent'] and fit['error_bound_ns'] < 2000, fit
    assert m['counters']['meta']['pass'] == 'same'
    assert 'fma_pct' in m['counters']['labels'], m['counters']
    fma = m['counters']['labels'].index('fma_pct')+2
    assert max(row[fma] for row in m['counters']['samples']) > 10, 'FMA workload missing FMA activity'
    if paired:
        axis = m["capture_axis"]
        window = m["counters"]["meta"]["windows"][index]
        inv = axis["invocation"]
        assert window["acquisition_begin_ns"] <= inv["start"] < inv["end"] <= window["acquisition_end_ns"]
        assert axis["target"] == "pc_kernel" and fit["samples"] == 32
        corr, = axis["correlations"]
        assert corr not in seen
        seen.add(corr)
print('INSTALLED_SELECTIVE_WARPS_AND_PM_PASS', json.dumps(fit))
PY
fi

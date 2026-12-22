"""Same-kernel phase/counter alignment, with independent globaltimer boundary records."""
import json
import os
from pathlib import Path
import sys
import subprocess
import shutil
from dataclasses import asdict
import torch
from pm_clock import hot_time_outside
from ctamap import Slot
from ctamap.session import Session
from ctamap.nvrtc import Kernel, ClockProbe, ptr, i32
from ctamap.cupti import KernelTracer
from ctamap.counters import PmSampler, save
from ctamap.profile_build import attach_sampled_counters, outputs
from ctamap.build import strip_private

timer_flags = ['CTAMAP_LOCAL_HEADER=1'] if os.environ.get('CTAMAP_LOCAL_HEADER') == '1' else []


if os.environ.get('CTAMAP_ENTRY_CLOCK') == '1':
    timer_flags.append('CTAMAP_ENTRY_CLOCK=1')


def check_delayed_barrier(out):
    """A delayed producer publishes a lower bound *before* it releases the consumers."""
    from ctamap.record import parse, Layout
    kernel = Kernel.build(r"""
#include <ctamap/ctamap.cuh>
CTAMAP_PHASES(published, released, elapsed);
extern "C" __global__ void delayed(long long *bounds CTAMAP_PARAM) {
  CTAMAP_START();
  CTAMAP_WAITED();
  const unsigned w = threadIdx.x >> 5;
  long long t;
  if (w == 0) {
    __nanosleep(50000);
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
    if (threadIdx.x == 0) bounds[blockIdx.x] = t;
    CTAMAP_PHASE(published);
  }
  asm volatile("bar.sync 1, 256;" ::: "memory");
  CTAMAP_ACC_BEGIN_FIRST(elapsed, released);
  asm volatile("bar.sync 2, 256;" ::: "memory");
  if (w == 0) {
    __nanosleep(50000);
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
    if (threadIdx.x == 0) bounds[gridDim.x + blockIdx.x] = t;
  }
  asm volatile("bar.sync 3, 256;" ::: "memory");
  CTAMAP_ACC_END(elapsed);
  CTAMAP_END();
}
""", "delayed", True, 8, defines=timer_flags)
    blocks = 264
    layout = Layout((Slot("delayed", grid=(blocks,), warps=8, phases=("published", "released", "elapsed")),))
    words = torch.zeros(layout.words, device="cuda", dtype=torch.int64)
    bounds = torch.zeros(2 * blocks, device="cuda", dtype=torch.int64)
    margins = []
    end_margins = []
    for _ in range(3):
        words.zero_()
        bounds.zero_()
        kernel.launch((blocks,), (256,), [ptr(bounds), ptr(words)], torch.cuda.current_stream().cuda_stream)
        stamps = parse(words.cpu().tolist(), layout)
        refs = bounds.cpu().tolist()
        assert not stamps.missing and len(stamps.ctas[0]) == blocks and min(refs) > 0
        for cta in stamps.ctas[0]:
            assert len(cta.warps) == 8
            for w in cta.warps:
                assert len(w.acc) == 1 and w.acc[0][2] == 1 and w.acc[0][1] > 0
                assert w.acc[0][1] <= w.t[3] - w.t[5], (w.acc, w.t)
                end_margins.append(stamps.origin_ns + round(w.t[5] + w.acc[0][1]) - refs[blocks + cta.cta])
                margins.append(stamps.origin_ns + round(w.t[5]) - refs[cta.cta])
    result = {"warps": len(margins), "minimum_release_margin_ns": min(margins), "minimum_end_margin_ns": min(end_margins)}
    print("DELAYED_BARRIER", result, flush=True)
    (out/"barrier.json").write_text(json.dumps(result))
    assert min(margins + end_margins) >= 0, result


out=Path(sys.argv[1]); out.mkdir(parents=True,exist_ok=True)
torch.cuda.set_device(0)
check_delayed_barrier(out)
blocks=torch.cuda.get_device_properties(0).multi_processor_count
threads=256
source=Path(__file__).with_suffix('.cu').read_text()
legacy_first=os.environ.get('CTAMAP_TEST_FIRST_BASELINE') == '1'
legacy_reference=os.environ.get('CTAMAP_TEST_LEGACY_REFERENCE') == '1'
if legacy_reference:
 source=source.replace('const auto reference_start = timer();', '')
 source=source.replace(']=reference_start;', ']=timer();')
if legacy_first:
 source=source.replace('#include <ctamap/ctamap.cuh>', """#include <ctamap/ctamap.cuh>
#undef CTAMAP_PHASE_FIRST
#define CTAMAP_PHASE_FIRST(name) CTAMAP_ON_(ctamap::keep_first(ctamap_buf, ctamap_s, 1 + (ctamap_ph_##name), ctamap::now(ctamap_buf)))
""")
(out/'phase_alignment.cu').write_text(source)
focus = os.environ.get('CTAMAP_PM_FOCUS', 'fma')
compute_label = focus + '_pct'
if focus == 'tensor':
    timer_flags.append('CTAMAP_TEST_TENSOR=1')
kernel=Kernel.build(source, 'phase_alignment', True, warps=8, defines=timer_flags)
(out/'phase_alignment.cubin').write_bytes(kernel.cubin)
disassembler=shutil.which('cuobjdump') or '/usr/local/cuda/bin/cuobjdump'
with (out/'phase_alignment.sass').open('w') as sass:
 subprocess.run([disassembler,'--dump-sass',str(out/'phase_alignment.cubin')],stdout=sass,stderr=subprocess.STDOUT,check=True)
occupancy=kernel.attrs(threads)['occupancy']
assert occupancy >= 1
# Separate the pulse calibration from the saturation stress test. A simultaneous
# full-grid drain can stall the ordered stamp's own load beyond one PM bin.
if focus == 'tensor':
    requested = int(os.environ.get('CTAMAP_PM_BLOCKS_PER_SM', '3'))
    assert 0 < requested <= occupancy, (requested, occupancy)
    occupancy = requested
blocks *= occupancy
session=Session([Slot('phase_alignment',grid=(blocks,),warps=8,
    phases=('sync0','compute0','sync1','memory0','sync2','compute1','sync3','memory1'),roles=('worker',))])
x=torch.ones(32*1024*1024,device='cuda');y=torch.empty_like(x)
bounds=torch.zeros((blocks*8,8),dtype=torch.int64,device='cuda')
probe=ClockProbe(32)
stream=torch.cuda.current_stream().cuda_stream
args=[ptr(x),ptr(y),i32(x.numel()),ptr(bounds),ptr(session.ptr('phase_alignment'))]
kernel.launch((blocks,),(threads,),args,stream,cooperative=True)
torch.cuda.synchronize()
sampler=PmSampler(0,interval_ns=2000,focus=focus)
tracer=KernelTracer()
report={'timer_flags':timer_flags,'scope':'one kernel, four synchronized resource phases; independent globaltimer boundaries',
        'blocks':blocks,'threads':threads,'metrics':sampler.metrics,'legacy_first':legacy_first,'legacy_reference':legacy_reference,'runs':[]}
try:
 for repetition in range(3):
    session.zero(); torch.cuda.synchronize(); tracer.collect()
    sampler.start()
    probe.enqueue(stream,0,16)
    kernel.launch((blocks,),(threads,),args,stream,cooperative=True)
    probe.enqueue(stream,16,16)
    torch.cuda.synchronize()
    timeline=sampler.stop()
    activity=[dict(asdict(k),pid=os.getpid()) for k in tracer.collect()]
    timeline.meta.update({'pass':'same','alignment':{'method':'unmodified timestamps','verified':False}})
    run=out/str(repetition);run.mkdir(exist_ok=True)
    save(timeline,str(run/'counters-device-0.json'))
    raw=session.raw()
    session.save_raw(str(run/'phases.raw.json'),raw,extra={'clock_probes':probe.collect(),
                     'meta':{'target':'phase_alignment','device':0}})
    doc=session.build(raw=raw,meta={'target':'phase_alignment','device':0})
    attach_sampled_counters(run,doc,probe.collect(),{0:activity})
    fit=doc['capture_axis']['stamp_clock']
    stamps=session.collect()
    raw_bounds=bounds.cpu().tolist()
    row={'clock':fit,'samples':len(timeline),'overflow':timeline.overflow,
         'boundaries_globaltimer':raw_bounds,'phases':[]}
    # Compare recorded warp endpoints against independently written globaltimer.
    errors=[]
    for cta in stamps.ctas[0]:
      for warp in cta.warps:
       for phase in range(4):
        for edge in (0,1):
         errors.append(stamps.origin_ns+round(warp.t[4+2*phase+edge])-raw_bounds[cta.cta*8+warp.warp][2*phase+edge])
    row['warp_boundary_max_error_ns']=max(abs(e) for e in errors)
    row['barrier_order_margin_ns']=[min(b[2*j] for b in raw_bounds)-max(b[2*j-1] for b in raw_bounds)
                                     for j in range(1,4)]
    warps=[w for c in stamps.ctas[0] for w in c.warps]
    row['stamp_barrier_order_margin_ns']=[min(w.t[4+2*j] for w in warps)-max(w.t[3+2*j] for w in warps)
                                           for j in range(1,4)]
    for phase in range(4):
      lo=max(b[2*phase] for b in raw_bounds)+fit['offset_ns']+2000
      hi=min(b[2*phase+1] for b in raw_bounds)+fit['offset_ns']-2000
      values=timeline.mean_in(0,hi-lo,base_ns=lo) if hi>lo else []
      row['phases'].append({'name':('compute' if phase%2==0 else 'memory')+str(phase//2),
          'start_ns':lo,'end_ns':hi,'mean_pct':dict(zip(timeline.labels,values))})
    row['hot_time_outside_phase'] = {}
    for label, phases in ((compute_label, (0,2)), ('dram_read_pct', (1,3))):
      intervals=[(min(b[2*j] for b in raw_bounds)+fit['offset_ns'],
                  max(b[2*j+1] for b in raw_bounds)+fit['offset_ns']) for j in phases]
      row['hot_time_outside_phase'][label] = hot_time_outside(
          timeline,label,intervals,2000+fit['error_bound_ns'])
    report['runs'].append(row)
    (run/'activity.json').write_text(json.dumps(activity))
    outputs(run,'phases',strip_private(doc))
    print(json.dumps({k:v for k,v in row.items() if k!='boundaries_globaltimer'}),flush=True)
finally:
 tracer.close();sampler.close()
 (out/'report.json').write_text(json.dumps(report,indent=2))
for row in report['runs']:
 check={k:v for k,v in row.items() if k!='boundaries_globaltimer'}
 assert all(v is not None and v<.01 for v in row['hot_time_outside_phase'].values()), check
 assert not row['overflow'] and row['samples']>10
 assert min(row['barrier_order_margin_ns']+row['stamp_barrier_order_margin_ns']) >= -2000, check
 assert row['clock']['consistent'] and row['warp_boundary_max_error_ns']<2000, check
 for compute,memory in ((row['phases'][0],row['phases'][1]),(row['phases'][2],row['phases'][3])):
  assert min(compute['end_ns']-compute['start_ns'],memory['end_ns']-memory['start_ns'])>20000
  assert compute['mean_pct'][compute_label]>memory['mean_pct'][compute_label]+10, check
  assert memory['mean_pct']['dram_read_pct']>compute['mean_pct']['dram_read_pct']+10, check
print('IN_KERNEL_PHASE_COUNTER_ALIGNMENT_PASS')

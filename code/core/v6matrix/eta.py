"""Transparent, deliberately broad estimates rather than a small-task average."""
import math
from pathlib import Path
from v6matrix import protocol as S


def estimate(config):
    path=Path(config['root'])/'HARDWARE_PREFLIGHT.json'
    if not path.exists():return dict(available=False,reason='hardware probe not complete')
    probes=S.read_json(path)['probes'];gpu_low=gpu_high=0.;cpu_weight=0.;observed=[];remaining=[]
    for t in S.tasks():
        out=S.task_dir(config['root'],t)
        rows={'ETTh1':17420,'ETTh2':17420,'ETTm1':69680,'ETTm2':69680,'Weather':52696,'Electricity':26304}[t['dataset']]
        p=S.protocol(t['dataset'],t['horizon'],rows);nfit=len(S.origins(p,'fit'));nall=p['end']-96-t['horizon']+1
        updates=(p['end']-p['calibration'][0])/p['refresh']
        weight=p['channels']*p['horizon']*(nfit*(78+729+p['channels'])+nall*26+updates*820*2)
        if (out/'COMPLETED.json').exists():
            r=S.read_json(out/'RESULT.json');observed.append((weight,r['proof']['total_evaluation_seconds']));continue
        remaining.append(t['task_id']);cpu_weight+=weight
        ds=t['dataset'] if t['dataset'] in ['Weather','Electricity'] else 'Weather'
        candidates=[q for q in probes if q['backbone']==t['backbone'] and q['dataset']==ds]
        if not candidates:return dict(available=False,reason='hardware probe not complete')
        q=min(candidates,key=lambda q:abs(q['horizon']-t['horizon']))
        # Smaller ETT variable dimension affects per-step work, but launch overhead remains.
        ratio=max(.25,min(1.,p['channels']/S.DATASETS[ds]['variables']))
        batch=q['batch_size'];step=q['train_step_seconds']*ratio;fwd=q['forward_batch_seconds']*ratio
        inner=int(p['train_end']*.8)
        a=math.ceil((inner-96-t['horizon']+1)/batch);b=math.ceil(nfit/batch)
        val=math.ceil((p['train_end']-inner-t['horizon']+1)/batch)
        gpu_low+=(4*a+b)*step+4*val*fwd+math.ceil(nall/batch)*fwd
        gpu_high+=(10*a+10*b)*step+10*val*fwd+math.ceil(nall/batch)*fwd
    if not observed:return dict(available=False,reason='waiting for first complete causal replay',gpu_hours_low=gpu_low/3600,gpu_hours_high=gpu_high/3600)
    unit=sum(x[1] for x in observed)/sum(x[0] for x in observed)
    cpu=cpu_weight*unit
    # Account for nonlinear size effects and overlap without assuming perfect scaling.
    lower=max(gpu_low*.8,cpu*.25/max(config['max_parallel']-1,1))
    upper=gpu_high*2.+cpu*1.5/max(config['max_parallel']-1,1)
    return dict(available=True,remaining_tasks=len(remaining),remaining_hours_low=lower/3600,remaining_hours_high=upper/3600,
        gpu_hours_low=gpu_low/3600,gpu_hours_high=gpu_high/3600,cpu_serial_projection_hours=cpu/3600,
        observed_replays=len(observed),scope='preliminary shape-based bounds; synthetic GPU probes and completed real causal replays; no completion guarantee')

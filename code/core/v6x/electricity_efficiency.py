"""Isolated Electricity/DLinear efficiency measurements on frozen backbones."""
from __future__ import annotations
import argparse
import gc
import json
import os
import time
from pathlib import Path
import numpy as np
from v6x import spec


def crc_memory_admission(proto, d_model, limit_gib, reserve_gib=6):
    n=proto['inner_fit_end']-proto['seq_len']
    nv=proto['train_end']-proto['inner_fit_end']
    h,v,p=proto['horizon'],proto['channels'],proto['seq_len']
    parts=dict(windows=(n+nv)*p*v*4/2**30,
        truths_and_base_forecasts=2*(n+nv)*h*v*4/2**30,
        augmented_feature_caches=(n+nv)*v*(d_model+44)*4/2**30,
        ridge_training_residual=n*h*v*4/2**30,
        raw_graph_inputs=n*p*v*8/2**30,
        retained_training_priors=n*v*44*4/2**30,
        runtime_allowance=3.0)
    total=sum(parts.values())
    return dict(allowed=total+reserve_gib<=limit_gib,train_windows=n,val_windows=nv,
        projected_retained_gib=total,parts_gib=parts,limit_gib=limit_gib,reserve_gib=reserve_gib,
        measurement_type='conservative retained-array estimate; NOT empirical RSS')


def exclusive_json(path,data):
    with Path(path).open('x',encoding='utf-8') as f:json.dump(data,f,indent=2,allow_nan=False)


def task_for(h):
    return dict(dataset='Electricity',backbone='DLinear',horizon=h,seed=2024,
                task_id=f'Electricity__DLinear__H{h}__s2024')


def common_backbone(run, original_root, data_root, h):
    from v6x import model as M,pipeline as P
    from v6x.resource_audit import ResourceAudit
    task=task_for(h);proto,prep=P.context(task,data_root)
    dest=run/f'H{h}'/'common';dest.mkdir(parents=True,exist_ok=True)
    args=M.make_args(prep,proto,'DLinear',2024,dest/'checkpoints',data_root)
    setting=M.baseline_setting(args)
    ckpt=dest/'checkpoints'/setting/'checkpoint.pth'
    source=spec.task_path(original_root,task)/'checkpoints'/setting/'checkpoint.pth'
    with ResourceAudit(dest,'common_backbone') as audit:
        if source.exists():
            ckpt.parent.mkdir(parents=True,exist_ok=True)
            ckpt.symlink_to(source)
            identity=dict(path=str(ckpt),sha256=spec.digest(source),reused=True,source=str(source))
        else:
            M.seed_all(2024)
            with audit.stage('shared_backbone_training_excluded_from_method_fit'):
                path=M.train_backbone(args,M.provider(args,prep,proto),setting,print)
            identity=dict(path=str(path),sha256=spec.digest(path),reused=False)
    exclusive_json(dest/'FROZEN_BACKBONE.json',identity)
    return identity


def measure(run,data_root,h,method):
    import torch
    from v6x import model as M,pipeline as P
    from v6x.crc_mem import CHUNK
    from v6x.crc_validation import full_forecast_error,validate_batch
    from v6x.resource_audit import ResourceAudit
    task=task_for(h);proto,prep=P.context(task,data_root)
    dest=run/f'H{h}'/method;dest.mkdir(parents=True,exist_ok=False)
    shared=spec.read_json(run/f'H{h}/common/FROZEN_BACKBONE.json')
    args=M.make_args(prep,proto,'DLinear',2024,dest/'checkpoints',data_root)
    local=dest/'checkpoints'/M.baseline_setting(args)/'checkpoint.pth'
    local.parent.mkdir(parents=True,exist_ok=True);local.symlink_to(shared['path'])
    if spec.digest(local)!=shared['sha256']:raise RuntimeError('Frozen backbone identity mismatch')
    M.seed_all(2024)
    origins=np.arange(*proto['test'])
    cfg=dict(_test_batch_size=1)
    with ResourceAudit(dest,method) as audit:
        if method=='CRC':
            args.model='CRC';args.warm_start=True
            tag='efficiency_crc'
            with audit.stage('fit_calibration'):
                M.train_corrector(args,M.provider(args,prep,proto),tag,print)
            args.model='DLinear'
            gc.collect();torch.cuda.empty_cache()
            with audit.stage('inference_setup_excluded'):
                base_model=M.load_backbone(args);corrector=M.load_corrector(args,tag)
                corrector.encoder.eval();corrector.shared_mlp.eval()
                ids=[int(origins[0])];base,W=P.base_batch(base_model,args,prep,proto,ids)
                truth=np.stack([prep['data'][u:u+h] for u in ids])
                pred=M.crc_predict(corrector,W,base)
                validation=validate_batch(corrector,W,base,pred,truth)
            mses,maes=[],[]
            with audit.stage('inference'):
                for u in origins:
                    base,W=P.base_batch(base_model,args,prep,proto,[int(u)])
                    pred=M.crc_predict(corrector,W,base)
                    truth=prep['data'][u:u+h][None]
                    error=full_forecast_error(truth,pred)
                    mses.append(float(np.mean(error**2)));maes.append(float(np.mean(np.abs(error))))
            metrics=dict(mse=float(np.mean(mses)),mae=float(np.mean(maes)),validation=validation)
        else:
            def fit_complete(info):
                audit.end_stage();audit.start_stage('inference')
            cfg['_fit_complete_hook']=fit_complete
            audit.start_stage('fit_calibration')
            stream=P.run_stream(task,proto,prep,args,dict(status='blocked'),cfg,print)
            audit.end_stage()
            warm=int(stream['origins'][0]);sl=slice(proto['test'][0]-warm,proto['test'][1]-warm)
            mses=np.asarray(stream['v6_mse'][sl]);maes=np.asarray(stream['v6_mae'][sl])
            if not np.isfinite(mses).all() or len(mses)!=len(origins):raise RuntimeError('Invalid V6 evaluation')
            metrics=dict(mse=float(mses.mean()),mae=float(maes.mean()),selection=stream['selection'],
                         breakdown=stream['timings'],online_updates_included=True)
        if spec.digest(local)!=shared['sha256']:raise RuntimeError('Backbone was modified')
    summary=audit.summary
    result=dict(dataset='Electricity',variables=321,horizon=h,backbone='DLinear',seed=2024,
        method=method,status='measured',test_batch_size=1,n_test_origins=len(origins),
        crc_encoder_export_chunk=CHUNK if method=='CRC' else None,
        crc_implementation='vendor/CRC with existing encoder export chunk patch; no on-demand trainer' if method=='CRC' else None,
        frozen_backbone_sha256=shared['sha256'],fit_seconds=summary['stages']['fit_calibration']['wall_seconds'],
        full_test_inference_seconds=summary['stages']['inference']['wall_seconds'],
        inference_ms_per_origin=summary['stages']['inference']['wall_seconds']*1000/len(origins),
        peak_host_rss_gib=summary['process_lifetime_peak_rss_gib'],
        peak_cuda_allocated_gib=summary.get('cuda_allocated_peak_gib',0),
        peak_cuda_reserved_gib=summary.get('cuda_reserved_peak_gib',0),
        audit_directory=str(audit.directory),stage_measurements=summary['stages'],metrics=metrics)
    exclusive_json(dest/'RESULT.json',result)
    print(json.dumps(result),flush=True)


def report(run):
    rows=[]
    for h in [336,720]:
        for method in ['CRC','V6']:
            p=run/f'H{h}'/method/'RESULT.json'
            rows.append(spec.read_json(p) if p.exists() else dict(horizon=h,method=method,status='pending'))
    lines=['# Electricity Efficiency Table (isolated, DLinear, V=321)','',
        '|H|Method|Fit/calibration (s)|Full test inference (s)|Inference (ms/origin)|Peak host RSS (GiB)|Peak CUDA allocated (GiB)|Status|',
        '|---:|---|---:|---:|---:|---:|---:|---|']
    for r in rows:
        if r['status']=='measured':
            vals=[f"{r[k]:.3f}" for k in ['fit_seconds','full_test_inference_seconds','inference_ms_per_origin','peak_host_rss_gib','peak_cuda_allocated_gib']]
        else:vals=['N/A']*5
        lines.append('|'+ '|'.join([str(r['horizon']),r['method'],*vals,r['status']])+'|')
    lines+=['','Batch size = 1. One sample/origin produces H x 321 forecasts. Inference includes the shared frozen backbone forward pass.',
        'V6 inference includes its causal history maintenance and scheduled online updates. Both fit times exclude shared backbone training.',
        'Host RSS is the fresh worker kernel lifetime high-water mark; per-stage sampled RSS maxima and exact CUDA allocator peaks are retained in the audit logs.',
        'CUDA allocated peak is not total device VRAM. All runs have unique append-only logs; no expected speed or memory advantage is assumed.',
        'A capacity-limited entry has no empirical measurements. Admission estimates are retained separately and never substituted into measured columns.']
    # Each report is a new snapshot. An existing table is never replaced.
    stamp=time.time_ns();p=run/f'Efficiency_Table_{stamp}.md'
    with p.open('x',encoding='utf-8') as f:f.write('\n'.join(lines)+'\n')
    exclusive_json(run/f'Efficiency_Table_{stamp}.json',rows)
    return str(p)


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['common','measure','report'])
    p.add_argument('--run',type=Path,required=True);p.add_argument('--root',type=Path)
    p.add_argument('--data-root',type=Path);p.add_argument('--horizon',type=int)
    p.add_argument('--method',choices=['CRC','V6']);a=p.parse_args()
    if a.action=='common':common_backbone(a.run,a.root,a.data_root,a.horizon)
    elif a.action=='measure':measure(a.run,a.data_root,a.horizon,a.method)
    else:print(report(a.run))


if __name__=='__main__':main()

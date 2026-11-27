from __future__ import annotations
import gc
import json
import os
import signal
import subprocess
import time
import traceback
from pathlib import Path
import numpy as np
from v6matrix import cache as C
from v6matrix import protocol as S
from v6matrix.metrics import score

HASHED=('RESULT.json','per_origin.npz','FROZEN_PREPROCESSING.npz','backbone.pth','BACKBONE.json',
        'CACHE.json','PROTOCOL.json','normalized_series.npy','SCALER.npz','TRAINING_AUDIT.json')


class GpuPermit:
    """Two bounded slots, compatible with existing exclusive GPU.lock workers."""
    def __init__(self,root,config,event=lambda *a,**k:None):
        self.root,self.event=Path(root),event
        self.slots=int(config.get('gpu_compute_slots',1))
        if self.slots not in (1,2):raise ValueError('GPU slots must be 1 or 2')
        self.minimum=float(config.get('gpu_min_free_gib',0.))
        self.disk_reserve=float(config.get('disk_reserve_gib',4.))
        self.system_cache_root=config.get('system_cache_root')
        self.gate=(self.root/'GPU.lock').open('a+')
        self.slot=None;self.slot_id=None;self.held=False

    def vram_ready(self):
        if self.minimum<=0:return True
        try:
            q=subprocess.run(['nvidia-smi','--id=0','--query-gpu=memory.free','--format=csv,noheader,nounits'],
                capture_output=True,text=True,timeout=10)
            return q.returncode==0 and float(q.stdout.strip().splitlines()[0])/1024>=self.minimum
        except (OSError,ValueError,IndexError,RuntimeError,subprocess.SubprocessError):return False

    def _ready_cache_waiter(self):
        """Include already-running legacy workers that do not publish intents."""
        import psutil,shutil
        free=shutil.disk_usage(self.root).free/2**30
        for proc in psutil.process_iter(['pid','cmdline','status']):
            args=proc.info['cmdline'] or []
            if proc.info['status']==psutil.STATUS_ZOMBIE or '-m' not in args or args[args.index('-m')+1]!='v6matrix.cli' or 'worker' not in args:continue
            if proc.pid==os.getpid():continue
            try:
                task_id=args[args.index('--task')+1];ds,m,h,seed=task_id.split('__')
                out=self.root/'tasks'/ds/m/h/('seed'+seed[1:]);state=S.read_json(out/'RUNNING.json')
                if state.get('pid')!=proc.pid or state.get('stage') not in ['waiting_cache_space','waiting_gpu_for_cache']:continue
                p=S.read_json(out/'PROTOCOL.json')
                required=(p['end']-96-p['horizon']+1)*p['horizon']*p['channels']*4/2**30+self.disk_reserve
                if self.system_cache_root and state.get('system_cache') and ds=='Electricity' and h=='H720':
                    if shutil.disk_usage(self.system_cache_root).free/2**30>=required:return True
                if free>=required:return True
            except (OSError,ValueError,KeyError,psutil.NoSuchProcess):continue
        return False

    def _try_acquire(self):
        import fcntl
        try:fcntl.flock(self.gate, (fcntl.LOCK_EX if self.slots==1 else fcntl.LOCK_SH)|fcntl.LOCK_NB)
        except BlockingIOError:return False
        if self.slots==2:
            for i in range(self.slots):
                candidate=(self.root/f'GPU_SLOT_{i}.lock').open('a+')
                try:fcntl.flock(candidate,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:candidate.close();continue
                self.slot,self.slot_id=candidate,i;break
            if self.slot is None:
                fcntl.flock(self.gate,fcntl.LOCK_UN);return False
        if not self.vram_ready():self.release();return False
        self.held=True
        return True

    def acquire(self,for_cache=False):
        import fcntl
        if self.held:raise RuntimeError('GPU permit already held')
        while True:
            admission=None;obtained=False
            try:
                if not for_cache:
                    admission=(self.root/'CACHE_WRITER.lock').open('a+')
                    try:fcntl.flock(admission,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:admission.close();admission=None;time.sleep(.5);continue
                    if not self._ready_cache_waiter():obtained=self._try_acquire()
                else:obtained=self._try_acquire()
            finally:
                if admission is not None:admission.close()
            if obtained:
                self.event('gpu_permit_acquired',slot=self.slot_id,concurrency_limit=self.slots,min_free_gib=self.minimum,
                    purpose='prediction_cache' if for_cache else 'training',cache_priority=True)
                return
            time.sleep(.5)

    def release(self):
        import fcntl
        was_held=self.held;slot_id=self.slot_id
        if self.slot is not None:
            fcntl.flock(self.slot,fcntl.LOCK_UN);self.slot.close();self.slot=None;self.slot_id=None
        if not self.gate.closed:fcntl.flock(self.gate,fcntl.LOCK_UN)
        self.held=False
        if was_held:self.event('gpu_permit_released',slot=slot_id)

    def close(self):self.release();self.gate.close()


def completed(out,verify=True):
    path=out/'COMPLETED.json'
    if not path.exists():return False
    try:
        rec=S.read_json(path)
        return rec.get('protocol_version')==S.VERSION and set(rec['hashes'])==set(HASHED) and (not verify or all((out/n).exists() and S.digest(out/n)==h for n,h in rec['hashes'].items()))
    except (ValueError,KeyError,OSError):return False


def evict_verified_cache(out,config):
    if not config['evict_new_cache_after_verified_results']:return
    destination=C.CacheDestination(out,config)
    original=destination.existing()
    if not original.exists():return
    if not completed(out):raise RuntimeError('Cannot evict cache without verified durable results')
    path=original.resolve()
    root=Path(config['root']).resolve() if original==destination.local else Path(config['system_cache_root']).resolve()
    if root not in path.parents or path.parent!=original.parent.resolve() or path.name!='prediction_cache.npy' or original.is_symlink():
        raise RuntimeError('Unsafe cache cleanup target')
    manifest=S.read_json(out/'CACHE.json')
    if S.digest(path)!=manifest['sha256']:raise RuntimeError('Cache changed before approved eviction')
    size=path.stat().st_size;path.unlink()
    S.write_json(out/'CACHE_EVICTED.json',dict(when=time.time(),bytes=size,sha256=manifest['sha256'],
        reason='User-approved new-cache-only recycling after verified main+ablation result commit'))


def recover_training_stages(out):
    recovered={}
    for path in sorted(out.glob('attempt_logs/*/summary.json')):
        stages=S.read_json(path)['stages']
        recovered.update({name:record for name,record in stages.items() if name.startswith(('backbone_','frozen_backbone_'))})
    return recovered


def worker(config,task):
    import fcntl
    from v6x.resource_audit import ResourceAudit
    from v6matrix.host_memory import HostMemoryLease,acquire_cache_writer
    from v6matrix import backbone as B
    from v6matrix.evaluation import evaluate
    out=S.task_dir(config['root'],task);out.mkdir(parents=True,exist_ok=True)
    lock=(out/'CLAIM.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if completed(out):
        evict_verified_cache(out,config)
        return
    source=S.read_json(Path(config['root'])/'FROZEN.json')
    for rel,sha in source['source_hashes'].items():
        if S.digest(S.ROOT/rel)!=sha:raise RuntimeError('Frozen source changed: '+rel)
    def stop(sig,frame):raise RuntimeError('Worker stopped by resource guard or operator')
    signal.signal(signal.SIGTERM,stop)
    started=time.time();S.write_json(out/'RUNNING.json',dict(task=task,pid=os.getpid(),started=started))
    try:
        with ResourceAudit(out,task['task_id']) as audit,HostMemoryLease(config,audit.event) as host_memory:
            proto,raw,data,stamp,meta=B.read_series(task,config['data_root'])
            if meta['csv_sha256']!=source['data_hashes'][task['dataset']]:raise RuntimeError('Frozen dataset changed')
            S.write_json(out/'PROTOCOL.json',proto)
            destination=C.CacheDestination(out,config)
            cache_path=destination.existing()
            cache_good=False
            if (out/'CACHE.json').exists() and cache_path.exists():
                cached=S.read_json(out/'CACHE.json');cache_good=S.digest(cache_path)==cached['sha256']
            if not cache_good:
                destination.clear_incomplete_scratch()
                import torch
                gpu_lock=GpuPermit(Path(config['root']),config,audit.event)
                writer_lock=(Path(config['root'])/'CACHE_WRITER.lock').open('a+')
                def state(stage):
                    S.write_json(out/'RUNNING.json',dict(task=task,pid=os.getpid(),started=started,stage=stage,
                        system_cache=destination.scratch is not None))
                state('waiting_gpu_for_training');gpu_lock.acquire()
                state('backbone_training')
                def before_export(model,device):
                    # Release GPU before waiting for storage or the cache-writer lock.
                    model.to('cpu');gc.collect()
                    if device.type=='cuda':torch.cuda.empty_cache()
                    gpu_lock.release()
                    state('waiting_cache_space')
                    required=(proto['end']-96-proto['horizon']+1)*proto['horizon']*proto['channels']*4/2**30+config['disk_reserve_gib']
                    acquire_cache_writer(writer_lock,config['root'],required,free_gib=lambda:destination.available_gib(required))
                    state('waiting_gpu_for_cache');gpu_lock.acquire(for_cache=True)
                    model.to(device);model.eval();state('prediction_cache_export')
                    if destination.path!=destination.local:
                        audit.event('system_cache_selected',path=str(destination.path),required_free_gib=required)
                    return destination.path.parent
                reused=(out/'BACKBONE.json').exists()
                try:B.fit_and_cache(task,proto,raw,data,stamp,out,meta,audit,before_export)
                finally:
                    gc.collect()
                    if torch.cuda.is_available():torch.cuda.empty_cache()
                    gpu_lock.close();writer_lock.close()
                stages=recover_training_stages(out) if reused else {}
                stages.update(audit.stages)
                S.write_json(out/'TRAINING_AUDIT.json',dict(attempt_directory=str(audit.directory),stages=stages))
                cache_path=destination.path
            if not (out/'TRAINING_AUDIT.json').exists():
                S.write_json(out/'TRAINING_AUDIT.json',dict(attempt_directory='recovered from immutable earlier attempts',stages=recover_training_stages(out)))
            del raw,stamp;gc.collect()
            if config.get('stage_memory_admission',False):
                from v6matrix.cli import memory_estimate
                S.write_json(out/'RUNNING.json',dict(task=task,pid=os.getpid(),started=started,stage='waiting_host_memory_for_evaluation'))
                host_memory.reserve(memory_estimate(task,config),'cpu_causal_evaluation')
            S.write_json(out/'RUNNING.json',dict(task=task,pid=os.getpid(),started=started,stage='cpu_causal_evaluation'))
            cache=C.load(out,data,cache_path)
            trace_path=audit.directory/'causality.jsonl'
            with trace_path.open('x',encoding='utf-8') as trace:
                def event(**row):trace.write(json.dumps(row)+'\n')
                with audit.stage('shared_v6_main_and_mechanism_replay'):
                    replay,arrays,params=evaluate(cache,proto,S.needs_ablation(task),event)
            cache.pred._mmap.close();del cache;gc.collect()
            np.savez_compressed(out/'per_origin.npz',**arrays)
            np.savez(out/'FROZEN_PREPROCESSING.npz',**params)
        training=S.read_json(out/'TRAINING_AUDIT.json')
        names=replay['method_array_order'];methods={}
        base=replay['errors']['Base']
        for name in names:
            err=replay['errors'][name]
            methods[name]=score(err['mse'],err['mae'],base['mse'],base['mae'])
            methods[name].update(latency_ms=replay['latency_ms'][name],
                peak_memory_mb=audit.summary['process_lifetime_peak_rss_gib']*1024,
                peak_gpu_allocated_mb=audit.summary.get('cuda_allocated_peak_gib',0)*1024,
                peak_gpu_reserved_mb=audit.summary.get('cuda_reserved_peak_gib',0)*1024,
                peak_memory_scope='whole configuration worker including backbone/cache/shared evaluator',
                latency_scope=replay['proof']['main_latency_scope'])
        result=dict(task=task,protocol=proto,protocol_version=S.VERSION,methods=methods,selection=replay['selection'],
            resource_policy={k:config.get(k) for k in ['threads','max_parallel','memory_budget_gib','gpu_compute_slots','stage_memory_admission','waiting_host_memory_gib','gpu_workspace_reserve_gib']},
            proof=replay['proof'],method_array_order=names,resource_audit=audit.summary,audit_directory=str(audit.directory),
            training_audit=training,backbone=S.read_json(out/'BACKBONE.json'),cache=S.read_json(out/'CACHE.json'),
            elapsed_seconds=time.time()-started,seed_aggregation='each seed independently refits backbone')
        S.write_json(out/'RESULT.json',result)
        # Independently verify saved errors before issuing the completion receipt.
        with np.load(out/'per_origin.npz') as saved:
            np.testing.assert_array_equal(saved['origins'],S.origins(proto,'test'))
            for i,name in enumerate(names):
                for metric in ['mse','mae']:
                    x=saved[f'm{i}_{metric}']
                    if not np.isfinite(x).all() or not np.isclose(x.mean(),methods[name][metric],rtol=1e-12,atol=1e-12):
                        raise RuntimeError('Saved errors differ from report')
        hashes={name:S.digest(out/name) for name in HASHED}
        S.write_json(out/'COMPLETED.json',dict(protocol_version=S.VERSION,task=task,when=time.time(),hashes=hashes))
        if not completed(out):raise RuntimeError('Completed artifact verification failed')
        evict_verified_cache(out,config)
        S.write_json(out/'STATE.json',dict(state='completed',task=task,when=time.time()))
    except BaseException as exc:
        dest=out/('failure_'+str(time.time_ns())+'.txt');dest.write_text(traceback.format_exc(),encoding='utf-8')
        S.write_json(out/'STATE.json',dict(state='failed',error=repr(exc),when=time.time(),log=str(dest)))
        raise

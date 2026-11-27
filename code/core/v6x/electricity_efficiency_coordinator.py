"""Drain, isolate, measure, and resume; all run records are append-only/unique."""
from __future__ import annotations
import argparse
import datetime
import json
import os
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path
import psutil
from v6x import spec
from v6x.electricity_efficiency import crc_memory_admission,exclusive_json,report
from v6x.resource_audit import host_sample


def same_process(d):
    try:return abs(psutil.Process(d['pid']).create_time()-d['created'])<.01
    except psutil.NoSuchProcess:return False


def restore(manifest):
    for d in manifest:
        if same_process(d):
            try:os.kill(d['pid'],signal.SIGCONT)
            except ProcessLookupError:pass


def watchdog(run):
    owner=spec.read_json(run/'COORDINATOR.json')
    while not (run/'RESUMED.json').exists():
        if not same_process(owner):
            # Stop only benchmark process groups owned by this run before resuming training.
            for f in run.glob('JOB_*_START.json'):
                job=spec.read_json(f)
                if same_process(job):
                    try:
                        os.killpg(job['pid'],signal.SIGTERM)
                        psutil.Process(job['pid']).wait(timeout=10)
                    except psutil.TimeoutExpired:
                        os.killpg(job['pid'],signal.SIGKILL)
                    except (ProcessLookupError,psutil.NoSuchProcess):pass
            p=run/'PAUSED_PROCESSES.json'
            paused=spec.read_json(p) if p.exists() else [spec.read_json(f) for f in run.glob('PAUSE_INTENT_*.json')]
            restore(paused)
            exclusive_json(run/f'WATCHDOG_RECOVERY_{time.time_ns()}.json',dict(when=time.time(),action='resumed paused dispatchers after coordinator exit'))
            return
        time.sleep(5)


def active_workers():
    result=[]
    for p in psutil.process_iter(['pid','cmdline','status','create_time']):
        try:
            args=p.info['cmdline'] or []
            if p.info['status']==psutil.STATUS_ZOMBIE:continue
            if 'worker' in args and any(x in args for x in ['v6x.supervisor','v6x.electricity_crc_recheck']):
                result.append(p)
        except (psutil.NoSuchProcess,psutil.AccessDenied):pass
    return result


def coordinate(root,data_root,output):
    if (root.parent/'configs/CRC_RETIRED.json').exists():
        raise RuntimeError('CRC efficiency queue retired by the CRC-free matrix')
    import fcntl
    guard=(root/'ELECTRICITY_EFFICIENCY.lock').open('a+')
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    run=output/f'{stamp}_{os.getpid()}_{uuid.uuid4().hex[:8]}'
    run.mkdir(parents=True,exist_ok=False)
    exclusive_json(run/'COORDINATOR.json',dict(pid=os.getpid(),created=psutil.Process().create_time(),
        root=str(root),data_root=str(data_root),started=time.time(),protocol='DLinear H336 H720; batch1; serial; measured only'))
    events=(run/'EVENTS.jsonl').open('x',encoding='utf-8')
    def event(kind,**data):
        events.write(json.dumps(dict(time=time.time(),event=kind,**data),allow_nan=False)+'\n');events.flush()
    paused=[];observer_files={};job=None
    def terminate(sig,frame):raise SystemExit(f'Coordinator received signal {sig}')
    signal.signal(signal.SIGTERM,terminate)
    signal.signal(signal.SIGINT,terminate)
    # Independent recovery process resumes only the dispatcher identities paused here.
    with (run/'watchdog.log').open('xb') as log:
        subprocess.Popen([sys.executable,'-u','-B','-m','v6x.electricity_efficiency_coordinator','watchdog','--run',str(run)],
            stdout=log,stderr=log,stdin=subprocess.DEVNULL,start_new_session=True)
    try:
        for rel in ['SUPERVISOR.json','ELECTRICITY_CRC_RECHECK_PROCESS.json']:
            p=root/rel
            if not p.exists():continue
            d=spec.read_json(p)
            identity=dict(pid=d['pid'],created=d.get('created') or psutil.Process(d['pid']).create_time(),source=rel)
            if same_process(identity) and psutil.Process(d['pid']).status()!=psutil.STATUS_STOPPED:
                exclusive_json(run/f'PAUSE_INTENT_{d["pid"]}.json',identity)
                os.kill(d['pid'],signal.SIGSTOP);paused.append(identity)
        exclusive_json(run/'PAUSED_PROCESSES.json',paused)
        event('dispatch_paused_waiting_for_current_workers',paused=paused)
        while True:
            workers=active_workers()
            if not workers:break
            for proc in workers:
                pid=proc.pid
                if pid not in observer_files:
                    f=(run/f'attached_worker_{pid}_{time.time_ns()}.jsonl').open('x',encoding='utf-8')
                    observer_files[pid]=f
                    f.write(json.dumps(dict(event='attached_mid_run',pid=pid,created=proc.create_time(),
                        command=proc.cmdline(),warning='Host VmHWM covers alive process lifetime; sampling and stage coverage start at attachment'))+'\n')
                f=observer_files[pid]
                f.write(json.dumps(dict(time=time.time(),wall_elapsed_since_process_start=time.time()-proc.create_time(),**host_sample(pid)))+'\n');f.flush()
            time.sleep(5)
        event('exclusive_window_started')
        metadata=dict(uname=list(os.uname()),logical_cpus=os.cpu_count(),
            cpu_max=Path('/sys/fs/cgroup/cpu.max').read_text().strip(),
            cgroup_memory_max_bytes=int(Path('/sys/fs/cgroup/memory.max').read_text()),
            gpu=subprocess.run(['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv,noheader'],capture_output=True,text=True).stdout.strip(),
            threads=8,sampling_seconds=1,batch_size=1)
        exclusive_json(run/'HARDWARE.json',metadata)
        env=dict(os.environ,OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',OPENBLAS_NUM_THREADS='8',
                 NUMEXPR_NUM_THREADS='8',PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES='0')
        def execute(label,args):
            nonlocal job
            if active_workers():raise RuntimeError('Concurrent experiment worker detected before isolated run')
            logfile=run/f'{label}_{time.time_ns()}.log'
            timefile=run/f'{label}_{time.time_ns()}_time_v.txt'
            command=['/usr/bin/time','-v','-o',str(timefile),sys.executable,'-u','-B','-m','v6x.electricity_efficiency',*args]
            event('job_start',label=label,command=command,console=str(logfile),time_v=str(timefile))
            with logfile.open('xb') as log:
                job=subprocess.Popen(command,env=env,stdout=log,stderr=log,stdin=subprocess.DEVNULL,start_new_session=True)
                exclusive_json(run/f'JOB_{job.pid}_START.json',dict(pid=job.pid,created=psutil.Process(job.pid).create_time(),label=label))
                while job.poll() is None:
                    used=host_sample().get('cgroup_used_gib',60)
                    if used>54:
                        event('memory_guard_stop',label=label,actual_cgroup_gib=used)
                        os.killpg(job.pid,signal.SIGTERM)
                        job.wait()
                        raise RuntimeError('Stopped benchmark before host memory exhaustion')
                    if active_workers():
                        os.killpg(job.pid,signal.SIGTERM);job.wait()
                        raise RuntimeError('Unexpected concurrent worker; isolated measurement rejected')
                    time.sleep(2)
                code=job.returncode;job=None
            event('job_end',label=label,exit_code=code)
            if code:raise RuntimeError(f'{label} failed; see immutable console log')
        report(run)
        from v6x import model as M,pipeline as P
        for h in [336,720]:
            task=dict(dataset='Electricity',backbone='DLinear',horizon=h,seed=2024)
            proto,_=P.context(task,data_root)
            args,_=spec.official_args(M.default_args(),'Electricity','DLinear',h)
            gate=crc_memory_admission(proto,args['d_model'],metadata['cgroup_memory_max_bytes']/2**30)
            exclusive_json(run/f'CRC_H{h}_MEMORY_ADMISSION.json',gate)
            event('crc_memory_admission',horizon=h,**gate)
            execute(f'H{h}_common',['common','--run',str(run),'--root',str(root),'--data-root',str(data_root),'--horizon',str(h)])
            execute(f'H{h}_V6',['measure','--run',str(run),'--data-root',str(data_root),'--horizon',str(h),'--method','V6'])
            report(run)
            if gate['allowed']:
                execute(f'H{h}_CRC',['measure','--run',str(run),'--data-root',str(data_root),'--horizon',str(h),'--method','CRC'])
            else:
                d=run/f'H{h}'/'CRC';d.mkdir(exist_ok=False)
                exclusive_json(d/'RESULT.json',dict(horizon=h,method='CRC',status='capacity_limited_not_run',memory_admission=gate,
                    reason='Retained arrays plus safety margin exceed the current memory allocation; empirical values unavailable'))
            report(run)
        exclusive_json(run/'FINISHED.json',dict(when=time.time(),status='completed_with_capacity_limits' if not spec.read_json(run/'CRC_H720_MEMORY_ADMISSION.json')['allowed'] else 'completed'))
        event('benchmark_finished')
    except BaseException as exc:
        event('coordinator_error',error=repr(exc))
        exclusive_json(run/f'ERROR_{time.time_ns()}.json',dict(when=time.time(),error=repr(exc)))
        raise
    finally:
        if job is not None and job.poll() is None:
            try:os.killpg(job.pid,signal.SIGTERM);job.wait(timeout=30)
            except ProcessLookupError:pass
            except subprocess.TimeoutExpired:os.killpg(job.pid,signal.SIGKILL);job.wait()
        restore(paused)
        exclusive_json(run/'RESUMED.json',dict(when=time.time(),processes=paused))
        event('dispatch_resumed')
        for f in observer_files.values():f.close()
        events.close()


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['run','watchdog'])
    p.add_argument('--root',type=Path);p.add_argument('--data-root',type=Path)
    p.add_argument('--output',type=Path);p.add_argument('--run',type=Path);a=p.parse_args()
    if a.action=='watchdog':watchdog(a.run)
    else:coordinate(a.root,a.data_root,a.output)


if __name__=='__main__':main()

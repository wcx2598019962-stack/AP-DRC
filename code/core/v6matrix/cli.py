"""Server-native serial queue, bounded monitoring, durable recovery and reports."""
from __future__ import annotations
import argparse
import datetime
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
import psutil
from v6matrix import protocol as S


def source_files():
    paths=list((S.ROOT/'v6matrix').glob('*.py'))
    paths += [S.ROOT/x for x in ['v6x/v6.py','v6x/resource_audit.py','v6x/spec.py','phase2_server/ridge.py','Shared_V6_算法方法.md']]
    paths += list((S.ROOT/'vendor/Time-Series-Library/layers').glob('*.py'))
    paths += list((S.ROOT/'vendor/Time-Series-Library/scripts/long_term_forecast').rglob('*.sh'))
    paths += [S.ROOT/'vendor/Time-Series-Library'/x for x in ['run.py','utils/timefeatures.py','utils/tools.py','utils/masking.py',*[f'models/{m}.py' for m in S.MODELS]]]
    return {str(p.relative_to(S.ROOT)).replace('\\','/'):S.digest(p) for p in paths}


def initialize(config):
    root=Path(config['root']);root.mkdir(parents=True,exist_ok=True)
    p=root/'FROZEN.json'
    if p.exists():
        rec=S.read_json(p)
        if rec['source_hashes']!=source_files():raise RuntimeError('Source changed since protocol freeze')
        return rec
    rec=dict(version=S.VERSION,seeds=S.SEEDS,backbones=S.MODELS,horizons=S.HORIZONS,
        dataset_spec=S.DATASETS,expected_tasks=288,expected_base_configurations=96,expected_ablation_tasks=96,
        source_hashes=source_files(),data_hashes={d:S.digest(Path(config['data_root'])/v['path']) for d,v in S.DATASETS.items()},
        epoch_selection='Train inner 80/20; fresh full-Train fixed-epoch refit',
        iid_covariance='RSS/max(n-27,1) * M A M; same mean model and Full gates',
        cache_policy='new per-task prediction cache evicted only after verified main+applicable ablation results',
        crc_enabled=False,created=time.time())
    S.write_json(p,rec);return rec


def gpu_info():
    try:
        r=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10)
        a=[float(x.strip()) for x in r.stdout.strip().split(',')]
        return dict(utilization=a[0],used_mib=a[1],total_mib=a[2])
    except Exception:return None


def resources(root):
    try:used=int(Path('/sys/fs/cgroup/memory.current').read_text())/2**30
    except (ValueError,FileNotFoundError):used=0.
    return dict(memory_used_gib=used,data_free_gib=shutil.disk_usage(root).free/2**30,gpu=gpu_info())


def stop_group(proc):
    if proc.poll() is None:
        os.killpg(proc.pid,signal.SIGTERM)
        try:proc.wait(timeout=20)
        except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()


def live_orphan(root):
    for p in psutil.process_iter(['pid','cmdline','status']):
        a=p.info['cmdline'] or []
        if p.info['status']!=psutil.STATUS_ZOMBIE and 'v6matrix.cli' in a and 'worker' in a:
            return p.pid
    return None


def memory_estimate(task,config=None):
    d=S.DATASETS[task['dataset']];h=task['horizon'];v=d['variables'];window=28*d['day']
    feature=(int((window+h)/5)+10)*h*v*26*4/2**30
    history=168*h*v*8*2/2**30
    groups=(h//24)*v;clusters=int(window/h)+3
    covariance=groups*27*27*8*3*(5+clusters)/2**30
    return (config or {}).get('task_base_memory_gib',8.)+1.4*feature+history+covariance


def reserved_memory(tasks,config):
    """Reserve task host memory plus one shared, serialized GPU workspace."""
    tasks=list(tasks)
    if tasks and config.get('stage_memory_admission',False):
        base=float(config.get('waiting_host_memory_gib',2.))
        # Always leave room for at least one waiter to enter full CPU evaluation.
        extra=max(max(0.,memory_estimate(t,config)-base) for t in tasks)
        return len(tasks)*base+extra+config.get('gpu_workspace_reserve_gib',0.)
    return sum(memory_estimate(t,config) for t in tasks)+(config.get('gpu_workspace_reserve_gib',0.) if tasks else 0.)


def supervise(config):
    import fcntl
    from v6matrix.runner import completed,evict_verified_cache
    from v6matrix.report import publish
    root=Path(config['root']);root.mkdir(parents=True,exist_ok=True)
    lock=(root/'SUPERVISOR.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    initialize(config);events=(root/'SUPERVISOR_EVENTS.jsonl').open('a',encoding='utf-8')
    def event(kind,**data):events.write(json.dumps(dict(time=time.time(),event=kind,**data))+'\n');events.flush()
    S.write_json(root/'PROCESS.json',dict(pid=os.getpid(),created=psutil.Process().create_time()))
    children={};retry_after={};verified=set()
    def term(sig,frame):raise SystemExit('Supervisor stopped')
    signal.signal(signal.SIGTERM,term)
    try:
        while live_orphan(root):
            S.write_json(root/'STATUS.json',dict(state='waiting_for_existing_workers',heartbeat=time.time(),resources=resources(root)))
            time.sleep(10)
        for task in S.tasks():
            if completed(S.task_dir(root,task)):
                verified.add(task['task_id']);evict_verified_cache(S.task_dir(root,task),config)
        publish(config)
        while True:
            changed=False
            for key,entry in list(children.items()):
                proc=entry['process']
                if proc.poll() is None:continue
                code=proc.wait();out=S.task_dir(root,entry['task']);good=completed(out)
                event('worker_finished',task=entry['task'],exit_code=code,verified=good)
                if good:verified.add(key);evict_verified_cache(out,config)
                else:retry_after[key]=time.time()+30
                entry['handle'].close();del children[key];changed=True
            if changed:publish(config)
            res=resources(root)
            if children and res['memory_used_gib']>config['memory_guard_gib']:
                # Stop the newest owned process group; other tasks retain their progress.
                key=max(children,key=lambda k:children[k]['started'])
                event('resource_guard',task=children[key]['task'],resources=res)
                stop_group(children[key]['process']);continue
            for key,entry in children.items():
                if time.time()-entry['started']>config['task_timeout_seconds']:
                    event('timeout_guard',task=entry['task']);stop_group(entry['process'])
            reserved=reserved_memory((e['task'] for e in children.values()),config)
            for task in S.tasks():
                key=task['task_id'];out=S.task_dir(root,task)
                if key in verified or key in children or time.time()<retry_after.get(key,0):continue
                attempts=S.read_json(out/'ATTEMPTS.json')['count'] if (out/'ATTEMPTS.json').exists() else 0
                if attempts>=config['max_attempts']:continue
                if len(children)>=config['max_parallel']:break
                need=memory_estimate(task,config)
                proposed=reserved_memory([*[e['task'] for e in children.values()],task],config)
                if proposed>config['memory_budget_gib'] or res['memory_used_gib']>config['admit_max_used_gib']:continue
                if res['data_free_gib']<config['disk_reserve_gib']+2.:continue
                out.mkdir(parents=True,exist_ok=True);attempts+=1
                S.write_json(out/'ATTEMPTS.json',dict(count=attempts,when=time.time()))
                stamp=str(time.time_ns());log=out/f'worker_{stamp}.log';timelog=out/f'time_v_{stamp}.txt'
                env=dict(os.environ,OMP_NUM_THREADS=str(config['threads']),MKL_NUM_THREADS=str(config['threads']),
                    OPENBLAS_NUM_THREADS=str(config['threads']),NUMEXPR_NUM_THREADS=str(config['threads']),PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES='0')
                command=[sys.executable,'-u','-B','-m','v6matrix.timewrap',str(timelog),sys.executable,'-u','-B','-m','v6matrix.cli','worker','--config',config['_path'],'--task',key]
                handle=log.open('xb')
                proc=subprocess.Popen(command,cwd=S.ROOT,env=env,stdout=handle,stderr=handle,stdin=subprocess.DEVNULL,start_new_session=True)
                children[key]=dict(process=proc,task=task,handle=handle,started=time.time())
                reserved=proposed;event('worker_started',task=task,pid=proc.pid,attempt=attempts,log=str(log),reserved_gib=need,
                    resource_policy=dict(threads=config['threads'],max_parallel=config['max_parallel'],
                        task_base_memory_gib=config.get('task_base_memory_gib',8.),
                        gpu_workspace_reserve_gib=config.get('gpu_workspace_reserve_gib',0.)))
            phases={}
            for key,entry in children.items():
                f=S.task_dir(root,entry['task'])/'RUNNING.json'
                phases[key]=S.read_json(f).get('stage','starting') if f.exists() else 'starting'
            S.write_json(root/'STATUS.json',dict(state='running' if children else 'waiting_resources',
                running=phases,completed=len(verified),expected=288,resources=res,reserved_peak_gib=reserved,
                heartbeat=time.time(),crc_enabled=False,gpu_compute_workers_max=config.get('gpu_compute_slots',1),max_parallel=config['max_parallel']))
            pending=[];blocked=[]
            for task in S.tasks():
                key=task['task_id'];out=S.task_dir(root,task)
                if key in verified:continue
                count=S.read_json(out/'ATTEMPTS.json')['count'] if (out/'ATTEMPTS.json').exists() else 0
                (blocked if count>=config['max_attempts'] and key not in children else pending).append(key)
            if not children and not pending:
                done=publish(config)
                S.write_json(root/'STATUS.json',dict(state='complete' if not blocked else 'attention_required',completed=done,expected=288,blocked=blocked,heartbeat=time.time()))
                event('queue_finished',completed=done,blocked=blocked);break
            time.sleep(config['poll_seconds'])
    except BaseException as exc:
        event('supervisor_exception',error=repr(exc));raise
    finally:
        for entry in children.values():
            stop_group(entry['process']);entry['handle'].close()
        events.close()


def publish_count(root):return sum((S.task_dir(root,t)/'COMPLETED.json').exists() for t in S.tasks())


def launch(config):
    root=Path(config['root']);root.mkdir(parents=True,exist_ok=True)
    rec=root/'DAEMON.json'
    if rec.exists():
        d=S.read_json(rec)
        if psutil.pid_exists(d['pid']) and abs(psutil.Process(d['pid']).create_time()-d['created'])<.01:
            print('Monitor already running',d['pid']);return
    initialize(config)
    path=root/f'launch_{time.time_ns()}.log'
    with path.open('xb') as log:
        p=subprocess.Popen([sys.executable,'-u','-B','-m','v6matrix.cli','daemon','--config',config['_path']],
            cwd=S.ROOT,stdout=log,stderr=log,stdin=subprocess.DEVNULL,start_new_session=True)
    time.sleep(3)
    if p.poll() is not None:raise RuntimeError(path.read_text()[-4000:])
    print(json.dumps(dict(monitor_pid=p.pid,root=str(root),log=str(path))))


def daemon(config):
    import fcntl
    root=Path(config['root']);lock=(root/'DAEMON.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    S.write_json(root/'DAEMON.json',dict(pid=os.getpid(),created=psutil.Process().create_time()))
    failures=[]
    with (root/'MONITOR_EVENTS.jsonl').open('a',encoding='utf-8') as events:
        while True:
            st=S.read_json(root/'STATUS.json') if (root/'STATUS.json').exists() else {}
            if st.get('state') in ['complete','attention_required','attention_required_daemon']:return
            existing=S.read_json(root/'PROCESS.json') if (root/'PROCESS.json').exists() else {}
            pid=existing.get('pid')
            alive=pid and psutil.pid_exists(pid) and abs(psutil.Process(pid).create_time()-existing['created'])<.01 and psutil.Process(pid).status()!=psutil.STATUS_ZOMBIE
            if alive:time.sleep(30);continue
            failures=[t for t in failures if time.time()-t<3600]
            if len(failures)>=3:
                S.write_json(root/'STATUS.json',dict(state='attention_required_daemon',reason='Supervisor failed three times in one hour',heartbeat=time.time()));return
            path=root/f'supervisor_{time.time_ns()}.log'
            with path.open('xb') as log:
                child=subprocess.Popen([sys.executable,'-u','-B','-m','v6matrix.cli','supervisor','--config',config['_path']],
                    cwd=S.ROOT,stdout=log,stderr=log,stdin=subprocess.DEVNULL,start_new_session=True)
            events.write(json.dumps(dict(time=time.time(),event='supervisor_launched',pid=child.pid,log=str(path)))+'\n');events.flush()
            while child.poll() is None:time.sleep(10)
            state=S.read_json(root/'STATUS.json') if (root/'STATUS.json').exists() else {}
            if state.get('state') in ['complete','attention_required']:return
            failures.append(time.time());time.sleep(30)


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['launch','daemon','supervisor','worker','status','report'])
    p.add_argument('--config',required=True);p.add_argument('--task');a=p.parse_args()
    config=S.read_json(a.config);config['_path']=str(Path(a.config).resolve())
    if a.action=='worker':
        from v6matrix.runner import worker
        worker(config,next(t for t in S.tasks() if t['task_id']==a.task))
    elif a.action=='supervisor':supervise(config)
    elif a.action=='launch':launch(config)
    elif a.action=='daemon':daemon(config)
    elif a.action=='report':
        from v6matrix.report import publish
        print(publish(config))
    else:print(json.dumps(S.read_json(Path(config['root'])/'STATUS.json'),ensure_ascii=False,indent=2))


if __name__=='__main__':main()

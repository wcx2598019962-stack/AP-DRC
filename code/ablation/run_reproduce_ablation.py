"""Run GPU batch generation and parallel CPU replay, with resumable receipts."""

import fcntl
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from generate_forecast import RUN, SCRATCH, read, references, runner, save
from summarize_ablation import DATASETS, METHODS, OUT, gather, package


AUDIT_TASK = 'ETTh1__DLinear__H336__s2024'
LOGS = RUN/'logs'
CPU_SLOTS = 3
GPU_BATCHES = ((64, 256), (32, 128), (16, 64), (8, 32))


def result(task, root=OUT):
    folder = root/'tasks'/task
    metrics, losses = folder/'metrics.json', folder/'paired_origin_losses.npz'
    if not metrics.is_file() or not losses.is_file():
        return False
    rec = read(metrics)
    methods = rec['metrics']
    if (rec['task']['task_id'] != task or len(methods) != len(METHODS)
        or set(m['method'] for m in methods) != set(METHODS)
        or any(m['forecast_sha256'] != rec['forecast_receipt']['forecast_sha256'] for m in methods)
        or runner.historical.digest(losses) != rec['paired_npz_sha256']):
        raise ValueError(f'Invalid archived result: {folder}')
    return True


def import_old(task, old):
    if not task.startswith('ETTh1__') or task == AUDIT_TASK:
        return False
    source = old/'kdd_ablation_H336_720_results'
    if result(task,source):
        target = OUT/'tasks'/task
        target.mkdir(parents=True,exist_ok=True)
        for name in ('paired_origin_losses.npz','metrics.json'):
            shutil.copy2(source/'tasks'/task/name,target/(name+'.previous'))
            (target/(name+'.previous')).replace(target/name)
        return True
    saved = old/'scratch'/task
    if not ready(task) and (saved/'READY.json').is_file():
        target = SCRATCH/task
        target.mkdir(parents=True,exist_ok=True)
        for name in ('forecast.npy','series.npy','READY.json'):
            dst = target/name
            if not dst.exists():
                os.link(saved/name,dst)
    return False


def ready(task):
    return (SCRATCH/task/'READY.json').is_file()


def worker(script, task, trial, *options):
    env = os.environ.copy()
    gpu = script == 'generate_forecast.py'
    env.update({k: '3' if gpu else '1' for k in
                ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS')})
    if gpu:
        tsfm, supervised = GPU_BATCHES[trial]
        env.update(ABLATION_ORIGIN_BATCH=str(tsfm),ABLATION_SUPERVISED_BATCH=str(supervised))
    else:
        env.update(ABLATION_CPU_WORKERS='5')
    with (LOGS/f'{task}.{Path(script).stem}.{trial+1}.log').open('ab') as log:
        return subprocess.Popen([sys.executable,'-u',str(RUN/script),task,*options],
                                cwd=RUN,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)


def clean_generated(task):
    folder = SCRATCH/task
    for name in ('forecast.npy','series.npy','READY.json','READY.json.partial'):
        (folder/name).unlink(missing_ok=True)


def run_track(track, keys, docs, old, state):
    finished = state['completed']
    failures = state['failures']
    fresh = []
    for task in keys:
        if result(task) or import_old(task, old):
            finished.append(task)
            clean_generated(task)
        else:
            fresh.append(task)
    state.update(track=track, gpu=None, cpu=[],
                 counts={t:sum(docs[k]['task']['track']==t for k in finished) for t in ('A','B')})
    waiting = list(fresh)
    pending, cpu = [], {}
    active_gpu = None
    gpu_attempts, cpu_attempts = {}, {}
    expected = {dataset:{key for key in keys if docs[key]['task']['dataset']==dataset} for dataset in DATASETS}
    checkpoints = set()
    while waiting or pending or cpu or active_gpu:
        for task, process in list(cpu.items()):
            code = process.poll()
            if code is None:
                continue
            del cpu[task]
            if code == 0 and result(task):
                finished.append(task)
                clean_generated(task)
                print('Completed',task,len(finished),'/60',flush=True)
            elif cpu_attempts[task] < 2:
                pending.insert(0,task)
            else:
                failures[task] = f'CPU replay failed with exit status {code}'
        if active_gpu is not None:
            task, process = active_gpu
            code = process.poll()
            if code is not None:
                active_gpu = None
                if code == 0 and ready(task):
                    pending.append(task)
                elif gpu_attempts[task] < len(GPU_BATCHES):
                    waiting.insert(0,task)
                else:
                    failures[task] = f'GPU generation failed with exit status {code}'
        while pending and len(cpu) < CPU_SLOTS:
            task = pending.pop(0)
            trial = cpu_attempts.get(task,0)
            cpu_attempts[task] = trial+1
            options = ['--perturb'] if task == AUDIT_TASK else []
            cpu[task] = worker('evaluate_ablation.py',task,trial,*options)
        if active_gpu is None and waiting and len(pending) < 2:
            task = waiting.pop(0)
            if ready(task):
                pending.append(task)
            elif shutil.disk_usage(RUN).free < docs[task]['runtime']['peak_temporary_prediction_bytes'] + 5*2**30:
                if cpu or pending:
                    waiting.insert(0,task)
                else:
                    failures[task] = 'Insufficient free disk space for the mapped cache'
            else:
                trial = gpu_attempts.get(task,0)
                gpu_attempts[task] = trial+1
                active_gpu = (task,worker('generate_forecast.py',task,trial))
        done = set(finished)
        for dataset, members in expected.items():
            if members and members <= done and dataset not in checkpoints:
                gather()
                checkpoints.add(dataset)
                print('Dataset checkpoint',track,dataset,len(members),flush=True)
        state.update(track=track,gpu=active_gpu[0] if active_gpu else None,cpu=sorted(cpu),
                     counts={t:sum(docs[k]['task']['track']==t for k in finished) for t in ('A','B')})
        save(RUN/'progress.json',state)
        if waiting or pending or cpu or active_gpu:
            time.sleep(2)


def main():
    LOGS.mkdir(exist_ok=True)
    old = Path((RUN/'previous_run.txt').read_text().strip())
    with (RUN/'pipeline.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        all_references = references()
        docs = {key:read(all_references[key]) for key in read(RUN/'selected_tasks.json')}
        counts = {t:sum(d['task']['track']==t for d in docs.values()) for t in ('A','B')}
        if counts != {'A':40,'B':20} or any(d['task']['dataset']=='Electricity' for d in docs.values()):
            raise RuntimeError(f'Invalid fast60 configuration matrix: {counts}')
        state = dict(state='running',pid=os.getpid(),target=counts,completed=[],failures={})
        try:
            for track in ('B','A'):
                keys = sorted((k for k,d in docs.items() if d['task']['track']==track),
                              key=lambda k:(DATASETS.index(docs[k]['task']['dataset']),k))
                run_track(track,keys,docs,old,state)
                if track=='B' and state['counts']['B']==20:
                    package('trackB')
            if state['counts']==counts:
                artifact = package('all')
                (RUN/'DONE.flag').write_text(str(artifact)+'\n')
                state.update(state='done',archive=str(artifact))
            elif state['completed']:
                artifact = package('partial')
                state.update(state='partial',archive=str(artifact))
            else:
                state.update(state='failed')
        except BaseException as error:
            state.update(state='error',error=f'{type(error).__name__}: {error}')
            raise
        finally:
            save(RUN/'progress.json',state)
        return 0 if state['state']=='done' else 1


if __name__=='__main__':
    raise SystemExit(main())

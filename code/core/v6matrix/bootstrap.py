"""One linked startup: tests -> hardware admission -> real case -> native queue."""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from v6matrix import protocol as S


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);a=p.parse_args()
    config=S.read_json(a.config);config['_path']=str(Path(a.config).resolve())
    root=Path(config['root']);root.mkdir(parents=True,exist_ok=True)
    def status(stage,**data):S.write_json(root/'BOOTSTRAP_STATUS.json',dict(stage=stage,when=time.time(),**data))
    try:
        for pattern in ['test_v6matrix.py','test_v6x.py']:
            status('unit_validation',pattern=pattern)
            r=subprocess.run([sys.executable,'-B','-m','unittest','discover','-s','tests','-p',pattern,'-v'],cwd=S.ROOT)
            if r.returncode:raise RuntimeError('Startup validation failed: '+pattern)
        status('hardware_and_gpu_admission')
        hardware=root/'HARDWARE_PREFLIGHT.json'
        if not hardware.exists() or not S.read_json(hardware).get('finished'):
            r=subprocess.run([sys.executable,'-u','-B','-m','v6matrix.preflight',str(hardware)],cwd=S.ROOT)
            if r.returncode:raise RuntimeError('Hardware admission failed; queue not launched')
        from v6matrix.cli import initialize,launch
        from v6matrix.runner import completed
        initialize(config)
        task=S.tasks()[0];out=S.task_dir(root,task)
        if not completed(out):
            status('first_full_real_case',task=task)
            r=subprocess.run([sys.executable,'-u','-B','-m','v6matrix.timewrap',str(root/f'first_case_time_v_{time.time_ns()}.txt'),
                sys.executable,'-u','-B','-m','v6matrix.cli','worker','--config',a.config,'--task',task['task_id']],cwd=S.ROOT)
            if r.returncode or not completed(out):raise RuntimeError('First real case failed; full queue not launched')
        from v6matrix.eta import estimate
        from v6matrix.report import publish
        publish(config);eta=estimate(config);S.write_json(root/'ETA.json',eta)
        status('accepted_starting_native_monitor',first_case=task,eta=eta)
        launch(config)
        status('background_queue_running',first_case_verified=True,eta=eta)
    except BaseException as exc:
        status('attention_required',error=repr(exc));raise


if __name__=='__main__':main()

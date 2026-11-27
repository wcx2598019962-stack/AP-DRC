"""后台调度：任务队列、状态机、资源保护、断点恢复、汇总报告。

  python -m v6x.supervisor launch        # 分离后台启动（防重复锁）
  python -m v6x.supervisor supervisor    # 前台主循环（由 launch 调用）
  python -m v6x.supervisor worker train <task_id>
  python -m v6x.supervisor worker stream <task_id>
  python -m v6x.supervisor status | report
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

from v6x import spec

ROOT = spec.ROOT
DEFAULT_CONFIG = ROOT / 'configs' / 'v6x_matrix_20261115.json'


# ------------------------------------------------------------------ 资源

def cgroup():
    try:
        limit = int(Path('/sys/fs/cgroup/memory.max').read_text().strip())
        used = int(Path('/sys/fs/cgroup/memory.current').read_text().strip())
    except Exception:
        return None, None
    return used / 2**30, limit / 2**30


def resources(root):
    used, limit = cgroup()
    import psutil
    vm = psutil.virtual_memory()
    data = shutil.disk_usage(root)
    system = shutil.disk_usage('/')
    return dict(cgroup_used_gib=round(used, 2) if used else None,
                cgroup_limit_gib=round(limit, 2) if limit else None,
                host_available_gib=round(vm.available / 2**30, 2),
                data_free_gib=round(data.free / 2**30, 2),
                system_free_gib=round(system.free / 2**30, 2),
                load1=round(os.getloadavg()[0], 2))


def gpu_free_gib():
    try:
        import torch
        free, _ = torch.cuda.mem_get_info()
        return free / 2**30
    except Exception:
        return None


_ESTIMATES = {}
_EXCLUSIVE = {}


def _exclusive(task, config):
    """单任务峰值已接近整机内存的任务必须独占（其余按预留和并发）。"""
    key = (task['dataset'], task['horizon'])
    if key not in _EXCLUSIVE:
        from v6x import pipeline as P
        budget = float(config.get('memory_budget_gib', 37.0))
        if task['dataset'] in set(config.get('solo_datasets') or []):
            _EXCLUSIVE[key] = True
            return _EXCLUSIVE[key]
        try:
            proto, _ = P.context(task, config['data_root'])
            _EXCLUSIVE[key] = estimate_for(task, config['data_root']) > budget * 0.9
        except Exception:
            _EXCLUSIVE[key] = False
    return _EXCLUSIVE[key]


def estimate_for(task, data_root):
    """按 (dataset,horizon) 缓存内存估算，用于并发准入。"""
    key = (task['dataset'], task['horizon'])
    if key not in _ESTIMATES:
        from v6x import pipeline as P
        try:
            proto, _ = P.context(task, data_root)
            v6 = float(P.memory_estimate(proto)['variable_gib'])
            crc = float(P.crc_feasible(proto, {})[1]['variable_gib'])
            _ESTIMATES[key] = round(max(v6, crc), 3)
        except Exception:
            _ESTIMATES[key] = 6.0
    return _ESTIMATES[key]


def is_deferred(task, config):
    """按配置挂起的任务：不派发、不计失败，报告里单列为 deferred。"""
    for item in config.get('defer') or []:
        if isinstance(item, dict):
            if (item.get('dataset') == task['dataset']
                    and int(item.get('horizon', -1)) == int(task['horizon'])):
                return True
        elif isinstance(item, str) and item == task.get('task_id'):
            return True
    return False


def gpu_ids():
    """枚举真实可见的 GPU；不存在第二张卡时不会伪造设备号。"""
    try:
        import torch
        n = torch.cuda.device_count()
    except Exception:
        n = 0
    return list(range(max(1, n)))


class TaskLock:
    """单任务领取锁：防止两个 worker 同时处理同一任务。"""

    def __init__(self, out_dir):
        self.path = Path(out_dir) / 'CLAIM.lock'
        self.handle = None

    def acquire(self):
        import fcntl
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = self.path.open('a+')
        try:
            fcntl.flock(self.handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.handle.close()
            self.handle = None
            return False
        self.handle.seek(0)
        self.handle.truncate()
        self.handle.write(f'{os.getpid()} {time.time():.0f}\n')
        self.handle.flush()
        return True

    def release(self):
        import fcntl
        if self.handle is not None:
            fcntl.flock(self.handle, fcntl.LOCK_UN)
            self.handle.close()
            self.handle = None


def load_config(path=None):
    return spec.read_json(path or os.environ.get('V6X_CONFIG', DEFAULT_CONFIG))


# ------------------------------------------------------------------ 状态

def task_state(out_dir):
    """产物优先的状态判定：只有校验通过的 COMPLETED.json 才算完成。

    COMPLETED.json 存在但校验失败（被删/被改）时退回 trained，重跑流式阶段；
    已有 checkpoint 说明训练阶段无需重跑，避免重复计算。
    """
    done = out_dir / 'COMPLETED.json'
    if done.exists():
        try:
            record = spec.read_json(done)
            problems = (record.get('verify') or {}).get('problems')
            if record.get('state') == 'completed' and problems == []:
                return 'completed', record
        except Exception:
            pass
    if (out_dir / 'BLOCKED.json').exists():
        return 'blocked', None
    trained = (out_dir / 'TRAINED.json').exists() and (out_dir / 'checkpoints').exists() and any(
        (out_dir / 'checkpoints').rglob('checkpoint.pth'))
    if trained:
        return 'trained', None
    if (out_dir / 'failure_traceback.txt').exists():
        return 'failed', None
    if (out_dir / 'status.json').exists():
        try:
            st = spec.read_json(out_dir / 'status.json')
            if st.get('state') == 'running':
                return 'running', None
        except Exception:
            pass
    return 'pending', None


def scan(root):
    rows = []
    for task in spec.tasks():
        out = spec.task_path(root, task)
        state, record = task_state(out)
        attempts = 0
        ap = out / 'attempts.json'
        if ap.exists():
            attempts = spec.read_json(ap).get('count', 0)
        rows.append(dict(task=task, out=out, state=state, attempts=attempts, record=record))
    return rows


def bump_attempt(out):
    ap = out / 'attempts.json'
    count = (spec.read_json(ap).get('count', 0) if ap.exists() else 0) + 1
    spec.write_json(ap, dict(count=count, last=time.time()))
    return count


# ------------------------------------------------------------------ worker

def worker(phase, task_id, config):
    from v6x import pipeline as P, runner as R, model as M
    task = next((t for t in spec.tasks() if t['task_id'] == task_id), None)
    if task is None:
        raise SystemExit(f'unknown task {task_id}')
    root = Path(config['root'])
    data_root = Path(config['data_root'])
    out = spec.task_path(root, task)
    out.mkdir(parents=True, exist_ok=True)
    lock = TaskLock(out)
    if not lock.acquire():
        spec.candle(f'skip {task_id}: 已被其他 worker 领取', out / 'task.log')
        return
    try:
        if task['dataset'] == 'Electricity':
            from v6x.resource_audit import ResourceAudit
            with ResourceAudit(out, phase):
                _worker_body(task, phase, config, out, data_root, P, R, M)
        else:
            _worker_body(task, phase, config, out, data_root, P, R, M)
    finally:
        lock.release()


def _worker_body(task, phase, config, out, data_root, P, R, M):
    task_id = task['task_id']
    root = Path(config['root'])
    log = out / 'task.log'
    proto, prep = P.context(task, data_root)
    args = M.make_args(prep, proto, task['backbone'], task['seed'], out / 'checkpoints', data_root)
    if phase == 'train':
        spec.candle(f"train {task_id} proto={proto['test']}", log)
        if task['dataset'] == 'Electricity':
            from v6x.resource_audit import audited_call
            train = audited_call('backbone_fit', P.stage_train, proto, prep, args, log, config)
            crc = audited_call('crc_fit_calibration', P.stage_crc, task, proto, prep, args, log, config)
        else:
            train = P.stage_train(proto, prep, args, log, config)
            crc = P.stage_crc(task, proto, prep, args, log, config)
        spec.write_json(out / 'train.json', dict(train=train, crc=crc))
        spec.write_json(out / 'TRAINED.json', dict(state='trained', when=time.time(),
                                                   backbone=train, crc=crc))
        spec.candle(f"trained {task_id}: crc={crc.get('status')}", log)
        return
    if phase == 'stream':
        R.run_task(root, task, config, log_path=log)
        return
    raise SystemExit(f'unknown phase {phase}')


# ------------------------------------------------------------------ 主循环

def supervise(config):
    if (Path(config['root']).parent/'configs/CRC_RETIRED.json').exists():
        raise RuntimeError('Legacy CRC queue retired; use v6matrix.cli')
    root = Path(config['root'])
    root.mkdir(parents=True, exist_ok=True)
    lock = root / 'SUPERVISOR.json'
    import psutil
    if lock.exists():
        try:
            old = spec.read_json(lock)
            if psutil.pid_exists(old['pid']) and \
                    abs(psutil.Process(old['pid']).create_time() - old['created']) < 0.01:
                print('supervisor already running', flush=True)
                return
        except Exception:
            pass
    spec.write_json(lock, dict(pid=os.getpid(), created=psutil.Process().create_time()))
    status_path = root / 'status.json'
    started = time.time()
    children = {}
    retry_at = {}
    paused_reason = None
    log = root / 'supervisor.log'

    def note(msg):
        spec.candle(msg, log)

    try:
        while True:
            rows = scan(root)
            for row in rows:
                key = row['task']['task_id']
                if key in children:
                    proc = children[key][0]
                    if proc.poll() is None:
                        continue
                    code = proc.returncode
                    phase = children[key][1]
                    del children[key]
                    if code != 0:
                        count = bump_attempt(row['out'])
                        note(f'{phase} failed rc={code} attempts={count} {key}')
                        limit = int(config.get('attempt_limit', 8))
                        if count >= limit:
                            spec.write_json(row['out'] / 'BLOCKED.json',
                                            dict(state='blocked', attempts=count,
                                                 reason='超过最大重试次数，人工介入', when=time.time()))
                            note(f'blocked {key} after {count} attempts')
                        else:
                            retry_at[key] = time.time() + min(600, 30 * count)
                elif row['state'] == 'failed' and row['attempts'] < int(config.get('max_retries', 2)):
                    if key not in retry_at:
                        retry_at[key] = time.time() + 30
            res = resources(root)
            gpu = gpu_free_gib()
            budget_ram = res['cgroup_limit_gib'] or 45.0
            reserve = config.get('reserve', {})
            disk_ok = res['data_free_gib'] > float(reserve.get('data_gib', 10.0))
            sys_ok = res['system_free_gib'] > float(reserve.get('system_gib', 4.0))
            paused_reason = None
            if not disk_ok:
                paused_reason = f"数据盘剩余 {res['data_free_gib']} GiB 低于保留线"
            elif not sys_ok:
                paused_reason = f"系统盘剩余 {res['system_free_gib']} GiB 低于保留线"
            elif gpu is not None and gpu < float(config.get('gpu_min_free_gib', 6.0)):
                paused_reason = f'GPU 空闲显存 {gpu:.1f} GiB 不足'

            def slots(phase):
                return sum(1 for p in children.values() if p[1] == phase)

            def ram_ok(estimate):
                """按"已预留变量内存 + 本任务变量内存"判断，避免只看瞬时 RSS 而过量派发。"""
                reserved = sum(c[2] for c in children.values())
                budget = float(config.get('memory_budget_gib', 37.0))
                return reserved + estimate <= budget

            launched = 0
            if paused_reason is None:
                for row in rows:
                    key = row['task']['task_id']
                    if key in children:
                        continue
                    if retry_at.get(key, 0) > time.time():
                        continue
                    if is_deferred(row['task'], config):
                        continue
                    phase = None
                    if row['state'] in ('pending', 'failed'):
                        phase = 'train'
                    elif row['state'] == 'trained':
                        phase = 'stream'
                    if phase is None:
                        continue
                    if len(children) >= int(config.get('task_slots', 6)):
                        break
                    if _exclusive(row['task'], config) and children:
                        # 超预算 CRC：独占运行，避免与其他任务叠加触发整容器 OOM
                        continue
                    estimate = estimate_for(row['task'], Path(config['data_root']))
                    solo = _exclusive(row['task'], config)
                    if not solo and not ram_ok(estimate):
                        paused_reason = '内存预留不足，暂停派发'
                        break
                    cards = gpu_ids()
                    device = cards[len(children) % len(cards)]
                    env = dict(os.environ, OMP_NUM_THREADS=str(config.get('threads', 2)),
                               MKL_NUM_THREADS=str(config.get('threads', 2)),
                               OPENBLAS_NUM_THREADS=str(config.get('threads', 2)),
                               NUMEXPR_NUM_THREADS=str(config.get('threads', 2)),
                               CUDA_VISIBLE_DEVICES=str(device),
                               PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
                               PYTHONDONTWRITEBYTECODE='1', V6X_CONFIG=str(config['_path']))
                    logfile = row['out'] / f'{phase}.out'
                    row['out'].mkdir(parents=True, exist_ok=True)
                    handle = logfile.open('ab', buffering=0)
                    proc = subprocess.Popen(
                        [sys.executable, '-u', '-B', '-m', 'v6x.supervisor', 'worker', phase, key],
                        cwd=str(ROOT), env=env, stdout=handle, stderr=handle,
                        stdin=subprocess.DEVNULL, start_new_session=True)
                    children[key] = (proc, phase, estimate)
                    bump_attempt(row['out'])
                    note(f'launch {phase} {key} pid={proc.pid} gpu={device}')
                    launched += 1
            total = len(rows)
            done = sum(1 for r in rows if r['state'] == 'completed')
            failed = [r['task']['task_id'] for r in rows if r['state'] == 'failed']
            spec.write_json(status_path, dict(
                status='running', phase='dispatch', started=started, heartbeat=time.time(),
                pid=os.getpid(), total_tasks=total, completed=done,
                trained_only=sum(1 for r in rows if r['state'] == 'trained'),
                running={k: v[1] for k, v in children.items()}, concurrent=len(children),
                gpu_cards=gpu_ids(),
                failed=failed[-20:], paused_reason=paused_reason,
                estimated_remaining_seconds=(time.time() - started) * (total - done) / done if done else None,
                resources=res, gpu_free_gib=None if gpu is None else round(gpu, 2)))
            if done == total:
                report(root, config)
                spec.write_json(status_path, dict(status='complete', phase='complete',
                                                  completed=done, total_tasks=total,
                                                  heartbeat=time.time()))
                note('all tasks completed')
                break
            time.sleep(float(config.get('poll_seconds', 10.0)))
    except BaseException:
        (root / 'supervisor_failure.txt').write_text(traceback.format_exc(), encoding='utf-8')
        spec.write_json(status_path, dict(status='failed', error=traceback.format_exc()[-2000:],
                                          heartbeat=time.time()))
        raise
    finally:
        lock.unlink(missing_ok=True)


def launch(config):
    root = Path(config['root'])
    root.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, V6X_CONFIG=str(config['_path']))
    log = (root / 'supervisor.log').open('ab', buffering=0)
    proc = subprocess.Popen([sys.executable, '-u', '-B', '-m', 'v6x.supervisor', 'supervisor'],
                            cwd=str(ROOT), env=env, stdout=log, stderr=log,
                            stdin=subprocess.DEVNULL, start_new_session=True)
    for _ in range(30):
        time.sleep(1)
        if proc.poll() is not None:
            raise SystemExit('supervisor 启动失败，检查 supervisor.log')
        if (root / 'status.json').exists():
            st = spec.read_json(root / 'status.json')
            if st.get('pid') == proc.pid:
                print(json.dumps(st, ensure_ascii=False))
                return
    raise SystemExit('启动未确认')


# ------------------------------------------------------------------ 汇总

def collect(root, config=None):
    rows = []
    for task in spec.tasks():
        out = spec.task_path(root, task)
        state, record = task_state(out)
        if config is not None and state in ('pending', 'failed') and is_deferred(task, config):
            state = 'deferred'
        item = dict(task=task, state=state, out=out, metrics=None)
        if state == 'completed':
            try:
                item['metrics'] = spec.read_json(out / 'metrics.json')
            except Exception:
                item['state'] = 'corrupt'
        rows.append(item)
    return rows


def report(root, config):
    import numpy as np
    rows = collect(root, config)
    done = [r for r in rows if r['state'] == 'completed']
    deferred = [r['task']['task_id'] for r in rows if r['state'] == 'deferred']
    lines = []
    csv_rows = []
    for r in done:
        m = r['metrics']
        for name, value in m['methods'].items():
            csv_rows.append(dict(dataset=r['task']['dataset'], backbone=r['task']['backbone'],
                                 horizon=r['task']['horizon'], seed=r['task']['seed'],
                                 method=name, mse=value['mse'], mae=value['mae'],
                                 ndr=value.get('ndr')))
    if csv_rows:
        import csv
        with (Path(root) / 'rows.csv').open('w', encoding='utf-8-sig', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(csv_rows[0])); w.writeheader(); w.writerows(csv_rows)
    agg = {}
    for row in csv_rows:
        key = (row['dataset'], row['backbone'], row['horizon'], row['method'])
        agg.setdefault(key, []).append(row)
    head = ['# V6 时间序列扩展对比实验报告', '',
            f'生成时间：{spec.time_str()}',
            f"预期任务：{len(rows)}，已完成：{len(done)}，失败：{sum(1 for r in rows if r['state']=='failed')}",
            '', '## 1. 每个设置的 MSE / MAE / NDR（三种子均值±标准差）', '',
            '|数据集|骨干|H|方法|MSE|MAE|NDR|相对骨干MSE改善|', '|---|---|---:|---|---:|---:|---:|---:|']
    body = []
    for key in sorted(agg, key=lambda k: (k[0], k[1], k[2], k[3])):
        vals = agg[key]
        mse = np.array([v['mse'] for v in vals], float)
        mae = np.array([v['mae'] for v in vals], float)
        ndr = np.array([v['ndr'] for v in vals if v['ndr'] is not None], float)
        base = agg.get((key[0], key[1], key[2], 'orig'), [])
        rel = 1 - mse.mean() / np.mean([v['mse'] for v in base]) if base else float('nan')
        body.append('|' + '|'.join([key[0], key[1], str(key[2]), key[3],
                                    f'{mse.mean():.6f}±{mse.std(ddof=0):.6f}',
                                    f'{mae.mean():.6f}±{mae.std(ddof=0):.6f}',
                                    f'{ndr.mean():.4f}' if len(ndr) else '-',
                                    f'{rel:+.4%}' if np.isfinite(rel) else '-']) + '|')
    blocked = [r['task']['task_id'] for r in done if r['metrics']['crc_status'] != 'trained']
    failed = [r['task']['task_id'] for r in rows if r['state'] == 'failed']
    missing = [r['task']['task_id'] for r in rows if r['state'] not in ('completed', 'failed')]
    notes = ['', '## 2. 口径与限制', '',
             '- MSE/MAE 在训练集拟合的标准化尺度上计算（与项目既有报告一致），不是原始物理单位。',
             '- 每格三个种子各自独立训练骨干；校正器使用同一种子值并单独记录，V6 为确定性方法、不引入额外随机性。',
             '- 配对单位是预测起点；区间用循环时间块 bootstrap（块长≥2H），不把重叠窗口当独立样本。',
             '- NDR 定义为“校正后逐起点窗口 MSE 高于骨干的比例”，越高越差。',
             '- V6 的 alpha 只在校准段选择，kappa/budget 只在策略段选择；测试段不选参。',
             f'- CRC 未运行（blocked）的配置 {len(blocked)} 个，这些配置不得用于宣称 V6 优于 CRC。']
    if deferred:
        notes.append(f'- 按用户决定挂起（deferred）的任务 {len(deferred)} 个，未运行也不计失败：')
        notes.append('  ' + ', '.join(deferred))
        notes.append('  原因：官方 CRC 主机峰值 57.2 GiB 超过本机 60 GiB 上限，待更换更大内存机器后补跑。')
    if blocked:
        notes.append('- CRC blocked 列表：' + ', '.join(blocked[:40]) + (' ...' if len(blocked) > 40 else ''))
    lines = head + body + notes
    if failed:
        lines += ['', '## 3. 失败任务', ''] + [f'- {t}' for t in failed[:50]]
    (Path(root) / '最终报告.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    all_passed = (len(done) + len(deferred) == len(rows) and not blocked
                  and not failed and not deferred)
    spec.write_json(Path(root) / 'COMPLETE.json', dict(
        all_passed=all_passed, expected_tasks=len(rows), completed=len(done),
        failed=failed, pending=missing, crc_blocked=blocked, deferred=deferred,
        report_sha256=spec.digest(Path(root) / '最终报告.md'), when=time.time(),
        note='存在 blocked/failed/pending 时 all_passed=false，不得视为全部完成'))
    return all_passed


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    action = argv[0] if argv else 'status'
    path = Path(argv[1]) if action in ('launch', 'supervisor') and len(argv) > 1 else None
    config = load_config(path)
    config['_path'] = str(path or os.environ.get('V6X_CONFIG', DEFAULT_CONFIG))
    if action == 'launch':
        launch(config)
    elif action == 'supervisor':
        supervise(config)
    elif action == 'worker':
        worker(argv[1], argv[2], config)
    elif action == 'status':
        root = Path(config['root'])
        rows = scan(root)
        st = spec.read_json(root / 'status.json') if (root / 'status.json').exists() else {}
        summary = dict(root=str(root), tasks=len(rows),
                       completed=sum(1 for r in rows if r['state'] == 'completed'),
                       trained=sum(1 for r in rows if r['state'] == 'trained'),
                       failed=sum(1 for r in rows if r['state'] == 'failed'),
                       pending=sum(1 for r in rows if r['state'] == 'pending'),
                       deferred=sum(1 for r in rows if is_deferred(r['task'], config)),
                       supervisor=st)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    elif action == 'report':
        report(Path(config['root']), config)
        print('report written')
    else:
        raise SystemExit(__doc__)


if __name__ == '__main__':
    main()

"""单任务执行、指标汇总、产物校验。"""
from __future__ import annotations

import json
import os
import time
import traceback
from pathlib import Path

import numpy as np

from v6x import model as M
from v6x import pipeline as P
from v6x import spec


def summarize(stream, proto, task, crc, timings):
    origins = stream['origins']
    warm = int(origins[0])
    lo, hi = proto['test']
    sl = slice(lo - warm, hi - warm)
    block = int(max(2 * proto['horizon'], 2 * proto['day_steps']))

    def take(key):
        return np.asarray(stream[key][sl], float)

    base_m = take('base_mse'); base_a = take('base_mae')
    v6_m = take('v6_mse'); v6_a = take('v6_mae')
    crc_m = take('crc_mse'); crc_a = take('crc_mae')
    out = dict(task=task, protocol={k: proto[k] for k in
                                    ('dataset', 'horizon', 'channels', 'rows', 'fit', 'calibration',
                                     'policy', 'test', 'anchor', 'stride', 'window', 'refresh',
                                     'day_steps', 'inner_fit_end', 'train_end')},
               seed=dict(backbone=task['seed'], corrector=task['seed'], v6='deterministic'),
               block=block, n_test_origins=int(len(base_m)),
               selection=stream['selection'], timings=timings,
               crc_status=crc.get('status'), crc_detail=crc.get('detail'),
               methods={}, comparisons={})
    if not np.isfinite(base_m).all() or not np.isfinite(v6_m).all():
        raise ValueError('测试段存在非有限指标')

    def pack(m, a):
        return dict(mse=float(m.mean()), mae=float(a.mean()))

    out['methods']['orig'] = pack(base_m, base_a)
    out['methods']['v6'] = pack(v6_m, v6_a)
    out['methods']['v6']['ndr'] = float((v6_m > base_m).mean())
    out['methods']['v6']['relative_mse_gain'] = float(1 - v6_m.mean() / base_m.mean())
    if np.isfinite(crc_m).all():
        out['methods']['crc'] = pack(crc_m, crc_a)
        out['methods']['crc']['ndr'] = float((crc_m > base_m).mean())
        out['methods']['crc']['relative_mse_gain'] = float(1 - crc_m.mean() / base_m.mean())

    pairs = [('v6', 'orig'), ('crc', 'orig'), ('v6', 'crc')]
    series = {'orig': base_m, 'v6': v6_m, 'crc': crc_m}
    for left, right in pairs:
        if not np.isfinite(series[left]).all() or not np.isfinite(series[right]).all():
            continue
        diff = series[left] - series[right]
        lo_ci, hi_ci = P.block_bootstrap_mean(diff, block)
        out['comparisons'][f'{left}-{right}'] = dict(
            delta_mse=float(diff.mean()), ci95=[lo_ci, hi_ci], block=block,
            paired_unit='forecast origin', correlation_handling='circular moving-block bootstrap')
    out['engine_traces'] = stream['engine_traces']
    if task['dataset'] == 'Electricity':
        out['crc_validation'] = stream.get('crc_validation')
    return out, dict(origins=origins[sl], base_mse=base_m, base_mae=base_a,
                     v6_mse=v6_m, v6_mae=v6_a, crc_mse=crc_m, crc_mae=crc_a,
                     scale=stream['scale'].astype(np.float32),
                     neighbors=stream['neighbors'])


def verify(out_dir, expect_origins):
    """产物完成后校验：文件存在、哈希一致、逐起点数组形状与有限性。"""
    metrics = spec.read_json(out_dir / 'metrics.json')
    arrays = np.load(out_dir / 'per_origin.npz')
    n = int(expect_origins)
    problems = []
    for key in ('base_mse', 'base_mae', 'v6_mse', 'v6_mae'):
        if arrays[key].shape != (n,):
            problems.append(f'{key} 形状 {arrays[key].shape} != ({n},)')
        elif not np.isfinite(arrays[key]).all():
            problems.append(f'{key} 含非有限值')
    for key in ('mse', 'mae'):
        if not np.isfinite(metrics['methods']['orig'][key]) or metrics['methods']['orig'][key] <= 0:
            problems.append(f'orig {key} 非法')
        if not np.isfinite(metrics['methods']['v6'][key]):
            problems.append(f'v6 {key} 非法')
    if metrics['n_test_origins'] != n:
        problems.append('n_test_origins 不一致')
    if metrics.get('task', {}).get('dataset') == 'Electricity':
        from v6x.crc_validation import verify_crc_arrays
        try:
            verify_crc_arrays(metrics, arrays, n)
        except ValueError as exc:
            problems.append(str(exc))
    receipt = dict(checked=time.time(), n_origins=n, problems=problems,
                   hashes={p.name: spec.digest(p) for p in
                           (out_dir / 'metrics.json', out_dir / 'per_origin.npz')})
    spec.write_json(out_dir / 'verify.json', receipt)
    if problems:
        raise RuntimeError('产物校验失败: ' + '; '.join(problems))
    return receipt


def run_task(root, task, cfg, log_path=None):
    out = spec.task_path(root, task)
    out.mkdir(parents=True, exist_ok=True)
    log_file = Path(log_path) if log_path else out / 'task.log'
    data_root = Path(cfg['data_root'])
    status_path = out / 'status.json'
    started = time.time()
    spec.write_json(status_path, dict(task=task, state='running', started=started))
    timings = {}
    try:
        proto, prep = P.context(task, data_root)
        checkpoints = out / 'checkpoints'
        args = M.make_args(prep, proto, task['backbone'], task['seed'], checkpoints, data_root)
        spec.write_json(out / 'args.json',
                        {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v))
                         for k, v in vars(args).items() if not k.startswith('_')})
        spec.write_json(out / 'args_meta.json', args._meta)
        spec.candle(f"== {task['task_id']} proto test={proto['test']} rows={proto['rows']} "
                    f"ch={proto['channels']}", log_file)
        trained = out / 'TRAINED.json'
        if trained.exists():
            record = spec.read_json(trained)
            train, crc = record['backbone'], record['crc']
            if (crc.get('status') == 'blocked' and crc.get('traceback')
                    and cfg.get('crc_retry_blocked')):
                spec.candle(f"retry blocked crc (vram) for {task['task_id']}", log_file)
                crc = P.stage_crc(task, proto, prep, args, log_file, cfg)
                timings['crc_seconds'] = crc.get('seconds', 0.0)
                spec.write_json(trained, dict(state='trained', backbone=train, crc=crc,
                                              when=time.time()))
            timings['backbone_seconds'] = train.get('seconds', 0.0)
            timings['crc_seconds'] = crc.get('seconds', 0.0)
            spec.candle(f"reuse trained artifacts {task['task_id']} crc={crc.get('status')}", log_file)
        else:
            train = P.stage_train(proto, prep, args, log_file, cfg)
            timings['backbone_seconds'] = train['seconds']
            crc = P.stage_crc(task, proto, prep, args, log_file, cfg)
            timings['crc_seconds'] = crc.get('seconds', 0.0)
            spec.write_json(trained, dict(state='trained', backbone=train, crc=crc, when=time.time()))
        spec.write_json(out / 'crc.json', crc)
        if crc.get('status') == 'failed':
            raise RuntimeError('CRC 训练失败，任务需重试：' + str(crc.get('reason')))
        t = time.time()
        args = M.make_args(prep, proto, task['backbone'], task['seed'], checkpoints, data_root)
        t = time.time()
        if task['dataset'] == 'Electricity':
            from v6x.resource_audit import audited_call
            stream = audited_call('full_stream_evaluation', P.run_stream, task, proto, prep, args, crc, cfg, log_file)
        else:
            stream = P.run_stream(task, proto, prep, args, crc, cfg, log_file)
        timings['stream_seconds'] = round(time.time() - t, 1)
        timings.update(stream.get('timings') or {})
        metrics, arrays = summarize(stream, proto, task, crc, timings)
        metrics['memory_estimate'] = P.memory_estimate(proto)
        metrics['backbone_setting'] = train.get('setting')
        metrics['backbone_sha256'] = train.get('sha256')
        np.savez_compressed(out / 'per_origin.npz', **arrays)
        spec.write_json(out / 'metrics.json', metrics)
        receipt = verify(out, metrics['n_test_origins'])
        spec.write_json(out / 'COMPLETED.json',
                        dict(task=task, state='completed',
                             seconds=round(time.time() - started, 1),
                             verify=receipt, crc_status=crc.get('status')))
        spec.candle(f"completed {task['task_id']} in {round(time.time()-started,1)}s "
                    f"mse orig={metrics['methods']['orig']['mse']:.6f} "
                    f"v6={metrics['methods']['v6']['mse']:.6f}", log_file)
        return metrics
    except Exception:
        trace = traceback.format_exc()
        (out / 'failure_traceback.txt').write_text(trace, encoding='utf-8')
        spec.write_json(status_path, dict(task=task, state='failed', started=started,
                                          seconds=round(time.time() - started, 1),
                                          error=trace[-2000:]))
        spec.candle(f"FAILED {task['task_id']}: {trace.strip().splitlines()[-1]}", log_file)
        raise

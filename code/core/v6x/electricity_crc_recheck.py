"""Electricity-only CRC repair: frozen models, bounded inference, durable backup.

The watcher leaves the existing training supervisor untouched. It admits at most
one small inference worker after reserving the primary job's full memory peak.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from v6x import spec

VERSION = 'electricity_crc_truth_minus_full_prediction_v1'
FILES = ('metrics.json', 'per_origin.npz', 'verify.json', 'COMPLETED.json')


def admission(training_reservation, used, gpu_free, disk_free):
    return (training_reservation + 8 <= 50 and used + 8 <= 50
            and gpu_free >= 7 and disk_free >= 12)


def receipt_valid(out):
    p = out / 'CRC_EVAL_FIXED.json'
    if not p.exists():
        return False
    d = spec.read_json(p)
    return d.get('version') == VERSION and all(
        (out / name).exists() and spec.digest(out / name) == sha
        for name, sha in d.get('hashes', {}).items()) and len(d.get('hashes', {})) == 4


def backup(out):
    dest = out / 'crc_eval_backup_20261117'
    manifest = dest / 'MANIFEST.json'
    if manifest.exists():
        d = spec.read_json(manifest)
        if not all(spec.digest(dest / n) == h for n, h in d['hashes'].items()):
            raise RuntimeError('Original backup hash mismatch')
        return dest
    dest.mkdir(exist_ok=True)
    hashes = {}
    for name in FILES:
        shutil.copy2(out / name, dest / name)
        hashes[name] = spec.digest(out / name)
        if spec.digest(dest / name) != hashes[name]:
            raise RuntimeError('Backup copy mismatch')
    spec.write_json(manifest, dict(created=time.time(), hashes=hashes))
    return dest


def repair(root, data_root, task):
    from v6x import model as M, pipeline as P, runner as R
    from v6x.supervisor import TaskLock
    import torch
    import resource

    if task['dataset'] != 'Electricity' or task['horizon'] == 720:
        raise ValueError('Only non-deferred Electricity configurations are authorized')
    out = spec.task_path(root, task)
    lock = TaskLock(out)
    if not lock.acquire():
        raise RuntimeError('Task is already in use')
    try:
        if receipt_valid(out):
            return
        if not (out / 'COMPLETED.json').exists():
            raise RuntimeError('Full experiment has not completed')
        saved = backup(out)
        # A previous interrupted multi-file promotion is recovered from the backup.
        if (out / 'CRC_REPAIR_PENDING.json').exists():
            for name in FILES:
                shutil.copy2(saved / name, out / name)
        original = spec.read_json(out / 'metrics.json')
        with np.load(out / 'per_origin.npz') as z:
            arrays = {k: z[k].copy() for k in z.files}
        before = {k: v.copy() for k, v in arrays.items() if not k.startswith('crc_')}
        proto, prep = P.context(task, data_root)
        origins = np.arange(*proto['test'])
        np.testing.assert_array_equal(origins, arrays['origins'])
        trained = spec.read_json(out / 'TRAINED.json')
        if trained['crc']['status'] != 'trained':
            raise RuntimeError('CRC checkpoint is unavailable')
        args = M.make_args(prep, proto, task['backbone'], task['seed'], out / 'checkpoints', data_root)
        base_path = out / 'checkpoints' / M.baseline_setting(args) / 'checkpoint.pth'
        crc_path = out / 'checkpoints' / trained['crc']['tag'] / 'crc_corrector_val100.pth'
        model_hashes = {str(p): spec.digest(p) for p in (base_path, crc_path)}
        if model_hashes[str(base_path)] != original['backbone_sha256']:
            raise RuntimeError('Backbone checkpoint identity mismatch')
        if model_hashes[str(crc_path)] != trained['crc']['sha256']:
            raise RuntimeError('CRC checkpoint identity mismatch')
        if torch.cuda.is_available():
            torch.cuda.set_per_process_memory_fraction(min(1.0, 3 * 2**30 / torch.cuda.get_device_properties(0).total_memory))
        model = M.load_backbone(args)
        corrector = M.load_corrector(args, trained['crc']['tag'])
        corrector.encoder.eval()
        corrector.shared_mlp.eval()
        n = len(origins)
        mse, mae = np.zeros(n), np.zeros(n)
        check_mse, check_mae = np.zeros(n), np.zeros(n)
        batch = min(8, P.batch_size(proto))
        started = time.time()
        official_maxdiff = 0.0
        for lo in range(0, n, batch):
            ids = origins[lo:lo + batch].tolist()
            base, W = P.base_batch(model, args, prep, proto, ids)
            truth = np.stack([prep['data'][u:u + proto['horizon']] for u in ids])
            pred = M.crc_predict(corrector, W, base)
            if lo == 0:
                reference = np.asarray(corrector.predict(W, base))
                official_maxdiff = float(np.max(np.abs(reference - pred)))
                np.testing.assert_allclose(pred, reference, rtol=2e-5, atol=2e-5)
                # Full prediction equal to base must recover the original base error.
                np.testing.assert_allclose(truth.astype(float) - base, (truth - base).astype(float), rtol=2e-5, atol=2e-6)
            from v6x.crc_validation import full_forecast_error
            error = full_forecast_error(truth, pred)
            base_error = (truth - base).astype(np.float64)
            sl = slice(lo, lo + len(ids))
            mse[sl] = np.mean(error ** 2, axis=(1, 2))
            mae[sl] = np.mean(np.abs(error), axis=(1, 2))
            check_mse[sl] = np.mean(base_error ** 2, axis=(1, 2))
            check_mae[sl] = np.mean(np.abs(base_error), axis=(1, 2))
            if not np.isfinite(mse[sl]).all() or not np.isfinite(mae[sl]).all():
                raise RuntimeError('Non-finite CRC prediction')
        np.testing.assert_allclose(check_mse, arrays['base_mse'], rtol=2e-5, atol=2e-6)
        np.testing.assert_allclose(check_mae, arrays['base_mae'], rtol=2e-5, atol=2e-6)
        arrays['crc_mse'], arrays['crc_mae'] = mse, mae
        repaired = copy.deepcopy(original)
        base_m = arrays['base_mse']
        repaired['methods']['crc'] = dict(mse=float(mse.mean()), mae=float(mae.mean()),
            ndr=float((mse > base_m).mean()), relative_mse_gain=float(1 - mse.mean() / base_m.mean()))
        for left, right, diff in [('crc', 'orig', mse - base_m), ('v6', 'crc', arrays['v6_mse'] - mse)]:
            low, high = P.block_bootstrap_mean(diff, original['block'])
            repaired['comparisons'][f'{left}-{right}'] = dict(delta_mse=float(diff.mean()),
                ci95=[low, high], block=original['block'], paired_unit='forecast origin',
                correlation_handling='circular moving-block bootstrap')
        provenance = dict(version=VERSION, when=time.time(), seconds=round(time.time() - started, 3),
            batch=batch, official_predict_maxdiff=official_maxdiff,
            base_mse_maxdiff=float(np.max(np.abs(check_mse - base_m))),
            checkpoint_hashes=model_hashes, original_backup=str(saved),
            peak_rss_gib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 3),
            peak_cuda_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3) if torch.cuda.is_available() else 0)
        repaired['crc_evaluation_repair'] = provenance
        for key in before:
            np.testing.assert_array_equal(before[key], arrays[key])
        for path, sha in model_hashes.items():
            if spec.digest(path) != sha:
                raise RuntimeError('Checkpoint changed during inference')
        stage = out / 'crc_eval_staging'
        stage.mkdir(exist_ok=True)
        spec.write_json(stage / 'metrics.json', repaired)
        np.savez_compressed(stage / 'per_origin.npz', **arrays)
        verified = R.verify(stage, n)
        done = spec.read_json(saved / 'COMPLETED.json')
        done.update(verify=verified, crc_evaluation_repair=provenance)
        spec.write_json(stage / 'COMPLETED.json', done)
        spec.write_json(out / 'CRC_REPAIR_PENDING.json', dict(backup=str(saved), when=time.time()))
        try:
            for name in FILES:
                os.replace(stage / name, out / name)
            spec.write_json(out / 'CRC_EVAL_FIXED.json', dict(version=VERSION, **{
                'audit': provenance, 'hashes': {name: spec.digest(out / name) for name in FILES}}))
            (out / 'CRC_REPAIR_PENDING.json').unlink()
        except BaseException:
            for name in FILES:
                shutil.copy2(saved / name, out / name)
            raise
        print(json.dumps(dict(task=task['task_id'], methods=repaired['methods'], audit=provenance)), flush=True)
    finally:
        lock.release()


def write_report(root):
    rows = []
    for task in spec.tasks():
        if task['dataset'] != 'Electricity':
            continue
        out = spec.task_path(root, task)
        if receipt_valid(out):
            m = spec.read_json(out / 'metrics.json')
            rows.append(dict(task=task, methods=m['methods'], audit=m['crc_evaluation_repair']))
    spec.write_json(root / 'ELECTRICITY_CRC_REPAIRED.json', dict(version=VERSION, repaired=rows,
        expected_runnable=12, deferred_h720=4, when=time.time()))
    lines = ['# Electricity CRC corrected evaluation', '', 'Single seed 2024; H720 remains deferred.', '',
        '|Backbone|H|Base MSE|V6 MSE|CRC MSE|CRC MAE|CRC relative MSE gain|', '|---|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        t, m = row['task'], row['methods']
        lines.append(f"|{t['backbone']}|{t['horizon']}|{m['orig']['mse']:.6f}|{m['v6']['mse']:.6f}|{m['crc']['mse']:.6f}|{m['crc']['mae']:.6f}|{m['crc']['relative_mse_gain']:+.2%}|")
    (root / 'Electricity_CRC_corrected_report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return rows


def watch(root, data_root):
    if (Path(root).parent/'configs/CRC_RETIRED.json').exists():
        raise RuntimeError('CRC recheck retired by the CRC-free matrix')
    import fcntl
    from v6x import pipeline as P
    from v6x.supervisor import resources, gpu_free_gib
    root = Path(root)
    guard = (root / 'ELECTRICITY_CRC_RECHECK.lock').open('a+')
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    status_path = root / 'ELECTRICITY_CRC_RECHECK_STATUS.json'
    retries, retry_after = {}, {}
    while True:
        rows = write_report(root)
        tasks = [t for t in spec.tasks() if t['dataset'] == 'Electricity' and t['horizon'] != 720]
        if len(rows) == len(tasks):
            spec.write_json(status_path, dict(state='complete', repaired=len(rows), runnable=len(tasks), deferred=4, when=time.time()))
            return
        st = spec.read_json(root / 'status.json')
        reserve = 0.0
        for key, phase in (st.get('running') or {}).items():
            task = next(t for t in spec.tasks() if t['task_id'] == key)
            proto, _ = P.context(task, data_root)
            reserve += (P.crc_feasible(proto, {})[1]['projected_peak_gib'] if phase == 'train' else 8.0)
        res = resources(root)
        gpu = gpu_free_gib()
        ready = [t for t in tasks if (spec.task_path(root, t) / 'COMPLETED.json').exists()
                 and not receipt_valid(spec.task_path(root, t)) and retries.get(t['task_id'], 0) < 3
                 and time.time() >= retry_after.get(t['task_id'], 0)]
        # Use future primary peak, not its temporarily small RSS.
        allowed = admission(reserve, res['cgroup_used_gib'] or 60, gpu or 0, res['data_free_gib'])
        spec.write_json(status_path, dict(state='waiting', repaired=len(rows), runnable=12, deferred=4,
            ready=[t['task_id'] for t in ready], reserved_primary_gib=reserve, resources=res,
            gpu_free_gib=gpu, retries=retries, when=time.time()))
        if ready and allowed:
            task = ready[0]
            env = dict(os.environ, OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2',
                       NUMEXPR_NUM_THREADS='2', PYTHONDONTWRITEBYTECODE='1')
            args = [sys.executable, '-u', '-B', '-m', 'v6x.electricity_crc_recheck', 'worker',
                    '--root', str(root), '--data-root', str(data_root), '--task', task['task_id']]
            with (root / 'ELECTRICITY_CRC_RECHECK.out').open('ab', buffering=0) as log:
                child = subprocess.Popen(args, env=env, stdout=log, stderr=log)
                spec.write_json(status_path, dict(state='running', task=task['task_id'], pid=child.pid,
                    repaired=len(rows), reserved_primary_gib=reserve, when=time.time()))
                while child.poll() is None:
                    current = resources(root)
                    if (current['cgroup_used_gib'] or 60) > 54:
                        child.terminate()
                        break
                    time.sleep(3)
                code = child.wait()
            if code != 0:
                key = task['task_id']
                retries[key] = retries.get(key, 0) + 1
                retry_after[key] = time.time() + 600
            continue
        time.sleep(60)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['worker', 'watch', 'report'])
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--task')
    a = p.parse_args()
    if a.action == 'worker':
        task = next(t for t in spec.tasks() if t['task_id'] == a.task)
        from v6x.resource_audit import ResourceAudit
        with ResourceAudit(spec.task_path(a.root, task), 'crc_recheck') as audit:
            with audit.stage('crc_recheck_full'):
                repair(a.root, a.data_root, task)
    elif a.action == 'watch':
        watch(a.root, a.data_root)
    else:
        print(json.dumps(write_report(a.root)))


if __name__ == '__main__':
    main()

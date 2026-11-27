import json
from inspect import getsource
from unittest.mock import patch
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from v65 import benchmark_runner as runner, benchmark_tsfm as tsfm

ROOT = Path(os.environ['BENCHMARK_ROOT'])
RUN = Path(__file__).resolve().parent
AUDIT = RUN.parent/'availability_audit_20261124'
SOURCES = ROOT.parent/'run_v6matrix_20261118_v1'
DATA = ROOT.parent/'data'
SCRATCH = RUN/'scratch'
RESERVE = 5 * 2**30


def read(path):
    return json.loads(path.read_bytes())


def save(path, payload):
    tmp = path.with_suffix(path.suffix + '.partial')
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def references():
    rows = read(AUDIT/'original_reference_inventory_144.json')['records']
    return {r['task_id']: Path(r['original_result_path']) for r in rows}


def export(task_id):
    reference_path = references()[task_id]
    doc = read(reference_path)
    task, protocol, meta = doc['task'], doc['protocol'], doc['forecast']
    work = SCRATCH/task_id
    work.mkdir(parents=True, exist_ok=True)
    forecast = work/'forecast.npy'
    series_path = work/'series.npy'
    receipt = work/'READY.json'
    digest = runner.historical.digest
    if receipt.is_file():
        ready = read(receipt)
        if (forecast.is_file() and forecast.stat().st_size == ready['cache_bytes'] and series_path.is_file()
                and ready['reference_sha256'] == digest(reference_path)):
            print('Reusing this run’s completed cache:', task_id, flush=True)
            return
        raise RuntimeError(f'Incomplete previously committed cache: {work}')
    if forecast.exists():
        forecast.unlink()
    dtype = np.dtype(doc['runtime']['forecast_dtype']).type
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable in the verified runner environment')
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    print('Generate', task_id, np.dtype(dtype).name, flush=True)
    if task['dataset'] == 'Electricity':
        raise ValueError('Electricity is outside the fast60 experiment')
    origin_batch = max(2, int(os.getenv('ABLATION_ORIGIN_BATCH', '64')))
    if task['track'] == 'A':
        from v65 import benchmark_replay
        old = 'batch_size = min(original_batch_size, 32) if originwise_fft else original_batch_size'
        target = int(os.getenv('ABLATION_SUPERVISED_BATCH', '256'))
        text = getsource(benchmark_replay.export)
        if text.count(old) != 1:
            raise RuntimeError('Supervised batch-size override site changed')
        namespace = vars(benchmark_replay).copy()
        exec(compile(text.replace(old, f'batch_size = {target}'), namespace['__file__'], 'exec'), namespace)
        cache, p, produced = namespace['export'](task, forecast, dtype, source_root=SOURCES,
                                                 data_root=DATA, device='cuda:0', disk_reserve_bytes=RESERVE)
        produced['batch_policy'] = 'large-batch inference, with origin-wise FFT on TimesNet'
        series = cache.data
        cache.pred._mmap.close()
    else:
        family = task['family']
        series, p, dataset_meta = tsfm.load_dataset(DATA, task['dataset'], task['horizon'])
        if dataset_meta['csv_sha256'] != meta['dataset']['csv_sha256']:
            raise RuntimeError('Track B CSV differs from the original archive')
        channels = p['channels']
        weights = ROOT/'weights'/('chronos-2' if family == 'chronos' else 'timesfm-3.0-pytorch')
        model_batch = origin_batch * channels if family == 'chronos' else origin_batch
        forecaster = tsfm.load_forecaster(weights, 'cuda:0', task['horizon'], family=family,
                                          context_length=512, batch_size=model_batch, local_files_only=True)
        audit = {'status': 'see_the_single_config_checkpoint_audit'}
        with patch.object(tsfm, '_causality_check', return_value=audit):
            produced = tsfm.export_predictions(series, p, forecaster, forecast, dtype=dtype, origin_batch=origin_batch,
                                               channel_batch=channels, disk_reserve_bytes=RESERVE)
        produced['dataset'] = dataset_meta
        produced['archived_channel_batch'] = meta.get('channel_batch')
    if p != protocol:
        raise RuntimeError(f'Original and new F/C/P/Test protocol differ: {task_id}')
    np.save(series_path, series, allow_pickle=False)
    save(receipt, {'task': task, 'protocol': p, 'reference_path': str(reference_path),
                   'reference_sha256': digest(reference_path), 'forecast_sha256': digest(forecast),
                   'series_sha256': digest(series_path), 'cache_bytes': forecast.stat().st_size,
                   'forecast_metadata': produced})
    print('Cache ready', task_id, forecast.stat().st_size, flush=True)


if __name__ == '__main__':
    export(sys.argv[1])


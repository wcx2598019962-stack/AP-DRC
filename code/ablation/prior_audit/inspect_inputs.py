import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

benchmark, staging, output = (Path(arg).resolve() for arg in sys.argv[1:])
sys.path.insert(0, str(benchmark / 'code'))
from v65 import benchmark_suite as suite
from v65.replay import SharedV65Calibrator, origins
from v6matrix.cache import ArrayCache


def load(path):
    return json.loads(path.read_bytes())


def save(name, data):
    path = output / name
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


methods = {'AP-DRC (Full)': 'Shared V6.5 (delta)', 'Offline Ridge': 'Offline Ridge',
           'Online Ridge Raw': 'V6.5 Raw', 'Delta-Fixed': 'V6.5 Delta-Fixed', 'Total-Shrink': 'Total-Shrink'}
threshold = 1e-6
expected = {}
for track, datasets, backbones, seeds in (
    ('A', ('ETTh1', 'ETTh2', 'ETTm1', 'ETTm2', 'Weather'), ('PatchTST', 'TimeXer', 'TimesNet', 'DLinear'), (2024, 2025, 2026)),
    ('B', ('ETTh1', 'ETTh2', 'ETTm1', 'ETTm2', 'Weather', 'Electricity'), ('timesfm', 'chronos'), (None,)),
):
    for dataset in datasets:
        for backbone in backbones:
            for horizon in (336, 720):
                for seed in seeds:
                    suffix = f'__s{seed}' if seed is not None else ''
                    key = f'{dataset}__{backbone}__H{horizon}{suffix}'
                    expected[key] = track, dataset, backbone, horizon, seed

save('progress.json', {'stage': 'inventory', 'expected_settings': len(expected)})
records = {}
for path in (benchmark / 'TrackA' / 'tasks').glob('*/RESULT.json'):
    if path.parent.name in expected:
        records[path.parent.name] = path
for path in sorted(benchmark.rglob('RESULT.json')):
    task = path.parent.name
    if task in expected and expected[task][0] == 'B' and task not in records:
        preferred = benchmark / 'TrackB' / 'tasks' / task / 'RESULT.json'
        records[task] = preferred if preferred.is_file() else path

entries, exact = {}, {}
sizes = {}
for key, record in sorted(records.items()):
    doc = load(record)
    rt = doc.get('runtime', {})
    size = rt.get('peak_temporary_prediction_bytes')
    if size:
        sizes.setdefault(size, []).append(key)
    entries[key] = {'track': expected[key][0], 'reference': str(record),
                    'cache_bytes': size, 'official_prediction_sha256': doc.get('forecast', {}).get('predictions_sha256'),
                    'archived_metric_names': list(doc['methods']), 'official_frozen_cache': None}

candidates = []
seen_paths = set()
for root in ('./data', './artifacts', '/tmp'):
    for directory, _, names in os.walk(root):
        for name in names:
            p = Path(directory) / name
            if p in seen_paths or p.is_symlink():
                continue
            seen_paths.add(p)
            try:
                match = sizes.get(p.stat().st_size, [])
            except FileNotFoundError:
                continue
            if match:
                digest = sha(p)
                matches = [k for k in match if entries[k]['official_prediction_sha256'] == digest]
                for k in matches:
                    entries[k]['official_frozen_cache'] = str(p)
                    exact[k] = str(p)
                candidates.append({'path': str(p), 'sha256': digest, 'matching_size': match, 'matching_original_sha256': matches})

base_report = {'status': 'blocked', 'parity_gate_passed': False, 'numeric_tolerance_strictly_less_than': threshold,
               'formal_ablation_started': False, 'zero_leakage': {'status': 'pending_baseline_gate'},
               'expected_counts': {'A': 120, 'B': 24},
               'reference_counts': {t: sum(expected[k][0] == t for k in records) for t in ('A', 'B')},
               'missing_remote_references': sorted(set(expected) - set(records)),
               'reference_method_name_mapping': methods, 'verified_original_cache_count': len(exact),
               'exact_cache_matches': exact, 'same_size_candidates': candidates,
               'settings': entries, 'candidate_replay_checks': {}}
save('audit_parity_and_zero_leakage.json', base_report)
print('Inventory: reference counts', base_report['reference_counts'], 'verified original frozen caches', len(exact), flush=True)


def compare(method, observed, reference):
    metrics = {key: {'observed': float(x), 'original': float(reference[key]),
                     'abs_diff': abs(float(x) - float(reference[key]))}
               for key, x in zip(('mse', 'mae'), observed, strict=True)}
    return {'method': method, 'metrics': metrics, 'numeric_pass': all(m['abs_diff'] < threshold for m in metrics.values())}


for horizon in (336, 720):
    key = f'ETTh1__PatchTST__H{horizon}__s2024'
    candidate = staging / key
    if key not in records or not (candidate / 'forecast.npy').is_file():
        continue
    save('progress.json', {'stage': 'compare_saved_candidate', 'task_id': key})
    print('Checking existing candidate', key, flush=True)
    reference = load(records[key])
    p = reference['protocol']
    check = {'data_source': str(candidate), 'method_checks': {}, 'eligible_for_formal_replay': key in exact}
    try:
        preds = np.load(candidate / 'forecast.npy', mmap_mode='r', allow_pickle=False)
        data = np.load(candidate / 'series.npy', mmap_mode='r', allow_pickle=False)
        actual_digest = sha(candidate / 'forecast.npy')
        check.update(original_prediction_sha256=entries[key]['official_prediction_sha256'], candidate_sha256=actual_digest,
                     byte_identical=(actual_digest == entries[key]['official_prediction_sha256']),
                     source_metadata=load(candidate / 'manifest.json').get('forecast', {}).get('source'),
                     normalized_series_byte_match=sha(candidate / 'series.npy') == reference['forecast']['normalized_series_sha256'])
        if not check['normalized_series_byte_match'] or p != load(candidate / 'manifest.json')['protocol']:
            raise ValueError('Normalized series or protocol identity differs')
        cache = ArrayCache(data, preds, p['seq_len'], horizon)
        cache.path = candidate / 'forecast.npy'
        cache = suite._working_cache(cache)
        test = origins(p, 'test')
        result = np.array([suite._loss(data[t:t+horizon], cache.base(t)) for t in test]).mean(axis=0)
        check['method_checks']['Base'] = compare('Base', result, reference['methods']['Base'])
        if not check['method_checks']['Base']['numeric_pass']:
            check['status'] = 'base_numeric_parity_failed'
        else:
            check['status'] = 'diagnostic_replay_running'
        base_report['candidate_replay_checks'][key] = check
        save('audit_parity_and_zero_leakage.json', base_report)
        print('Base:', check['method_checks']['Base'], flush=True)
        if check['status'] == 'diagnostic_replay_running':
            offline, _, _ = suite.evaluate_legacy(cache, p, offline_only=True)
            check['method_checks']['Offline Ridge'] = compare('Offline Ridge', offline['Offline Ridge'].mean(axis=0), reference['methods']['Offline Ridge'])
            replay = SharedV65Calibrator(cache, p)
            selection = {}
            stream = suite._v65(replay, replay.prepare(), int(test[-1]) + 1, selection)
            next(stream)
            losses = np.array([[suite._loss(data[t:t+horizon], prediction) for prediction in next(stream)] for t in test]).mean(axis=0)
            stream.close()
            for name, loss in zip(('Online Ridge Raw', 'Delta-Fixed', 'AP-DRC (Full)'), losses, strict=True):
                check['method_checks'][name] = compare(name, loss, reference['methods'][methods[name]])
            check['status'] = 'diagnostic_replay_complete'
        check['total_shrink_reference_available_under_explicit_name'] = 'Total-Shrink' in reference['methods']
    except Exception as error:
        check['status'] = 'candidate_check_error'
        check['error'] = f'{type(error).__name__}: {error}'
    base_report['candidate_replay_checks'][key] = check
    save('audit_parity_and_zero_leakage.json', base_report)
    print(key, check['status'], 'byte_identical', check.get('byte_identical'), flush=True)

save('progress.json', {'stage': 'finished', 'parity_gate_passed': False, 'formal_ablation_started': False})
(output / 'INPUT_AUDIT_DONE.flag').write_text('Input audit finished. Formal experiment gate remains closed.\n')
print('Input audit finished. Formal parity gate remains closed.', flush=True)


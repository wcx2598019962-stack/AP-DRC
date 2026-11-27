import csv
import hashlib
import json
import os
import shutil
import sys
import tarfile
from collections import defaultdict
from pathlib import Path

import numpy as np

LEGACY_METHODS_14 = ('base', 'offline', 'offline_aligned', 'raw', 'no_covshrink', 'iid_homoscedastic',
                     'no_histbias', 'delta_fixed', 'level1', 'channel_budget', 'no_block', 'no_prior',
                     'total_shrink', 'full')
METHODS = ('base', 'offline', 'offline_aligned', 'raw', 'no_covshrink', 'iid_homoscedastic',
           'iid_homoscedastic_no_histbias', 'no_histbias', 'delta_fixed', 'level1', 'channel_budget',
           'no_block', 'no_prior', 'total_shrink', 'full')
LABELS = {
    'base': 'Base',
    'offline': 'Offline Ridge',
    'offline_aligned': 'Offline Ridge (Aligned alpha-grid)',
    'raw': 'Online Ridge Raw',
    'no_covshrink': 'w/o CovShrinkage (eta=0)',
    'iid_homoscedastic': 'w/o ClusteredHAC (iid Homoscedastic)',
    'iid_homoscedastic_no_histbias': 'w/o ClusteredHAC & HistBias (Naive iid)',
    'no_histbias': 'w/o HistBias',
    'delta_fixed': 'Delta-Fixed',
    'level1': 'w/o PathBudget (Level-1 Only)',
    'channel_budget': 'Channel-wise PathBudget',
    'no_block': 'w/o BlockMaturity',
    'no_prior': 'w/o PriorAnchor',
    'total_shrink': 'Total-Shrink',
    'full': 'AP-DRC (Full)',
}
# In legacy 14-method task archives, `iid_homoscedastic` was evaluated as sqrt(max(iid, 0) + eps)
# without + bias (i.e. removing both ClusteredHAC and HistBias). Label it unambiguously.
LEGACY_14_LABELS = dict(LABELS, iid_homoscedastic='w/o ClusteredHAC & HistBias (Naive iid)')

STATS_SEED = 20261124
DATASETS = ('ETTh1', 'ETTh2', 'ETTm1', 'ETTm2', 'Weather', 'Electricity')

HERE = Path(__file__).resolve().parent
REMOTE_MODE = 'BENCHMARK_ROOT' in os.environ and (HERE.parent / 'availability_audit_20261124').is_dir()
if REMOTE_MODE:
    RUN = HERE
    AUDIT = RUN.parent / 'availability_audit_20261124'
    OUT = RUN / 'kdd_ablation_H336_720_results'
else:
    OUT = HERE.parent if HERE.name == 'reproduction' else HERE
    RUN = OUT
    AUDIT = OUT / 'prior_audit'


def read(path):
    return json.loads(Path(path).read_bytes())


def save(path, payload):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.partial')
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def references():
    rows = read(AUDIT / 'original_reference_inventory_144.json')['records']
    return {r['task_id']: Path(r['original_result_path']) for r in rows}


TASKS = references()


def digest(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def csv_file(path, rows):
    path = Path(path)
    rows = list(rows)
    if not rows:
        return
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def _locate_task_metrics(key):
    candidates = [
        OUT / 'tasks' / key / 'metrics.json',
        OUT.parent / 'track a' / 'tasks' / key / 'metrics.json',
        OUT.parent / 'track b' / 'tasks' / key / 'metrics.json',
    ]
    return next((c for c in candidates if c.is_file()), None)


def _active_methods_and_labels(data):
    method_sets = {frozenset(x['method'] for x in r['metrics']) for r in data}
    if len(method_sets) != 1:
        raise RuntimeError(f'Inconsistent method sets across tasks: {method_sets}')
    present = next(iter(method_sets))
    if present == frozenset(METHODS):
        return METHODS, LABELS, '15_orthogonal_and_naive_iid'
    if present == frozenset(LEGACY_METHODS_14):
        return LEGACY_METHODS_14, LEGACY_14_LABELS, '14_legacy_iid_no_histbias'
    raise RuntimeError(f'Unexpected method set in task records: {sorted(present)}')


def records(track=None, *, revalidate=False):
    valid_sets = (set(METHODS), set(LEGACY_METHODS_14))
    for key in TASKS:
        p = _locate_task_metrics(key)
        if p is None:
            continue
        r = read(p)
        if track is not None and r['task']['track'] != track:
            continue
        mset = {x['method'] for x in r['metrics']}
        if r['task']['task_id'] != key or mset not in valid_sets or len(r['metrics']) != len(mset):
            raise RuntimeError(f'Invalid result identity or method coverage: {key}')
        cache_hash = r['forecast_receipt']['forecast_sha256']
        if any(row['forecast_sha256'] != cache_hash for row in r['metrics']):
            raise RuntimeError(f'Invalid same-cache pairing: {key}')
        if revalidate:
            loss = p.with_name('paired_origin_losses.npz')
            if digest(loss) != r['paired_npz_sha256']:
                raise RuntimeError(f'Loss SHA-256 mismatch: {key}')
            with np.load(loss, allow_pickle=False) as z:
                if set(z.files) != {*mset, 'origins'} or not np.all(np.diff(z['origins']) == 1):
                    raise RuntimeError(f'Invalid paired archive: {key}')
                for row in r['metrics']:
                    series = z[row['method']]
                    if (series.shape != (len(z['origins']), 2) or not np.isfinite(series).all()
                            or not np.allclose(series.mean(axis=0), [row['mse'], row['mae']], rtol=0., atol=1e-15)):
                        raise RuntimeError(f'Invalid paired loss and metric equality: {key}, {row["method"]}')
        yield r


def meta(d):
    t = d['task']
    return {key: t[key] for key in ('task_id', 'track', 'dataset', 'backbone', 'horizon', 'seed')}


def _bh_adjust(group, out_field):
    smallest = 1.
    n = len(group)
    for i, row in reversed(list(enumerate(sorted(group, key=lambda r: r['p']), 1))):
        smallest = min(smallest, n * row['p'] / i)
        row[out_field] = smallest


def bh(rows):
    """Apply Benjamini-Hochberg FDR within pre-specified (track, horizon, method, reference, loss) families,
    while also recording track-pooled q_track_pooled and directional significance status."""
    by_horizon = defaultdict(list)
    by_track = defaultdict(list)
    for row in rows:
        row['q'] = None
        row['q_track_pooled'] = None
        row['bh_group'] = f"{row['track']}__H{row['horizon']}__{row['method']}__vs__{row['reference']}__{row['loss']}"
        row['bh_group_size'] = 0
        row['sig_direction'] = 'na'
        if row['p'] is not None:
            by_horizon[(row['track'], row['horizon'], row['method'], row['reference'], row['loss'])].append(row)
            by_track[(row['track'], row['method'], row['reference'], row['loss'])].append(row)
    for group in by_horizon.values():
        _bh_adjust(group, 'q')
        for row in group:
            row['bh_group_size'] = len(group)
            diff = row['mean_loss_ref_minus_method']
            if row['q'] < .05 and diff > 0.:
                row['sig_direction'] = 'better'
            elif row['q'] < .05 and diff < 0.:
                row['sig_direction'] = 'worse'
            else:
                row['sig_direction'] = 'ns'
    for group in by_track.values():
        _bh_adjust(group, 'q_track_pooled')


def bootstrap(records_in_view, method, ref, metric):
    clusters = defaultdict(list)
    for r in records_in_view:
        t = r['task']
        metrics = {m['method']: m[metric] for m in r['metrics']}
        clusters[t['dataset'], t['backbone'], t['horizon']].append(100 * (metrics[ref] - metrics[method]) / metrics[ref])
    group_means = np.array([np.mean(values) for _, values in sorted(clusters.items())])
    if not len(group_means):
        raise ValueError('Bootstrap needs at least one paired task')
    ids = np.random.default_rng(STATS_SEED).integers(len(group_means), size=(10000, len(group_means)))
    return np.quantile(group_means[ids].mean(axis=1), [.025, .975]).tolist()


def selected_views(data):
    aa = [r for r in data if r['task']['track'] == 'A']
    bb = [r for r in data if r['task']['track'] == 'B']
    if aa:
        yield 'Track A All Long-Horizon', aa
        for h in (336, 720):
            if (sub_h := [r for r in aa if r['task']['horizon'] == h]):
                yield f'Track A H={h}', sub_h
    if bb:
        yield 'Track B All Long-Horizon', bb
        for h in (336, 720):
            if (sub_h := [r for r in bb if r['task']['horizon'] == h]):
                yield f'Track B H={h}', sub_h
    for family, label in (('timesfm', 'TimesFM 3.0'), ('chronos', 'Chronos-2')):
        if (subset := [r for r in bb if r['task'].get('family') == family]):
            yield 'Track B ' + label, subset
    if (subset := [r for r in bb if r['task']['dataset'] == 'Electricity']):
        yield 'High-Dim Electricity', subset
    if (subset := [r for r in aa if r['task']['dataset'] in ('ETTh2', 'ETTm2') and r['task']['backbone'] == 'DLinear']):
        yield 'Track A Drift Subset', subset


def aggregate(data, tests, active_methods, active_labels):
    comparison = {(r['task_id'], r['method'], r['reference'], r['loss']): r for r in tests}
    summary, ci_rows = [], []
    for view, records_in_view in selected_views(data):
        for method in active_methods:
            get = lambda r: {m['method']: m for m in r['metrics']}
            tabs = [get(r) for r in records_in_view]
            m = [row[method] for row in tabs]
            mse = np.array([row['mse'] for row in m])
            mae = np.array([row['mae'] for row in m])
            base = np.array([row['base']['mse'] for row in tabs])
            off = np.array([row['offline']['mse'] for row in tabs])
            base_mae = np.array([row['base']['mae'] for row in tabs])
            off_mae = np.array([row['offline']['mae'] for row in tabs])
            seed_values = defaultdict(list)
            for r, row in zip(records_in_view, m, strict=True):
                if r['task']['seed'] is not None:
                    seed_values[r['task']['seed']].append(row)
            seed_mse_gain = [np.mean([x['mse_gain_pct'] for x in group]) for group in seed_values.values()]
            seed_mae_gain = [np.mean([x['mae_gain_pct'] for x in group]) for group in seed_values.values()]

            def discover(reference, loss):
                rows = [comparison.get((r['task']['task_id'], method, reference, loss)) for r in records_in_view]
                valid = [row for row in rows if row is not None and row['q'] is not None]
                sig_better = sum(row['q'] < .05 and row['mean_loss_ref_minus_method'] > 0. for row in valid)
                sig_worse = sum(row['q'] < .05 and row['mean_loss_ref_minus_method'] < 0. for row in valid)
                return sig_better, sig_worse, len(valid)

            result = dict(
                view=view,
                n_settings=len(m),
                method=method,
                method_label=active_labels[method],
                normalized_mse=float(mse.mean()),
                normalized_mae=float(mae.mean()),
                mean_mse_gain_pct=float(np.mean([r['mse_gain_pct'] for r in m])),
                mean_mae_gain_pct=float(np.mean([r['mae_gain_pct'] for r in m])),
                winrate_vs_base_pct=100 * float(np.mean(mse < base)),
                winrate_vs_offline_pct=100 * float(np.mean(mse < off)),
                mae_winrate_vs_base_pct=100 * float(np.mean(mae < base_mae)),
                mae_winrate_vs_offline_pct=100 * float(np.mean(mae < off_mae)),
                ntr_pct=100 * float(np.mean(mse > base)),
                mae_ntr_pct=100 * float(np.mean(mae > base_mae)),
                worst_deg_pct=max(0., 100 * float(np.max((mse - base) / base))),
                cpu_ms_per_origin=float(np.mean([row['cpu_ms_per_origin'] for row in m])),
                mse_gain_seed_std_pct=float(np.std(seed_mse_gain, ddof=1)) if len(seed_mse_gain) > 1 else None,
                mae_gain_seed_std_pct=float(np.std(seed_mae_gain, ddof=1)) if len(seed_mae_gain) > 1 else None,
                seed_count=len(seed_values),
            )
            for ref in ('base', 'full'):
                for metric in ('mse', 'mae'):
                    low, high = bootstrap(records_in_view, method, ref, metric)
                    sig_better, sig_worse, n = discover(ref, metric)
                    result[f'{metric}_ci_low_vs_{ref}_pct'] = low
                    result[f'{metric}_ci_high_vs_{ref}_pct'] = high
                    result[f'{metric}_bh_significant_vs_{ref}'] = sig_better
                    result[f'{metric}_bh_sig_worse_vs_{ref}'] = sig_worse
                    result[f'{metric}_bh_tested_vs_{ref}'] = n
                    ci_rows.append(dict(view=view, method=method, method_label=active_labels[method],
                                        reference=ref, loss=metric, level=.95,
                                        draws=10000, ci_low_pct=low, ci_high_pct=high))
            summary.append(result)
    return summary, ci_rows


def mechanism(data):
    groups = defaultdict(list)
    for r in data:
        t = r['task']
        groups[t['track'], t['dataset'], t['horizon']].extend(r['rank'])
    output = []
    for (track, dataset, h), rows in sorted(groups.items()):
        ns = sum(x['n_origins'] for x in rows)
        positions = sum(x['positions'] for x in rows)
        k_lt_dim = sum(x['k_lt_d'] for x in rows)
        raw = sum(x['raw_near_zero'] for x in rows)
        full = sum(x['full_near_zero'] for x in rows)
        output.append(dict(track=track, dataset=dataset, horizon=h,
                           minimum_k=min(x['k_min'] for x in rows),
                           maximum_k=max(x['k_max'] for x in rows),
                           block_origins=ns, rank_deficient_block_origins=k_lt_dim,
                           rank_deficient_ratio=k_lt_dim / ns, positions=positions,
                           raw_near_zero_count=raw, full_near_zero_count=full,
                           spurious_zero_var_ratio_no_covshrink=raw / positions,
                           near_zero_var_ratio_full=full / positions))
    return output


def _sync_split_track_dirs(summary, ci, tests, details, rank_rows, mech_rows):
    """When organized into local `track a` and `track b` sibling folders, keep them synchronized."""
    for track, folder_name in (('A', 'track a'), ('B', 'track b')):
        tdir = OUT.parent / folder_name
        if not tdir.is_dir():
            continue
        csv_file(tdir / f'per_setting_track{track}_H336_720.csv', (r for r in details if r['track'] == track))
        csv_file(tdir / 'hln_dm_bh_fdr.csv', (r for r in tests if r['track'] == track))
        csv_file(tdir / 'covariance_rank_by_setting_and_block.csv', (r for r in rank_rows if r['track'] == track))
        csv_file(tdir / 'covariance_rank_diagnostics_H336_720.csv', (r for r in mech_rows if r['track'] == track))
        view_prefix = f'Track {track}'
        csv_file(tdir / 'summary_ablation_H336_720.csv',
                 (r for r in summary if r['view'].startswith(view_prefix) or (track == 'B' and r['view'] == 'High-Dim Electricity')))
        csv_file(tdir / 'paired_bootstrap_95ci.csv',
                 (r for r in ci if r['view'].startswith(view_prefix) or (track == 'B' and r['view'] == 'High-Dim Electricity')))


def update_local_sha256_manifest():
    """Recompute sha256sums.txt across OUT and split `track a`/`track b` task directories."""
    manifest = OUT / 'sha256sums.txt'
    entries = []
    for p in sorted(OUT.rglob('*')):
        if p.is_file() and p != manifest and '__pycache__' not in p.parts and p.suffix != '.pyc':
            entries.append((p.relative_to(OUT).as_posix(), digest(p)))
    if not (OUT / 'tasks').is_dir():
        for track, folder_name in (('A', 'track a'), ('B', 'track b')):
            tdir = OUT.parent / folder_name
            per_setting = tdir / f'per_setting_track{track}_H336_720.csv'
            if per_setting.is_file() and not (OUT / per_setting.name).is_file():
                entries.append((per_setting.name, digest(per_setting)))
            tasks_dir = tdir / 'tasks'
            if tasks_dir.is_dir():
                for p in sorted(tasks_dir.rglob('*')):
                    if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc':
                        entries.append((f"tasks/{p.relative_to(tasks_dir).as_posix()}", digest(p)))
    entries.sort(key=lambda item: item[0])
    manifest.write_text('\n'.join(f'{h}  {rel}' for rel, h in entries) + '\n', encoding='ascii')
    return len(entries)


def gather(*, stage=None):
    data = list(records(revalidate=stage is not None))
    if stage == 'trackB':
        data = [r for r in data if r['task']['track'] == 'B']
    counts = {track: sum(r['task']['track'] == track for r in data) for track in ('A', 'B')}
    if stage == 'trackB' and counts != {'A': 0, 'B': 20} or stage == 'all' and counts != {'A': 40, 'B': 20}:
        raise RuntimeError(f'Complete coverage required to publish {stage}: {counts}')
    if not data:
        return counts
    active_methods, active_labels, schema_mode = _active_methods_and_labels(data)
    tests, details, rank_rows = [], [], []
    for r in data:
        item = meta(r)
        tests.extend(dict(item, **row) for row in r['comparisons'])
        for row in r['metrics']:
            params = row['selection']
            details.append({**item, **row, 'method_label': active_labels[row['method']],
                            **{k: params.get(k) for k in ('alpha', 'tau', 'gamma', 'alpha_off', 'kappa', 'budget', 'lambda_delta')},
                            'selection': json.dumps(params, sort_keys=True)})
        rank_rows.extend(dict(item, **row) for row in r['rank'])
    bh(tests)
    lookup = {(x['task_id'], x['method'], x['reference'], x['loss']): x for x in tests}
    for row in details:
        for ref in ('base', 'full'):
            for loss in ('mse', 'mae'):
                match = lookup.get((row['task_id'], row['method'], ref, loss), {})
                for field in ('p', 'q', 'q_track_pooled', 'sig_direction', 'dm_status'):
                    row[f'{loss}_{field}_vs_{ref}'] = match.get(field)
    if (OUT / 'tasks').is_dir() or REMOTE_MODE:
        for track in ('B', 'A'):
            csv_file(OUT / f'per_setting_track{track}_H336_720.csv', (r for r in details if r['track'] == track))
    csv_file(OUT / 'hln_dm_bh_fdr.csv', tests)
    csv_file(OUT / 'covariance_rank_by_setting_and_block.csv', rank_rows)
    m = mechanism(data)
    exposure = read(AUDIT / 'protocol_cluster_exposure.json')['rows']
    exposure = {(r['dataset'], r['horizon']): r for r in exposure if r['variant'] == 'full'}
    for row in m:
        structural = exposure[row['dataset'], row['horizon']]
        row['median_k'] = structural['k_median']
        row['k_le_2_ratio'] = structural['k_le_2_ratio']
        if abs(row['rank_deficient_ratio'] - structural['rank_deficient_ratio_k_lt_d']) > 1e-12:
            raise RuntimeError(f'Cluster count differs from original structural audit: {row}')
    csv_file(OUT / 'covariance_rank_diagnostics_H336_720.csv', m)
    save(OUT / 'covariance_rank_diagnostics_H336_720.json', {
        'rows': m,
        'variance_threshold': 1e-12,
        'parameter_variance_diagnostic_scope': 'quadratic form from fitted raw or shrinkage covariance before bias and additive safety floor',
    })
    summary, ci = aggregate(data, tests, active_methods, active_labels)
    csv_file(OUT / 'summary_ablation_H336_720.csv', summary)
    csv_file(OUT / 'paired_bootstrap_95ci.csv', ci)
    audit = {
        'counts': counts,
        'historic_parity': 'recorded for common methods, with no historical floating-point rejection',
        'all_methods_same_cache': True,
        'methods_per_setting': len(active_methods),
        'method_schema_mode': schema_mode,
        'statistical_scope_notes': {
            'mae_winrate_vs_base_pct': 'strictly compares method MAE < Base MAE (fixed prior Base MSE bug)',
            'bh_fdr_family': '(track, horizon, method, reference, loss) with directional sig_better (mean_loss_ref_minus_method > 0) separated from sig_worse (< 0)',
            'iid_homoscedastic_scope': (
                'Legacy 14-method archive evaluated iid_homoscedastic as sqrt(max(s_res^2 * z^T Q z, 0) + 1e-6 * s^2) '
                '(removing both ClusteredHAC and HistBias), labeled as w/o ClusteredHAC & HistBias (Naive iid). '
                'Updated 15-method evaluate_ablation.py separates orthogonal w/o ClusteredHAC (iid + HistBias) from Naive iid.'
                if schema_mode == '14_legacy_iid_no_histbias'
                else '15-method archive separates orthogonal w/o ClusteredHAC (iid + HistBias) and w/o ClusteredHAC & HistBias (Naive iid).'
            ),
        },
        'perturbation_settings': {},
        'historic_differences': {},
    }
    for r in data:
        key = r['task']['task_id']
        audit['historic_differences'][key] = r['parity']
        if r['perturbation']:
            audit['perturbation_settings'][key] = r['perturbation']
    audit['single_checkpoint_audit_task'] = 'ETTh1__DLinear__H336__s2024'
    if stage == 'all' and 'ETTh1__DLinear__H336__s2024' not in audit['perturbation_settings']:
        raise RuntimeError('Required single-configuration perturbation spot check is incomplete')
    save(OUT / 'audit_parity_and_zero_leakage.json', audit)
    write_tables(summary, counts, stage or 'all', len(active_methods), schema_mode)
    _sync_split_track_dirs(summary, ci, tests, details, rank_rows, m)
    return counts


def write_tables(summary, counts, stage, n_methods, schema_mode):
    iid_note = (
        'Note on covariance baseline: in this 14-method archive, `iid_homoscedastic` uses textbook homoscedastic '
        'variance `sqrt(max(s_res^2 * z^T Q z, 0) + 1e-6 * s^2)` (`w/o ClusteredHAC & HistBias (Naive iid)`).'
        if schema_mode == '14_legacy_iid_no_histbias'
        else 'Orthogonal `w/o ClusteredHAC` retains `HistBias`, while `Naive iid` removes both `ClusteredHAC` and `HistBias`.'
    )
    out = [
        '# AP-DRC long-horizon component ablation',
        '',
        f'Coverage: Track A {counts["A"]}/40, Track B {counts["B"]}/20.',
        f'Status: {stage}. Each completed configuration has {n_methods} paired method records.',
        'Negative transfer and pairwise win rates use strict inequalities against the matched metric (MSE vs Base MSE, MAE vs Base MAE). Gains average configuration-level relative changes.',
        'BH-FDR (`q < 0.05`) is adjusted within `(track, H, method, reference, loss)` families; significant improvements (`Sig+`) and degradations (`Sig-`) are counted separately.',
        'Intervals use 10,000 resamples of paired dataset x backbone x horizon clusters with seeds kept together. CPU time for shared methods includes the coupled replay and is reported equally for those methods.',
        'The formal covariance trigger is the parameter-variance quadratic form before the history term and additive safety floor.',
        iid_note,
        '',
    ]
    tex = [
        r'\begin{tabular}{lrrrrrrr}',
        r'\toprule',
        r'Method & $n$ & MSE & MAE & MSE gain (\%) & NTR (\%) & Sig$^+$ vs Full & Sig$^-$ vs Full \\',
        r'\midrule',
    ]
    for view in dict.fromkeys(r['view'] for r in summary):
        out.extend([
            f'## {view}',
            '',
            '| Method | Settings | MSE | MAE | MSE gain | 95% CI (vs Base) | MAE Win% | NTR | Worst deg | BH Sig (+ / - vs Base) | BH Sig (+ / - vs Full) |',
            '|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|',
        ])
        tex.append(r'\multicolumn{8}{l}{\textbf{' + view + r'}} \\')
        for r in (r for r in summary if r['view'] == view):
            method, n = r['method_label'], r['n_settings']
            mse, mae, gain, ntr = (r[k] for k in ('normalized_mse', 'normalized_mae', 'mean_mse_gain_pct', 'ntr_pct'))
            mae_win = r['mae_winrate_vs_base_pct']
            lo, hi = (r[k] for k in ('mse_ci_low_vs_base_pct', 'mse_ci_high_vs_base_pct'))
            sb_p, sb_m, sb_n = r['mse_bh_significant_vs_base'], r['mse_bh_sig_worse_vs_base'], r['mse_bh_tested_vs_base']
            sf_p, sf_m, sf_n = r['mse_bh_significant_vs_full'], r['mse_bh_sig_worse_vs_full'], r['mse_bh_tested_vs_full']
            out.append(
                f'| {method} | {n} | {mse:.6f} | {mae:.6f} | {gain:.3f}% | [{lo:.3f}, {hi:.3f}] '
                f'| {mae_win:.2f}% | {ntr:.2f}% | {r["worst_deg_pct"]:.2f}% '
                f'| +{sb_p} / -{sb_m} ({sb_n}) | +{sf_p} / -{sf_m} ({sf_n}) |'
            )
            tex.append(
                f'{method} & {n} & {mse:.6f} & {mae:.6f} & {gain:.3f} & {ntr:.2f} & {sf_p} & {sf_m} ' + r'\\'
            )
        out.append('')
        tex.append(r'\midrule')
    tex[-1:] = [r'\bottomrule', r'\end{tabular}']
    (OUT / 'summary_ablation_H336_720.md').write_text('\n'.join(out) + '\n', encoding='utf-8')
    (OUT / 'summary_ablation_H336_720.tex').write_text('\n'.join(tex) + '\n', encoding='utf-8')


def package(stage):
    counts = gather(stage=None if stage == 'partial' else stage)
    if not REMOTE_MODE:
        n_hashed = update_local_sha256_manifest()
        print('Updated local summary tables and sha256sums.txt:', counts, f'({n_hashed} files)', flush=True)
        return OUT / 'sha256sums.txt'
    audit_dest = OUT / 'prior_audit'
    audit_dest.mkdir(exist_ok=True)
    for p in AUDIT.iterdir():
        if p.is_file():
            shutil.copy2(p, audit_dest / p.name)
    repro = OUT / 'reproduction'
    repro.mkdir(exist_ok=True)
    for p in RUN.glob('*.py'):
        shutil.copy2(p, (OUT / 'run_reproduce_ablation.py') if p.name == 'run_reproduce_ablation.py' else repro / p.name)
    manifest = OUT / 'sha256sums.txt'
    marker = OUT / 'DONE.flag'
    if stage == 'all':
        marker.write_text('Validated 60 configurations, paired result files and required perturbation checks.\n', encoding='utf-8')
    hashes = [f'{digest(p)}  {p.relative_to(OUT).as_posix()}' for p in sorted(OUT.rglob('*'))
              if p.is_file() and p != manifest]
    manifest.write_text('\n'.join(hashes) + '\n', encoding='ascii')
    suffix = '' if stage == 'all' else '_trackB_stage' if stage == 'trackB' else '_partial_stage'
    name = 'kdd_ablation_H336_720_results' + suffix + '.tar.gz'
    target = RUN.parent / name
    tmp = target.with_suffix('.partial')
    with tarfile.open(tmp, 'w:gz', compresslevel=1) as archive:
        archive.add(OUT, arcname=OUT.name)
    tmp.replace(target)
    target.with_name(name + '.sha256').write_text(f'{digest(target)}  {name}\n', encoding='ascii')
    print('Packaged', stage, counts, target, flush=True)
    return target


if __name__ == '__main__':
    if len(sys.argv) > 1:
        package(sys.argv[1])
    else:
        counts = gather(stage='all')
        if not REMOTE_MODE:
            update_local_sha256_manifest()
        print(counts, flush=True)

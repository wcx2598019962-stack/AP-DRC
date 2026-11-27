import csv
import json
import os
import sys
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_all_start_methods, get_context
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np
from scipy.special import stdtr
from v65 import benchmark_suite as suite, core, replay
from v6matrix.cache import ArrayCache
from generate_forecast import RUN, SCRATCH, runner, read, save
from shared_replay import new_refresh, update_gate_grid, update_global
from bounded_audit import BoundaryAudit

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
LEGACY_14_LABELS = dict(LABELS, iid_homoscedastic='w/o ClusteredHAC & HistBias (Naive iid)')
COMPONENTS = ('no_covshrink', 'iid_homoscedastic', 'iid_homoscedastic_no_histbias', 'no_histbias')
TOTAL_A = (.1, 1., 10.)
TOTAL_K = (.25, .5, 1., 2., 4.)
TOTAL_B = (.005, .01, .02, .04, .08, .16)


def offline(cache, p, tick):
    legacy, ridge, matrix = suite.legacy, suite.ridge, suite.matrix
    if cache.H % 24 or p['fit'][0] or p['stride'] != 5 or cache.L < 2:
        raise ValueError('Expected the original public-benchmark offline ridge branch')
    cache.protocol = p
    neighbors, _, mean, sd = legacy.preprocess(cache, p)
    test = replay.origins(p, 'test')
    cset = set(replay.origins(p, 'calibration'))
    out = {key: np.empty((len(test), 2)) for key in ('base', 'offline', 'offline_aligned')}
    timing = dict.fromkeys(out, 0.)
    grid = tuple(matrix.ALPHAS)
    if grid != TOTAL_A:
        raise ValueError(f'Original offline alpha grid changed: {grid}')
    alphas = (*grid, 50.)
    scores = dict.fromkeys(alphas, 0.)
    a = b = None
    n = 0
    for t, raw, _ in legacy.feature_frames(cache, int(test[-1]) + 1, neighbors):
        start = process_time()
        x = ridge.standardize(raw, mean, sd)
        if t <= p['fit'][1] - cache.H:
            da, db, count = ridge.moments(x, cache.residual(t, p['fit'][1])[None])
            if a is None:
                a, b = da, db
            else:
                a += da
                b += db
            n += count
        if t == p['calibration'][0]:
            models = {alpha: ridge.solve_ridge(a, b, n, alpha) for alpha in alphas}
        if t in cset:
            e = cache.residual(t, p['calibration'][1])
            for alpha, model in models.items():
                scores[alpha] += float(np.mean((e - ridge.predict(x, model)[0]) ** 2))
        if t == p['calibration'][1]:
            chosen = {'offline': legacy.choose_alpha({k: scores[k] for k in grid}),
                      'offline_aligned': legacy.choose_alpha(scores)}
        if t >= test[0]:
            if t % 512 == 0:
                tick('offline_test', t)
            base = cache.base(t)
            elapsed = process_time() - start
            i = t - test[0]
            truth = cache.data[t:t + cache.H]
            timing['base'] += process_time() - start - elapsed
            out['base'][i] = suite._loss(truth, base)
            for key, alpha in chosen.items():
                clock = process_time()
                model = models[alpha]
                value = base + ridge.predict(x, model)[0]
                timing[key] += elapsed + process_time() - clock
                out[key][i] = suite._loss(truth, value)
    return out, {key: {'alpha': alpha} for key, alpha in chosen.items()}, timing


class SharedCovariance:
    def __init__(self, p, tracked, audit_at):
        self.p = p
        self.tracked = tracked
        self.audit_at = audit_at
        self.models_ticks = 0
        self.near = None
        self.k_samples = []
        self.queue = deque()
        self.policy_origins = set(replay.origins(p, 'policy'))
        self.current = None
        self.fixed_cross = self.fixed_gram = 0.
        self.scores = {m: {(k, b): 0. for k in replay.KAPPAS for b in replay.BUDGETS} for m in (*COMPONENTS, 'channel_budget')}
        self.scores['level1'] = {(k, None): 0. for k in replay.KAPPAS}
        self.boundary = []

    def model(self):
        trace = self
        base_model = replay.MeanModel

        class ObservedModel(base_model):
            def refresh(self, rolling, prior, options, scale, uncertainty):
                if not uncertainty or not trace.tracked:
                    super().refresh(rolling, prior, options, scale, uncertainty)
                    return
                raw, iid = [], []
                def capture(a, b):
                    raw.append(a)
                    iid.append(b)
                with patch.object(replay, 'rolling_solution', new_refresh(replay, capture)):
                    super().refresh(rolling, prior, options, scale, uncertainty)
                self.raw_cov = np.stack(raw)
                self.iid_cov = np.stack(iid)

            def issue(self, t, z, rolling, scale, uncertainty, keep):
                if not uncertainty or not trace.tracked:
                    return super().issue(t, z, rolling, scale, uncertainty, keep)
                h, v = scale.shape
                layout = rolling.layout
                full_proj = np.einsum('bvwd,bvwd->bvw', z @ self.cov[:, 0], z)
                floor = np.einsum('bvwd,bvwd->bvw', z @ self.ridge_floor[:, 0], z)
                floor = floor.transpose(0, 2, 1).reshape(-1, v)[:h]
                var = full_proj.transpose(0, 2, 1).reshape(-1, v)[:h]
                var = var + np.maximum(scale - self.noise[layout.group_index, 0], 0.)*floor
                bias = self.bias[layout.group_index, 0]**2
                eps = 1e-6*scale
                sigma = np.sqrt(np.maximum(var, 0.) + bias + eps).astype(np.float32)
                mu = np.einsum('bvwd,bvd->bvw', z, self.beta[:, 0]).transpose(0, 2, 1).reshape(-1, v)[:h].astype(np.float32)
                if keep:
                    self.issued[t] = mu
                near_needed = t >= trace.p['test'][0]
                if near_needed or t in trace.policy_origins:
                    raw_proj = np.einsum('bvwd,bvwd->bvw', z @ self.raw_cov, z)
                    iid_proj = np.einsum('bvwd,bvwd->bvw', z @ self.iid_cov, z)
                    raw = raw_proj.transpose(0, 2, 1).reshape(-1, v)[:h]
                    iid = iid_proj.transpose(0, 2, 1).reshape(-1, v)[:h]
                    trace.current = {
                        'full': sigma,
                        'no_covshrink': np.sqrt(np.maximum(raw, 0.) + bias + eps).astype(np.float32),
                        'iid_homoscedastic': np.sqrt(np.maximum(iid, 0.) + bias + eps).astype(np.float32),
                        'iid_homoscedastic_no_histbias': np.sqrt(np.maximum(iid, 0.) + eps).astype(np.float32),
                        'no_histbias': np.sqrt(np.maximum(var, 0.) + eps).astype(np.float32),
                    }
                    if t in trace.policy_origins:
                        trace.queue.append(trace.current)
                    if near_needed:
                        ks = self.cluster_count[:, 0].copy()
                        trace.k_samples.append(ks)
                        if trace.near is None:
                            trace.near = np.zeros((len(ks), 4), dtype=np.int64)
                        for index, (lo, hi) in enumerate(layout.slices):
                            width = hi-lo
                            count = v * width
                            trace.near[index] += (np.count_nonzero(raw_proj[index, :, :width] <= 1e-12),
                                                  np.count_nonzero(full_proj[index, :, :width] <= 1e-12),
                                                  count, count if ks[index] < 27 else 0)
                return mu, sigma, float(self.cluster_count[:, 0].mean())

        return ObservedModel

    def policy(self, e, mu, anchor):
        anchor = 0. if anchor is None else anchor
        delta, y = mu-anchor, e-anchor
        self.fixed_cross += np.mean(y*delta)
        self.fixed_gram += np.mean(delta*delta)
        if not self.tracked:
            return
        sigma = self.queue.popleft()
        update_gate_grid(self.scores,y,delta,self.scale,sigma,replay.KAPPAS,replay.BUDGETS)

    def picks(self):
        return {method: min(grid, key=lambda key: (grid[key], -key[0], key[1] or 0.))
                for method, grid in self.scores.items()}

    def diagnostics(self, layout):
        ks = np.asarray(self.k_samples)
        return [dict(lead_first=lo, lead_stop_exclusive=hi, k_min=int(ks[:, i].min()),
                     k_median=float(np.median(ks[:, i])), k_max=int(ks[:, i].max()),
                     k_lt_d=int(np.count_nonzero(ks[:, i] < 27)), n_origins=len(ks),
                     raw_near_zero=int(self.near[i, 0]), full_near_zero=int(self.near[i, 1]),
                     positions=int(self.near[i, 2]), positions_k_lt_d=int(self.near[i, 3]))
                for i, (lo, hi) in enumerate(layout.slices)]



def corrections(rows, trace, picks, lam):
    base, mu, anchor, values, *_ = rows
    anchor = 0. if anchor is None else anchor
    delta = mu - anchor
    forecasts = {'full': base + values['delta'], 'raw': base + mu,
                 'delta_fixed': base + anchor + lam*delta}
    scale = trace.scale
    for method in COMPONENTS:
        forecasts[method] = base + anchor + replay.gate(delta, trace.current[method], scale, *picks[method])[0]
    sigma = trace.current['full']
    for method in ('level1', 'channel_budget'):
        k, budget = picks[method]
        rho = replay.direct_action(delta, sigma, scale, k)
        if budget is not None:
            rho = rho / np.sqrt(1 + np.mean(rho*rho*sigma*sigma/scale, axis=0)/budget)
        forecasts[method] = base + anchor + rho*delta
    return forecasts


class AuditCutoff(Exception):
    pass


def options_for(p, mode):
    maturity = mode not in ('no_block', 'total_shrink')
    return replay.V65Options(use_prior_anchor=mode not in ('no_prior', 'total_shrink'),
                             use_block_maturity=maturity, block_width=24 if maturity else p['horizon'],
                             use_regime_guard=False, shrink_mode='total' if mode == 'total_shrink' else 'delta')


def online(cache, p, mode, tick, audit=None):
    full = mode == 'full'
    trace = SharedCovariance(p, full, audit)
    opts = options_for(p, mode)
    test = replay.origins(p, 'test')
    model = trace.model()
    with patch.object(replay, 'MeanModel', model), \
         patch.object(replay, 'update_shrink_grid', update_global), \
         patch.object(replay, 'KAPPAS', TOTAL_K if mode == 'total_shrink' else replay.KAPPAS), \
         patch.object(replay, 'BUDGETS', TOTAL_B if mode == 'total_shrink' else replay.BUDGETS), \
         patch.object(replay.V6_PROTOCOL, 'ALPHAS', (TOTAL_A if mode == 'total_shrink' else
                                                    replay.ALPHAS if mode == 'no_prior' else replay.V6_PROTOCOL.ALPHAS)):
        engine = replay.SharedV65Calibrator(cache, p, opts)
        if audit is not None:
            audit.install(engine)
        if engine.dims != 27 or engine.flags is not None:
            raise RuntimeError('Unexpected public-benchmark dimensions or flags')
        tick(mode + '_prepare', None)
        prepared = engine.prepare()
        trace.scale = prepared[0].scale
        tick(mode + '_calibrate', None)
        stream = engine._replay_stream(prepared, (opts.shrink_mode,), policy_observer=trace.policy)
        try:
            chosen = next(stream)
            if chosen['gamma'] != 1.:
                raise RuntimeError('Unexpected regime discount')
            grid = np.arange(101)/100
            lam = float(grid[np.argmin(trace.fixed_gram*grid**2-2*trace.fixed_cross*grid)])
            picks = trace.picks() if full else {}
            params = {mode: {k: chosen[k] for k in ('alpha', 'tau', 'gamma', 'alpha_off', 'kappa', 'budget')}}
            if full:
                mean_params = {k: chosen[k] for k in ('alpha', 'tau', 'gamma', 'alpha_off')}
                params.update({key: dict(mean_params, kappa=k, budget=b) for key,(k,b) in picks.items()})
                params['raw'] = mean_params
                params['delta_fixed'] = dict(mean_params, lambda_delta=lam)
            losses = {key: np.empty((len(test), 2)) for key in params}
            timing = dict.fromkeys(params, 0.)
            latency_count = 0
            for i, t in enumerate(test):
                if i % 250 == 0:
                    tick(mode + '_test', int(t))
                start = process_time()
                rows = next(stream)
                compute = process_time() - start
                head = process_time()
                forecasts = corrections(rows, trace, picks, lam) if full else {mode: rows[0] + rows[3][opts.shrink_mode]}
                shared = compute + process_time() - head
                if i:
                    latency_count += 1
                    for key in timing:
                        timing[key] += shared
                for key, array in forecasts.items():
                    losses[key][i] = suite._loss(cache.data[t:t+cache.H], array)
        finally:
            stream.close()
    diag = trace.diagnostics(engine.layout) if full else []
    return losses, params, {key: 1000*value/max(latency_count, 1) for key,value in timing.items()}, diag


def paired(m, r, h):
    d = r-m
    n = len(d)
    avg = float(d.mean())
    if not np.any(d):
        return {'p': 1., 'dm': 0., 'dm_status': 'identical', 'mean_loss_ref_minus_method': avg}
    if n <= h:
        return {'p': None, 'dm': None, 'dm_status': 'insufficient_origins', 'mean_loss_ref_minus_method': avg}
    centered = d-avg
    var = float(centered @ centered) + sum(2*(1-k/h)*float(centered[k:]@centered[:-k]) for k in range(1,h))
    var /= n
    if var <= 0:
        return {'p': None, 'dm': None, 'dm_status': 'nonpositive_long_run_variance', 'mean_loss_ref_minus_method': avg}
    dm = avg/np.sqrt(var/n)*np.sqrt((n-h)*(n-h+1))/n
    return {'p': float(2*stdtr(n-1,-abs(dm))), 'dm': float(dm), 'dm_status': 'ok', 'mean_loss_ref_minus_method': avg}


def worker_stage(task_id, phase, selected_audit):
    work = SCRATCH/task_id
    ready = read(work/'READY.json')
    p = ready['protocol']
    file = work/'forecast.npy'
    raw = np.load(file, mmap_mode='r', allow_pickle=False)
    cache = ArrayCache(np.load(work/'series.npy', allow_pickle=False), raw, p['seq_len'], p['horizon'])
    cache.path = file
    cache = suite._working_cache(cache)

    def tick(stage, origin):
        save(work/f'progress_{phase}.json', {'task_id':task_id,'stage':stage,'origin':origin})
        if origin is None:
            print(task_id,stage,flush=True)

    try:
        if phase == 'offline':
            rows,chosen,accounts = offline(cache,p,tick)
            count = len(replay.origins(p,'test'))
            return rows,chosen,{key:1000*amount/count for key,amount in accounts.items()},[],[]
        auditor = BoundaryAudit(replay,cache,p) if selected_audit and phase in ('full','no_block') else None
        data = online(cache,p,phase,tick,audit=auditor)
        checks = [] if auditor is None else [dict(row, replay=phase) for row in auditor.checks]
        return (*data,checks)
    finally:
        raw._mmap.close()


def evaluate(task_id, selected_audit):
    work = SCRATCH/task_id
    ready = read(work/'READY.json')
    p, task = ready['protocol'], ready['task']
    if task['task_id'] != task_id:
        raise ValueError('Task identifier and cache receipt differ')
    dest = RUN/'kdd_ablation_H336_720_results'/'tasks'/task_id
    dest.mkdir(exist_ok=True, parents=True)
    digest = runner.historical.digest
    forecast, series = work/'forecast.npy', work/'series.npy'
    for file, key in ((forecast, 'forecast_sha256'), (series, 'series_sha256')):
        if digest(file) != ready[key]:
            raise RuntimeError(f'Cache input hash mismatch: {file.name}')
    raw_forecast = np.load(forecast, mmap_mode='r', allow_pickle=False)
    data = np.load(series, allow_pickle=False)
    cache = ArrayCache(data, raw_forecast, p['seq_len'], p['horizon'])
    cache.path = forecast
    cache = suite._working_cache(cache)
    test = replay.origins(p, 'test')

    def tick(stage, origin):
        save(work/'progress.json', {'task_id': task_id, 'stage': stage, 'origin': origin,
                                      'test_first': int(test[0]), 'test_last': int(test[-1]),
                                      'forecast_sha256': ready['forecast_sha256']})
        if origin is None:
            print(task_id, stage, flush=True)

    jobs = ('offline','full','no_block','no_prior','total_shrink')
    settings = int(os.environ.get('ABLATION_CPU_WORKERS','4'))
    max_workers = min(settings,2) if p['channels'] > 100 else settings
    scores, params, cpu, diag, checks = {}, {}, {}, [], []
    tick('paired_replay_parallel',None)
    ctx_name = 'fork' if 'fork' in get_all_start_methods() else 'spawn'
    with ProcessPoolExecutor(max_workers=max_workers, mp_context=get_context(ctx_name)) as pool:
        pending = {phase:pool.submit(worker_stage,task_id,phase,selected_audit) for phase in jobs}
        for phase,future in pending.items():
            items,selections,latency,rank,audited = future.result()
            checks.extend(audited)
            scores.update(items)
            params.update(selections)
            cpu.update(latency)
            diag.extend(rank)
            print(task_id,phase,'finished',flush=True)
    if set(scores) != set(METHODS) or any(values.shape != (len(test), 2) or not np.isfinite(values).all() for values in scores.values()):
        raise RuntimeError('Incomplete or nonfinite paired loss arrays')
    history = read(Path(ready['reference_path']))['methods']
    metrics, parity, comparisons = [], {}, []
    labels = ('mse', 'mae')
    base_loss = scores['base'].mean(axis=0)
    for method in METHODS:
        values = scores[method].mean(axis=0)
        gains = 100*(base_loss-values)/base_loss
        row = dict(method=method, mse=float(values[0]), mae=float(values[1]), mse_gain_pct=float(gains[0]),
                   mae_gain_pct=float(gains[1]), cpu_ms_per_origin=cpu[method], n_origins=len(test),
                   timing_scope=('coupled_shared_replay' if method in params and method not in
                                 ('base','offline','offline_aligned','no_block','no_prior','total_shrink') else 'method_replay'),
                   selection=params.get(method, {}), forecast_sha256=ready['forecast_sha256'])
        metrics.append(row)
        old = {'base': 'Base', 'offline': 'Offline Ridge', 'full': 'Shared V6.5 (delta)',
               'raw': 'V6.5 Raw', 'delta_fixed': 'V6.5 Delta-Fixed'}.get(method)
        if old in history:
            parity[method] = {key: {'historical': history[old][key], 'paired_rerun': float(values[i]),
                                   'abs_diff': abs(float(values[i]) - history[old][key])}
                              for i,key in enumerate(labels)}
        for ref in ('base', 'full'):
            if ref != method:
                for i, key in enumerate(labels):
                    comparisons.append(dict(method=method, reference=ref, loss=key, nw_lag=cache.H-1,
                                            n_origins=len(test), **paired(scores[method][:,i], scores[ref][:,i], cache.H)))
    if selected_audit and (not checks or {x['replay'] for x in checks} != {'full','no_block'}
                           or len({x['origin'] for x in checks}) != 10 or not all(x['passed'] for x in checks)):
        raise RuntimeError('The ten-origin perturbation audit did not pass')
    tick('commit', None)
    loss_path = dest/'paired_origin_losses.npz'
    temporary = loss_path.with_suffix('.pending')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, origins=test, **scores)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(loss_path)
    save(dest/'metrics.json', dict(task=task, protocol=p, forecast_receipt=ready, metrics=metrics, rank=diag,
                                  comparisons=comparisons, parity=parity, perturbation=checks,
                                  paired_npz_sha256=digest(loss_path)))
    raw_forecast._mmap.close()
    print(task_id, 'committed', len(metrics), 'methods', len(test), 'origins', flush=True)


if __name__ == '__main__':
    evaluate(sys.argv[1], '--perturb' in sys.argv[2:])


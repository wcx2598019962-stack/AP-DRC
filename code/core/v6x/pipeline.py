"""单任务流水线：骨干训练 → CRC 校正器 → 流式核发（原始/CRC/V6）→ 指标。

流式核发只在测试段保留逐起点误差，不落盘 (N,H,V) 中间量；
V6 的三组 alpha 引擎在开发段并行，测试段只延续被选中的一组。
"""
from __future__ import annotations

import gc
import os
import time
import traceback
from pathlib import Path

import numpy as np

from phase2_server import ridge as R
from v6x import model as M
from v6x import spec, v6


def csv_shape(path):
    import pandas as pd
    frame = pd.read_csv(path, nrows=1)
    with open(path, 'rb') as f:
        rows = sum(1 for _ in f) - 1
    return rows, frame.shape[1] - 1


def context(task, data_root):
    s = spec.DATASETS[task['dataset']]
    path = Path(data_root) / s['sub'] / s['csv']
    rows, channels = csv_shape(path)
    proto = spec.protocol(task['dataset'], task['horizon'], rows, channels)
    prep = M.prepare_series(task['dataset'], data_root, proto)
    if len(prep['data']) != rows:
        raise ValueError('CSV 行数与协议不一致')
    return proto, prep


def batch_size(proto, cap=32):
    g = (proto['horizon'] // 24) * proto['channels']
    return int(max(1, min(cap, int(5.0e8 / max(g * 24 * 27 * 8, 1)))))


def memory_estimate(proto):
    h, v = proto['horizon'], proto['channels']
    n = batch_size(proto)
    buffer = 134 * h * v * 26 * 4 / 2**30
    state = (h // 24) * v * 729 * 8 * 3 / 2**30
    batch = n * h * v * 4 * 9 / 2**30
    return dict(feature_buffer_gib=round(buffer, 2), engine_state_gib=round(state, 2),
                batch_gib=round(batch, 2), variable_gib=round(buffer + state + batch, 3),
                total_gib=round(buffer + state + batch + 1.8, 2))


def base_batch(model, args, prep, proto, origins):
    L, H, lab = proto['seq_len'], proto['horizon'], proto['label_len']
    data, stamp = prep['data'], prep['stamp']
    W = np.stack([data[u - L:u] for u in origins])
    tail = np.stack([data[u - lab:u] for u in origins])
    xm = np.stack([stamp[u - L:u] for u in origins])
    ym = np.stack([stamp[u - lab:u + H] for u in origins])
    return M.forward_batch(model, args, W, xm, ym, tail), W


def bucket_groups(chunk, anchor, refresh):
    """把一批起点按 refresh 桶切开：与参考实现的 update/issue 交替顺序一致。"""
    if not chunk:
        return []
    marks = [((o - anchor) // refresh) * refresh + anchor for o in chunk]
    edges = [0] + [i for i in range(1, len(marks)) if marks[i] != marks[i - 1]] + [len(chunk)]
    return [(edges[i], edges[i + 1], marks[edges[i]]) for i in range(len(edges) - 1)]


def block_bootstrap_mean(values, block, repeats=2000, seed=20261115):
    values = np.asarray(values, np.float64)
    n = len(values)
    if n < 4:
        return None, None
    block = int(max(1, min(block, n)))
    blocks = int(np.ceil(n / block))
    extended = np.concatenate([values, values[:block - 1]])
    prefix = np.concatenate([[0.0], np.cumsum(extended)])
    starts = np.arange(n)
    full = prefix[starts + block] - prefix[starts]
    tail_len = n - (blocks - 1) * block
    tail = prefix[starts + tail_len] - prefix[starts]
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n, size=(repeats, blocks))
    means = (full[draws[:, :-1]].sum(1) + tail[draws[:, -1]]) / n
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


# ------------------------------------------------------------------ 训练

def _logger(log):
    return log if callable(log) else (lambda msg: spec.candle(msg, log))


def stage_train(proto, prep, args, log, cfg):
    log = _logger(log)
    setting = M.baseline_setting(args)
    if cfg.get('dry_run'):
        return dict(setting=setting, seconds=0.0, sha256='dry-run')
    started = time.time()
    path = M.train_backbone(args, M.provider(args, prep, proto), setting, log)
    return dict(setting=setting, seconds=round(time.time() - started, 1),
                sha256=spec.digest(path), path=str(path))


def crc_feasible(proto, cfg):
    n = proto['inner_fit_end'] - proto['seq_len'] - proto['horizon'] + 1
    one = n * proto['horizon'] * proto['channels'] * 4 / 2**30
    # 主机侧真实占用：三块 (N,H,V) 物化 + Z 缓存 (N,V,d_model+44) + 进程常驻。
    # Z 项按 one*(556/H) 折算（实测 Electricity H96：one=1.67 → Z≈9.7 GiB）。
    z_cache = one * (556.0 / proto['horizon'])
    variable = one * 3.0 + z_cache + 12.0
    peak = max(one * 3.0 + 6.0, variable)
    limit = float(cfg.get('crc_max_gib', 26.0))
    return peak <= limit, dict(training_windows=int(n), per_array_gib=round(one, 2),
                               z_cache_gib=round(z_cache, 2),
                               projected_peak_gib=round(peak, 2), limit_gib=limit,
                               variable_gib=round(variable, 2))


def crc_cost(proto, cfg):
    """CRC 训练耗时外推：官方 HybridTrainer 逐变量循环，成本≈N_windows×V。

    常数由 ETTh1/DLinear/H96 冒烟实测标定（218 s / 53760 单元）。
    """
    n = proto['inner_fit_end'] - proto['seq_len'] - proto['horizon'] + 1
    units = n * proto['channels']
    seconds = units * 4.05e-3 * (1 + (proto['horizon'] - 96) / 2000.0)
    return seconds, units


def stage_crc(task, proto, prep, args, log, cfg):
    log = _logger(log)
    ok, detail = crc_feasible(proto, cfg)
    seconds, units = crc_cost(proto, cfg)
    detail.update(projected_seconds=round(seconds, 1), units=int(units),
                  seconds_limit=float(cfg.get('crc_max_seconds', 21600)))
    if ok and seconds > float(cfg.get('crc_max_seconds', 21600)):
        ok = False
        detail['cost_blocked'] = True
    allow = set(cfg.get('crc_allow') or [])
    if not ok and not detail.get('cost_blocked') and proto['dataset'] in allow:
        ok = True
        detail['gate_override'] = True
    tag = f"crc_{task['backbone']}_s{task['seed']}"
    if not ok or cfg.get('crc_skip'):
        reason = '按配置跳过'
        if detail.get('cost_blocked'):
            reason = '官方 CRC 逐变量训练耗时外推超过预算（见 projected_seconds）'
        elif not ok:
            reason = '官方 CRC 实现峰值超过内存预算，未运行'
        return dict(status='blocked', tag=tag, detail=detail, reason=reason)
    if cfg.get('dry_run'):
        return dict(status='dry-run', tag=tag, seconds=0.0, detail=detail)
    started = time.time()
    import copy
    args = copy.copy(args)
    args.model = 'CRC'
    try:
        path = M.train_corrector(args, M.provider(args, prep, proto), tag, log)
    except Exception:
        tb = traceback.format_exc()[-3000:]
        vram = ('out of memory' in tb.lower()) or ('OutOfMemoryError' in tb)
        return dict(status='blocked' if vram else 'failed', tag=tag,
                    reason=('CRC 训练显存不足（官方实现峰值≈22 GiB > 单卡 21.5 GiB）'
                            if vram else 'CRC 训练失败'),
                    detail=detail, traceback=tb)
    return dict(status='trained', tag=tag, seconds=round(time.time() - started, 1),
                sha256=spec.digest(path), detail=detail)


# ------------------------------------------------------------------ 流式核发

class Streamer:
    def __init__(self, proto, prep, args, log, cfg):
        import torch
        self.torch = torch
        self.proto, self.prep, self.args = proto, prep, args
        self.log = log
        self.H, self.V = proto['horizon'], proto['channels']
        self.n = batch_size(proto)
        self.model = M.load_backbone(args)
        self.res = v6.ResidualWindows(self.H, self.V)
        self.t_fwd = 0.0
        self.t_feat = 0.0
        self.t_engine = 0.0
        self.t_crc = 0.0
        self.t_acc = 0.0

    def batches(self, lo, hi, keep_stats):
        """逐批前向；keep_stats 时按起点顺序给出滚动统计。"""
        ids = list(range(lo, hi))
        for s0 in range(0, len(ids), self.n):
            chunk = ids[s0:s0 + self.n]
            _t0 = time.time()
            base, W = base_batch(self.model, self.args, self.prep, self.proto, chunk)
            self.t_fwd += time.time() - _t0
            y = np.stack([self.prep['data'][u:u + self.H] for u in chunk])
            e = (y - base).astype(np.float64)
            stats = []
            if keep_stats:
                for i, u in enumerate(chunk):
                    self.res.push(u, e[i])
                    stats.append(self.res.value())
            else:
                for i, u in enumerate(chunk):
                    self.res.push(u, e[i])
            yield chunk, base, W, e, stats
            del base, W, y, e
            gc.collect()
            self.torch.cuda.empty_cache()

    def features(self, chunk, base, W, stats, neighbors):
        st = tuple(np.stack([s[k] for s in stats]) for k in range(4))
        sd, trend = v6.context_stats(W)
        slope = v6.path_slope(base)
        return v6.features(slice(0, self.V), base, W, sd, trend, slope, st, st[0].sum(2),
                           chunk, self.proto['day_steps'], neighbors)


def fit_stats(stream, neighbors=None):
    """A1/A2：邻居、位置尺度、组内标准化。"""
    proto = stream.proto
    H, V = stream.H, stream.V
    warm, cal = stream.warm, proto['calibration'][0]
    fit_start = proto['fit'][0]
    s1 = np.zeros(V); s2 = np.zeros((V, V)); sq = np.zeros((H, V)); nfit = 0
    for chunk, base, W, e, _ in stream.batches(warm, cal, False):
        if chunk[-1] < fit_start:
            continue
        keep = np.array([u >= fit_start for u in chunk])
        ee = e[keep]
        flat = ee.reshape(-1, V)
        s1 += flat.sum(0); s2 += flat.T @ flat; sq += (ee * ee).sum(0); nfit += int(keep.sum())
        del ee, flat, chunk, base, W, e
    if neighbors is None:
        neighbors = v6.neighbors_from_sums(s1, s2, max(nfit * H, 1))
    scale = np.maximum(sq / max(nfit, 1), 1e-12)
    stream.log(f'A1: fit_origins={nfit}')
    stream.res = v6.ResidualWindows(H, V)
    gsum = gsum2 = None; rows = 0
    for chunk, base, W, e, stats in stream.batches(warm, cal, True):
        if chunk[-1] < fit_start:
            continue
        keep = np.array([u >= fit_start for u in chunk])
        if not keep.any():
            continue
        idx = np.flatnonzero(keep)
        sub = [stats[i] for i in idx]
        base_s = base[idx]; W_s = W[idx]
        x = stream.features([chunk[i] for i in idx], base_s, W_s, sub, neighbors)
        a, b, count = v6.group_sums(x)
        if gsum is None:
            gsum, gsum2 = np.zeros_like(a), np.zeros_like(b)
        gsum += a; gsum2 += b; rows += count
        del x, base_s, W_s, chunk, base, W, e, stats
    mean = gsum / max(rows, 1)
    var = np.maximum(gsum2 / max(rows, 1) - mean * mean, 0.0)
    sd = np.where(var > 1e-12, np.sqrt(var), 1.0)
    stream.log(f'A2: rows={rows}')
    return neighbors, scale, mean, sd


def select(cal_err, combo_mse, cal_mask, pol_mask, alphas, kappas, budgets):
    """alpha 用校准段 mu 的 MSE 选；kappa/budget 用策略段最终预测 MSE 选。"""
    totals = [float(cal_err[cal_mask, i].sum()) for i in range(len(alphas))]
    order = sorted(range(len(alphas)), key=lambda i: (totals[i], -alphas[i]))
    ai = order[0]
    grid = combo_mse[:, ai]
    rows = [(float(grid[pol_mask, ki, bi].sum()), -kappas[ki], budgets[bi], ki, bi)
            for ki in range(len(kappas)) for bi in range(len(budgets))]
    rows.sort()
    best = rows[0]
    return dict(alpha=alphas[ai], kappa=kappas[best[3]], budget=budgets[best[4]],
                alpha_index=ai,
                calibration_totals=totals,
                alpha_candidates=[dict(alpha=a, calibration_mse_sum=t) for a, t in zip(alphas, totals)],
                policy_candidates=[dict(kappa=kappas[r[3]], budget=r[4], policy_mse_sum=r[0])
                                   for r in rows[:5]],
                n_calibration_origins=int(cal_mask.sum()),
                n_policy_origins=int(pol_mask.sum()))


def run_stream(task, proto, prep, args, crc, cfg, log):
    log = _logger(log)
    H, V = proto['horizon'], proto['channels']
    anchor, cal = proto['anchor'], proto['calibration'][0]
    pol_start, test_start = proto['policy'][0], proto['test'][0]
    stream_end, fit_start = proto['test'][1], proto['fit'][0]
    alphas = list(spec.V6_GRID['alphas']); kappas = list(spec.V6_GRID['kappas'])
    budgets = list(spec.V6_GRID['budgets'])
    stream = Streamer(proto, prep, args, log, cfg)
    stream.warm = max(proto['seq_len'] + proto['label_len'], cal - H - proto['window'] - 8)
    warm = stream.warm
    log(f'stream warm={stream.warm} fit={fit_start} cal={cal} test={test_start}..{stream_end} '
        f'batch={stream.n} est={memory_estimate(proto)}')

    neighbors, scale, mean, sd = fit_stats(stream)
    stream.res = v6.ResidualWindows(H, V)
    corrector = None
    if crc.get('status') == 'trained':
        corrector = M.load_corrector(args, crc['tag'])
        if hasattr(corrector, 'eval'):
            corrector.eval()

    engines = {a: v6.Engine(a, H, V, proto['window'], proto['refresh'], anchor, scale)
               for a in alphas}
    buf = {}
    m = stream_end - warm
    base_mse = np.full(m, np.nan); base_mae = np.full(m, np.nan)
    crc_mse = np.full(m, np.nan); crc_mae = np.full(m, np.nan)
    v6_mse = np.full(m, np.nan); v6_mae = np.full(m, np.nan)
    cal_err = np.zeros((m, len(alphas)))
    combo_mse = np.zeros((m, len(alphas), len(kappas), len(budgets)))
    combo_mae = np.zeros((m, len(alphas), len(kappas), len(budgets)))

    # ---- 开发段
    for chunk, base, W, e, stats in stream.batches(stream.warm, test_start, True):
        _t = time.time()
        x = stream.features(chunk, base, W, stats, neighbors)
        x = R.standardize(x, mean, sd)
        stream.t_feat += time.time() - _t
        for i, u in enumerate(chunk):
            if (u - anchor) % 5 == 0:
                buf[u] = (x[i], e[i])
        _t = time.time()
        mus = {a: np.zeros((len(chunk), H, V), np.float32) for a in alphas}
        sigmas = {a: np.zeros((len(chunk), H, V), np.float32) for a in alphas}
        issue_ids = []
        for lo, hi, bk in bucket_groups(chunk, anchor, proto['refresh']):
            if chunk[lo] < cal:
                continue
            for a in alphas:
                if engines[a].now != bk:
                    engines[a].update(bk, buf)
            for a in alphas:
                mm, ss = engines[a].issue(x[lo:hi], chunk[lo:hi], chunk[lo:hi])
                mus[a][lo:hi] = mm
                sigmas[a][lo:hi] = ss
            issue_ids.extend(range(lo, hi))
        stream.t_engine += time.time() - _t
        cutoff = (bucket_groups([chunk[-1]], anchor, proto['refresh'])[0][2]
                  - H - proto['window'] + 1 - proto['refresh'] - 2)
        for key in [k for k in buf if k < cutoff]:
            del buf[key]
        for i in issue_ids:
            u = chunk[i]; pos = u - stream.warm; ee = e[i]
            if (u - anchor) % 5 != 0:
                continue
            for ai, a in enumerate(alphas):
                err = mus[a][i] - ee
                cal_err[pos, ai] = float(np.sum(err * err))
                if u < pol_start:
                    continue
                for ki, kappa in enumerate(kappas):
                    rho0 = v6.direct_action(mus[a][i], sigmas[a][i], scale, kappa)
                    risk = float(np.mean(rho0 * rho0 * sigmas[a][i] ** 2 /
                                         np.maximum(scale, 1e-12)))
                    for bi, budget in enumerate(budgets):
                        c = 1.0 / np.sqrt(1.0 + risk / budget)
                        err = ee - c * rho0 * mus[a][i]
                        combo_mse[pos, ai, ki, bi] = float(np.mean(err * err))
                        combo_mae[pos, ai, ki, bi] = float(np.mean(np.abs(err)))
        del chunk, base, W, e, x, stats
    origins = np.arange(stream.warm, stream_end)
    cal_mask = (origins >= cal) & (origins < pol_start) & ((origins - anchor) % 5 == 0)
    pol_mask = (origins >= pol_start) & (origins < test_start) & ((origins - anchor) % 5 == 0)
    chosen = select(cal_err, combo_mse, cal_mask, pol_mask, alphas, kappas, budgets)
    chosen['n_calibration_origins'] = int(cal_mask.sum())
    chosen['n_policy_origins'] = int(pol_mask.sum())
    chosen['alpha_candidates'] = [dict(alpha=a, calibration_mse_sum=float(s))
                                  for a, s in zip(alphas, chosen['calibration_totals'])]
    log(f"selected alpha={chosen['alpha']} kappa={chosen['kappa']} B={chosen['budget']}")

    keep = chosen['alpha']
    for a in list(engines):
        if a != keep:
            del engines[a]
    log('dev segment done; entering test segment')

    # Optional isolated-benchmark boundary; the normal experiment has no hook.
    if cfg.get('_fit_complete_hook'):
        cfg['_fit_complete_hook'](dict(selection=chosen, neighbors=neighbors, scale=scale))
    if cfg.get('_test_batch_size'):
        stream.n = int(cfg['_test_batch_size'])
    crc_validation = None

    # ---- 测试段
    for chunk, base, W, e, stats in stream.batches(test_start, stream_end, True):
        _t = time.time()
        x = R.standardize(stream.features(chunk, base, W, stats, neighbors), mean, sd)
        stream.t_feat += time.time() - _t
        _t = time.time()
        for i, u in enumerate(chunk):
            if (u - anchor) % 5 == 0:
                buf[u] = (x[i], e[i])
        mus = np.zeros((len(chunk), H, V), np.float32)
        sigmas = np.zeros((len(chunk), H, V), np.float32)
        for lo, hi, bk in bucket_groups(chunk, anchor, proto['refresh']):
            if engines[keep].now != bk:
                engines[keep].update(bk, buf)
            mm, ss = engines[keep].issue(x[lo:hi], chunk[lo:hi], chunk[lo:hi])
            mus[lo:hi] = mm
            sigmas[lo:hi] = ss
        stream.t_engine += time.time() - _t
        _t = time.time()
        crc_pred = M.crc_predict(corrector, W, base) if corrector is not None else None
        stream.t_crc += time.time() - _t
        if crc_pred is not None and task['dataset'] == 'Electricity':
            from v6x.crc_validation import full_forecast_error, validate_batch
            truth = np.stack([prep['data'][u:u + H] for u in chunk])
            crc_errors = full_forecast_error(truth, crc_pred)
            if crc_validation is None:
                crc_validation = validate_batch(corrector, W, base, crc_pred, truth)
                log(f'CRC_VALIDATED {crc_validation}')
        if os.environ.get('V6X_CRC_DEBUG') and crc_pred is not None and not getattr(stream, '_checked', False):
            ref = np.asarray(corrector.predict(W, base))
            log(f'CRC_DEBUG shapes pred={crc_pred.shape} W={W.shape} base={base.shape} '
                f'off={ref.shape} maxdiff={float(np.abs(ref - crc_pred).max()):.3e} '
                f'mse_pred={float(((e + base - crc_pred if task["dataset"] == "Electricity" else e - crc_pred) ** 2).mean()):.6f} '
                f'mse_base={float((e ** 2).mean()):.6f}')
            b2, W2 = base_batch(stream.model, stream.args, stream.prep, stream.proto, list(chunk[:4]))
            c2 = M.crc_predict(corrector, W2, b2)
            log(f'CRC_DEBUG2 chunk={list(chunk[:2])} base_diff={float(np.abs(b2 - base[:4]).max()):.3e} '
                f'W_diff={float(np.abs(W2 - W[:4]).max()):.3e} '
                f'crc_diff={float(np.abs(c2 - crc_pred[:4]).max()):.3e} '
                f'mse2_base={float(((e[:4] if task["dataset"] == "Electricity" else e[:4] - b2) ** 2).mean()):.6f}')
            stream._checked = True
        cutoff = (bucket_groups([chunk[-1]], anchor, proto['refresh'])[0][2]
                  - H - proto['window'] + 1 - proto['refresh'] - 2)
        for key in [k for k in buf if k < cutoff]:
            del buf[key]
        for i, u in enumerate(chunk):
            pos = u - stream.warm; ee = e[i]
            base_mse[pos] = float(np.mean(ee * ee))
            base_mae[pos] = float(np.mean(np.abs(ee)))
            if crc_pred is not None:
                # CRC returns a full forecast, whereas ee already excludes base.
                # This repair is scoped to Electricity; other runs are managed separately.
                err = crc_errors[i] if task['dataset'] == 'Electricity' else ee - crc_pred[i]
                crc_mse[pos] = float(np.mean(err * err))
                crc_mae[pos] = float(np.mean(np.abs(err)))
            rho0 = v6.direct_action(mus[i], sigmas[i], scale, chosen['kappa'])
            risk = float(np.mean(rho0 * rho0 * sigmas[i] ** 2 / np.maximum(scale, 1e-12)))
            c = 1.0 / np.sqrt(1.0 + risk / chosen['budget'])
            err = ee - c * rho0 * mus[i]
            v6_mse[pos] = float(np.mean(err * err))
            v6_mae[pos] = float(np.mean(np.abs(err)))
        del chunk, base, W, e, x, stats
    log('test segment done')
    breakdown = dict(forward_s=round(stream.t_fwd, 1), feature_s=round(stream.t_feat, 1),
                     engine_s=round(stream.t_engine, 1), crc_infer_s=round(stream.t_crc, 1))
    log(f"timing breakdown {breakdown}")
    return dict(timings=breakdown, crc_validation=crc_validation, origins=origins, base_mse=base_mse, base_mae=base_mae, crc_mse=crc_mse,
                crc_mae=crc_mae, v6_mse=v6_mse, v6_mae=v6_mae, selection=chosen,
                calibration=cal_err,
                neighbors=neighbors, scale=scale, scalar_mean=mean, scalar_sd=sd,
                engine_traces=len(engines[keep].traces), combo_mse=combo_mse, combo_mae=combo_mae)

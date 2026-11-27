"""Small grouped Ridge models with whole-horizon-delayed causal updates."""
from __future__ import annotations
import numpy as np

OWN_NAMES = ['last_minus_base', 'context_mean_minus_base', 'recent24_mean_minus_base',
             'linear', 'nonlinear', 'context_std', 'context_trend_extrapolation',
             'forecast_local_slope', 'mature24_mean', 'mature168_mean', 'mature_last',
             'mature24_std', 'target_day_sin', 'target_day_cos', 'target_week_sin',
             'target_week_cos', 'h', 'h_squared']
CROSS_NAMES = [f'neighbor{k}_{s}' for k in range(1, 4)
               for s in ('context_volatility', 'forecast_path_slope', 'mature24_mean')]+['other_channels_mature24_mean']


def group_rows(x):
    n, h, v, p = x.shape
    if h % 24:
        raise ValueError('horizon must be divisible by 24')
    return np.asarray(x).reshape(n, h//24, 24, v, p).transpose(1, 3, 0, 2, 4).reshape((h//24)*v, n*24, p)


def ungroup(x, n, v):
    h = x.shape[0]//v*24
    return x.reshape(h//24, v, n, 24).transpose(2, 0, 3, 1).reshape(n, h, v)


def moments(x, y):
    xx, yy = group_rows(np.asarray(x, np.float64)), group_rows(np.asarray(y, np.float64)[..., None])[..., 0]
    design = np.concatenate([np.ones((*xx.shape[:2], 1)), xx], -1)
    return design.transpose(0, 2, 1)@design, np.einsum('gnp,gn->gp', design, yy), design.shape[1]


def solve_ridge(a, b, n, strength):
    penalty = np.eye(a.shape[-1])*strength*n
    penalty[0, 0] = max(1e-12, n*1e-12)
    return np.linalg.solve(a+penalty[None], b[..., None])[..., 0]


def predict(x, beta):
    xx = group_rows(np.asarray(x, np.float64))
    values = beta[:, 0, None]+np.einsum('gnp,gp->gn', xx, beta[:, 1:])
    return ungroup(values, len(x), x.shape[2])


def predict_batched(x, indices, beta, width=None):
    width = width or x.shape[-1]
    result = np.empty((len(indices), x.shape[1], x.shape[2]), np.float32)
    for start in range(0, len(indices), 64):
        ix = indices[start:start+64]
        result[start:start+len(ix)] = predict(x[ix, ..., :width], beta)
    return result


def fit_scaler(x):
    xx = group_rows(x)
    mean, sd = xx.mean(1, dtype=np.float64), xx.std(1, dtype=np.float64)
    sd = np.where(sd > 1e-6, sd, 1.)
    return mean, sd


def standardize(x, mean, sd):
    n, h, v, p = x.shape
    xx = np.asarray(x, np.float64).reshape(n, h//24, 24, v, p)
    mu, sigma = mean.reshape(h//24, v, p), sd.reshape(h//24, v, p)
    return np.clip((xx-mu[None, :, None])/sigma[None, :, None], -8., 8.).reshape(n, h, v, p).astype(np.float32)


def mature_indices(origins, now, window, anchor, stride=5, horizon=96):
    return np.flatnonzero((origins+horizon <= now) & (origins >= now-horizon-window+1)
                         & ((origins-anchor) % stride == 0))


def rolling_predict_many(x, y, origins, indices, strengths, window, refresh, anchor):
    indices = np.asarray(indices)
    result = {float(s): np.empty((len(indices), x.shape[1], x.shape[2]), np.float32) for s in strengths}
    previous = np.empty(0, dtype=int)
    a = b = None
    traces = []
    buckets = ((origins[indices]-anchor)//refresh)*refresh+anchor
    boundaries = np.r_[0, np.flatnonzero(np.diff(buckets))+1, len(indices)]
    for lo, hi in zip(boundaries[:-1], boundaries[1:]):
        now = int(buckets[lo])
        current = mature_indices(origins, now, window, anchor, horizon=x.shape[1])
        if len(current) == 0:
            raise ValueError('no mature samples for online initialization')
        add, remove = np.setdiff1d(current, previous), np.setdiff1d(previous, current)
        if a is None:
            for start in range(0, len(current), 64):
                ids = current[start:start+64]
                da, db, _ = moments(x[ids], y[ids])
                if a is None:
                    a, b = da, db
                else:
                    a += da; b += db
        else:
            for ids, sign in ((add, 1), (remove, -1)):
                if len(ids):
                    da, db, _ = moments(x[ids], y[ids])
                    a += sign*da; b += sign*db
        n = len(current)*24
        for strength in strengths:
            beta = solve_ridge(a, b, n, strength)
            result[float(strength)][lo:hi] = predict(x[indices[lo:hi]], beta)
        traces.append({'update_time': now, 'first_prediction_time': int(origins[indices[lo]]),
                       'last_training_origin': int(origins[current[-1]]),
                       'last_training_target': int(origins[current[-1]]+x.shape[1]-1), 'training_origins': len(current)})
        assert traces[-1]['last_training_target'] < now <= traces[-1]['first_prediction_time']
        previous = current
    return result, traces


def rolling_predict(x, y, origins, indices, strength, window, refresh, anchor):
    return rolling_predict_many(x, y, origins, indices, [strength], window, refresh, anchor)[0][float(strength)]


def new_features(data, ix, raw=None, neighbors=None, *, feature_mode='v5', day_steps=24):
    if feature_mode == 'v6_pure_stats':
        from phase2_server.v6_features import build_features
        return build_features(data, ix, neighbors, day_steps)
    if feature_mode != 'v5':
        raise ValueError(f'unknown feature_mode: {feature_mode}')
    base = raw[..., 1]
    horizon = base.shape[1]
    context = np.asarray(data['W'][ix], np.float64)
    recent = context[:, -24:].mean(1)[:, None]
    forecast = np.asarray(data['yhat0'][ix], np.float64)
    local_slope = np.gradient(forecast, axis=1)
    h = np.broadcast_to(np.arange(horizon)[None, :, None]/horizon, base.shape)
    own = [raw[..., 4]-base, raw[..., 5]-base, recent-base, raw[..., 2], raw[..., 3],
           raw[..., 6], raw[..., 7]*(np.arange(horizon)[None, :, None]+1), local_slope,
           raw[..., 8], raw[..., 12], raw[..., 10], raw[..., 9],
           raw[..., 18], raw[..., 19], raw[..., 20], raw[..., 21], h, h*h]
    t = np.arange(horizon)-(horizon-1)/2
    path_slope = np.einsum('nhv,h->nv', forecast, t)/(t@t)
    cross = []
    for k in range(3):
        others = neighbors[:, k]
        cross.extend([np.broadcast_to(raw[:, 0, others, 6][:, None], base.shape),
                      np.broadcast_to(path_slope[:, others][:, None], base.shape), raw[:, :, others, 8]])
    cross.append((raw[..., 8].sum(2, keepdims=True)-raw[..., 8])/(base.shape[-1]-1))
    return np.stack(own+cross, -1).astype(np.float32)

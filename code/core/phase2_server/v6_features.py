"""Observable-only v6 features. No linear/nonlinear branch arrays are read."""
from __future__ import annotations
import numpy as np

OWN_NAMES = (
    'last_minus_base', 'context_mean_minus_base', 'recent24_mean_minus_base',
    'context_std', 'context_trend_extrapolation', 'forecast_local_slope',
    'mature24_mean', 'mature168_mean', 'mature_last', 'mature24_std',
    'target_day_sin', 'target_day_cos', 'target_week_sin', 'target_week_cos',
    'h', 'h_squared')
CROSS_NAMES = tuple(f'neighbor{k}_{s}' for k in range(1, 4)
                    for s in ('context_volatility', 'forecast_path_slope', 'mature24_mean')) + (
                        'other_channels_mature24_mean',)
FEATURE_NAMES = OWN_NAMES + CROSS_NAMES
FEATURE_MODE = 'v6_pure_stats'


def fit_neighbors(data, fit_indices):
    """Fit-only absolute residual correlations; absent neighbor slots are -1.

    At V<4, never pad a neighbor with the current variable or duplicate it.
    Constant series have zero correlation, with variable index breaking ties.
    """
    ids = np.asarray(fit_indices, int)
    if not len(ids):
        raise ValueError('empty fit segment')
    residual = np.asarray(data['y'][ids], float)-data['yhat0'][ids]
    v = residual.shape[-1]
    flat = residual.reshape(-1, v)
    if not np.isfinite(flat).all():
        raise ValueError('nonfinite fit residuals')
    flat = flat-flat.mean(0)
    norm = np.sqrt(np.sum(flat*flat, axis=0))
    corr = (flat.T@flat)/np.maximum(norm[:, None]*norm[None, :], 1e-12)
    neighbors = np.full((v, 3), -1, int)
    for j in range(v):
        candidates = [k for k in range(v) if k != j]
        candidates.sort(key=lambda k: (-abs(corr[j, k]), k))
        neighbors[j, :min(3, len(candidates))] = candidates[:3]
    return neighbors


def build_features(data, indices, neighbors, day_steps=24):
    """N,H,V,26 stats using ONLY residual origins p satisfying p+H<=u.

    Residual summaries use the latest 24/168 available forecast origins,
    independently at each h,v. Calendar phases use the protocol's integer
    origin coordinate, as in v5. W must end immediately before its origin.
    """
    ix = np.asarray(indices, int)
    origins = np.asarray(data['origins'])
    if np.any(np.diff(origins) <= 0) or day_steps <= 0:
        raise ValueError('origins must increase and day_steps must be positive')
    base = np.asarray(data['yhat0'][ix], float)
    n, horizon, v = base.shape
    if horizon % 24 or neighbors is None or np.shape(neighbors) != (v, 3):
        raise ValueError('expected H divisible by 24 and neighbors shaped (V,3)')
    neighbors = np.asarray(neighbors, int)
    if np.any((neighbors < -1) | (neighbors >= v)):
        raise ValueError('invalid neighbor indices')
    if np.any(neighbors == np.arange(v)[:, None]):
        raise ValueError('a variable cannot be its own neighbor')
    if not n:
        return np.empty((0, horizon, v, 26), np.float32)
    w = np.asarray(data['W'][ix], float)
    if w.ndim != 3 or w.shape[0] != n or w.shape[2] != v or w.shape[1] < 2:
        raise ValueError('W must have shape (N,L>=2,V)')
    t = np.arange(w.shape[1], dtype=float); t -= t.mean()
    trend = np.einsum('nlv,l->nv', w, t)/(t@t)
    context_sd = w.std(1)
    hi = np.searchsorted(origins, origins[ix]-horizon, side='right')
    # Do not even read labels beyond the latest mature origin in this batch.
    end = int(hi.max())
    read_start = max(0, int(hi.min())-168)
    local_hi = hi-read_start
    means = {}; recent_sd = None
    for count in (24, 168):
        means[count] = np.zeros_like(base)
    last = np.zeros_like(base); recent_sd = np.zeros_like(base)
    # One horizon slice at a time keeps temporary prefix storage bounded.
    for h in range(horizon):
        r = np.asarray(data['y'][read_start:end, h], float)-data['yhat0'][read_start:end, h]
        if not np.isfinite(r).all():
            raise ValueError('nonfinite mature residuals')
        cs = np.concatenate([np.zeros((1, v)), np.cumsum(r, axis=0)], axis=0)
        sq = np.concatenate([np.zeros((1, v)), np.cumsum(r*r, axis=0)], axis=0)
        for count in (24, 168):
            lo = np.maximum(0, hi-count)-read_start
            num = np.maximum(local_hi-lo, 1)[:, None]
            avg = (cs[local_hi]-cs[lo])/num
            means[count][:, h] = avg
            if count == 24:
                recent_sd[:, h] = np.sqrt(np.maximum((sq[local_hi]-sq[lo])/num-avg*avg, 0))
        if end:
            last[:, h] = np.where((hi > 0)[:, None], r[np.maximum(local_hi-1, 0)], 0)
    steps = np.arange(horizon)[None, :, None]
    hfrac = np.broadcast_to(steps/horizon, base.shape)
    target = origins[ix, None, None]+steps
    own = [w[:, -1, None]-base, w.mean(1)[:, None]-base,
           w[:, -24:].mean(1)[:, None]-base,
           np.broadcast_to(context_sd[:, None], base.shape),
           trend[:, None]*(steps+1), np.gradient(base, axis=1),
           means[24], means[168], last, recent_sd]
    for period in (day_steps, day_steps*7):
        for fn in (np.sin, np.cos):
            own.append(np.broadcast_to(fn(2*np.pi*target/period), base.shape))
    own += [hfrac, hfrac*hfrac]
    t = np.arange(horizon, dtype=float); t -= t.mean()
    path_slope = np.einsum('nhv,h->nv', base, t)/(t@t)
    cross = []
    for k in range(3):
        ids = neighbors[:, k]; valid = (ids >= 0)[None, None, :]; safe = np.maximum(ids, 0)
        cross.extend([np.broadcast_to(context_sd[:, None, safe], base.shape)*valid,
                      np.broadcast_to(path_slope[:, None, safe], base.shape)*valid,
                      means[24][:, :, safe]*valid])
    cross.append((means[24].sum(2, keepdims=True)-means[24])/max(v-1, 1))
    x = np.stack(own+cross, axis=-1).astype(np.float32)
    if not np.isfinite(x).all():
        raise ValueError('nonfinite v6 features')
    return x

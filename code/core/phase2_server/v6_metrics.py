"""Origin-level robustness metrics and time-block paired uncertainty."""
from __future__ import annotations
import numpy as np


def window_mse(truth, prediction):
    truth, prediction = np.asarray(truth, float), np.asarray(prediction, float)
    if truth.ndim != 3 or prediction.shape != truth.shape or not len(truth):
        raise ValueError('expected nonempty matching (N,H,V) arrays')
    if not np.isfinite(truth).all() or not np.isfinite(prediction).all():
        raise ValueError('nonfinite metric inputs')
    return np.mean((truth-prediction)**2, axis=(1, 2))


def degradation_rate(truth, base, corrected):
    return float(np.mean(window_mse(truth, corrected) > window_mse(truth, base)))


def worst10_window_mse(truth, base, corrected, *, block, repeats=2000, seed=20261115):
    """Hard windows selected ONCE by baseline error, with stable tie breaking.

    Circular moving-block paired bootstrap resamples the full chronological
    stream, using a fixed hard-window mask. Gaps between selected windows
    remain gaps. CI is conditional on this observed mask; it does not include
    uncertainty of hard-window selection or multiple-comparison adjustment.
    Block is in origin rows (convert time steps if origins are subsampled).
    """
    b, a = window_mse(truth, base), window_mse(truth, corrected)
    n = len(b)
    if not isinstance(block, (int, np.integer)) or not 1 <= block <= n or repeats < 2:
        raise ValueError('require 1<=block<=N and repeats>=2')
    count = max(1, int(np.ceil(.1*n)))
    chosen = np.sort(np.argsort(-b, kind='stable')[:count])
    mask = np.zeros(n); mask[chosen] = 1
    values = np.column_stack([b*mask, a*mask, mask])
    # Prefix sums avoid materializing repeats*N resampled origin indices.
    extended = np.concatenate([values, values[:block-1]], axis=0)
    prefix = np.concatenate([np.zeros((1, 3)), extended.cumsum(0)], axis=0)
    starts = np.arange(n)
    full = prefix[starts+block]-prefix[starts]
    blocks = int(np.ceil(n/block)); tail_len = n-(blocks-1)*block
    tail = prefix[starts+tail_len]-prefix[starts]
    rng = np.random.default_rng(seed); estimates = []
    for lo in range(0, repeats, 64):
        draw = rng.integers(0, n, size=(min(64, repeats-lo), blocks))
        sums = full[draw[:, :-1]].sum(1)+tail[draw[:, -1]]
        valid = sums[:, 2] > .5
        if valid.any(): estimates.append(sums[valid, :2]/sums[valid, 2, None])
    samples = np.concatenate(estimates) if estimates else np.empty((0, 2))
    def ci(v): return np.quantile(v, [.025, .975]).tolist() if len(v) else None
    return dict(indices=chosen.tolist(), count=count, base_mse=float(b[chosen].mean()),
        corrected_mse=float(a[chosen].mean()), paired_delta_mse=float((a[chosen]-b[chosen]).mean()),
        paired_delta_ci95=ci(samples[:, 1]-samples[:, 0]), base_ci95=ci(samples[:, 0]),
        corrected_ci95=ci(samples[:, 1]), block=int(block), repeats=int(repeats), seed=int(seed),
        valid_bootstrap_draws=len(samples),
        interval_scope='paired circular time-block; fixed baseline-selected worst10 mask; unadjusted')


def evaluate(truth, base, corrected, *, block, repeats=2000, seed=20261115):
    b, a = window_mse(truth, base), window_mse(truth, corrected)
    return dict(origins=len(b), base_mse=float(b.mean()), corrected_mse=float(a.mean()),
                degradation_rate=degradation_rate(truth, base, corrected),
                worst10=worst10_window_mse(truth, base, corrected, block=block, repeats=repeats, seed=seed))

"""Numerical kernels for joint AP-DRC replay on the public benchmarks."""

from collections.abc import Callable

import numpy as np

from v65.core import penalty


def shared_covariances(a, b, n, y2, cluster_a, cluster_b, k, *, alpha, anchor,
                       weak_intercept, scale, score_weights=None):
    """Use one inverse for the rolling mean and all three covariance estimators."""
    p = penalty(n, alpha, weak_intercept, a.shape[-1])
    inverse = np.linalg.inv(a + np.diag(p))
    beta = np.einsum('...ij,...j->...i', inverse, b + p * anchor)
    scores = cluster_b - np.einsum('k...ij,...j->k...i', cluster_a, beta)
    influence = np.einsum('...ij,k...j->k...i', inverse, scores)
    if score_weights is not None:
        influence *= score_weights.reshape((-1,) + (1,) * (influence.ndim - 1))
    raw = (k / max(k - 1, 1)) * np.einsum('k...i,k...j->...ij', influence, influence)
    hat = inverse @ a
    sandwich = hat @ inverse
    df = np.trace(hat, axis1=-2, axis2=-1)
    rss = y2 - 2 * np.sum(beta * b, axis=-1) + np.einsum('...i,...ij,...j->...', beta, a, beta)
    noise = np.maximum(rss, 0.) / np.maximum(n - df, 1.)
    upper = n / max(k, 1) * noise
    if k >= 2:
        trace = np.trace(raw, axis1=-2, axis2=-1)
        trace /= np.maximum(np.trace(sandwich, axis1=-2, axis2=-1), 1e-12)
        target = np.clip(trace, noise, upper)
    else:
        target = upper
    d = a.shape[-1]
    shrink = d / (d + max(k - 1, 0))
    ridge_floor = (shrink * 1e-6) * inverse
    used = ((1 - shrink) * raw + shrink * target[..., None, None] * sandwich
            + np.maximum(noise, scale)[..., None, None] * ridge_floor)
    iid = noise[..., None, None] * inverse
    sym = lambda x: (x + x.swapaxes(-1, -2)) * .5
    return beta, sym(used), noise, ridge_floor, sym(raw), sym(iid)


def update_gate_grid(groups, e, delta, scale, sigma_by_method, kappas, budgets):
    """Accumulate grid MSE using kappa/channel moments and budget broadcast."""
    kappas = np.asarray(kappas, dtype=float)
    budgets = np.asarray(budgets, dtype=float)
    delta2 = delta * delta
    e2 = np.mean(e * e, axis=0)
    denom_floor = 1e-6 * np.maximum(np.asarray(scale, dtype=np.float64), 1e-12)
    for method, sigma in sigma_by_method.items():
        sigma = np.asarray(sigma, dtype=np.float64)
        if not np.isfinite(sigma).all() or np.any(sigma < 0):
            raise ValueError('Invalid uncertainty')
        factors = kappas[:, None, None] * sigma[None] * sigma[None]
        rho = delta2[None] / (delta2[None] + factors + denom_floor[None])
        action = rho * delta
        er = np.mean(e * action, axis=1)
        rr = np.mean(action * action, axis=1)
        risk = np.mean(rho * rho * sigma * sigma / scale, axis=1)
        if method == 'full':
            global_risk = risk.mean(axis=1)
            multipliers = 1 / np.sqrt(1 + global_risk[:, None] / budgets)
            observed = e2.mean() - 2 * multipliers * er.mean(axis=1)[:, None] + multipliers**2 * rr.mean(axis=1)[:, None]
            if 'full' in groups:
                for key, score in zip(groups['full'], observed.flat, strict=True):
                    groups['full'][key] += float(score)
            if 'level1' in groups:
                level1 = np.mean(e2 - 2 * er + rr, axis=1)
                for key, score in zip(groups['level1'], level1, strict=True):
                    groups['level1'][key] += float(score)
                channel = 1 / np.sqrt(1 + risk[:, None, :] / budgets[None, :, None])
                channel_mse = (e2 - 2 * channel * er[:, None, :] + channel**2 * rr[:, None, :]).mean(axis=-1)
                for key, score in zip(groups['channel_budget'], channel_mse.flat, strict=True):
                    groups['channel_budget'][key] += float(score)
        else:
            weights = 1 / np.sqrt(1 + risk.mean(axis=1)[:, None] / budgets)
            observed = e2.mean() - 2 * weights * er.mean(axis=1)[:, None] + weights**2 * rr.mean(axis=1)[:, None]
            for key, score in zip(groups[method], observed.flat, strict=True):
                groups[method][key] += float(score)


def update_global(scores, e, delta, sigma, scale):
    kappas = tuple(dict.fromkeys(k for k, _ in scores))
    budgets = tuple(dict.fromkeys(b for _, b in scores))
    update_gate_grid({'full': scores}, e, delta, scale, {'full': sigma}, kappas, budgets)


def new_refresh(replay, capture: Callable):
    """Attach variants to Full's normal rolling block refresh."""
    standard = replay.rolling_solution

    def refresh(a, b, n, y2, ca, cb, k, *, alpha, anchor, weak_intercept, shrink,
                scale, score_weights=None, return_floor=False):
        if not shrink or not return_floor:
            return standard(a, b, n, y2, ca, cb, k, alpha=alpha, anchor=anchor,
                            weak_intercept=weak_intercept, shrink=shrink, scale=scale,
                            score_weights=score_weights, return_floor=return_floor)
        beta, used, noise, floor, raw, iid = shared_covariances(
            a, b, n, y2, ca, cb, k, alpha=alpha, anchor=anchor,
            weak_intercept=weak_intercept, scale=scale, score_weights=score_weights)
        capture(raw, iid)
        return beta, used, noise, floor

    return refresh

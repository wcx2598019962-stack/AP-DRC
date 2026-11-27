"""Adapter for frozen V6 features, calibration, engine, and shrinkage."""
from __future__ import annotations

from time import perf_counter

import numpy as np

from phase2_server import ridge as R
from v6matrix import evaluation as E, protocol as S
from v6x import v6 as V

from .replay import ReplayResult, select_policy, update_policy_scores


def replay_v6(cache, p, stop, score, diagnostics, store_forecasts):
    cache.protocol = p
    neighbors, scale, mean, sd = E.preprocess(cache, p)
    stop = min(stop if stop is not None else p["end"]-cache.H+1, p["end"]-cache.H+1)
    test_first = p["test"][0]
    if stop <= test_first:
        raise ValueError("Replay must issue at least one test origin")
    test = np.arange(test_first, stop)
    shape = (len(test), cache.H, p["channels"])
    forecasts = np.empty(shape if store_forecasts else (0, *shape[1:]))
    rhos = np.empty(shape, dtype=np.float32) if diagnostics else None
    names = ("Base", "Offline Ridge", "Online Raw", "Fixed Shrinkage", "Shared V6")
    errors = {name: dict(mse=np.empty(len(test)), mae=np.empty(len(test))) for name in names} if score else {}
    scores = dict.fromkeys(S.ALPHAS, 0.)
    off_scores = scores.copy()
    gates = {(k, b): 0. for k in S.KAPPAS for b in S.BUDGETS}
    fixed = np.zeros(3)
    cset, pset = (set(S.origins(p, name)) for name in ("calibration", "policy"))
    c_first, c_end = p["calibration"]
    a = bvec = None
    count = 0
    models, offline, buf = {}, {}, {}
    elapsed, total_k = 0., 0.
    stream = E.feature_frames(cache, stop, neighbors)
    for _ in range(cache.L, stop):
        clock = perf_counter()
        t, xx, _ = next(stream)
        x = R.standardize(xx, mean, sd)
        if t <= p["fit"][1]-cache.H:
            e = cache.residual(t, p["fit"][1])[None]
            da, db, n = R.moments(x, e)
            if a is None:
                a, bvec = da, db
            else:
                a += da
                bvec += db
            count += n
        if (t-p["anchor"]) % 5 == 0:
            buf[t] = x[0], None
        now = int(V.bucket(t, p["anchor"], p["refresh"]))
        cutoff = now-cache.H-p["window"]+1-p["refresh"]-2
        if t < c_first:
            buf = {q: value for q, value in buf.items() if q >= cutoff}
            continue
        if not models:
            offline = {alpha: R.solve_ridge(a, bvec, count, alpha) for alpha in S.ALPHAS}
            models = {alpha: V.Engine(alpha, cache.H, p["channels"], p["window"], p["refresh"],
                                      p["anchor"], scale) for alpha in S.ALPHAS}
        if t == c_end:
            alpha = E.choose_alpha(scores)
            offline_alpha = E.choose_alpha(off_scores)
            models = {alpha: models[alpha]}
            off_beta = offline[offline_alpha]
        if t == test_first:
            kappa, budget, lam = select_policy(gates, fixed)
            selection = dict(alpha=alpha, kappa=kappa, budget=budget,
                             fixed_lambda=lam, offline_alpha=offline_alpha)
        for strength, engine in models.items():
            if engine.now != now:
                for q, (features, residual) in buf.items():
                    if q+cache.H <= now and residual is None:
                        buf[q] = features, cache.residual(q, now)
                engine.update(now, buf)
            u, s = engine.issue(x, [t], [t])
            mu, sigma = u[0], s[0]
            if t in cset:
                e = cache.residual(t, c_end)
                scores[strength] += float(np.mean((e-mu)**2))
                off = R.predict(x, offline[strength])[0]
                off_scores[strength] += float(np.mean((e-off)**2))
        if t in pset:
            update_policy_scores(gates, fixed, cache.residual(t, test_first), mu, sigma, scale)
        if t >= test_first:
            mu = mu.astype(float)
            rho0 = V.direct_action(mu, sigma, scale, kappa)
            risk = float(np.mean(rho0*rho0*sigma*sigma/scale))
            rho = (1/np.sqrt(1+risk/budget))*rho0
            base = cache.base(t)
            pred = base+rho*mu
            i = t-test_first
            elapsed += perf_counter()-clock
            if store_forecasts:
                forecasts[i] = pred
            if diagnostics:
                rhos[i] = rho
                total_k += len(engine.clusters)
            if score:
                truth = cache.data[t:t+cache.H].astype(float)
                for name, value in zip(names, (base, base+R.predict(x, off_beta)[0], base+mu, base+lam*mu, pred)):
                    err = truth-value
                    errors[name]["mse"][i] = np.mean(err*err)
                    errors[name]["mae"][i] = np.mean(np.abs(err))
        buf = {q: value for q, value in buf.items() if q >= cutoff}
    diag = dict(latency_ms=1000*elapsed/len(test))
    if diagnostics:
        q = np.quantile(rhos, (.1, .5, .9))
        diag.update(rho_mean=float(rhos.mean(dtype=np.float64)), rho_p10=float(q[0]), rho_p50=float(q[1]),
                    rho_p90=float(q[2]), mean_clusters=total_k/len(test))
    return ReplayResult(test, forecasts, selection, errors, diag)

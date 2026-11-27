"""Fit, calibrate, and causally replay Shared V6.5 on frozen backbone arrays."""
from __future__ import annotations

from dataclasses import dataclass, field
from copy import deepcopy
from time import perf_counter
from typing import Iterator, Literal

import numpy as np

from v6matrix import protocol as V6_PROTOCOL
from v6x.v6 import bucket, direct_action

from .core import IssuedBias, Moments, RollingMoments, design, ridge_solution, rolling_solution
from .features import COMPACT_NAMES, FEATURE_NAMES, Blocks, FeatureStream, standardize


ALPHAS = (.1, 1., 10., 50.)
TAUS = (0., .5, 1.)
GAMMAS = (0., .1, .3, 1.)
KAPPAS = (.1, .25, .5, 1., 2., 4.)
BUDGETS = (.005, .01, .02, .04, .08, .16, .32, .64, 1.28)
SHRINK_MODES = ("total", "delta")
DEFAULT_SHRINK_MODE = "delta"
METHOD = "Shared V6.5"


@dataclass(frozen=True)
class SharedV65Config:
    use_prior_anchor: bool = True
    use_block_maturity: bool = True
    use_shrinkage_cov: bool = True
    use_regime_guard: bool = True
    feature_mode: str = "full"
    block_width: int | None = None
    q_short: int | None = None
    q_long: int | None = None
    shrink_mode: Literal["total", "delta"] = DEFAULT_SHRINK_MODE

    @classmethod
    def legacy(cls):
        return cls(False, False, False, False)


V65Options = SharedV65Config


@dataclass
class FrozenFeatures:
    neighbors: np.ndarray
    scale: np.ndarray
    mean: np.ndarray
    sd: np.ndarray


@dataclass
class ReplayResult:
    origins: np.ndarray
    forecasts: np.ndarray
    selection: dict
    errors: dict = field(default_factory=dict)
    diagnostics: dict = field(default_factory=dict)


@dataclass
class CalibratedV65:
    """One in-memory replay session positioned at the first unissued origin."""

    selection: dict
    next_origin: int
    _owner: SharedV65Calibrator = field(repr=False)
    _stream: Iterator = field(repr=False)
    _modes: tuple[str, ...] = field(repr=False)


def origins(p, segment):
    first, end = p[segment]
    values = np.arange(max(first, p["seq_len"]), end-p["horizon"]+1)
    if segment in ("calibration", "policy"):
        values = values[(values-p["anchor"]) % p["stride"] == 0]
    return values


def ranges(first, end, batch=32):
    for start in range(first, end, batch):
        yield start, min(start+batch, end)


def grouped_fit_metadata(cache, first, end):
    """Fit residual scales and neighbors from complete origins in the given prefix."""
    v, h = cache.data.shape[1], cache.H
    totals, cross, per_lead = np.zeros(v), np.zeros((v, v)), np.zeros((h, v))
    for start, stop in ranges(first, end):
        ids = np.arange(start, stop)
        values = cache.data[ids[:, None]+np.arange(h)].astype(np.float64)
        values -= cache.pred[start-cache.L:stop-cache.L]
        rows = values.reshape(-1, v)
        totals += rows.sum(0)
        cross += rows.T @ rows
        per_lead += np.einsum("thv,thv->hv", values, values)
    count = end-first
    centered = cross - np.outer(totals, totals)/(count*h)
    norm = np.sqrt(np.maximum(np.diag(centered), 0.))
    denom = norm[:, None]*norm
    corr = np.divide(centered, denom, out=np.zeros_like(centered), where=denom > 1e-12)
    neighbors = np.full((v, 3), -1, dtype=int)
    for j in range(v):
        ids = sorted((k for k in range(v) if k != j), key=lambda k: (-abs(corr[j, k]), k))
        neighbors[j, :min(3, len(ids))] = ids[:3]
    return neighbors, np.maximum(per_lead/count, 1e-12)


def prior_moments(layout, channels, dims, guarded):
    return [[Moments.zeros(channels, dims) for _ in range(3 if guarded else 1)]
            for _ in layout.slices]


def fit_moments(acc, x, y, layout, states=None):
    for b, (start, end) in enumerate(layout.slices):
        z = design(x[:, start:end])
        yy = y[:, start:end].transpose(2, 0, 1).reshape(z.shape[:2])
        acc[b][0].add(Moments.rows(z, yy))
        if states is not None:
            labels = states[:, start:end].ravel()
            for state in (0, 1):
                mask = labels == state
                if np.any(mask):
                    acc[b][1+state].add(Moments.rows(z[:, mask], yy[:, mask]))


def fit_prior_betas(moments, alpha):
    def solve(m):
        return ridge_solution(m.a, m.b, m.n, alpha, 0., True)

    betas = []
    for pooled, *states in moments:
        fallback = solve(pooled)
        betas.append([solve(m) if m.n >= 2*m.a.shape[-1] else fallback for m in states]
                     if states else [fallback])
    return np.asarray(betas)


def grouped_design(x, layout):
    padded = len(layout.slices)*layout.width
    z = np.zeros((padded, x.shape[1], x.shape[2]+1))
    z[:len(x), :, 0] = 1.
    z[:len(x), :, 1:] = x
    return z.reshape(len(layout.slices), layout.width, x.shape[1], -1).transpose(0, 2, 1, 3)


def gate(mu, sigma, scale, kappa, budget):
    rho0 = direct_action(mu, sigma, scale, kappa)
    risk = np.mean(rho0*rho0*sigma*sigma/scale)
    rho = rho0/np.sqrt(1 + risk/budget)
    return rho*mu, rho


def shrink_forecast(mu, anchor, sigma, scale, kappa, budget, mode):
    if mode not in SHRINK_MODES:
        raise ValueError("Shrink mode must be total or delta")
    if mode == "total" or anchor is None:
        return gate(mu, sigma, scale, kappa, budget)
    delta, rho = gate(mu-anchor, sigma, scale, kappa, budget)
    return anchor+delta, rho


def update_policy_scores(total, fixed, e, mu, sigma, scale):
    mu = mu.astype(float)
    e2 = float(np.mean(e*e))
    fixed += (e2, float(np.mean(e*mu)), float(np.mean(mu*mu)))
    for k in V6_PROTOCOL.KAPPAS:
        rho0 = direct_action(mu, sigma, scale, k)
        raw = rho0*mu
        risk = float(np.mean(rho0*rho0*sigma*sigma/scale))
        er, r2 = float(np.mean(e*raw)), float(np.mean(raw*raw))
        for budget in V6_PROTOCOL.BUDGETS:
            shrink = 1/np.sqrt(1+risk/budget)
            total[k, budget] += e2-2*shrink*er+shrink*shrink*r2


def update_shrink_grid(total, e, signal, sigma, scale):
    e2 = float(np.mean(e*e))
    for k in KAPPAS:
        rho = direct_action(signal, sigma, scale, k)
        raw = rho*signal
        risk = float(np.mean(rho*rho*sigma*sigma/scale))
        er, r2 = float(np.mean(e*raw)), float(np.mean(raw*raw))
        for budget in BUDGETS:
            c = 1/np.sqrt(1+risk/budget)
            total[k, budget] += e2-2*c*er+c*c*r2


def select_policy(scores, fixed):
    kappa, budget = min(scores, key=lambda pair: (scores[pair], -pair[0], pair[1]))
    lambdas = np.arange(101)/100
    best = np.argmin(fixed[0]-2*lambdas*fixed[1]+lambdas*lambdas*fixed[2])
    return kappa, budget, float(lambdas[best])


class MeanModel:
    def __init__(self, params):
        self.alpha, self.tau, self.gamma = params
        self.issued = {}
        self.beta = self.cov = self.noise = self.ridge_floor = self.cluster_count = self.bias = None
        self.bias_stats = None

    def refresh(self, rolling, prior, options, scale, uncertainty):
        if uncertainty:
            if self.bias_stats is None:
                self.bias_stats = IssuedBias(rolling)
            self.bias_stats.advance(self.issued)
        for b, (first, end) in enumerate(rolling.layout.slices):
            for state in range(rolling.states):
                a, bv, n, y2 = rolling.combined(b, state, self.gamma)
                weak = options.use_prior_anchor and self.tau > 0
                anchor = self.tau*prior[b, state] if weak else 0.
                if not uncertainty:
                    self.beta[b, state] = ridge_solution(a, bv, n, self.alpha, anchor, weak)
                    continue
                ca, cb, k, weights = rolling.clustered(b, state, self.gamma)
                beta, cov, noise, ridge_floor = rolling_solution(
                    a, bv, n, y2, ca, cb, k, alpha=self.alpha, anchor=anchor,
                    weak_intercept=weak, shrink=options.use_shrinkage_cov,
                    scale=scale[first:end].min(0), score_weights=weights, return_floor=True,
                )
                self.beta[b, state] = beta
                self.cov[b, state] = cov
                self.noise[b, state] = np.maximum(noise, scale[first:end].min(0))
                self.ridge_floor[b, state] = ridge_floor
                self.cluster_count[b, state] = k
                self.bias[b, state] = self.bias_stats.value(b, state, self.gamma)
        low = min(max(rolling.cache.L, rolling.now-m-rolling.window+1) for m in rolling.layout.maturity)
        self.issued = {t: value for t, value in self.issued.items() if t >= low}

    def allocate(self, rolling):
        self.beta = np.zeros_like(rolling.b)
        self.cov = np.zeros_like(rolling.a)
        self.noise = np.zeros_like(rolling.y2)
        self.ridge_floor = np.zeros_like(rolling.a)
        self.bias = np.zeros_like(rolling.y2)
        self.cluster_count = np.zeros_like(rolling.n)

    def issue(self, t, z, rolling, scale, uncertainty, keep):
        layout = rolling.layout
        h, v = scale.shape
        mu = np.empty((h, v), dtype=np.float32)
        sigma = np.empty_like(mu) if uncertainty else None
        clusters = 0.
        for state in range(rolling.states):
            mask = slice(None) if rolling.flags is None else rolling.flags[t:t+h] == state
            result = np.einsum("bvwd,bvd->bvw", z, self.beta[:, state])
            mu[mask] = result.transpose(0, 2, 1).reshape(-1, v)[:h][mask]
            if uncertainty:
                base_var = np.einsum("bvwd,bvwd->bvw", z @ self.cov[:, state], z)
                var = base_var.transpose(0, 2, 1).reshape(-1, v)[:h]
                if np.any(self.ridge_floor[:, state]):
                    delta_var = np.einsum("bvwd,bvwd->bvw", z @ self.ridge_floor[:, state], z)
                    delta_var = delta_var.transpose(0, 2, 1).reshape(-1, v)[:h]
                    var = var + np.maximum(scale - self.noise[layout.group_index, state], 0.)*delta_var
                bias = self.bias[layout.group_index, state]
                sigma[mask] = np.sqrt(np.maximum(var[mask], 0.) + bias[mask]**2 + 1e-6*scale[mask])
                if rolling.flags is None:
                    clusters = float(self.cluster_count[:, state].mean())
                else:
                    counts = np.bincount(layout.group_index[mask], minlength=len(layout.slices))
                    widths = np.asarray([b-a for a, b in layout.slices])
                    clusters += float(np.mean(self.cluster_count[:, state]*counts/widths))
        if keep:
            self.issued[t] = mu
        return mu, sigma, clusters

    def anchor_prediction(self, t, z, rolling, prior):
        if not self.tau:
            return None
        h, v = rolling.layout.horizon, rolling.channels
        result = np.einsum("bvwd,bsvd->bswv", z, self.tau*prior)
        if rolling.flags is None:
            return result[:, 0].reshape(-1, v)[:h]
        leads = np.arange(h)
        return result[rolling.layout.group_index, rolling.flags[t:t+h], leads % rolling.layout.width]


class SharedV65Calibrator:
    """Causal residual correction for a frozen ArrayCache and contiguous F/C/P/Test."""

    def __init__(self, cache, protocol, options=None, *, regime_flags=None):
        self.cache, self.p = cache, dict(protocol)
        self.options = options or V65Options()
        o, p = self.options, self.p
        if (p["horizon"], p["channels"], p["seq_len"], p["end"]) != (
                cache.H, cache.data.shape[1], cache.L, len(cache.data)):
            raise ValueError("Cache and protocol dimensions disagree")
        segments = [p[s] for s in ("fit", "calibration", "policy", "test")]
        if segments[0][0] < 0 or segments[-1][1] != p["end"] or any(
                a[1] != b[0] for a, b in zip(segments, segments[1:])):
            raise ValueError("Expected contiguous F/C/P/Test segments")
        if cache.L < 1 or min(p[k] for k in ("day", "stride", "window", "refresh")) < 1 or any(
                not len(origins(p, name)) for name in ("fit", "calibration", "policy", "test")):
            raise ValueError("Invalid protocol or segment without complete origins")
        if o.feature_mode not in ("full", "compact"):
            raise ValueError("Feature mode must be full or compact")
        if o.shrink_mode not in SHRINK_MODES:
            raise ValueError("Shrink mode must be total or delta")
        self.flags = None
        if o.use_regime_guard and regime_flags is not None:
            flags = np.asarray(regime_flags)
            if flags.shape != (len(cache.data),) or not np.isin(flags, (0, 1)).all():
                raise ValueError("Known-future regime flags must be a binary vector aligned with truth")
            if np.any(flags) and not np.all(flags):
                self.flags = flags.astype(np.int8, copy=True)
        default_width = min(cache.H, 7) if o.use_block_maturity and p["day"] < 24 else 24
        width = default_width if o.block_width is None else o.block_width
        short = max(7, min(p["day"], 24)) if o.use_block_maturity else 24
        self.short = short if o.q_short is None else o.q_short
        self.long = 7*self.short if o.q_long is None else o.q_long
        if not 1 <= self.short <= self.long:
            raise ValueError("Expected 1 <= q_short <= q_long")
        self.layout = Blocks(cache.H, width, o.use_block_maturity)
        self.feature_names = FEATURE_NAMES if o.feature_mode == "full" else COMPACT_NAMES
        self.dims = len(self.feature_names) + 1

    def _stream(self, neighbors):
        return FeatureStream(self.cache, self.layout, neighbors, self.p["day"],
                             self.short, self.long, self.options.feature_mode, self.flags)

    def _prep(self, end):
        cache, layout = self.cache, self.layout
        first = max(cache.L, self.p["fit"][0])
        stop = end-cache.H+1
        if stop <= first:
            raise ValueError("F prefix has no complete origins for fitting the prior")
        neighbors, scale = grouped_fit_metadata(cache, first, stop)
        stream = self._stream(neighbors)
        shape = (len(layout.slices), self.p["channels"], self.dims-1)
        totals, squares = np.zeros(shape), np.zeros(shape)
        for t in range(cache.L, first):
            stream.tick(t)
        for lo, hi in ranges(first, stop):
            raw = np.stack([stream.frame(t) for t in range(lo, hi)]).astype(np.float64)
            for b, (start, end) in enumerate(layout.slices):
                values = raw[:, start:end]
                totals[b] += values.sum((0, 1))
                squares[b] += np.einsum("ohvp,ohvp->vp", values, values)
        counts = np.asarray([end-start for start, end in layout.slices])[:, None, None]*(stop-first)
        mean = totals/counts
        sd = np.sqrt(np.maximum(squares/counts-mean*mean, 0))
        group = layout.group_index
        return FrozenFeatures(neighbors, scale, mean[group], np.where(sd > 1e-6, sd, 1.)[group])

    def _accumulate(self, stream, frozen, acc, first, stop):
        cache = self.cache
        for t in range(cache.L, first):
            stream.tick(t)
        for lo, hi in ranges(first, stop):
            x = np.stack([standardize(stream.frame(t), frozen.mean, frozen.sd)
                          for t in range(lo, hi)])
            targets = np.arange(lo, hi)[:, None]+np.arange(cache.H)
            y = cache.data[targets].astype(np.float64)
            y -= cache.pred[lo-cache.L:hi-cache.L]
            fit_moments(acc, x, y, self.layout, self.flags[targets] if self.flags is not None else None)

    def _new_fit_moments(self):
        return prior_moments(self.layout, self.p["channels"], self.dims, self.flags is not None)

    def _fit_alpha(self):
        cache, p = self.cache, self.p
        first, last = max(cache.L, p["fit"][0]), p["fit"][1]-cache.H
        split = first + int(.8*(last-first+1))
        # Avoid crossing the chronological split; protect small but valid F segments.
        split = max(first+cache.H, min(split, last))
        if split > last:
            raise ValueError("Prior selection needs complete disjoint train and validation windows inside F")
        prefix = self._prep(split)
        stream, acc = self._stream(prefix.neighbors), self._new_fit_moments()
        self._accumulate(stream, prefix, acc, first, split-cache.H+1)
        trained = {a: fit_prior_betas(acc, a) for a in ALPHAS}
        scores = dict.fromkeys(ALPHAS, 0.)
        for t in range(split-cache.H+1, split):
            stream.tick(t)
        for t in range(split, last+1):
            x = standardize(stream.frame(t), prefix.mean, prefix.sd)
            residual = cache.residual(t, p["fit"][1])
            z = grouped_design(x, self.layout)
            for a, betas in trained.items():
                if self.flags is None:
                    prediction = np.einsum("bvwd,bvd->bwv", z, betas[:, 0])
                    prediction = prediction.reshape(-1, p["channels"])[:cache.H]
                else:
                    prediction = np.einsum("bvwd,bsvd->bswv", z, betas)
                    prediction = prediction[self.layout.group_index, self.flags[t:t+cache.H],
                                            np.arange(cache.H) % self.layout.width]
                error = residual-prediction
                scores[a] += float(np.sum(error*error))
        return min(ALPHAS, key=lambda a: (scores[a], -a))

    def prepare(self):
        frozen = self._prep(self.p["fit"][1])
        prior = np.zeros((len(self.layout.slices), 1 if self.flags is None else 2,
                          self.p["channels"], self.dims))
        alpha_off = None
        if self.options.use_prior_anchor:
            alpha_off = self._fit_alpha()
            acc = self._new_fit_moments()
            self._accumulate(self._stream(frozen.neighbors), frozen, acc,
                             max(self.cache.L, self.p["fit"][0]), self.p["fit"][1]-self.cache.H+1)
            prior = fit_prior_betas(acc, alpha_off)
        return frozen, prior, alpha_off

    def replay(self, *, stop=None, score=False, diagnostics=False, store_forecasts=True, prepared=None):
        """One-shot compatibility interface with the original V6 ablation."""
        o, p, cache = self.options, self.p, self.cache
        legacy_options = V65Options(False, False, False, o.use_regime_guard, shrink_mode=o.shrink_mode)
        if (o == legacy_options and self.flags is None and cache.H % 24 == 0
                and cache.L > 1 and p["stride"] == 5):
            from .legacy import replay_v6
            return replay_v6(cache, p, stop, score, diagnostics, store_forecasts)
        calibrated = self.fit_and_calibrate(prepared=prepared)
        return self.run_online(calibrated, stop=stop, score=score, diagnostics=diagnostics,
                               store_forecasts=store_forecasts)

    def fit_and_calibrate(self, *, compare_modes=False, prepared=None):
        """Fit on F, select mean on C and policy on P, and pause before Test."""
        modes = SHRINK_MODES if compare_modes else (self.options.shrink_mode,)
        stream = self._replay_stream(prepared, modes)
        selection = next(stream)
        return CalibratedV65(deepcopy(selection), self.p["test"][0], self, stream, modes)

    def run_online(self, calibrated, *, stop=None, score=False, diagnostics=False, store_forecasts=True):
        """Issue the next test origins through the exclusive stop, with no refit."""
        if not isinstance(calibrated, CalibratedV65) or calibrated._owner is not self:
            raise ValueError("Calibration must belong to this forecaster")
        o, p, cache = self.options, self.p, self.cache
        stop = min(stop if stop is not None else p["test"][1]-cache.H+1, p["test"][1]-cache.H+1)
        if stop <= calibrated.next_origin:
            raise ValueError("Online replay must issue at least one new origin")
        test_origins = np.arange(calibrated.next_origin, stop)
        shape = (len(test_origins), cache.H, p["channels"])
        forecasts = np.empty(shape if store_forecasts else (0, *shape[1:]), dtype=np.float64)
        modes = calibrated._modes
        rhos = {m: np.empty(shape, dtype=np.float32) for m in modes} if diagnostics else {}
        names = ("Base", "Online Raw", "Fixed Shrinkage", "Anchor-Only", METHOD)
        if len(modes) > 1:
            names += modes
        errors = {name: dict(mse=np.empty(len(test_origins)), mae=np.empty(len(test_origins)))
                  for name in names} if score else {}
        started = perf_counter()
        sum_k = risk_ratio = 0.
        for i, t in enumerate(test_origins):
            base, mu, anchor, corrections, shrinkage, k, max_ratio, lam = next(calibrated._stream)
            calibrated.next_origin = int(t)+1
            forecast = base+corrections[o.shrink_mode]
            if store_forecasts:
                forecasts[i] = forecast
            risk_ratio = max(risk_ratio, max_ratio)
            if diagnostics:
                for mode in modes:
                    rhos[mode][i] = shrinkage[mode]
                sum_k += k
            if score:
                report = {"Base": base, "Online Raw": base+mu, "Fixed Shrinkage": base+lam*mu,
                          "Anchor-Only": base if anchor is None else base+anchor, METHOD: forecast}
                if len(modes) > 1:
                    report.update({m: base+corrections[m] for m in modes})
                truth = cache.data[t:t+cache.H].astype(float)
                for name, pred in report.items():
                    err = truth-pred
                    errors[name]["mse"][i], errors[name]["mae"][i] = np.mean(err*err), np.mean(np.abs(err))
        diag = {"latency_ms": 1000*(perf_counter()-started)/len(test_origins),
                "max_risk_budget_ratio": risk_ratio}
        if diagnostics:
            details = {}
            for mode, rho in rhos.items():
                q = np.quantile(rho, (.1, .5, .9))
                details[mode] = dict(rho_mean=float(rho.mean(dtype=np.float64)),
                                     rho_p10=float(q[0]), rho_p50=float(q[1]), rho_p90=float(q[2]))
            diag.update(**details[o.shrink_mode], mean_clusters=sum_k/len(test_origins), shrinkage=details)
        return ReplayResult(test_origins, forecasts, deepcopy(calibrated.selection), errors, diag)

    def _replay_stream(self, prepared, modes, *, policy_observer=None):
        o, p, cache = self.options, self.p, self.cache
        frozen, prior, alpha_off = self.prepare() if prepared is None else prepared
        stream = self._stream(frozen.neighbors)
        rolling = RollingMoments(cache, p, self.layout, self.dims, self.flags, o.use_shrinkage_cov)
        candidates = [(a, tau, gamma) for a in (ALPHAS if o.use_prior_anchor else V6_PROTOCOL.ALPHAS)
                      for tau in (TAUS if o.use_prior_anchor else (0.,))
                      for gamma in (GAMMAS if self.flags is not None else (1.,))]
        models = {key: MeanModel(key) for key in candidates}
        for model in models.values():
            model.allocate(rolling)
        cal = dict.fromkeys(candidates, 0.)
        policies = {mode: {(k, b): 0. for k in KAPPAS for b in BUDGETS} for mode in modes}
        fixed = np.zeros(3)
        cset, pset = (set(origins(p, seg)) for seg in ("calibration", "policy"))
        c_first, c_end = p["calibration"]
        test_first, test_end = p["test"]
        buf, pending_c, pending_p = {}, {}, {}
        choice = None
        for t in range(cache.L, test_end-cache.H+1):
            now = int(bucket(t, p["anchor"], p["refresh"]))
            grid = (t-p["anchor"]) % p["stride"] == 0
            train_cutoff = now-cache.H-p["window"]+1
            if now != rolling.now:
                buf = {origin: value for origin, value in buf.items()
                       if origin >= train_cutoff-p["refresh"]*2}
            if t-cache.H in pending_c:
                values = pending_c.pop(t-cache.H)
                e = cache.residual(t-cache.H, t)
                for key, mu in values.items():
                    cal[key] += float(np.mean((e-mu)**2))
            if t-cache.H in pending_p:
                mu, anchor, sigma = pending_p.pop(t-cache.H)
                e = cache.residual(t-cache.H, t)
                if policy_observer is not None:
                    policy_observer(e, mu, anchor)
                fixed += (np.mean(e*e), np.mean(e*mu), np.mean(mu*mu))
                if anchor is None and len(modes) > 1:
                    update_shrink_grid(policies[modes[0]], e, mu, sigma, frozen.scale)
                    policies[modes[1]] = policies[modes[0]]
                else:
                    for mode in modes:
                        if mode == "delta" and anchor is not None:
                            update_shrink_grid(policies[mode], e-anchor, mu-anchor, sigma, frozen.scale)
                        else:
                            update_shrink_grid(policies[mode], e, mu, sigma, frozen.scale)
            if t == c_end:
                choice = min(cal, key=lambda x: (cal[x], -x[0], -x[1], -x[2]))
                models = {choice: models[choice]}
            if t == test_first:
                picked = {m: select_policy(values, fixed) for m, values in policies.items()}
                kappa, budget, lam = picked[o.shrink_mode]
                selection = dict(alpha=choice[0], tau=choice[1], gamma=choice[2],
                                 alpha_off=alpha_off, kappa=kappa, budget=budget, fixed_lambda=lam,
                                 shrink_mode=o.shrink_mode,
                                 policies={m: dict(kappa=k, budget=b) for m, (k, b, _) in picked.items()})
                yield selection
            stats = stream.tick(t)
            if grid or t >= test_first:
                x = standardize(stream.frame(t, stats), frozen.mean, frozen.sd)
            if grid:
                buf[t] = x
            if t < c_first:
                continue
            if rolling.now != now:
                rolling.advance(now, buf.__getitem__)
                for model in models.values():
                    model.refresh(rolling, prior, o, frozen.scale, choice is not None)
            elif t == c_end:
                # The selected C model may enter P between refresh boundaries.
                models[choice].refresh(rolling, prior, o, frozen.scale, True)
            if not grid and t < test_first:
                continue
            z = grouped_design(x, self.layout)
            if t < c_end:
                values = {key: model.issue(t, z, rolling, frozen.scale, False, True)[0]
                          for key, model in models.items()}
                if t in cset:
                    pending_c[t] = values
                continue
            mu, sigma, k = models[choice].issue(t, z, rolling, frozen.scale, True, grid)
            mu = mu.astype(float)
            anchor = models[choice].anchor_prediction(t, z, rolling, prior)
            if t < test_first:
                if t in pset:
                    pending_p[t] = mu, anchor, sigma
                continue
            corrections, shrinkage = {}, {}
            max_ratio = 0.
            for mode, (kappa, budget, _) in picked.items():
                if mode == "delta" and anchor is None and "total" in corrections:
                    corrections[mode], shrinkage[mode] = corrections["total"], shrinkage["total"]
                    continue
                corrections[mode], rho = shrink_forecast(mu, anchor, sigma, frozen.scale, kappa, budget, mode)
                shrinkage[mode] = rho
                max_ratio = max(max_ratio, float(np.mean(rho*rho*sigma*sigma/frozen.scale)/budget))
            yield cache.base(t), mu, anchor, corrections, shrinkage, k, max_ratio, lam


SharedV65 = SharedV65Calibrator

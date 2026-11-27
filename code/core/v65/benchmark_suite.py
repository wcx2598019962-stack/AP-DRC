"""Paired residual calibration on one frozen, contiguous prediction cache."""
from __future__ import annotations

import math
import sys
from time import perf_counter
from typing import Optional

import numpy as np

from phase2_server import ridge as ridge
from v6matrix import evaluation as legacy
from v6matrix import protocol as matrix
from v6matrix.cache import ArrayCache
from v6x.v6 import bucket

from .core import design, ridge_solution
from .features import residual_block, standardize
from .replay import (
    METHOD as SEALED_METHOD, SharedV65Calibrator, V65Options, fit_moments,
    grouped_design, origins, prior_moments,
)

METHODS = (
    "Base", "Damped EMA", "Offline Ridge", "RLS-FF", "V6.5 Raw",
    "V6.5 Delta-Fixed", "Shared V6", "Shared V6.5 (delta)",
)
REFERENCES = ("Base", "Offline Ridge", "V6.5 Delta-Fixed")
EMA_RATES = (.02, .05, .1, .2, .4)
EMA_DAMPING = (0., .1, .2, .35, .5, .7, .85, 1.)
FF_RATES = (.90, .95, .98, .995)
FF_ALPHAS = (.1, 1., 10., 50.)
FIXED_GRID = np.arange(101) / 100
EPS = 1e-8


class _PromotedPredictions:
    """Apply the quantization only when writing the cache, not during arithmetic."""

    def __init__(self, predictions):
        self._predictions = predictions
        self.shape = predictions.shape
        self._mmap = getattr(predictions, "_mmap", None)

    def __len__(self):
        return len(self._predictions)

    def __getitem__(self, index):
        return np.asarray(self._predictions[index], dtype=np.float32)


def _working_cache(cache, data=None):
    pred = cache.pred
    if getattr(pred, "dtype", None) == np.float16:
        pred = _PromotedPredictions(pred)
    result = ArrayCache(cache.data if data is None else data, pred, cache.L, cache.H)
    if hasattr(cache, "path"):
        result.path = cache.path
    return result


def wape(abs_error_sum, abs_target_sum):
    return float(abs_error_sum / max(abs_target_sum, EPS))


def diebold_mariano(loss, reference, horizon, eval_stride=1):
    """Two-sided asymptotic DM on paired origin losses, with Bartlett HAC."""
    loss = np.asarray(loss, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    if (loss.ndim != 1 or loss.shape != reference.shape or not loss.size
            or horizon < 1 or eval_stride < 1):
        raise ValueError("Expected nonempty paired 1-D losses and positive horizon/stride")
    diff = loss - reference
    if not np.isfinite(diff).all():
        raise ValueError("Nonfinite paired loss differential")
    requested = max(1, horizon // eval_stride)
    lag = min(requested, len(diff) - 1)
    summary = dict(lag=int(requested), effective_lag=int(lag),
                   mean_loss_difference=float(diff.mean()))
    scale = np.max(np.abs(diff))
    if not scale:
        return dict(**summary, statistic=0., p_value=1., status="identical")
    if len(diff) == 1:
        return dict(**summary, statistic=0., p_value=1., status="insufficient_origins")
    if np.all(diff == diff[0]):
        return dict(**summary, statistic=math.copysign(math.sqrt(sys.float_info.max), diff[0]),
                    p_value=0., status="constant_nonzero_difference_limit")
    diff = diff / scale
    n = len(diff)
    mean = float(diff.mean())
    centered = diff - mean
    variance = float(centered @ centered)
    for k in range(1, lag + 1):
        variance += 2. * (1. - k / (lag + 1)) * float(centered[k:] @ centered[:-k])
    # A Bartlett kernel is positive semidefinite. This fallback accounts
    # for cancellation in near-degenerate floating-point input.
    if variance <= 0.:
        kernel_sums = np.convolve(centered, np.ones(lag + 1))
        variance = float(kernel_sums @ kernel_sums) / (lag + 1)
    statistic = n * mean / math.sqrt(variance)
    return dict(**summary, statistic=statistic, p_value=math.erfc(abs(statistic) / math.sqrt(2)),
                status="ok")


def safety_windows(loss, reference, width=24):
    """Full, consecutive non-overlapping windows of paired origin MSE."""
    loss, reference = np.asarray(loss, dtype=float), np.asarray(reference, dtype=float)
    if loss.ndim != 1 or loss.shape != reference.shape or width < 1:
        raise ValueError("Expected paired 1-D losses and a positive window width")
    n, remainder = divmod(len(loss), width)
    if not n:
        return dict(ntr=0., p95=0., max=0., n_windows=0, discarded_origins=remainder)
    a = loss[:n * width].reshape(n, width).mean(1)
    b = reference[:n * width].reshape(n, width).mean(1)
    relative = (a - b) / np.maximum(b, EPS)
    return dict(ntr=float(np.mean(a > b)), p95=float(np.quantile(relative, .95)),
                max=float(relative.max()), n_windows=n, discarded_origins=remainder)


def _peak_rss_mb():
    if sys.platform == "win32":
        import psutil
        mem = psutil.Process().memory_info()
        return mem.peak_wset / 2**20
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 1024)


def _loss(truth, forecast):
    error = np.asarray(truth, dtype=float) - forecast
    return np.mean(error * error), np.mean(np.abs(error))


def evaluate_legacy(cache, protocol, offline_only=False):
    """Exact V6 matrix comparator and its static Offline Ridge entry point."""
    cache = _working_cache(cache)
    p = protocol
    cache.protocol = p
    if cache.H % 24 or p["fit"][0] != 0 or p["stride"] != 5 or cache.L < 2:
        return _generalized_legacy(cache, p, offline_only)
    if not offline_only:
        result, _, _ = legacy.evaluate(cache, p)
        losses = {name: np.column_stack([result["errors"][name][metric] for metric in ("mse", "mae")])
                  for name in ("Base", "Offline Ridge", "Shared V6")}
        return losses, result["selection"], {name: result["latency_ms"][name] for name in losses}

    neighbors, _, mean, sd = legacy.preprocess(cache, p)
    test = origins(p, "test")
    cset = set(origins(p, "calibration"))
    losses = {name: np.empty((len(test), 2)) for name in ("Base", "Offline Ridge")}
    latency = dict.fromkeys(losses, 0.)
    off_grid = dict.fromkeys(matrix.ALPHAS, 0.)
    a = b = None
    n = 0
    for t, raw, _ in legacy.feature_frames(cache, int(test[-1]) + 1, neighbors):
        started = perf_counter()
        x = ridge.standardize(raw, mean, sd)
        if t <= p["fit"][1] - cache.H:
            da, db, count = ridge.moments(x, cache.residual(t, p["fit"][1])[None])
            if a is None:
                a, b = da, db
            else:
                a += da
                b += db
            n += count
        if t == p["calibration"][0]:
            models = {alpha: ridge.solve_ridge(a, b, n, alpha) for alpha in matrix.ALPHAS}
        if t in cset:
            e = cache.residual(t, p["calibration"][1])
            for alpha, model in models.items():
                off_grid[alpha] += float(np.mean((e - ridge.predict(x, model)[0]) ** 2))
        if t == p["calibration"][1]:
            chosen = legacy.choose_alpha(off_grid)
            coefficient = models[chosen]
        if t >= test[0]:
            base = cache.base(t)
            pred = base + ridge.predict(x, coefficient)[0]
            latency["Offline Ridge"] += perf_counter() - started
            i = t - test[0]
            truth = cache.data[t:t + cache.H]
            losses["Base"][i] = _loss(truth, base)
            losses["Offline Ridge"][i] = _loss(truth, pred)
    return losses, {"offline_alpha": chosen}, {name: 1000 * v / len(test) for name, v in latency.items()}


def _generalized_legacy(cache, p, offline_only):
    """Extend whole-horizon comparators to short or nonstandard warehouse horizons."""
    model = SharedV65Calibrator(cache, p, V65Options.legacy())
    frozen = model._prep(p["fit"][1])
    features = model._stream(frozen.neighbors)
    layout, dims = model.layout, model.dims
    n_channels = p["channels"]
    acc = prior_moments(layout, n_channels, dims, False)
    strengths = matrix.ALPHAS
    scores = dict.fromkeys(strengths, 0.)
    test = origins(p, "test")
    cset = set(origins(p, "calibration"))
    complete_fit = p["fit"][1] - cache.H
    c_begin, c_end = p["calibration"]
    losses = {method: np.empty((len(test), 2)) for method in ("Base", "Offline Ridge")}
    timings = dict.fromkeys(losses, 0.)
    for t in range(cache.L, int(test[-1]) + 1):
        begin = perf_counter()
        stats = features.tick(t)
        if t == c_begin:
            betas = {alpha: np.stack([ridge_solution(m.a, m.b, m.n, alpha, 0., False)
                                     for (m,) in acc]) for alpha in strengths}
        if t == c_end:
            chosen = legacy.choose_alpha(scores)
            betas = {chosen: betas[chosen]}
        fitting = p["fit"][0] <= t <= complete_fit
        if fitting or t in cset or t >= test[0]:
            x = standardize(features.frame(t, stats), frozen.mean, frozen.sd)
        if fitting:
            e = cache.residual(t, p["fit"][1])
            fit_moments(acc, x[None], e[None], layout)
        elif t in cset or t >= test[0]:
            z = grouped_design(x, layout)
            if t in cset:
                target = cache.residual(t, c_end)
            for alpha, beta in betas.items():
                pred = np.einsum("bvwd,bvd->bwv", z, beta).reshape(-1, n_channels)[:cache.H]
                if t in cset:
                    scores[alpha] += _loss(target, pred)[0]
            if t >= test[0]:
                base = cache.base(t)
                forecast = base + pred
                timings["Offline Ridge"] += perf_counter() - begin
                i = t - test[0]
                truth = cache.data[t:t + cache.H]
                losses["Base"][i] = _loss(truth, base)
                losses["Offline Ridge"][i] = _loss(truth, forecast)
    selection = dict(offline_alpha=chosen, reference_variant="generalized_whole_horizon")
    timing = {name: 1000 * value / len(test) for name, value in timings.items()}
    if not offline_only:
        replay = model.replay(score=True, store_forecasts=False)
        losses["Shared V6"] = np.column_stack([replay.errors[SEALED_METHOD][m] for m in ("mse", "mae")])
        timing["Shared V6"] = replay.diagnostics["latency_ms"]
        selection.update(replay.selection)
    return losses, selection, timing


def _ema(cache, p, layout, stop, metadata):
    selections = set(origins(p, "calibration")) | set(origins(p, "policy"))
    first = p["test"][0]
    delay = np.asarray(layout.maturity)[layout.group_index]
    lead = np.arange(cache.H)
    state = np.zeros((len(EMA_RATES), cache.H, p["channels"]))
    rates = np.asarray(EMA_RATES)[:, None, None]
    damping = np.asarray(EMA_DAMPING)
    score = np.zeros((len(EMA_RATES), len(EMA_DAMPING)))
    for t in range(cache.L, stop):
        if t == first:
            index, j = min(np.ndindex(score.shape), key=lambda ij: (score[ij], damping[ij[1]], ij[0]))
            gamma = float(damping[j])
            metadata.update(smoothing=EMA_RATES[index], damping=gamma)
            state = state[index:index + 1]
            rates = rates[index:index + 1]
            yield None
        issued = t - delay
        valid = issued >= cache.L
        ii, hh = issued[valid], lead[valid]
        e = cache.data[ii + hh].astype(float) - cache.pred[ii - cache.L, hh]
        old = state[:, valid]
        state[:, valid] = np.where((ii == cache.L)[None, :, None], e, old + rates * (e - old))
        if t in selections:
            target = cache.residual(t, p["test"][0])
            cross = np.einsum("lhv,hv->l", state, target)
            energy = np.einsum("lhv,lhv->l", state, state)
            score += energy[:, None] * damping**2 - 2 * cross[:, None] * damping
        if t >= first:
            yield (cache.base(t) + gamma * state[0],)
        if (t - cache.L) % 256 == 0:
            cache.release_pages()


def _rls(cache, p, calibrator, frozen, stop, metadata):
    layout, dims = calibrator.layout, calibrator.dims
    stream = calibrator._stream(frozen.neighbors)
    cset = set(origins(p, "calibration"))
    c_first, c_end = p["calibration"]
    test_start = p["test"][0]
    stride, anchor, refresh = (p[name] for name in ("stride", "anchor", "refresh"))
    channels = p["channels"]
    pairs = [(beta, alpha) for beta in FF_RATES for alpha in FF_ALPHAS]
    scores = dict.fromkeys(pairs, 0.)
    betas = {pair: np.zeros((len(layout.slices), channels, dims)) for pair in pairs}
    a = {beta: np.zeros((len(layout.slices), channels, dims, dims)) for beta in FF_RATES}
    b = {beta: np.zeros((len(layout.slices), channels, dims)) for beta in FF_RATES}
    issued = {}
    previous = cache.L - 1
    for t in range(cache.L, stop):
        if t == test_start:
            yield None
        now = int(bucket(t, anchor, refresh))
        grid = (t - anchor) % stride == 0
        stats = stream.tick(t)
        x = None
        if grid or t >= test_start:
            x = standardize(stream.frame(t, stats), frozen.mean, frozen.sd)
            if grid:
                issued[t] = x
        if t == c_end:
            best = min(pairs, key=lambda pair: (scores[pair], -pair[1], -pair[0]))
            metadata.update(forgetting_factor=best[0], alpha=best[1])
            betas = {best: betas[best]}
            a, b = {best[0]: a[best[0]]}, {best[0]: b[best[0]]}
        if now > previous:
            for g, (lo, hi) in enumerate(layout.slices):
                mature = layout.maturity[g]
                first = max(cache.L, previous - mature + 1)
                first += (anchor - first) % stride
                ids = range(first, now - mature + 1, stride)
                if ids:
                    source = np.stack([issued[q][lo:hi] for q in ids])
                    target = np.stack([residual_block(cache, q, lo, hi, now, mature) for q in ids])
                    z = design(source)
                    yy = target.transpose(2, 0, 1).reshape(channels, -1)
                    delta_a = z.swapaxes(-1, -2) @ z
                    delta_b = np.einsum("vnd,vn->vd", z, yy)
                else:
                    delta_a = delta_b = 0.
                for beta in a:
                    a[beta][g] *= beta
                    b[beta][g] *= beta
                    a[beta][g] += delta_a
                    b[beta][g] += delta_b
            previous = now
            issued = {q: value for q, value in issued.items() if q > now - max(layout.maturity)}
            if t >= c_first:
                for (beta, alpha), coef in betas.items():
                    coef[...] = ridge_solution(a[beta], b[beta], 1, alpha, 0., False)
        elif t == c_first:
            for (beta, alpha), coef in betas.items():
                coef[...] = ridge_solution(a[beta], b[beta], 1, alpha, 0., False)
        if t in cset or t >= test_start:
            z = grouped_design(x, layout)
            if t in cset:
                target = cache.residual(t, c_end)
            for pair, coef in betas.items():
                prediction = np.einsum("bvwd,bvd->bwv", z, coef).reshape(-1, channels)[:cache.H]
                if t in cset:
                    scores[pair] += _loss(target, prediction)[0]
            if t >= test_start:
                yield (cache.base(t) + prediction,)
        if (t - cache.L) % 256 == 0:
            cache.release_pages()


def _v65(calibrator, prepared, stop, metadata):
    sums = np.zeros(2)

    def observe_policy(residual, mu, anchor):
        if anchor is None:
            anchor = 0.
        delta = mu - anchor
        sums[0] += np.mean((residual - anchor) * delta)
        sums[1] += np.mean(delta * delta)

    stream = calibrator._replay_stream(prepared, ("delta",), policy_observer=observe_policy)
    metadata.update(next(stream))
    fixed = float(FIXED_GRID[np.argmin(sums[1] * FIXED_GRID**2 - 2 * sums[0] * FIXED_GRID)])
    metadata["delta_fixed_lambda"] = fixed
    cache = calibrator.cache
    yield None
    for t in range(calibrator.p["test"][0], stop):
        base, mu, anchor, corrections, _, _, _, _ = next(stream)
        if anchor is None:
            anchor = 0.
        yield base + mu, base + anchor + fixed * (mu - anchor), base + corrections["delta"]
        if (t - cache.L) % 256 == 0:
            cache.release_pages()


def _new_streams(cache, p, stop, regime_flags=None):
    calibrator = SharedV65Calibrator(cache, p, regime_flags=regime_flags)
    prepared = calibrator.prepare()
    configs = {}, {}, {}
    streams = (
        (("Damped EMA",), _ema(cache, p, calibrator.layout, stop, configs[0])),
        (("RLS-FF",), _rls(cache, p, calibrator, prepared[0], stop, configs[1])),
        (("V6.5 Raw", "V6.5 Delta-Fixed", "Shared V6.5 (delta)"), _v65(calibrator, prepared, stop, configs[2])),
    )
    return streams, configs


def audit_causality(cache, protocol, *, cutoffs=None, regime_flags=None):
    """Re-fit/replay each new stream after perturbing all labels from a cutoff."""
    p = protocol
    first = int(p["test"][0])
    test_end = int(p["test"][1] - cache.H + 1)
    if cutoffs is None:
        cutoffs = (min(first + p["refresh"], test_end - 1),)
    if not cutoffs or any(not first <= t < test_end for t in cutoffs):
        raise ValueError("Perturbation cutoffs must be valid test origins")

    def prefix(data, stop):
        active = _working_cache(cache, data)
        streams, _ = _new_streams(active, p, stop, regime_flags)
        result = {}
        for names, stream in streams:
            next(stream)
            rows = list(stream)
            result.update({name: np.stack([row[i] for row in rows]) for i, name in enumerate(names)})
        return result

    # Keep the layout and address fixed between replays. In particular,
    # changing a column-major CSV buffer to a row-major copy changes some
    # floating-point reductions even when the labels themselves are unchanged.
    audit_data = cache.data.copy(order="K")
    baseline = prefix(audit_data, max(cutoffs) + 1)
    differences = dict.fromkeys(baseline, 0.)
    for cutoff in cutoffs:
        audit_data[cutoff:] = cache.data[cutoff:] + 1e6
        other = prefix(audit_data, cutoff + 1)
        audit_data[cutoff:] = cache.data[cutoff:]
        for method, forecasts in other.items():
            diff = np.max(np.abs(forecasts - baseline[method][:len(forecasts)]))
            differences[method] = max(differences[method], float(diff))
    return dict(cutoffs=list(cutoffs), perturbation=1e6, per_method=differences,
                max_abs_diff=max(differences.values()))


def evaluate(cache, protocol, regime_flags: Optional[np.ndarray] = None):
    """Score every method on identical forecasts, truth and test origins.

    Known-in-advance binary regime flags can be supplied for the sealed V6.5
    and its feature streams. A memmap works without a full prediction copy.
    """
    started = perf_counter()
    p = protocol
    cache = _working_cache(cache)
    test = origins(p, "test")
    legacy_losses, old_selection, latency = evaluate_legacy(cache, p)
    peak = dict.fromkeys(legacy_losses, _peak_rss_mb())
    cache.release_pages()
    streams, (ema, rls, shared) = _new_streams(cache, p, int(test[-1]) + 1, regime_flags)
    losses = dict(legacy_losses)
    for names, stream in streams:
        values = np.empty((len(test), len(names), 2))
        elapsed = 0.
        next(stream)
        for i, t in enumerate(test):
            clock = perf_counter()
            forecasts = next(stream)
            elapsed += perf_counter() - clock
            truth = cache.data[t:t + cache.H]
            values[i] = [_loss(truth, forecast) for forecast in forecasts]
        # Finish the generator before allocating the next method state.
        stream.close()
        for i, method in enumerate(names):
            losses[method] = values[:, i]
            latency[method] = 1000 * elapsed / len(test)
            peak[method] = _peak_rss_mb()
        cache.release_pages()

    mse = np.column_stack([losses[m][:, 0] for m in METHODS])
    mae = np.column_stack([losses[m][:, 1] for m in METHODS])
    abs_y = np.array([np.mean(np.abs(cache.data[t:t + cache.H].astype(float))) for t in test])
    count = np.full(len(test), cache.H * p["channels"], dtype=np.int64)
    abs_total = abs_y @ count
    if not np.isfinite(mse).all() or not np.isfinite(mae).all() or not np.isfinite(abs_total):
        raise ValueError("Nonfinite forecast losses or targets")
    metrics = {}
    stride = 1 if len(test) < 2 else int(test[1] - test[0])
    for j, method in enumerate(METHODS):
        vs_base = safety_windows(mse[:, j], mse[:, 0])
        vs_offline = safety_windows(mse[:, j], mse[:, METHODS.index("Offline Ridge")])
        metrics[method] = dict(mse=float(mse[:, j].mean()), mae=float(mae[:, j].mean()),
                               wape=wape(mae[:, j] @ count, abs_total),
                               NTR_vs_Base=vs_base["ntr"],
                               Worst_Win_Deg_vs_Base={k: vs_base[k] for k in ("p95", "max")},
                               Worst_Win_Deg_vs_Offline={k: vs_offline[k] for k in ("p95", "max")},
                               dm={ref: diebold_mariano(mse[:, j], mse[:, METHODS.index(ref)], cache.H, stride)
                                   for ref in REFERENCES},
                               peak_rss_mb=peak[method], **{"ms/origin": latency[method]})
    arrays = dict(origins=test, method_names=np.asarray(METHODS), mse=mse, mae=mae, abs_y=abs_y, count=count)
    selection = {"Base": {}, "Damped EMA": ema,
                 "Offline Ridge": {"alpha": old_selection["offline_alpha"],
                                   "reference_variant": old_selection.get("reference_variant", "official_matrix")},
                 "RLS-FF": rls, "V6.5 Raw": {k: shared[k] for k in ("alpha", "tau", "gamma", "alpha_off")},
                 "V6.5 Delta-Fixed": {"lambda": shared["delta_fixed_lambda"], "alpha": shared["alpha"],
                                      "tau": shared["tau"], "gamma": shared["gamma"], "alpha_off": shared["alpha_off"]},
                 "Shared V6": old_selection, "Shared V6.5 (delta)": shared}
    metadata = dict(selection=selection, eval_stride=stride, safety_window_size=24,
                    safety_full_windows=vs_base["n_windows"], safety_tail_origins=vs_base["discarded_origins"],
                    peak_rss_mb=_peak_rss_mb(), seconds=perf_counter() - started,
                    latency_scope="CPU replay on frozen forecasts, including causal updates; V6.5 variants share one online model pass",
                    rss_scope="process high-water mark at completion of each method, in MiB")
    return metrics, arrays, metadata

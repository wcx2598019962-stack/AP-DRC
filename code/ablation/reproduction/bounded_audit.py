"""Audit one issue step from live replay state without replaying any prefix."""

from copy import deepcopy
from inspect import getsource
from textwrap import dedent
from time import perf_counter

import numpy as np


def protected_origins(p, stop):
    stride = p['stride']
    boundaries = {'C_end': p['calibration'][1], 'Test_start': p['test'][0]}
    out = {}
    for name, boundary in boundaries.items():
        last_grid = boundary - (boundary - p['anchor']) % stride
        window = list(range(last_grid - 4 * stride, last_grid + 1, stride))
        if name == 'Test_start' and last_grid != boundary:
            window = [*window[1:], boundary]
        for origin in window:
            if origin <= stop and origin >= p['calibration'][0]:
                out[origin] = name, boundary
    if len(out) != 10:
        raise ValueError('Expected ten distinct protected issue origins')
    return out


class BoundaryAudit:
    def __init__(self, replay, cache, protocol):
        self.replay = replay
        self.native_model = replay.MeanModel
        self.cache = cache
        self.origins = protected_origins(protocol, protocol['test'][0])
        self.poisoned = {}
        for _, cutoff in self.origins.values():
            if cutoff not in self.poisoned:
                data = cache.data.copy(order='K')
                data[cutoff:] += 1e6
                self.poisoned[cutoff] = data
        self.checks = []

    def install(self, engine):
        fn = type(engine)._replay_stream
        source = dedent(getsource(fn))
        line = '        stats = stream.tick(t)'
        if source.count(line) != 1:
            raise RuntimeError('Replay checkpoint insertion site changed')
        source = source.replace(line, '        _audit_step(locals())\n' + line)
        namespace = dict(fn.__globals__, _audit_step=self.step)
        # Resolve patched MeanModel and grid routines from the live replay namespace.
        for name in ('MeanModel', 'RollingMoments', 'update_shrink_grid'):
            namespace[name] = getattr(self.replay, name)
        exec(compile(source, fn.__code__.co_filename, 'exec'), namespace)
        engine._replay_stream = namespace['_replay_stream'].__get__(engine, type(engine))

    def step(self, state):
        t = state['t']
        if t not in self.origins:
            return
        boundary, cutoff = self.origins[t]
        start = perf_counter()
        original, changed = self.issue(state, self.cache.data), self.issue(state, self.poisoned[cutoff])
        if original.keys() != changed.keys() or not original:
            raise RuntimeError('Protected issue methods disagree')
        for method, left in original.items():
            maximum = float(np.max(np.abs(left - changed[method])))
            self.checks.append(dict(boundary=boundary, method=method, origin=t, cutoff=cutoff,
                                    perturbation=1e6, max_abs_diff=maximum, passed=maximum == 0.))
            if maximum != 0.:
                raise RuntimeError(f'Future perturbation changed {method} at {t}: {maximum}')
        self.checks[-1]['paired_checkpoint_wall_seconds'] = perf_counter() - start

    def issue(self, state, data):
        t, now, grid, choice = (state[k] for k in ('t', 'now', 'grid', 'choice'))
        frozen, prior, options = (state[k] for k in ('frozen', 'prior', 'o'))
        source = self.cache
        # The frozen forecast mapping stays shared; deepcopy only mutable replay state.
        cache = type(source)(data, source.pred, source.L, source.H)
        stream, rolling, models = deepcopy((state['stream'], state['rolling'], state['models']),
                                            {id(source): cache})
        frame = stream.frame(t, stream.tick(t))
        x = self.replay.standardize(frame, frozen.mean, frozen.sd)
        buf = dict(state['buf'])
        if grid:
            buf[t] = x
        if rolling.now != now:
            rolling.advance(now, buf.__getitem__)
            for model in models.values():
                self.native_model.refresh(model, rolling, prior, options, frozen.scale, choice is not None)
        elif t == state['c_end']:
            self.native_model.refresh(models[choice], rolling, prior, options, frozen.scale, True)
        z = self.replay.grouped_design(x, state['self'].layout)
        results = {}
        for key, model in models.items():
            mu, sigma, _ = self.native_model.issue(model, t, z, rolling, frozen.scale, choice is not None, grid)
            base = cache.base(t)
            results[f'raw_{key}'] = base + mu
            if t >= state['test_first']:
                anchor = model.anchor_prediction(t, z, rolling, prior)
                for mode, (kappa, budget, _) in state['picked'].items():
                    correction, _ = self.replay.shrink_forecast(mu.astype(float), anchor, sigma, frozen.scale,
                                                                  kappa, budget, mode)
                    results[mode] = base + correction
        return results

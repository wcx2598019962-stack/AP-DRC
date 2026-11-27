"""Causal horizon blocks and residual features for Shared V6.5."""
from __future__ import annotations

import numpy as np

from v6x.v6 import FEATURE_NAMES, ResidualWindows, context_stats, path_slope


COMPACT = (0, 2, 3, 4, 6, 7, 8, 9, 10, 11, 18, 25)
COMPACT_NAMES = tuple(FEATURE_NAMES[i] for i in COMPACT)


class Blocks:
    def __init__(self, horizon, width, mature_by_block):
        if horizon < 1 or width < 1:
            raise ValueError("Horizon and block width must be positive")
        self.slices = tuple((start, min(start+width, horizon)) for start in range(0, horizon, width))
        self.maturity = tuple(end if mature_by_block else horizon for _, end in self.slices)
        self.horizon = horizon
        self.width = min(width, horizon)
        self.group_index = np.repeat(np.arange(len(self.slices)), [b-a for a, b in self.slices])


def residual_block(cache, origin, start, end, now, maturity):
    if origin + maturity > now or end > maturity:
        raise ValueError("Attempted immature block label access")
    return (cache.data[origin+start:origin+end].astype(np.float64)
            - cache.base(origin)[start:end].astype(np.float64))


class BlockHistory:
    """Rolling windows over the mature origins, vectorized across lead times."""

    def __init__(self, size, channels, short, long):
        self.ring = np.zeros((long, size, channels))
        self.sums = np.zeros((2, size, channels))
        self.short_squares = np.zeros((size, channels))
        self.short, self.long, self.count = short, long, 0

    def push(self, residual, available):
        pos = self.count % self.long
        old_long = self.ring[pos]
        old_short = self.ring[(self.count-self.short) % self.long] if self.count >= self.short else 0.
        self.sums[0] += residual-old_short
        self.sums[1] += residual-old_long
        self.short_squares += residual*residual-old_short*old_short
        self.ring[pos] = residual
        self.count += 1
        ns = np.maximum(1, np.minimum(available, self.short))[:, None]
        nl = np.maximum(1, np.minimum(available, self.long))[:, None]
        short = self.sums[0]/ns
        return short, self.sums[1]/nl, residual, np.sqrt(np.maximum(self.short_squares/ns-short*short, 0.))


class StateHistory:
    """Use the same origin windows for each state, with counts per target lead."""

    def __init__(self, size, channels, short, long):
        self.sums = np.zeros((2, 2, size, channels))
        self.counts = np.zeros((2, 2, size, 1), dtype=np.int64)
        self.squares = np.zeros((2, size, channels))
        self.last = np.zeros_like(self.squares)
        self.ring = np.zeros((long, size, channels))
        self.states = np.zeros((long, size), dtype=int)
        self.valid = np.zeros((long, size), dtype=bool)
        self.short, self.long, self.count = short, long, 0

    def push(self, residual, states, valid):
        pos = self.count % self.long
        for window, width in enumerate((self.short, self.long)):
            if self.count >= width:
                old = (self.count - width) % self.long
                mask = ((np.arange(2)[:, None, None] == self.states[old][None, :, None])
                        & self.valid[old][None, :, None])
                values = mask * self.ring[old]
                self.sums[window] -= values
                self.counts[window] -= mask
                if window == 0:
                    self.squares -= values*values
        mask = (np.arange(2)[:, None, None] == states[None, :, None]) & valid[None, :, None]
        values = mask * residual
        self.sums += values
        self.counts += mask
        self.squares += values*values
        np.copyto(self.last, values, where=mask)
        self.ring[pos], self.states[pos] = residual, states
        self.valid[pos] = valid
        self.count += 1

    def value(self, states):
        leads = np.arange(len(states))
        counts = self.counts[:, states, leads]
        means = self.sums[:, states, leads] / np.maximum(counts, 1)
        means = np.where(counts > 0, means, 0.)
        second = self.squares[states, leads] / np.maximum(counts[0], 1)
        variance = np.where(counts[0] > 0, np.maximum(second - means[0]**2, 0.), 0.)
        return means[0], means[1], self.last[states, leads], np.sqrt(variance)


class FeatureStream:
    def __init__(self, cache, layout, neighbors, day, short, long, mode, flags):
        self.cache, self.flags, self.neighbors = cache, flags, neighbors
        self.last_time = cache.L-1
        self.horizon, self.mode = cache.H, mode
        self.steps = np.arange(cache.H)[:, None]
        self.positions = self.steps / cache.H
        phases = np.arange(day*7, dtype=np.float64)
        self.calendar = tuple(fn(2*np.pi*phases/period)
                              for period in (day, day*7) for fn in (np.sin, np.cos))
        channels = cache.data.shape[1]
        self.delay = np.asarray(layout.maturity)[layout.group_index]
        self.leads = self.steps[:, 0]
        self.equal_maturity = len(set(layout.maturity)) == 1 and flags is None
        if self.equal_maturity:
            self.history = ResidualWindows(cache.H, channels, long=long, short=short)
        elif flags is None:
            self.history = BlockHistory(cache.H, channels, short, long)
        else:
            self.history = StateHistory(cache.H, channels, short, long)

    def tick(self, t):
        if t != self.last_time+1:
            raise ValueError("Feature stream must advance one origin at a time")
        self.last_time = t
        if self.equal_maturity:
            origin = t-self.horizon
            if origin >= self.cache.L:
                self.history._add(residual_block(self.cache, origin, 0, self.horizon, t, self.horizon))
            return self.history.value()
        origins = t-self.delay
        valid = origins >= self.cache.L
        leads = self.leads[valid]
        targets = origins[valid]+leads
        residual = np.zeros((self.horizon, self.cache.data.shape[1]))
        # delay[lead] is the end of its block, so every target accessed is < t.
        residual[valid] = (self.cache.data[targets].astype(np.float64)
                           - self.cache.pred[origins[valid]-self.cache.L, leads])
        if self.flags is None:
            return self.history.push(residual, origins-self.cache.L+1)
        past_states = np.zeros(self.horizon, dtype=int)
        past_states[valid] = self.flags[targets]
        self.history.push(residual, past_states, valid)
        return self.history.value(self.flags[t:t+self.horizon])

    def frame(self, t, stats=None):
        if stats is None:
            stats = self.tick(t)
        base = self.cache.base(t)
        context = self.cache.data[t-self.cache.L:t]
        sd, trend = context_stats(context[None]) if len(context) > 1 else (
            np.zeros((1, base.shape[1])), np.zeros((1, base.shape[1])))
        short, long, last, volatility = stats
        n_channels = base.shape[1]

        def broadcast(x):
            return np.broadcast_to(x, base.shape)

        day_sin, day_cos, week_sin, week_cos = (
            broadcast(a[(t+self.steps) % len(a)]) for a in self.calendar)
        nb = np.maximum(self.neighbors, 0)
        valid = self.neighbors >= 0
        last_level = context[-1] - base
        recent = context[-24:].mean(0) - base
        trend_path = broadcast(trend[0]) * (self.steps+1)
        other = (short.sum(1, keepdims=True) - short) / max(n_channels-1, 1)
        if self.mode == "compact":
            features = [last_level, recent, broadcast(sd[0]), trend_path,
                        short, long, last, volatility, day_sin, day_cos,
                        short[:, nb[:, 0]]*valid[:, 0], other]
        else:
            gradient = np.gradient(base, axis=0) if self.horizon > 1 else np.zeros_like(base)
            slope = path_slope(base[None])[0] if self.horizon > 1 else np.zeros(n_channels)
            features = [last_level, context.mean(0)-base, recent, broadcast(sd[0]), trend_path,
                        gradient, short, long, last, volatility, day_sin, day_cos, week_sin, week_cos,
                        broadcast(self.positions), broadcast(self.positions**2)]
            for neighbor in range(3):
                ids, present = nb[:, neighbor], valid[:, neighbor]
                features.extend((broadcast(sd[0, ids]*present), broadcast(slope[ids]*present),
                                 short[:, ids]*present))
            features.append(other)
        x = np.stack(features, axis=-1).astype(np.float32)
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite V6.5 features")
        return x


def standardize(x, mean, sd):
    return np.clip((x-mean)/sd, -8., 8.).astype(np.float32)

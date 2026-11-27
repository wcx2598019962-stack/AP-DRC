"""Incremental grouped ridge, time-cluster scores, and V6.5 covariance."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .features import residual_block


def design(x):
    """Block features (origin, lead, variable, feature) -> (variable, row, d)."""
    n, width, channels, dims = x.shape
    z = np.ones((channels, n*width, dims+1))
    z[..., 1:] = x.transpose(2, 0, 1, 3).reshape(channels, n*width, dims)
    return z


@dataclass
class Moments:
    a: np.ndarray
    b: np.ndarray
    y2: np.ndarray
    n: int

    @classmethod
    def rows(cls, z, y):
        return cls(z.swapaxes(-1, -2) @ z,
                   np.einsum("vnd,vn->vd", z, y),
                   np.einsum("vn,vn->v", y, y), z.shape[-2])

    @classmethod
    def zeros(cls, channels, dims):
        return cls(np.zeros((channels, dims, dims)), np.zeros((channels, dims)),
                   np.zeros(channels), 0)

    def add(self, other, sign=1):
        self.a += sign*other.a
        self.b += sign*other.b
        self.y2 += sign*other.y2
        self.n += sign*other.n


def penalty(n, alpha, weak_intercept, d):
    # At zero effective observations a unit numerical system keeps the
    # solution defined. Positive fractional regime counts remain fractional.
    n = n if n > 0 else 1.
    intercept = max(1e-12, min(.1*alpha, .1)) if weak_intercept else 1e-12
    result = np.full(d, alpha*n)
    result[0] = max(1e-12, intercept*n) if not weak_intercept else intercept*n
    return result


def ridge_solution(a, b, n, alpha, anchor, weak_intercept):
    p = penalty(n, alpha, weak_intercept, a.shape[-1])
    system = a + np.diag(p)
    return np.linalg.solve(system, (b + p*anchor)[..., None])[..., 0]


def rolling_solution(a, b, n, y2, cluster_a, cluster_b, k, *,
                     alpha, anchor, weak_intercept, shrink, scale, score_weights=None,
                     return_floor=False):
    p = penalty(n, alpha, weak_intercept, a.shape[-1])
    inverse = np.linalg.inv(a + np.diag(p))
    beta = np.einsum("...ij,...j->...i", inverse, b + p*anchor)
    raw = cluster_b - np.einsum("k...ij,...j->k...i", cluster_a, beta)
    influence = np.einsum("...ij,k...j->k...i", inverse, raw)
    if score_weights is not None:
        influence *= score_weights.reshape((-1,) + (1,)*(influence.ndim-1))
    covariance = (k/max(k-1, 1)) * np.einsum("k...i,k...j->...ij", influence, influence)
    noise = np.zeros_like(y2, dtype=float)
    ridge_floor = np.zeros_like(inverse)
    if shrink:
        ma = inverse @ a
        mam = ma @ inverse
        eff_d = np.trace(ma, axis1=-2, axis2=-1)
        rss = y2 - 2*np.sum(beta*b, axis=-1) + np.einsum("...i,...ij,...j->...", beta, a, beta)
        noise = np.maximum(rss, 0.) / np.maximum(n-eff_d, 1.)
        upper = (n/max(k, 1)) * noise
        if k >= 2:
            trace = np.trace(covariance, axis1=-2, axis2=-1)
            trace /= np.maximum(np.trace(mam, axis1=-2, axis2=-1), 1e-12)
            eff_noise = np.clip(trace, noise, upper)
        else:
            eff_noise = upper
        d = a.shape[-1]
        omega = d/(d+max(k-1, 0))
        ridge_floor = (omega*1e-6)*inverse
        covariance = ((1-omega)*covariance + omega*eff_noise[..., None, None]*mam
                      + np.maximum(noise, scale)[..., None, None]*ridge_floor)
    covariance = (covariance + covariance.swapaxes(-1, -2)) * .5
    if return_floor:
        return beta, covariance, noise, ridge_floor
    return beta, covariance


class RollingMoments:
    """Each block owns a stride-aligned rolling window and sparse time clusters."""

    def __init__(self, cache, protocol, layout, dims, flags, adaptive_clusters):
        self.cache, self.layout, self.flags = cache, layout, flags
        self.anchor, self.stride, self.window = (protocol[k] for k in ("anchor", "stride", "window"))
        self.states = 1 if flags is None else 2
        self.channels, self.dims = protocol["channels"], dims
        shape = len(layout.slices), self.states, self.channels
        self.a = np.zeros((*shape, dims, dims))
        self.b = np.zeros((*shape, dims))
        self.y2 = np.zeros(shape)
        self.n = np.zeros(shape[:2], dtype=np.int64)
        self.clusters = [{} for _ in layout.slices]
        self.cluster_widths = tuple(end if adaptive_clusters else cache.H for _, end in layout.slices)
        self.current = [range(0) for _ in layout.slices]
        self.added = self.removed = None
        self.now = None

    def _window(self, now, maturity):
        low = max(self.cache.L, now-maturity-self.window+1)
        first = low + (self.anchor-low) % self.stride
        return range(first, now-maturity+1, self.stride)

    def _read_rows(self, origins, start, end, maturity, now, feature_at):
        x = np.stack([feature_at(t)[start:end] for t in origins])
        y = np.stack([residual_block(self.cache, t, start, end, now, maturity) for t in origins])
        z = design(x)
        return z, y.transpose(2, 0, 1).reshape(self.channels, -1)

    def _adjust(self, block, origins, now, feature_at, sign):
        if not origins:
            return
        start, end = self.layout.slices[block]
        maturity = self.layout.maturity[block]
        width = self.cluster_widths[block]
        z, y = self._read_rows(origins, start, end, maturity, now, feature_at)
        ids = np.asarray(origins)
        keys = (ids-self.anchor)//width
        boundaries = np.r_[0, np.flatnonzero(np.diff(keys))+1, len(ids)]
        row_states = None if self.flags is None else self.flags[ids[:, None] + np.arange(start, end)].ravel()
        for left, right in zip(boundaries[:-1], boundaries[1:]):
            key = int(keys[left])
            rows = slice(left*(end-start), right*(end-start))
            for state in range(self.states):
                if row_states is None:
                    part, yy = z[:, rows], y[:, rows]
                else:
                    mask = row_states[rows] == state
                    if not np.any(mask):
                        continue
                    part, yy = z[:, rows][:, mask], y[:, rows][:, mask]
                delta = Moments.rows(part, yy)
                self.a[block, state] += sign*delta.a
                self.b[block, state] += sign*delta.b
                self.y2[block, state] += sign*delta.y2
                self.n[block, state] += sign*delta.n
                key_state = key, state
                clusters = self.clusters[block]
                if key_state in clusters:
                    entry = clusters[key_state]
                    entry.add(delta, sign)
                    if entry.n == 0:
                        del clusters[key_state]
                elif sign == 1:
                    clusters[key_state] = delta
                else:
                    raise RuntimeError("Removed an unknown time cluster")
                if self.n[block, state] == 0:
                    self.a[block, state].fill(0)
                    self.b[block, state].fill(0)
                    self.y2[block, state].fill(0)

    def advance(self, now, feature_at):
        if self.now is not None and now <= self.now:
            raise ValueError("Rolling refresh time must advance")
        self.added, self.removed = [], []
        for block, maturity in enumerate(self.layout.maturity):
            previous = self.current[block]
            active = self._window(now, maturity)
            add = [t for t in active if t not in previous]
            remove = [t for t in previous if t not in active]
            self._adjust(block, add, now, feature_at, 1)
            self._adjust(block, remove, now, feature_at, -1)
            self.current[block] = active
            self.added.append(add)
            self.removed.append(remove)
        self.now = now

    def combined(self, block, state, gamma):
        a, b, n, y2 = self.a[block, state], self.b[block, state], self.n[block, state], self.y2[block, state]
        if self.states == 2 and gamma != 0:
            other = 1-state
            a = a + gamma*self.a[block, other]
            b = b + gamma*self.b[block, other]
            y2 = y2 + gamma*self.y2[block, other]
            n = n + gamma*self.n[block, other]
        return a, b, n, y2

    def clustered(self, block, state, gamma):
        a, b, weights, times = [], [], [], set()
        for (time, state_in_cluster), moments in self.clusters[block].items():
            weight = 1. if state == state_in_cluster else gamma
            if weight > 0:
                a.append(moments.a)
                b.append(moments.b)
                weights.append(weight)
                times.add(time)
        if a:
            return np.stack(a), np.stack(b), len(times), np.asarray(weights)
        return (np.empty((0, *self.a.shape[2:])), np.empty((0, *self.b.shape[2:])),
                0, np.empty(0))


class IssuedBias:
    """Incremental sums of actual issued forecast errors, by group and state."""

    def __init__(self, rolling):
        self.rolling = rolling
        self.sums = np.zeros_like(rolling.y2)
        self.counts = np.zeros_like(rolling.n)
        self.initialized = False

    def advance(self, issued):
        roll = self.rolling
        for b, (start, end) in enumerate(roll.layout.slices):
            maturity = roll.layout.maturity[b]
            adds = roll.added[b] if self.initialized else roll.current[b]
            removes = roll.removed[b] if self.initialized else ()
            for origins, sign in ((adds, 1), (removes, -1)):
                ids = [o for o in origins if o in issued]
                if not ids:
                    continue
                errors = np.stack([residual_block(roll.cache, o, start, end, roll.now, maturity)
                                   - issued[o][start:end] for o in ids]).reshape(-1, roll.channels)
                if roll.flags is None:
                    self.sums[b, 0] += sign*errors.sum(0)
                    self.counts[b, 0] += sign*len(errors)
                else:
                    states = roll.flags[np.asarray(ids)[:, None]+np.arange(start, end)].ravel()
                    for state in range(2):
                        select = states == state
                        self.sums[b, state] += sign*errors[select].sum(0)
                        self.counts[b, state] += sign*np.count_nonzero(select)
                self.sums[b, self.counts[b] == 0] = 0.
        self.initialized = True

    def value(self, block, state, gamma):
        total, count = self.sums[block, state], self.counts[block, state]
        if self.rolling.states == 2:
            total = total + gamma*self.sums[block, 1-state]
            count = count + gamma*self.counts[block, 1-state]
        return total/count if count else np.zeros_like(total)

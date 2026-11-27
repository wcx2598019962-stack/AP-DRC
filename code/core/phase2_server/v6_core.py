"""Independent NumPy-only Direct_mu online engine and risk shrinkage."""
from __future__ import annotations
import pickle
from pathlib import Path
import numpy as np
from phase2_server import ridge as R

EPSILON = 1e-6


def direct_action(mu, sigma, scale_squared, kappa, budget):
    mu, sigma = np.asarray(mu, float), np.asarray(sigma, float)
    scale = np.maximum(np.asarray(scale_squared, float), 1e-12)
    if mu.ndim != 3 or mu.shape != sigma.shape or scale.shape != mu.shape[1:]:
        raise ValueError('expected mu/sigma (N,H,V), scale (H,V)')
    if not all(np.isfinite(x).all() for x in (mu, sigma, scale)) or np.any(sigma < 0):
        raise ValueError('invalid mean, uncertainty or scale')
    if not np.isfinite(kappa) or not np.isfinite(budget) or kappa <= 0 or budget <= 0:
        raise ValueError('kappa and budget must be finite and positive')
    rho0 = mu*mu/(mu*mu+kappa*sigma*sigma+EPSILON*scale)
    R0 = np.mean(rho0*rho0*sigma*sigma/scale, axis=(1, 2))
    c = 1/np.sqrt(1+R0/budget)
    rho = rho0*c[:, None, None]
    risk = np.mean(rho*rho*sigma*sigma/scale, axis=(1, 2))
    return dict(direct=rho*mu, rho0=rho0, R0=R0, c=c, rho=rho, risk=risk)


class OnlineRidge:
    """Whole-horizon delayed rolling Ridge with cluster sandwich uncertainty.

    Only previously issued and now-mature predictions contribute to b_g.
    One engine consumes a strictly increasing stream; saved state includes
    the issued predictions needed to continue prequential bias estimation.
    """
    def __init__(self, alpha, window, refresh, anchor, scale, horizon=96):
        if alpha <= 0 or window <= 0 or refresh <= 0 or horizon <= 0 or horizon % 24:
            raise ValueError('invalid ridge parameters')
        self.alpha, self.window, self.refresh, self.anchor = alpha, window, refresh, anchor
        self.horizon = horizon; self.scale = np.asarray(scale, float)
        if self.scale.ndim != 2 or self.scale.shape[0] != horizon or not np.isfinite(self.scale).all():
            raise ValueError('invalid scale')
        self.previous = np.empty(0, int); self.a = self.b = None
        self.clusters = {}; self.issued = {}; self.now = None
        self.beta = self.covariance = self.bias = None
        self.traces = []; self.last_origin = None

    def _update(self, x, e, origins, now):
        current = R.mature_indices(origins, now, self.window, self.anchor, horizon=self.horizon)
        if not len(current):
            raise ValueError('no mature labels for online initialization')
        add = np.setdiff1d(current, self.previous); remove = np.setdiff1d(self.previous, current)
        for ids, sign in ((add, 1), (remove, -1)):
            for start in range(0, len(ids), 64):
                part = ids[start:start+64]
                if not np.isfinite(e[part]).all():
                    raise ValueError('nonfinite mature labels')
                aa, bb, _ = R.moments(x[part], e[part])
                if self.a is None:
                    self.a, self.b = aa.copy(), bb.copy()
                else:
                    self.a += sign*aa; self.b += sign*bb
            keys = (origins[ids]-self.anchor)//self.horizon
            for key in np.unique(keys):
                part = ids[keys == key]; aa, bb, _ = R.moments(x[part], e[part])
                if key not in self.clusters:
                    if sign != 1: raise RuntimeError('invalid cluster removal')
                    self.clusters[key] = [aa.copy(), bb.copy(), len(part)]
                else:
                    value = self.clusters[key]
                    value[0] += sign*aa; value[1] += sign*bb; value[2] += sign*len(part)
                    if value[2] == 0: del self.clusters[key]
        n = len(current)*24; self.beta = R.solve_ridge(self.a, self.b, n, self.alpha)
        penalty = np.eye(self.a.shape[-1])*self.alpha*n; penalty[0, 0] = max(1e-12, n*1e-12)
        inverse = np.linalg.inv(self.a+penalty[None])
        scores = np.stack([bb-np.einsum('gij,gj->gi', aa, self.beta)
                           for aa, bb, _ in self.clusters.values()])
        influence = np.einsum('gij,kgj->kgi', inverse, scores); k = len(self.clusters)
        self.covariance = np.einsum('kgi,kgj->gij', influence, influence)*(k/max(k-1, 1))
        past = np.array([j for j in current if int(j) in self.issued], int)
        self.bias = np.zeros(self.beta.shape[0])
        if len(past):
            errors = np.asarray(e[past], float)-np.stack([self.issued[int(j)] for j in past])
            self.bias = R.group_rows(errors[..., None])[..., 0].mean(1)
        self.previous = current; self.now = now
        self.issued = {j: v for j, v in self.issued.items()
                       if origins[j] >= now-self.horizon-self.window+1}
        self.traces.append(dict(update_time=int(now), last_training_origin=int(origins[current[-1]]),
            last_training_target=int(origins[current[-1]]+self.horizon-1), training_origins=len(current),
            clusters=k, bias_origins=len(past), last_bias_target=int(origins[past[-1]]+self.horizon-1) if len(past) else -1))

    def issue(self, x, e, origins, indices):
        indices = np.asarray(indices, int); origins = np.asarray(origins)
        if len(indices) == 0:
            shape = (0, self.horizon, self.scale.shape[1])
            return np.empty(shape), np.empty(shape)
        oo = origins[indices]
        if np.any(np.diff(origins) <= 0) or np.any(np.diff(oo) <= 0):
            raise ValueError('origin streams must strictly increase')
        if self.last_origin is not None and oo[0] <= self.last_origin:
            raise ValueError('cannot reissue or travel back in time')
        buckets = ((oo-self.anchor)//self.refresh)*self.refresh+self.anchor
        edges = np.r_[0, np.flatnonzero(np.diff(buckets))+1, len(indices)]
        mus = []; sigmas = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            now = int(buckets[lo])
            if self.now != now: self._update(x, e, origins, now)
            ids = indices[lo:hi]; xx = np.asarray(x[ids], float)
            z = R.group_rows(xx); design = np.concatenate([np.ones((*z.shape[:2], 1)), z], -1)
            mu = R.predict(xx, self.beta).astype(np.float32)
            variance = np.maximum(np.sum((design@self.covariance)*design, axis=-1), 0)+self.bias[:, None]**2
            sigma = np.sqrt(R.ungroup(variance, len(ids), xx.shape[2])+EPSILON*np.maximum(self.scale, 1e-12))
            if not np.isfinite(mu).all() or not np.isfinite(sigma).all():
                raise ValueError('nonfinite prediction')
            self.issued.update({int(j): value.copy() for j, value in zip(ids, mu)})
            mus.append(mu); sigmas.append(sigma)
        self.last_origin = int(oo[-1])
        return np.concatenate(mus), np.concatenate(sigmas)

    def save(self, path):
        path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix+'.tmp')
        with tmp.open('wb') as f: pickle.dump(self, f, protocol=5)
        tmp.replace(path)

    @classmethod
    def load(cls, path):
        # State is a locally generated trusted artifact, never an external pickle.
        with Path(path).open('rb') as f: result = pickle.load(f)
        if not isinstance(result, cls): raise ValueError('not a v6 engine')
        return result

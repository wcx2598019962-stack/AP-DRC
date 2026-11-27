"""V6 的流式实现：成熟残差统计、26 维特征、分块在线岭回归与两级收缩。

数学定义与 phase2_server/v6_core.py、v6_features.py 相同，差别只在数据布局：
 * 状态与变量分块绑定，内存不随变量数线性增长；
 * 只保留滚动窗口内的充分统计量，不落盘 (N,H,V) 中间量；
 * 起点级收缩 c_t 所需的跨变量风险和在分块之间按起点标量累加，定义不变。
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

from phase2_server import ridge as R

EPS = 1e-6
OWN_NAMES = ('last_minus_base', 'context_mean_minus_base', 'recent24_mean_minus_base',
             'context_std', 'context_trend_extrapolation', 'forecast_local_slope',
             'mature24_mean', 'mature168_mean', 'mature_last', 'mature24_std',
             'target_day_sin', 'target_day_cos', 'target_week_sin', 'target_week_cos',
             'h', 'h_squared')
CROSS_NAMES = tuple(f'neighbor{k}_{s}' for k in range(1, 4)
                    for s in ('context_volatility', 'forecast_path_slope', 'mature24_mean')) + (
                    'other_channels_mature24_mean',)
FEATURE_NAMES = OWN_NAMES + CROSS_NAMES


def direct_action(mu, sigma, scale, kappa):
    """V6 第一级收缩系数 rho0（式 24），与 v6_core.direct_action 同式。"""
    mu = np.asarray(mu, np.float64)
    sigma = np.asarray(sigma, np.float64)
    sc = np.maximum(np.asarray(scale, np.float64), 1e-12)
    if np.any(sigma < 0) or not np.isfinite(mu).all() or not np.isfinite(sigma).all():
        raise ValueError('invalid mean or uncertainty')
    return mu * mu / (mu * mu + float(kappa) * sigma * sigma + EPS * sc)


# ------------------------------------------------------------------ 统计量

class ResidualWindows:
    """最近 long/short 个成熟起点的残差滚动和（计数与参考实现一致）。"""

    def __init__(self, horizon, channels, long=168, short=24):
        self.H, self.V, self.long, self.short = horizon, channels, long, short
        self.buf = np.zeros((long, horizon, channels))
        self.pos = 0
        self.count = 0
        self.sum_long = np.zeros((horizon, channels))
        self.sq_long = np.zeros((horizon, channels))
        self.sum_short = np.zeros((horizon, channels))
        self.sq_short = np.zeros((horizon, channels))
        self.last = np.zeros((horizon, channels))
        self.pending = []

    def push(self, origin, residual):
        """residual: (H,V)。满足 p+H<=origin 后进入成熟窗口。"""
        self.pending.append((int(origin), np.asarray(residual, np.float64)))
        while self.pending and self.pending[0][0] + self.H <= origin:
            self._add(self.pending.pop(0)[1])

    def _add(self, r):
        if self.count >= self.long:
            old = self.buf[self.pos]
            self.sum_long -= old
            self.sq_long -= old * old
        if self.count >= self.short:
            idx = (self.pos - self.short) % self.long
            old2 = self.buf[idx]
            self.sum_short -= old2
            self.sq_short -= old2 * old2
        self.buf[self.pos] = r
        self.pos = (self.pos + 1) % self.long
        self.count = min(self.count + 1, self.long)
        self.sum_long += r
        self.sq_long += r * r
        self.sum_short += r
        self.sq_short += r * r
        self.last = r

    def value(self):
        n_long = max(min(self.count, self.long), 1)
        n_short = max(min(self.count, self.short), 1)
        m24 = self.sum_short / n_short
        m168 = self.sum_long / n_long
        var = np.maximum(self.sq_short / n_short - m24 * m24, 0.0)
        return m24, m168, self.last.copy(), np.sqrt(var)


def fit_neighbors(e_fit):
    """拟合段残差 (N,H,V) → (V,3) 邻居；不使用测试段。"""
    v = e_fit.shape[-1]
    flat = np.asarray(e_fit, np.float64).reshape(-1, v)
    flat = flat - flat.mean(0)
    norm = np.sqrt(np.sum(flat * flat, 0))
    corr = (flat.T @ flat) / np.maximum(norm[:, None] * norm[None, :], 1e-12)
    out = np.full((v, 3), -1, int)
    for j in range(v):
        cand = [k for k in range(v) if k != j]
        cand.sort(key=lambda k: (-abs(corr[j, k]), k))
        out[j, :min(3, len(cand))] = cand[:3]
    return out


def context_stats(W):
    L = W.shape[1]
    t = np.arange(L, dtype=np.float64); t -= t.mean()
    trend = np.einsum('nlv,l->nv', np.asarray(W, np.float64), t) / (t @ t)
    return np.asarray(W, np.float64).std(1), trend


def path_slope(base):
    H = base.shape[1]
    t = np.arange(H, dtype=np.float64); t -= t.mean()
    return np.einsum('nhv,h->nv', np.asarray(base, np.float64), t) / (t @ t)


def features(cv, base, W, sd, trend, slope, stats, other_sum, origins, day, neighbors):
    """变量子集 cv 的 (n,H,Vc,26) 特征；stats=(m24,m168,last,sd24)，other_sum=(n,H)。"""
    m24, m168, last, sd24 = stats
    H = base.shape[1]
    B = base[:, :, cv]
    w = W[:, :, cv]
    steps = np.arange(H)[None, :, None]
    hfrac = np.broadcast_to(steps / H, B.shape)
    target = np.asarray(origins, np.float64)[:, None, None] + steps
    own = [w[:, -1, None] - B,
           w.mean(1)[:, None] - B,
           w[:, -24:].mean(1)[:, None] - B,
           np.broadcast_to(sd[:, cv][:, None], B.shape),
           np.broadcast_to(trend[:, cv][:, None], B.shape) * (steps + 1),
           np.gradient(B, axis=1),
           m24[:, :, cv], m168[:, :, cv], last[:, :, cv], sd24[:, :, cv]]
    for period in (day, day * 7):
        for fn in (np.sin, np.cos):
            own.append(np.broadcast_to(fn(2 * np.pi * target / period), B.shape))
    own += [hfrac, hfrac * hfrac]
    v = base.shape[2]
    cross = []
    nb = np.asarray(neighbors)[cv]
    for k in range(3):
        idx = np.where(nb[:, k] >= 0, nb[:, k], 0)
        valid = (nb[:, k] >= 0).astype(np.float64)[None, None, :]
        cross.append(np.broadcast_to(sd[:, idx][:, None, :], B.shape) * valid)
        cross.append(np.broadcast_to(slope[:, idx][:, None, :], B.shape) * valid)
        cross.append(m24[:, :, idx] * valid)
    cross.append((other_sum[:, :, None] - m24[:, :, cv]) / max(v - 1, 1))
    x = np.stack(own + cross, axis=-1)
    if not np.isfinite(x).all():
        raise ValueError('nonfinite v6 features')
    return x.astype(np.float32)


# ------------------------------------------------------------------ 引擎

class Engine:
    """单个分块的在线岭回归 + 夹心协方差。所有大张量按内存上限分片计算。"""

    def __init__(self, alpha, horizon, channels, window, refresh, anchor, scale, budget_bytes=3.5e8):
        if alpha <= 0 or horizon % 24:
            raise ValueError('invalid engine parameters')
        self.alpha, self.H, self.V = float(alpha), horizon, channels
        self.window, self.refresh, self.anchor = int(window), int(refresh), int(anchor)
        self.scale = np.asarray(scale, np.float64)
        self.G = (horizon // 24) * channels
        self.budget = float(budget_bytes)
        self.a = self.b = self.beta = self.cov = None
        self.bias = np.zeros(self.G)
        self.previous: list = []
        self.clusters: dict = {}
        self.issued: dict = {}
        self.now = None
        self.traces = []

    def _chunk(self):
        per = self.G * 24 * 27 * 8
        return int(max(1, min(64, self.budget // max(per, 1))))

    def _moments(self, buf, ids):
        """按内存上限分片累加 moments，避免 (n,H,V,26) 的 float64 复制。"""
        step = self._chunk()
        aa = bb = None
        for start in range(0, len(ids), step):
            part = ids[start:start + step]
            x = np.stack([buf[o][0] for o in part]).astype(np.float64)
            e = np.stack([buf[o][1] for o in part]).astype(np.float64)
            a1, b1, _ = R.moments(x, e)
            if aa is None:
                aa, bb = a1, b1
            else:
                aa += a1
                bb += b1
            del x, e
        return aa, bb

    def update(self, now, buf):
        now = int(now)
        lo = now - self.H - self.window + 1
        current = sorted(o for o in buf if o + self.H <= now and o >= lo
                         and (o - self.anchor) % 5 == 0)
        if not current:
            raise ValueError('no mature labels for online initialization')
        previous = set(self.previous)
        nowset = set(current)
        add = [o for o in current if o not in previous]
        remove = [o for o in self.previous if o not in nowset]
        for ids, sign in ((add, 1), (remove, -1)):
            if not ids:
                continue
            aa, bb = self._moments(buf, ids)
            if self.a is None:
                self.a, self.b = aa.copy(), bb.copy()
            else:
                self.a += sign * aa
                self.b += sign * bb
            keys = [(o - self.anchor) // self.H for o in ids]
            for key in sorted(set(keys)):
                part = [o for o, k in zip(ids, keys) if k == key]
                aa, bb = self._moments(buf, part)
                if key not in self.clusters:
                    if sign != 1:
                        raise RuntimeError('invalid cluster removal')
                    self.clusters[key] = [aa.copy(), bb.copy(), len(part)]
                else:
                    value = self.clusters[key]
                    value[0] += sign * aa
                    value[1] += sign * bb
                    value[2] += sign * len(part)
                    if value[2] == 0:
                        del self.clusters[key]
        n = len(current) * 24
        self.beta = R.solve_ridge(self.a, self.b, n, self.alpha)
        penalty = np.eye(self.a.shape[-1]) * self.alpha * n
        penalty[0, 0] = max(1e-12, n * 1e-12)
        inverse = np.linalg.inv(self.a + penalty[None])
        scores = np.stack([bb - np.einsum('gij,gj->gi', aa, self.beta)
                           for aa, bb, _ in self.clusters.values()])
        influence = np.einsum('gij,kgj->kgi', inverse, scores)
        k = len(self.clusters)
        self.cov = np.einsum('kgi,kgj->gij', influence, influence) * (k / max(k - 1, 1))
        past = [o for o in current if o in self.issued]
        self.bias = np.zeros(self.beta.shape[0])
        if past:
            acc = np.zeros_like(self.bias)
            for start in range(0, len(past), 32):
                part = past[start:start + 32]
                err = np.stack([buf[o][1] - self.issued[o] for o in part])
                acc += R.group_rows(err[..., None])[..., 0].mean(1) * len(part)
            self.bias = acc / len(past)
        self.previous = current
        self.now = now
        self.issued = {o: v for o, v in self.issued.items() if o >= lo}
        self.traces.append(dict(update_time=now, last_training_origin=int(current[-1]),
                                training_origins=len(current), clusters=k, bias_origins=len(past)))

    def issue(self, x, origins, ids):
        xx = np.asarray(x, np.float64)
        z = R.group_rows(xx)
        design = np.concatenate([np.ones((*z.shape[:2], 1)), z], -1)
        del z
        mu = R.predict(xx, self.beta)
        variance = np.maximum(np.sum((design @ self.cov) * design, -1), 0) + self.bias[:, None] ** 2
        del design
        sigma = np.sqrt(R.ungroup(variance, len(xx), xx.shape[2])
                        + EPS * np.maximum(self.scale, 1e-12))
        if not np.isfinite(mu).all() or not np.isfinite(sigma).all():
            raise ValueError('nonfinite prediction')
        for o, value in zip(np.asarray(ids), mu):
            self.issued[int(o)] = value.astype(np.float32)
        return mu.astype(np.float32), sigma.astype(np.float32)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + '.tmp')
        with tmp.open('wb') as f:
            pickle.dump(self, f, protocol=5)
        tmp.replace(path)


def bucket(origin, anchor, refresh):
    return ((np.asarray(origin) - anchor) // refresh) * refresh + anchor


def group_sums(x):
    """按参考实现的分组对样本求和：返回 (G,26) 的和与平方和。"""
    xx = R.group_rows(np.asarray(x, np.float64))
    return xx.sum(1), (xx * xx).sum(1), xx.shape[1]


def neighbors_from_sums(s1, s2, n_samples):
    v = len(s1)
    cov = s2 / n_samples - np.outer(s1 / n_samples, s1 / n_samples)
    d = np.sqrt(np.maximum(np.diag(cov), 0.0))
    corr = cov / np.maximum(np.outer(d, d), 1e-12)
    out = np.full((v, 3), -1, int)
    for j in range(v):
        cand = [k for k in range(v) if k != j]
        cand.sort(key=lambda k: (-abs(corr[j, k]), k))
        out[j, :min(3, len(cand))] = cand[:3]
    return out

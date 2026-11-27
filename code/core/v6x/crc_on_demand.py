"""CRC 训练「按需生成」实现（分块充分统计 / 流式物化消除）。

目标
----
官方 `vendor/CRC` 的 CRC 校正器训练把 `(B,H,V)` 级中间量整体物化，单任务峰值随通道数
`V` 线性膨胀（Electricity H720 约 42 GiB，逼近 45 GiB cgroup 上限）。本模块把同一算法
按「按需生成 + 分块充分统计」重写，使单任务峰值降到 ~10 GiB，同时保持与官方**逐位可比**。

不修改任何被调用的旧文件
------------------------
* 不写入、不替换 `vendor/CRC/exp/exp_crc.py` 与 `vendor/CRC/models/CRC.py`；
* 只 import 其**纯函数**（`encode_with_encoder`、`HybridTrainer`）与冻结骨干 checkpoint；
* 训练结束落盘的是**官方 `HybridTrainer` 实例**，因此推理侧
  （`HybridTrainer.predict` / `v6x.model.crc_predict`）行为与原版完全一致，
  切换训练实现不会改变推理数值路径。

物化点对照表（第 12 节 6 处 + 实测新增 2 处）
--------------------------------------------
| # | 官方位置 | 官方物化 | 本实现 |
|---|---|---|---|
| 1 | `exp_crc.py::_get_predictions` | `W/y/yhat` 各 `(B,P/H,N)` | `W/y` 逐批由序列切片生成；`yhat` 逐批写盘 memmap `(N,B,H)` |
| 2 | `exp_crc.py::train`（priors 的 `R_train`） | `y-yhat` 临时 `(B,H,N)` | `top_m=None` 时该分支不参与计算，显式传 `None` |
| 3 | `CRC.py::mtl_pretrain_trainer`（`R_tr`） | `R_tr=y-yhat` 全量 | 逐批 `R_b=y_b-yhat_b` |
| 4 | `CRC.py::HybridTrainer.train`（`R_tr`） | `R_tr=y-yhat` 全量 | 逐节点 `R_i=y_i-yhat_i` `(B,H)`，用完即弃 |
| 5 | `CRC.py::ridge_probe_val` | 需完整 `R_tr` | `Z^T Z`、`Z^T R` 逐节点分块；节点内部仍一次性求和以与官方同序 |
| 6 | `CRC.py::HybridTrainer.train`（`abs_res`） | `abs_res` `(B,H,N)` | 写盘 `(H,B,V)`，按 `h` 分块 `np.quantile` |
| 7 | `exp_crc.py`（构图 `raw_train_data`） | `(B*P,N)` float64 + `np.corrcoef` | 两遍分块 float64 中心化充分统计 |
| 8 | `CRC.py::build_physics_priors_ms` | `F0/Fg` `(B,N,F)` + FFT 临时 | 逐块算特征后写满 `Fg`（~0.8 GiB 常驻），全局 median/MAD 完全一致 |

第 7、8 处在第 12 节清单之外，是实测发现的额外 `O(B·P·V)` 物化
（Electricity H720 分别约 34 GiB 与 3 GiB），不处理无法达成峰值目标。

数值一致性策略
--------------
1. 随机序列完全复刻：`seed_all(seed)` → 构造官方 `Exp_Long_Term_Forecast`（与官方一样
   消耗一次权重初始化 RNG）→ 载入 checkpoint → 取样顺序由官方
   `torch.utils.data.RandomSampler` 产生（等价于官方 `DataLoader(shuffle=True)`）。
2. 只对**可加统计量**分块：`Z^T Z`、`Z^T R`、相关矩阵、逐 `(h,i)` 分位数；
   逐元素算子（loss、`_r_linear`、`_r_delta`、方向门、blend 网格）全部沿用官方实现。
3. 分位数按 `h` 分块调用 `np.quantile(..., axis=B)`，每个 `(h,i)` 仍是全量排序，
   与官方 `np.quantile(abs_res, q, axis=0)` 逐元素相同。

对外接口
--------
`train(args, proto, prep, tag, log)` -> `Path`
    与 `v6x.model.train_corrector` 同契约：落盘
    `args.checkpoints/tag/crc_corrector_val100.pth` 并返回路径。
`plan(proto, d_model)` -> dict
    单任务磁盘/内存预算预估，供闸门与 A/B 报告使用。
"""
from __future__ import annotations

import gc
import os
import shutil
import time
from pathlib import Path
from typing import List, Optional

import numpy as np

from v6x import model as M
from v6x import spec

PRIOR_SCALES = [6, 12, 24, 48]
PRIOR_BANDS = [(0.0, 0.05), (0.05, 0.15), (0.15, 0.35)]
PRIOR_DIM = 4 + 10 * len(PRIOR_SCALES)          # 44
ROW_CHUNK_PREDICT = 32                          # 与官方 batch_size 无关；仅影响每批前向规模
PRIOR_CHUNK = 512
# 必须与官方 `encode_with_encoder` 内部的 split(512) 对齐，否则批量形状变化会引入 1e-6 级差异
ENCODE_CHUNK = 512
VAL_CHUNK = 256


# --------------------------------------------------------------------- 小工具

def _rss_gib() -> float:
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20


def _ranges(n: int, size: int):
    for s in range(0, n, size):
        yield s, min(n, s + size)


def _gib(x: float) -> float:
    return round(x / 2 ** 30, 3)


def _drop_mapping(mm) -> None:
    """把 memmap 已落盘的页从本进程地址空间里摘掉。

    `np.memmap` 读/写过的页会一直映射着，即使内核已写回、页已是 clean 且可回收，
    `VmRSS`/`ru_maxrss` 仍把它们算成常驻（实测 Electricity H720 因此被顶到 17 GiB，
    其中 17 GiB 全是 `inactive_file`）。注意 `posix_fadvise(DONTNEED)` **无效**——
    它只能回收未被映射的页；必须对映射本身 `madvise(MADV_DONTNEED)`。
    """
    base = getattr(mm, '_mmap', None)
    if base is None:
        return
    try:
        base.flush()                       # msync：先确保数据已落盘
    except Exception:
        pass
    try:
        import mmap as _mmap
        base.madvise(_mmap.MADV_DONTNEED)  # 摘掉 PTE，页可被回收/下次访问时重取
    except (AttributeError, OSError, ValueError):
        pass


_CACHE_MAPS: List = []


def _drop_all() -> None:
    for mm in _CACHE_MAPS:
        _drop_mapping(mm)


class _Sink:
    """memmap 写入节流器：累计写入达到阈值就 msync + 丢页。"""

    def __init__(self, mm, path, every=1 << 30):
        self.mm, self.path, self.every, self.acc = mm, Path(path), every, 0

    def wrote(self, nbytes: int) -> None:
        self.acc += nbytes
        if self.acc >= self.every:
            self.sync()

    def sync(self) -> None:
        _drop_mapping(self.mm)
        self.acc = 0


def _env_int(name: str, default: int) -> int:
    """仅用于内存/峰值剖析时下调 epoch 上限，生产运行不设该变量。"""
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _official():
    """延迟导入官方 CRC 实现（`vendor/CRC` 已由 `v6x.model` 加入 sys.path）。"""
    M.vendor_import()
    import models.CRC as core
    return core


def _ltf():
    M.vendor_import()
    import exp.exp_long_term_forecasting as mod
    return mod


def plan(proto, d_model: int) -> dict:
    """单任务磁盘/内存预算（GiB）。

    窗口数以官方 `WindowSet` 为准：train 起点 `range(L, inner_fit_end)`、
    val 起点 `range(inner_fit_end, train_end)`（标签可越过段界，与官方一致）。
    """
    L, H, V = int(proto['seq_len']), int(proto['horizon']), int(proto['channels'])
    n = max(0, int(proto['inner_fit_end']) - L)
    nv = max(0, int(proto['train_end']) - int(proto['inner_fit_end']))
    D = int(d_model) + PRIOR_DIM
    disk = dict(yhat_train=n * H * V * 4, z_train=n * V * D * 4, yhat_val=nv * H * V * 4,
                z_val=nv * V * D * 4, abs_val=H * nv * V * 4)
    return dict(training_windows=int(n), val_windows=int(nv), dim_aug=D,
                disk_gib={k: _gib(v) for k, v in disk.items()},
                disk_total_gib=_gib(sum(disk.values())),
                ram_floor_gib=round(_gib(n * V * PRIOR_DIM * 4) + 1.2, 2),
                peak_note='峰值主机内存 ≈ Fg 常驻 + 一个 row-chunk 张量，与 V 线性但系数很小')


# --------------------------------------------------- 多尺度先验（逐行复刻官方实现）
# 以下三个 helper 与 `build_physics_priors_ms` 内嵌实现逐行一致，仅提到模块级以便分块调用。

def _ema_last_window(x: np.ndarray, s: int) -> np.ndarray:
    P = x.shape[1]
    alpha = 2.0 / (s + 1.0)
    xk = x[:, -min(s, P):, :]
    ema = np.zeros((x.shape[0], x.shape[2]), dtype=np.float32)
    for t in range(xk.shape[1]):
        ema = xk[:, t, :] if t == 0 else alpha * xk[:, t, :] + (1 - alpha) * ema
    return ema.astype(np.float32)


def _acf_lag(xs: np.ndarray, lag: int) -> np.ndarray:
    if xs.shape[1] <= lag:
        return np.zeros((xs.shape[0], xs.shape[2]), dtype=np.float32)
    x = xs - xs.mean(axis=1, keepdims=True)
    num = (x[:, lag:, :] * x[:, :-lag, :]).sum(axis=1)
    d1 = np.sqrt((x[:, lag:, :] ** 2).sum(axis=1))
    d2 = np.sqrt((x[:, :-lag, :] ** 2).sum(axis=1))
    return (num / (d1 * d2 + 1e-8)).astype(np.float32)


def _fft_bands(xs: np.ndarray, bands) -> np.ndarray:
    B, Lz, N = xs.shape
    if Lz <= 0:
        return np.zeros((B, N, len(bands)), dtype=np.float32)
    win = np.hanning(Lz).astype(np.float32)[None, :, None]
    spec_ = np.fft.rfft(xs * win, axis=1)
    power = (spec_.real ** 2 + spec_.imag ** 2) / max(Lz, 1)
    freqs = np.fft.rfftfreq(Lz, d=1.0)
    out = []
    for lo, hi in bands:
        mask = (freqs >= lo) & (freqs < hi)
        if np.any(mask):
            out.append(power[:, mask, :].sum(axis=1).astype(np.float32))
        else:
            out.append(np.zeros((B, N), dtype=np.float32))
    return np.stack(out, axis=-1)


def _prior_features(X: np.ndarray, scales=PRIOR_SCALES, bands=PRIOR_BANDS) -> np.ndarray:
    """`(B,P,N)` -> `(B,N,F)` 原始多尺度特征（未做邻居聚合与归一化）。"""
    P = X.shape[1]
    feats: List[np.ndarray] = []
    last = X[:, -1, :]
    prev = X[:, -2, :] if P >= 2 else X[:, -1, :]
    feats += [last, last - prev, last * prev, last ** 2]
    for s in scales:
        s_eff = min(s, P)
        recent = X[:, -s_eff:, :]
        feats.append(recent.mean(axis=1))
        feats.append(_ema_last_window(X, s_eff))
        feats.append(recent.var(axis=1))
        q75 = np.quantile(recent, 0.75, axis=1).astype(np.float32)
        q25 = np.quantile(recent, 0.25, axis=1).astype(np.float32)
        feats.append(q75 - q25)
        feats.append(np.abs(np.diff(recent, axis=1)).sum(axis=1))
        feats.append(_acf_lag(recent, 1))
        feats.append(_acf_lag(recent, max(2, s_eff // 2)))
        pb = _fft_bands(recent, bands)
        for bi in range(pb.shape[-1]):
            feats.append(pb[..., bi])
    return np.stack(feats, axis=-1).astype(np.float32)


def _neighbor_agg(F0: np.ndarray, At: np.ndarray) -> np.ndarray:
    """`Fg[:,:,k] = F0[:,:,k] @ At`（行独立，可逐块计算且逐位一致）。"""
    Fg = np.empty_like(F0, dtype=np.float32)
    for k in range(F0.shape[-1]):
        Fg[:, :, k] = F0[:, :, k] @ At
    return Fg


def _row_norm_T(A: np.ndarray) -> np.ndarray:
    Af = A.astype(np.float32)
    deg = np.clip(Af.sum(axis=1, keepdims=True).astype(np.float32), 1.0, None)
    return (Af / deg).astype(np.float32).T


# ------------------------------------------------------------------ 相关图（分块）
def corr_graph(data: np.ndarray, L: int, origins: np.ndarray, mean: np.ndarray,
               scale: np.ndarray, topk: int, thr: Optional[float] = 0.2,
               chunk: int = 256) -> np.ndarray:
    """等价于官方 `build_corr_graph(inverse_transform(W.reshape(-1,V)))`。

    官方把 `(B*P,V)` 的 float64 反标准化矩阵整体物化（Electricity H720 ≈ 34 GiB）后调
    `np.corrcoef`；这里用两遍分块中心化充分统计得到同一个 float64 相关系数矩阵，
    阈值化后得到同一 0/1 邻接矩阵。
    """
    V = data.shape[1]
    n = len(origins)
    total = 0
    s1 = np.zeros(V, dtype=np.float64)
    for a, b in _ranges(n, chunk):
        ids = origins[a:b]
        X = np.stack([data[u - L:u] for u in ids]).astype(np.float64)
        X = X.reshape(-1, V) * scale + mean
        s1 += X.sum(axis=0)
        total += X.shape[0]
        del X
    mu = s1 / max(total, 1)
    s2 = np.zeros((V, V), dtype=np.float64)
    for a, b in _ranges(n, chunk):
        ids = origins[a:b]
        X = np.stack([data[u - L:u] for u in ids]).astype(np.float64)
        X = X.reshape(-1, V) * scale + mean
        X -= mu
        s2 += X.T @ X
        del X
    cov = s2 / max(total - 1, 1)
    sd = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    den = np.outer(sd, sd)
    C = np.divide(cov, den, out=np.zeros_like(cov), where=den > 0)
    np.clip(C, -1.0, 1.0, out=C)

    A = np.zeros((V, V), dtype=np.int32)
    for i in range(V):
        idx = np.argsort(-np.abs(C[i]))
        cnt = 0
        for j in idx:
            if i == j:
                continue
            if (thr is None) or (abs(float(C[i, j])) >= thr):
                A[i, j] = 1
                cnt += 1
            if cnt >= topk:
                break
    np.fill_diagonal(A, 1)
    return A


# ---------------------------------------------------------------------- 数据视图
class Series:
    """窗口切片器：`x=series[u-L:u]`，`y=series[u:u+H]`（与官方 `WindowSet` 同定义）。"""

    def __init__(self, data: np.ndarray, stamp: np.ndarray, L: int, H: int, lab: int):
        self.data, self.stamp = data, stamp
        self.L, self.H, self.lab = L, H, lab
        # sliding_window_view 把窗口轴追加在末尾，需转置回 (T-L+1, L, N)（仍是零拷贝视图）
        self.xsw = np.lib.stride_tricks.sliding_window_view(data, L, axis=0).transpose(0, 2, 1)
        self.ysw = np.lib.stride_tricks.sliding_window_view(data, H, axis=0).transpose(0, 2, 1)

    def x(self, ids) -> np.ndarray:
        return self.xsw[np.asarray(ids) - self.L]

    def y(self, ids) -> np.ndarray:
        return self.ysw[np.asarray(ids)]

    def y_node(self, ids, i: int) -> np.ndarray:
        return self.ysw[np.asarray(ids), :, i]

    def marks(self, ids):
        """与官方 `WindowSet.__getitem__` 一致：x/y 的时间编码 + decoder 输入的真实值尾部。"""
        ids = np.asarray(ids)
        sx = np.stack([self.stamp[u - self.L:u] for u in ids])
        sy = np.stack([self.stamp[u - self.lab:u + self.H] for u in ids])
        # 官方 _get_predictions：dec = [batch_y[:, :label_len], 0]，batch_y 即本窗口标签前段
        tail = np.stack([self.data[u:u + self.lab] for u in ids])
        return sx, sy, tail


def _sample_pos(n: int, batch: int):
    """按位置分批，顺序与官方 `DataLoader(shuffle=True)` 完全一致。

    注意不能直接用 `RandomSampler`：`torch>=1.13` 的 `_BaseDataLoaderIter` 会先从全局 RNG
    抽一个 worker base_seed，裸 sampler 少消耗一次随机数，会整体错位。这里用同配置的
    `DataLoader` 套一个只返回下标的轻量数据集，取样机器与官方逐位一致。
    """
    import torch

    class _IndexOnly:
        def __len__(self):
            return n

        def __getitem__(self, i):
            return i

    loader = torch.utils.data.DataLoader(_IndexOnly(), batch_size=batch,
                                         shuffle=True, num_workers=0, drop_last=False)
    for idx in loader:
        yield idx.numpy()


def _seq_pos(n: int, batch: int):
    """顺序分批，但同样经过 `DataLoader`：`num_workers=0` 的迭代器每次都会从全局 RNG
    抽一个 worker base_seed，官方 `shuffle=False` 的 val loader 也会消耗这一次随机数，
    必须一并复刻，否则后续取样整体错位。"""
    import torch

    class _IndexOnly:
        def __len__(self):
            return n

        def __getitem__(self, i):
            return i

    loader = torch.utils.data.DataLoader(_IndexOnly(), batch_size=batch,
                                         shuffle=False, num_workers=0, drop_last=False)
    for idx in loader:
        yield idx.numpy()


def _quantile_from_q(q_int: int) -> float:
    if q_int <= 1:
        return 0.10
    if q_int == 2:
        return 0.30
    if q_int == 3:
        return 0.50
    if q_int == 4:
        return 0.70
    return 0.90


# ---------------------------------------------------------------------- 训练主体
def train(args, proto, prep, tag: str, log=None) -> Path:
    """训练 CRC 校正器并落盘；契约与 `v6x.model.train_corrector` 相同。"""
    import copy
    import torch

    log = log if callable(log) else (lambda m: spec.candle(m, log))
    core = _official()
    M.seed_all(int(args.seed))          # 与 v6x.model.train_corrector 同样的播种位置

    L, H, V = int(proto['seq_len']), int(proto['horizon']), int(proto['channels'])
    lab = int(proto['label_len'])
    inner, train_end = int(proto['inner_fit_end']), int(proto['train_end'])
    data, stamp = prep['data'], prep['stamp']
    mean = np.asarray(prep['mean'], np.float64)
    scale = np.asarray(prep['scale'], np.float64)
    if float(getattr(args, 'crc_val_ratio', 1.0)) != 1.0:
        raise NotImplementedError('on-demand 实现只支持 crc_val_ratio=1.0')

    tr_origins = np.arange(L, inner, dtype=np.int64)
    va_origins = np.arange(max(L, inner), train_end, dtype=np.int64)
    n_tr, n_va = len(tr_origins), len(va_origins)
    budget = plan(proto, int(args.d_model))
    log(f"== on-demand CRC == train={n_tr} val={n_va} dim_aug={budget['dim_aug']} "
        f"est_disk={budget['disk_total_gib']} GiB peak_hint={budget['ram_floor_gib']} GiB")

    ckpt_dir_arg = getattr(args, 'crc_ckpt_dir', None)
    if ckpt_dir_arg and str(ckpt_dir_arg).strip():
        out_dir = Path(str(ckpt_dir_arg).strip())
    else:
        out_dir = Path(args.checkpoints) / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    work = out_dir / '_ondemand'
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(work).free / 2 ** 30
    need = budget['disk_total_gib'] * 1.1 + 12.0
    if free < need:
        shutil.rmtree(work, ignore_errors=True)
        raise RuntimeError(f'磁盘不足：需要约 {need:.1f} GiB，当前空闲 {free:.1f} GiB')
    log(f"scratch={work} free={free:.1f} GiB")

    series = Series(data, stamp, L, H, lab)
    memmaps: List[np.memmap] = []
    stages = {}

    def mem(shape, name):
        mm = np.memmap(work / f'{name}.bin', dtype=np.float32, mode='w+', shape=shape)
        memmaps.append(mm)
        _CACHE_MAPS.append(mm)
        return mm

    _CACHE_MAPS.clear()

    try:
        # ---- 0. 冻结骨干（RNG 消耗与官方一致） ----
        t0 = time.time()
        b_args = copy.deepcopy(args)
        b_args.model = getattr(args, 'baseline_model', None) or args.model
        b_exp = _ltf().Exp_Long_Term_Forecast(b_args)
        ckpt = Path(args.checkpoints) / M.baseline_setting(b_args) / 'checkpoint.pth'
        if not ckpt.exists():
            raise FileNotFoundError(f'骨干 checkpoint 缺失（需 warm_start）: {ckpt}')
        state = torch.load(ckpt, map_location=args.device)
        try:
            b_exp.model.load_state_dict(state)
        except RuntimeError:
            b_exp.model.load_state_dict(state, strict=False)
        backbone = b_exp.model.to(args.device).eval()
        stages['backbone_load'] = round(time.time() - t0, 1)
        log(f"[1/8] backbone {ckpt.name} ({stages['backbone_load']}s rss={_rss_gib():.2f} GiB)")

        # ---- 1. 逐批前向，yhat 落盘（不驻留 W/y/yhat 全量） ----
        t0 = time.time()
        yh_tr = mem((V, n_tr, H), 'yhat_train')      # (N,B,H)：逐节点连续
        sink = _Sink(yh_tr, work / 'yhat_train.bin')
        order = np.empty(n_tr, dtype=np.int64)
        pos = 0
        bs = int(args.batch_size)
        for ids in _sample_pos(n_tr, bs):            # perm1，与官方 loader 同序
            X = np.ascontiguousarray(series.x(tr_origins[ids]))
            sx, sy, tail = series.marks(tr_origins[ids])
            out = M.forward_batch(backbone, args, X, sx, sy, tail)
            yh_tr[:, pos:pos + len(ids), :] = np.transpose(out, (2, 0, 1))
            sink.wrote(len(ids) * H * V * 4)
            order[pos:pos + len(ids)] = tr_origins[ids]
            pos += len(ids)
            del X, out, sx, sy, tail
        if pos != n_tr:
            raise RuntimeError(f'训练窗数目不一致: {pos} != {n_tr}')

        yh_va = mem((V, n_va, H), 'yhat_val')
        pos = 0
        for ids in _seq_pos(n_va, bs):
            orig = va_origins[ids]
            X = np.ascontiguousarray(series.x(orig))
            sx, sy, tail = series.marks(orig)
            out = M.forward_batch(backbone, args, X, sx, sy, tail)
            yh_va[:, pos:pos + len(ids), :] = np.transpose(out, (2, 0, 1))
            pos += len(ids)
            del X, out, sx, sy, tail
        _Sink(yh_va, work / 'yhat_val.bin').sync()
        stages['predict'] = round(time.time() - t0, 1)
        log(f"[2/8] yhat streamed ({stages['predict']}s rss={_rss_gib():.2f} GiB)")

        # ---- 2. 相关图（分块充分统计） ----
        t0 = time.time()
        A = corr_graph(data, L, tr_origins, mean, scale, int(args.top_k), 0.2, chunk=256)
        dens = float(A.sum()) / A.shape[0] ** 2
        stages['graph'] = round(time.time() - t0, 1)
        log(f"[3/8] graph density={dens:.3f} ({stages['graph']}s)")

        # ---- 3. MTL 编码器预训练（逐批 R） ----
        t0 = time.time()
        pre = core.PretrainableEncoderMTL(A, L, H, V, int(args.d_model), int(args.q_val))
        _mtl_train(pre, series, yh_tr, order, va_origins, yh_va, n_tr, n_va, log,
                   max_epochs=_env_int('OND_MTL_EPOCHS', 80))
        stages['mtl'] = round(time.time() - t0, 1)
        log(f"[4/8] MTL done ({stages['mtl']}s rss={_rss_gib():.2f} GiB)")
        gc.collect()
        torch.cuda.empty_cache()

        # ---- 4. 多尺度先验：逐块算原始特征，邻居聚合整体做一次 ----
        # 聚合必须整体做：`F0[:,:,k] @ At` 的 GEMM 分块形状变化会改变末位舍入，
        # 而标准化分母是 MAD（可能只有 1e-6 量级），末位差异会被放大到 1e-2。
        t0 = time.time()
        At = _row_norm_T(A)
        F0 = np.empty((n_tr, V, PRIOR_DIM), dtype=np.float32)
        for a, b in _ranges(n_tr, PRIOR_CHUNK):
            F0[a:b] = _prior_features(np.ascontiguousarray(series.x(order[a:b])))
        Fg = _neighbor_agg(F0, At)
        del F0
        med = np.median(Fg, axis=(0, 1), keepdims=True)
        mad = np.median(np.abs(Fg - med), axis=(0, 1), keepdims=True) + 1e-6
        F_mu, F_sd = med.astype(np.float32), mad.astype(np.float32)
        stages['priors'] = round(time.time() - t0, 1)
        log(f"[5/8] priors ready ({stages['priors']}s rss={_rss_gib():.2f} GiB)")

        # ---- 5. 增广特征 Z_aug（编码按 512 对齐落盘，归一化逐块等价） ----
        t0 = time.time()
        D = int(args.d_model) + PRIOR_DIM
        Z_tr = mem((n_tr, V, D), 'z_train')
        zsink = _Sink(Z_tr, work / 'z_train.bin')
        for a, b in _ranges(n_tr, ENCODE_CHUNK):
            X = np.ascontiguousarray(series.x(order[a:b]))
            Zc = core.encode_with_encoder(pre.encoder, X, args.device)
            Fn = ((Fg[a:b] - F_mu) / (F_sd + 1e-6)).astype(np.float32)
            Z_tr[a:b] = np.concatenate([Zc, Fn], axis=-1)
            zsink.wrote((b - a) * V * D * 4)
            del X, Zc, Fn
        del Fg
        gc.collect()

        F0v = np.empty((n_va, V, PRIOR_DIM), dtype=np.float32)
        for a, b in _ranges(n_va, PRIOR_CHUNK):
            F0v[a:b] = _prior_features(np.ascontiguousarray(series.x(va_origins[a:b])))
        Fgv = _neighbor_agg(F0v, At)
        del F0v
        Z_va = mem((n_va, V, D), 'z_val')
        for a, b in _ranges(n_va, ENCODE_CHUNK):
            X = np.ascontiguousarray(series.x(va_origins[a:b]))
            Zc = core.encode_with_encoder(pre.encoder, X, args.device)
            Fn = ((Fgv[a:b] - F_mu) / (F_sd + 1e-6)).astype(np.float32)
            Z_va[a:b] = np.concatenate([Zc, Fn], axis=-1)
            del X, Zc, Fn
        _Sink(Z_va, work / 'z_val.bin').sync()
        del Fgv
        stages['encode'] = round(time.time() - t0, 1)
        log(f"[6/8] Z_aug cached {tuple(Z_tr.shape)} ({stages['encode']}s rss={_rss_gib():.2f} GiB)")

        # ---- 6. 逐节点 ridge ----
        t0 = time.time()
        hyb = core.HybridTrainer(pre.encoder, A, F_mu=F_mu, F_sd=F_sd, H=H, N=V, P=L,
                                 node_emb_dim=16, use_dir_gate=True,
                                 quantile_q=_quantile_from_q(int(args.q_val)),
                                 improve_eps=0.01, scales=PRIOR_SCALES,
                                 freq_bands=PRIOR_BANDS, use_robust=True, top_m=None)
        W_list, val_mae_lin = _ridge(Z_tr, yh_tr, Z_va, yh_va, series, order, va_origins, D, H, n_va)
        hyb.W_list_t = [torch.from_numpy(w.astype(np.float32)).to(hyb.device) for w in W_list]
        stages['ridge'] = round(time.time() - t0, 1)
        log(f"[7/8] ridge done, Linear-only Val MAE = {val_mae_lin:.4f} "
            f"({stages['ridge']}s rss={_rss_gib():.2f} GiB)")

        # ---- 7. tau（按 h 分块分位数） ----
        t0 = time.time()
        hyb.tau_map = torch.from_numpy(
            _tau_map(hyb, Z_va, yh_va, series, va_origins, n_va, H, V, work).astype(np.float32)
        ).to(hyb.device)
        stages['tau'] = round(time.time() - t0, 1)
        log(f"[8/8a] tau_map ({stages['tau']}s)")

        # ---- 8. 共享 MLP + blend 校准 ----
        t0 = time.time()
        _fit_hybrid(hyb, series, yh_tr, order, va_origins, yh_va, Z_tr, Z_va,
                    val_mae_lin, n_tr, n_va, H, V, log)
        stages['hybrid'] = round(time.time() - t0, 1)

        t0 = time.time()
        path = out_dir / 'crc_corrector_val100.pth'
        torch.save(hyb, path)
        stages['save'] = round(time.time() - t0, 1)
        log(f"[done] saved {path} peak_rss={_rss_gib():.2f} GiB stages={stages}")
        return path
    finally:
        for mm in memmaps:
            try:
                mm.flush()
            except Exception:
                pass
        memmaps.clear()
        del memmaps
        gc.collect()
        shutil.rmtree(work, ignore_errors=True)


# ------------------------------------------------------------------ MTL 预训练
def _mtl_train(model, series, yh_tr, order, va_origins, yh_va, n_tr, n_va, log,
               max_epochs: int = 80):
    """官方 `mtl_pretrain_trainer` 的逐批版本：loss / 优化器 / 早停完全一致。"""
    import torch
    import torch.nn.functional as F
    from copy import deepcopy

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    batch, bs_val = 64, 128
    best_mae, bad, best_state = float('inf'), 0, None

    for epoch in range(1, max_epochs + 1):
        model.train()
        total, nb = 0.0, 0
        for ids in _sample_pos(n_tr, batch):
            orig = order[ids]
            xb = np.ascontiguousarray(series.x(orig))
            yb_np = np.ascontiguousarray(series.y(orig))
            rb_np = np.ascontiguousarray(yb_np - np.transpose(yh_tr[:, ids, :], (1, 2, 0)))
            wb = torch.from_numpy(xb).to(device)
            yb = torch.from_numpy(yb_np).to(device)
            Rb = torch.from_numpy(rb_np).to(device)
            opt.zero_grad()
            y_p, dy_p, r_p = model(wb)
            dy_target = yb - wb[:, -1:, :]
            Ly = F.mse_loss(y_p, yb)
            Ldy = F.mse_loss(dy_p, dy_target)
            Lr = F.l1_loss(r_p, Rb)
            loss = (torch.exp(-model.log_sigma_y) * Ly * 0.5 + model.log_sigma_y * 0.5 +
                    torch.exp(-model.log_sigma_dy) * Ldy * 0.5 + model.log_sigma_dy * 0.5 +
                    torch.exp(-model.log_sigma_r) * Lr * 0.5 + model.log_sigma_r * 0.5)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.item())
            nb += 1
            if nb % 32 == 0:
                _drop_all()
            del wb, yb, Rb, xb, yb_np, rb_np, y_p, dy_p, r_p, Ly, Ldy, Lr, loss

        model.eval()
        err = 0.0
        with torch.no_grad():
            for ids in _seq_pos(n_va, bs_val):
                orig = va_origins[ids]
                wv = torch.from_numpy(np.ascontiguousarray(series.x(orig))).to(device)
                yv = torch.from_numpy(np.ascontiguousarray(series.y(orig))).to(device)
                yv_p, _, _ = model(wv)
                err += F.l1_loss(yv_p, yv, reduction='sum').item()
                del wv, yv, yv_p
        mae_v_y = err / n_va
        log(f"MTL Epoch {epoch:03d}: TrainLoss={total / max(nb, 1):.4f} | Val MAE(y)={mae_v_y:.4f}")
        if mae_v_y < best_mae:
            best_mae, bad, best_state = mae_v_y, 0, deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= 10:
                log(f"Early stopping at epoch {epoch}.")
                break
    if best_state:
        model.load_state_dict(best_state)


# ---------------------------------------------------------------------- ridge
def _ridge(Z_tr, yh_tr, Z_va, yh_va, series, order, va_origins, D, H, n_va, l2=1e-2):
    """逐节点 ridge：`Z^T Z`、`Z^T R` 为可加充分统计；节点内部仍一次性求和。"""
    V = int(Z_tr.shape[1])
    eye = np.eye(D, dtype=np.float32)
    W_list = []
    acc = 0.0
    for i in range(V):
        Zi = np.ascontiguousarray(Z_tr[:, i, :])                 # (B,D)
        Ri = (series.y_node(order, i) - np.ascontiguousarray(yh_tr[i])).astype(np.float32)
        Ai = Zi.T @ Zi + l2 * eye
        bi = Zi.T @ Ri
        w = np.linalg.solve(Ai, bi)
        W_list.append(w)
        Zv = np.ascontiguousarray(Z_va[:, i, :])
        diff = series.y_node(va_origins, i) - (np.ascontiguousarray(yh_va[i]) + Zv @ w)
        acc += float(np.abs(diff).sum())
        del Zi, Ri, Ai, bi, Zv, diff
        if (i + 1) % 32 == 0:
            _drop_all()
    return W_list, acc / float(n_va * H * V)


# ------------------------------------------------------------------------ tau
def _tau_map(hyb, Z_va, yh_va, series, va_origins, n_va, H, V, work, h_block=24):
    """`abs_res` 写盘 `(H,B,V)`；分 h 块求分位数——每个 `(h,i)` 仍是全量排序。"""
    import torch

    path = work / 'abs_val.bin'
    abs_mm = np.memmap(path, dtype=np.float32, mode='w+', shape=(H, n_va, V))
    for a, b in _ranges(n_va, VAL_CHUNK):
        ids = va_origins[a:b]
        Zb = torch.from_numpy(np.ascontiguousarray(Z_va[a:b])).to(hyb.device)
        yb = torch.from_numpy(np.ascontiguousarray(series.y(ids))).to(hyb.device)
        yhb = torch.from_numpy(np.ascontiguousarray(
            np.transpose(yh_va[:, a:b, :], (1, 2, 0)))).to(hyb.device)
        with torch.no_grad():
            r_lin = hyb._r_linear(Zb)
            res = torch.abs(yb - (yhb + r_lin)).cpu().numpy()
        abs_mm[:, a:b, :] = np.transpose(res, (1, 0, 2))
        del Zb, yb, yhb, r_lin, res
        gc.collect()
        torch.cuda.empty_cache()

    q = float(hyb.quantile_q)
    tau = np.empty((H, V), dtype=np.float32)
    for a, b in _ranges(H, h_block):
        tau[a:b] = np.quantile(abs_mm[a:b], q, axis=1)
    del abs_mm
    gc.collect()
    path.unlink(missing_ok=True)
    return tau


# ------------------------------------------------------------- 共享 MLP + blend
def _fit_hybrid(hyb, series, yh_tr, order, va_origins, yh_va, Z_tr, Z_va,
                val_mae_lin, n_tr, n_va, H, V, log):
    import torch
    import torch.nn.functional as F
    from copy import deepcopy

    dev = hyb.device
    hyb._init_shared(d_aug=int(Z_tr.shape[-1]), node_emb_dim=hyb.node_emb.embedding_dim)

    opt = torch.optim.Adam(hyb.shared_mlp.parameters(), lr=hyb.lr, weight_decay=hyb.wd)
    best_mae, best_state, bad = val_mae_lin, deepcopy(hyb.shared_mlp.state_dict()), 0
    bs = int(hyb.batch_size)

    epochs = min(hyb.max_epochs, _env_int('OND_MLP_EPOCHS', hyb.max_epochs))
    for ep in range(1, epochs + 1):
        hyb.shared_mlp.train()
        ep_batches = 0
        for ids in _sample_pos(n_tr, bs):
            ep_batches += 1
            orig = order[ids]
            Zb = torch.from_numpy(np.ascontiguousarray(Z_tr[ids])).to(dev)
            yb = torch.from_numpy(np.ascontiguousarray(series.y(orig))).to(dev)
            yh_b = torch.from_numpy(np.ascontiguousarray(
                np.transpose(yh_tr[:, ids, :], (1, 2, 0)))).to(dev)
            opt.zero_grad()
            r_lin = hyb._r_linear(Zb.detach())
            r_delta = hyb._r_delta(Zb)
            tau = hyb.tau_map.unsqueeze(0).expand_as(r_delta)
            r_delta_c = hyb._apply_dir_gate(r_delta, yb, yh_b, r_lin, tau)
            y_f = yh_b.detach() + r_lin + r_delta_c
            loss = F.l1_loss(y_f, yb) + hyb.l2_delta * (r_delta_c ** 2).mean()
            loss.backward()
            opt.step()
            del Zb, yb, yh_b, r_lin, r_delta, tau, r_delta_c, y_f, loss
            if ep_batches % 32 == 0:
                _drop_all()
        mae_v_mix = _val_mix(hyb, series, va_origins, yh_va, Z_va, n_va, H, V)
        log(f"[Hybrid] Epoch {ep:03d}: Val MAE (mixed)={mae_v_mix:.4f}")
        if mae_v_mix < best_mae:
            best_mae, best_state, bad = mae_v_mix, deepcopy(hyb.shared_mlp.state_dict()), 0
        else:
            bad += 1
            if bad >= hyb.patience:
                log(f"Early stopping at epoch {ep}.")
                break
    if best_state:
        hyb.shared_mlp.load_state_dict(best_state)

    log("[Hybrid] Calibrating per-(node,h) blend weights...")
    hyb.W_blend = _blend(hyb, series, va_origins, yh_va, Z_va, n_va, H, V)
    log("[Hybrid] Blending calibration done.")


def _val_mix(hyb, series, va_origins, yh_va, Z_va, n_va, H, V):
    """逐 epoch 验证的混合 MAE（按批累加，等价于官方全量 mean）。"""
    import torch

    dev = hyb.device
    a_lin = np.zeros((H, V), np.float64)
    a_hyb = np.zeros((H, V), np.float64)
    hyb.shared_mlp.eval()
    with torch.no_grad():
        for a, b in _ranges(n_va, VAL_CHUNK):
            ids = va_origins[a:b]
            Zb = torch.from_numpy(np.ascontiguousarray(Z_va[a:b])).to(dev)
            yb = torch.from_numpy(np.ascontiguousarray(series.y(ids))).to(dev)
            yhb = torch.from_numpy(np.ascontiguousarray(
                np.transpose(yh_va[:, a:b, :], (1, 2, 0)))).to(dev)
            r_lin = hyb._r_linear(Zb)
            r_delta = hyb._r_delta(Zb)
            tau = hyb.tau_map.unsqueeze(0).expand_as(r_delta)
            r_delta = torch.clamp(r_delta, -tau, tau)
            y_lin = yhb + r_lin
            y_hyb = y_lin + r_delta
            a_lin += torch.abs(yb - y_lin).sum(0).double().cpu().numpy()
            a_hyb += torch.abs(yb - y_hyb).sum(0).double().cpu().numpy()
            del Zb, yb, yhb, r_lin, r_delta, tau, y_lin, y_hyb
    err_lin = torch.from_numpy((a_lin / n_va).astype(np.float32))
    err_hyb = torch.from_numpy((a_hyb / n_va).astype(np.float32))
    better = (err_hyb + 1e-8) < (err_lin * (1 - hyb.improve_eps))
    return float(torch.mean(torch.where(better, err_hyb, err_lin)).item())


def _blend(hyb, series, va_origins, yh_va, Z_va, n_va, H, V):
    """blend 网格：同一网格、同一比较顺序（w1 外层 → w2 内层，严格 `< best-1e-12`）。"""
    import torch

    dev = hyb.device
    grid = [0.0, 0.25, 0.5, 0.75, 1.0]
    combos = [(w1, w2) for w1 in grid for w2 in grid]
    base_acc = np.zeros((H, V), np.float64)
    combo_acc = np.zeros((len(combos), H, V), np.float64)

    with torch.no_grad():
        for a, b in _ranges(n_va, VAL_CHUNK):
            ids = va_origins[a:b]
            Zb = torch.from_numpy(np.ascontiguousarray(Z_va[a:b])).to(dev)
            yb = torch.from_numpy(np.ascontiguousarray(series.y(ids))).to(dev)
            base = torch.from_numpy(np.ascontiguousarray(
                np.transpose(yh_va[:, a:b, :], (1, 2, 0)))).to(dev)
            r_lin = hyb._r_linear(Zb)
            r_delta = hyb._r_delta(Zb)
            tau = hyb.tau_map.unsqueeze(0).expand_as(r_delta)
            r_delta = torch.clamp(r_delta, -tau, tau)
            base_acc += torch.abs(yb - base).sum(0).double().cpu().numpy()
            for ci, (w1, w2) in enumerate(combos):
                combo_acc[ci] += torch.abs(yb - (base + w1 * r_lin + w2 * r_delta)).sum(0) \
                    .double().cpu().numpy()
            del Zb, yb, base, r_lin, r_delta, tau

    base_mae = (base_acc / n_va).astype(np.float32).astype(np.float64)
    m = (combo_acc / n_va).astype(np.float32).astype(np.float64)
    best_mae = base_mae.copy()
    best_w = np.zeros((H, V, 2), np.float64)
    for ci, (w1, w2) in enumerate(combos):
        upd = m[ci] < best_mae - 1e-12
        best_mae = np.where(upd, m[ci], best_mae)
        best_w[:, :, 0] = np.where(upd, w1, best_w[:, :, 0])
        best_w[:, :, 1] = np.where(upd, w2, best_w[:, :, 1])
    reset = best_mae > base_mae * (1 - hyb.improve_eps)
    best_w[reset] = 0.0

    W_blend = torch.zeros(V, H, 2, device=dev)
    W_blend[:, :, 0] = torch.from_numpy(best_w[:, :, 0].T.astype(np.float32)).to(dev)
    W_blend[:, :, 1] = torch.from_numpy(best_w[:, :, 1].T.astype(np.float32)).to(dev)
    return W_blend

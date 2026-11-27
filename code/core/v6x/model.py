"""数据准备、官方 backbone 训练、CRC 校正器训练与流式预测。

同一套预处理/窗口定义同时供训练与推理使用，避免训练/评估口径漂移。
官方实现（vendor/CRC 与 vendor/Time-Series-Library）不被修改，只在外部装配。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from v6x import spec

VENDOR = spec.ROOT / 'vendor' / 'CRC'
if str(VENDOR) not in sys.path:
    sys.path.insert(0, str(VENDOR))


def vendor_import():
    """把 vendor/CRC 放到 sys.path 首位并导入官方模块。"""
    if str(VENDOR) not in sys.path:
        sys.path.insert(0, str(VENDOR))
    import importlib
    return (importlib.import_module('exp.exp_long_term_forecasting'),
            importlib.import_module('exp.exp_crc'),
            importlib.import_module('data_provider.data_factory'))


def default_args():
    """官方 run.py 的 argparse 默认值（只执行 parser 与 add_argument 语句）。"""
    import argparse
    import ast
    run_py = VENDOR / 'run.py'
    tree = ast.parse(run_py.read_text(encoding='utf-8'))
    main = [n for n in tree.body if isinstance(n, ast.If)
            and ast.unparse(n.test) == "__name__ == '__main__'"]
    if len(main) != 1:
        raise RuntimeError('未找到唯一的官方 main 块')
    body = []
    for stmt in main[0].body:
        if isinstance(stmt, ast.Assign) and isinstance(stmt.targets[0], ast.Name) \
                and stmt.targets[0].id == 'parser':
            body.append(stmt)
        elif isinstance(stmt, ast.Expr) and 'add_argument' in ast.unparse(stmt.value):
            body.append(stmt)
    module = ast.Module(body=body, type_ignores=[])
    scope = {'argparse': argparse}
    exec(compile(module, str(run_py), 'exec'), scope)
    parser = scope['parser']
    ns = argparse.Namespace()
    parser.parse_args(['--task_name', 'long_term_forecast', '--is_training', '1',
                       '--model_id', 'defaults', '--model', 'DLinear', '--data', 'ETTh1'],
                      namespace=ns)
    return vars(ns)


def prepare_series(dataset, data_root, proto):
    """按官方 data_loader 的口径读取、排序列、按训练段拟合标准化、生成时间编码。"""
    from utils.timefeatures import time_features
    s = spec.DATASETS[dataset]
    path = Path(data_root) / s['sub'] / s['csv']
    frame = pd.read_csv(path)
    if 'date' not in frame.columns:
        raise ValueError(f'{path} 缺少 date 列')
    cols = list(frame.columns)
    for name in ('OT', 'date'):
        if name in cols:
            cols.remove(name)
    if 'OT' in frame.columns:
        frame = frame[['date'] + cols + ['OT']]
    values = frame[frame.columns[1:]].to_numpy(dtype=np.float64)
    if values.shape[1] != proto['channels']:
        raise ValueError(f"{dataset} 通道数 {values.shape[1]} != 协议 {proto['channels']}")
    train_rows = values[:proto['inner_fit_end']]
    mean = train_rows.mean(axis=0)
    scale = train_rows.std(axis=0)
    scale = np.where(scale > 1e-12, scale, 1.0)
    data = ((values - mean) / scale).astype(np.float32)
    stamp = time_features(pd.to_datetime(frame['date'].values), freq=s['freq']).transpose(1, 0)
    stamp = stamp.astype(np.float32)
    return dict(data=data, stamp=stamp, mean=mean, scale=scale, rows=len(frame),
                columns=[c for c in frame.columns[1:]], path=str(path),
                raw_head=values[:0].shape)


class Scaler:
    """只提供 Exp_CRC 需要的 inverse_transform 语义。"""

    def __init__(self, mean, scale):
        self.mean_, self.scale_ = np.asarray(mean, float), np.asarray(scale, float)

    def inverse_transform(self, values):
        return np.asarray(values, float) * self.scale_ + self.mean_

    def transform(self, values):
        return (np.asarray(values, float) - self.mean_) / self.scale_


class WindowSet:
    """官方窗口定义：起点 u → x=series[u-L:u], y=series[u:u+H]。"""

    def __init__(self, prep, origins, proto):
        self.data, self.stamp = prep['data'], prep['stamp']
        self.origins = np.asarray(origins, dtype=np.int64)
        self.L, self.H, self.label = proto['seq_len'], proto['horizon'], proto['label_len']
        self.scaler = Scaler(prep['mean'], prep['scale'])
        self.scale = True

    def __len__(self):
        return len(self.origins)

    def __getitem__(self, i):
        import torch
        u = int(self.origins[i])
        x = self.data[u - self.L:u]
        y = self.data[u:u + self.H]
        xm = self.stamp[u - self.L:u]
        ym = self.stamp[u - self.label:u + self.H]
        return (torch.from_numpy(np.ascontiguousarray(x)),
                torch.from_numpy(np.ascontiguousarray(y)),
                torch.from_numpy(np.ascontiguousarray(xm)),
                torch.from_numpy(np.ascontiguousarray(ym)))


def provider(args, prep, proto):
    """替换官方 data_factory：train=[0, inner_fit_end)，val=[inner_fit_end, train_end)。"""
    import torch
    sets = {'train': WindowSet(prep, range(proto['seq_len'], proto['inner_fit_end']), proto),
            'val': WindowSet(prep, range(max(proto['seq_len'], proto['inner_fit_end']),
                                         proto['train_end']), proto)}

    def factory(a, flag):
        if flag not in sets:
            raise ValueError(f'拒绝访问未授权切分: {flag}')
        ds = sets[flag]
        loader = torch.utils.data.DataLoader(ds, batch_size=a.batch_size, shuffle=(flag == 'train'),
                                             num_workers=0, drop_last=False)
        return ds, loader
    return factory


def make_args(prep, proto, backbone, seed, checkpoints, data_root, model=None, warm=False):
    import torch
    args = default_args()
    official, meta = spec.official_args(args, proto['dataset'], backbone, proto['horizon'])
    official.update(enc_in=proto['channels'], dec_in=proto['channels'], c_out=proto['channels'],
                    model=model or backbone, baseline_model=backbone, seed=seed,
                    checkpoints=str(checkpoints), root_path=str(data_root),
                    data_path=spec.DATASETS[proto['dataset']]['csv'],
                    model_id=f"v6x_{proto['dataset']}_{backbone}_H{proto['horizon']}_s{seed}",
                    warm_start=bool(warm), use_gpu=torch.cuda.is_available(), gpu=0)
    ns = type('Args', (), {})()
    for key, value in official.items():
        setattr(ns, key, value)
    ns.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    ns.use_gpu = torch.cuda.is_available()
    ns._meta = meta
    return ns


def seed_all(seed):
    import random
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def patch_factory(factory):
    """Exp 类通过模块级 data_provider 取数据，这里替换为受限 provider。"""
    ltf, crc, _ = vendor_import()
    ltf.data_provider = factory
    crc.data_provider = factory
    return ltf, crc


def baseline_setting(args):
    if args.data != 'custom':
        tag = args.data
    else:
        tag = os.path.splitext(os.path.basename(args.data_path))[0]
    return f"baseline_{args.baseline_model}_{tag}_pl{args.pred_len}_dm{args.d_model}_enc{args.enc_in}"


def train_backbone(args, factory, setting, log):
    import torch
    from adapters.sealed_train import sealed_official
    ltf, crc, data_provider = vendor_import()
    seed_all(args.seed)
    with sealed_official(ltf, crc, data_provider, provider=factory) as audit:
        exp = ltf.Exp_Long_Term_Forecast(args)
        exp.train(setting)
        if audit['test_calls']:
            raise RuntimeError('训练期试图调用官方 test()')
    log(f'scalar: seal audit {audit}')
    path = Path(args.checkpoints) / setting / 'checkpoint.pth'
    if not path.exists():
        raise RuntimeError('官方训练未产出 checkpoint')
    return path


def train_corrector(args, factory, tag, log, bounded=None):
    """训练 CRC 校正器；骨干 checkpoint 必须已存在（warm_start）。"""
    import torch
    from adapters.sealed_train import sealed_official
    ltf, crc, data_provider = vendor_import()
    from v6x import crc_mem
    crc_mem.patch()
    seed_all(args.seed)
    args.warm_start = True
    if bounded is None:
        with sealed_official(ltf, crc, data_provider, provider=factory) as audit:
            exp = crc.Exp_CRC(args)
            corrector = exp.train(tag)
        log(f'crc seal audit {audit}')
    else:
        from v6x import crc_bounded
        corrector = crc_bounded.train(args, factory, tag, log)
    path = Path(args.checkpoints) / tag / 'crc_corrector_val100.pth'
    if not path.exists():
        raise RuntimeError('CRC 校正器未落盘')
    return path


def load_backbone(args):
    """按官方 _build_model 构图并载入 checkpoint。"""
    import torch
    ltf, _ = patch_factory(lambda a, flag: (_ for _ in ()).throw(RuntimeError('no data')))
    setting = baseline_setting(args)
    ckpt = Path(args.checkpoints) / setting / 'checkpoint.pth'
    if not ckpt.exists():
        raise FileNotFoundError(ckpt)
    model = ltf.Exp_Long_Term_Forecast(args)._build_model()
    state = torch.load(ckpt, map_location=args.device)
    try:
        model.load_state_dict(state)
    except RuntimeError:
        model.load_state_dict(state, strict=False)
    model.to(args.device).eval()
    return model


def load_corrector(args, tag):
    import torch
    path = Path(args.checkpoints) / tag / 'crc_corrector_val100.pth'
    if not path.exists():
        raise FileNotFoundError(path)
    return torch.load(path, map_location=args.device, weights_only=False)


def forward_batch(model, args, W, stamp_x, stamp_y, tail):
    """与官方 _get_predictions 完全一致的调用序列（dec=[label 段真实值, 0]）。"""
    import torch
    bx = torch.from_numpy(np.ascontiguousarray(W)).float().to(args.device)
    B = bx.shape[0]
    dec = torch.zeros((B, args.label_len + args.pred_len, W.shape[2]), dtype=torch.float32,
                      device=args.device)
    dec[:, :args.label_len] = torch.from_numpy(np.ascontiguousarray(tail)).float().to(args.device)
    xm = torch.from_numpy(np.ascontiguousarray(stamp_x)).float().to(args.device)
    ym = torch.from_numpy(np.ascontiguousarray(stamp_y)).float().to(args.device)
    with torch.no_grad():
        out = model(bx, xm, dec, ym)
    f_dim = -1 if args.features == 'MS' else 0
    return out[:, -args.pred_len:, f_dim:].cpu().numpy().astype(np.float32)


def decompose(corrector, W, tau_scale=1.0):
    """r_lin / r_clip，与 HybridTrainer.predict 构建方式一致。"""
    import torch
    Z = corrector._encode_aug(np.asarray(W, dtype=np.float32))
    Zt = torch.from_numpy(Z).to(corrector.device)
    with torch.no_grad():
        r_lin = corrector._r_linear(Zt)
        r_delta = corrector._r_delta(Zt)
        tau = corrector.tau_map.unsqueeze(0).expand_as(r_delta) * float(tau_scale)
        r_clip = torch.clamp(r_delta, -tau, tau)
    return (r_lin.cpu().numpy().astype(np.float32),
            r_clip.cpu().numpy().astype(np.float32))


def crc_predict(corrector, W, base):
    """CRC 最终预测：base + lin*blend0 + clip*blend1（与官方 predict 同构）。"""
    lin, clip = decompose(corrector, W)
    blend = corrector.W_blend.detach().cpu().numpy().transpose(1, 0, 2)
    return (base + lin * blend[None, :, :, 0] + clip * blend[None, :, :, 1]).astype(np.float32)

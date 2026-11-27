"""V6X: 四骨干 × {原始, CRC, V6} 的统一规格、协议与任务矩阵。

本模块只描述"实验是什么"，不执行任何训练或评估。
所有随机性、分段边界、超参数来源都在这里冻结并被 write_freeze() 落盘。
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (2024, 2025, 2026)
# 2026-11-15 用户确认：Electricity 只跑代表性种子 2024 以压缩租用周期。
SEEDS_BY_DATASET = {'Electricity': (2024,)}
BACKBONES = ('DLinear', 'PatchTST', 'TimesNet', 'TimeXer')
HORIZONS = (96, 192, 336, 720)
METHODS = ('orig', 'crc', 'v6')
SEQ_LEN = 96
LABEL_LEN = 48

# split 类型对应官方 data_loader 的固定边界；custom 用 0.7/0.1/0.2。
DATASETS = {
    'ETTh1': dict(csv='ETTh1.csv', sub='ETT-small', data='ETTh1', split='ett_h', freq='h', day=24),
    'ETTh2': dict(csv='ETTh2.csv', sub='ETT-small', data='ETTh2', split='ett_h', freq='h', day=24),
    'ETTm1': dict(csv='ETTm1.csv', sub='ETT-small', data='ETTm1', split='ett_m', freq='t', day=96),
    'ETTm2': dict(csv='ETTm2.csv', sub='ETT-small', data='ETTm2', split='ett_m', freq='t', day=96),
    'Weather': dict(csv='weather.csv', sub='weather', data='custom', split='custom', freq='h', day=24),
    'Electricity': dict(csv='Electricity.csv', sub='electricity', data='custom', split='custom', freq='h', day=24),
    # Traffic 于 2026-11-15 经用户确认移出正式矩阵（见 17_ 运行说明第 8 节）
}
SCRIPT_DIR = {'ETTh1': 'ETT_script', 'ETTh2': 'ETT_script', 'ETTm1': 'ETT_script',
              'ETTm2': 'ETT_script', 'Weather': 'Weather_script',
              'Electricity': 'ECL_script'}
V6_GRID = dict(alphas=(0.1, 1.0, 10.0), kappas=(0.25, 0.5, 1.0, 2.0, 4.0),
               budgets=(0.005, 0.01, 0.02, 0.04, 0.08, 0.16),
               lambdas=tuple(round(0.01 * i, 2) for i in range(101)))


# ---------------------------------------------------------------- 基础设施

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def text_digest(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                   encoding='utf-8')
    tmp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def candle(msg, log_path=None):
    line = f'[{time_str()}] {msg}'
    print(line, flush=True)
    if log_path:
        with Path(log_path).open('a', encoding='utf-8') as f:
            f.write(line + '\n')


def time_str():
    import datetime
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime('%Y-%m-%d %H:%M:%S')


# ---------------------------------------------------------------- 官方超参数

def parse_script(path):
    """把一个官方 .sh 解析为 [(flags dict)]，每个 run.py 调用一项。"""
    text = Path(path).read_text(encoding='utf-8')
    blocks = []
    current = None
    for raw in text.splitlines():
        line = raw.rstrip()
        if line.strip().startswith('python'):
            current = {}
            blocks.append(current)
            continue
        if current is None:
            continue
        token = line.strip().rstrip('\\').strip()
        if not token.startswith('--'):
            continue
        parts = token.split()
        key = parts[0][2:]
        value = ' '.join(parts[1:]).strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in '"\'':
            value = value[1:-1]
        current[key] = value
    return [b for b in blocks if b]


def official_table(vendor):
    """(model, csv_stem, pred_len) -> (flags, source file)。仅解析四骨干。"""
    root = Path(vendor) / 'scripts/long_term_forecast'
    table, sources = {}, {}
    for folder in root.iterdir():
        if not folder.is_dir():
            continue
        for script in sorted(folder.glob('*.sh')):
            name = script.stem
            model = next((m for m in BACKBONES if name == m or name.startswith(m + '_')), None)
            if model is None:
                continue
            for flags in parse_script(script):
                declared = flags.get('model')
                if declared is not None and not declared.startswith('$') and declared != model:
                    continue
                try:
                    horizon = int(flags['pred_len'])
                except (KeyError, ValueError):
                    continue
                stem = Path(flags.get('data_path', '')).stem.lower()
                key = (model, stem, horizon)
                if key in table:
                    continue
                table[key] = flags
                sources[key] = str(script.relative_to(root))
    return table, sources


def resolve_flags(table, sources, dataset, backbone, horizon):
    """精确匹配 -> 同族回退 -> run.py 默认。返回 (flags, 说明)。"""
    spec = DATASETS[dataset]
    stem = Path(spec['csv']).stem.lower()
    for key in ((backbone, stem, horizon),
                (backbone, 'etth1', horizon) if spec['split'] != 'custom' else (backbone, 'electricity', horizon),
                (backbone, 'etth1', horizon)):
        if key in table:
            return dict(table[key]), f'官方脚本 {sources[key]}'
    return {}, 'run.py 默认（该骨干在该数据集无官方脚本）'


NUMERIC = ('seq_len', 'label_len', 'pred_len', 'enc_in', 'dec_in', 'c_out', 'd_model', 'n_heads',
           'e_layers', 'd_layers', 'd_ff', 'factor', 'moving_avg', 'top_k', 'patch_len', 'stride',
           'batch_size', 'learning_rate', 'train_epochs', 'patience', 'dropout', 'p_hidden_dims',
           'p_hidden_layers', 'q_val', 'tau_scale', 'crc_val_ratio', 'num_workers', 'gpu')


def official_args(defaults, dataset, backbone, horizon):
    """把官方脚本 flags 合入 run.py 默认值。defaults 为 dict。"""
    spec = DATASETS[dataset]
    table, sources = official_table(ROOT / 'vendor/Time-Series-Library')
    flags, source = resolve_flags(table, sources, dataset, backbone, horizon)
    args = dict(defaults)
    applied = {}
    for key, value in flags.items():
        if key not in args:
            continue
        if key in NUMERIC:
            try:
                value = float(value) if '.' in str(value) else int(value)
            except ValueError:
                pass
        args[key] = value
        applied[key] = value
    args.update(task_name='long_term_forecast', is_training=1, features='M', target='OT',
                seq_len=SEQ_LEN, label_len=LABEL_LEN, pred_len=horizon, freq=spec['freq'],
                data=spec['data'], data_path=spec['csv'], itr=1, num_workers=0,
                use_gpu=True, use_multi_gpu=False, gpu=0, inverse=False, augmentation_ratio=0,
                q_val=3, tau_scale=1.0, crc_val_ratio=1.0, warm_start=False,
                crc_skip_retrain=False, des='v6x_fair_matrix')
    return args, dict(source=source, applied={k: applied[k] for k in sorted(applied)})


# ---------------------------------------------------------------- 协议分段

def split_borders(dataset, rows):
    spec = DATASETS[dataset]
    if spec['split'] == 'ett_h':
        return 12 * 30 * 24, 12 * 30 * 24 + 4 * 30 * 24
    if spec['split'] == 'ett_m':
        return 12 * 30 * 24 * 4, (12 * 30 * 24 * 4) + 4 * 30 * 24 * 4
    train = int(rows * 0.7)
    test = int(rows * 0.2)
    return train, rows - test


def protocol(dataset, horizon, rows, channels):
    """冻结的因果分段。dev 段完全早于测试段，骨干只在 [0, inner_fit_end) 上训练。"""
    train_end, test_start = split_borders(dataset, rows)
    inner_fit = int(round(train_end * 0.8))
    dev = train_end
    span = test_start - dev
    fit_end = dev + int(round(span * 0.4))
    cal_end = dev + int(round(span * 0.7))
    if min(fit_end - dev, cal_end - fit_end, test_start - cal_end) <= 0:
        raise ValueError(f'{dataset} development segment too short')
    day = DATASETS[dataset]['day']
    return dict(dataset=dataset, rows=rows, channels=channels, horizon=horizon, seq_len=SEQ_LEN,
                label_len=LABEL_LEN, day_steps=day, freq=DATASETS[dataset]['freq'],
                inner_fit_end=inner_fit, train_end=train_end,
                fit=[dev, fit_end], calibration=[fit_end, cal_end], policy=[cal_end, test_start],
                test=[test_start, rows - horizon], anchor=dev, stride=5,
                window=28 * day, refresh=max(1, day // 4),
                test_start=test_start)


def stream_start(proto):
    """为 V6 的成熟历史预留 H+window 个起点（含特征所需 168 个成熟起点）。"""
    need = proto['calibration'][0] - proto['window'] - proto['horizon'] - 8
    return max(proto['seq_len'] + proto['label_len'], need)


def var_chunk(horizon, channels, budget_bytes=1_100_000_000.0, engines=3):
    """按 (H/24) 个分组块的协方差内存反推每批变量数。

    每组状态为 (K,27,27) float64，K 为上窗内步长 5 采样的起点数（<=window/5+2）。
    """
    blocks = horizon // 24
    k = 140
    per_var = blocks * 27 * 27 * 8 * k * engines
    limit = int(max(4, min(channels, budget_bytes // max(per_var, 1))))
    return max(2, min(channels, limit))


def seeds_for(dataset):
    return tuple(SEEDS_BY_DATASET.get(dataset, SEEDS))


def tasks():
    out = []
    for dataset in DATASETS:
        for backbone in BACKBONES:
            for horizon in HORIZONS:
                for seed in seeds_for(dataset):
                    out.append(dict(task_id=f'{dataset}__{backbone}__H{horizon}__s{seed}',
                                    dataset=dataset, backbone=backbone, horizon=horizon, seed=seed))
    return out


def task_path(root, task):
    return Path(root) / 'tasks' / task['dataset'] / task['backbone'] / f"H{task['horizon']}" / f"seed{task['seed']}"


def matrix_summary():
    return dict(datasets=list(DATASETS), backbones=list(BACKBONES), horizons=list(HORIZONS),
                seeds=list(SEEDS), seeds_by_dataset={k: list(v) for k, v in SEEDS_BY_DATASET.items()},
                methods=list(METHODS),
                base_configs=len(DATASETS) * len(BACKBONES) * len(HORIZONS),
                runs=len(tasks()))

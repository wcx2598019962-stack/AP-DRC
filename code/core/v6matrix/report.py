"""Structured per-seed tables and honest partial/final publication snapshots."""
import collections
import csv
import io
import json
import time
from pathlib import Path
import numpy as np
from v6matrix import protocol as S
from v6matrix.runner import completed

FIELDS=['dataset','backbone','horizon','seed','method','mse','mae','delta_mse_pct','delta_mae_pct',
 'win_rate','degradation_rate','worst_10pct_mse','latency_ms','peak_memory_mb','peak_gpu_allocated_mb','peak_gpu_reserved_mb','peak_memory_scope',
 'alpha','kappa','budget','fixed_lambda','offline_alpha','n_test_origins','backbone_cv_seconds',
 'backbone_refit_seconds','cache_seconds','fit_calibration_seconds','test_replay_seconds','protocol_version']


def csv_text(rows):
    f=io.StringIO(newline='');w=csv.DictWriter(f,fieldnames=FIELDS);w.writeheader();w.writerows(rows)
    return f.getvalue()


def publish(config):
    root=Path(config['root']);dest=Path(config['results']);dest.mkdir(parents=True,exist_ok=True)
    results=[];main=[];abl=[]
    for task in S.tasks():
        out=S.task_dir(root,task)
        if not completed(out,verify=False):continue
        result=S.read_json(out/'RESULT.json');results.append(result)
        stages=result['training_audit']['stages'];selection=result['selection']
        def wall(name):return stages.get(name,{}).get('wall_seconds')
        for method,value in result['methods'].items():
            row={k:value.get(k) for k in FIELDS if k in value}
            row.update({k:task[k] for k in ['dataset','backbone','horizon','seed']})
            row.update(method=method,alpha=selection['alpha'] if method not in ['Base','EMA Bias','Offline Ridge'] else None,
                kappa=selection['kappa'] if method in ['Shared V6','V6-Full','V6-Stage1 Only','V6 w/o Cluster Sandwich'] else None,
                budget=selection['budget'] if method in ['Shared V6','V6-Full','V6 w/o Cluster Sandwich'] else None,
                fixed_lambda=selection['fixed_lambda'] if method=='V6-Fixed' else None,
                offline_alpha=selection['offline_alpha'] if method=='Offline Ridge' else None,
                backbone_cv_seconds=wall('backbone_train_inner_epoch_selection'),
                backbone_refit_seconds=wall('backbone_full_train_refit'),cache_seconds=wall('frozen_backbone_complete_prediction_cache'),
                fit_calibration_seconds=result['proof']['fit_and_selection_seconds'],test_replay_seconds=result['proof']['test_replay_seconds'],protocol_version=S.VERSION)
            (main if method in S.MAIN else abl).append(row)
    full=len(results)==len(S.tasks())
    lines=['# Shared V6 完整实验矩阵汇总','',f'协议：`{S.VERSION}`。生成时点：Unix {time.time():.0f}。',
        f'已完成 **{len(results)}/288** 个独立种子任务；基础配置 96 组，每组 2024/2025/2026 三种子。',
        '**当前为完整结果。**' if full else '**当前为部分结果，尚不可作为全矩阵结论。**','',
        '## 协议与指标口径','',
        '- 无 CRC 训练、推理或缓存。骨干仅使用 Train 内早停选轮数，再从头在完整 Train 重训。',
        '- ETTh 严格止于 14400，ETTm 严格止于 57600；Weather D=144。F=Train，C/P=Val 前后各半。',
        '- 完整标签窗口；成熟条件 p+H<=t；C/P 评价和在线训练按 a=96 对齐 stride=5，Test stride=1。',
        '- F 预处理与 Offline Ridge 使用全部完整 Train 预测起点；所有超参数仅用 C/P，Test 延续同一在线状态。',
        '- EMA Bias 按任务指定使用最近 24 个成熟残差的算术均值。Δ%=(方法/骨干−1)×100，负值表示改善。',
        '- Win Rate 为逐起点 MSE 严格更低比例；Degradation Rate 为 MSE 超过 Base 的 1.05 倍比例。Worst-10% 为各方法自身最差 ceil(0.1N) 个窗口。',
        '- 延迟是共享骨干缓存上的特征、在线更新和校正开销，不包含已单独记录的骨干推理生成；消融共享均值计算。',
        '- Peak Memory 是实测整个配置工作进程 RSS 峰值（包含骨干训练/缓存/共享评估），不是各方法独占峰值，不能据此宣称方法间内存优势。',
        '- 主表单元格为 MSE / MAE 的三种子均值±样本标准差；不足三种子明确显示 n，不以单种子标准差为零冒充稳定性。','']
    grouped=collections.defaultdict(list)
    for row in main:grouped[(row['dataset'],row['backbone'],row['horizon'],row['method'])].append(row)
    def format_cell(rows):
        if not rows:return '待完成'
        vals=[]
        for key in ['mse','mae']:
            a=np.array([r[key] for r in rows]);vals.append(f'{a.mean():.4f}'+(f'±{a.std(ddof=1):.4f}' if len(a)>1 else ''))
        return ' / '.join(vals)+f' (n={len(rows)})'
    for model in S.MODELS:
        lines += [f'## 主实验：{model}','', '|数据集|H|Base|EMA Bias|Offline Ridge|Shared V6|','|---|---:|---|---|---|---|']
        for ds in S.DATASETS:
            for h in S.HORIZONS:
                lines.append('|'+ '|'.join([ds,str(h)]+[format_cell(grouped[(ds,model,h,m)]) for m in S.MAIN])+'|')
        lines.append('')
    lines+=['## 核心机制消融','',f'已随共享缓存采集 {sum(S.needs_ablation(r["task"]) for r in results)}/96 个种子配置。']
    if full:
        ag=collections.defaultdict(list)
        for row in abl:ag[(row['dataset'],row['backbone'],row['horizon'],row['method'])].append(row)
        lines+=['','|数据集|骨干|H|'+ '|'.join(S.ABLATIONS)+'|','|---|---|---:|'+ '|'.join(['---']*5)+'|']
        for ds in ['ETTh1','ETTm2','Weather','Electricity']:
            for model in ['DLinear','TimeXer']:
                for h in S.HORIZONS:lines.append('|'+ '|'.join([ds,model,str(h)]+[format_cell(ag[(ds,model,h,m)]) for m in S.ABLATIONS])+'|')
    else:lines+=['主实验优先；完整主矩阵结束后发布正式消融 CSV 和对照表。逐配置消融已经写入各 RESULT.json，无须重新推理或保留大缓存。']
    lines+=['','## 最优超参数分布','', '|数据集|α 频数|κ 频数|B 频数|','|---|---|---|---|']
    distribution={}
    for ds in S.DATASETS:
        selected=[r['selection'] for r in results if r['task']['dataset']==ds]
        counts={k:dict(collections.Counter(str(r[k]) for r in selected)) for k in ['alpha','kappa','budget']};distribution[ds]=counts
        lines.append('|'+ '|'.join([ds]+[json.dumps(counts[k],sort_keys=True) for k in ['alpha','kappa','budget']])+'|')
    lines+=['','风险控制指标、每种子结果、实测进程内存和分阶段耗时见 CSV 与各任务的不可覆盖分次日志。',
        '两级收缩约束的是不确定性风险代理，不保证实际测试误差下降。保留所有退化结果，不按 Test 结果筛选设置。']
    outputs={'v6_main_benchmark.csv':csv_text(main),'v6_ablation_study.csv':csv_text(abl if full else []),
             'V6_EXPERIMENT_SUMMARY.md':'\n'.join(lines)+'\n'}
    snap=dest/'history'/str(time.time_ns());snap.mkdir(parents=True,exist_ok=False)
    for name,text in outputs.items():
        (snap/name).write_text(text,encoding='utf-8-sig' if name.endswith('.csv') else 'utf-8')
        temp=dest/(name+'.tmp');temp.write_text(text,encoding='utf-8-sig' if name.endswith('.csv') else 'utf-8');temp.replace(dest/name)
    S.write_json(dest/'SUMMARY_STATUS.json',dict(version=S.VERSION,completed=len(results),expected=288,
        complete=full,main_rows=len(main),ablation_rows=len(abl),ablation_published=full,hyperparameters=distribution,when=time.time()))
    return len(results)

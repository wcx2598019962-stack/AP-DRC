"""Publish accuracy, paired comparisons and safety tables from verified task artifacts."""
from __future__ import annotations

from collections import defaultdict
import csv
import io
from pathlib import Path

import numpy as np

from v6matrix import protocol as historical
from .benchmark_runner import (COMPARATORS, METHODS, RUNTIME_FIELDS, atomic_write, completed, task_directory,
                               tasks, timestamp, write_json)


ACCURACY = ("mse", "mae", "wape")
SAFETY = ("NTR_vs_Base", "Worst_Win_Deg_vs_Base_p95", "Worst_Win_Deg_vs_Base_max",
          "Worst_Win_Deg_vs_Offline_p95", "Worst_Win_Deg_vs_Offline_max")
EFFICIENCY = ("frozen_forward_ms/origin", "ms/origin", "peak_rss_mb", "peak_process_rss_mb")
INDEX = ("dataset", "backbone", "horizon", "seed", "method")
PROVENANCE = ("weights_sha256", "resolved_revision", "data_sha256", "batch_policy",
              "historical_comparator_causal", "historical_cache_byte_match", "inference_layout",
              "channels", "channel_batch", "origin_batch", "electricity_probe_sha256")


def _mean(rows, key):
    values = [row[key] for row in rows if row.get(key) is not None]
    return float(np.mean(values)) if values else None


def _aggregate(rows, keys, fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    return [dict(zip(keys, identity), **{field: _mean(group, field) for field in fields},
                 n_tasks=len(group), n_horizons=len({row.get("horizon") for row in group}))
            for identity, group in groups.items()]


def _write_csv(path, rows, fields):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    atomic_write(path, lambda stream: stream.write(buffer.getvalue().encode("utf-8-sig")))


def _markdown_table(headers, rows, metrics=frozenset()):
    def cell(value, key):
        if value is None:
            return "—"
        if isinstance(value, float):
            return f"{value:.5f}" if key in metrics else f"{value:.4f}"
        return str(value).replace("|", "\\|")

    yield "| " + " | ".join(headers.values()) + " |"
    yield "| " + " | ".join("---" for _ in headers) + " |"
    for row in rows:
        yield "| " + " | ".join(cell(row.get(key), key) for key in headers) + " |"


def _pair_rows(row, methods, per_origin, i):
    for comparator in COMPARATORS:
        if row["method"] == comparator:
            continue
        reference = methods[comparator]
        j = METHODS.index(comparator)
        loss = per_origin["mse"]
        dm = methods[row["method"]]["dm"][comparator]
        p = dm["p_value"]
        valid = p is not None and dm["status"] == "ok"
        significant = p is not None and p < .05
        wins = {name: int(row[name] < reference[name]) for name in ACCURACY}
        yield dict(
            **{key: row[key] for key in INDEX}, reference=comparator,
            **{f"task_{name}_win": winner for name, winner in wins.items()},
            **{f"{name}_improvement_pct": 100 * (reference[name] - row[name]) / max(reference[name], 1e-8)
               for name in ACCURACY},
            n_origins=len(loss), n_origin_mse_wins=int(np.count_nonzero(loss[:, i] < loss[:, j])),
            dm_statistic=dm["statistic"], dm_p_value=p, dm_lag=dm["lag"], dm_effective_lag=dm["effective_lag"],
            dm_status=dm["status"], dm_valid=int(valid), dm_significant=int(significant),
            dm_significant_mse_win=int(valid and significant and dm["statistic"] < 0),
        )


def _pair_summary(rows, separate_horizon=False):
    keys = ("dataset", "backbone") + (("horizon",) if separate_horizon else ()) + ("method", "reference")
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    for identity, group in groups.items():
        origins = sum(row["n_origins"] for row in group)
        valid = sum(row["dm_valid"] for row in group)
        passed = sum(row["dm_significant"] for row in group)
        regular_passed = sum(row["dm_significant"] * row["dm_valid"] for row in group)
        yield dict(
            zip(keys, identity), n_tasks=len(group), n_origins=origins,
            **{f"task_{name}_win_rate": _mean(group, f"task_{name}_win") for name in ACCURACY},
            **{f"mean_{name}_improvement_pct": _mean(group, f"{name}_improvement_pct") for name in ACCURACY},
            origin_mse_win_rate=sum(row["n_origin_mse_wins"] for row in group) / origins,
            dm_n_valid=valid, dm_n_significant=passed, dm_significant_rate=passed / len(group),
            dm_regular_significant_rate=regular_passed / valid if valid else None,
            dm_n_significant_mse_win=sum(row["dm_significant_mse_win"] for row in group),
        )


def _collect(args, fingerprint):
    raw, pairs, splits, issues = [], [], {}, []
    finished = 0
    for task in tasks(args):
        out = task_directory(args, task)
        try:
            if not completed(out, fingerprint):
                if (out / "COMPLETED.json").exists():
                    raise ValueError(f"Different benchmark fingerprint at {out}")
                continue
        except (OSError, KeyError, ValueError) as error:
            issues.append(dict(task=task["task_id"], error=str(error)))
            continue
        result = historical.read_json(out / "RESULT.json")
        if result["task"] != task:
            raise ValueError(f"Task identity mismatch at {out}")
        p = result["protocol"]
        split = {key: p[key] for key in ("fit", "calibration", "policy", "test", "rows", "seq_len", "stride")}
        if splits.setdefault(task["dataset"], split) != split:
            raise ValueError(f"Different split definitions for {task['dataset']}")
        methods = result["methods"]
        forecast = result["forecast"]
        model = forecast.get("model", {})
        electricity = forecast.get("electricity_decision") or {}
        provenance = dict(
            weights_sha256=forecast.get("backbone_sha256", model.get("weights_sha256")),
            resolved_revision=model.get("resolved_revision"),
            data_sha256=forecast.get("normalized_series_sha256", forecast.get("dataset", {}).get("csv_sha256")),
            batch_policy=forecast.get("batch_policy"), historical_comparator_causal=forecast.get("historical_comparator_causal"),
            historical_cache_byte_match=forecast.get("historical_cache_byte_match"),
            inference_layout=(electricity.get("mode") or ("joint" if forecast.get("joint_inference") else None)),
            channels=p["channels"], channel_batch=forecast.get("channel_batch"), origin_batch=forecast.get("origin_batch"),
            electricity_probe_sha256=electricity.get("probe_sha256"),
        )
        with np.load(out / "per_origin.npz", allow_pickle=False) as saved:
            per_origin = {"mse": saved["mse"]}
            for i, method in enumerate(METHODS):
                values = methods[method]
                row = {key: task[key] for key in INDEX if key != "method"}
                row.update(method=method, **{key: values[key] for key in ACCURACY})
                row.update({name: values.get(name) for name in ("NTR_vs_Base", "ms/origin", "peak_rss_mb")})
                for benchmark in ("Base", "Offline"):
                    key = f"Worst_Win_Deg_vs_{benchmark}"
                    for quantile in ("p95", "max"):
                        row[f"{key}_{quantile}"] = values[key][quantile]
                row.update(n_test_origins=len(per_origin["mse"]), **result["runtime"], **provenance)
                raw.append(row)
                pairs.extend(_pair_rows(row, methods, per_origin, i))
        finished += 1
    return raw, pairs, splits, issues, finished


def _electricity_probe_summary(root, fingerprint):
    path = root / "TrackB" / "ELECTRICITY_PROBES.json"
    if not path.exists():
        return []
    rows = []
    for record in historical.read_json(path)["records"]:
        if record["fingerprint"] != fingerprint:
            raise ValueError(f"Electricity probe summary has a different benchmark fingerprint at {path}")
        decision = record["decision"]
        native = decision["native"]
        selected = decision["fallback"][-1] if decision["fallback"] else native
        seconds = record["estimated_serial_forward_seconds"]
        rows.append(dict(
            backbone=record["task"]["backbone"], horizon=record["task"]["horizon"],
            native_status=native["status"], native_seconds=native["elapsed_seconds"],
            native_cuda_peak_mib=(native["cuda_peak_allocated_bytes"] / 2**20
                                  if native["cuda_peak_allocated_bytes"] is not None else None),
            selected_mode=decision["mode"], channels=321, channel_batch=decision["channel_batch"],
            selected_seconds=selected["elapsed_seconds"] if decision["passed"] else None,
            estimated_serial_forward_hours=seconds / 3600 if seconds is not None else None,
            forecast_origins=record["forecast_origins"], max_seconds=record["max_seconds"],
        ))
    return rows


def publish(args, fingerprint):
    root = Path(args.output_root)
    prefix = ("TrackA_5数据集_传统骨干完整报告" if args.track == "A"
              else "TrackB_6数据集_TSFM主战场报告")
    raw, pairs, splits, issues, finished = _collect(args, fingerprint)
    expected = len(tasks(args))
    complete = finished == expected and not issues
    breakdown_index = ("dataset", "backbone", "horizon", "method")
    grouping = ("dataset", "backbone", "method")
    summary = _aggregate(raw, grouping, ACCURACY + SAFETY + EFFICIENCY)
    breakdown = _aggregate(raw, breakdown_index, ACCURACY + SAFETY + EFFICIENCY)
    for row in summary:
        # The complete matrix has the same seed count at each horizon. In partial
        # matrices, give every represented horizon the same weight explicitly.
        subset = [item for item in breakdown if all(item[key] == row[key] for key in grouping)]
        row.update({field: _mean(subset, field) for field in ACCURACY})
    pair_summary = list(_pair_summary(pairs))
    pair_by_horizon = list(_pair_summary(pairs, separate_horizon=True))

    pair_fields = ("n_tasks", "n_origins", "task_mse_win_rate", "task_mae_win_rate", "task_wape_win_rate",
                   "mean_mse_improvement_pct", "mean_mae_improvement_pct", "mean_wape_improvement_pct",
                   "origin_mse_win_rate", "dm_n_valid", "dm_n_significant", "dm_significant_rate",
                   "dm_regular_significant_rate", "dm_n_significant_mse_win")
    _write_csv(root / f"{prefix}_逐任务.csv", raw, INDEX + ACCURACY + SAFETY + (
        "ms/origin", "peak_rss_mb", "n_test_origins") + RUNTIME_FIELDS + PROVENANCE)
    metrics = ACCURACY + SAFETY + EFFICIENCY + ("n_tasks", "n_horizons")
    _write_csv(root / f"{prefix}_四步长均值.csv", summary, grouping + metrics)
    _write_csv(root / f"{prefix}_按步长.csv", breakdown, breakdown_index + metrics)
    _write_csv(root / f"{prefix}_配对胜率与DM.csv", pair_summary, grouping + ("reference",) + pair_fields)
    _write_csv(root / f"{prefix}_按步长配对胜率与DM.csv", pair_by_horizon,
               breakdown_index + ("reference",) + pair_fields)
    _write_csv(root / f"{prefix}_逐任务配对与DM.csv", pairs, INDEX + (
        "reference", "task_mse_win", "task_mae_win", "task_wape_win", "mse_improvement_pct",
        "mae_improvement_pct", "wape_improvement_pct", "n_origins", "n_origin_mse_wins", "dm_statistic",
        "dm_p_value", "dm_lag", "dm_effective_lag", "dm_status", "dm_valid", "dm_significant",
        "dm_significant_mse_win"))

    lines = [f"# {prefix.replace('_', ' ')}", "",
             f"已校验完成 **{finished}/{expected}** 项。" + ("覆盖完整。" if complete else "当前为部分结果。"),
             f"协议 `{historical.VERSION}`。生成时间 `{timestamp()}`。", "", "## 数据切分", "",
             "索引从 0 开始，区间为左闭右开。归一化统计仅使用 F 段。测试指标使用归一化尺度和所有完整预测窗口，测试起点步长为 1。", ""]
    lines.extend(_markdown_table(
        dict(dataset="数据集", fit="F", calibration="C", policy="P", test="Test", rows="原始行数",
             seq_len="首个预测起点", stride="C/P 起点步长"),
        [dict(dataset=dataset, **split) for dataset, split in splits.items()],
    ))
    if args.track == "A" and any(row["historical_comparator_causal"] is False for row in raw):
        lines += ["", "TimesNet 沿用冻结权重，推理逐起点计算 FFT 周期。历史实现按批合并周期得分，可能把较晚起点的上下文引入较早起点。TimesNet 的八种方法在此次因果回放上重新计算。"]
    if args.track == "B":
        lines += ["", "冻结模型为 TimesFM 3.0 和 Chronos-2。ETT 四数据集和 Weather 使用原生全通道联合预测，历史上下文上限为 512。Electricity 逐模型与步长记录单起点原生 321 通道显存和延迟，分组只用于记录到显存不足或超过已设延迟阈值的配置。"]
        lines += ["", "零样本指本实验期间冻结模型权重，每次预测只读取当前起点之前的观测。本实验未逐数据集审计基础模型预训练语料的重叠。"
                  " [TimesFM 3.0 训练数据说明](https://huggingface.co/google/timesfm-3.0-pytorch#data)"
                  " · [Chronos-2 训练数据说明](https://huggingface.co/amazon/chronos-2#training-data)"]
        lines += ["", "TimesFM 3.0 的公开权重使用非商业许可证。"
                  " [TimesFM 3.0 权重许可证](https://huggingface.co/google/timesfm-3.0-pytorch/blob/43046b85ec22d584a13f8098c2ed39c889e129c2/LICENSE)"]
    lines += ["", "## 跨步长精度", "", "各步长先跨可用种子取均值，再对可用步长等权平均。WAPE 以比例表示。", ""]
    precision_headers = dict(dataset="数据集", backbone="骨干", method="方法", mse="MSE", mae="MAE", wape="WAPE",
                             n_tasks="任务数")
    lines.extend(_markdown_table(dict(precision_headers, n_horizons="步长数"), summary, frozenset(ACCURACY)))
    lines += ["", "## 按步长精度", ""]
    lines.extend(_markdown_table(dict(horizon="H", **precision_headers), breakdown, frozenset(ACCURACY)))
    lines += ["", "## 配对胜率与 DM 检验", "",
              "胜率采用严格小于，数值相等计入分母。改善率为参考值减方法值后除以参考值。DM 使用逐起点 MSE 差和 Bartlett Newey–West 方差。逐任务 CSV 保留双侧 p 值、滞后阶数和退化状态。显著率阈值为未调整的 0.05，另列有限非零 HAC 方差的常规检验通过率。", ""]
    lines.extend(_markdown_table(dict(dataset="数据集", backbone="骨干", method="方法", reference="参照",
                                     task_mse_win_rate="任务 MSE 胜率", task_mae_win_rate="任务 MAE 胜率",
                                     task_wape_win_rate="任务 WAPE 胜率", origin_mse_win_rate="逐起点 MSE 胜率",
                                     mean_mse_improvement_pct="MSE 改善 %", mean_mae_improvement_pct="MAE 改善 %",
                                     mean_wape_improvement_pct="WAPE 改善 %", dm_significant_rate="DM 显著率",
                                     dm_regular_significant_rate="常规 DM 显著率", dm_n_valid="常规 DM 数",
                                     dm_n_significant_mse_win="显著 MSE 胜出数"), pair_summary))
    lines += ["", "## 安全性", "", "对连续 24 个测试起点组成的非重叠完整窗口计算安全指标，末尾不足 24 个的起点仍计入全局精度。下表为逐任务窗口指标的均值。NTR 与窗口相对恶化率均以比例表示。", ""]
    lines.extend(_markdown_table(dict(dataset="数据集", backbone="骨干", method="方法", NTR_vs_Base="NTR vs Base",
                                     Worst_Win_Deg_vs_Base_p95="P95 vs Base", Worst_Win_Deg_vs_Base_max="Max vs Base",
                                     Worst_Win_Deg_vs_Offline_p95="P95 vs Ridge",
                                     Worst_Win_Deg_vs_Offline_max="Max vs Ridge"), summary))
    if args.track == "B":
        layouts = {(row["backbone"], row["horizon"]): (row["inference_layout"], row["channel_batch"])
                   for row in raw if row["dataset"] == "Electricity"}
        electricity = []
        for row in breakdown:
            if row["dataset"] == "Electricity":
                layout, width = layouts[(row["backbone"], row["horizon"])]
                electricity.append(dict(row, inference_layout=layout, channel_batch=width))
        fields = breakdown_index + EFFICIENCY + ("inference_layout", "channel_batch", "n_tasks")
        _write_csv(root / f"{prefix}_Electricity延迟与内存.csv",
                   [{key: row[key] for key in fields} for row in electricity], fields)
        probe_rows = _electricity_probe_summary(root, fingerprint)
        probe_headers = dict(backbone="骨干", horizon="H", native_status="原生探测状态", native_seconds="原生秒/起点",
                             native_cuda_peak_mib="原生峰值显存 MiB", selected_mode="执行方式", channels="通道总数",
                             channel_batch="组宽", selected_seconds="执行秒/起点", forecast_origins="导出起点数",
                             estimated_serial_forward_hours="预估推理小时", max_seconds="延迟门限秒")
        _write_csv(root / f"{prefix}_Electricity联合推理探测.csv", probe_rows, tuple(probe_headers))
        lines += ["", "## Electricity 原生联合推理探测", "",
                  "使用 F 段内一个起点。预计时间为一次完整 321 通道前向耗时乘以导出起点数。", ""]
        lines.extend(_markdown_table(probe_headers, probe_rows))
        lines += ["", "## Electricity 高维 CPU 校准", "",
                  "冻结推理对所有导出起点计时。CPU 校准对测试起点计时，包含摊销更新。V6.5 的三个变体共享均值回放。评估和任务 RSS 均为进程高水位，包含该进程的缓存映射。", ""]
        lines.extend(_markdown_table(
            {"backbone": "骨干", "horizon": "H", "method": "方法", "inference_layout": "预测方式",
             "channel_batch": "组宽", "frozen_forward_ms/origin": "冻结推理 ms/origin",
             "ms/origin": "CPU 校准 ms/origin",
             "peak_rss_mb": "评估 RSS 峰值 MB", "peak_process_rss_mb": "任务 RSS 峰值 MB"}, electricity))
    if issues:
        lines += ["", "## 校验异常", ""]
        lines.extend(f"- `{issue['task']}` {issue['error']}" for issue in issues)
    lines.append("")
    atomic_write(root / f"{prefix}.md", lambda stream: stream.write("\n".join(lines).encode("utf-8")))
    write_json(root / f"Track{args.track}" / "REPORT_STATUS.json",
               dict(expected=expected, completed=finished, complete=complete, issues=issues, when=timestamp()))
    return complete

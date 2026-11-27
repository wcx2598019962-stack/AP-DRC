# Table 2 · Track B 统计审计

正式输入 Track B结果/tasks/，由同目录下载清单及任务完成标记核验。诊断目录内的 TimesFM 3.0 Electricity H=336 原生 321 通道运行属于附录诊断。

ETTh2 H=96 的两项正式归档附带 smoke 核查记录，任务身份、完成标记、下载清单及完整测试起点均按正式结果核验。

- 实际发现的数据集为 ETTh1, ETTh2, ETTm1, ETTm2, Electricity, Weather。
- 实际发现的骨干为 Chronos-2, TimesFM 3.0。
- 实际发现的预测步长为 96, 192, 336, 720。
- 正式任务通过核验 **48/48**，逐方法精度有效 **384/384**。独立 CPU 延迟有效 **0/64**。
- 检查范围包括完成指纹、两级 SHA-256、冻结模型版本与权重、F/C/P/Test 边界和窗口数、统一的 F 段归一化、两骨干同 H 的逐起点目标摘要、合法连续测试起点、每起点 H×V 项数，以及原始 MSE/MAE 的 NaN、Inf、负值与归档均值一致性。
- Weather 源数据时间戳审计记录一处重复间隔和一处缺口。两个骨干保留原始行顺序，按原始行号配对，DM 的滞后也按连续测试起点行号计。
- Electricity 确认协议为 321 个变量。TimesFM 3.0 的四个步长由官方评测器按 32 列分组覆盖所有变量，Chronos-2 使用原生 321 通道联合预测。归档记录的预测缓存精度与分组如下。

| 骨干 | 数据 | 缓存精度 | 通道组数 | 任务数 |
| --- | --- | --- | --- | --- |
| Chronos-2 | 其他五集 | float16 | 1 | 20 |
| Chronos-2 | Electricity | float16 | 1 | 4 |
| TimesFM 3.0 | 其他五集 | float16 | 1 | 20 |
| TimesFM 3.0 | Electricity | float32 | 11 | 4 |

| 数据集 | 变量数 | F | C | P | Test | 各 H 测试起点数 |
| --- | --- | --- | --- | --- | --- | --- |
| ETTh1 | 7 | [0, 8640) | [8640, 10080) | [10080, 11520) | [11520, 14400) | 2785 / 2689 / 2545 / 2161 |
| ETTh2 | 7 | [0, 8640) | [8640, 10080) | [10080, 11520) | [11520, 14400) | 2785 / 2689 / 2545 / 2161 |
| ETTm1 | 7 | [0, 34560) | [34560, 40320) | [40320, 46080) | [46080, 57600) | 11425 / 11329 / 11185 / 10801 |
| ETTm2 | 7 | [0, 34560) | [34560, 40320) | [40320, 46080) | [46080, 57600) | 11425 / 11329 / 11185 / 10801 |
| Weather | 21 | [0, 36887) | [36887, 39522) | [39522, 42157) | [42157, 52696) | 10444 / 10348 / 10204 / 9820 |
| Electricity | 321 | [0, 18412) | [18412, 19728) | [19728, 21044) | [21044, 26304) | 5165 / 5069 / 4925 / 4541 |

主表方法与归档字段的映射如下。

| 归档字段 | 主表 |
| --- | --- |
| Base | Base |
| Offline Ridge | Offline Ridge |
| Damped EMA | EMA |
| V6.5 Raw | Online Ridge Raw |
| RLS-FF | RLS-FF |
| V6.5 Delta-Fixed | V6.5 Delta-Fixed |
| Shared V6 | Shared V6 |
| Shared V6.5 (delta) | Shared V6.5 (Ours) |

## 指标口径

- 对归一化尺度下全部完整测试起点的 MSE、MAE 取均值，再对四个合法 H 等权平均。Avg. 对六个数据集等权平均。相对 MSE 改善以每个配对的 Base MSE 为分母，再对 24 个配置等权平均。审计表给出相对改善之和、分母及结果。
- 胜率对 Base 与 Offline Ridge 严格比较 MSE。严格 NTR 统计 Method MSE > Base MSE，0.5% 容差 NTR 统计 Method MSE > 1.005 × Base MSE。容差表示误差变差幅度。平局计入分母。主表需要预期覆盖完整，审计表注明实际分母。
- DM 的 d_t 为参考方法逐起点 MSE 减去候选方法逐起点 MSE。Newey-West 方差用 Bartlett 权重 1 − j/H，滞后从 1 到 H−1，自协方差统一除以起点数 n。HLN 系数为 sqrt((n−H)(n−H+1))/n，双侧 p-value 使用 n−1 自由度的 Student t 分布。只有均值差为正且 p<0.05 才计显著胜。
- 完全相同损失序列以约定 p=1 计入配置分母，单独标记 identical。非零常数损失差或方差不可估时标记原因并留空。数据集 MSE 旁的星号报告该数据集至少一个改善步长达到原始双侧阈值，逐 H p-value 未做多重比较调整。Avg. 无跨数据集联合检验。
- 旧归档 DM 和 NTR 字段仅用于溯源。Table 2 统计全部基于原始逐起点损失重算。方法比较按原始精度，排版在五位小数处四舍五入，最优和次优并列使用同一格式。
- Electricity 原归档的 CPU 回放均值包含因果更新，三个 V6.5 变体共用一次在线模型计时。独立校准推理、样本标准差和 P95 需要匹配正式任务和所有测试起点的实测纯 CPU 耗时。
- DM 公式来源见 [Harvey、Leybourne 与 Newbold (1997)](https://doi.org/10.1016/S0169-2070(96)00719-4) 与 [forecast 的 Bartlett 估计文档](https://pkg.robjhyndman.com/forecast/reference/dm.test.html)。

## 分子与分母

| 骨干 | 方法 | 相对 MSE 改善和 / N | WinRate vs. Base | WinRate vs. Offline | NTR | NTR > 0.5% | 平局 vs. Base | DM p<0.05 胜 | DM p<0.01 胜 | 有效检验数 | 损失序列完全相同数 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TimesFM 3.0 | Base | +0.000000 / 24 = +0.0000% | 0.0% (0/24) | 16.7% (4/24) | 0.0% (0/24) | 0.0% (0/24) | 24/24 | 0/24 | 0/24 | 0 | 24 |
| TimesFM 3.0 | Offline Ridge | +100.064119 / 24 = +4.1693% | 83.3% (20/24) | 0.0% (0/24) | 16.7% (4/24) | 8.3% (2/24) | 0/24 | 16/24 | 14/24 | 24 | 0 |
| TimesFM 3.0 | EMA | -25.052075 / 24 = -1.0438% | 8.3% (2/24) | 4.2% (1/24) | 33.3% (8/24) | 29.2% (7/24) | 14/24 | 0/24 | 0/24 | 10 | 14 |
| TimesFM 3.0 | Online Ridge Raw | +10.757260 / 24 = +0.4482% | 54.2% (13/24) | 29.2% (7/24) | 45.8% (11/24) | 45.8% (11/24) | 0/24 | 9/24 | 7/24 | 24 | 0 |
| TimesFM 3.0 | RLS-FF | -374.741312 / 24 = -15.6142% | 37.5% (9/24) | 20.8% (5/24) | 62.5% (15/24) | 62.5% (15/24) | 0/24 | 4/24 | 3/24 | 24 | 0 |
| TimesFM 3.0 | V6.5 Delta-Fixed | +116.088372 / 24 = +4.8370% | 83.3% (20/24) | 75.0% (18/24) | 16.7% (4/24) | 8.3% (2/24) | 0/24 | 15/24 | 14/24 | 24 | 0 |
| TimesFM 3.0 | Shared V6 | +26.944330 / 24 = +1.1227% | 50.0% (12/24) | 4.2% (1/24) | 50.0% (12/24) | 25.0% (6/24) | 0/24 | 4/24 | 4/24 | 24 | 0 |
| TimesFM 3.0 | Shared V6.5 (Ours) | +117.872721 / 24 = +4.9114% | 83.3% (20/24) | 66.7% (16/24) | 16.7% (4/24) | 8.3% (2/24) | 0/24 | 15/24 | 11/24 | 24 | 0 |
| Chronos-2 | Base | +0.000000 / 24 = +0.0000% | 0.0% (0/24) | 12.5% (3/24) | 0.0% (0/24) | 0.0% (0/24) | 24/24 | 0/24 | 0/24 | 0 | 24 |
| Chronos-2 | Offline Ridge | +84.227926 / 24 = +3.5095% | 87.5% (21/24) | 0.0% (0/24) | 12.5% (3/24) | 8.3% (2/24) | 0/24 | 14/24 | 14/24 | 24 | 0 |
| Chronos-2 | EMA | -17.415959 / 24 = -0.7257% | 0.0% (0/24) | 8.3% (2/24) | 25.0% (6/24) | 25.0% (6/24) | 18/24 | 0/24 | 0/24 | 6 | 18 |
| Chronos-2 | Online Ridge Raw | +12.451413 / 24 = +0.5188% | 58.3% (14/24) | 20.8% (5/24) | 41.7% (10/24) | 37.5% (9/24) | 0/24 | 9/24 | 7/24 | 24 | 0 |
| Chronos-2 | RLS-FF | -396.779700 / 24 = -16.5325% | 33.3% (8/24) | 8.3% (2/24) | 66.7% (16/24) | 66.7% (16/24) | 0/24 | 4/24 | 2/24 | 24 | 0 |
| Chronos-2 | V6.5 Delta-Fixed | +112.064178 / 24 = +4.6693% | 95.8% (23/24) | 83.3% (20/24) | 4.2% (1/24) | 4.2% (1/24) | 0/24 | 21/24 | 18/24 | 24 | 0 |
| Chronos-2 | Shared V6 | +10.420801 / 24 = +0.4342% | 62.5% (15/24) | 8.3% (2/24) | 37.5% (9/24) | 25.0% (6/24) | 0/24 | 7/24 | 6/24 | 24 | 0 |
| Chronos-2 | Shared V6.5 (Ours) | +113.403122 / 24 = +4.7251% | 91.7% (22/24) | 75.0% (18/24) | 8.3% (2/24) | 4.2% (1/24) | 0/24 | 18/24 | 17/24 | 24 | 0 |

## 双赛道决策诊断

| 骨干 | Ours 相对 Base 平均 MSE 降幅 | 平均 MAE 降幅 | WinRate vs. Base | 显著胜出 | 去掉 Weather 后 MSE 降幅 |
| --- | --- | --- | --- | --- | --- |
| TimesFM 3.0 | +117.872721 / 24 = +4.9114% | -30.339774 / 24 = -1.2642% | 83.3% (20/24) | 15/24 | +2.1118% |
| Chronos-2 | +113.403122 / 24 = +4.7251% | -38.525815 / 24 = -1.6052% | 91.7% (22/24) | 18/24 | +3.3986% |

两个骨干的平均相对 MSE 降幅介于 **4.7251% 至 4.9114%**。
两个骨干均低于本次设定的 Research Track 5% 下限。
两个骨干的均值均落在 1% 至 3% 区间之外，按实际数值判断。
上述百分比是本次投稿诊断线。Track C 的效果需要其独立实验数据。

## 诚实边界对比

以下逐配置比较 Shared V6.5 与 V6.5 Delta-Fixed。正值代表 Shared V6.5 改善。最小值和最大值反映不同步长间的差异。此处的公共基准分组用于与 Track C 的工业流对照，归档未提供六个数据集的统计平稳性检验。

两骨干的增量 MSE 降幅为 TimesFM 3.0 +0.0794%、Chronos-2 +0.0549%。

| 骨干 | 数据集 | 有效配对 | 平均相对 MSE 降幅 | 平均绝对 MSE 降幅 | 相对降幅中位数 | 相对降幅最小 / 最大 | 胜率 | 平局 | DM p<0.05 胜 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TimesFM 3.0 | ETTh1 | 4/4 | +0.1932% | +0.000949 | -0.1854% | -0.2242% / +1.3679% | 25.0% (1/4) | 0/4 | 0/4 |
| TimesFM 3.0 | ETTh2 | 4/4 | +0.0275% | +0.000142 | +0.0185% | -0.0945% / +0.1677% | 75.0% (3/4) | 0/4 | 0/4 |
| TimesFM 3.0 | ETTm1 | 4/4 | +0.0144% | +0.000027 | -0.0166% | -0.0546% / +0.1456% | 25.0% (1/4) | 0/4 | 0/4 |
| TimesFM 3.0 | ETTm2 | 4/4 | -0.2926% | -0.000990 | -0.3003% | -0.5826% / +0.0128% | 25.0% (1/4) | 0/4 | 0/4 |
| TimesFM 3.0 | Weather | 4/4 | +0.4988% | +0.001021 | +0.4953% | +0.2327% / +0.7719% | 100.0% (4/4) | 0/4 | 2/4 |
| TimesFM 3.0 | Electricity | 4/4 | +0.0350% | +0.000117 | -0.1120% | -0.1415% / +0.5054% | 25.0% (1/4) | 0/4 | 0/4 |
| TimesFM 3.0 | 全部 | 24/24 | +0.0794% | +0.000211 | -0.0166% | -0.5826% / +1.3679% | 45.8% (11/24) | 0/24 | 2/24 |
| Chronos-2 | ETTh1 | 4/4 | +0.4396% | +0.002079 | +0.0170% | -0.1765% / +1.9008% | 50.0% (2/4) | 0/4 | 0/4 |
| Chronos-2 | ETTh2 | 4/4 | -0.4329% | -0.001412 | -0.5705% | -1.0217% / +0.4311% | 25.0% (1/4) | 0/4 | 0/4 |
| Chronos-2 | ETTm1 | 4/4 | +0.0455% | +0.000213 | -0.0004% | -0.0193% / +0.2022% | 50.0% (2/4) | 0/4 | 0/4 |
| Chronos-2 | ETTm2 | 4/4 | +0.0051% | +0.000063 | -0.0059% | -0.2552% / +0.2875% | 50.0% (2/4) | 0/4 | 0/4 |
| Chronos-2 | Weather | 4/4 | +0.1759% | +0.000315 | +0.1951% | -0.0117% / +0.3253% | 75.0% (3/4) | 0/4 | 1/4 |
| Chronos-2 | Electricity | 4/4 | +0.0961% | +0.000213 | -0.0117% | -0.1537% / +0.5615% | 25.0% (1/4) | 0/4 | 0/4 |
| Chronos-2 | 全部 | 24/24 | +0.0549% | +0.000245 | -0.0088% | -1.0217% / +1.9008% | 45.8% (11/24) | 0/24 | 1/24 |

## 缺失与异常清单

### 精度、切分与 DM

无缺失或异常。

### Electricity CPU 计时

| 配置 | 原因 |
| --- | --- |
| Electricity__timesfm__H96 / Base / CPU | 缺少独立校准推理的逐起点 CPU 样本 |
| Electricity__timesfm__H192 / Base / CPU | 缺少独立校准推理的逐起点 CPU 样本 |
| Electricity__timesfm__H336 / Base / CPU | 缺少独立校准推理的逐起点 CPU 样本 |
| Electricity__timesfm__H720 / Base / CPU | 缺少独立校准推理的逐起点 CPU 样本 |
| Electricity__timesfm__H96 / Offline Ridge / CPU | 缺少独立校准推理的逐起点 CPU 样本 |
| Electricity__timesfm__H192 / Offline Ridge / CPU | 缺少独立校准推理的逐起点 CPU 样本 |
| Electricity__timesfm__H336 / Offline Ridge / CPU | 缺少独立校准推理的逐起点 CPU 样本 |
| Electricity__timesfm__H720 / Offline Ridge / CPU | 缺少独立校准推理的逐起点 CPU 样本 |
| Electricity__timesfm__H96 / EMA / CPU | 缺少独立校准推理的逐起点 CPU 样本 |
| Electricity__timesfm__H192 / EMA / CPU | 缺少独立校准推理的逐起点 CPU 样本 |
| Electricity__timesfm__H336 / EMA / CPU | 缺少独立校准推理的逐起点 CPU 样本 |
| Electricity__timesfm__H720 / EMA / CPU | 缺少独立校准推理的逐起点 CPU 样本 |
| Electricity__timesfm__H96 / Online Ridge Raw / CPU | 缺少独立校准推理的逐起点 CPU 样本 |
| Electricity__timesfm__H192 / Online Ridge Raw / CPU | 缺少独立校准推理的逐起点 CPU 样本 |
| Electricity__timesfm__H336 / Online Ridge Raw / CPU | 缺少独立校准推理的逐起点 CPU 样本 |
| Electricity__timesfm__H720 / Online Ridge Raw / CPU | 缺少独立校准推理的逐起点 CPU 样本 |
| Electricity__timesfm__H96 / RLS-FF / CPU | 缺少独立校准推理的逐起点 CPU 样本 |
| Electricity__timesfm__H192 / RLS-FF / CPU | 缺少独立校准推理的逐起点 CPU 样本 |
| Electricity__timesfm__H336 / RLS-FF / CPU | 缺少独立校准推理的逐起点 CPU 样本 |
| Electricity__timesfm__H720 / RLS-FF / CPU | 缺少独立校准推理的逐起点 CPU 样本 |
| Electricity__timesfm__H96 / V6.5 Delta-Fixed / CPU | 缺少独立校准推理的逐起点 CPU 样本 |
| Electricity__timesfm__H192 / V6.5 Delta-Fixed / CPU | 缺少独立校准推理的逐起点 CPU 样本 |
| Electricity__timesfm__H336 / V6.5 Delta-Fixed / CPU | 缺少独立校准推理的逐起点 CPU 样本 |
| Electricity__timesfm__H720 / V6.5 Delta-Fixed / CPU | 缺少独立校准推理的逐起点 CPU 样本 |
| Electricity__timesfm__H96 / Shared V6 / CPU | 缺少独立校准推理的逐起点 CPU 样本 |
| Electricity__timesfm__H192 / Shared V6 / CPU | 缺少独立校准推理的逐起点 CPU 样本 |
| Electricity__timesfm__H336 / Shared V6 / CPU | 缺少独立校准推理的逐起点 CPU 样本 |
| Electricity__timesfm__H720 / Shared V6 / CPU | 缺少独立校准推理的逐起点 CPU 样本 |
| Electricity__timesfm__H96 / Shared V6.5 (Ours) / CPU | 缺少独立校准推理的逐起点 CPU 样本 |
| Electricity__timesfm__H192 / Shared V6.5 (Ours) / CPU | 缺少独立校准推理的逐起点 CPU 样本 |
| Electricity__timesfm__H336 / Shared V6.5 (Ours) / CPU | 缺少独立校准推理的逐起点 CPU 样本 |
| Electricity__timesfm__H720 / Shared V6.5 (Ours) / CPU | 缺少独立校准推理的逐起点 CPU 样本 |
| Electricity__chronos__H96 / Base / CPU | 缺少独立校准推理的逐起点 CPU 样本 |
| Electricity__chronos__H192 / Base / CPU | 缺少独立校准推理的逐起点 CPU 样本 |
| Electricity__chronos__H336 / Base / CPU | 缺少独立校准推理的逐起点 CPU 样本 |
| Electricity__chronos__H720 / Base / CPU | 缺少独立校准推理的逐起点 CPU 样本 |
| Electricity__chronos__H96 / Offline Ridge / CPU | 缺少独立校准推理的逐起点 CPU 样本 |
| Electricity__chronos__H192 / Offline Ridge / CPU | 缺少独立校准推理的逐起点 CPU 样本 |
| Electricity__chronos__H336 / Offline Ridge / CPU | 缺少独立校准推理的逐起点 CPU 样本 |
| Electricity__chronos__H720 / Offline Ridge / CPU | 缺少独立校准推理的逐起点 CPU 样本 |
| Electricity__chronos__H96 / EMA / CPU | 缺少独立校准推理的逐起点 CPU 样本 |
| Electricity__chronos__H192 / EMA / CPU | 缺少独立校准推理的逐起点 CPU 样本 |
| Electricity__chronos__H336 / EMA / CPU | 缺少独立校准推理的逐起点 CPU 样本 |
| Electricity__chronos__H720 / EMA / CPU | 缺少独立校准推理的逐起点 CPU 样本 |
| Electricity__chronos__H96 / Online Ridge Raw / CPU | 缺少独立校准推理的逐起点 CPU 样本 |
| Electricity__chronos__H192 / Online Ridge Raw / CPU | 缺少独立校准推理的逐起点 CPU 样本 |
| Electricity__chronos__H336 / Online Ridge Raw / CPU | 缺少独立校准推理的逐起点 CPU 样本 |
| Electricity__chronos__H720 / Online Ridge Raw / CPU | 缺少独立校准推理的逐起点 CPU 样本 |
| Electricity__chronos__H96 / RLS-FF / CPU | 缺少独立校准推理的逐起点 CPU 样本 |
| Electricity__chronos__H192 / RLS-FF / CPU | 缺少独立校准推理的逐起点 CPU 样本 |
| Electricity__chronos__H336 / RLS-FF / CPU | 缺少独立校准推理的逐起点 CPU 样本 |
| Electricity__chronos__H720 / RLS-FF / CPU | 缺少独立校准推理的逐起点 CPU 样本 |
| Electricity__chronos__H96 / V6.5 Delta-Fixed / CPU | 缺少独立校准推理的逐起点 CPU 样本 |
| Electricity__chronos__H192 / V6.5 Delta-Fixed / CPU | 缺少独立校准推理的逐起点 CPU 样本 |
| Electricity__chronos__H336 / V6.5 Delta-Fixed / CPU | 缺少独立校准推理的逐起点 CPU 样本 |
| Electricity__chronos__H720 / V6.5 Delta-Fixed / CPU | 缺少独立校准推理的逐起点 CPU 样本 |
| Electricity__chronos__H96 / Shared V6 / CPU | 缺少独立校准推理的逐起点 CPU 样本 |
| Electricity__chronos__H192 / Shared V6 / CPU | 缺少独立校准推理的逐起点 CPU 样本 |
| Electricity__chronos__H336 / Shared V6 / CPU | 缺少独立校准推理的逐起点 CPU 样本 |
| Electricity__chronos__H720 / Shared V6 / CPU | 缺少独立校准推理的逐起点 CPU 样本 |
| Electricity__chronos__H96 / Shared V6.5 (Ours) / CPU | 缺少独立校准推理的逐起点 CPU 样本 |
| Electricity__chronos__H192 / Shared V6.5 (Ours) / CPU | 缺少独立校准推理的逐起点 CPU 样本 |
| Electricity__chronos__H336 / Shared V6.5 (Ours) / CPU | 缺少独立校准推理的逐起点 CPU 样本 |
| Electricity__chronos__H720 / Shared V6.5 (Ours) / CPU | 缺少独立校准推理的逐起点 CPU 样本 |

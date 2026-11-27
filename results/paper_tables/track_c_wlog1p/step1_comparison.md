# Track C P0-1b Step 1

四组任务属于探索性对照。后续若根据这四组结果锁定方案，同一批任务在 Step 2 中属于复测，需与新覆盖任务分开解释。

p 在全局候选中共享。F 选离线岭惩罚、归一化权重并估计参考尺度。C 选 α/τ/γ。P 选 κ/B 与 Delta-Fixed λ。两种物理业务目标按 raw 评分，WAPE 与成本按共同真实总量归一可直接比较分子。log 的 C/P 目标沿用原无权 MSE。

P 物理候选包含显式零增量。κ 为 null 表示零增量，τ=0 时回到 log 骨干。各任务保留 raw 和 clip_min_0 两套指标。择优计数以官方六位小数 WAPE 严格小于判定。

C 与 Test 边界对未来真值增加 10⁶ 件，保护预测与因果权重逐位相等，最大差值为 0。最大 R/B 为 0.99700452，风险恒等式最大误差为 5.55e-16。四组 V0 和原无权 Delta-Fixed 均与旧轨迹逐位相等。

## 跨任务比较

| 变体 | 口径 | WAPE 同胜 Base 与原 Offline | WAPE 再胜同权 Offline | Cost 同胜 Base 与原 Offline | 等任务均值 WAPE % | 等任务均值 Cost % |
| --- | --- | --- | --- | --- | --- | --- |
| V0 p=0 C=log P=log | raw | 0/4 | 0/4 | 1/4 | 33.2317 | 45.5482 |
| V0 p=0 C=log P=log | clip_min_0 | 0/4 | 0/4 | 1/4 | 33.2317 | 45.5482 |
| V1 p=0 C=log P=wape | raw | 0/4 | 0/4 | 0/4 | 33.7434 | 46.1869 |
| V1 p=0 C=log P=wape | clip_min_0 | 0/4 | 0/4 | 0/4 | 33.7434 | 46.1869 |
| V1 p=0 C=log P=cost | raw | 0/4 | 0/4 | 0/4 | 33.3982 | 45.7650 |
| V1 p=0 C=log P=cost | clip_min_0 | 0/4 | 0/4 | 0/4 | 33.3982 | 45.7650 |
| V1 p=0 C=wape P=log | raw | 0/4 | 0/4 | 1/4 | 32.7088 | 44.9329 |
| V1 p=0 C=wape P=log | clip_min_0 | 0/4 | 0/4 | 1/4 | 32.7088 | 44.9329 |
| V1 p=0 C=wape P=wape | raw | 0/4 | 0/4 | 0/4 | 33.1702 | 45.5106 |
| V1 p=0 C=wape P=wape | clip_min_0 | 0/4 | 0/4 | 0/4 | 33.1702 | 45.5106 |
| V1 p=0 C=wape P=cost | raw | 1/4 | 1/4 | 1/4 | 32.8489 | 45.0172 |
| V1 p=0 C=wape P=cost | clip_min_0 | 1/4 | 1/4 | 1/4 | 32.8489 | 45.0172 |
| V1 p=0 C=cost P=log | raw | 0/4 | 0/4 | 2/4 | 32.7528 | 44.6851 |
| V1 p=0 C=cost P=log | clip_min_0 | 0/4 | 0/4 | 2/4 | 32.7528 | 44.6851 |
| V1 p=0 C=cost P=wape | raw | 1/4 | 1/4 | 1/4 | 33.1673 | 45.3917 |
| V1 p=0 C=cost P=wape | clip_min_0 | 0/4 | 0/4 | 0/4 | 33.1673 | 45.3917 |
| V1 p=0 C=cost P=cost | raw | 0/4 | 0/4 | 1/4 | 32.8663 | 44.8715 |
| V1 p=0 C=cost P=cost | clip_min_0 | 0/4 | 0/4 | 1/4 | 32.8662 | 44.8715 |
| V2 p=0.5 C=log P=log | raw | 0/4 | 0/4 | 2/4 | 32.6112 | 44.7626 |
| V2 p=0.5 C=log P=log | clip_min_0 | 0/4 | 0/4 | 1/4 | 32.6112 | 44.7626 |
| V3 p=0.5 C=log P=wape | raw | 0/4 | 0/4 | 1/4 | 33.2107 | 45.4289 |
| V3 p=0.5 C=log P=wape | clip_min_0 | 0/4 | 0/4 | 1/4 | 33.2107 | 45.4289 |
| V3 p=0.5 C=log P=cost | raw | 0/4 | 0/4 | 1/4 | 32.8204 | 44.9795 |
| V3 p=0.5 C=log P=cost | clip_min_0 | 0/4 | 0/4 | 1/4 | 32.8203 | 44.9795 |
| V3 p=0.5 C=wape P=log | raw | 1/4 | 1/4 | 2/4 | 32.4870 | 44.6759 |
| V3 p=0.5 C=wape P=log | clip_min_0 | 0/4 | 0/4 | 2/4 | 32.4870 | 44.6759 |
| V3 p=0.5 C=wape P=wape | raw | 0/4 | 0/4 | 1/4 | 32.9709 | 45.2724 |
| V3 p=0.5 C=wape P=wape | clip_min_0 | 0/4 | 0/4 | 1/4 | 32.9708 | 45.2724 |
| V3 p=0.5 C=wape P=cost | raw | 1/4 | 1/4 | 1/4 | 32.6516 | 44.8971 |
| V3 p=0.5 C=wape P=cost | clip_min_0 | 0/4 | 0/4 | 1/4 | 32.6515 | 44.8971 |
| V3 p=0.5 C=cost P=log | raw | 1/4 | 1/4 | 2/4 | 32.5679 | 44.7208 |
| V3 p=0.5 C=cost P=log | clip_min_0 | 0/4 | 0/4 | 2/4 | 32.5678 | 44.7208 |
| V3 p=0.5 C=cost P=wape | raw | 0/4 | 0/4 | 1/4 | 33.1384 | 45.4035 |
| V3 p=0.5 C=cost P=wape | clip_min_0 | 0/4 | 0/4 | 1/4 | 33.1383 | 45.4035 |
| V3 p=0.5 C=cost P=cost | raw | 1/4 | 1/4 | 1/4 | 32.7570 | 44.9651 |
| V3 p=0.5 C=cost P=cost | clip_min_0 | 0/4 | 0/4 | 1/4 | 32.7570 | 44.9651 |
| V2 p=1 C=log P=log | raw | 1/4 | 1/4 | 0/4 | 32.5191 | 44.7991 |
| V2 p=1 C=log P=log | clip_min_0 | 1/4 | 1/4 | 0/4 | 32.5191 | 44.7991 |
| V3 p=1 C=log P=wape | raw | 1/4 | 1/4 | 0/4 | 33.0070 | 45.3215 |
| V3 p=1 C=log P=wape | clip_min_0 | 1/4 | 1/4 | 0/4 | 33.0070 | 45.3215 |
| V3 p=1 C=log P=cost | raw | 1/4 | 1/4 | 1/4 | 32.5091 | 44.7722 |
| V3 p=1 C=log P=cost | clip_min_0 | 1/4 | 1/4 | 1/4 | 32.5091 | 44.7722 |
| V3 p=1 C=wape P=log | raw | 1/4 | 1/4 | 1/4 | 32.6278 | 44.9286 |
| V3 p=1 C=wape P=log | clip_min_0 | 0/4 | 0/4 | 1/4 | 32.6278 | 44.9286 |
| V3 p=1 C=wape P=wape | raw | 1/4 | 1/4 | 1/4 | 33.0110 | 45.4589 |
| V3 p=1 C=wape P=wape | clip_min_0 | 0/4 | 0/4 | 0/4 | 33.0110 | 45.4589 |
| V3 p=1 C=wape P=cost | raw | 1/4 | 1/4 | 1/4 | 32.6370 | 44.9340 |
| V3 p=1 C=wape P=cost | clip_min_0 | 0/4 | 0/4 | 1/4 | 32.6370 | 44.9340 |
| V3 p=1 C=cost P=log | raw | 1/4 | 1/4 | 1/4 | 32.7159 | 44.9900 |
| V3 p=1 C=cost P=log | clip_min_0 | 0/4 | 0/4 | 1/4 | 32.7159 | 44.9900 |
| V3 p=1 C=cost P=wape | raw | 1/4 | 1/4 | 1/4 | 33.2254 | 45.6528 |
| V3 p=1 C=cost P=wape | clip_min_0 | 0/4 | 0/4 | 0/4 | 33.2254 | 45.6528 |
| V3 p=1 C=cost P=cost | raw | 1/4 | 1/4 | 1/4 | 32.7251 | 44.9955 |
| V3 p=1 C=cost P=cost | clip_min_0 | 0/4 | 0/4 | 1/4 | 32.7251 | 44.9955 |

## 1d__timesfm__H7

| 口径 | 方法 | Overall WAPE % | Official AsymCost % | Post-Promo WAPE % | Physical MSE | Raw 负值数 | 非有限值数 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| raw | Base | 30.4878 | 43.2832 | 8.1455 | 72771056.11 | 0 | 0 |
| clip_min_0 | Base | 30.4878 | 43.2832 | 8.1455 | 72771056.11 | 0 | 0 |
| raw | Linear AP-DRC | 31.2127 | 41.9859 | 14.1997 | 69080301.80 | 0 | 0 |
| clip_min_0 | Linear AP-DRC | 31.2127 | 41.9859 | 14.1997 | 69080301.80 | 0 | 0 |
| raw | log1p-Offline Ridge | 30.2311 | 41.7685 | 12.9123 | 69596596.02 | 0 | 0 |
| clip_min_0 | log1p-Offline Ridge | 30.2311 | 41.7685 | 12.9123 | 69596596.02 | 0 | 0 |
| raw | log1p-AP-DRC | 30.3684 | 41.6628 | 11.8943 | 69251660.29 | 0 | 0 |
| clip_min_0 | log1p-AP-DRC | 30.3684 | 41.6628 | 11.8943 | 69251660.29 | 0 | 0 |
| raw | log1p-Delta-Fixed | 30.4365 | 41.7012 | 12.0094 | 68943579.72 | 0 | 0 |
| clip_min_0 | log1p-Delta-Fixed | 30.4365 | 41.7012 | 12.0094 | 68943579.72 | 0 | 0 |
| raw | V0 p=0 C=log P=log | 30.3684 | 41.6628 | 11.8943 | 69251660.29 | 0 | 0 |
| clip_min_0 | V0 p=0 C=log P=log | 30.3684 | 41.6628 | 11.8943 | 69251660.29 | 0 | 0 |
| raw | V0 p=0 C=log P=log Delta-Fixed | 30.4365 | 41.7012 | 12.0094 | 68943579.72 | 0 | 0 |
| clip_min_0 | V0 p=0 C=log P=log Delta-Fixed | 30.4365 | 41.7012 | 12.0094 | 68943579.72 | 0 | 0 |
| raw | V1 p=0 C=log P=wape | 31.1988 | 42.8244 | 13.2998 | 70534825.17 | 0 | 0 |
| clip_min_0 | V1 p=0 C=log P=wape | 31.1988 | 42.8244 | 13.2998 | 70534825.17 | 0 | 0 |
| raw | V1 p=0 C=log P=wape Delta-Fixed | 31.9013 | 43.6873 | 14.2077 | 71167090.03 | 0 | 0 |
| clip_min_0 | V1 p=0 C=log P=wape Delta-Fixed | 31.9013 | 43.6873 | 14.2077 | 71167090.03 | 0 | 0 |
| raw | V1 p=0 C=log P=cost | 30.6656 | 42.0939 | 12.5404 | 69758182.95 | 0 | 0 |
| clip_min_0 | V1 p=0 C=log P=cost | 30.6656 | 42.0939 | 12.5404 | 69758182.95 | 0 | 0 |
| raw | V1 p=0 C=log P=cost Delta-Fixed | 30.8514 | 42.2797 | 12.7141 | 69621952.48 | 0 | 0 |
| clip_min_0 | V1 p=0 C=log P=cost Delta-Fixed | 30.8514 | 42.2797 | 12.7141 | 69621952.48 | 0 | 0 |
| raw | wlog1p-Online Raw [p=0 C=log] | 32.2467 | 44.1405 | 14.6305 | 71646520.98 | 0 | 0 |
| clip_min_0 | wlog1p-Online Raw [p=0 C=log] | 32.2467 | 44.1405 | 14.6305 | 71646520.98 | 0 | 0 |
| raw | wlog1p-Anchor Only [p=0 C=log] | 29.6159 | 40.4350 | 9.8133 | 67352260.93 | 0 | 0 |
| clip_min_0 | wlog1p-Anchor Only [p=0 C=log] | 29.6159 | 40.4350 | 9.8133 | 67352260.93 | 0 | 0 |
| raw | V1 p=0 C=wape P=log | 30.3684 | 41.6628 | 11.8943 | 69251660.29 | 0 | 0 |
| clip_min_0 | V1 p=0 C=wape P=log | 30.3684 | 41.6628 | 11.8943 | 69251660.29 | 0 | 0 |
| raw | V1 p=0 C=wape P=log Delta-Fixed | 30.4365 | 41.7012 | 12.0094 | 68943579.72 | 0 | 0 |
| clip_min_0 | V1 p=0 C=wape P=log Delta-Fixed | 30.4365 | 41.7012 | 12.0094 | 68943579.72 | 0 | 0 |
| raw | V1 p=0 C=wape P=wape | 31.1988 | 42.8244 | 13.2998 | 70534825.17 | 0 | 0 |
| clip_min_0 | V1 p=0 C=wape P=wape | 31.1988 | 42.8244 | 13.2998 | 70534825.17 | 0 | 0 |
| raw | V1 p=0 C=wape P=wape Delta-Fixed | 31.9013 | 43.6873 | 14.2077 | 71167090.03 | 0 | 0 |
| clip_min_0 | V1 p=0 C=wape P=wape Delta-Fixed | 31.9013 | 43.6873 | 14.2077 | 71167090.03 | 0 | 0 |
| raw | V1 p=0 C=wape P=cost | 30.6656 | 42.0939 | 12.5404 | 69758182.95 | 0 | 0 |
| clip_min_0 | V1 p=0 C=wape P=cost | 30.6656 | 42.0939 | 12.5404 | 69758182.95 | 0 | 0 |
| raw | V1 p=0 C=wape P=cost Delta-Fixed | 30.8514 | 42.2797 | 12.7141 | 69621952.48 | 0 | 0 |
| clip_min_0 | V1 p=0 C=wape P=cost Delta-Fixed | 30.8514 | 42.2797 | 12.7141 | 69621952.48 | 0 | 0 |
| raw | wlog1p-Online Raw [p=0 C=wape] | 32.2467 | 44.1405 | 14.6305 | 71646520.98 | 0 | 0 |
| clip_min_0 | wlog1p-Online Raw [p=0 C=wape] | 32.2467 | 44.1405 | 14.6305 | 71646520.98 | 0 | 0 |
| raw | wlog1p-Anchor Only [p=0 C=wape] | 29.6159 | 40.4350 | 9.8133 | 67352260.93 | 0 | 0 |
| clip_min_0 | wlog1p-Anchor Only [p=0 C=wape] | 29.6159 | 40.4350 | 9.8133 | 67352260.93 | 0 | 0 |
| raw | V1 p=0 C=cost P=log | 30.3684 | 41.6628 | 11.8943 | 69251660.29 | 0 | 0 |
| clip_min_0 | V1 p=0 C=cost P=log | 30.3684 | 41.6628 | 11.8943 | 69251660.29 | 0 | 0 |
| raw | V1 p=0 C=cost P=log Delta-Fixed | 30.4365 | 41.7012 | 12.0094 | 68943579.72 | 0 | 0 |
| clip_min_0 | V1 p=0 C=cost P=log Delta-Fixed | 30.4365 | 41.7012 | 12.0094 | 68943579.72 | 0 | 0 |
| raw | V1 p=0 C=cost P=wape | 31.1988 | 42.8244 | 13.2998 | 70534825.17 | 0 | 0 |
| clip_min_0 | V1 p=0 C=cost P=wape | 31.1988 | 42.8244 | 13.2998 | 70534825.17 | 0 | 0 |
| raw | V1 p=0 C=cost P=wape Delta-Fixed | 31.9013 | 43.6873 | 14.2077 | 71167090.03 | 0 | 0 |
| clip_min_0 | V1 p=0 C=cost P=wape Delta-Fixed | 31.9013 | 43.6873 | 14.2077 | 71167090.03 | 0 | 0 |
| raw | V1 p=0 C=cost P=cost | 30.6656 | 42.0939 | 12.5404 | 69758182.95 | 0 | 0 |
| clip_min_0 | V1 p=0 C=cost P=cost | 30.6656 | 42.0939 | 12.5404 | 69758182.95 | 0 | 0 |
| raw | V1 p=0 C=cost P=cost Delta-Fixed | 30.8514 | 42.2797 | 12.7141 | 69621952.48 | 0 | 0 |
| clip_min_0 | V1 p=0 C=cost P=cost Delta-Fixed | 30.8514 | 42.2797 | 12.7141 | 69621952.48 | 0 | 0 |
| raw | wlog1p-Online Raw [p=0 C=cost] | 32.2467 | 44.1405 | 14.6305 | 71646520.98 | 0 | 0 |
| clip_min_0 | wlog1p-Online Raw [p=0 C=cost] | 32.2467 | 44.1405 | 14.6305 | 71646520.98 | 0 | 0 |
| raw | wlog1p-Anchor Only [p=0 C=cost] | 29.6159 | 40.4350 | 9.8133 | 67352260.93 | 0 | 0 |
| clip_min_0 | wlog1p-Anchor Only [p=0 C=cost] | 29.6159 | 40.4350 | 9.8133 | 67352260.93 | 0 | 0 |
| raw | wlog1p-Offline Ridge [p=0.5] | 30.2169 | 41.8174 | 12.3492 | 69744960.28 | 0 | 0 |
| clip_min_0 | wlog1p-Offline Ridge [p=0.5] | 30.2169 | 41.8174 | 12.3492 | 69744960.28 | 0 | 0 |
| raw | wlog1p-Damped EMA [p=0.5] | 30.5281 | 43.1151 | 9.3483 | 72290897.52 | 0 | 0 |
| clip_min_0 | wlog1p-Damped EMA [p=0.5] | 30.5281 | 43.1151 | 9.3483 | 72290897.52 | 0 | 0 |
| raw | wlog1p-RLS-FF [p=0.5] | 30.8268 | 43.1334 | 15.6469 | 71426685.67 | 0 | 0 |
| clip_min_0 | wlog1p-RLS-FF [p=0.5] | 30.8268 | 43.1334 | 15.6469 | 71426685.67 | 0 | 0 |
| raw | V2 p=0.5 C=log P=log | 30.2413 | 41.5797 | 11.1795 | 69353976.03 | 0 | 0 |
| clip_min_0 | V2 p=0.5 C=log P=log | 30.2413 | 41.5797 | 11.1795 | 69353976.03 | 0 | 0 |
| raw | V2 p=0.5 C=log P=log Delta-Fixed | 30.3732 | 41.6737 | 11.5373 | 68926628.22 | 0 | 0 |
| clip_min_0 | V2 p=0.5 C=log P=log Delta-Fixed | 30.3732 | 41.6737 | 11.5373 | 68926628.22 | 0 | 0 |
| raw | V3 p=0.5 C=log P=wape | 31.1640 | 42.8402 | 13.2087 | 70578793.36 | 0 | 0 |
| clip_min_0 | V3 p=0.5 C=log P=wape | 31.1640 | 42.8402 | 13.2087 | 70578793.36 | 0 | 0 |
| raw | V3 p=0.5 C=log P=wape Delta-Fixed | 31.8199 | 43.5936 | 14.1403 | 70984347.84 | 0 | 0 |
| clip_min_0 | V3 p=0.5 C=log P=wape Delta-Fixed | 31.8199 | 43.5936 | 14.1403 | 70984347.84 | 0 | 0 |
| raw | V3 p=0.5 C=log P=cost | 30.6047 | 42.0995 | 12.1401 | 69892932.40 | 0 | 0 |
| clip_min_0 | V3 p=0.5 C=log P=cost | 30.6047 | 42.0995 | 12.1401 | 69892932.40 | 0 | 0 |
| raw | V3 p=0.5 C=log P=cost Delta-Fixed | 30.8090 | 42.2654 | 12.4317 | 69580977.10 | 0 | 0 |
| clip_min_0 | V3 p=0.5 C=log P=cost Delta-Fixed | 30.8090 | 42.2654 | 12.4317 | 69580977.10 | 0 | 0 |
| raw | wlog1p-Online Raw [p=0.5 C=log] | 32.2270 | 44.1183 | 14.7484 | 71515907.83 | 0 | 0 |
| clip_min_0 | wlog1p-Online Raw [p=0.5 C=log] | 32.2270 | 44.1183 | 14.7484 | 71515907.83 | 0 | 0 |
| raw | wlog1p-Anchor Only [p=0.5 C=log] | 29.5032 | 40.3781 | 8.8826 | 67433635.81 | 0 | 0 |
| clip_min_0 | wlog1p-Anchor Only [p=0.5 C=log] | 29.5032 | 40.3781 | 8.8826 | 67433635.81 | 0 | 0 |
| raw | V3 p=0.5 C=wape P=log | 30.2413 | 41.5797 | 11.1795 | 69353976.03 | 0 | 0 |
| clip_min_0 | V3 p=0.5 C=wape P=log | 30.2413 | 41.5797 | 11.1795 | 69353976.03 | 0 | 0 |
| raw | V3 p=0.5 C=wape P=log Delta-Fixed | 30.3732 | 41.6737 | 11.5373 | 68926628.22 | 0 | 0 |
| clip_min_0 | V3 p=0.5 C=wape P=log Delta-Fixed | 30.3732 | 41.6737 | 11.5373 | 68926628.22 | 0 | 0 |
| raw | V3 p=0.5 C=wape P=wape | 31.1640 | 42.8402 | 13.2087 | 70578793.36 | 0 | 0 |
| clip_min_0 | V3 p=0.5 C=wape P=wape | 31.1640 | 42.8402 | 13.2087 | 70578793.36 | 0 | 0 |
| raw | V3 p=0.5 C=wape P=wape Delta-Fixed | 31.8199 | 43.5936 | 14.1403 | 70984347.84 | 0 | 0 |
| clip_min_0 | V3 p=0.5 C=wape P=wape Delta-Fixed | 31.8199 | 43.5936 | 14.1403 | 70984347.84 | 0 | 0 |
| raw | V3 p=0.5 C=wape P=cost | 30.6047 | 42.0995 | 12.1401 | 69892932.40 | 0 | 0 |
| clip_min_0 | V3 p=0.5 C=wape P=cost | 30.6047 | 42.0995 | 12.1401 | 69892932.40 | 0 | 0 |
| raw | V3 p=0.5 C=wape P=cost Delta-Fixed | 30.8090 | 42.2654 | 12.4317 | 69580977.10 | 0 | 0 |
| clip_min_0 | V3 p=0.5 C=wape P=cost Delta-Fixed | 30.8090 | 42.2654 | 12.4317 | 69580977.10 | 0 | 0 |
| raw | wlog1p-Online Raw [p=0.5 C=wape] | 32.2270 | 44.1183 | 14.7484 | 71515907.83 | 0 | 0 |
| clip_min_0 | wlog1p-Online Raw [p=0.5 C=wape] | 32.2270 | 44.1183 | 14.7484 | 71515907.83 | 0 | 0 |
| raw | wlog1p-Anchor Only [p=0.5 C=wape] | 29.5032 | 40.3781 | 8.8826 | 67433635.81 | 0 | 0 |
| clip_min_0 | wlog1p-Anchor Only [p=0.5 C=wape] | 29.5032 | 40.3781 | 8.8826 | 67433635.81 | 0 | 0 |
| raw | V3 p=0.5 C=cost P=log | 30.2413 | 41.5797 | 11.1795 | 69353976.03 | 0 | 0 |
| clip_min_0 | V3 p=0.5 C=cost P=log | 30.2413 | 41.5797 | 11.1795 | 69353976.03 | 0 | 0 |
| raw | V3 p=0.5 C=cost P=log Delta-Fixed | 30.3732 | 41.6737 | 11.5373 | 68926628.22 | 0 | 0 |
| clip_min_0 | V3 p=0.5 C=cost P=log Delta-Fixed | 30.3732 | 41.6737 | 11.5373 | 68926628.22 | 0 | 0 |
| raw | V3 p=0.5 C=cost P=wape | 31.1640 | 42.8402 | 13.2087 | 70578793.36 | 0 | 0 |
| clip_min_0 | V3 p=0.5 C=cost P=wape | 31.1640 | 42.8402 | 13.2087 | 70578793.36 | 0 | 0 |
| raw | V3 p=0.5 C=cost P=wape Delta-Fixed | 31.8199 | 43.5936 | 14.1403 | 70984347.84 | 0 | 0 |
| clip_min_0 | V3 p=0.5 C=cost P=wape Delta-Fixed | 31.8199 | 43.5936 | 14.1403 | 70984347.84 | 0 | 0 |
| raw | V3 p=0.5 C=cost P=cost | 30.6047 | 42.0995 | 12.1401 | 69892932.40 | 0 | 0 |
| clip_min_0 | V3 p=0.5 C=cost P=cost | 30.6047 | 42.0995 | 12.1401 | 69892932.40 | 0 | 0 |
| raw | V3 p=0.5 C=cost P=cost Delta-Fixed | 30.8090 | 42.2654 | 12.4317 | 69580977.10 | 0 | 0 |
| clip_min_0 | V3 p=0.5 C=cost P=cost Delta-Fixed | 30.8090 | 42.2654 | 12.4317 | 69580977.10 | 0 | 0 |
| raw | wlog1p-Online Raw [p=0.5 C=cost] | 32.2270 | 44.1183 | 14.7484 | 71515907.83 | 0 | 0 |
| clip_min_0 | wlog1p-Online Raw [p=0.5 C=cost] | 32.2270 | 44.1183 | 14.7484 | 71515907.83 | 0 | 0 |
| raw | wlog1p-Anchor Only [p=0.5 C=cost] | 29.5032 | 40.3781 | 8.8826 | 67433635.81 | 0 | 0 |
| clip_min_0 | wlog1p-Anchor Only [p=0.5 C=cost] | 29.5032 | 40.3781 | 8.8826 | 67433635.81 | 0 | 0 |
| raw | wlog1p-Offline Ridge [p=1] | 30.1997 | 41.8540 | 11.9129 | 69873428.59 | 0 | 0 |
| clip_min_0 | wlog1p-Offline Ridge [p=1] | 30.1997 | 41.8540 | 11.9129 | 69873428.59 | 0 | 0 |
| raw | wlog1p-Damped EMA [p=1] | 30.5498 | 43.1551 | 9.4449 | 72340582.06 | 0 | 0 |
| clip_min_0 | wlog1p-Damped EMA [p=1] | 30.5498 | 43.1551 | 9.4449 | 72340582.06 | 0 | 0 |
| raw | wlog1p-RLS-FF [p=1] | 30.6855 | 43.1234 | 16.0542 | 71618112.63 | 0 | 0 |
| clip_min_0 | wlog1p-RLS-FF [p=1] | 30.6855 | 43.1234 | 16.0542 | 71618112.63 | 0 | 0 |
| raw | V2 p=1 C=log P=log | 30.4139 | 41.9175 | 11.4337 | 69872700.75 | 0 | 0 |
| clip_min_0 | V2 p=1 C=log P=log | 30.4139 | 41.9175 | 11.4337 | 69872700.75 | 0 | 0 |
| raw | V2 p=1 C=log P=log Delta-Fixed | 30.3275 | 41.6681 | 11.2148 | 68977502.32 | 0 | 0 |
| clip_min_0 | V2 p=1 C=log P=log Delta-Fixed | 30.3275 | 41.6681 | 11.2148 | 68977502.32 | 0 | 0 |
| raw | V3 p=1 C=log P=wape | 31.1844 | 42.8950 | 13.0535 | 70685380.46 | 0 | 0 |
| clip_min_0 | V3 p=1 C=log P=wape | 31.1844 | 42.8950 | 13.0535 | 70685380.46 | 0 | 0 |
| raw | V3 p=1 C=log P=wape Delta-Fixed | 31.5710 | 43.2806 | 13.7920 | 70632137.65 | 0 | 0 |
| clip_min_0 | V3 p=1 C=log P=wape Delta-Fixed | 31.5710 | 43.2806 | 13.7920 | 70632137.65 | 0 | 0 |
| raw | V3 p=1 C=log P=cost | 30.5457 | 42.1096 | 11.8920 | 70041630.33 | 0 | 0 |
| clip_min_0 | V3 p=1 C=log P=cost | 30.5457 | 42.1096 | 11.8920 | 70041630.33 | 0 | 0 |
| raw | V3 p=1 C=log P=cost Delta-Fixed | 30.7228 | 42.1888 | 12.1220 | 69511301.82 | 0 | 0 |
| clip_min_0 | V3 p=1 C=log P=cost Delta-Fixed | 30.7228 | 42.1888 | 12.1220 | 69511301.82 | 0 | 0 |
| raw | wlog1p-Online Raw [p=1 C=log] | 32.2149 | 44.0948 | 14.9415 | 71424752.47 | 0 | 0 |
| clip_min_0 | wlog1p-Online Raw [p=1 C=log] | 32.2149 | 44.0948 | 14.9415 | 71424752.47 | 0 | 0 |
| raw | wlog1p-Anchor Only [p=1 C=log] | 29.4192 | 40.3714 | 8.1761 | 67605962.12 | 0 | 0 |
| clip_min_0 | wlog1p-Anchor Only [p=1 C=log] | 29.4192 | 40.3714 | 8.1761 | 67605962.12 | 0 | 0 |
| raw | V3 p=1 C=wape P=log | 30.4139 | 41.9175 | 11.4337 | 69872700.75 | 0 | 0 |
| clip_min_0 | V3 p=1 C=wape P=log | 30.4139 | 41.9175 | 11.4337 | 69872700.75 | 0 | 0 |
| raw | V3 p=1 C=wape P=log Delta-Fixed | 30.3275 | 41.6681 | 11.2148 | 68977502.32 | 0 | 0 |
| clip_min_0 | V3 p=1 C=wape P=log Delta-Fixed | 30.3275 | 41.6681 | 11.2148 | 68977502.32 | 0 | 0 |
| raw | V3 p=1 C=wape P=wape | 31.1844 | 42.8950 | 13.0535 | 70685380.46 | 0 | 0 |
| clip_min_0 | V3 p=1 C=wape P=wape | 31.1844 | 42.8950 | 13.0535 | 70685380.46 | 0 | 0 |
| raw | V3 p=1 C=wape P=wape Delta-Fixed | 31.5710 | 43.2806 | 13.7920 | 70632137.65 | 0 | 0 |
| clip_min_0 | V3 p=1 C=wape P=wape Delta-Fixed | 31.5710 | 43.2806 | 13.7920 | 70632137.65 | 0 | 0 |
| raw | V3 p=1 C=wape P=cost | 30.5457 | 42.1096 | 11.8920 | 70041630.33 | 0 | 0 |
| clip_min_0 | V3 p=1 C=wape P=cost | 30.5457 | 42.1096 | 11.8920 | 70041630.33 | 0 | 0 |
| raw | V3 p=1 C=wape P=cost Delta-Fixed | 30.7228 | 42.1888 | 12.1220 | 69511301.82 | 0 | 0 |
| clip_min_0 | V3 p=1 C=wape P=cost Delta-Fixed | 30.7228 | 42.1888 | 12.1220 | 69511301.82 | 0 | 0 |
| raw | wlog1p-Online Raw [p=1 C=wape] | 32.2149 | 44.0948 | 14.9415 | 71424752.47 | 0 | 0 |
| clip_min_0 | wlog1p-Online Raw [p=1 C=wape] | 32.2149 | 44.0948 | 14.9415 | 71424752.47 | 0 | 0 |
| raw | wlog1p-Anchor Only [p=1 C=wape] | 29.4192 | 40.3714 | 8.1761 | 67605962.12 | 0 | 0 |
| clip_min_0 | wlog1p-Anchor Only [p=1 C=wape] | 29.4192 | 40.3714 | 8.1761 | 67605962.12 | 0 | 0 |
| raw | V3 p=1 C=cost P=log | 30.4139 | 41.9175 | 11.4337 | 69872700.75 | 0 | 0 |
| clip_min_0 | V3 p=1 C=cost P=log | 30.4139 | 41.9175 | 11.4337 | 69872700.75 | 0 | 0 |
| raw | V3 p=1 C=cost P=log Delta-Fixed | 30.3275 | 41.6681 | 11.2148 | 68977502.32 | 0 | 0 |
| clip_min_0 | V3 p=1 C=cost P=log Delta-Fixed | 30.3275 | 41.6681 | 11.2148 | 68977502.32 | 0 | 0 |
| raw | V3 p=1 C=cost P=wape | 31.1844 | 42.8950 | 13.0535 | 70685380.46 | 0 | 0 |
| clip_min_0 | V3 p=1 C=cost P=wape | 31.1844 | 42.8950 | 13.0535 | 70685380.46 | 0 | 0 |
| raw | V3 p=1 C=cost P=wape Delta-Fixed | 31.5710 | 43.2806 | 13.7920 | 70632137.65 | 0 | 0 |
| clip_min_0 | V3 p=1 C=cost P=wape Delta-Fixed | 31.5710 | 43.2806 | 13.7920 | 70632137.65 | 0 | 0 |
| raw | V3 p=1 C=cost P=cost | 30.5457 | 42.1096 | 11.8920 | 70041630.33 | 0 | 0 |
| clip_min_0 | V3 p=1 C=cost P=cost | 30.5457 | 42.1096 | 11.8920 | 70041630.33 | 0 | 0 |
| raw | V3 p=1 C=cost P=cost Delta-Fixed | 30.7228 | 42.1888 | 12.1220 | 69511301.82 | 0 | 0 |
| clip_min_0 | V3 p=1 C=cost P=cost Delta-Fixed | 30.7228 | 42.1888 | 12.1220 | 69511301.82 | 0 | 0 |
| raw | wlog1p-Online Raw [p=1 C=cost] | 32.2149 | 44.0948 | 14.9415 | 71424752.47 | 0 | 0 |
| clip_min_0 | wlog1p-Online Raw [p=1 C=cost] | 32.2149 | 44.0948 | 14.9415 | 71424752.47 | 0 | 0 |
| raw | wlog1p-Anchor Only [p=1 C=cost] | 29.4192 | 40.3714 | 8.1761 | 67605962.12 | 0 | 0 |
| clip_min_0 | wlog1p-Anchor Only [p=1 C=cost] | 29.4192 | 40.3714 | 8.1761 | 67605962.12 | 0 | 0 |

## 1d__chronos__H7

| 口径 | 方法 | Overall WAPE % | Official AsymCost % | Post-Promo WAPE % | Physical MSE | Raw 负值数 | 非有限值数 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| raw | Base | 28.8881 | 40.1580 | 5.8880 | 66154278.89 | 0 | 0 |
| clip_min_0 | Base | 28.8881 | 40.1580 | 5.8880 | 66154278.89 | 0 | 0 |
| raw | Linear AP-DRC | 30.9770 | 41.3321 | 8.8453 | 65342335.13 | 0 | 0 |
| clip_min_0 | Linear AP-DRC | 30.9770 | 41.3321 | 8.8453 | 65342335.13 | 0 | 0 |
| raw | log1p-Offline Ridge | 28.8857 | 39.6224 | 7.5817 | 64920477.06 | 0 | 0 |
| clip_min_0 | log1p-Offline Ridge | 28.8857 | 39.6224 | 7.5817 | 64920477.06 | 0 | 0 |
| raw | log1p-AP-DRC | 30.0068 | 40.4648 | 4.6194 | 65282423.23 | 0 | 0 |
| clip_min_0 | log1p-AP-DRC | 30.0068 | 40.4648 | 4.6194 | 65282423.23 | 0 | 0 |
| raw | log1p-Delta-Fixed | 30.1196 | 40.4490 | 4.5875 | 64809921.69 | 0 | 0 |
| clip_min_0 | log1p-Delta-Fixed | 30.1196 | 40.4490 | 4.5875 | 64809921.69 | 0 | 0 |
| raw | V0 p=0 C=log P=log | 30.0068 | 40.4648 | 4.6194 | 65282423.23 | 0 | 0 |
| clip_min_0 | V0 p=0 C=log P=log | 30.0068 | 40.4648 | 4.6194 | 65282423.23 | 0 | 0 |
| raw | V0 p=0 C=log P=log Delta-Fixed | 30.1196 | 40.4490 | 4.5875 | 64809921.69 | 0 | 0 |
| clip_min_0 | V0 p=0 C=log P=log Delta-Fixed | 30.1196 | 40.4490 | 4.5875 | 64809921.69 | 0 | 0 |
| raw | V1 p=0 C=log P=wape | 31.2232 | 41.8579 | 4.4655 | 66409501.99 | 0 | 0 |
| clip_min_0 | V1 p=0 C=log P=wape | 31.2232 | 41.8579 | 4.4655 | 66409501.99 | 0 | 0 |
| raw | V1 p=0 C=log P=wape Delta-Fixed | 31.0701 | 41.6202 | 4.7214 | 65972210.49 | 0 | 0 |
| clip_min_0 | V1 p=0 C=log P=wape Delta-Fixed | 31.0701 | 41.6202 | 4.7214 | 65972210.49 | 0 | 0 |
| raw | V1 p=0 C=log P=cost | 30.3755 | 40.9009 | 4.5379 | 65654607.36 | 0 | 0 |
| clip_min_0 | V1 p=0 C=log P=cost | 30.3755 | 40.9009 | 4.5379 | 65654607.36 | 0 | 0 |
| raw | V1 p=0 C=log P=cost Delta-Fixed | 30.2878 | 40.6573 | 4.5856 | 65012350.17 | 0 | 0 |
| clip_min_0 | V1 p=0 C=log P=cost Delta-Fixed | 30.2878 | 40.6573 | 4.5856 | 65012350.17 | 0 | 0 |
| raw | wlog1p-Online Raw [p=0 C=log] | 32.1058 | 42.8846 | 5.2703 | 67240025.56 | 0 | 0 |
| clip_min_0 | wlog1p-Online Raw [p=0 C=log] | 32.1058 | 42.8846 | 5.2703 | 67240025.56 | 0 | 0 |
| raw | wlog1p-Anchor Only [p=0 C=log] | 28.6821 | 38.6064 | 5.9690 | 62814352.01 | 0 | 0 |
| clip_min_0 | wlog1p-Anchor Only [p=0 C=log] | 28.6821 | 38.6064 | 5.9690 | 62814352.01 | 0 | 0 |
| raw | V1 p=0 C=wape P=log | 29.9782 | 40.4895 | 5.0178 | 65397634.13 | 0 | 0 |
| clip_min_0 | V1 p=0 C=wape P=log | 29.9782 | 40.4895 | 5.0178 | 65397634.13 | 0 | 0 |
| raw | V1 p=0 C=wape P=log Delta-Fixed | 30.2019 | 40.6403 | 5.0944 | 65024983.76 | 0 | 0 |
| clip_min_0 | V1 p=0 C=wape P=log Delta-Fixed | 30.2019 | 40.6403 | 5.0944 | 65024983.76 | 0 | 0 |
| raw | V1 p=0 C=wape P=wape | 30.9715 | 41.6781 | 5.0082 | 66378973.07 | 0 | 0 |
| clip_min_0 | V1 p=0 C=wape P=wape | 30.9715 | 41.6781 | 5.0082 | 66378973.07 | 0 | 0 |
| raw | V1 p=0 C=wape P=wape Delta-Fixed | 31.2558 | 41.9638 | 5.2319 | 66331329.23 | 0 | 0 |
| clip_min_0 | V1 p=0 C=wape P=wape Delta-Fixed | 31.2558 | 41.9638 | 5.2319 | 66331329.23 | 0 | 0 |
| raw | V1 p=0 C=wape P=cost | 29.9782 | 40.4895 | 5.0178 | 65397634.13 | 0 | 0 |
| clip_min_0 | V1 p=0 C=wape P=cost | 29.9782 | 40.4895 | 5.0178 | 65397634.13 | 0 | 0 |
| raw | V1 p=0 C=wape P=cost Delta-Fixed | 30.3271 | 40.7988 | 5.1039 | 65186242.78 | 0 | 0 |
| clip_min_0 | V1 p=0 C=wape P=cost Delta-Fixed | 30.3271 | 40.7988 | 5.1039 | 65186242.78 | 0 | 0 |
| raw | wlog1p-Online Raw [p=0 C=wape] | 31.9758 | 42.8579 | 5.3208 | 67239917.45 | 0 | 0 |
| clip_min_0 | wlog1p-Online Raw [p=0 C=wape] | 31.9758 | 42.8579 | 5.3208 | 67239917.45 | 0 | 0 |
| raw | wlog1p-Anchor Only [p=0 C=wape] | 28.6821 | 38.6064 | 5.9690 | 62814352.01 | 0 | 0 |
| clip_min_0 | wlog1p-Anchor Only [p=0 C=wape] | 28.6821 | 38.6064 | 5.9690 | 62814352.01 | 0 | 0 |
| raw | V1 p=0 C=cost P=log | 30.0068 | 40.4648 | 4.6194 | 65282423.23 | 0 | 0 |
| clip_min_0 | V1 p=0 C=cost P=log | 30.0068 | 40.4648 | 4.6194 | 65282423.23 | 0 | 0 |
| raw | V1 p=0 C=cost P=log Delta-Fixed | 30.1196 | 40.4490 | 4.5875 | 64809921.69 | 0 | 0 |
| clip_min_0 | V1 p=0 C=cost P=log Delta-Fixed | 30.1196 | 40.4490 | 4.5875 | 64809921.69 | 0 | 0 |
| raw | V1 p=0 C=cost P=wape | 31.2232 | 41.8579 | 4.4655 | 66409501.99 | 0 | 0 |
| clip_min_0 | V1 p=0 C=cost P=wape | 31.2232 | 41.8579 | 4.4655 | 66409501.99 | 0 | 0 |
| raw | V1 p=0 C=cost P=wape Delta-Fixed | 31.0701 | 41.6202 | 4.7214 | 65972210.49 | 0 | 0 |
| clip_min_0 | V1 p=0 C=cost P=wape Delta-Fixed | 31.0701 | 41.6202 | 4.7214 | 65972210.49 | 0 | 0 |
| raw | V1 p=0 C=cost P=cost | 30.3755 | 40.9009 | 4.5379 | 65654607.36 | 0 | 0 |
| clip_min_0 | V1 p=0 C=cost P=cost | 30.3755 | 40.9009 | 4.5379 | 65654607.36 | 0 | 0 |
| raw | V1 p=0 C=cost P=cost Delta-Fixed | 30.2878 | 40.6573 | 4.5856 | 65012350.17 | 0 | 0 |
| clip_min_0 | V1 p=0 C=cost P=cost Delta-Fixed | 30.2878 | 40.6573 | 4.5856 | 65012350.17 | 0 | 0 |
| raw | wlog1p-Online Raw [p=0 C=cost] | 32.1058 | 42.8846 | 5.2703 | 67240025.56 | 0 | 0 |
| clip_min_0 | wlog1p-Online Raw [p=0 C=cost] | 32.1058 | 42.8846 | 5.2703 | 67240025.56 | 0 | 0 |
| raw | wlog1p-Anchor Only [p=0 C=cost] | 28.6821 | 38.6064 | 5.9690 | 62814352.01 | 0 | 0 |
| clip_min_0 | wlog1p-Anchor Only [p=0 C=cost] | 28.6821 | 38.6064 | 5.9690 | 62814352.01 | 0 | 0 |
| raw | wlog1p-Offline Ridge [p=0.5] | 28.8577 | 39.6363 | 7.1820 | 65015729.32 | 0 | 0 |
| clip_min_0 | wlog1p-Offline Ridge [p=0.5] | 28.8577 | 39.6363 | 7.1820 | 65015729.32 | 0 | 0 |
| raw | wlog1p-Damped EMA [p=0.5] | 29.1300 | 40.3826 | 6.7363 | 66064769.60 | 0 | 0 |
| clip_min_0 | wlog1p-Damped EMA [p=0.5] | 29.1300 | 40.3826 | 6.7363 | 66064769.60 | 0 | 0 |
| raw | wlog1p-RLS-FF [p=0.5] | 29.1804 | 41.0531 | 6.0966 | 67488684.15 | 0 | 0 |
| clip_min_0 | wlog1p-RLS-FF [p=0.5] | 29.1804 | 41.0531 | 6.0966 | 67488684.15 | 0 | 0 |
| raw | V2 p=0.5 C=log P=log | 29.9035 | 40.3969 | 4.6769 | 65379669.09 | 0 | 0 |
| clip_min_0 | V2 p=0.5 C=log P=log | 29.9035 | 40.3969 | 4.6769 | 65379669.09 | 0 | 0 |
| raw | V2 p=0.5 C=log P=log Delta-Fixed | 30.0570 | 40.4200 | 4.8423 | 64909070.42 | 0 | 0 |
| clip_min_0 | V2 p=0.5 C=log P=log Delta-Fixed | 30.0570 | 40.4200 | 4.8423 | 64909070.42 | 0 | 0 |
| raw | V3 p=0.5 C=log P=wape | 31.2293 | 41.8942 | 4.6693 | 66505912.30 | 0 | 0 |
| clip_min_0 | V3 p=0.5 C=log P=wape | 31.2293 | 41.8942 | 4.6693 | 66505912.30 | 0 | 0 |
| raw | V3 p=0.5 C=log P=wape Delta-Fixed | 30.9072 | 41.4543 | 5.0891 | 65906788.56 | 0 | 0 |
| clip_min_0 | V3 p=0.5 C=log P=wape Delta-Fixed | 30.9072 | 41.4543 | 5.0891 | 65906788.56 | 0 | 0 |
| raw | V3 p=0.5 C=log P=cost | 30.2967 | 40.8542 | 4.6726 | 65744248.85 | 0 | 0 |
| clip_min_0 | V3 p=0.5 C=log P=cost | 30.2967 | 40.8542 | 4.6726 | 65744248.85 | 0 | 0 |
| raw | V3 p=0.5 C=log P=cost Delta-Fixed | 30.2401 | 40.6436 | 4.8720 | 65114615.97 | 0 | 0 |
| clip_min_0 | V3 p=0.5 C=log P=cost Delta-Fixed | 30.2401 | 40.6436 | 4.8720 | 65114615.97 | 0 | 0 |
| raw | wlog1p-Online Raw [p=0.5 C=log] | 32.1393 | 42.9411 | 5.6831 | 67386514.59 | 0 | 0 |
| clip_min_0 | wlog1p-Online Raw [p=0.5 C=log] | 32.1393 | 42.9411 | 5.6831 | 67386514.59 | 0 | 0 |
| raw | wlog1p-Anchor Only [p=0.5 C=log] | 28.5420 | 38.5246 | 5.3254 | 62897700.34 | 0 | 0 |
| clip_min_0 | wlog1p-Anchor Only [p=0.5 C=log] | 28.5420 | 38.5246 | 5.3254 | 62897700.34 | 0 | 0 |
| raw | V3 p=0.5 C=wape P=log | 29.5800 | 40.2170 | 5.4530 | 65276699.09 | 0 | 0 |
| clip_min_0 | V3 p=0.5 C=wape P=log | 29.5800 | 40.2170 | 5.4530 | 65276699.09 | 0 | 0 |
| raw | V3 p=0.5 C=wape P=log Delta-Fixed | 29.8201 | 40.3388 | 5.8209 | 64774376.50 | 0 | 0 |
| clip_min_0 | V3 p=0.5 C=wape P=log Delta-Fixed | 29.8201 | 40.3388 | 5.8209 | 64774376.50 | 0 | 0 |
| raw | V3 p=0.5 C=wape P=wape | 30.5593 | 41.3700 | 5.4648 | 66043321.26 | 0 | 0 |
| clip_min_0 | V3 p=0.5 C=wape P=wape | 30.5593 | 41.3700 | 5.4648 | 66043321.26 | 0 | 0 |
| raw | V3 p=0.5 C=wape P=wape Delta-Fixed | 30.5549 | 41.2876 | 6.0654 | 65619457.18 | 0 | 0 |
| clip_min_0 | V3 p=0.5 C=wape P=wape Delta-Fixed | 30.5549 | 41.2876 | 6.0654 | 65619457.18 | 0 | 0 |
| raw | V3 p=0.5 C=wape P=cost | 29.8748 | 40.5821 | 5.4579 | 65540948.00 | 0 | 0 |
| clip_min_0 | V3 p=0.5 C=wape P=cost | 29.8748 | 40.5821 | 5.4579 | 65540948.00 | 0 | 0 |
| raw | V3 p=0.5 C=wape P=cost Delta-Fixed | 29.7487 | 40.2454 | 5.8017 | 64689298.49 | 0 | 0 |
| clip_min_0 | V3 p=0.5 C=wape P=cost Delta-Fixed | 29.7487 | 40.2454 | 5.8017 | 64689298.49 | 0 | 0 |
| raw | wlog1p-Online Raw [p=0.5 C=wape] | 31.2823 | 42.2131 | 6.2737 | 66432933.89 | 0 | 0 |
| clip_min_0 | wlog1p-Online Raw [p=0.5 C=wape] | 31.2823 | 42.2131 | 6.2737 | 66432933.89 | 0 | 0 |
| raw | wlog1p-Anchor Only [p=0.5 C=wape] | 28.5420 | 38.5246 | 5.3254 | 62897700.34 | 0 | 0 |
| clip_min_0 | wlog1p-Anchor Only [p=0.5 C=wape] | 28.5420 | 38.5246 | 5.3254 | 62897700.34 | 0 | 0 |
| raw | V3 p=0.5 C=cost P=log | 29.9035 | 40.3969 | 4.6769 | 65379669.09 | 0 | 0 |
| clip_min_0 | V3 p=0.5 C=cost P=log | 29.9035 | 40.3969 | 4.6769 | 65379669.09 | 0 | 0 |
| raw | V3 p=0.5 C=cost P=log Delta-Fixed | 30.0570 | 40.4200 | 4.8423 | 64909070.42 | 0 | 0 |
| clip_min_0 | V3 p=0.5 C=cost P=log Delta-Fixed | 30.0570 | 40.4200 | 4.8423 | 64909070.42 | 0 | 0 |
| raw | V3 p=0.5 C=cost P=wape | 31.2293 | 41.8942 | 4.6693 | 66505912.30 | 0 | 0 |
| clip_min_0 | V3 p=0.5 C=cost P=wape | 31.2293 | 41.8942 | 4.6693 | 66505912.30 | 0 | 0 |
| raw | V3 p=0.5 C=cost P=wape Delta-Fixed | 30.9072 | 41.4543 | 5.0891 | 65906788.56 | 0 | 0 |
| clip_min_0 | V3 p=0.5 C=cost P=wape Delta-Fixed | 30.9072 | 41.4543 | 5.0891 | 65906788.56 | 0 | 0 |
| raw | V3 p=0.5 C=cost P=cost | 30.2967 | 40.8542 | 4.6726 | 65744248.85 | 0 | 0 |
| clip_min_0 | V3 p=0.5 C=cost P=cost | 30.2967 | 40.8542 | 4.6726 | 65744248.85 | 0 | 0 |
| raw | V3 p=0.5 C=cost P=cost Delta-Fixed | 30.2401 | 40.6436 | 4.8720 | 65114615.97 | 0 | 0 |
| clip_min_0 | V3 p=0.5 C=cost P=cost Delta-Fixed | 30.2401 | 40.6436 | 4.8720 | 65114615.97 | 0 | 0 |
| raw | wlog1p-Online Raw [p=0.5 C=cost] | 32.1393 | 42.9411 | 5.6831 | 67386514.59 | 0 | 0 |
| clip_min_0 | wlog1p-Online Raw [p=0.5 C=cost] | 32.1393 | 42.9411 | 5.6831 | 67386514.59 | 0 | 0 |
| raw | wlog1p-Anchor Only [p=0.5 C=cost] | 28.5420 | 38.5246 | 5.3254 | 62897700.34 | 0 | 0 |
| clip_min_0 | wlog1p-Anchor Only [p=0.5 C=cost] | 28.5420 | 38.5246 | 5.3254 | 62897700.34 | 0 | 0 |
| raw | wlog1p-Offline Ridge [p=1] | 28.8168 | 39.6422 | 6.8145 | 65126781.00 | 0 | 0 |
| clip_min_0 | wlog1p-Offline Ridge [p=1] | 28.8168 | 39.6422 | 6.8145 | 65126781.00 | 0 | 0 |
| raw | wlog1p-Damped EMA [p=1] | 29.1418 | 40.3979 | 6.8182 | 66079758.09 | 0 | 0 |
| clip_min_0 | wlog1p-Damped EMA [p=1] | 29.1418 | 40.3979 | 6.8182 | 66079758.09 | 0 | 0 |
| raw | wlog1p-RLS-FF [p=1] | 29.0921 | 41.0873 | 6.0188 | 67784014.45 | 0 | 0 |
| clip_min_0 | wlog1p-RLS-FF [p=1] | 29.0921 | 41.0873 | 6.0188 | 67784014.45 | 0 | 0 |
| raw | V2 p=1 C=log P=log | 29.1456 | 39.8850 | 4.9792 | 65205828.51 | 0 | 0 |
| clip_min_0 | V2 p=1 C=log P=log | 29.1456 | 39.8850 | 4.9792 | 65205828.51 | 0 | 0 |
| raw | V2 p=1 C=log P=log Delta-Fixed | 29.7251 | 40.4078 | 5.0626 | 65316311.03 | 0 | 0 |
| clip_min_0 | V2 p=1 C=log P=log Delta-Fixed | 29.7251 | 40.4078 | 5.0626 | 65316311.03 | 0 | 0 |
| raw | V3 p=1 C=log P=wape | 30.1785 | 40.9851 | 4.9152 | 66039864.92 | 0 | 0 |
| clip_min_0 | V3 p=1 C=log P=wape | 30.1785 | 40.9851 | 4.9152 | 66039864.92 | 0 | 0 |
| raw | V3 p=1 C=log P=wape Delta-Fixed | 30.3615 | 41.0938 | 5.1866 | 65825743.99 | 0 | 0 |
| clip_min_0 | V3 p=1 C=log P=wape Delta-Fixed | 30.3615 | 41.0938 | 5.1866 | 65825743.99 | 0 | 0 |
| raw | V3 p=1 C=log P=cost | 29.1456 | 39.8850 | 4.9792 | 65205828.51 | 0 | 0 |
| clip_min_0 | V3 p=1 C=log P=cost | 29.1456 | 39.8850 | 4.9792 | 65205828.51 | 0 | 0 |
| raw | V3 p=1 C=log P=cost Delta-Fixed | 29.6858 | 40.3658 | 5.0568 | 65286173.32 | 0 | 0 |
| clip_min_0 | V3 p=1 C=log P=cost Delta-Fixed | 29.6858 | 40.3658 | 5.0568 | 65286173.32 | 0 | 0 |
| raw | wlog1p-Online Raw [p=1 C=log] | 32.5658 | 43.4907 | 6.2909 | 67939124.15 | 0 | 0 |
| clip_min_0 | wlog1p-Online Raw [p=1 C=log] | 32.5658 | 43.4907 | 6.2909 | 67939124.15 | 0 | 0 |
| raw | wlog1p-Anchor Only [p=1 C=log] | 28.5121 | 39.1582 | 5.4032 | 64431590.11 | 0 | 0 |
| clip_min_0 | wlog1p-Anchor Only [p=1 C=log] | 28.5121 | 39.1582 | 5.4032 | 64431590.11 | 0 | 0 |
| raw | V3 p=1 C=wape P=log | 29.8193 | 40.5035 | 5.8694 | 65493313.24 | 0 | 0 |
| clip_min_0 | V3 p=1 C=wape P=log | 29.8193 | 40.5035 | 5.8694 | 65493313.24 | 0 | 0 |
| raw | V3 p=1 C=wape P=log Delta-Fixed | 30.0253 | 40.5768 | 6.1321 | 64942410.70 | 0 | 0 |
| clip_min_0 | V3 p=1 C=wape P=log Delta-Fixed | 30.0253 | 40.5768 | 6.1321 | 64942410.70 | 0 | 0 |
| raw | V3 p=1 C=wape P=wape | 30.6994 | 41.5099 | 5.9492 | 66101417.88 | 0 | 0 |
| clip_min_0 | V3 p=1 C=wape P=wape | 30.6994 | 41.5099 | 5.9492 | 66101417.88 | 0 | 0 |
| raw | V3 p=1 C=wape P=wape Delta-Fixed | 30.6689 | 41.3828 | 6.4289 | 65617533.29 | 0 | 0 |
| clip_min_0 | V3 p=1 C=wape P=wape Delta-Fixed | 30.6689 | 41.3828 | 6.4289 | 65617533.29 | 0 | 0 |
| raw | V3 p=1 C=wape P=cost | 29.8193 | 40.5035 | 5.8694 | 65493313.24 | 0 | 0 |
| clip_min_0 | V3 p=1 C=wape P=cost | 29.8193 | 40.5035 | 5.8694 | 65493313.24 | 0 | 0 |
| raw | V3 p=1 C=wape P=cost Delta-Fixed | 29.9559 | 40.4892 | 6.0951 | 64865713.82 | 0 | 0 |
| clip_min_0 | V3 p=1 C=wape P=cost Delta-Fixed | 29.9559 | 40.4892 | 6.0951 | 64865713.82 | 0 | 0 |
| raw | wlog1p-Online Raw [p=1 C=wape] | 31.5926 | 42.5263 | 6.8013 | 66617284.96 | 0 | 0 |
| clip_min_0 | wlog1p-Online Raw [p=1 C=wape] | 31.5926 | 42.5263 | 6.8013 | 66617284.96 | 0 | 0 |
| raw | wlog1p-Anchor Only [p=1 C=wape] | 28.8176 | 38.9698 | 5.2324 | 63327378.31 | 0 | 0 |
| clip_min_0 | wlog1p-Anchor Only [p=1 C=wape] | 28.8176 | 38.9698 | 5.2324 | 63327378.31 | 0 | 0 |
| raw | V3 p=1 C=cost P=log | 30.1718 | 40.7495 | 4.9914 | 65732094.39 | 0 | 0 |
| clip_min_0 | V3 p=1 C=cost P=log | 30.1718 | 40.7495 | 4.9914 | 65732094.39 | 0 | 0 |
| raw | V3 p=1 C=cost P=log Delta-Fixed | 30.2575 | 40.6970 | 5.3781 | 65170962.52 | 0 | 0 |
| clip_min_0 | V3 p=1 C=cost P=log Delta-Fixed | 30.2575 | 40.6970 | 5.3781 | 65170962.52 | 0 | 0 |
| raw | V3 p=1 C=cost P=wape | 31.5572 | 42.2854 | 5.0095 | 66862157.68 | 0 | 0 |
| clip_min_0 | V3 p=1 C=cost P=wape | 31.5572 | 42.2854 | 5.0095 | 66862157.68 | 0 | 0 |
| raw | V3 p=1 C=cost P=wape Delta-Fixed | 31.0689 | 41.6625 | 5.7150 | 66076671.59 | 0 | 0 |
| clip_min_0 | V3 p=1 C=cost P=wape Delta-Fixed | 31.0689 | 41.6625 | 5.7150 | 66076671.59 | 0 | 0 |
| raw | V3 p=1 C=cost P=cost | 30.1718 | 40.7495 | 4.9914 | 65732094.39 | 0 | 0 |
| clip_min_0 | V3 p=1 C=cost P=cost | 30.1718 | 40.7495 | 4.9914 | 65732094.39 | 0 | 0 |
| raw | V3 p=1 C=cost P=cost Delta-Fixed | 30.3460 | 40.8026 | 5.4084 | 65268626.45 | 0 | 0 |
| clip_min_0 | V3 p=1 C=cost P=cost Delta-Fixed | 30.3460 | 40.8026 | 5.4084 | 65268626.45 | 0 | 0 |
| raw | wlog1p-Online Raw [p=1 C=cost] | 32.4687 | 43.3171 | 6.3413 | 67730267.36 | 0 | 0 |
| clip_min_0 | wlog1p-Online Raw [p=1 C=cost] | 32.4687 | 43.3171 | 6.3413 | 67730267.36 | 0 | 0 |
| raw | wlog1p-Anchor Only [p=1 C=cost] | 28.8176 | 38.9698 | 5.2324 | 63327378.31 | 0 | 0 |
| clip_min_0 | wlog1p-Anchor Only [p=1 C=cost] | 28.8176 | 38.9698 | 5.2324 | 63327378.31 | 0 | 0 |

## 1h__timesfm__H24

| 口径 | 方法 | Overall WAPE % | Official AsymCost % | Post-Promo WAPE % | Physical MSE | Raw 负值数 | 非有限值数 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| raw | Base | 35.0202 | 48.8892 | 20.7030 | 1187079.91 | 337 | 0 |
| clip_min_0 | Base | 34.9791 | 48.8275 | 20.6754 | 1187036.63 | 337 | 0 |
| raw | Linear AP-DRC | 41.9110 | 53.9394 | 37.0012 | 1181139.89 | 312 | 0 |
| clip_min_0 | Linear AP-DRC | 41.8261 | 53.8121 | 37.0012 | 1181014.66 | 312 | 0 |
| raw | log1p-Offline Ridge | 37.9741 | 53.3113 | 24.5059 | 1203320.34 | 0 | 0 |
| clip_min_0 | log1p-Offline Ridge | 37.9741 | 53.3113 | 24.5059 | 1203320.34 | 0 | 0 |
| raw | log1p-AP-DRC | 37.2832 | 52.0080 | 24.4694 | 1186912.21 | 0 | 0 |
| clip_min_0 | log1p-AP-DRC | 37.2832 | 52.0080 | 24.4694 | 1186912.21 | 0 | 0 |
| raw | log1p-Delta-Fixed | 37.6257 | 52.2085 | 27.6085 | 1187360.78 | 0 | 0 |
| clip_min_0 | log1p-Delta-Fixed | 37.6257 | 52.2085 | 27.6085 | 1187360.78 | 0 | 0 |
| raw | V0 p=0 C=log P=log | 37.2832 | 52.0080 | 24.4694 | 1186912.21 | 0 | 0 |
| clip_min_0 | V0 p=0 C=log P=log | 37.2832 | 52.0080 | 24.4694 | 1186912.21 | 0 | 0 |
| raw | V0 p=0 C=log P=log Delta-Fixed | 37.6257 | 52.2085 | 27.6085 | 1187360.78 | 0 | 0 |
| clip_min_0 | V0 p=0 C=log P=log Delta-Fixed | 37.6257 | 52.2085 | 27.6085 | 1187360.78 | 0 | 0 |
| raw | V1 p=0 C=log P=wape | 37.2832 | 52.0080 | 24.4694 | 1186912.21 | 0 | 0 |
| clip_min_0 | V1 p=0 C=log P=wape | 37.2832 | 52.0080 | 24.4694 | 1186912.21 | 0 | 0 |
| raw | V1 p=0 C=log P=wape Delta-Fixed | 37.5606 | 52.1771 | 26.9949 | 1187313.64 | 0 | 0 |
| clip_min_0 | V1 p=0 C=log P=wape Delta-Fixed | 37.5606 | 52.1771 | 26.9949 | 1187313.64 | 0 | 0 |
| raw | V1 p=0 C=log P=cost | 37.2832 | 52.0080 | 24.4694 | 1186912.21 | 0 | 0 |
| clip_min_0 | V1 p=0 C=log P=cost | 37.2832 | 52.0080 | 24.4694 | 1186912.21 | 0 | 0 |
| raw | V1 p=0 C=log P=cost Delta-Fixed | 37.5063 | 52.1532 | 26.4773 | 1187285.22 | 0 | 0 |
| clip_min_0 | V1 p=0 C=log P=cost Delta-Fixed | 37.5063 | 52.1532 | 26.4773 | 1187285.22 | 0 | 0 |
| raw | wlog1p-Online Raw [p=0 C=log] | 37.6637 | 52.2280 | 27.9629 | 1187394.08 | 0 | 0 |
| clip_min_0 | wlog1p-Online Raw [p=0 C=log] | 37.6637 | 52.2280 | 27.9629 | 1187394.08 | 0 | 0 |
| raw | wlog1p-Anchor Only [p=0 C=log] | 37.1401 | 52.1076 | 22.7318 | 1187609.78 | 0 | 0 |
| clip_min_0 | wlog1p-Anchor Only [p=0 C=log] | 37.1401 | 52.1076 | 22.7318 | 1187609.78 | 0 | 0 |
| raw | V1 p=0 C=wape P=log | 35.4375 | 49.6173 | 21.8146 | 1183940.18 | 0 | 0 |
| clip_min_0 | V1 p=0 C=wape P=log | 35.4375 | 49.6173 | 21.8146 | 1183940.18 | 0 | 0 |
| raw | V1 p=0 C=wape P=log Delta-Fixed | 35.3923 | 49.6107 | 21.3259 | 1183900.42 | 0 | 0 |
| clip_min_0 | V1 p=0 C=wape P=log Delta-Fixed | 35.3923 | 49.6107 | 21.3259 | 1183900.42 | 0 | 0 |
| raw | V1 p=0 C=wape P=wape | 35.4591 | 49.5776 | 22.1174 | 1183656.45 | 0 | 0 |
| clip_min_0 | V1 p=0 C=wape P=wape | 35.4591 | 49.5776 | 22.1174 | 1183656.45 | 0 | 0 |
| raw | V1 p=0 C=wape P=wape Delta-Fixed | 35.4992 | 49.5303 | 22.3993 | 1183410.11 | 0 | 0 |
| clip_min_0 | V1 p=0 C=wape P=wape Delta-Fixed | 35.4992 | 49.5303 | 22.3993 | 1183410.11 | 0 | 0 |
| raw | V1 p=0 C=wape P=cost | 35.7853 | 49.5794 | 25.2443 | 1183297.46 | 0 | 0 |
| clip_min_0 | V1 p=0 C=wape P=cost | 35.7853 | 49.5794 | 25.2443 | 1183297.46 | 0 | 0 |
| raw | V1 p=0 C=wape P=cost Delta-Fixed | 35.9152 | 49.5561 | 25.9137 | 1183056.84 | 0 | 0 |
| clip_min_0 | V1 p=0 C=wape P=cost Delta-Fixed | 35.9152 | 49.5561 | 25.9137 | 1183056.84 | 0 | 0 |
| raw | wlog1p-Online Raw [p=0 C=wape] | 35.9625 | 49.5714 | 26.2928 | 1183079.12 | 0 | 0 |
| clip_min_0 | wlog1p-Online Raw [p=0 C=wape] | 35.9625 | 49.5714 | 26.2928 | 1183079.12 | 0 | 0 |
| raw | wlog1p-Anchor Only [p=0 C=wape] | 35.3622 | 49.6623 | 20.9612 | 1184163.47 | 0 | 0 |
| clip_min_0 | wlog1p-Anchor Only [p=0 C=wape] | 35.3622 | 49.6623 | 20.9612 | 1184163.47 | 0 | 0 |
| raw | V1 p=0 C=cost P=log | 35.3675 | 48.5555 | 24.6017 | 1185445.39 | 40 | 0 |
| clip_min_0 | V1 p=0 C=cost P=log | 35.3675 | 48.5555 | 24.6017 | 1185445.39 | 40 | 0 |
| raw | V1 p=0 C=cost P=log Delta-Fixed | 35.8589 | 48.7003 | 27.1367 | 1186581.05 | 39 | 0 |
| clip_min_0 | V1 p=0 C=cost P=log Delta-Fixed | 35.8589 | 48.7003 | 27.1367 | 1186581.05 | 39 | 0 |
| raw | V1 p=0 C=cost P=wape | 34.9791 | 48.8275 | 20.6754 | 1187036.63 | 337 | 0 |
| clip_min_0 | V1 p=0 C=cost P=wape | 34.9791 | 48.8275 | 20.6754 | 1187036.63 | 337 | 0 |
| raw | V1 p=0 C=cost P=wape Delta-Fixed | 34.9791 | 48.8275 | 20.6754 | 1187036.63 | 337 | 0 |
| clip_min_0 | V1 p=0 C=cost P=wape Delta-Fixed | 34.9791 | 48.8275 | 20.6754 | 1187036.63 | 337 | 0 |
| raw | V1 p=0 C=cost P=cost | 35.1556 | 48.4342 | 22.8251 | 1184657.11 | 40 | 0 |
| clip_min_0 | V1 p=0 C=cost P=cost | 35.1555 | 48.4342 | 22.8251 | 1184657.11 | 40 | 0 |
| raw | V1 p=0 C=cost P=cost Delta-Fixed | 35.3940 | 48.5602 | 24.2415 | 1186002.23 | 39 | 0 |
| clip_min_0 | V1 p=0 C=cost P=cost Delta-Fixed | 35.3940 | 48.5602 | 24.2415 | 1186002.23 | 39 | 0 |
| raw | wlog1p-Online Raw [p=0 C=cost] | 35.9443 | 48.7389 | 27.6308 | 1186746.99 | 39 | 0 |
| clip_min_0 | wlog1p-Online Raw [p=0 C=cost] | 35.9443 | 48.7389 | 27.6308 | 1186746.99 | 39 | 0 |
| raw | wlog1p-Anchor Only [p=0 C=cost] | 34.9791 | 48.8275 | 20.6754 | 1187036.63 | 337 | 0 |
| clip_min_0 | wlog1p-Anchor Only [p=0 C=cost] | 34.9791 | 48.8275 | 20.6754 | 1187036.63 | 337 | 0 |
| raw | wlog1p-Offline Ridge [p=0.5] | 35.0408 | 48.9350 | 21.0116 | 1187736.46 | 3 | 0 |
| clip_min_0 | wlog1p-Offline Ridge [p=0.5] | 35.0408 | 48.9350 | 21.0116 | 1187736.46 | 3 | 0 |
| raw | wlog1p-Damped EMA [p=0.5] | 34.9471 | 48.6346 | 20.2636 | 1187417.34 | 124 | 0 |
| clip_min_0 | wlog1p-Damped EMA [p=0.5] | 34.9471 | 48.6346 | 20.2636 | 1187417.34 | 124 | 0 |
| raw | wlog1p-RLS-FF [p=0.5] | 36.0531 | 49.4343 | 25.5620 | 1189288.42 | 136 | 0 |
| clip_min_0 | wlog1p-RLS-FF [p=0.5] | 36.0531 | 49.4342 | 25.5619 | 1189288.37 | 136 | 0 |
| raw | V2 p=0.5 C=log P=log | 35.1700 | 48.8485 | 21.3787 | 1181524.03 | 11 | 0 |
| clip_min_0 | V2 p=0.5 C=log P=log | 35.1700 | 48.8485 | 21.3787 | 1181524.03 | 11 | 0 |
| raw | V2 p=0.5 C=log P=log Delta-Fixed | 35.2410 | 48.7859 | 21.6881 | 1181235.86 | 11 | 0 |
| clip_min_0 | V2 p=0.5 C=log P=log Delta-Fixed | 35.2410 | 48.7859 | 21.6881 | 1181235.86 | 11 | 0 |
| raw | V3 p=0.5 C=log P=wape | 35.3196 | 48.7562 | 22.4904 | 1181005.62 | 13 | 0 |
| clip_min_0 | V3 p=0.5 C=log P=wape | 35.3196 | 48.7562 | 22.4904 | 1181005.62 | 13 | 0 |
| raw | V3 p=0.5 C=log P=wape Delta-Fixed | 35.5729 | 48.8604 | 23.8491 | 1181645.93 | 12 | 0 |
| clip_min_0 | V3 p=0.5 C=log P=wape Delta-Fixed | 35.5729 | 48.8604 | 23.8491 | 1181645.93 | 12 | 0 |
| raw | V3 p=0.5 C=log P=cost | 35.2502 | 48.7394 | 21.9701 | 1180981.25 | 13 | 0 |
| clip_min_0 | V3 p=0.5 C=log P=cost | 35.2502 | 48.7394 | 21.9701 | 1180981.25 | 13 | 0 |
| raw | V3 p=0.5 C=log P=cost Delta-Fixed | 35.3668 | 48.7988 | 22.5122 | 1181343.14 | 11 | 0 |
| clip_min_0 | V3 p=0.5 C=log P=cost Delta-Fixed | 35.3668 | 48.7988 | 22.5122 | 1181343.14 | 11 | 0 |
| raw | wlog1p-Online Raw [p=0.5 C=log] | 35.6400 | 48.8875 | 24.2785 | 1181767.97 | 12 | 0 |
| clip_min_0 | wlog1p-Online Raw [p=0.5 C=log] | 35.6400 | 48.8875 | 24.2785 | 1181767.97 | 12 | 0 |
| raw | wlog1p-Anchor Only [p=0.5 C=log] | 35.0594 | 48.8479 | 20.4533 | 1181307.83 | 12 | 0 |
| clip_min_0 | wlog1p-Anchor Only [p=0.5 C=log] | 35.0594 | 48.8478 | 20.4533 | 1181307.83 | 12 | 0 |
| raw | V3 p=0.5 C=wape P=log | 34.9968 | 48.6817 | 21.2154 | 1183468.52 | 10 | 0 |
| clip_min_0 | V3 p=0.5 C=wape P=log | 34.9968 | 48.6817 | 21.2154 | 1183468.52 | 10 | 0 |
| raw | V3 p=0.5 C=wape P=log Delta-Fixed | 34.9154 | 48.7193 | 20.5399 | 1183683.59 | 12 | 0 |
| clip_min_0 | V3 p=0.5 C=wape P=log Delta-Fixed | 34.9154 | 48.7193 | 20.5399 | 1183683.59 | 12 | 0 |
| raw | V3 p=0.5 C=wape P=wape | 35.0303 | 48.6544 | 21.4611 | 1183267.16 | 9 | 0 |
| clip_min_0 | V3 p=0.5 C=wape P=wape | 35.0303 | 48.6544 | 21.4611 | 1183267.16 | 9 | 0 |
| raw | V3 p=0.5 C=wape P=wape Delta-Fixed | 35.0807 | 48.6094 | 21.5197 | 1183203.16 | 9 | 0 |
| clip_min_0 | V3 p=0.5 C=wape P=wape Delta-Fixed | 35.0807 | 48.6094 | 21.5197 | 1183203.16 | 9 | 0 |
| raw | V3 p=0.5 C=wape P=cost | 34.9968 | 48.6817 | 21.2154 | 1183468.52 | 10 | 0 |
| clip_min_0 | V3 p=0.5 C=wape P=cost | 34.9968 | 48.6817 | 21.2154 | 1183468.52 | 10 | 0 |
| raw | V3 p=0.5 C=wape P=cost Delta-Fixed | 35.0409 | 48.6219 | 21.2982 | 1183269.33 | 9 | 0 |
| clip_min_0 | V3 p=0.5 C=wape P=cost Delta-Fixed | 35.0408 | 48.6219 | 21.2982 | 1183269.33 | 9 | 0 |
| raw | wlog1p-Online Raw [p=0.5 C=wape] | 35.4835 | 48.6430 | 23.6271 | 1183164.72 | 9 | 0 |
| clip_min_0 | wlog1p-Online Raw [p=0.5 C=wape] | 35.4835 | 48.6429 | 23.6271 | 1183164.72 | 9 | 0 |
| raw | wlog1p-Anchor Only [p=0.5 C=wape] | 34.9154 | 48.7193 | 20.5399 | 1183683.59 | 12 | 0 |
| clip_min_0 | wlog1p-Anchor Only [p=0.5 C=wape] | 34.9154 | 48.7193 | 20.5399 | 1183683.59 | 12 | 0 |
| raw | V3 p=0.5 C=cost P=log | 34.9968 | 48.6817 | 21.2154 | 1183468.52 | 10 | 0 |
| clip_min_0 | V3 p=0.5 C=cost P=log | 34.9968 | 48.6817 | 21.2154 | 1183468.52 | 10 | 0 |
| raw | V3 p=0.5 C=cost P=log Delta-Fixed | 34.9154 | 48.7193 | 20.5399 | 1183683.59 | 12 | 0 |
| clip_min_0 | V3 p=0.5 C=cost P=log Delta-Fixed | 34.9154 | 48.7193 | 20.5399 | 1183683.59 | 12 | 0 |
| raw | V3 p=0.5 C=cost P=wape | 35.0303 | 48.6544 | 21.4611 | 1183267.16 | 9 | 0 |
| clip_min_0 | V3 p=0.5 C=cost P=wape | 35.0303 | 48.6544 | 21.4611 | 1183267.16 | 9 | 0 |
| raw | V3 p=0.5 C=cost P=wape Delta-Fixed | 35.0807 | 48.6094 | 21.5197 | 1183203.16 | 9 | 0 |
| clip_min_0 | V3 p=0.5 C=cost P=wape Delta-Fixed | 35.0807 | 48.6094 | 21.5197 | 1183203.16 | 9 | 0 |
| raw | V3 p=0.5 C=cost P=cost | 34.9968 | 48.6817 | 21.2154 | 1183468.52 | 10 | 0 |
| clip_min_0 | V3 p=0.5 C=cost P=cost | 34.9968 | 48.6817 | 21.2154 | 1183468.52 | 10 | 0 |
| raw | V3 p=0.5 C=cost P=cost Delta-Fixed | 35.0409 | 48.6219 | 21.2982 | 1183269.33 | 9 | 0 |
| clip_min_0 | V3 p=0.5 C=cost P=cost Delta-Fixed | 35.0408 | 48.6219 | 21.2982 | 1183269.33 | 9 | 0 |
| raw | wlog1p-Online Raw [p=0.5 C=cost] | 35.4835 | 48.6430 | 23.6271 | 1183164.72 | 9 | 0 |
| clip_min_0 | wlog1p-Online Raw [p=0.5 C=cost] | 35.4835 | 48.6429 | 23.6271 | 1183164.72 | 9 | 0 |
| raw | wlog1p-Anchor Only [p=0.5 C=cost] | 34.9154 | 48.7193 | 20.5399 | 1183683.59 | 12 | 0 |
| clip_min_0 | wlog1p-Anchor Only [p=0.5 C=cost] | 34.9154 | 48.7193 | 20.5399 | 1183683.59 | 12 | 0 |
| raw | wlog1p-Offline Ridge [p=1] | 35.0682 | 49.2765 | 20.4722 | 1188576.27 | 220 | 0 |
| clip_min_0 | wlog1p-Offline Ridge [p=1] | 35.0682 | 49.2765 | 20.4722 | 1188576.26 | 220 | 0 |
| raw | wlog1p-Damped EMA [p=1] | 34.9589 | 48.6706 | 20.1028 | 1187890.79 | 122 | 0 |
| clip_min_0 | wlog1p-Damped EMA [p=1] | 34.9589 | 48.6706 | 20.1027 | 1187890.79 | 122 | 0 |
| raw | wlog1p-RLS-FF [p=1] | 36.2415 | 49.6153 | 28.7344 | 1190519.92 | 197 | 0 |
| clip_min_0 | wlog1p-RLS-FF [p=1] | 36.2414 | 49.6151 | 28.7343 | 1190519.86 | 197 | 0 |
| raw | V2 p=1 C=log P=log | 35.5684 | 49.2561 | 22.0439 | 1184286.89 | 15 | 0 |
| clip_min_0 | V2 p=1 C=log P=log | 35.5684 | 49.2561 | 22.0439 | 1184286.88 | 15 | 0 |
| raw | V2 p=1 C=log P=log Delta-Fixed | 35.6955 | 49.3335 | 22.4499 | 1184658.23 | 12 | 0 |
| clip_min_0 | V2 p=1 C=log P=log Delta-Fixed | 35.6955 | 49.3335 | 22.4499 | 1184658.22 | 12 | 0 |
| raw | V3 p=1 C=log P=wape | 35.7163 | 49.2682 | 22.9998 | 1184104.43 | 12 | 0 |
| clip_min_0 | V3 p=1 C=log P=wape | 35.7163 | 49.2681 | 22.9998 | 1184104.43 | 12 | 0 |
| raw | V3 p=1 C=log P=wape Delta-Fixed | 36.0129 | 49.3989 | 24.1449 | 1184882.04 | 10 | 0 |
| clip_min_0 | V3 p=1 C=log P=wape Delta-Fixed | 36.0129 | 49.3989 | 24.1449 | 1184882.03 | 10 | 0 |
| raw | V3 p=1 C=log P=cost | 35.5684 | 49.2561 | 22.0439 | 1184286.89 | 15 | 0 |
| clip_min_0 | V3 p=1 C=log P=cost | 35.5684 | 49.2561 | 22.0439 | 1184286.88 | 15 | 0 |
| raw | V3 p=1 C=log P=cost Delta-Fixed | 35.7831 | 49.3396 | 22.9433 | 1184674.36 | 10 | 0 |
| clip_min_0 | V3 p=1 C=log P=cost Delta-Fixed | 35.7831 | 49.3396 | 22.9433 | 1184674.35 | 10 | 0 |
| raw | wlog1p-Online Raw [p=1 C=log] | 36.0228 | 49.4024 | 24.1952 | 1184894.99 | 10 | 0 |
| clip_min_0 | wlog1p-Online Raw [p=1 C=log] | 36.0228 | 49.4024 | 24.1952 | 1184894.99 | 10 | 0 |
| raw | wlog1p-Anchor Only [p=1 C=log] | 35.4314 | 49.5135 | 20.6009 | 1185260.54 | 23 | 0 |
| clip_min_0 | wlog1p-Anchor Only [p=1 C=log] | 35.4314 | 49.5135 | 20.6009 | 1185260.54 | 23 | 0 |
| raw | V3 p=1 C=wape P=log | 35.0019 | 48.5196 | 21.0307 | 1185796.41 | 23 | 0 |
| clip_min_0 | V3 p=1 C=wape P=log | 35.0019 | 48.5196 | 21.0307 | 1185796.41 | 23 | 0 |
| raw | V3 p=1 C=wape P=log Delta-Fixed | 34.9791 | 48.8275 | 20.6754 | 1187036.63 | 337 | 0 |
| clip_min_0 | V3 p=1 C=wape P=log Delta-Fixed | 34.9791 | 48.8275 | 20.6754 | 1187036.63 | 337 | 0 |
| raw | V3 p=1 C=wape P=wape | 34.9791 | 48.8275 | 20.6754 | 1187036.63 | 337 | 0 |
| clip_min_0 | V3 p=1 C=wape P=wape | 34.9791 | 48.8275 | 20.6754 | 1187036.63 | 337 | 0 |
| raw | V3 p=1 C=wape P=wape Delta-Fixed | 34.9791 | 48.8275 | 20.6754 | 1187036.63 | 337 | 0 |
| clip_min_0 | V3 p=1 C=wape P=wape Delta-Fixed | 34.9791 | 48.8275 | 20.6754 | 1187036.63 | 337 | 0 |
| raw | V3 p=1 C=wape P=cost | 35.0019 | 48.5196 | 21.0307 | 1185796.41 | 23 | 0 |
| clip_min_0 | V3 p=1 C=wape P=cost | 35.0019 | 48.5196 | 21.0307 | 1185796.41 | 23 | 0 |
| raw | V3 p=1 C=wape P=cost Delta-Fixed | 35.0135 | 48.6586 | 21.0268 | 1186603.84 | 21 | 0 |
| clip_min_0 | V3 p=1 C=wape P=cost Delta-Fixed | 35.0135 | 48.6586 | 21.0268 | 1186603.84 | 21 | 0 |
| raw | wlog1p-Online Raw [p=1 C=wape] | 35.5620 | 48.4626 | 22.9193 | 1186618.95 | 21 | 0 |
| clip_min_0 | wlog1p-Online Raw [p=1 C=wape] | 35.5620 | 48.4626 | 22.9193 | 1186618.95 | 21 | 0 |
| raw | wlog1p-Anchor Only [p=1 C=wape] | 34.9791 | 48.8275 | 20.6754 | 1187036.63 | 337 | 0 |
| clip_min_0 | wlog1p-Anchor Only [p=1 C=wape] | 34.9791 | 48.8275 | 20.6754 | 1187036.63 | 337 | 0 |
| raw | V3 p=1 C=cost P=log | 35.0019 | 48.5196 | 21.0307 | 1185796.41 | 23 | 0 |
| clip_min_0 | V3 p=1 C=cost P=log | 35.0019 | 48.5196 | 21.0307 | 1185796.41 | 23 | 0 |
| raw | V3 p=1 C=cost P=log Delta-Fixed | 34.9791 | 48.8275 | 20.6754 | 1187036.63 | 337 | 0 |
| clip_min_0 | V3 p=1 C=cost P=log Delta-Fixed | 34.9791 | 48.8275 | 20.6754 | 1187036.63 | 337 | 0 |
| raw | V3 p=1 C=cost P=wape | 34.9791 | 48.8275 | 20.6754 | 1187036.63 | 337 | 0 |
| clip_min_0 | V3 p=1 C=cost P=wape | 34.9791 | 48.8275 | 20.6754 | 1187036.63 | 337 | 0 |
| raw | V3 p=1 C=cost P=wape Delta-Fixed | 34.9791 | 48.8275 | 20.6754 | 1187036.63 | 337 | 0 |
| clip_min_0 | V3 p=1 C=cost P=wape Delta-Fixed | 34.9791 | 48.8275 | 20.6754 | 1187036.63 | 337 | 0 |
| raw | V3 p=1 C=cost P=cost | 35.0019 | 48.5196 | 21.0307 | 1185796.41 | 23 | 0 |
| clip_min_0 | V3 p=1 C=cost P=cost | 35.0019 | 48.5196 | 21.0307 | 1185796.41 | 23 | 0 |
| raw | V3 p=1 C=cost P=cost Delta-Fixed | 35.0135 | 48.6586 | 21.0268 | 1186603.84 | 21 | 0 |
| clip_min_0 | V3 p=1 C=cost P=cost Delta-Fixed | 35.0135 | 48.6586 | 21.0268 | 1186603.84 | 21 | 0 |
| raw | wlog1p-Online Raw [p=1 C=cost] | 35.5620 | 48.4626 | 22.9193 | 1186618.95 | 21 | 0 |
| clip_min_0 | wlog1p-Online Raw [p=1 C=cost] | 35.5620 | 48.4626 | 22.9193 | 1186618.95 | 21 | 0 |
| raw | wlog1p-Anchor Only [p=1 C=cost] | 34.9791 | 48.8275 | 20.6754 | 1187036.63 | 337 | 0 |
| clip_min_0 | wlog1p-Anchor Only [p=1 C=cost] | 34.9791 | 48.8275 | 20.6754 | 1187036.63 | 337 | 0 |

## 1h__chronos__H24

| 口径 | 方法 | Overall WAPE % | Official AsymCost % | Post-Promo WAPE % | Physical MSE | Raw 负值数 | 非有限值数 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| raw | Base | 35.0316 | 47.9206 | 19.9504 | 1210068.39 | 14 | 0 |
| clip_min_0 | Base | 35.0311 | 47.9199 | 19.9500 | 1210068.12 | 14 | 0 |
| raw | Linear AP-DRC | 40.5914 | 52.3644 | 32.2639 | 1206755.60 | 179 | 0 |
| clip_min_0 | Linear AP-DRC | 40.5198 | 52.2569 | 32.2639 | 1206602.29 | 179 | 0 |
| raw | log1p-Offline Ridge | 35.2064 | 48.6752 | 19.7611 | 1218089.74 | 14 | 0 |
| clip_min_0 | log1p-Offline Ridge | 35.2064 | 48.6752 | 19.7611 | 1218089.74 | 14 | 0 |
| raw | log1p-AP-DRC | 35.2683 | 48.0572 | 20.5331 | 1212932.33 | 12 | 0 |
| clip_min_0 | log1p-AP-DRC | 35.2683 | 48.0572 | 20.5331 | 1212932.32 | 12 | 0 |
| raw | log1p-Delta-Fixed | 35.3155 | 48.0853 | 20.9720 | 1212917.85 | 12 | 0 |
| clip_min_0 | log1p-Delta-Fixed | 35.3155 | 48.0853 | 20.9720 | 1212917.85 | 12 | 0 |
| raw | V0 p=0 C=log P=log | 35.2683 | 48.0572 | 20.5331 | 1212932.33 | 12 | 0 |
| clip_min_0 | V0 p=0 C=log P=log | 35.2683 | 48.0572 | 20.5331 | 1212932.32 | 12 | 0 |
| raw | V0 p=0 C=log P=log Delta-Fixed | 35.3155 | 48.0853 | 20.9720 | 1212917.85 | 12 | 0 |
| clip_min_0 | V0 p=0 C=log P=log Delta-Fixed | 35.3155 | 48.0853 | 20.9720 | 1212917.85 | 12 | 0 |
| raw | V1 p=0 C=log P=wape | 35.2683 | 48.0572 | 20.5331 | 1212932.33 | 12 | 0 |
| clip_min_0 | V1 p=0 C=log P=wape | 35.2683 | 48.0572 | 20.5331 | 1212932.32 | 12 | 0 |
| raw | V1 p=0 C=log P=wape Delta-Fixed | 35.3458 | 48.0891 | 21.2308 | 1213169.19 | 12 | 0 |
| clip_min_0 | V1 p=0 C=log P=wape Delta-Fixed | 35.3458 | 48.0891 | 21.2308 | 1213169.19 | 12 | 0 |
| raw | V1 p=0 C=log P=cost | 35.2683 | 48.0572 | 20.5331 | 1212932.33 | 12 | 0 |
| clip_min_0 | V1 p=0 C=log P=cost | 35.2683 | 48.0572 | 20.5331 | 1212932.32 | 12 | 0 |
| raw | V1 p=0 C=log P=cost Delta-Fixed | 35.2980 | 48.0846 | 20.8186 | 1212764.18 | 12 | 0 |
| clip_min_0 | V1 p=0 C=log P=cost Delta-Fixed | 35.2980 | 48.0846 | 20.8186 | 1212764.18 | 12 | 0 |
| raw | wlog1p-Online Raw [p=0 C=log] | 35.4284 | 48.1107 | 21.9045 | 1213793.54 | 12 | 0 |
| clip_min_0 | wlog1p-Online Raw [p=0 C=log] | 35.4284 | 48.1106 | 21.9045 | 1213793.53 | 12 | 0 |
| raw | wlog1p-Anchor Only [p=0 C=log] | 35.1669 | 48.2013 | 19.4283 | 1210924.02 | 12 | 0 |
| clip_min_0 | wlog1p-Anchor Only [p=0 C=log] | 35.1669 | 48.2013 | 19.4282 | 1210924.02 | 12 | 0 |
| raw | V1 p=0 C=wape P=log | 35.0513 | 47.9622 | 20.0590 | 1210621.29 | 12 | 0 |
| clip_min_0 | V1 p=0 C=wape P=log | 35.0513 | 47.9621 | 20.0590 | 1210621.29 | 12 | 0 |
| raw | V1 p=0 C=wape P=log Delta-Fixed | 35.0970 | 47.9713 | 20.2348 | 1210806.46 | 12 | 0 |
| clip_min_0 | V1 p=0 C=wape P=log Delta-Fixed | 35.0970 | 47.9713 | 20.2348 | 1210806.46 | 12 | 0 |
| raw | V1 p=0 C=wape P=wape | 35.0513 | 47.9622 | 20.0590 | 1210621.29 | 12 | 0 |
| clip_min_0 | V1 p=0 C=wape P=wape | 35.0513 | 47.9621 | 20.0590 | 1210621.29 | 12 | 0 |
| raw | V1 p=0 C=wape P=wape Delta-Fixed | 35.0943 | 47.9697 | 20.2204 | 1210790.51 | 12 | 0 |
| clip_min_0 | V1 p=0 C=wape P=wape Delta-Fixed | 35.0943 | 47.9697 | 20.2204 | 1210790.51 | 12 | 0 |
| raw | V1 p=0 C=wape P=cost | 34.9665 | 47.9060 | 19.6075 | 1210014.91 | 12 | 0 |
| clip_min_0 | V1 p=0 C=wape P=cost | 34.9665 | 47.9060 | 19.6075 | 1210014.91 | 12 | 0 |
| raw | V1 p=0 C=wape P=cost Delta-Fixed | 34.9665 | 47.9060 | 19.6075 | 1210014.91 | 12 | 0 |
| clip_min_0 | V1 p=0 C=wape P=cost Delta-Fixed | 34.9665 | 47.9060 | 19.6075 | 1210014.91 | 12 | 0 |
| raw | wlog1p-Online Raw [p=0 C=wape] | 35.2312 | 48.0595 | 20.9743 | 1211577.13 | 12 | 0 |
| clip_min_0 | wlog1p-Online Raw [p=0 C=wape] | 35.2312 | 48.0595 | 20.9743 | 1211577.13 | 12 | 0 |
| raw | wlog1p-Anchor Only [p=0 C=wape] | 34.9665 | 47.9060 | 19.6075 | 1210014.91 | 12 | 0 |
| clip_min_0 | wlog1p-Anchor Only [p=0 C=wape] | 34.9665 | 47.9060 | 19.6075 | 1210014.91 | 12 | 0 |
| raw | V1 p=0 C=cost P=log | 35.2683 | 48.0572 | 20.5331 | 1212932.33 | 12 | 0 |
| clip_min_0 | V1 p=0 C=cost P=log | 35.2683 | 48.0572 | 20.5331 | 1212932.32 | 12 | 0 |
| raw | V1 p=0 C=cost P=log Delta-Fixed | 35.3155 | 48.0853 | 20.9720 | 1212917.85 | 12 | 0 |
| clip_min_0 | V1 p=0 C=cost P=log Delta-Fixed | 35.3155 | 48.0853 | 20.9720 | 1212917.85 | 12 | 0 |
| raw | V1 p=0 C=cost P=wape | 35.2683 | 48.0572 | 20.5331 | 1212932.33 | 12 | 0 |
| clip_min_0 | V1 p=0 C=cost P=wape | 35.2683 | 48.0572 | 20.5331 | 1212932.32 | 12 | 0 |
| raw | V1 p=0 C=cost P=wape Delta-Fixed | 35.3458 | 48.0891 | 21.2308 | 1213169.19 | 12 | 0 |
| clip_min_0 | V1 p=0 C=cost P=wape Delta-Fixed | 35.3458 | 48.0891 | 21.2308 | 1213169.19 | 12 | 0 |
| raw | V1 p=0 C=cost P=cost | 35.2683 | 48.0572 | 20.5331 | 1212932.33 | 12 | 0 |
| clip_min_0 | V1 p=0 C=cost P=cost | 35.2683 | 48.0572 | 20.5331 | 1212932.32 | 12 | 0 |
| raw | V1 p=0 C=cost P=cost Delta-Fixed | 35.2980 | 48.0846 | 20.8186 | 1212764.18 | 12 | 0 |
| clip_min_0 | V1 p=0 C=cost P=cost Delta-Fixed | 35.2980 | 48.0846 | 20.8186 | 1212764.18 | 12 | 0 |
| raw | wlog1p-Online Raw [p=0 C=cost] | 35.4284 | 48.1107 | 21.9045 | 1213793.54 | 12 | 0 |
| clip_min_0 | wlog1p-Online Raw [p=0 C=cost] | 35.4284 | 48.1106 | 21.9045 | 1213793.53 | 12 | 0 |
| raw | wlog1p-Anchor Only [p=0 C=cost] | 35.1669 | 48.2013 | 19.4283 | 1210924.02 | 12 | 0 |
| clip_min_0 | wlog1p-Anchor Only [p=0 C=cost] | 35.1669 | 48.2013 | 19.4282 | 1210924.02 | 12 | 0 |
| raw | wlog1p-Offline Ridge [p=0.5] | 35.0154 | 48.3247 | 19.9707 | 1213539.83 | 14 | 0 |
| clip_min_0 | wlog1p-Offline Ridge [p=0.5] | 35.0154 | 48.3247 | 19.9707 | 1213539.83 | 14 | 0 |
| raw | wlog1p-Damped EMA [p=0.5] | 35.0311 | 47.9199 | 19.9500 | 1210068.13 | 14 | 0 |
| clip_min_0 | wlog1p-Damped EMA [p=0.5] | 35.0311 | 47.9199 | 19.9500 | 1210068.13 | 14 | 0 |
| raw | wlog1p-RLS-FF [p=0.5] | 38.4610 | 53.1104 | 26.3254 | 1234017.41 | 0 | 0 |
| clip_min_0 | wlog1p-RLS-FF [p=0.5] | 38.4610 | 53.1104 | 26.3254 | 1234017.41 | 0 | 0 |
| raw | V2 p=0.5 C=log P=log | 35.1299 | 48.2251 | 19.7839 | 1210072.04 | 12 | 0 |
| clip_min_0 | V2 p=0.5 C=log P=log | 35.1298 | 48.2251 | 19.7838 | 1210072.03 | 12 | 0 |
| raw | V2 p=0.5 C=log P=log Delta-Fixed | 35.4553 | 48.8139 | 20.1829 | 1212407.64 | 12 | 0 |
| clip_min_0 | V2 p=0.5 C=log P=log Delta-Fixed | 35.4553 | 48.8138 | 20.1829 | 1212407.64 | 12 | 0 |
| raw | V3 p=0.5 C=log P=wape | 35.1299 | 48.2251 | 19.7839 | 1210072.04 | 12 | 0 |
| clip_min_0 | V3 p=0.5 C=log P=wape | 35.1298 | 48.2251 | 19.7838 | 1210072.03 | 12 | 0 |
| raw | V3 p=0.5 C=log P=wape Delta-Fixed | 35.4322 | 48.7782 | 20.1441 | 1212212.53 | 12 | 0 |
| clip_min_0 | V3 p=0.5 C=log P=wape Delta-Fixed | 35.4322 | 48.7782 | 20.1441 | 1212212.53 | 12 | 0 |
| raw | V3 p=0.5 C=log P=cost | 35.1299 | 48.2251 | 19.7839 | 1210072.04 | 12 | 0 |
| clip_min_0 | V3 p=0.5 C=log P=cost | 35.1298 | 48.2251 | 19.7838 | 1210072.03 | 12 | 0 |
| raw | V3 p=0.5 C=log P=cost Delta-Fixed | 35.1907 | 48.3870 | 19.7250 | 1209810.24 | 12 | 0 |
| clip_min_0 | V3 p=0.5 C=log P=cost Delta-Fixed | 35.1907 | 48.3870 | 19.7250 | 1209810.24 | 12 | 0 |
| raw | wlog1p-Online Raw [p=0.5 C=log] | 35.5536 | 48.9635 | 20.3457 | 1213195.97 | 12 | 0 |
| clip_min_0 | wlog1p-Online Raw [p=0.5 C=log] | 35.5536 | 48.9635 | 20.3457 | 1213195.97 | 12 | 0 |
| raw | wlog1p-Anchor Only [p=0.5 C=log] | 35.0280 | 48.0644 | 19.3571 | 1207019.32 | 12 | 0 |
| clip_min_0 | wlog1p-Anchor Only [p=0.5 C=log] | 35.0280 | 48.0644 | 19.3571 | 1207019.32 | 12 | 0 |
| raw | V3 p=0.5 C=wape P=log | 35.1299 | 48.2251 | 19.7839 | 1210072.04 | 12 | 0 |
| clip_min_0 | V3 p=0.5 C=wape P=log | 35.1298 | 48.2251 | 19.7838 | 1210072.03 | 12 | 0 |
| raw | V3 p=0.5 C=wape P=log Delta-Fixed | 35.4553 | 48.8139 | 20.1829 | 1212407.64 | 12 | 0 |
| clip_min_0 | V3 p=0.5 C=wape P=log Delta-Fixed | 35.4553 | 48.8138 | 20.1829 | 1212407.64 | 12 | 0 |
| raw | V3 p=0.5 C=wape P=wape | 35.1299 | 48.2251 | 19.7839 | 1210072.04 | 12 | 0 |
| clip_min_0 | V3 p=0.5 C=wape P=wape | 35.1298 | 48.2251 | 19.7838 | 1210072.03 | 12 | 0 |
| raw | V3 p=0.5 C=wape P=wape Delta-Fixed | 35.4322 | 48.7782 | 20.1441 | 1212212.53 | 12 | 0 |
| clip_min_0 | V3 p=0.5 C=wape P=wape Delta-Fixed | 35.4322 | 48.7782 | 20.1441 | 1212212.53 | 12 | 0 |
| raw | V3 p=0.5 C=wape P=cost | 35.1299 | 48.2251 | 19.7839 | 1210072.04 | 12 | 0 |
| clip_min_0 | V3 p=0.5 C=wape P=cost | 35.1298 | 48.2251 | 19.7838 | 1210072.03 | 12 | 0 |
| raw | V3 p=0.5 C=wape P=cost Delta-Fixed | 35.1907 | 48.3870 | 19.7250 | 1209810.24 | 12 | 0 |
| clip_min_0 | V3 p=0.5 C=wape P=cost Delta-Fixed | 35.1907 | 48.3870 | 19.7250 | 1209810.24 | 12 | 0 |
| raw | wlog1p-Online Raw [p=0.5 C=wape] | 35.5536 | 48.9635 | 20.3457 | 1213195.97 | 12 | 0 |
| clip_min_0 | wlog1p-Online Raw [p=0.5 C=wape] | 35.5536 | 48.9635 | 20.3457 | 1213195.97 | 12 | 0 |
| raw | wlog1p-Anchor Only [p=0.5 C=wape] | 35.0280 | 48.0644 | 19.3571 | 1207019.32 | 12 | 0 |
| clip_min_0 | wlog1p-Anchor Only [p=0.5 C=wape] | 35.0280 | 48.0644 | 19.3571 | 1207019.32 | 12 | 0 |
| raw | V3 p=0.5 C=cost P=log | 35.1299 | 48.2251 | 19.7839 | 1210072.04 | 12 | 0 |
| clip_min_0 | V3 p=0.5 C=cost P=log | 35.1298 | 48.2251 | 19.7838 | 1210072.03 | 12 | 0 |
| raw | V3 p=0.5 C=cost P=log Delta-Fixed | 35.4553 | 48.8139 | 20.1829 | 1212407.64 | 12 | 0 |
| clip_min_0 | V3 p=0.5 C=cost P=log Delta-Fixed | 35.4553 | 48.8138 | 20.1829 | 1212407.64 | 12 | 0 |
| raw | V3 p=0.5 C=cost P=wape | 35.1299 | 48.2251 | 19.7839 | 1210072.04 | 12 | 0 |
| clip_min_0 | V3 p=0.5 C=cost P=wape | 35.1298 | 48.2251 | 19.7838 | 1210072.03 | 12 | 0 |
| raw | V3 p=0.5 C=cost P=wape Delta-Fixed | 35.4322 | 48.7782 | 20.1441 | 1212212.53 | 12 | 0 |
| clip_min_0 | V3 p=0.5 C=cost P=wape Delta-Fixed | 35.4322 | 48.7782 | 20.1441 | 1212212.53 | 12 | 0 |
| raw | V3 p=0.5 C=cost P=cost | 35.1299 | 48.2251 | 19.7839 | 1210072.04 | 12 | 0 |
| clip_min_0 | V3 p=0.5 C=cost P=cost | 35.1298 | 48.2251 | 19.7838 | 1210072.03 | 12 | 0 |
| raw | V3 p=0.5 C=cost P=cost Delta-Fixed | 35.1907 | 48.3870 | 19.7250 | 1209810.24 | 12 | 0 |
| clip_min_0 | V3 p=0.5 C=cost P=cost Delta-Fixed | 35.1907 | 48.3870 | 19.7250 | 1209810.24 | 12 | 0 |
| raw | wlog1p-Online Raw [p=0.5 C=cost] | 35.5536 | 48.9635 | 20.3457 | 1213195.97 | 12 | 0 |
| clip_min_0 | wlog1p-Online Raw [p=0.5 C=cost] | 35.5536 | 48.9635 | 20.3457 | 1213195.97 | 12 | 0 |
| raw | wlog1p-Anchor Only [p=0.5 C=cost] | 35.0280 | 48.0644 | 19.3571 | 1207019.32 | 12 | 0 |
| clip_min_0 | wlog1p-Anchor Only [p=0.5 C=cost] | 35.0280 | 48.0644 | 19.3571 | 1207019.32 | 12 | 0 |
| raw | wlog1p-Offline Ridge [p=1] | 34.9775 | 48.5508 | 21.3726 | 1200214.97 | 2 | 0 |
| clip_min_0 | wlog1p-Offline Ridge [p=1] | 34.9775 | 48.5508 | 21.3726 | 1200214.97 | 2 | 0 |
| raw | wlog1p-Damped EMA [p=1] | 35.0311 | 47.9199 | 19.9500 | 1210068.13 | 14 | 0 |
| clip_min_0 | wlog1p-Damped EMA [p=1] | 35.0311 | 47.9199 | 19.9500 | 1210068.13 | 14 | 0 |
| raw | wlog1p-RLS-FF [p=1] | 44.7922 | 60.4161 | 32.7613 | 1241053.32 | 0 | 0 |
| clip_min_0 | wlog1p-RLS-FF [p=1] | 44.7922 | 60.4161 | 32.7613 | 1241053.32 | 0 | 0 |
| raw | V2 p=1 C=log P=log | 34.9487 | 48.1378 | 20.4281 | 1203209.35 | 2 | 0 |
| clip_min_0 | V2 p=1 C=log P=log | 34.9487 | 48.1378 | 20.4281 | 1203209.35 | 2 | 0 |
| raw | V2 p=1 C=log P=log Delta-Fixed | 36.3095 | 50.4917 | 20.3151 | 1208642.42 | 2 | 0 |
| clip_min_0 | V2 p=1 C=log P=log Delta-Fixed | 36.3095 | 50.4917 | 20.3151 | 1208642.42 | 2 | 0 |
| raw | V3 p=1 C=log P=wape | 34.9487 | 48.1378 | 20.4281 | 1203209.35 | 2 | 0 |
| clip_min_0 | V3 p=1 C=log P=wape | 34.9487 | 48.1378 | 20.4281 | 1203209.35 | 2 | 0 |
| raw | V3 p=1 C=log P=wape Delta-Fixed | 35.4619 | 49.1628 | 20.1545 | 1205145.78 | 2 | 0 |
| clip_min_0 | V3 p=1 C=log P=wape Delta-Fixed | 35.4619 | 49.1628 | 20.1545 | 1205145.77 | 2 | 0 |
| raw | V3 p=1 C=log P=cost | 34.7768 | 47.8380 | 19.9450 | 1200047.87 | 2 | 0 |
| clip_min_0 | V3 p=1 C=log P=cost | 34.7768 | 47.8380 | 19.9450 | 1200047.87 | 2 | 0 |
| raw | V3 p=1 C=log P=cost Delta-Fixed | 34.7768 | 47.8380 | 19.9450 | 1200047.87 | 2 | 0 |
| clip_min_0 | V3 p=1 C=log P=cost Delta-Fixed | 34.7768 | 47.8380 | 19.9450 | 1200047.87 | 2 | 0 |
| raw | wlog1p-Online Raw [p=1 C=log] | 39.1400 | 54.7103 | 20.9373 | 1219530.26 | 2 | 0 |
| clip_min_0 | wlog1p-Online Raw [p=1 C=log] | 39.1400 | 54.7103 | 20.9373 | 1219530.26 | 2 | 0 |
| raw | wlog1p-Anchor Only [p=1 C=log] | 34.7768 | 47.8380 | 19.9450 | 1200047.87 | 2 | 0 |
| clip_min_0 | wlog1p-Anchor Only [p=1 C=log] | 34.7768 | 47.8380 | 19.9450 | 1200047.87 | 2 | 0 |
| raw | V3 p=1 C=wape P=log | 35.2762 | 48.7736 | 20.3617 | 1198585.34 | 3 | 0 |
| clip_min_0 | V3 p=1 C=wape P=log | 35.2762 | 48.7736 | 20.3617 | 1198585.34 | 3 | 0 |
| raw | V3 p=1 C=wape P=log Delta-Fixed | 39.2050 | 54.9756 | 20.5198 | 1212817.99 | 10 | 0 |
| clip_min_0 | V3 p=1 C=wape P=log Delta-Fixed | 39.2050 | 54.9756 | 20.5198 | 1212817.99 | 10 | 0 |
| raw | V3 p=1 C=wape P=wape | 35.1809 | 48.6032 | 20.2985 | 1197899.54 | 3 | 0 |
| clip_min_0 | V3 p=1 C=wape P=wape | 35.1809 | 48.6032 | 20.2985 | 1197899.54 | 3 | 0 |
| raw | V3 p=1 C=wape P=wape Delta-Fixed | 38.3218 | 53.6601 | 20.4209 | 1209512.15 | 10 | 0 |
| clip_min_0 | V3 p=1 C=wape P=wape Delta-Fixed | 38.3218 | 53.6601 | 20.4209 | 1209512.15 | 10 | 0 |
| raw | V3 p=1 C=wape P=cost | 35.1809 | 48.6032 | 20.2985 | 1197899.54 | 3 | 0 |
| clip_min_0 | V3 p=1 C=wape P=cost | 35.1809 | 48.6032 | 20.2985 | 1197899.54 | 3 | 0 |
| raw | V3 p=1 C=wape P=cost Delta-Fixed | 36.6595 | 51.1409 | 20.2530 | 1203357.22 | 10 | 0 |
| clip_min_0 | V3 p=1 C=wape P=cost Delta-Fixed | 36.6595 | 51.1409 | 20.2530 | 1203357.22 | 10 | 0 |
| raw | wlog1p-Online Raw [p=1 C=wape] | 40.1145 | 56.3205 | 20.6318 | 1216318.64 | 10 | 0 |
| clip_min_0 | wlog1p-Online Raw [p=1 C=wape] | 40.1145 | 56.3205 | 20.6318 | 1216318.63 | 10 | 0 |
| raw | wlog1p-Anchor Only [p=1 C=wape] | 35.0194 | 48.3191 | 20.0433 | 1194778.23 | 2 | 0 |
| clip_min_0 | wlog1p-Anchor Only [p=1 C=wape] | 35.0194 | 48.3191 | 20.0433 | 1194778.23 | 2 | 0 |
| raw | V3 p=1 C=cost P=log | 35.2762 | 48.7736 | 20.3617 | 1198585.34 | 3 | 0 |
| clip_min_0 | V3 p=1 C=cost P=log | 35.2762 | 48.7736 | 20.3617 | 1198585.34 | 3 | 0 |
| raw | V3 p=1 C=cost P=log Delta-Fixed | 39.2050 | 54.9756 | 20.5198 | 1212817.99 | 10 | 0 |
| clip_min_0 | V3 p=1 C=cost P=log Delta-Fixed | 39.2050 | 54.9756 | 20.5198 | 1212817.99 | 10 | 0 |
| raw | V3 p=1 C=cost P=wape | 35.1809 | 48.6032 | 20.2985 | 1197899.54 | 3 | 0 |
| clip_min_0 | V3 p=1 C=cost P=wape | 35.1809 | 48.6032 | 20.2985 | 1197899.54 | 3 | 0 |
| raw | V3 p=1 C=cost P=wape Delta-Fixed | 38.3218 | 53.6601 | 20.4209 | 1209512.15 | 10 | 0 |
| clip_min_0 | V3 p=1 C=cost P=wape Delta-Fixed | 38.3218 | 53.6601 | 20.4209 | 1209512.15 | 10 | 0 |
| raw | V3 p=1 C=cost P=cost | 35.1809 | 48.6032 | 20.2985 | 1197899.54 | 3 | 0 |
| clip_min_0 | V3 p=1 C=cost P=cost | 35.1809 | 48.6032 | 20.2985 | 1197899.54 | 3 | 0 |
| raw | V3 p=1 C=cost P=cost Delta-Fixed | 36.6595 | 51.1409 | 20.2530 | 1203357.22 | 10 | 0 |
| clip_min_0 | V3 p=1 C=cost P=cost Delta-Fixed | 36.6595 | 51.1409 | 20.2530 | 1203357.22 | 10 | 0 |
| raw | wlog1p-Online Raw [p=1 C=cost] | 40.1145 | 56.3205 | 20.6318 | 1216318.64 | 10 | 0 |
| clip_min_0 | wlog1p-Online Raw [p=1 C=cost] | 40.1145 | 56.3205 | 20.6318 | 1216318.63 | 10 | 0 |
| raw | wlog1p-Anchor Only [p=1 C=cost] | 35.0194 | 48.3191 | 20.0433 | 1194778.23 | 2 | 0 |
| clip_min_0 | wlog1p-Anchor Only [p=1 C=cost] | 35.0194 | 48.3191 | 20.0433 | 1194778.23 | 2 | 0 |

## 风险与在线增量

| 任务 | 变体 | Test 起点 | mean |Δμ| | mean ρ | max R/B | max identity gap |
| --- | --- | --- | --- | --- | --- | --- |
| 1d__timesfm__H7 | V0 p=0 C=log P=log | 74 | 0.207051 | 0.375105 | 0.92422948 | 5.55e-16 |
| 1d__timesfm__H7 | V1 p=0 C=log P=wape | 74 | 0.207051 | 0.650799 | 0.68751280 | 4.44e-16 |
| 1d__timesfm__H7 | V1 p=0 C=log P=cost | 74 | 0.207051 | 0.488988 | 0.89796464 | 3.33e-16 |
| 1d__timesfm__H7 | V1 p=0 C=wape P=log | 74 | 0.207051 | 0.375105 | 0.92422948 | 5.55e-16 |
| 1d__timesfm__H7 | V1 p=0 C=wape P=wape | 74 | 0.207051 | 0.650799 | 0.68751280 | 4.44e-16 |
| 1d__timesfm__H7 | V1 p=0 C=wape P=cost | 74 | 0.207051 | 0.488988 | 0.89796464 | 3.33e-16 |
| 1d__timesfm__H7 | V1 p=0 C=cost P=log | 74 | 0.207051 | 0.375105 | 0.92422948 | 5.55e-16 |
| 1d__timesfm__H7 | V1 p=0 C=cost P=wape | 74 | 0.207051 | 0.650799 | 0.68751280 | 4.44e-16 |
| 1d__timesfm__H7 | V1 p=0 C=cost P=cost | 74 | 0.207051 | 0.488988 | 0.89796464 | 3.33e-16 |
| 1d__timesfm__H7 | V2 p=0.5 C=log P=log | 74 | 0.215032 | 0.343777 | 0.90422356 | 3.33e-16 |
| 1d__timesfm__H7 | V3 p=0.5 C=log P=wape | 74 | 0.215032 | 0.642819 | 0.72564684 | 1.11e-16 |
| 1d__timesfm__H7 | V3 p=0.5 C=log P=cost | 74 | 0.215032 | 0.482092 | 0.91364234 | 3.33e-16 |
| 1d__timesfm__H7 | V3 p=0.5 C=wape P=log | 74 | 0.215032 | 0.343777 | 0.90422356 | 3.33e-16 |
| 1d__timesfm__H7 | V3 p=0.5 C=wape P=wape | 74 | 0.215032 | 0.642819 | 0.72564684 | 1.11e-16 |
| 1d__timesfm__H7 | V3 p=0.5 C=wape P=cost | 74 | 0.215032 | 0.482092 | 0.91364234 | 3.33e-16 |
| 1d__timesfm__H7 | V3 p=0.5 C=cost P=log | 74 | 0.215032 | 0.343777 | 0.90422356 | 3.33e-16 |
| 1d__timesfm__H7 | V3 p=0.5 C=cost P=wape | 74 | 0.215032 | 0.642819 | 0.72564684 | 1.11e-16 |
| 1d__timesfm__H7 | V3 p=0.5 C=cost P=cost | 74 | 0.215032 | 0.482092 | 0.91364234 | 3.33e-16 |
| 1d__timesfm__H7 | V2 p=1 C=log P=log | 74 | 0.222729 | 0.406684 | 0.85163768 | 3.33e-16 |
| 1d__timesfm__H7 | V3 p=1 C=log P=wape | 74 | 0.222729 | 0.624889 | 0.52783036 | 1.11e-16 |
| 1d__timesfm__H7 | V3 p=1 C=log P=cost | 74 | 0.222729 | 0.485477 | 0.92526435 | 3.33e-16 |
| 1d__timesfm__H7 | V3 p=1 C=wape P=log | 74 | 0.222729 | 0.406684 | 0.85163768 | 3.33e-16 |
| 1d__timesfm__H7 | V3 p=1 C=wape P=wape | 74 | 0.222729 | 0.624889 | 0.52783036 | 1.11e-16 |
| 1d__timesfm__H7 | V3 p=1 C=wape P=cost | 74 | 0.222729 | 0.485477 | 0.92526435 | 3.33e-16 |
| 1d__timesfm__H7 | V3 p=1 C=cost P=log | 74 | 0.222729 | 0.406684 | 0.85163768 | 3.33e-16 |
| 1d__timesfm__H7 | V3 p=1 C=cost P=wape | 74 | 0.222729 | 0.624889 | 0.52783036 | 1.11e-16 |
| 1d__timesfm__H7 | V3 p=1 C=cost P=cost | 74 | 0.222729 | 0.485477 | 0.92526435 | 3.33e-16 |
| 1d__chronos__H7 | V0 p=0 C=log P=log | 74 | 0.212673 | 0.532240 | 0.88099367 | 3.33e-16 |
| 1d__chronos__H7 | V1 p=0 C=log P=wape | 74 | 0.212673 | 0.735125 | 0.31632446 | 5.55e-17 |
| 1d__chronos__H7 | V1 p=0 C=log P=cost | 74 | 0.212673 | 0.606029 | 0.78729999 | 2.22e-16 |
| 1d__chronos__H7 | V1 p=0 C=wape P=log | 74 | 0.219907 | 0.539998 | 0.88246280 | 2.22e-16 |
| 1d__chronos__H7 | V1 p=0 C=wape P=wape | 74 | 0.219907 | 0.720269 | 0.48413538 | 1.67e-16 |
| 1d__chronos__H7 | V1 p=0 C=wape P=cost | 74 | 0.219907 | 0.539998 | 0.88246280 | 2.22e-16 |
| 1d__chronos__H7 | V1 p=0 C=cost P=log | 74 | 0.212673 | 0.532240 | 0.88099367 | 3.33e-16 |
| 1d__chronos__H7 | V1 p=0 C=cost P=wape | 74 | 0.212673 | 0.735125 | 0.31632446 | 5.55e-17 |
| 1d__chronos__H7 | V1 p=0 C=cost P=cost | 74 | 0.212673 | 0.606029 | 0.78729999 | 2.22e-16 |
| 1d__chronos__H7 | V2 p=0.5 C=log P=log | 74 | 0.219280 | 0.538470 | 0.89392719 | 3.33e-16 |
| 1d__chronos__H7 | V3 p=0.5 C=log P=wape | 74 | 0.219280 | 0.740291 | 0.34500015 | 5.55e-17 |
| 1d__chronos__H7 | V3 p=0.5 C=log P=cost | 74 | 0.219280 | 0.611952 | 0.80819922 | 2.22e-16 |
| 1d__chronos__H7 | V3 p=0.5 C=wape P=log | 74 | 0.211712 | 0.550599 | 0.87044808 | 3.33e-16 |
| 1d__chronos__H7 | V3 p=0.5 C=wape P=wape | 74 | 0.211712 | 0.749310 | 0.29574095 | 8.33e-17 |
| 1d__chronos__H7 | V3 p=0.5 C=wape P=cost | 74 | 0.211712 | 0.623154 | 0.77061361 | 2.22e-16 |
| 1d__chronos__H7 | V3 p=0.5 C=cost P=log | 74 | 0.219280 | 0.538470 | 0.89392719 | 3.33e-16 |
| 1d__chronos__H7 | V3 p=0.5 C=cost P=wape | 74 | 0.219280 | 0.740291 | 0.34500015 | 5.55e-17 |
| 1d__chronos__H7 | V3 p=0.5 C=cost P=cost | 74 | 0.219280 | 0.611952 | 0.80819922 | 2.22e-16 |
| 1d__chronos__H7 | V2 p=1 C=log P=log | 74 | 0.193532 | 0.286761 | 0.98628779 | 5.55e-16 |
| 1d__chronos__H7 | V3 p=1 C=log P=wape | 74 | 0.193532 | 0.509408 | 0.89990957 | 3.33e-16 |
| 1d__chronos__H7 | V3 p=1 C=log P=cost | 74 | 0.193532 | 0.286761 | 0.98628779 | 5.55e-16 |
| 1d__chronos__H7 | V3 p=1 C=wape P=log | 74 | 0.207631 | 0.554015 | 0.88029828 | 2.78e-16 |
| 1d__chronos__H7 | V3 p=1 C=wape P=wape | 74 | 0.207631 | 0.718956 | 0.47896648 | 1.11e-16 |
| 1d__chronos__H7 | V3 p=1 C=wape P=cost | 74 | 0.207631 | 0.554015 | 0.88029828 | 2.78e-16 |
| 1d__chronos__H7 | V3 p=1 C=cost P=log | 74 | 0.221687 | 0.536777 | 0.90126569 | 3.33e-16 |
| 1d__chronos__H7 | V3 p=1 C=cost P=wape | 74 | 0.221687 | 0.734577 | 0.36326495 | 5.55e-17 |
| 1d__chronos__H7 | V3 p=1 C=cost P=cost | 74 | 0.221687 | 0.536777 | 0.90126569 | 3.33e-16 |
| 1h__timesfm__H24 | V0 p=0 C=log P=log | 1920 | 0.026033 | 0.494454 | 0.84792290 | 4.44e-16 |
| 1h__timesfm__H24 | V1 p=0 C=log P=wape | 1920 | 0.026033 | 0.494454 | 0.84792290 | 4.44e-16 |
| 1h__timesfm__H24 | V1 p=0 C=log P=cost | 1920 | 0.026033 | 0.494454 | 0.84792290 | 4.44e-16 |
| 1h__timesfm__H24 | V1 p=0 C=wape P=log | 1920 | 0.027884 | 0.112675 | 0.44096647 | 2.22e-16 |
| 1h__timesfm__H24 | V1 p=0 C=wape P=wape | 1920 | 0.027884 | 0.177336 | 0.59947573 | 3.33e-16 |
| 1h__timesfm__H24 | V1 p=0 C=wape P=cost | 1920 | 0.027884 | 0.526760 | 0.02015844 | 6.94e-18 |
| 1h__timesfm__H24 | V1 p=0 C=cost P=log | 1920 | 0.039902 | 0.374182 | 0.01588771 | 8.67e-18 |
| 1h__timesfm__H24 | V1 p=0 C=cost P=wape | 1920 | 0.039902 | 0.000000 | 0.00000000 | 0.00e+00 |
| 1h__timesfm__H24 | V1 p=0 C=cost P=cost | 1920 | 0.039902 | 0.500535 | 0.88504525 | 4.44e-16 |
| 1h__timesfm__H24 | V2 p=0.5 C=log P=log | 1920 | 0.023608 | 0.119088 | 0.43700428 | 1.67e-16 |
| 1h__timesfm__H24 | V3 p=0.5 C=log P=wape | 1920 | 0.023608 | 0.530194 | 0.77048194 | 3.33e-16 |
| 1h__timesfm__H24 | V3 p=0.5 C=log P=cost | 1920 | 0.023608 | 0.464717 | 0.87036408 | 3.33e-16 |
| 1h__timesfm__H24 | V3 p=0.5 C=wape P=log | 1920 | 0.024211 | 0.117286 | 0.30227289 | 1.11e-16 |
| 1h__timesfm__H24 | V3 p=0.5 C=wape P=wape | 1920 | 0.024211 | 0.186612 | 0.52234725 | 2.22e-16 |
| 1h__timesfm__H24 | V3 p=0.5 C=wape P=cost | 1920 | 0.024211 | 0.117286 | 0.30227289 | 1.11e-16 |
| 1h__timesfm__H24 | V3 p=0.5 C=cost P=log | 1920 | 0.024211 | 0.117286 | 0.30227289 | 1.11e-16 |
| 1h__timesfm__H24 | V3 p=0.5 C=cost P=wape | 1920 | 0.024211 | 0.186612 | 0.52234725 | 2.22e-16 |
| 1h__timesfm__H24 | V3 p=0.5 C=cost P=cost | 1920 | 0.024211 | 0.117286 | 0.30227289 | 1.11e-16 |
| 1h__timesfm__H24 | V2 p=1 C=log P=log | 1920 | 0.030704 | 0.493073 | 0.90528815 | 3.33e-16 |
| 1h__timesfm__H24 | V3 p=1 C=log P=wape | 1920 | 0.030704 | 0.635205 | 0.70497866 | 2.78e-16 |
| 1h__timesfm__H24 | V3 p=1 C=log P=cost | 1920 | 0.030704 | 0.493073 | 0.90528815 | 3.33e-16 |
| 1h__timesfm__H24 | V3 p=1 C=wape P=log | 1920 | 0.033074 | 0.194058 | 0.49599537 | 1.67e-16 |
| 1h__timesfm__H24 | V3 p=1 C=wape P=wape | 1920 | 0.033074 | 0.000000 | 0.00000000 | 0.00e+00 |
| 1h__timesfm__H24 | V3 p=1 C=wape P=cost | 1920 | 0.033074 | 0.194058 | 0.49599537 | 1.67e-16 |
| 1h__timesfm__H24 | V3 p=1 C=cost P=log | 1920 | 0.033074 | 0.194058 | 0.49599537 | 1.67e-16 |
| 1h__timesfm__H24 | V3 p=1 C=cost P=wape | 1920 | 0.033074 | 0.000000 | 0.00000000 | 0.00e+00 |
| 1h__timesfm__H24 | V3 p=1 C=cost P=cost | 1920 | 0.033074 | 0.194058 | 0.49599537 | 1.67e-16 |
| 1h__chronos__H24 | V0 p=0 C=log P=log | 1920 | 0.023402 | 0.600437 | 0.65537823 | 3.33e-16 |
| 1h__chronos__H24 | V1 p=0 C=log P=wape | 1920 | 0.023402 | 0.600437 | 0.65537823 | 3.33e-16 |
| 1h__chronos__H24 | V1 p=0 C=log P=cost | 1920 | 0.023402 | 0.600437 | 0.65537823 | 3.33e-16 |
| 1h__chronos__H24 | V1 p=0 C=wape P=log | 1920 | 0.011424 | 0.162245 | 0.37215957 | 1.67e-16 |
| 1h__chronos__H24 | V1 p=0 C=wape P=wape | 1920 | 0.011424 | 0.162245 | 0.37215957 | 1.67e-16 |
| 1h__chronos__H24 | V1 p=0 C=wape P=cost | 1920 | 0.011424 | 0.000000 | 0.00000000 | 0.00e+00 |
| 1h__chronos__H24 | V1 p=0 C=cost P=log | 1920 | 0.023402 | 0.600437 | 0.65537823 | 3.33e-16 |
| 1h__chronos__H24 | V1 p=0 C=cost P=wape | 1920 | 0.023402 | 0.600437 | 0.65537823 | 3.33e-16 |
| 1h__chronos__H24 | V1 p=0 C=cost P=cost | 1920 | 0.023402 | 0.600437 | 0.65537823 | 3.33e-16 |
| 1h__chronos__H24 | V2 p=0.5 C=log P=log | 1920 | 0.028808 | 0.368418 | 0.95005714 | 4.44e-16 |
| 1h__chronos__H24 | V3 p=0.5 C=log P=wape | 1920 | 0.028808 | 0.368418 | 0.95005714 | 4.44e-16 |
| 1h__chronos__H24 | V3 p=0.5 C=log P=cost | 1920 | 0.028808 | 0.368418 | 0.95005714 | 4.44e-16 |
| 1h__chronos__H24 | V3 p=0.5 C=wape P=log | 1920 | 0.028808 | 0.368418 | 0.95005714 | 4.44e-16 |
| 1h__chronos__H24 | V3 p=0.5 C=wape P=wape | 1920 | 0.028808 | 0.368418 | 0.95005714 | 4.44e-16 |
| 1h__chronos__H24 | V3 p=0.5 C=wape P=cost | 1920 | 0.028808 | 0.368418 | 0.95005714 | 4.44e-16 |
| 1h__chronos__H24 | V3 p=0.5 C=cost P=log | 1920 | 0.028808 | 0.368418 | 0.95005714 | 4.44e-16 |
| 1h__chronos__H24 | V3 p=0.5 C=cost P=wape | 1920 | 0.028808 | 0.368418 | 0.95005714 | 4.44e-16 |
| 1h__chronos__H24 | V3 p=0.5 C=cost P=cost | 1920 | 0.028808 | 0.368418 | 0.95005714 | 4.44e-16 |
| 1h__chronos__H24 | V2 p=1 C=log P=log | 1920 | 0.093006 | 0.242474 | 0.99661742 | 5.55e-16 |
| 1h__chronos__H24 | V3 p=1 C=log P=wape | 1920 | 0.093006 | 0.242474 | 0.99661742 | 5.55e-16 |
| 1h__chronos__H24 | V3 p=1 C=log P=cost | 1920 | 0.093006 | 0.000000 | 0.00000000 | 0.00e+00 |
| 1h__chronos__H24 | V3 p=1 C=wape P=log | 1920 | 0.121950 | 0.308631 | 0.99402694 | 4.44e-16 |
| 1h__chronos__H24 | V3 p=1 C=wape P=wape | 1920 | 0.121950 | 0.266797 | 0.99700452 | 4.44e-16 |
| 1h__chronos__H24 | V3 p=1 C=wape P=cost | 1920 | 0.121950 | 0.266797 | 0.99700452 | 4.44e-16 |
| 1h__chronos__H24 | V3 p=1 C=cost P=log | 1920 | 0.121950 | 0.308631 | 0.99402694 | 4.44e-16 |
| 1h__chronos__H24 | V3 p=1 C=cost P=wape | 1920 | 0.121950 | 0.266797 | 0.99700452 | 4.44e-16 |
| 1h__chronos__H24 | V3 p=1 C=cost P=cost | 1920 | 0.121950 | 0.266797 | 0.99700452 | 4.44e-16 |

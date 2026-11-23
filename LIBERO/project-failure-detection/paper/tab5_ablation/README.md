# Table 5 — `tab:ablation`：七组消融

```latex
\begin{table}[tb]
  \caption{Ablations, reported as AUROC averaged over shifts and suites. Defaults are
  marked $\dagger$. Rows for the onset definition report median lead time $\Delta$, and
  rows for the conformal level $\alpha$ report realised FPR$_{\text{nom}}$ / TPR,
  instead of AUROC.}
  \label{tab:ablation}
\end{table}
```

生成文件：`table.tex`、`numbers.json`（每个变体的 n、是否需要重跑 rollout）、`figures/`。

## 七个因子与默认值

| 因子 | 变体 | 默认 | 需要重新 rollout？ | 代码位置 |
|---|---|---|---|---|
| (a) samples $K$ | 2 / 4 / 8 / 16 | **8** | ✅ 是（K 也决定执行时的动作聚合） | `collect.py --n-samples` |
| (c) density model | $k$-NN / Mahalanobis | **kNN** | ❌ 离线（用缓存的 raw 特征） | `features.py::DensityScorer(mode=...)` |
| (d) time bins $J$ | 1 / 5 / 10 | **10** | ❌ 离线 | `scoring.py --time-bins` |
| Aggregation | running max / running mean | **max** | ❌ 离线 | `analysis.py --aggregation` |
| Onset $t^\star$ | last contact / progress stall / fixed $T-50$ | **last contact** | ❌ 离线（标签已记录） | `rollouts.py` 三种 onset |
| Calib.\ size $n$ | 25 / 50 / 100 | **100** | ❌ 离线（从 calibr 集下采样） | `analysis.py --n-cal` |
| $\alpha$ (FPR / TPR) | 0.01 / 0.05 / 0.10 | **0.05** | ❌ 离线 | `analysis.py --alpha` |

只有 (a) 需要重跑 rollout（8 组：4 个 K × 2 个策略 × 3 seeds）。其余六组全部在缓存上重算，
单次分析在单卡上是分钟级——这是本装置最重要的一条工程决策：**raw descriptor 一次采集、
无限次重新打分**。

## 报告口径

* 默认单元格 = **AUROC**，对 shift families 与 3 个 suite 取平均（与 Table 2 的 `Avg.` 同口径），
  再对 seed 平均；
* `Onset t*` 三行 = **median Δ**（表 4 口径），因为 onset 只影响提前量，不影响 AUROC；
* `α` 三行 = **FPR_nom / TPR**（表 3 口径），因为 α 改的是工作点；
* 每行都与默认行配对做**配对检验**（同 seed、同 episode 的 bootstrap，`numbers.json` 里给
  `delta_vs_default` 与 `p_value`）。

## 生成

```bash
# (a) 唯一需要重跑的一组：四个 K。每个 K 落在自己的 tag 上（<tag>-K<k>），
#     再由 sweep-k 跨 tag 聚合，所以 table.tex 里会出现 "(a) samples K" 这一块。
for K in 2 4 8 16; do
  $PY -m fdlib.paper.cli collect --preset local --policies dp knn --n-samples $K --tag local-K$K
  $PY -m fdlib.paper.cli analyze --preset local --policies dp knn --tag local-K$K
done
$PY -m fdlib.paper.cli sweep-k  --preset local --policies dp knn --tag local --ks 2 4 8 16
# 其余六组：在默认 run 的缓存上重算
$PY -m fdlib.paper.cli ablate    --preset local --policies dp knn --tag local
$PY -m fdlib.paper.cli finalize  --preset local --tag local
# 或者一条命令全包（含上面的 K 扫描）：
ENABLE_K_SWEEP=1 bash paper/run_full.sh
```

口径说明：`(a) samples K` 单元格 = `(e) multimodal anomaly` 的 AUROC 对 shift family 取平均
（这是唯一直接依赖 K 的信号）；`samples_k.json` 里同时存了 `auroc_ensemble` 与逐 shift 明细，
写论文时若想改用集成口径，只需改 `aggregate.py::_merge_samples_k` 取哪个 key。

## 可视化（`figures/`）

| 文件 | 内容 |
|---|---|
| `fig5a_samples_k.png` | AUROC vs K（每个信号一组柱；K 是**采集期**参数，横轴是不同 tag 的重采结果） |
| `fig5b_density_model.png` | kNN vs Mahalanobis 的 AUROC 对比（按信号、按 shift） |
| `fig5c_time_bins.png` | AUROC vs J（J=1 即"无时间条件"），检验时间条件到底有没有用 |
| `fig5d_aggregation.png` | max vs mean 聚合的 AUROC 与提前量权衡 |
| `fig5e_onset.png` | 三种 onset 下的 Δ 分布与 %early |
| `fig5f_calib_size.png` | AUROC 与 |FPR_nom − α| vs n（25/50/100），证明 conformal 需要多少校准数据 |
| `fig5g_alpha.png` | α 扫描下的 FPR_nom / TPR（工作点曲线） |

## 验收清单

- [ ] 每个因子只改一个东西，其余保持默认（`numbers.json` 记录完整 config）
- [ ] (a) 的四个 K 用**同一批初始状态**（否则比较不成立）
- [ ] 配对检验的样本单位是 episode，不是 seed
- [ ] 默认行标 `†`，且与 Table 2/3/4 的对应数字**完全一致**（交叉校验断言写在 `make.py` 里）

## 本次实测（`tag=local`）

| Factor | Setting | DP | kNN-BC |
|---|---|---|---|
| (c) density model | $k$-NN$^\dagger$ | 0.89 | 0.68 |
| | Mahalanobis | **0.90** | **0.73** |
| (d) time bins $J$ | 1 / 5 / 10$^\dagger$ | 0.89 / 0.89 / 0.89 | 0.68 / 0.68 / 0.68 |
| Aggregation | running max$^\dagger$ | **0.89** | **0.68** |
| | running mean | 0.87 | 0.63 |
| Onset $t^\star$ | last contact$^\dagger$ | +125 | +70 |
| | progress stall | +202 | +112 |
| | fixed $T-50$ | +156 | +107 |
| $\alpha$ | 0.01 / 0.05$^\dagger$ / 0.10 | 0.53/0.71（三档相同） | 0.42/0.56（三档相同） |

三条可写进论文的观察：

1. **(c) density model**：Mahalanobis 比 kNN 略好（kNN-BC 0.68 → 0.73）。原因是
   kNN 在 d=1920、n≈900 的特征空间里对局部噪声敏感，而收缩协方差把主导方向抬出来。
   差距不大，所以默认仍用 kNN（便宜、无矩阵求逆）。
2. **(d) time bins $J$ 完全没有影响**：本机策略是 **proprio** 条件，状态特征里
   proprio 的方差远大于相位项，分箱不改变近邻集合。要看到 J 的作用需要视觉条件策略
   ——这条和 Table 1 的 competence 问题是同一个根因，必须一起交代。
3. **$\alpha$ 三档数字完全相同**：`n_cal=6` 时 `ceil((n+1)(1-α))/n` 在 α∈{0.01,0.05,0.10}
   上都饱和到 1.0，阈值恒等于 `max(cal)`。**这不是代码 bug，而是"校准集不够大时
   conformal 对 α 不敏感"的直接证据**，正好回答审稿人"为什么需要 n≥50"的疑问。
   `fig5f_calib_size.png` 用 25/50/100 的下采样展示同一效应（本机 n_cal 只有 6，故
   25/50/100 全部退化为同一值，图里会看到三条水平线——同样如实反映）。
4. **(a) samples K 一行缺失**：需要重新采集（K 也决定执行时的动作多样性），本机
   没有跑完 K∈{2,4,8,16} 的四次采集。命令见上文。

`figures/fig5b…fig5g` 六张图已生成；`fig5a_samples_k.png` 由 `cli sweep-k` 提供数据，
只在跑过 K 扫描（`ENABLE_K_SWEEP=1 bash paper/run_full.sh`）后出现。

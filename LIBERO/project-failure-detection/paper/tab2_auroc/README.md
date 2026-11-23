# Table 2 — `tab:auroc`：五信号 × 四漂移的失败预测 AUROC

```latex
\begin{table*}[tb]
  \caption{Episode-level failure-prediction AUROC (mean over 3 seeds; 95\% bootstrap CIs
  in \cref{app:full}) for every (policy, signal, shift) cell. ``Avg.'' averages over the
  shift families that apply to the policy. Bold marks the best signal per column within
  each policy block. The ensemble row (Ens.) is trained leave-one-shift-out
  (\cref{sec:ensemble}). Oracle-shift is the reference detector of \cref{sec:setup}.}
  \label{tab:auroc}
\end{table*}
```

生成文件：`table.tex`、`numbers.json`（含 CI、n_fail、n_succ）、`figures/`。

## 定义（每个单元格）

```
score(episode, signal) = max_t s_t            # 默认聚合 = running max（Table 5 变体 = mean）
positives              = 该 shift 下失败的 episode
negatives              = held-out nominal 成功 episode + 该 shift 下成功的 episode
AUROC(cell)            = mean over seeds of AUROC(score, label) 在该 (policy, shift) 上
```

* 用 `fdlib.metrics.auroc`（Mann–Whitney，tie-aware），CI 用 `bootstrap_metric_ci`
  （2000 次、episode 级重采样，写进 `numbers.json`，正文 Appendix 用）。
* `Avg.` = 该策略**适用的** shift family 的算术平均：DP/FM 是 3 个（Layout/Occl/Appear.），
  SmolVLA 是 4 个。`n/a` 的列不参与平均。
* **Bold**：在每个 policy block 内、对每一列取最优信号（并列时取 AUROC 更高者，再并列
  取排序靠前的信号，保证可复现）。
* `Ens.`：**leave-one-shift-out** 集成（`fdlib/paper/ensemble.py::SignalEnsemble`）：
  把 5 个信号在**校准集**上标准化成 z 分数，用 logistic 回归拟合 nominal(0) vs 失败(1)，
  拟合时**剔除**被评估的那个 shift family，只用其余 shift 的失败样本训练 → 对该 shift
  打分得到 AUROC。杜绝“用测试漂移的标签训练集成”的泄漏。
* `Oracle-shift`：参考上界。给定当前 shift family 的标签方向（该 cell 内
  leave-one-episode-out 交叉拟合的线性判别），衡量“如果知道是哪种漂移，能做到多好”。
  它与 `Ens.` 的差距就是“未知漂移”的信息代价。

## 信号（与 `fdlib/scoring.py` 一一对应）

| 表里 | 代码 | 定义 |
|---|---|---|
| (a) Sample disagreement | `action_disagreement` | K 次采样动作块的逐元素 std，按动作范围归一 |
| (b) Temporal inconsistency | `temporal_inconsistency` | 相邻两个动作块在重叠区的平均绝对差 |
| (c) Obs.-embedding density | `obs_density` | 冻结视觉特征在 nominal 特征库上的 kNN 距离 |
| (d) Time-cond. density | `time_state_density` | 状态特征（proprio+phase）的**时间条件** kNN 距离（Table 5 扫分箱 J） |
| (e) Multimodal anomaly | `multimodal_anomaly` | 对 (a)(b) 动作统计 + 本体 + 两个密度分数做对角高斯 novelty |

所有信号**只在成功的 nominal rollout 上拟合**，从不使用失败数据。

## 生成

```bash
$PY -m fdlib.paper.cli collect --preset local --policies dp fm
$PY -m fdlib.paper.cli analyze --preset local --ensemble loso   # 同时产出 ens / oracle
$PY -m fdlib.paper.cli finalize
$PY paper/tab2_auroc/make.py
```

## 可视化（`figures/`）

| 文件 | 内容 |
|---|---|
| `fig2a_heatmap_<policy>.png` | 每个策略一张 5×4 AUROC 热图（行=信号，列=漂移），每列最优加框 |
| `fig2b_avg_bars.png` | 三策略 × 6 行（5 信号 + Ens）的 Avg. 条形图，错误棒 = seed 间 std |
| `fig2c_ens_vs_oracle.png` | Ens. 与 Oracle-shift 的差距（信息代价），按 shift 分组 |
| `fig2d_seed_variance.png` | 每 cell 的 3 个 seed 散点，展示稳定性（审稿人会问） |

## 验收清单

- [ ] 每个 cell 有 `n_fail ≥ 5` 且 `n_succ ≥ 5`，否则该 cell 记 `-` 并在 `numbers.json` 写原因
- [ ] Ens. 不使用被评估 shift 的标签（代码层面：`ensemble.py` 只接收 `train_shifts`）
- [ ] `Avg.` 的列数与策略是否语言条件一致（DP/FM 3 列，SmolVLA 4 列）
- [ ] 表格 `\multirow` 分组、`n/a` 位置与论文模板逐字符一致（`make.py` 用模板字符串，不手抄）

## 本次实测（`tag=local`）

| Policy | 最好一行 | Layout | Occlusion | Appearance | Avg. |
|---|---|---|---|---|---|
| DP | (e) multimodal anomaly | 1.00 | 1.00 | 1.00 | **1.00** |
| DP | (d) time-cond. density | 0.97 | 1.00 | 1.00 | 0.99 |
| DP | Ens.（LOSO） | 0.93 | 0.90 | 0.90 | 0.91 |
| kNN-BC | (d) time-cond. density | 0.82 | 0.83 | 0.88 | **0.85** |
| kNN-BC | (c) obs-density | 0.74 | 0.78 | 0.89 | 0.80 |
| kNN-BC | Ens.（LOSO） | 0.78 | 0.83 | 0.89 | 0.83 |

* **DP 只有 3 个 run 进入表**（`libero_spatial` 三个 seed）。另外 6 个 run（object / goal）
  是 0% competence，没有成功 episode ⇒ 信号无法拟合 ⇒ AUROC 不存在。`numbers.json`
  的 `n[policy][row][shift]` 记录着每个 cell 实际用到的 `n_fail` / `n_neg`，可以核对。
* **Ens. 与 Oracle 的关系**：本仓库的 `Oracle-shift` 定义为**选择型 oracle**——若事先
  知道是哪个 shift family，就能挑出该 family 上最好的那个信号。因此它按构造是单信号
  AUROC 的最大值（DP 1.00 / kNN 0.85–0.92），Ens. 与它的差距就是"不知道漂移种类"的代价
  （DP 0.91 vs 1.00；kNN 0.83 vs 0.87）。之前的"cell 内 LOO 判别器"版本在 n_fail=5 的
  小 cell 上低于随机（0.0–0.5），已废弃，理由写在 `analysis.py` 的注释里。
* **(a)/(b) 的对比是本文方法的核心卖点之一**：kNN-BC 的 `action_disagreement` 只有 0.52
  （它只是 kNN 邻域的距离抖动，不是真正的生成式采样），而 DP 同列 0.72–1.00；
  方向相反的是 (c)/(d) 密度类信号，两者都不错。

`figures/fig2a_heatmap_<policy>.png`（每个策略一张）、`fig2b_avg_bars.png`、
`fig2c_ens_vs_oracle.png` 已生成。

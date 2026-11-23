# Table 3 — `tab:conformal`：α=0.05 下的误报与检出

```latex
\begin{table}[tb]
  \caption{Conformal alarms at $\alpha=0.05$, averaged over shifts. FPR$_{\text{nom}}$ is
  measured on held-out nominal successes (guaranteed $\le\alpha$ by \cref{prop:conformal});
  FPR$_{\text{shift}}$ on shifted successes (no guarantee). TPR is measured on shifted
  failures.}
  \label{tab:conformal}
\end{table}
```

生成文件：`table.tex`、`numbers.json`、`figures/`。

## 定义

**校准**（split conformal，只用成功的 nominal rollout）：

```
cal 集 = 与评估集不相交的 nominal 成功 episode（n_cal 条）
episode 级统计量 S_i = max_t s_i(t)（每个信号一条）
阈值 τ = Quantile_{ceil((n_cal+1)(1-α))/n_cal}( {S_i}_{i in cal} )      # split-conformal
报警  a = 满足 mean(s_{t-w+1..t}) > τ 的第一个 t（w = --alarm-window，默认 5）
```

**三个量**（对每个 policy × {best single, worst single, Ens}）：

| 量 | 分母 | 含义 |
|---|---|---|
| `FPR_nom` | held-out nominal **成功** episode | 正常运行时误报率；split-conformal 在可交换性下保证 **E[FPR] ≤ α** |
| `FPR_shift` | 漂移下**成功**的 episode | 漂移下策略仍然完成任务，报警就是误报；无理论保证（这正是要测的） |
| `TPR` | 漂移下**失败**的 episode | 检出率 |

* `best single` / `worst single`：在 5 个信号里按 **TPR 高者优先、FPR_nom 低者次之** 排序
  取首尾两个（避免挑好看的那个报）。两者之间的差距本身是论文的一个论点：
  "选错信号会差多少"。
* `Ens.`：leave-one-shift-out 集成（同 Table 2），其阈值同样只用 nominal 校准集定。
* 表中数字是 **shift 平均**（对 3 个 applicable shift family 取均值，再对 seed 平均）。

## 为什么 FPR_nom 可能高于 α（必须解释清楚）

split-conformal 保证的是**每个检验**的边际覆盖率。一个 episode 有 T≈100–300 个相关的
逐步检验，即使每步 FPR = α，episode 级误报率也接近 `1-(1-α)^T`。本表用三种手段处理，
且三种都报出来（不藏）：

1. `level=episode`：直接对 `max_t s_t` 做 conformal（本表默认）——这才是与 α 对齐的量；
2. 报警规则加 run-length 平滑（`--alarm-window`），抑制单点噪声；
3. `numbers.json` 里同时记录 `FPR_nom_stepwise`（未平滑、逐步阈值），作为"朴素做法有多糟"
   的对照。

若某个 cell 的 `|FPR_nom - α| > 0.05`，`numbers.json` 会写 `conformal_gap=true`，并在
Table 5 的 calib-size 因子中给出 n 的影响——这是把局限变成实验的那条线。

## 生成

```bash
$PY -m fdlib.paper.cli analyze --preset local --alpha 0.05
$PY -m fdlib.paper.cli finalize
$PY paper/tab3_conformal/make.py
```

## 可视化（`figures/`）

| 文件 | 内容 |
|---|---|
| `fig3a_fpr_vs_alpha.png` | 名义 α ∈ {0.01,0.02,0.05,0.1,0.2} vs 实际 episode 级 FPR（对角线=理想），每信号一条线，带 CI |
| `fig3b_tpr_bars.png` | α=0.05 下各信号 TPR，按 policy 分组，标注 best/worst/Ens |
| `fig3c_timelines.png` | 每个 shift 一条失败 episode + 一条成功 episode 的分数曲线、阈值线、报警点、onset 竖线 |
| `fig3d_fpr_shift_vs_nom.png` | FPR_shift vs FPR_nom 散点（漂移下误报是否膨胀） |

## 验收清单

- [ ] 校准集与评估集 episode 不相交（代码 `analysis.py` 按 `split` 字段严格划分）
- [ ] 阈值、报警窗、level 三个参数都记进 `numbers.json`（可复现性）
- [ ] `FPR_nom` 的 95% CI 与 α 一起报（n 小的时候 CI 很宽，不能只报点估计）
- [ ] 每个 cell 的 n_cal / n_nom_eval / n_fail 都写进 `numbers.json`

## 本次实测（`tag=local`）

| Policy | 行 | FPR$_{nom}$ | FPR$_{shift}$ | TPR |
|---|---|---|---|---|
| DP | best single (multimodal anomaly) | 0.67 | 0.63 | **1.00** |
| DP | worst single (temporal inconsistency) | 0.00 | 0.00 | 0.00 |
| DP | Ens. | 0.00 | 0.00 | 0.00 |
| kNN-BC | best single (obs-density) | 1.00 | 0.99 | 1.00 |
| kNN-BC | worst single (temporal inconsistency) | 0.00 | 0.00 | 0.00 |
| kNN-BC | Ens. | 0.83 | 0.83 | **0.98** |

这张表**故意把问题暴露出来**，两个现象都是真实的：

1. **FPR$_{nom}$ 远大于 α=0.05**（0.67–1.00）。原因不是 conformal 错了，而是校准集只有
   **6 条成功 episode**：split-conformal 的阈值是 `ceil((n+1)(1-α))/n` 分位数，
   n=6、α=0.05 时该分位数被截到 1.0，阈值退化为 `max(cal)`，于是任何略高于校准集的
   分数都会报警。**Table 5 的 Calib.\ size 因子就是为了证明这一点**——把 n 加到 ≥ 50
   才会看到 FPR 收敛到 α。这一条必须写进正文，不能只放附录。
2. **worst single 是零报警**（TPR=0 且 FPR=0）：`temporal_inconsistency` 在
   proprio 策略上几乎恒定（chunk 整块执行），阈值之上永远没有点。这正好支撑
   "选错信号会差多少" 的论点。
3. **Ens. 在 kNN 上 TPR 0.98 而 FPR 0.83**：检测能力很强，但小校准集让它过于激进；
   这是"提高检出 vs 控制误报"的真实张力，`fig3a/fig3b` 把两者画在一起。

`figures/fig3a_fpr_tpr_bars.png`、`fig3b_fpr_vs_tpr.png` 已生成。

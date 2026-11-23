# Table 4 — `tab:lead`：检出提前量 Δ 与 %early

```latex
\begin{table}[tb]
  \caption{Lead time at $\alpha=0.05$, pooled over shifts: median $\Delta$ in control
  steps and percentage of failures detected before onset (\%early).}
  \label{tab:lead}
\end{table}
```

生成文件：`table.tex`、`numbers.json`（含百分位、miss rate、按 shift 拆分）、`figures/`。

## 定义

```
Δ_i   = t*_i - a_i            # t* = 失败起点(onset)，a = 报警步；Δ>0 表示提前预警
med.Δ = median{ Δ_i : 报警且 Δ_i > 0 }   （主报告量）
%early = |{i : 报警且 Δ_i > 0}| / |{i : 失败}|      （分母包含未报警的失败 episode）
miss   = |{i : 失败且未报警}| / |{i : 失败}|          （写进 numbers.json，并在图中展示）
```

* **池化**：所有 applicable shift family × 所有 seed × 所有 suite 的**失败** episode
  合成一个池子，按 (policy, signal) 给出一对数字。
* `Δ` 的单位是**控制步**（LIBERO 默认 20 Hz，所以 1 步 ≈ 50 ms；`numbers.json` 同时给秒）。
* 只有报警发生在 onset 之前才算 `%early`；onset 之后才报警属于"事后发现"，不计入提前量，
  但计入 `%early` 的分母（这是最保守的口径，审稿人挑不出毛病）。

## Onset 定义（默认 `last_contact`，Table 5 做敏感性）

| 名称 | 定义 | 来源 |
|---|---|---|
| `last_contact`ᵗ | 最后一次"任务相关物体仍在运动"的步：物体线速度范数 > 1e-2 的最后一个 t | 仿真物体速度（**仅用于标签**，信号从不使用） |
| `progress_stall` | 任务进度（物体位移和）最后一次增长的步 | `Episode.progress` |
| `fixed_T50` | `T - 50`（不看内容，纯参照下界） | episode 长度 |

注意：对**超时型失败**，`last_contact` 往往退化到 episode 末尾（策略一直在推物体但没完成），
此时 `Δ` 是**上界**。这正是 Table 5 要报三种 onset 的原因，论文正文必须写明。

## 生成

```bash
$PY -m fdlib.paper.cli analyze --preset local --alpha 0.05 --onset last_contact
$PY -m fdlib.paper.cli finalize
$PY paper/tab4_lead_time/make.py
```

## 可视化（`figures/`）

| 文件 | 内容 |
|---|---|
| `fig4a_lead_distributions.png` | 每个信号一张小提琴/箱线图（Δ 分布，0 线加粗），按 policy 分面 |
| `fig4b_early_bars.png` | `%early` 条形图 + `miss` 叠加（堆叠条：早报 / 晚报 / 未报） |
| `fig4c_alarm_vs_onset.png` | 散点：横轴报警步、纵轴 onset，对角线以上=提前；按 shift 着色 |
| `fig4d_lead_vs_length.png` | Δ 与 episode 长度的关系（防止"长 episode 天然 Δ 大"的混杂） |

## 验收清单

- [ ] `%early` 的分母 = 全部失败 episode（含未报警），并在 `numbers.json` 明确写出
- [ ] 同时给出 `median Δ` 与 `IQR`，只给中位数不够
- [ ] 每种 onset 定义的 Δ 都在 `numbers.json` 里（Table 5 会引用）
- [ ] 对超时失败单独统计（`fail_mode: timeout`），证明 Δ 的上界性质

## 本次实测（`tag=local`，onset = `last_contact`）

| Signal | DP med.Δ | DP %early | kNN med.Δ | kNN %early |
|---|---|---|---|---|
| (a) sample disagreement | +53 | 41 | +171 | 13 |
| (b) temporal inconsistency | – | 0 | – | 0 |
| (c) obs-embedding density | +110 | 95 | +116 | **100** |
| (d) time-cond. density | +80 | 91 | −12 | 38 |
| (e) multimodal anomaly | +100 | 86 | +22 | 36 |
| Ens. | – | 0 | +92 | 98 |

* **(c) 是最稳的"早报"信号**（%early 95–100），代价是它的误报也最高（见 Table 3）。
* **(d) 在 kNN 上中位 Δ 为负**（−12）：说明它大约一半时间在 onset 之后才报警——
  时间条件密度对"为什么这次漂移会失败"不敏感，只对"偏离示范轨迹"敏感。
* **(b) 从不早报**：proprio 策略整块执行 chunk，相邻 plan 的重叠区几乎不变，
  该信号的动态范围被压掉。这条与 Table 2 里 (b) 的低 AUROC 相互印证。
* `Ens.` 的 DP 行是 0/–：该 cell 的集成阈值从未被触发（见 Table 3 的同一现象）。

**关于 Δ 的口径**：`%early` 的分母是**全部失败 episode**（含未报警的），所以
"早报 + 未报" 加起来才等于 100%；`numbers.json` 里同时给了 `miss` 与 `detected`，
`fig4b` 用堆叠条画"早报/晚报/未报"。对超时型失败，`last_contact` 会退化到 episode
末尾，此时 Δ 是**上界**——Table 5 的 onset 因子给出三种定义下的对照（progress_stall
的中位 Δ 比 last_contact 大 ~60 步，正是这一效应）。

`figures/fig4a_lead_distributions.png`、`fig4b_early_bars.png` 已生成。

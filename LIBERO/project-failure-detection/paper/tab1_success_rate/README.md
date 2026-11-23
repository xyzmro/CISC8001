# Table 1 — `tab:nominal`：Nominal 与漂移下的成功率

```latex
\begin{table}[tb]
  \caption{Nominal and shifted success rates (\%) per policy, averaged over the three
  suites and three seeds. Shift severities are tuned so that shifted success falls in
  the 30--70\% band. Paraphrase does not apply to DP and FM (n/a).}
  \label{tab:nominal}
  \begin{tabular}{lccccc}
    \toprule
    Policy & Nominal & Layout & Occl. & Para. & Appear. \\
    \midrule
    DP       & - & - & - & n/a & - \\
    FM       & - & - & - & n/a & - \\
    SmolVLA  & - & - & - & -   & - \\
    \bottomrule
  \end{tabular}
\end{table}
```

生成文件：`table.tex`（上面这张，填好数）、`numbers.json`、`figures/`。

## 每个数字的定义

一个单元格 = **9 个数字的均值**（3 suites × 3 seeds），每个数字是该 (suite, seed)
下的成功率：

```
succ(suite, seed, condition) = 成功 episode 数 / 该条件下总 episode 数          (比例)
cell(policy, condition)      = 100 * mean_{suite,seed} succ(...)                (%)
n(policy, condition)         = 总 episode 数（写进 numbers.json，不写进表）
```

* `Nominal`：初始状态来自 **只跑 nominal 的 competence 选择**（见下），无扰动。
* `Layout` / `Occl.` / `Appear.`：`object_layout` / `occlusion` / `appearance` 三类扰动，
  每类用自己的 severity，**每类单独按 30–70% 带调参**（见下）。
* `Para.`：`paraphrase`（指令改写）。**DP/FM 训练时不吃语言**（per-task 策略），指令
  改写对它们没有因果作用，因此按协议记 `n/a` 而不是 `-`；SmolVLA 是语言条件策略，
  必须给出真实数字。

## 关键协议：三种“防作弊”规则

1. **competence 选择（只用 nominal）**：策略在名义分布下都解不了的任务，漂移下的失败
   没有意义。因此先用 *nominal-only* 的 probe rollouts 挑出策略能解出来的初始状态
   （`--n-probe`），再把这些初始状态用于校准/评估/漂移。**任何失败样本都不参与选择。**
2. **severity 调参（Table 1 的 caption 要求）**：对每个 shift family 在 magnitude 网格
   `{0.25, 0.35, 0.5, 0.65, 0.8}` 上小规模试跑，取 shifted success 最接近 50% 且在
   `[30, 70]%` 内的那个 magnitude；曲线全画在 `figures/fig1b_severity_curve.png`，
   论文里只报工作点，图里给出全貌（审稿人会问“为什么是这个强度”）。
3. **同一初始状态对齐**：漂移单元使用的初始状态与 nominal 校准/评估的初始状态同源，
   保证"同一任务同一初态、只变分布"，排除初态难度作为混杂因子。

## 数据来源与生成

```bash
PY=/home/yc27979/anaconda3/envs/libero/bin/python
export PYTHONPATH=$PWD CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0 PYOPENGL_PLATFORM=egl

$PY -m fdlib.paper.cli collect --preset local --policies dp fm       # -> runs/episodes
$PY -m fdlib.paper.cli analyze --preset local                        # -> runs/analysis
$PY -m fdlib.paper.cli finalize                                      # -> runs/aggregate
$PY paper/tab1_success_rate/make.py                                  # -> table.tex + figures
```

`make.py` 只读 `runs/analysis/*/episodes.json`（每 episode 的 `success` 与 `condition`），
不重跑仿真；`--preset paper` 用论文级规模（3 seeds × 10 tasks × 20 inits）。

## 可视化（`figures/`）

| 文件 | 内容 |
|---|---|
| `fig1a_success_bars.png` | 每策略 × 5 条件的成功率柱状图，带 Wilson 95% CI，并画出 30–70% 带 |
| `fig1b_severity_curve.png` | 成功率 vs magnitude（每个 shift family 一条线，标出选中的工作点） |
| `fig1c_per_suite.png` | 按 suite 拆开的成功率（检查是否被某个 suite 主导） |
| `fig1d_drop_from_nominal.png` | 相对 nominal 的绝对下降（百分点），论文正文里好写 |

## 验收清单

- [ ] 每个 policy × condition 的 n ≥ 30 episode（本地 preset 会达不到，`numbers.json` 里标注）
- [ ] 三个 shifted 条件全部落在 30–70%（否则 `severity_tuned=false` 写进 `numbers.json`）
- [ ] DP/FM 的 Para. 列是 `n/a`，SmolVLA 的 Para. 列是数字或 `-`（缺 checkpoint）
- [ ] nominal 成功率与所引用的策略报告值同量级；差异写进 README 的“reduced-scale”声明

## 如何接入 SmolVLA（把 `-` 变成数字）

1. 把 SmolVLA 权重（HF `lerobot/smolvla_base` 或自己微调的 checkpoint）放到
   `runs/ckpt/smolvla/`，或设 `SMOLVLA_CKPT=/path/to/ckpt`。
2. `fdlib/paper/learned.py::SmolVLAPolicy` 会自动加载（`lerobot` 缺失时会给出明确报错）。
3. 用同一套命令加 `--policies smolvla`。该策略吃指令文本，所以 `Para.` 列会自动有值。

## 本次实测（`--preset local`，`tag=local`）

跑过的协议：3 suites × task 0 × seeds {0,1,2}，`n_probe=10, n_cal=6, n_eval=3,
n_shift_inits=5, max_steps=250`；只有 `libero_spatial/seed0` 做了 severity 调参
（其余 magnitude=0.5），因此 `numbers.json` 里 `severity` 只有一条曲线。

| Policy | Nominal | Layout | Occl. | Appear. | 说明 |
|---|---|---|---|---|---|
| DP | 16.7 ± 24.0 | 2.2 ± 6.3 | 24.4 ± 36.2 | 21.7 ± 30.9 | **只在 `libero_spatial` 有 competence（50%），object/goal 三个 seed 全部 0%** |
| FM | 0.0 | 2.9 ± 7.0 | 0.0 | 0.0 | flow-matching 头在本机规模下没有达到可用 competence（0–1/25） |
| kNN-BC | 73.3 ± 17.0 | 42.2 ± 41.6 | 86.7 ± 18.9 | 66.7 ± 24.9 | 免训练 stand-in，唯一稳定落在 30–70% 带的策略 |

三个必须知道的结论：

1. **0% 也是测量值**：`build_tab1` 从 **采集 manifest**（而不是分析文件）统计成功率，
   因此"解不出来"的 run 会以 0% 出现在表里，而不是消失。这是"没有测量"和"测到零"
   的区别——前者会悄悄把弱的策略从表里删掉。
2. **三个 shifted 条件没有全部落进 30–70% 带**：severity 只在 1 个 cell 上调过，
   其余用默认 0.5。要满足 caption 需要跑 `--tune`（每个 shift × 6 个 magnitude ×
   `tune_inits` 个初态），成本约为采集中等开销；`fig1b` 会给出完整曲线。
3. **`Occl.` 对 proprio 策略几乎无影响**（DP 24%、kNN 87%），因为这些策略不看图像；
   要研究遮挡必须换成视觉条件策略（见 §6b）。

`figures/fig1a_success_bars.png`、`fig1b_severity_curve.png`、`fig1c_per_suite.png` 已按
上述数字生成。

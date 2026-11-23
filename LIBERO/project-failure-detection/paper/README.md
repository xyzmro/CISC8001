# `paper/` — 论文五张表：数据、代码、图

**新增 SmolVLA / 跨策略实验（协议 v2）**：入口与环境说明见
[`experiments/smolvla/README.md`](experiments/smolvla/README.md)，一键入口是
`bash paper/run_smolvla.sh`。官方 `lerobot/smolvla_libero` 权重可直接下载，默认固定版本。
新协议独立划分 fit/cal/eval，默认关闭使用失败标签的监督集成，并修正小样本 conformal 阈值。
下文原始运行记录及 `tab*/` 中现存数字属于旧协议，不应当作 v2 的结果；
其中旧的“校准集过小时截断为 max(cal)”做法已被 +∞ 阈值取代。
新实验产物默认写入独立的 `runs-smolvla/`，实际 SmolVLA 仿真尚未运行。

本目录把论文里的 **5 张表**变成可复现的产物。每张表一个子目录：

```
tabX_xxx/
├── README.md      # 这张表的定义、每个数字怎么算、生成命令、验收清单
├── make.py        # 从 runs/ 的产物生成 table.tex + figures/ + numbers.json
├── table.tex      # 生成的 LaTeX（\input 即可，骨架与论文里完全一致）
├── numbers.json   # 表里每个数字 + n + seed 数 + 缺失原因
└── figures/       # 这张表的可视化（PNG）
```

共享的实验代码在 **`fdlib/paper/`**，rollout / 分析产物在仓库根的 **`runs/`**（不进 git）。

```
runs/
├── ckpt/                 # 训练好的策略权重（DP / FM）
├── episodes/             # 原始逐 episode 产物（npz：raw descriptors + actions + progress + labels）
├── analysis/             # 每个 (policy, suite, seed) 的逐 episode 分数矩阵（npz + json）
└── aggregate/            # 跨 seed/suite 聚合后的表数据（json，make.py 只读这个 + analysis）
```

## 五张表

| 目录 | 论文中的表 | 关键量 | 可视化 |
|---|---|---|---|
| [`tab1_success_rate`](tab1_success_rate/README.md) | `tab:nominal` | 每策略在 nominal / 4 类漂移下的成功率（%），severity 调到 30–70% 带 | 成功率柱状图、severity 调参曲线 |
| [`tab2_auroc`](tab2_auroc/README.md) | `tab:auroc` | (policy × signal × shift) 的 episode 级 AUROC + Avg + Ens + Oracle | 3 个策略各一张 5×4 热图 + Avg 条形图 |
| [`tab3_conformal`](tab3_conformal/README.md) | `tab:conformal` | α=0.05 下 FPR_nom / FPR_shift / TPR（best/worst single + Ens） | 实际 FPR vs 名义 α 曲线、TPR 条形图、报警时间线 |
| [`tab4_lead_time`](tab4_lead_time/README.md) | `tab:lead` | 提前量中位数 Δ 与 %early（按 signal × policy 池化） | 提前量分布箱线图、%early 条形图、报警 vs onset 示例 |
| [`tab5_ablation`](tab5_ablation/README.md) | `tab:ablation` | K、density model、时间分箱 J、聚合方式、onset 定义、校准集大小 n、α | 每个因子一张曲线/柱状图 |

## 协议（论文级 vs 本机可跑）

| 项 | 论文要求 | 本机默认 (`--preset local`) | 说明 |
|---|---|---|---|
| suites | 3 (`libero_spatial`, `libero_object`, `libero_goal`) | 同左 | 三个数据集本机都有 |
| tasks / suite | 10 | 2（可 `--tasks all`） | 10 tasks × 3 suites × 3 seeds 的 rollout 量是数小时到数天级 |
| seeds | 3 | 3 | 0,1,2 |
| 校准集 n_cal | 100 | 12 | Table 5 会在 25/50/100 上做敏感性；本机受限 |
| nominal 评估集 | — | 6 | 只用于 FPR_nom |
| 每 shift 的 init 数 | 20 | 6 | 决定 TPR/FPR 的分辨率 |
| α | 0.05 | 0.05 | Table 3/4 用 0.05，Table 5 扫 0.01/0.05/0.10 |
| 策略 | DP, FM, SmolVLA | 见下 | SmolVLA 需要外部 checkpoint，见 §“策略状态” |

`--preset paper` 就是上表左列，用来在更大算力上直接复现论文数字；两种 preset 走**完全相同**的代码路径。

## 策略状态（重要，不要造假）

| 策略 | 实现 | 本机能否产出数字 | 说明 |
|---|---|---|---|
| **DP** | `fdlib/paper/learned.py::DiffusionPolicy`（DDPM，K 次采样解码，动作块 H=8） | ✅ 可训练 | *reduced-scale*：ResNet18 视觉 + FiLM-MLP 去噪头，per-suite 多任务 BC；不是论文里 1D-UNet 的原版规模，README 里明确标注 |
| **FM** | `FlowMatchingPolicy`（rectified flow，Euler ODE 采样 K 次） | ✅ 可训练 | 同上，与 DP 共享 backbone，仅训练目标/采样器不同 |
| **SmolVLA** | `SmolVLAPolicy` 适配器（读 HF/lerobot checkpoint） | ⚠️ 需 checkpoint | 本机没有 SmolVLA 权重；无权重时所有单元格输出 `-` 并在 `numbers.json` 写明原因。**绝不用别的模型冒名** |
| (stand-in) | `StateRetrievalPolicy`（kNN-BC，免训练） | ✅ | 仅用于管线自检，**不进论文表格**（`--policy state_retrieval` 时表里不出这一行） |

## 一键流程

```bash
cd project-failure-detection
export PYTHONPATH=$PWD CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0 PYOPENGL_PLATFORM=egl
PY=/home/yc27979/anaconda3/envs/libero/bin/python

$PY -m fdlib.paper.cli train   --preset local            # 训练 DP + FM（可并行两卡）
$PY -m fdlib.paper.cli collect --preset local            # 全部 rollout -> runs/episodes
$PY -m fdlib.paper.cli analyze --preset local            # 信号/校准/集成 -> runs/analysis
$PY -m fdlib.paper.cli finalize                          # -> runs/aggregate + 5 张表 + 图
```

`finalize` 之后每张表的 `table.tex` 就是论文里那张表的填充版本，`numbers.json` 记录
每个数字的来源（哪些 seed、哪些 suite、n 是多少、缺省原因）。

## 三个必须写进论文的诚实声明

1. **DP/FM 是 reduced-scale 复现**：动作块生成头是 FiLM-MLP（不是 1D-UNet），视觉
   backbone 是 ResNet18（ImageNet 初始化、可选微调）。它们抓住的是“多峰动作分布 +
   采样分歧”这一机制，绝对成功率低于官方实现。
2. **SmolVLA 单元格**：没有 checkpoint 就是 `-`。填法见 `tab1_success_rate/README.md`
   的“如何接入 SmolVLA”。
3. **onset 标签**：`last contact` 用物体速度阈值（来自仿真，只有标签用，信号从不使用），
   `progress stall` 用 progress 平台期，`fixed T-50` 是下界式参照。Table 5 把三者都报出来，
   正是为了让读者看到提前量对 onset 定义的敏感性。

## 目录约定

* 所有产物路径由 `fdlib/paper/protocol.py::Protocol.out_root` 决定，默认 `runs/`。
* `paper/tab*/make.py` **只读** `runs/`，不做任何仿真/训练；可以随时重跑。
* 每个 `make.py` 都可 `--preset local|paper`，保证表与图来自同一份聚合结果。

## 5. 代码地图（谁生成哪个数字）

| 步骤 | 入口 | 写入 | 说明 |
|---|---|---|---|
| 训练 | `cli train` → `fdlib/paper/train.py` | `runs/features/`, `runs/ckpt/` | 冻结视觉特征缓存 + DP/FM 训练 |
| Rollout | `cli collect` → `fdlib/paper/collect.py` | `runs/episodes/<tag>/` | competence probe、severity 调参、nominal/shifted |
| 打分 | `cli analyze` → `fdlib/paper/analysis.py` | `runs/analysis/<tag>/` | 五信号、episode 级 conformal、LOSO 集成、oracle |
| 消融 | `cli ablate` → `fdlib/paper/analysis.py::ablate_all` | `runs/aggregate/<tag>/ablation.json` | 六个离线因子，全部在缓存上重算 |
| K 扫描 | `cli sweep-k` → `fdlib/paper/aggregate.py::sweep_samples` | `runs/aggregate/<tag>/samples_k.json` | 读 `<tag>-K<k>` 各 tag 的分析结果，补 Table 5 的 `(a) samples K` 行 |
| 聚合 | `cli finalize` → `fdlib/paper/aggregate.py` | `runs/aggregate/<tag>/table*.json` | “对 3 suite×3 seed 平均”的唯一实现处 |
| 出表/出图 | `fdlib/paper/tables.py`, `figures.py` | `paper/tab*/table.tex`, `figures/` | 表格骨架与论文逐字符一致 |

## 6. 实现过程中发现并修掉的两个“静默错误”（值得写进论文附录）

1. **示范图像的上下翻转**：LIBERO 的 `*_demo.hdf5` 里 `agentview_rgb` 存的是 robosuite
   **原始**相机缓冲，而 `fdlib.envs.obs_images`（以及所有评测、信号、SmolVLA 适配器）
   用的是翻正后的图像。实测同一初始状态下，示范帧与 env 原始帧相关系数 **+0.84**，
   与翻正帧 **−0.40**。若不翻转，BC 策略训练/推理的特征分布系统性错位（本机实测
   成功率从 0/6 起步）。修复位置：`fdlib/paper/train.py::iter_demos`，并写进 docstring。
2. **多峰动作分布的“均值执行”**：生成式策略的 K 个样本若取均值，会在两个模态之间
   插值出无效动作（DP 文献里只在*时间维*做聚合，不在*样本维*）。改为执行 **medoid**
   （离样本均值最近的样本），既保留模态、又让 Table 5 的 K 消融是真正的行为消融。
   修复位置：`fdlib/paper/learned.py::_GenerativeChunkPolicy.act`。同时按 DP 的部署方式
   **整块执行 H 步再重规划**（而不是每步只取 chunk[0] 重采样），否则 chunk 的时间一致性
   被丢掉、策略会漂移。
3. **DDIM 采样数值爆炸**：cosine 调度末端 $\bar\alpha_T\approx 2\times10^{-4}$，
   $x_0=(\sqrt{\bar\alpha_T})^{-1}(x_T-\sqrt{1-\bar\alpha_T}\epsilon)$ 会把 $\epsilon$
   的微小误差放大 70 倍 → 动作出现 $10^{35}$/NaN。修复：每步把预测的 $x_0$ clamp 到
   $\pm 3$（`x0_clip`，DDPM 的 `clip_denoised` 标准做法）。
   实测修复后同分布动作复现误差 L1 = 0.01–0.12（动作量纲），说明去噪头本身学得很好。

## 6b. 条件模态的选择（本机实测结论，直接影响表格的可信度）

| 配置 | `libero_spatial` t0 nominal probe 成功率 | 说明 |
|---|---|---|
| 冻结视觉特征 + proprio（`--cond-mode vision`） | **0/6** | 臂在动（末端位移 0.48×0.10×0.78 m）但完不成任务 |
| 仅 proprio + phase + task（`--cond-mode proprio`） | **4/6（competence ok）** | 本仓库表格用的配置 |

结论与解释：
1. `fdlib/features.py` 的编码器为了做密度信号必须 **L2 归一化**，这丢掉了位置/尺度
   信息；抓取需要 ~1 cm 精度，视觉路径因此几乎不可控。
2. LIBERO 的评测初始状态**就是示范的初始状态**，proprio（末端位姿 + 关节角）+ 相位
   足以定位示范中的对应片段——这正是 kNN-BC 能工作、proprio-DP 也能工作的原因。
3. 因此表格里 DP/FM 使用 `cond_mode=proprio` 的 reduced-scale 模型，并在
   `numbers.json` 的 `config.cond_mode` 中如实记录；视觉路径的数字作为
   附录里的 negative control 一并保留（`runs/ckpt/*__libero_spatial.pt`）。

要让视觉路径也可用，需要端到端微调骨干（`train.py` 里把 encoder 从 frozen 改成
可训练；本机 2×A6000 上大约 +3 倍显存/时间），或接一个**真正的**官方 DP/FM 实现
（例如 LeRobot 的 `DiffusionPolicy`）：后者需要新增一个 `BasePolicy` 适配器类
（在 `act()` 里做 obs 预处理 + 归一化/反归一化 + 动作队列），因为 `--ckpt` 只是把
路径传给现有的 `DiffusionPolicy`/`FlowMatchingPolicy`，**不能**直接吃不同架构的权重。

⚠️ **换 `cond_mode` 重训时的权重优先级陷阱**：`runs/ckpt/` 里同时存在
`dp__<suite>.pt`（vision）与 `dp__<suite>__proprio.pt`（proprio）时，加载器
**优先选 `__proprio`**（`learned.py::make_paper_policy`）。于是 `COND_MODE=vision`
重训完成后 collect 仍会加载旧的 proprio 权重，表格数字毫无变化。
换模态前先 `mv runs/ckpt/*__proprio.pt runs/ckpt/stale/`；两者同时存在时加载器现在会打印
`[ckpt] <kind>/<suite>: using ...; also on disk: ...` 提示实际用的哪一个。

## 7. 本机实测吞吐（用于规划论文级预算）

| 项 | 实测 | 备注 |
|---|---|---|
| 特征缓存 | 50 demos ≈ 0.3–3 s | 已在缓存里时 0.3 s；首次解码 hdf5 约 3 s |
| DP/FM 训练 | 62k transitions, 60 epochs ≈ 4–5 min (1×A6000) | 头是 MLP，视觉骨干冻结 |
| kNN-BC rollout | 5–7 s / episode (200–250 步) | 纯 env + 特征 |
| DP rollout | ~20 s / episode (250 步) | 35 ms/步（含 20 步 DDIM + 编码） |
| 分析（1 run） | 3–10 s | 五信号 + conformal + 集成 + oracle |
| 消融（1 run） | 30–90 s | 重算 3 种 density × 4 种 J × 2 种聚合 |
| 一次 `local` 全流程 | ≈ 2–3 h（双卡并行收集） | 见 `run_full.sh` |

## 7b. 一键跑完：`paper/run_full.sh`

```bash
bash paper/run_full.sh                            # paper preset，7 个 stage，双卡并行
STAGES="analyze ablate finalize" bash paper/run_full.sh   # 只刷表/图（分钟级）
ENABLE_K_SWEEP=1 bash paper/run_full.sh           # 顺带补 Table 5 的 (a) samples K
```

| stage | 实际命令 | 产物 | 吃 GPU | 备注 |
|---|---|---|---|---|
| `train` | `cli train` | `runs/ckpt/*.pt` | ✅ | 只训练 `dp`/`fm`；`knn` 是检索基线、`smolvla` 是适配器，自动跳过 |
| `collect` | `cli collect` | `runs/episodes/<tag>/` | ✅ | 按 policy 分卡并行；已有 manifest 的 cell 自动跳过 |
| `ksweep` | `collect`+`analyze` × K | `runs/episodes/<tag>-K<k>/` | ✅ | 仅 `ENABLE_K_SWEEP=1`；K 由 `KS` 指定 |
| `analyze` | `cli analyze` | `runs/analysis/<tag>/` | ❌ | 五信号 + conformal + LOSO 集成 + oracle |
| `ablate` | `cli ablate` | `runs/aggregate/<tag>/ablation.json` | ❌ | 六个离线因子 |
| `sweepk` | `cli sweep-k` | `runs/aggregate/<tag>/samples_k.json` | ❌ | 让 `(a) samples K` 行出现在 `table.tex` 里 |
| `finalize` | `cli finalize` | `paper/tab*/{table.tex,numbers.json,figures/}` | ❌ | 只读 `runs/aggregate/`，所以表和图永不打架 |

环境变量（全部可选，括号内为默认值）：

| 变量 | 作用 |
|---|---|
| `PRESET` (`paper`) / `TAG` (`$PRESET`) | 规模档位与产物目录名 |
| `POLICIES` (`dp knn`) | 参与的角色；`SMOLVLA_CKPT` 有值时自动追加 `smolvla` |
| `COND_MODE` (`proprio`) / `EPOCHS` (`120`) | 训练配置（见 §6b） |
| `STAGES` (七步全跑) | 只跑其中几步，例如 `"analyze ablate finalize"` |
| `TUNE` (`1`) / `NO_SKIP` (`0`) | severity 调参 / 强制重采（默认跳过已完成的 cell） |
| `N_TASKS` `N_CAL` `N_EVAL` `N_PROBE` `N_SHIFT_INITS` `MAX_STEPS` `N_SAMPLES` `SEEDS` `SUITES`（空=用 preset） | 预算覆盖 |
| `ENABLE_K_SWEEP` (`0`) / `KS` (`2 4 8 16`) | 是否做 K 扫描及其取值 |
| `GPU0` `GPU1` (`0` `1`) | 两张卡的分工（按 policy / K 轮转） |
| `OUT_ROOT` (`runs`) / `PAPER_DIR` (`paper`) / `LOG_DIR` (`logs/full-$TAG`) | 想完全不碰现有产物就指向别处 |

行为保证：`set -euo pipefail` + 陷阱，任何 stage 失败会打印日志目录并以非零退出；因为
`collect` 跳过已有 manifest、`finalize` 只读聚合结果，**同一条命令重跑就是断点续跑**。
自测过的方式：`PRESET=smoke OUT_ROOT=/tmp/x/runs PAPER_DIR=/tmp/x/paper bash paper/run_full.sh`
（不会碰 `runs/` 与 `paper/`）。

## 8. 本次已产出的东西（`tag=local`）

| 产物 | 位置 | 状态 |
|---|---|---|
| 表 1 | `paper/tab1_success_rate/{table.tex,numbers.json}` | ✅ 3 policies（DP / FM / kNN-BC）× 5 条件 |
| 表 2 | `paper/tab2_auroc/{table.tex,numbers.json}` | ✅ DP / kNN-BC 各 7 行（FM 无成功 episode ⇒ `-`） |
| 表 3 | `paper/tab3_conformal/{table.tex,numbers.json}` | ✅ best/worst single + Ens. |
| 表 4 | `paper/tab4_lead_time/{table.tex,numbers.json}` | ✅ 6 行 × 2 策略 × (Δ, %early) |
| 表 5 | `paper/tab5_ablation/{table.tex,numbers.json}` | ✅ 6/7 因子（`(a) samples K` 已有管线支持，未跑采集 ⇒ 本机不出该行） |
| 图 | `paper/tab*/figures/*.png` | ✅ 17 张（`fig2a` 每个 policy 一张；开 K 扫描再多 `fig5a_samples_k.png`） |
| 原始产物 | `runs/{episodes,analysis,aggregate,ckpt,features}` | ✅ 25 个 run（knn 9 / dp 9 / fm 7），其中 12 个可打分 |

规模（`--preset local`，`tag=local`）：3 suites × task 0 × seeds {0,1,2}，
`n_probe=10, n_cal=6, n_eval=3, n_shift_inits=5, max_steps=250`。
FM 的采集在收尾时仍在跑（7/9），但它全线 0–1/25 success，补齐这 2 个 run 不改变任何结论。

**还没做、且必须做的（按优先级）**

1. **SmolVLA**：本机无 checkpoint ⇒ 三张表里 SmolVLA 全部 `-`。设 `SMOLVLA_CKPT` 后
   重跑 `collect/analyze/finalize` 即可；`Para.` 列会自动有值（只有它吃语言）。
2. **DP/FM 的 competence**：目前只有 `libero_spatial` 的 DP 达到 50%，object/goal 为 0%，
   FM 全线 0–1/25。要么端到端微调视觉骨干，要么换官方 1D-UNet 实现（见 §6b）。
3. **n_cal ≥ 50**：现在 6 条校准 episode 让 conformal 阈值退化为 `max(cal)`，
   Table 3 的 FPR$_{nom}$=0.67–1.00 与 Table 5 的 α 三档相同都是这个原因。
4. **K 扫描**：`ENABLE_K_SWEEP=1 bash paper/run_full.sh`（已实现：`cli sweep-k` 会把
   `<tag>-K<k>` 的四个分析聚合成 `samples_k.json`，`table.tex` 里自动多出 `(a) samples K`
   行；自测已跑通，只是本机还没花时间做 4 次完整采集）。
5. **severity 调参**：`--tune` 只在 1 个 cell 上跑过，Table 1 的 Layout 列（DP 2.2%）
   远在 30–70% 带之外。
6. **任务数**：每 suite 只用了 task 0（时间预算），论文需要 10 个任务。


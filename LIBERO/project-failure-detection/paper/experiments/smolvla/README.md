# SmolVLA / 跨策略失败检测实验（协议 v2）

研究目标：在 LIBERO-Spatial / Object / Goal 中，比较 DP、非 VLA 的 FM 和
SmolVLA 的五种运行时失败检测信号。主实验只用成功的正常轨迹拟合检测器、校准阈值；
失败标签只用于最终评价。OpenVLA-OFT 仍是未来扩展，本入口没有实现它。

**状态：已在本机 `cisc8001` 环境与 RTX 5090 上跑通官方 SmolVLA 的真实小规模实验。**
本次验证产物在 `runs-cisc8001-smolvla/`，tag 为 `runtime_smoke`；完整跨策略研究仍需
正式训练及更大样本。`plan` 的输出不是实验结果，单元测试中的模拟策略也不产生论文数字。
旧 `paper/tab*/` 是协议 v1 的历史产物，不与本实验合并。脚本新运行默认写入 `runs-smolvla/`。

## 官方模型与输入约定

官方已提供 [lerobot/smolvla_libero](https://huggingface.co/lerobot/smolvla_libero)，
无需先自行微调基础模型。默认固定 revision
`a24f1f380461b665158d52acd140152c79e8b36d`；实际下载的 snapshot revision 会写入 episode 元数据。
这份权重约 907 MB，还需要 VLM/tokenizer 及检测器视觉编码器资源。`plan` / `preflight`
不会下载权重；`collect` 首次加载时通过 Hugging Face 下载并缓存。

适配器目标 API 为 **LeRobot 0.4.3**。按照 checkpoint 的 config 和保存的 processors：

| 输入/输出 | 约定 |
|---|---|
| 主相机 | `agentview_image` → `observation.images.camera1` |
| 腕部相机 | `robot0_eye_in_hand_image` → `observation.images.camera2` |
| 图像 | 仿真渲染 256×256，原始 RGB 同时翻转高和宽；后续尺寸处理由模型完成 |
| 状态 | 末端位置 3 + 四元数转轴角 3 + 两指位置 2，共 8 维 |
| 语言 | 每个 episode 实际使用的指令，包括 paraphrase；由 checkpoint tokenizer 编码 |
| 动作 | checkpoint postprocessor 反归一化后的 7 维相对末端动作，按环境动作范围裁剪 |

相机方向和状态约定依据 [官方 LIBERO processor](https://github.com/huggingface/lerobot/blob/v0.4.3/src/lerobot/processor/env_processor.py)。
默认模型自带 50 步动作块；本研究取前 H=8 步计算信号，默认每执行 1 步重新规划。
K 次采样使用相同观测和独立噪声，一次 `predict_action_chunk` 返回完整动作块，
再执行最接近样本均值的一个真实样本。不会反复调用动作队列接口，也不会复制单步动作充当轨迹。

替换 checkpoint 时用 `--ckpt 本地目录或HF模型ID`，必要时用
`--ckpt-revision 提交号 --smolvla-config 自定义JSON`。相机、状态和动作维数不匹配会报错。
配置示例见 [input_config.json](input_config.json)。只有官方默认模型会自动使用上述固定 revision；
其他 Hub 模型未指定 revision 时解析当时的 main，并记录解析后的提交号。

## 环境与运行

使用 `cisc8001` 独立环境，避免旧 LIBERO 的 Python 3.8 / torch 1.x 依赖与 LeRobot 冲突。
本机环境路径为 `/home/adventure/anaconda3/envs/cisc8001`，激活时自动设置项目路径、
LIBERO 配置、模型缓存和 EGL。模型缓存位于工作区的 `.cache/huggingface` 和 `.cache/torch`。
在其他机器重建时，从项目目录执行：

```bash
cd LIBERO/project-failure-detection
conda env create -f environment-cisc8001.yml
conda activate cisc8001
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-cisc8001.txt
python -m pip install --no-deps -e ..
```

先查看计划和环境检查（无需下载模型）：

```bash
python -m fdlib.paper.cli plan --preset smolvla_smoke
python -m fdlib.paper.cli preflight --preset smolvla_smoke --report results/smolvla-preflight.json
```

`preflight` 检查依赖、版本及 CUDA，缺失时退出码为 2；它不代表已通过模型推理或渲染验证。
运行 smoke：

```bash
bash paper/run_smolvla.sh
# 指定解释器：PY=/path/to/env/bin/python bash paper/run_smolvla.sh
# CPU 或 OSMesa 仅在该机器实际支持时选用：DEVICE=cpu PYOPENGL_PLATFORM=osmesa ...
```

默认是 1 个任务、1 个 seed、K=2，每个 fit/cal/eval 组各 2 个初始状态，四类偏移。
这只验证连接与输出。α=0.05 且成功校准 episode 少于 19 时，episode 阈值为 +∞，
不报警是正确的小样本行为；JSON 中用 `null` 表示该阈值，不能把 smoke 的零误报解释为可靠性。

完整 SmolVLA 分支（3 suites × 10 tasks × 3 rollout seeds）：

```bash
PRESET=cross_arch TAG=cross_arch bash paper/run_smolvla.sh
STAGES="ablate finalize" PRESET=cross_arch TAG=cross_arch bash paper/run_smolvla.sh
```

与 DP/FM 合并时使用同一个 out-root/tag、相同参数和初始状态划分；先准备能完成任务的 DP/FM 权重：

```bash
python -m fdlib.paper.cli train --preset cross_arch --policies dp fm --cond-mode vision --out-root runs-smolvla
python -m fdlib.paper.cli collect --preset cross_arch --policies dp fm --out-root runs-smolvla
python -m fdlib.paper.cli analyze --preset cross_arch --out-root runs-smolvla
python -m fdlib.paper.cli ablate --preset cross_arch --out-root runs-smolvla
python -m fdlib.paper.cli finalize --preset cross_arch --out-root runs-smolvla --paper-dir runs-smolvla/paper/cross_arch
```

训练成功不等于策略具备足够任务能力，须先读正常条件成功率。现有 DP/FM 是 reduced-scale 实现，
不能声称复现了官方模型表现。多个 rollout seeds 使用同一 checkpoint，并不代表独立训练 seeds。
对比配置要记录训练数据、预训练、容量、输入模态、原生动作块长度和执行频率；
SmolVLA 也是 FM 动作头，因此这个对比不能单独归因于“生成目标”。

## 数据划分与评价

- 每个任务先按 seed 分配互不重叠的 `fit / cal / eval` 初始状态，再执行任何策略。
  不按某个策略的成功结果挑选测试初始状态；不同策略使用相同划分。
- `cross_arch` 每任务请求 8 / 24 / 12 个初始状态。预算表示尝试数，成功数另记；
  当初始状态池较小时按比例缩减并记录实际分配，不复制轨迹凑数。
- 检测器只拟合 `fit` 中的正常成功 episode；阈值只使用 `cal` 中的正常成功 episode。
  `eval` 中所有任务结果用于评价，正常误报率的分母仅包含正常成功 episode。
  缺少成功的 fit/cal 时报告不可分析，不用测试数据补位；没有正常成功测试样本时误报率不可估计。
- 默认各策略使用相同固定扰动强度 0.5。若启用 `--tune`，会额外保留独立的 tuning 初始状态；
  调整难度会使用任务成败结果，必须作为另一种实验设置报告，不能混入固定强度对比。
- 五种主信号为动作分歧、时间不一致、图像密度、时间条件状态密度、多模态异常。
  默认关闭监督集成。`--include-supervised-baselines` 才启用使用其他偏移失败标签的 LOSO 对照；
  表中标注 `Ens. (sup.)`。Oracle 是使用测试标签的事后选择参考，不是可部署检测器。
- 校准使用精确的第 `ceil((n+1)*(1-alpha))` 个次序统计量，秩超过 n 时阈值取 +∞。
  名义误报保证以校准和测试 episode 可交换等假设为前提，分布偏移下不保证误报率。
- 报告 episode AUROC/AUPRC、正常与偏移成功样本上的 FPR、失败样本上的 TPR、
  提前检测比例以及提前量。提前量同时使用三种运动/时间代理起点；这些不是人工确认的不可逆失败时刻。
- 报警使用当前及过去的滑动窗口；完整 episode 的最大分数只用于离线排序。
  `timing_ms` 记录策略推理（包含 K 采样）和在线特征提取耗时，不包括离线密度评分，
  因此不能据此宣称完整监控器已满足实时控制预算。

## 产物与验证

`runs-smolvla/episodes/<tag>/` 保存逐 episode 特征、指令、checkpoint 来源和耗时；
`analysis/<tag>/` 保存分数与指标；`paper/<tag>/tab*/` 保存表格、原始数字和图。
缺失模型或某个 cell 执行出错会写明原因，采集命令非零退出，后续步骤不会把失败采集当成完成。
已完成且配置一致的采集可恢复；更换配置要更换 tag 或显式 `--no-skip`。

无需模型权重的回归测试（需要 numpy、torch、torchvision）：

```bash
python -m unittest discover -s tests -v
```

这些测试覆盖独立动作块采样、处理器调用、语言扰动传递、数据隔离、有限样本阈值及离线分析到表格的连接。
真实验收仍需依次检查：环境渲染、SmolVLA 正常任务能力、四类偏移采集、足够的成功校准数据及最终图表。

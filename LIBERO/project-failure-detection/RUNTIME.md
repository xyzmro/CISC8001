# cisc8001 运行环境

本机环境已安装在 `/home/adventure/anaconda3/envs/cisc8001`。

已完成的实验产物统一整理在工作区 [`result/`](../../result/README.md)，
其中有 SmolVLA 表格与图片、DP/FM 验证结果、kNN 演示视频及环境日志。

```bash
conda activate cisc8001
cd /home/adventure/Work/CISC8001/LIBERO/project-failure-detection

# 查看依赖、GPU 和实验配置
python -m fdlib.paper.cli preflight --preset smolvla_smoke

# 官方 SmolVLA 小规模实验：采集 → 分析 → 图表
bash paper/run_smolvla.sh
```

激活环境时会设置项目导入路径、LIBERO 数据/资产配置、EGL 渲染，以及模型缓存目录。
默认脚本使用单张 GPU；双卡机器可给 `paper/run_full.sh` 设置 `GPU1=1`。
在限制 GPU 访问的沙箱内，CUDA 检查可能失败；本机终端和允许访问 GPU 的执行环境已验证可用。

| 组件 | 已安装版本 |
|---|---|
| Python | 3.10.22 |
| PyTorch / torchvision | 2.7.1+cu128 / 0.22.1+cu128 |
| GPU | NVIDIA GeForce RTX 5090，32 GB |
| LeRobot / Transformers | 0.4.3 / 4.57.6 |
| NumPy | 2.2.6 |
| robosuite / MuJoCo / robomimic | 1.4.0 / 3.2.3 / 0.2.0 |
| OpenCV | 4.12.0.88 |
| TorchCodec | 0.4.0 |

本次实际验证包括依赖一致性、CUDA 运算、双相机渲染、示范动作回放、
原版 LIBERO 训练模块导入、20 项回归测试、DP/FM 短训练与仿真采集，以及官方 SmolVLA 动作预测。
DP/FM 的验证权重只训练了 1 个 epoch、2 条示范，保存到 `runs-cisc8001-validation/`，
用途是检查训练与加载流程，正式对比需要另行充分训练。

原有快速演示产物在 `results/cisc8001-demo/`；SmolVLA 的本次运行使用
`runs-cisc8001-smolvla/` 和 tag `runtime_smoke`。
SmolVLA 已完成采集、分析、离线消融与图表导出，共运行 14 个回合（含拟合与校准回合），
生成 5 张表和 13 张图。成功校准数据只有 1 个回合，因此 α=0.05 的 episode 阈值为正无穷；
这轮运行不能用来证明检测器的误报率或提前预警能力。
实验解释及数据划分见 [SmolVLA 实验说明](paper/experiments/smolvla/README.md)。
小规模运行不构成正式的跨策略研究结论。

已缓存的资源包括：

- `lerobot/smolvla_libero`，revision `a24f1f380461b665158d52acd140152c79e8b36d`。
- `HuggingFaceTB/SmolVLM2-500M-Video-Instruct`，revision `4cde9d208e19519c36917aa170fffc7e381aa0ad`，含 tokenizer 和 processor。
- MobileNetV3-Large 与 ResNet-50 的 ImageNet 权重。

Hugging Face 缓存在工作区 `.cache/huggingface/`，视觉编码器缓存在 `.cache/torch/`。
这套默认 SmolVLA 运行已具备离线资源，可在运行命令前设置
`HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`。其他模型或编码器首次使用时仍需下载。

重建环境使用 [environment-cisc8001.yml](environment-cisc8001.yml) 和
[requirements-cisc8001.txt](requirements-cisc8001.txt)。CMake 和 make 要先于 pip 依赖安装，
用于构建旧版 `egl_probe`；系统还需提供 C/C++ 编译器。LeRobot 的 `rerun-sdk` 要求 NumPy 2，
因此不能直接叠加原版 LIBERO 的旧依赖锁定文件。

完整安装日志、实际版本快照和运行验证日志在工作区 `runtime-logs/`；其中
`pip-freeze.txt`、`environment-resolved.yml` 记录本机环境，`conda-explicit.txt` 只包含 conda 部分。
PyTorch CUDA wheel 重建时仍需使用环境文件中注明的官方 `cu128` 下载源。

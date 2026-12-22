# 从 Wan2.2-TI2V-5B 到逐视图自回归扩散
## Atlas 核心机制的单场景复现实验

**实验发布包 v1.1 · 2026-12-17 · 研究原型 · 不含权重和训练结果**

> 给定带相机和采集时间的两张 RGB 图像，指定另外两个相机与时间，模型能否先生成第三张，再以这张生成图为历史生成第四张？在计算开销很小的情况下，它是否真的会分别利用相机、采集时间和历史图像？

本包是独立的研究任务书和参考实现。以官方 `Wan-AI/Wan2.2-TI2V-5B-Diffusers` 的预训练 DiT 和 VAE 初始化，验证 Atlas 的十项核心机制及少量场景的可解释过拟合。先完成内置单场景实验，再考虑真实采集数据。研究优先级高于视频观感。没有限定 RTX 3090 或 24 GB 显存。

Wan2.2 5B 的逐图 latent 有 48 个通道，VAE 空间步长为 16，DiT 空间 patch 为 2×2 latent。RICE 射线取自对应的 32×32 像素 patch 中心。短试跑默认使用 128²，每视图 16 token。正式 fit 和消融默认使用 256²，每视图 64 token，四视图双序列共 448 token。

### 交给另一个 Agent

把解压目录作为工作目录，给接手者下面这段任务即可。

> 请解压并完整阅读该实验发布包，首先阅读 AGENTS.md 和全部实验方案文档，理解我们的研究目标及必须保留的 Atlas 核心技术。以包内代码为初始实现，完成代码审查、环境部署、模型权重加载、训练调试、单场景过拟合及消融验证。允许修复工程问题和优化计算效率，但必须保留规定的核心算法机制。根据实际训练结果持续迭代，最终提交可运行的代码、模型权重、实验日志、可视化结果及完整实验报告。

### 最短启动路径

在解压后的根目录执行。下列命令假定已有 Python 3.10+ 和合适的 PyTorch。前三行无需 Wan 权重，安装依赖会访问软件源。GPU 阶段需要 CUDA、BF16 和模型权重。

```bash
python verify_package.py
python -m pip install -r requirements.txt
python run_experiment.py check
python run_experiment.py smoke
python run_experiment.py fit --samples 3
```

先看 `runs/fit/sample_773/truth_vs_generated.png`，每一行左边是真值，右边是生成图。对照 `control_scores.json`、`causality.json` 和 `loss.csv`。按运行手册独立开展去相机和去物理时间的消融，按收敛情况决定是否加做速度参数化对照。组合留出可在基线通过后作为扩展实验。每个实验创建新目录，重复运行请加 `--out runs/fit_02` 等新路径。

### CMU Panoptic 真实场景

`python -m panoptic` 提供第 `160906_band1` 序列的独立复现入口。两个实验都完整留出 `00_05`，对照组在原有四台相机之外补充 `00_26`。准备数据和离线检查使用 CPU。GPU 入口依次运行 5 步 smoke、独立训练 1,000 步，再评测相同输入、第 400/445 帧及种子 773/774/775。 [Panoptic 运行说明](docs/PANOPTIC_RUNBOOK.md)

### 如何阅读

| 文件 | 先解决的问题 |
|---|---|
| [AGENTS.md](AGENTS.md) | 研究意图、不可替换项、执行顺序、交付边界 |
| [01 实验方案](docs/01_EXPERIMENT.md) | 研究问题、样本划分、诊断、判定与下一步 |
| [02 架构与实现](docs/02_ARCHITECTURE.md) | 双序列掩码、RICE、RoPE、流匹配、张量及代码映射 |
| [03 运行手册](docs/03_RUNBOOK.md) | 环境、训练命令、真实数据接口、异常排查 |
| [04 依据与复现边界](docs/04_SOURCES.md) | 论文位置、官方权重、保留项与改动 |
| [05 结果模板](docs/REPORT_TEMPLATE.md) | 接手者须填的训练、对照和失败证据 |
| [atlas_core.py](atlas_core.py) | 编码、可见性、逐视图噪声、损失、LoRA |
| [wan_atlas_demo.py](wan_atlas_demo.py) | 合成数据、VAE、Wan 前向、训练、推理 |
| [run_experiment.py](run_experiment.py) | 七种执行模式及同一权重的多噪声复测 |
| [test_contract.py](test_contract.py) | 不下载权重的单元测试和小 DiT 反向测试 |
| [evaluate_controls.py](evaluate_controls.py) | 红盘质心、运动区误差、历史对照 |
| [verify_package.py](verify_package.py) | 解压后文件摘要与 Python 编译检查 |

### 本版实际状态

当前分支整合了此前 GPU 实验验证过的逐视图训练实现和两组留出流程。原始发布包保存在 Git 提交 `2be0a53`，历史验证与本次整合的检查范围见 [修改记录](CHANGES.md)。项目入口要求本地准备数据和 Wan2.2 权重。

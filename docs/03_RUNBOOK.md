# 03 运行与排错

## 1. 准备环境

建议在已有 CUDA PyTorch 的 Linux 工作站或服务器运行，Python 3.10+，推荐 3.11。主训练脚本需要 CUDA 的 BF16 支持，CPU 可做前置测试。默认入口使用一张显卡，多张卡可分别运行不同实验臂，并指定不同输出目录。项目读取 Diffusers 内部模块，依赖表固定到静态核对过的 0.36.0 版本。实际安装与设备兼容性须在接手环境验证。

在解压根目录执行。先用标准库验证包内摘要及 Python 可编译性。不要使用 `python -O`，否则断言会被忽略。

```bash
python verify_package.py
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False)"
python -m pip install -r requirements.txt
python -m pip check
python run_experiment.py check
```

check 不下载权重。它将创建本地随机初始化的两层小型 Wan DiT，验证两种头的前向反向、参数冻结、LoRA 梯度、条件编码、掩码与损失。只安装了 CPU PyTorch 时还可单独运行 `python atlas_core.py`。这个更小的测试不覆盖 Diffusers。

默认模型为 `Wan-AI/Wan2.2-TI2V-5B-Diffusers`，固定 revision 为 `4c6ca6c2ded5c79550a3ca25555efc561112891a`。代码只加载 `transformer/` 和 `vae/` 两个子目录。可在线按默认配置加载，也可先下载这两个子目录的全部配置、索引和权重，再通过 `--base /models/wan22_5b_diffusers` 加载。远程仓库可以用 `--revision` 指定另一个提交，比较和复测须使用同一套权重。使用本地目录时在报告里记录上游 revision 或文件摘要。

```bash
hf download Wan-AI/Wan2.2-TI2V-5B-Diffusers \
  --revision 4c6ca6c2ded5c79550a3ca25555efc561112891a \
  --include 'transformer/*' 'vae/*' \
  --local-dir /models/wan22_5b_diffusers
python run_experiment.py smoke --base /models/wan22_5b_diffusers
```

## 2. 执行顺序

```bash
python run_experiment.py smoke
python run_experiment.py fit --samples 3
python run_experiment.py no_camera --samples 3
python run_experiment.py no_time --samples 3
```

分阶段检查结果。smoke 固定目标，默认 128²、5 步训练和 2 步去噪，用来检查训练链路。fit 与消融默认 256² 和 300 个优化步。可以先检查一个种子再做正式对照，省略 `--samples 3` 即使用一个采样种子。另行开展组合留出时，运行 `python run_experiment.py holdout --samples 3`，从相同的 Wan 原始基座重新训练并保持事先选定的预算。

| 参数 | 默认值 | 作用 |
|---|---|---|
| size / batch | smoke 128 / 1，正式实验 256 / 1 | 图像边长须为 32 的倍数，且至少为 64 |
| views / copies | 4 / 7 | 每次训练 2 个前缀、2 个查询，4 个噪声副本全部计损失 |
| optimizer | AdamW，lr 1e−4，weight decay 0 | 全局梯度范数上限 1 |
| rank / head | 16 / direct | QKVO LoRA 和新建干净潜变量预测头 |
| precision | 冻结 DiT BF16，LoRA、VAE、损失 FP32 | 时空变换用 FP32，再转回 V 的 dtype |
| camera dropout | 0.1 | 按序列整组丢弃，smoke 设为 0 |
| seed / sample-seed | 42 / 773 | 训练随机源和生成器分开。三次采样另用 774、775 |
| sample-steps | 16 | 均匀 Euler，prefix 每步保持干净 |
| gradient checkpoint | 开启 | 显存充足可用训练脚本的 --no-checkpoint |

每个正式臂只训练一次。第二、第三次采样为重载同一个适配器的独立推理。封装脚本每次运行都要求全新的输出目录，避免覆盖结果。例如 `python run_experiment.py fit --out runs/fit_v2 --size 256 --steps 500 --samples 3`。严格比较使用相同分辨率。

## 3. 输出与复测

以 fit 组为例，`runs/fit/summary.json` 汇总位置判定。其下 `sample_773` 是首次训练及采样，另两个 sample 目录为复测。

| 文件 | 核查内容 |
|---|---|
| config.json、manifest.json | 数据 SHA-256、样本池、留出项、GPU、版本、参数量、训练秒数和 PyTorch 峰值分配 |
| loss.csv | 总损失、四视图损失、梯度范数、两查询下标、相机丢弃、前 5 步及每 50 步分组梯度 |
| adapter.pt、step_50.pt、step_100.pt | 仅可训练权重，50、100 为中间步。无优化器状态，不用于断点续训 |
| causality.json | 四个 noisy 的前缀一致性、禁止扰动和允许扰动响应 |
| truth_*.png、vae_*.png | 图像真值和 VAE 往返参考 |
| truth_vs_generated.png | 左列真值，右列预测。行序等于 metrics.json 按写入顺序移除 vae 条目后所余顺序 |
| metrics.json、control_scores.json | 全图 PSNR、红盘质心、位移、运动区 PSNR、历史替换敏感性 |
| summary.json | 同一权重不同采样噪声下的联合命中次数。该文件位于实验臂上一级 |

计时和显存统计范围是在初始化后进入训练循环至保存适配器，包含日志和中途存盘。VAE 预处理和后续采样不计入。报告端到端耗时时另计下载、预处理、训练和采样。RGB 的归一化范围为模型端 [−1,1]，评分读 PNG 时为 [0,255]，两者有量化差异。

若已跑过一个采样种子，只补做另两个，或回看某一中间权重，可直接使用以下命令。不要移动单独的 .pt，重载需要同目录 config.json 和 manifest.json。自定义模型目录、训练分支、分辨率、rank、固定采样模式、holdout 标记须一致。

```bash
python wan_atlas_demo.py --steps 0 --load runs/fit/sample_773/adapter.pt --sample-seed 774 --probes --out runs/refit774
python wan_atlas_demo.py --steps 0 --load runs/fit/sample_773/adapter.pt --sample-seed 775 --probes --out runs/refit775
python evaluate_controls.py runs/fit/sample_773 runs/refit774 runs/refit775
python wan_atlas_demo.py --steps 0 --load runs/fit/sample_773/step_50.pt --sample-seed 773 --probes --out runs/inspect50
```

## 4. 比较实验

```bash
python run_experiment.py velocity --samples 3
python run_experiment.py no_camera --samples 3
python run_experiment.py no_time --samples 3
```

velocity 改输出参数化。no_camera 和 no_time 是独立重训。`--probes` 里同名的图片只代表本次权重的推理干预。不要混淆两种证据。训练中移除相机时仍保留空间行列和物理时间。训练中移除时间时仍保留相机和因果顺序。随机噪声与训练配置保持一致。

需要自定义参数时直接调用 `wan_atlas_demo.py --help`。例如缩小 LoRA 或修改学习率，可用 `python wan_atlas_demo.py --size 256 --rank 8 --lr 0.00005 --steps 300 --probes --out runs/trial`，内置评分另运行 `python evaluate_controls.py runs/trial`。

## 5. 接入真实数据

使用小规模标定好的同步多视角 RGB。先去畸变，统一世界坐标，保持同一场景的尺度。若已有 OpenCV w2c，用矩阵逆得到 c2w。若输入是 OpenGL c2w，按约定右乘 diag(1,−1,−1,1) 转换相机坐标轴。不要重复转换。选重叠高、平移适中、有清晰静态参照物和一个可跟踪运动目标的场景。

| NPZ 键 | 形状与类型 | 含义 |
|---|---|---|
| rgb | [N,H,W,3] uint8 | RGB 顺序，所有帧同尺寸 |
| K | [N,3,3] float | 对应原始图像，首个像素中心为 (0.5,0.5)。若标定软件以 (0,0) 为首像素中心，主点加 0.5 |
| c2w | [N,4,4] float | OpenCV，右、下、前。R 为正交旋转，最后一列为空间中心 |
| seconds | [N] float64 | 真实采集秒数。大时间戳不可先转 float32。静态多视角统一设 0 |

```python
import numpy as np
np.savez("scene.npz", rgb=rgb.astype(np.uint8), K=K.astype(np.float32),
         c2w=c2w.astype(np.float32), seconds=seconds.astype(np.float64))
```

```bash
python wan_atlas_demo.py --data scene.npz --steps 300 --probes --out runs/real_fit
python wan_atlas_demo.py --data scene.npz --steps 300 --holdout --probes --out runs/real_hold
```

外部数据的索引规则和内置样例不同。0、1 为历史，2 到 N−1 全部是查询候选，正式评测取 2 和 N−1。留出时去掉 N−1，故 N 至少 5。图像统一缩放到正方形，K 随宽高缩放。若先做中心裁切，先修正主点。文件中最后一张是留出评测真值，不允许通过重复帧、未来信息或调参泄漏。外部数据的 wrong_history 用第一张前缀替换 C，默认没有红盘指标和配对换相机、换时刻探针。应按场景建真正的配对样本和运动掩码。

## 6. 故障定位

| 现象 | 先做什么 |
|---|---|
| 找不到 Wan 模块或条件层字段 | 打印 Diffusers 版本与子模块名，核对 04 文档的类名和源码。先恢复小 DiT 测试 |
| 权重形状不同 | 核对 Wan2.2-TI2V-5B Diffusers 目录和 revision，确认 VAE 与 DiT 均来自同一快照，latent 为 48 通道，DiT 为 30 层、24 头 |
| CUDA OOM | 维持 batch 1、检查点和独立 VAE。短试跑可将边长降到 96 或 64，保留四视图和双序列。正式比较使用匹配的设置 |
| 初始 LoRA 无梯度 | 先观察到第 5 步，检查 xhead、up、down 依次出现非零值，确认冻结只作用于基座 |
| 常数生成、视角不变 | 检查 c2w、焦距、尺度、RICE 的矩阵方向、Q/K 通道和相机开关。检查真值及 VAE 重建后再换 velocity 头 |
| 时间不生效 | 排查时间戳精度、是否全零、视图和时间是否同步重排，比较 C0→C1 |
| Loss 下降而推理崩溃 | 核查禁止边、采样方向、归一化、t=1 训练、生成历史重新设 t=0。比较 teacher 与 rollout |
| 复测因果检查失败 | 固定权重，运行 CPU 小模型，核查布尔掩码方向与图像展平顺序，比较 FP32 基线。不要直接放宽阈值 |
| 无权重或无 GPU | 运行可用的离线检查，报告具体阻塞点。不得把小模型通过记成 Wan 实验通过 |

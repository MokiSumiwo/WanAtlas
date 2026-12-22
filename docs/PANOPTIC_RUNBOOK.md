# CMU Panoptic 两组配对复现

使用 `160906_band1` 的同步 HD 图像和标定，完整留出 `00_05`。两组都独立从 Wan2.2-TI2V-5B Diffusers 基础权重训练。原组使用 `00_02`、`00_22`、`00_07`、`00_12` 四台相机。邻近组 **仅新增** `00_26` 在第 400/445 帧的两张图。两组评测均给出 `00_02`、`00_22` 的两张同帧参考图和 `00_05` 的目标标定及时间。留出相机图像由评分阶段读取。第 445 帧的两张输入是训练机位的新时刻参考图，训练序列的参考前缀始终固定为第 400 帧的 A/B。

## CPU 准备与检查

从仓库根目录执行。`SCENE` 指向包含 `calibration_160906_band1.json`、`hdPose3d_stage1_coco19.tar` 和 `hdVideos/` 的目录。`BASE` 指向已下载的 Diffusers 格式模型。准备数据需要 OpenCV 4.11 和 Pillow，CPU 合约需要仓库的 Python 依赖与 PyTorch。可用独立的 CPU Python 环境准备数据。下面用 `$PY` 表示能运行合约和 GPU 实验的 Python。

```bash
PY=/workspace/wan22-atlas/venv_cuda/bin/python
PREP_PY="$PY"  # 如果这个环境没有 cv2，可指向已有 OpenCV 4.11 的 Python
SCENE=/datasets/ds-5f4e0a94e6df4334a8836b69d84009e0/train/160906_band1
BASE=/workspace/models/Wan2.2-TI2V-5B-Diffusers
RUN="$PWD/runs/panoptic_band1_pair"

"$PY" verify_package.py
"$PREP_PY" -m panoptic prepare --scene-dir "$SCENE" --out "$RUN/prepared"
"$PY" -m panoptic check --prepared "$RUN/prepared"
```

`prepare` 只解码协议所需的两帧，按标定去畸变和裁切，并生成两个训练 NPZ 与一份共享评测目录。`check` 验证原组图像在邻近组中逐元素保留、两张推理输入的真值来源、留出相机的位姿隔离以及生成文件的摘要。CPU 检查不加载大模型，不会提交 GPU 任务。

## 单卡 GPU 任务

以下两条分别作为 GPU 任务命令，工作目录设为仓库根目录。若任务运行在新的 shell，请在每条命令之前定义上文的 `PY`、`BASE` 和 `RUN`，或使用对应绝对路径。两个输出目录必须尚未存在。失败时保留目录和 `status.json`，用新的输出目录重试。

```bash
"$PY" -m panoptic run --arm holdout --prepared "$RUN/prepared" --base "$BASE" --out "$RUN/holdout"
```

```bash
"$PY" -m panoptic run --arm nearby --prepared "$RUN/prepared" --base "$BASE" --out "$RUN/nearby"
```

每个任务先运行 128² 的 5 步 smoke，通过验收才进行 256² 的 1,000 步训练。共用 seed 42、rank 16、学习率 `1e-4`、相机位移倍率 2、高噪声混合 `.25`、正式顺序混合 `.6`，正式推理 16 步。纯噪声采样规则为 10% 的 Bernoulli 抽样，冻结的 CUDA 回放结果在 4,000 个位置中实际保留 378 个纯噪声端点。两组共享噪声、端点与相机 dropout 位置。邻近组在非正式 rollout 的采样位置中给新增相机每帧 120 次监督，其中 12 次精确端点。每个 GPU 任务先用小张量重放时间采样来生成计划，无需模型或历史日志。已验证环境为 B200、PyTorch `2.7.1+cu128`、Diffusers `0.36.0`。如果 CUDA 回放端点数量与协议不符，入口会停止，避免把不同计划当作原对照。

## CPU 配对比较

```bash
"$PY" -m panoptic compare --holdout "$RUN/holdout" --nearby "$RUN/nearby" --out "$RUN/comparison.json"
```

每组的 `smoke/acceptance.json` 是 smoke 验收，`fit/` 包含配置、损失、实际采样记录和 adapter，`unseen/` 包含六张生成图与 `scores.json`。真值在 `prepared/evaluation/`。比较命令检查两臂的配置、噪声和端点，然后逐帧逐种子报告全图 PSNR、与 `00_12` 真值差异区域的 PSNR，以及最相似的已见机位。校验、预处理与本次提交不涉及重新训练。数据、权重和输出请留在忽略的 `runs/` 或仓库外。

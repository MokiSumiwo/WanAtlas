# 远程 GPU 执行清单

本文件是 `docs/03_RUNBOOK.md` 的补充，只列在远程 GPU 机器上的执行顺序和验收点。环境、参数表、输出文件说明、数据接口和故障排查以 03 为准，这里不重复。

原则：

- 每个阶段先通过验收，再进入下一阶段。
- 验收阈值不得放宽。失败时保留 traceback 和日志，不要靠关闭掩码、替换损失或喂入真值通过。
- 没有本地实测的数字（训练用时、显存、成功率）不写进报告。
- 每次运行使用全新的输出目录。

## 0. 已在本地完成的离线检查

- `verify_package.py`：14 个文件的 SHA-256 和编译通过。
- `atlas_core.py` 自检通过。
- `test_contract.py` 通过 5 项。`test_tiny_wan` 因缺少 `diffusers` 未执行，须在远程机器补跑。
- 以上检查只用 CPU，不能当作 Wan 实验通过。

## 1. 环境

```bash
python verify_package.py
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False)"
python -m pip install -r requirements.txt
python -m pip check
python run_experiment.py check
```

通过标准：`run_experiment.py check` 里包括 `test_tiny_wan` 在内的 6 项测试全部通过，BF16 可用。不要使用 `python -O`。

记录：`pip freeze`、GPU 型号、驱动、CUDA 版本，写入实验报告。

## 2. 权重

```bash
hf download Wan-AI/Wan2.2-TI2V-5B-Diffusers \
  --revision 4c6ca6c2ded5c79550a3ca25555efc561112891a \
  --include 'transformer/*' 'vae/*' \
  --local-dir /models/wan22_5b_diffusers
```

之后所有命令加 `--base /models/wan22_5b_diffusers`。所有实验臂必须使用同一份权重。报告里记录 revision 或文件摘要。

## 3. Smoke

```bash
python run_experiment.py smoke --base /models/wan22_5b_diffusers
python check_run.py smoke runs/smoke/smoke
```

`check_run.py smoke` 检查：

- 损失和梯度范数有限。
- 前 5 步内 xhead、LoRA up、LoRA down 的梯度依次出现非零值。
- 四个 noisy 查询的因果检查：禁止块隔离、合法前缀一致性、允许历史确实改变输出。
- 必需文件和指标是否齐全。

未通过时，先按 03 第 6 节定位，不进入 fit。

## 4. Fit

先用一个采样种子试跑，确认链路正常，再做正式三种子：

```bash
python run_experiment.py fit --samples 3 --base /models/wan22_5b_diffusers
python check_run.py fit runs/fit
```

`check_run.py fit` 检查：

- 采样种子是 773、774、775。
- 三个种子中至少 2 个联合命中，即相机、时间和 D1 质心三项同时通过。
- 后两个种子重载同一个适配器，`steps=0`。

人工查看 `runs/fit/sample_773/truth_vs_generated.png`。视觉相似不能证明几何正确。

## 5. 消融

每个臂都从原始权重独立训练，分辨率、步数和种子与 fit 一致：

```bash
python run_experiment.py no_camera --samples 3 --base /models/wan22_5b_diffusers
python check_run.py ablation runs/no_camera --reference runs/fit
python run_experiment.py no_time --samples 3 --base /models/wan22_5b_diffusers
python check_run.py ablation runs/no_time --reference runs/fit
```

`check_run.py ablation` 只把协议一致性当作通过条件：只改一个因素、数据哈希相同、基座权重相同。效果差异如实记录，不作为通过条件。

若 direct 头难收敛，再加 velocity 对照：

```bash
python run_experiment.py velocity --samples 3 --base /models/wan22_5b_diffusers
```

## 6. 可选：组合留出

只在 fit 通过后进行。从原始权重重新训练，不能用已训练的适配器初始化。不得根据 D1 图像挑选超参数或最佳步数。

```bash
python run_experiment.py holdout --samples 3 --base /models/wan22_5b_diffusers
```

## 7. 交付

按 `docs/REPORT_TEMPLATE.md` 填写。未执行的项目留空。至少包含：

- 代码变更和 git 提交号
- 环境版本、GPU 信息、权重 revision
- 运行命令和种子
- 每个臂的 `acceptance.json`
- `loss.csv`、`control_scores.json`、`causality.json`、`truth_vs_generated.png`
- 主要失败案例和一句清晰结论

结论的边界：单场景可控性不能推出跨场景泛化。推理时去掉条件造成退化，也不能单独证明架构贡献。

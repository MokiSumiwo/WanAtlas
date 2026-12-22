# 修改记录

本记录把原始发布包（v1.1）和接手后的改动分开。基线提交 `2be0a53` 是未改动的原包加 `.gitignore`。

## 对原包文件的修改

原始发布包保存在提交 `2be0a53`。此前接手记录对应 `295d9b2`；下节记录当前分支整合。当前 `SHA256SUMS` 覆盖已整合的源码与复现说明，原 ZIP 继续使用它归档内的原始摘要。

## Panoptic 复现整合

- `atlas_core.py`、`wan_atlas_demo.py` 和 `run_experiment.py` 纳入 GPU 实验使用的高噪声混合、配对端点、分层训练顺序、真实数据布局、邻近相机采样与因果检查。保留 RICE、Timestamp RoPE、双序列与逐视图 VAE 等十项机制。
- `panoptic/` 从原始同步 HD 视频及标定生成两组的独立训练输入，隔离 `00_05`，从种子重放原端点计划，并执行 smoke、fit、无真值输入的推理和配对评分。历史运行目录、预生成计划、图像、日志或权重均不作为运行依赖。
- 整合验收为 CPU 离线合约、数据准备与历史计划核对。此前 GPU 实验的结果仅作为复现参考，本次整合未重训。 [运行说明](docs/PANOPTIC_RUNBOOK.md)

## 首次接手时的新增文件

| 提交 | 文件 | 作用 |
|---|---|---|
| 2be0a53 | `.gitignore` | 排除权重、`runs/`、虚拟环境、`.env`、`*.npz`、日志 |
| 43f70e5 | `check_run.py` | 只用标准库的验收脚本，把验收标准写成可执行判定（smoke、fit、ablation） |
| 2311290 | `REMOTE_RUNBOOK.md` | 远程 GPU 机器上的执行清单，与 `check_run.py` 的判定对应 |

## check_run.py 的设计边界

- 阈值与 `leak_check` 和 `evaluate_controls.py` 一致，没有放宽：禁止块泄漏不超过 1e-4，前缀一致性 RMSE 不超过 0.08，允许历史的响应不低于 1e-7。
- ablation 只把协议一致性当作通过条件。效果差异如实记录，不判定。
- 该脚本只做过语法检查和 `--help`。还没有用真实的运行目录验证，因为目前没有任何 GPU 运行产物。

## 首次接手时的本地检查（CPU，conda base，Python 3.12.7，torch 2.6.0）

- `verify_package.py` 通过（14 个文件的摘要与编译）。
- `atlas_core.py` 自检通过。
- `test_contract.py` 通过 5 项。

## 首次接手时尚未验证的项目

- `test_tiny_wan`：缺少 `diffusers==0.36.0`，因网络问题未能安装。
- 权重加载、VAE 实测、显存、训练收敛、fit 和消融：均未运行，没有结果可报告。
- `check_run.py` 对真实产物的行为。
- 推送：本地提交尚未推送到 `origin`（`MokiSumiwo/WanAtlas`，分支 `atlas/wan22-ti2v-5b`）。

## 提交身份

仓库本地的占位值：`WanAtlas Dev <wanatlas-dev@users.noreply.github.com>`。需要时请改为真实身份。

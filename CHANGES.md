# 修改记录

本记录把原始发布包（v1.1）和接手后的改动分开。基线提交 `2be0a53` 是未改动的原包加 `.gitignore`。

## 对原包文件的修改

无。原包的 14 个文件（见 `SHA256SUMS`）没有被修改。如果以后修改，须在这里记录原因、影响和对应提交。

## 新增文件

| 提交 | 文件 | 作用 |
|---|---|---|
| 2be0a53 | `.gitignore` | 排除权重、`runs/`、虚拟环境、`.env`、`*.npz`、日志 |
| 43f70e5 | `check_run.py` | 只用标准库的验收脚本，把验收标准写成可执行判定（smoke、fit、ablation） |
| 2311290 | `REMOTE_RUNBOOK.md` | 远程 GPU 机器上的执行清单，与 `check_run.py` 的判定对应 |

## check_run.py 的设计边界

- 阈值与 `leak_check` 和 `evaluate_controls.py` 一致，没有放宽：禁止块泄漏不超过 1e-4，前缀一致性 RMSE 不超过 0.08，允许历史的响应不低于 1e-7。
- ablation 只把协议一致性当作通过条件。效果差异如实记录，不判定。
- 该脚本只做过语法检查和 `--help`。还没有用真实的运行目录验证，因为目前没有任何 GPU 运行产物。

## 本地已完成的检查（CPU，conda base，Python 3.12.7，torch 2.6.0）

- `verify_package.py` 通过（14 个文件的摘要与编译）。
- `atlas_core.py` 自检通过。
- `test_contract.py` 通过 5 项。

## 尚未验证

- `test_tiny_wan`：缺少 `diffusers==0.36.0`，因网络问题未能安装。
- 权重加载、VAE 实测、显存、训练收敛、fit 和消融：均未运行，没有结果可报告。
- `check_run.py` 对真实产物的行为。
- 推送：本地提交尚未推送到 `origin`（`MokiSumiwo/WanAtlas`，分支 `atlas/wan22-ti2v-5b`）。

## 提交身份

仓库本地的占位值：`WanAtlas Dev <wanatlas-dev@users.noreply.github.com>`。需要时请改为真实身份。

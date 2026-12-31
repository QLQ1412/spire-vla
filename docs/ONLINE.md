# 在线训练的本地准备

离线单元测试不需要游戏、模型和训练数据。以下内容用于已有训练产物的 Windows 环境。公开仓库没有提供从原始数据到完整在线策略的一键训练包。

## 依赖与输入

- 在项目根目录使用 PowerShell 7.4 或更高版本。启动脚本需要 Windows 和 Steam，游戏构建号应为 `cc1f9462`。路径设置见[项目说明](../README.md)。
- 使用独立游戏测试档，先备份存档，退出游戏并保持 Steam 运行。插件只在内部编号为 2 的游戏档案进入在线流程。游戏启动时请确保没有其他采集任务或训练器占用同一实例。
- 整个在线流程保留至少 20 GB 磁盘余量。截图、临时存档、验证报告和恢复点均保存在本地。

| 路径 | 内容 |
| --- | --- |
| `models/Qwen3.5-2B/` | 视觉语言基座，可使用 [download_model.py](../download_model.py) 从 ModelScope 下载 |
| `outputs/sts2-grounded/fusion/projection.pt` | 训练数据拟合的视觉投影 |
| `outputs/sts2-unified/supervised/` | `selection.json` 和它指定的 epoch 权重 |
| `outputs/sts2-unified/act1-final/final.pt` | 本地训练的基础鼠标策略 |
| `outputs/sts2-unified/small-lab/` | `switch.policy.json` 及其指定的轻量、重型策略权重 |
| `outputs/sts2-selfplay/online-grpo/state.pt` | 可选的断点，包含当前打分头、主线存档与待完成的探索分支 |

确切的模型加载顺序见 [Actor](../scripts/sts2_online_policy.py)、[混合策略](../scripts/sts2_hybrid.py) 和 [视觉特征](../scripts/sts2_fusion_cache.py)。单独下载基座无法替代训练好的策略。不要加载不可信来源的模型、插件或存档。

## 编译与部署

运行 `pwsh -NoProfile -File mods/ReplayProbe/build.ps1`。编译器直接引用本地游戏安装目录中的程序集，不会把它们复制到仓库。

首次部署时，将生成的 `ReplayProbe.dll` 和同目录的 `ReplayProbe.json` 放在游戏目录的 `mods/ReplayProbe/`。确认本地文件与所安装的 DLL 哈希相同后，在 `outputs/sts2-act1-epoch1/last-pilot-deployment.sha256` 中记录 SHA256。后续启动会核对已安装版本，若本地编译产物变化，启动脚本会备份旧版、部署新版并验证哈希。请勿覆盖来源不明的已有插件。

在线训练器要求旧版循环处于停止状态。全新配置需要存在 `data/sts2-validation/` 和 `outputs/sts2-selfplay/online-grpo/` 目录，并由 `outputs/sts2-selfplay/continuous-v1/pause` 中的 `online-node-grpo` 标记声明控制权。已有实验请沿用原有交接状态。遇到停止标志或文件锁冲突时，先查明是否仍有进程运行。

## 控制与检查

在本地环境准备完整后，使用以下命令。每次按需选择一条。

```powershell
pwsh -NoProfile -File scripts/sts2_online.ps1 status
pwsh -NoProfile -File scripts/sts2_online.ps1 resume
pwsh -NoProfile -File scripts/sts2_online.ps1 pause
```

启动脚本优先使用历史运行环境 `.venv-restored`，没有时使用 `.venv`。暂停后从上一个已提交的地图或分支恢复。不要手动重复发送没有收到回执的鼠标命令。

训练状态在 `outputs/sts2-selfplay/online-grpo/` 下更新。查看 `dashboard.html` 可了解当前进度，`learning-report.json` 汇总主线与复测结果。历史事件日志也是统计输入，删除前应先归档有效事件。模型更新次数、复测胜出次数和完整主线通关次数是不同指标。

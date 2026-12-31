# Spire VLA

**A screenshot-to-mouse research agent for Slay the Spire 2.** Qwen visual features, a lightweight policy and a Flow Matching head generate mouse gestures. Online GRPO learns from repeated attempts at complete map nodes.

本项目研究如何让模型只看游戏截图，生成鼠标点击和拖拽，并从失败战斗中继续学习。当前目标是提高《杀戮尖塔 2》第一幕的通关率。

本仓库发布研究代码和 ReplayProbe 插件源码。模型权重、训练数据、游戏文件、存档、第三方模组和本地训练记录均未包含。克隆后可以运行离线测试，实机自玩还需要自行准备模型和游戏环境。

## 模型与训练

1. **看图选动作。** 轻量策略处理置信度高的画面，复杂画面引入 Qwen3.5-2B 视觉特征。策略给出五个候选手势，结合近期画面抑制重复操作。
2. **生成鼠标轨迹。** Flow Matching 将选中的起点和终点转换为 32 个采样点，每个点包含归一化坐标、按键状态和时间间隔。
3. **在完整节点上学习。** 从地图进入节点，直到返回地图、死亡或完成第一幕。失败或大幅掉血后，训练器从同一存档探索四条分支，通过 GRPO 更新候选动作打分头。在线阶段冻结视觉骨干和轨迹生成器。
4. **核对换牌效果。** 在相同起点复用模型先前的鼠标动作，仅在目标位置改变一次选择，再由模型独立继续游玩。比较整场结果，单独统计主线、探索分支和复测。风险预测改善本身不能证明通关率提高。

策略输入来自截图。环境接口负责存档恢复、执行回执、奖励和事后核对。仓库还保留早期教师采集和离线训练实验，具体用途见下表。

| 入口 | 用途 |
| --- | --- |
| [在线策略](scripts/sts2_online_policy.py) | 候选动作、鼠标生成、GRPO 更新 |
| [自玩训练器](scripts/sts2_online_grpo.py) | 地图存档、分支探索、验证、断点恢复 |
| [风险与换牌](scripts/sts2_risk_probe.py) | 战斗状态配对、回合与节点收益核对 |
| [候选排序实验](scripts/sts2_grpo_consensus.py) | 比较 GRPO 和分支投票，留出分支验证 |
| [跨种子出牌实验](docs/VISUAL-EFFECTS.md) | 低成本方法选型、按下与松开位置的视觉特征、速度与效果对照 |
| [动作效果预测](scripts/sts2_visual_effects.py) | 复用已有视觉特征，从自玩记录预测出牌伤害和格挡 |
| [局面匹配](scripts/sts2_state_credit.py) | 对齐不同分支的出牌前状态，检查整场收益和下一回合状态 |
| [游戏插件](mods/ReplayProbe) | 本地截图、动作执行、节点恢复 |
| [数据划分](scripts/sts2_act1_split.py) | 第一幕数据集构建 |
| [早期实验计划](STS2-PLAN.md) | 公开回放和本地数据采集的可行性研究 |
| [MiniGrid](docs/MINIGRID.md) | 早期离散动作模型与训练流程 |

## 离线测试

推荐 Windows、PowerShell 7.4、Python 3.12 和 [uv](https://docs.astral.sh/uv/)。以下命令在新克隆的仓库根目录执行。训练依赖较大，锁文件使用清华大学 PyPI 镜像和 PyTorch CUDA 13.2 软件源。

```powershell
uv sync --frozen --extra train
.\.venv\Scripts\python.exe -B -m unittest discover -s scripts -p "test_sts2_*.py"
```

测试使用构造的画面特征、动作和回执，无需启动游戏。完整训练需要支持 CUDA 的显卡。部分历史脚本引用特定批次的本地文件或旧环境名，运行前需要调整路径和准备相应输入。

## 本地游戏与插件

需要本地安装游戏并使用独立测试档。当前插件针对构建号 `cc1f9462`，在线模式限定游戏内部档案编号 2。开始前请备份存档，不要在日常游玩的档案中进行训练。

默认从 Steam 标准安装位置查找游戏。自定义安装可指定下面的环境变量，也可把路径分别写入本机的 `.local/STEAM_DIR.txt` 和 `.local/STS2_GAME_DIR.txt`。环境变量优先。

```powershell
$env:STEAM_DIR = 'D:\Steam'
$env:STS2_GAME_DIR = 'D:\SteamLibrary\steamapps\common\Slay the Spire 2'
pwsh -NoProfile -File mods/ReplayProbe/build.ps1 -CheckOnly
```

去掉 `-CheckOnly` 会在插件源码目录生成 DLL。构建时写入本地数据目录，移动工程后需重新构建。生成的 DLL 不应上传。插件安装、部署校验与训练控制见[运行说明](docs/ONLINE.md)。

## 仓库边界

本项目与游戏开发商无隶属关系。使用者需自行获取游戏及外部依赖，并遵守相应许可。仓库不提供游戏资源、第三方策略权重、账号信息或预训练好的可玩版本。

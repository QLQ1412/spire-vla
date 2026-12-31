# Spire VLA

![Spire VLA · 从截图到鼠标轨迹](docs/assets/spire.svg)

<p align="center">
  <a href="docs/ONLINE.md"><b>本地运行</b></a>　·　
  <a href="docs/DATASET.md"><b>数据集</b></a>　·　
  <a href="docs/EVALUATION.md"><b>评测与目标</b></a>　·　
  <a href="docs/VISUAL-EFFECTS.md"><b>实验记录</b></a>　·　
  <a href="mods/ReplayProbe"><b>ReplayProbe</b></a>
</p>

**让模型看游戏画面，自己移动鼠标、出牌，再从失败的战斗中学习。** Spire VLA 是面向《杀戮尖塔 2》第一幕的研究工程。策略只接收游戏截图和近期视觉历史。环境接口负责执行鼠标动作、保存地图、恢复训练起点和计算回报。

*Spire VLA learns visual mouse control from demonstrations and self-play. It uses a lightweight policy, conditional Qwen vision features and a Flow Matching trajectory decoder. The repository contains research code and plugin sources. Weights, gameplay frames and game files are excluded.*

> **当前进展**　已在多个种子上完成第一幕。一次连续主线通过 17 个节点，首领战结束剩余 56 HP。另一次同存档实验中，从胜利分支学习的策略两次通关，原策略死亡。实验尚未证明跨种子通关率提高。[查看试跑失败与评测条件](docs/EVALUATION.md)

## 模型如何操作鼠标

![模型架构。截图经轻量策略或 Qwen 视觉编码得到五个候选，排序后由 Flow Matching 输出轨迹，游戏执行并返回下一帧。](docs/assets/policy.svg)

- **视觉路由**　轻量模型先处理画面。置信度不足或遇到重复画面时，引入 Qwen3.5-2B 的视觉特征。
- **动作选择**　对五个按下点和松开点组合打分，利用近期画面和动作抑制无效重复。
- **轨迹生成**　Flow Matching 积分 16 步，输出 32 个鼠标采样点。每点包含视口归一化坐标、左键状态和时间间隔。

## 模型如何从一场战斗学习

![训练架构。主线记录原结果，失败节点同起点探索四次。GRPO 更新动作排序，额外候选通过独立对照复测。](docs/assets/training.svg)

| 阶段 | 训练信号 | 更新范围 |
| --- | --- | --- |
| 离线模仿 | 成对的截图和鼠标轨迹 | 视觉策略、候选排序和轨迹生成 |
| 在线 GRPO | 同一地图起点的四次完整节点探索 | 候选打分的残差网络，冻结视觉骨干和轨迹生成器 |
| 独立复测 | 匹配起点后的存活与净失血 | 通过重复对照的视觉修正，单独记录主线进度 |

**下一阶段目标是跨种子迁移。** 先用过去的种子选择参数，再评估之后的种子。跟踪实际换牌、整场存活、净失血和第一幕完成率。[评测方案与首批结果](docs/EVALUATION.md)

## 数据集

本地整理的 **13,058 条动作记录**覆盖 69 个分组。按游戏种子划分训练、验证和测试集。当前公开数据说明、构建工具和离线测试。数据文件尚未发布，动作包单独使用时无法训练截图策略。[字段、清洗规则与发布计划](docs/DATASET.md)

## 代码导航

| 入口 | 用途 |
| --- | --- |
| [视觉策略](scripts/sts2_online_policy.py) · [Flow Matching](scripts/sts2_lab.py) | 选取候选并生成轨迹 |
| [在线训练器](scripts/sts2_online_grpo.py) · [插件源码](mods/ReplayProbe) | 地图存档、分支探索、断点恢复 |
| [局面匹配](scripts/sts2_state_credit.py) · [单次干预](scripts/sts2_risk_probe.py) · [整场排序](scripts/sts2_winner_policy.py) | 分离动作选择与战斗回报 |
| [跨种子评测](scripts/sts2_transfer.py) · [耗能预测](scripts/sts2_cost_transfer.py) | 留出种子，跟踪泛化误差 |
| [原始研究计划](STS2-PLAN.md) · [MiniGrid](docs/MINIGRID.md) | 早期实验与工程背景 |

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

# MiniGrid Game VLA

在现有 MiniGrid/BabyAI 关卡上采集专家示范，用单张局部 RGB 画面和任务指令微调视觉语言模型预测下一步动作，并在未见过的随机种子上闭环评测。

## 安装

需要 Python 3.11/3.12 与 [uv](https://docs.astral.sh/uv/)。在项目目录运行：

```powershell
uv sync
```

本机检测到 RTX 5070，约 12GB 显存。安装训练依赖：

```powershell
uv sync --extra train
```

`uv` 已指定 PyTorch CUDA 13.2 官方索引。训练依赖会下载较大的 PyTorch 包；模型权重从 ModelScope 直连下载。在工程根目录运行 `.venv\Scripts\python.exe download_model.py` 即可下载或在中断后续传。下载完成后，训练与评测默认读取本地模型目录。先用 `uv run --extra train python -c "import torch; print(torch.cuda.is_available())"` 检查 CUDA。

当前项目 `.venv` 已通过 pip 安装锁定的 `torch 2.15.0+cu132`。已在 RTX 5070 上验证 CUDA 13.2 可用，并成功执行 GPU 矩阵乘法。

## 采集数据

```powershell
uv run python -m game_vla.collect --episodes 10 --out data/train
uv run python -m game_vla.collect --episodes 5 --seed-start 10000 --out data/validation
```

默认关卡为 `BabyAI-Unlock-v0`。专家可访问环境内部状态；保存到 `steps.jsonl` 的学生数据只有局部 RGB 截图、自然语言任务和下一步动作。默认拒绝覆盖已有 manifest，建议不同批次使用不同目录。训练和评测种子必须分开。

大批量采集可用 `game_vla.collect_supervised`，通过 `--episodes` 指定成功轨迹数，
`--seed-start` 和排他的 `--seed-limit` 限定种子区间。专家单条轨迹超过
`--timeout`（默认 20 秒）会被跳过，成功轨迹保留并继续补足。
`episodes.jsonl` 保存仅供审计的任务与解锁统计，`skipped.jsonl` 记录跳过的种子；
这些内部状态不进入模型输入。`game_vla.audit_data` 检查两组数据的图像、动作、轨迹与种子隔离。

## 微调与评测

```powershell
uv run --extra train python -m game_vla.train --data data/train --output outputs/lora --max-steps 100
uv run --extra train python -m game_vla.evaluate --adapter outputs/lora --episodes 20 --seed-start 20000
```

默认模型为 `models/Qwen3.5-2B`，使用 4-bit QLoRA、batch size 1、梯度累积 8、单图输入。12GB 是否足够仍取决于实际训练峰值；先用小数据与 `--max-steps 10` 做显存试运行。评测输出成功率与完成步数。当前策略每个环境动作调用一次模型，适合验证方法，不适合实时高帧率控制。

## 数据约定

### 连续动作衰减与多轮训练

训练默认运行 3 个 epoch，并采用 Decaying Continual Loss：同一轨迹中，
连续相同动作的第 k 次出现使用权重 `gamma ** (k - 1)`。
动作变化、轨迹切换或步号不连续时重置为 1。权重在打乱样本前计算，
直接乘到该样本的 completion loss 上，不作均值归一化。
例如 gamma=0.9 时，连续动作的权重为 1、0.9、0.81、0.729……。
0.9 是本工程的可调默认值，不是阅读笔记指定的超参数。
默认每设备 batch size 为 2、梯度累积 4，有效 batch size 仍为 8。
通过 `--batch-size` 和 `--gradient-accumulation-steps` 调整；批内各样本分别加权。
可用 `--action-weights '{"pickup":4,"toggle":1.5}'` 提高稀少关键动作的监督权重；
该倍率按重复动作权重的加权均值归一化，以保持 loss 的整体尺度。
token accuracy 仍是未加权指标；加权 loss 不宜直接与第一轮 loss 比较。

```powershell
.venv\Scripts\python.exe -m game_vla.train --data data/train50-20261123-100901 --output outputs/round2/adapter --epochs 3 --repeat-gamma 0.9
```

上述命令从基座模型重新训练。`--repeat-gamma 1` 禁用衰减，可用于对照；
`--max-steps` 若设为正数，会覆盖 epoch 的训练步数安排。
每个 epoch 保存 checkpoint，应根据独立种子的闭环效果选择轮次。
运行参数保存在输出目录的 `run_config.json`。

扩充数据后的第三轮训练配置：

```powershell
.venv\Scripts\python.exe -m game_vla.train --data data/train500-v2 --validation data/validation100-v2 --output outputs/round3/adapter --epochs 5 --batch-size 4 --gradient-accumulation-steps 4 --repeat-gamma 0.9
```

该配置有效 batch size 为 16。验证集每个 epoch 评估一次，权重统一为 1，
因此 `eval_loss` 是未加权监督损失，不与加权训练 loss 直接比较。
验证 token accuracy 不等于动作准确率或闭环成功率。每轮保留 checkpoint，
最终保存完整运行的 PyTorch 显存峰值到 `memory.json`。

每个 `steps.jsonl` 行含 `image`、`mission`、`action`、`seed`、`step`。图像路径相对数据目录。`action` 为 MiniGrid 的七种离散动作之一。仅保存专家成功轨迹，不把地图或物体坐标提供给学生模型。

## 游戏轨迹 CPT 与 Unlock SFT

```powershell
.venv-restored\Scripts\python.exe -u -m game_vla.cpt_sft_pipeline
```

流程先为 GoToLocal、Open、Pickup 和 UnlockLocal 各采集 120 条训练轨迹和 20 条验证轨迹，再用 QLoRA 训练 1 个 epoch。CPT 目标是根据当前图像、任务和最多 4 个已执行动作，按顺序预测接下来最多 4 个动作。损失覆盖动作序列，轨迹末尾使用剩余动作。

然后采集 500 条严格 Unlock 训练轨迹和 100 条验证轨迹。每条都要求所有目标同色门上锁，且专家实际拿到对应钥匙并解锁。SFT 加载 CPT adapter，以新的优化器和学习率训练 2 个 epoch，输出一个动作。推理时使用 `--history-size 4`，输入当前局部图像和最近 4 个实际执行的动作。

数据写入 `data/cpt-sft-v1`，模型和评测写入 `outputs/cpt-sft-v1`。同一命令可继续未完成的流程，各阶段使用各自最新的完整 checkpoint。最后在相同的 100 个新严格关卡上评测第三轮 epoch 4 和新模型，记录接近钥匙、拾取、带钥匙到达锁门、解锁和通关。该比较包含动作历史和严格数据等变化。

多游戏 CPT 可单独运行。先生成自建迷宫、推箱子和平台跳跃的交互轨迹，与已采集的四种 BabyAI 场景合并。新场景记录带扰动脚本及探索策略实际执行的动作，保留未完成的轨迹，按布局划分训练与验证。每种场景的样本数见对应数据目录的 `coverage.json`。

```powershell
.venv-restored\Scripts\python.exe -m game_vla.multigame_data
.venv-restored\Scripts\python.exe -u -m game_vla.train --data data/multigame-cpt-v1/cpt-train --validation data/multigame-cpt-v1/cpt-validation --output outputs/multigame-cpt-v1/adapter --epochs 1 --batch-size 4 --gradient-accumulation-steps 4 --save-every-steps 250 --history-size 4 --cpt-chunk-size 4 --repeat-gamma 1
```

## 参考

- [MiniGrid 官方文档](https://minigrid.farama.org/)
- [TRL 的 VLM SFT 格式](https://huggingface.co/docs/trl/main/dataset_formats)
- [TRL 的 VLM 训练说明](https://huggingface.co/docs/trl/main/sft_trainer)

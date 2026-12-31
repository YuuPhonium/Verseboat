# 从数据到可复现的诗句

[返回项目](../README.md) · [数据处理](data.md) · [原始实验记录](../benchmarks/v1)

## 准备数据

在项目根目录使用 Python 3.12。写诗只需要推理依赖。训练时请根据机器安装可用的 PyTorch 构建。双 GPU 需要支持 CUDA 和 NCCL 的 Linux 环境。

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
```

任选一种方式准备数据。

1. 下载 [v1 预处理数据包](https://github.com/YuuPhonium/Verseboat/releases/download/v1.0.0/verseboat-data-v1.zip) 并解压至仓库根目录。目录结构应为 `data/verse/train.npy` 等。发布页提供 SHA-256。
2. 从固定版本的公开数据源重建。运行 `python -m verseboat.data --fetch`，按 [数据说明](data.md) 对照分区计数与哈希。初次克隆需要 Git。
3. 自备数据可执行 `python -m verseboat.data --source ./poems.jsonl --out data/custom`。训练和评估都加上 `--data data/custom`。不同词表需要对应的模型。

## 训练

先用 CPU 跑一轮小样本，检查设备、损失与存盘流程。这条命令只训练 4 批，跳过测试集。

```bash
python -m verseboat.train --device cpu --limit 48 --batch 12 --dim 64 --heads 2 --layers 2 --epochs 1 --out runs/smoke
```

使用两张 GPU 重现 Base。`--batch` 是所有进程合计的批量。单卡训练用 `python -m verseboat.train` 代替 `torchrun` 启动部分，显存不足时降低批量。改变全局批量会改变每轮更新次数。

```bash
torchrun --standalone --nproc_per_node=2 -m verseboat.train --epochs 20 --batch 512 --out runs/base
python -m verseboat write --model runs/base/best.npz --title 江南春雨 --keywords "烟雨 归舟" --seed 89
```

每次实验使用新的 `--out` 路径。`best.npz` 是验证集最优的 FP16 推理权重，包含词表和模型配置。加载时禁用 pickle，计算时转回 FP32。它不保存优化器状态，不能用于精确断点续训。`config.json`、`history.jsonl` 和 `metrics.json` 分别记录配置、逐轮损失、最终测试和去标题消融。

## 六档模型如何比较

按 `--size` 选择[架构与学习率预设](../verseboat/sizes.py)。下表中每个注意力头的维度均为 64。Tiny 与 Base 的峰值学习率相同，更宽的模型按隐藏维度近似反比调低峰值，降低训练不稳定风险。这个实验比较的是各档训练配置，无法单独归因于参数数量。

| 预设 | 参数量 | 层数 | 隐藏维度 | 头数 | 峰值学习率 |
|:---|---:|---:|---:|---:|---:|
| tiny | 2,970,816 | 4 | 192 | 3 | 0.0012 |
| base | 13,022,592 | 6 | 384 | 6 | 0.0012 |
| large | 53,581,440 | 10 | 640 | 10 | 0.00072 |
| xl | 89,764,608 | 12 | 768 | 12 | 0.0006 |
| xxl | 161,624,960 | 16 | 896 | 14 | 0.000514 |
| max | 259,441,664 | 20 | 1,024 | 16 | 0.00045 |

所有模型使用相同的数据、条件采样规则、全局批量和种子。每轮结束后比较验证集正文 NLL。连续 4 轮没有严格改善就停止，最多 20 轮。需要全部重跑时，以下 Bash 示例会按顺序复用当前可见的两张卡。

```bash
set -e
for size in tiny base large xl xxl max; do
  torchrun --standalone --nproc_per_node=2 -m verseboat.train --size "$size" --out "runs/$size"
done
```

Base 的记录在 [benchmarks/v1](../benchmarks/v1)，其余五档在 [scales](../benchmarks/v1/scales)。单独下载某一档后，用相同提示生成对照样例。

```bash
python -m verseboat download --size tiny
python scripts/compare.py --size tiny
```

要在本地比较六个版本，用 `python -m verseboat download --size all` 下载全部，再运行 `python scripts/compare.py`。默认写入 `runs/comparison/`。要使用新结果重新构建图表时，将选定的结果放在 `benchmarks/v1/comparison/`，运行 `python scripts/scale_report.py` 及 `python scripts/gallery.py`。后两条命令分别生成对照表、[同题诗集](gallery.md) 和可直接双击打开的离线 HTML。

## 读图方法

横向速度对照采用 4 线程 CPU 和默认 12 路候选。每档预热一次，再记录 4 组固定七言四句提示的生成时间中位数，包括采样与重排。模型依次装载，不含装载时间。每个输入只测一次，结果受系统负载影响。它与下方的单项缓存基准测量范围不同。

## Base 结构

```text
[诗形] [标题 × 12] [关键词标记] [提示 × 8] [起笔] [正文 × 20 / 28 / 40 / 56]
 └────────────────── 条件，无直接损失 ─────────┘  └──── 逐字预测 ──────────┘
                      ↓
     字嵌入 + 绝对位置 + 下一个字的句序与句内位置
                      ↓
     6 × (Pre-LN → 多头因果注意力 → 残差 → Pre-LN → SwiGLU → 残差)
                      ↓
              LayerNorm → 共享词嵌入投影
```

- 词表 6,144，隐藏维度 384，6 个注意力头，每头 64 维，前馈层 1,024 维，共 13,022,592 个可训练参数。
- 标题与关键词空位使用学得的空标记。正文只在右侧填充，因果注意力不会看到未来的补齐位。起笔位置预测首字。损失忽略所有条件位置与右侧补齐。标点在解码后恢复。
- 每条训练样本以 20% 概率隐藏标题。前四句各随机取第 1–2 或 3–4 字作候选词，保留前 0、1、2、3、4 个词的概率分别为 45%、20%、18%、11%、6%。这是确定规则与随机抽取，不依赖外部模型。验证和测试不提供这些词。
- 多卡训练给各进程分配不重叠的批次切片。累加各卡的正文有效字数，局部交叉熵总和乘以卡数再除以全局字数，抵消 DDP 默认的梯度平均。每轮打乱，舍去末尾 36 首不足一批的数据。评估集不舍弃样本。
- AdamW，峰值学习率 0.0012，前 400 步线性预热，余弦下降至峰值的 10%。权重衰减 0.08，dropout 0.12，梯度裁剪 1.0，种子 42。完整配置见 [config.json](../benchmarks/v1/config.json)。

## 评估与样例

```bash
python -m verseboat download
python -m verseboat.evaluate --model models/verseboat-v1.npz --out runs/check.json
python scripts/check_samples.py --out runs/samples.json
python scripts/benchmark_decode.py --out runs/speed.json
```

在给定正确历史字符的条件下，逐字累加以自然对数计算的负对数似然，除以全部有效正文字数，再取指数得到 PPL。字频基线采用加一平滑，二元基线用 20 个字频分布的伪计数平滑，并用起笔标记作为首字符的上下文。二者都只在训练正文上拟合。

六档都用两张 A800 80GB、PyTorch 2.14.1 和 BF16 混合精度训练。每档都在按验证集选好模型后才评测测试集。标题消融沿用相同权重和诗形，清空标题槽。Base 在 CPU 上使用 PyTorch 2.8.0 复核。精度、硬件、软件版本会导致分数和采样文本略有差异。这里的 PPL 不能与不同语料、词表、损失范围或使用答案关键词的结果直接比较。

缓存对照取测试集中前 12 首七言四句诗，逐步提供相同输入。预热后交替测量 6 轮，记录各模式 28 步模型前向计算的中位耗时，核验逐位置 logits 接近。耗时不含分词、韵脚选择、采样或网页渲染。不同设备的绝对耗时会不同。

## 生成机制与限制

默认并行采样 12 首，使用温度、Top-k、Top-p、重复惩罚及词语命中重排。硬性约束在采样时写入或屏蔽候选，不能将强制出现的字当成模型自由写出的结果。偶句末字只按普通话韵母近似分组，多音字取默认读音。四句和八句指外形，不能据此认定为合律的绝句或律诗。

公开的 7 个例子是人工挑选的提示与种子，其输出未手改。脚本对比了编码后的完整正文，均未与训练集整首相同。这不排除部分诗句、意象或短语与原作相同。模型也可能用词生硬、语义跳跃或误用典故。

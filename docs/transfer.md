# 经史入诗

[离线实验报告](https://github.com/YuuPhonium/Verseboat/releases/download/v1.1.0/verseboat-transfer.html) · [训练记录](../benchmarks/transfer) · [v1 实验](training.md) · [English](#english)

## 先读古文，再学写诗

对每个规模重新初始化同一套 Decoder-only Transformer。预训练时按连续古文预测下一个字，使用绝对位置，不使用诗歌行列编码。微调时恢复诗体、题目、关键词和行列位置，对正文计算损失。推理沿用原来的本地写作界面、生成约束和词表。

```bash
python -m pip install .
python -m verseboat download --transfer --size large
python -m verseboat write --transfer --size large --title 宇治川 --keywords "晚风 流水" --seed 42
python -m verseboat serve --transfer
```

`--transfer` 与旧版使用不同文件名和校验清单。省略该选项仍可运行第一版。用 `python -m verseboat list --transfer` 检查新一组权重。预训练版默认使用 53.6M 参数的 Large，作为模型大小和生成速度上的折中。要在同一个页面切换六档，可执行 `python -m verseboat download --transfer --size all`。

## 结果

![按模型参数量比较旧版与迁移版测试困惑度](transfer.svg)

<!-- RESULTS -->
| 模型 | 参数 | 旧版测试 PPL | 新版测试 PPL | 相对变化 | 配对 95% 区间 | 无标题 PPL | 最佳 / 训练轮 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| tiny | 3M | 95.87 | 104.22 | +8.70% | +8.24% 至 +9.15% | 111.59 | 12 / 12 |
| base | 13M | 79.68 | 79.58 | -0.12% | -0.63% 至 +0.42% | 86.86 | 12 / 12 |
| large | 53.6M | 81.94 | 75.58 | -7.75% | -8.29% 至 -7.19% | 83.06 | 6 / 9 |
| xl | 89.8M | 82.49 | 74.65 | -9.51% | -10.06% 至 -8.95% | 82.22 | 5 / 8 |
| xxl | 161.6M | 82.19 | 73.77 | -10.24% | -10.79% 至 -9.71% | 81.23 | 4 / 7 |
| max | 259.4M | 82.99 | 73.24 | -11.74% | -12.33% 至 -11.16% | 80.67 | 3 / 6 |

字符困惑度（PPL）越低越好。按验证集选出的 259.4M 在第 3 轮达到最佳，验证困惑度 72.03。Tiny 到第 12 轮仍在改善，这次训练预算下的退步无法说明预训练对所有小模型都有害。

| 同配置对照 | 随机初始化 | 预训练初始化 | 相对变化 | 配对 95% 区间 |
| --- | ---: | ---: | ---: | ---: |
| 13M | 82.74 | 79.58 | -3.82% | -4.28% 至 -3.35% |
| 53.6M | 81.89 | 75.58 | -7.70% | -8.23% 至 -7.15% |

同配置下，预训练让 Base 与 Large 的测试困惑度分别降低了 3.82% 和 7.70%。Base 相比原来训练了 20 轮的基线只低 0.12%，对应的配对区间跨过零。要判断收益，必须说明对照的学习率和训练轮数。更大模型的最佳轮次仍然偏早，建议按验证集选择权重。

**固定提示样例**　诗题《宇治川》，意象「晚风」「流水」，种子 42，12 个候选。

- 3M　晚风吹雨涨江云，流水东来二月春。行客不知归未得，更无人事可怜人。
- 13M　晚风吹雨湿征衣，流水潺湲乱客衣。天地无情春自老，桃花开尽杏花稀。
- 53.6M　晚风吹雨作秋声，流水穿山到此清。客子不知行路远，何人更向此中行。
- 89.8M　晚风吹雨打船窗，流水高山满眼凉。我欲乘桴乘此去，聊持一叶泛沧浪。
- 161.6M　晚风一叶荻花秋，流水年年自古愁。正是江南好时节，可怜心事落悠悠。
- 259.4M　晚风吹雨过前山，流水桃花几度湾。老子身闲心自乐，小窗趺坐对青山。

在八组固定请求、六档迁移模型的 48 首样诗中，有 0 首与微调训练集整首匹配。样本只用于展示，不能据此估计整体复述率。
<!-- END RESULTS -->

## 语料和防泄漏检查

- [chinese-poetry](https://github.com/chinese-poetry/chinese-poetry/tree/b8594f81a89752241442f2ce267d6f66f96704ee) 提供唐宋诗、宋词、元曲、楚辞、五代诗词等。原项目使用 [MIT 许可](chinese-poetry-LICENSE.txt)。
- [gujilab](https://github.com/gujilab/chinese-classical-corpus/tree/09a6873e46760f20027e20bf48814f5c5cc05d66) 提供《史记》《资治通鉴》等经史。只取 `output/corpus.jsonl` 中经、史两类的正文，排除翻译、指令和字书。结构化数据按[来源说明](https://github.com/gujilab/chinese-classical-corpus/blob/09a6873e46760f20027e20bf48814f5c5cc05d66/LICENSE)采用 CC0。
- 使用 OpenCC 转简体，保留基本区汉字。与诗歌三份分区的整篇匹配共剔除 223,177 条，再与验证和测试正文建立的 266,153 个连续十字片段比对，移除 59 条重合文档。匹配使用诗舟词表 ID，两个不同生僻字即使都映射为未知字，也不会绕开检查。
- 每篇原文按最多 78 个目标字切窗，首窗使用边界符，后续窗携带前一字。舍弃少于 10 字、不同字少于 5 个、未知字占比超过 10% 的窗口。按全文哈希划分训练与验证，过滤了 977 个重复窗口。保留 364,888 个训练窗口，共 24,409,370 字，其中 177,491 个未知字。另有 3,176 个验证窗口，共 206,872 字。[逐来源统计](../benchmarks/transfer/classics.json)
- 下游沿用 [v1 分区](data.md)，训练 212,516 首、验证 4,527 首、测试 4,472 首。只用验证损失决定轮次。评测保留诗体与标题，不给关键词，另测去标题版本。测试集只用于报告和既定的重合检查。短引文、异文、同义改写仍有可能出现。

## 对照和复现

环境为 Linux、Python 3.12、两张 A800 80GB、PyTorch 2.14.1 和 BF16 自动混合精度。使用全局批量 512、种子 42。预训练 4 轮，微调最多 12 轮，连续 3 轮无改进则提前停止。两个阶段各自从头建立 AdamW 优化器和余弦学习率计划，峰值学习率见 [训练脚本](../scripts/transfer.sh)。验证使用完整分区，每轮训练随机丢弃不足一个全局批量的尾部。预训练与微调的最优权重均经 FP16 存储，下一阶段或评测时再加载。

```bash
python -m pip install -e ".[dev]"
python -m verseboat.data --fetch
python -m verseboat.classics --fetch
bash scripts/transfer.sh
```

第一组对照为 v1 的六档纯诗歌训练，最多 20 轮。因学习率和步数也有差异，不能将全部差异归因于新增语料。第二组对照在 Base 和 Large 上保持下游数据、优化器、随机种子、峰值学习率和最大轮数一致，直接从随机初始化开始。它能判断在同样的下游训练设置下，预训练初始化是否有帮助。两组的总算力仍不同，不能把收益单独归结于字数、文体或额外计算。

若有 v1 训练目录，可执行下面的配对评测。基线目录按 `runs/<size>/best.npz` 排列。用可见标题分组，在两种权重上对相同的组做配对有放回抽样，计算 2,000 个按字加权的困惑度相对变化。百分位区间只估计测试样本的抽样不确定性。每档只有一个训练种子，区间没有覆盖训练随机性。未知标题按相同编码保守合并。

```bash
python -m verseboat.paired --baseline runs --transfer runs/transfer
python -m scripts.compare --transfer --out runs/comparison-ft
python -m scripts.transfer_report
```

第二条命令读取已下载到 `models/` 的权重，第三条从发布时保留的 [benchmark 快照](../benchmarks/transfer) 重建报告。固定八组请求使用相同种子、候选数与约束，保留原始诗作。整首与微调训练集匹配检查不涵盖局部复述。押韵使用现代普通话近似韵部，困惑度也不能衡量诗意。

## Qwen3.5-0.8B-Base

原模型为 [Qwen/Qwen3.5-0.8B-Base](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base/tree/dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68)，采用 [Apache 2.0 许可](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base/blob/dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68/LICENSE)。严格核对模型文件、分词器和语言模型张量。仅读取官方权重的文字主干和绑定输出头，训练 752,393,024 个参数。视觉编码器、辅助多词预测模块不参与。该分支是从已有基础模型继续训练的独立实验。

```bash
python -m pip install -e ".[qwen]"
hf download Qwen/Qwen3.5-0.8B-Base --revision dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68 --local-dir qwen-base
python -m verseboat.qwen_data --model qwen-base
torchrun --standalone --nproc_per_node=2 -m verseboat.qwen_train --batch 48 --accumulate 2
python -m verseboat.qwen_write --model runs/qwen/finetune --title 江南春雨 --form 七言绝句
```

先按上节生成两份语料。预处理核对原有分区、顺序、窗口与词表 ID，从原文取回生僻字后使用 Qwen 原生分词器。模型输入为诗体、题目和正文标志，不使用对话模板。训练时随机隐藏约两成标题，不给关键词，诗尾加结束符。测试只计正文，不计提示词和结束符。原始 Base、继续预训练、诗歌微调三个阶段都保留相同的评测口径。若中断，`--resume` 可以复用同一实验中已完整结束的阶段。

先对古文做 1 轮全参数继续预训练，再对唐宋诗做 2 轮全参数微调。两阶段的学习率峰值依次为 0.00001 和 0.000008，全局批量 192。按长度分桶，只投影参与损失的词元。优化器持有 FP32 参数，前向使用 BF16 自动混合精度，保存 BF16 safetensors。运行时可选安装与环境适配的 `flash-linear-attention` 和 `causal-conv1d` 加速包。

比较使用每个正文汉字的平均负对数概率（以 2 为底，单位 bits/字）。对诗舟来说它相当于字符困惑度的二进制对数。Qwen 的分母同样是汉字数，分子是原生分词序列的总负对数概率。共同子集仅纳入标题和正文均无诗舟未知字的 4,246 首诗。上游 Base 的完整预训练语料未知，可能已经见过测试诗。两种模型在分词、提示形式、上游训练量上都有差异，无法据此判定架构本身的优劣。

<!-- QWEN -->
| 模型阶段 | 全测试集 bits/字 | 共同子集 bits/字 | 不给标题 bits/字 |
| --- | ---: | ---: | ---: |
| Qwen · 官方 Base | 8.5224 | 8.4869 | 8.7681 |
| Qwen · 古文继续预训练 | 7.2214 | 7.1841 | 7.3871 |
| Qwen · 唐宋诗微调 | 6.3417 | 6.3028 | 6.4948 |
| 诗舟 · 259.4M | 6.1946 | 6.1656 | 6.3340 |

Qwen 的样例采用贪心解码，不使用诗舟的格律约束、候选重排和韵脚筛选。[查看四首未润色原文](../benchmarks/transfer/qwen/samples.json)
<!-- END QWEN -->

## English

This experiment compares six Verseboat sizes on the original title-grouped Tang and Song split. We first train an unconditional next-character model on 24.41 million characters of additional classical Chinese, then fine-tune on 212,516 poems. We exclude full matches to the original poems and remove source documents containing any ten-token span from the validation or test poems. Short or paraphrased overlap remains possible.

Use `python -m verseboat download --transfer --size large` and `python -m verseboat serve --transfer` for the new checkpoints. The original checkpoints remain available without the flag. Validation chooses the checkpoint. Lower test perplexity means more probability assigned to the observed characters. It does not measure literary quality. Two matched scratch controls isolate the initialization change under the same downstream schedule. All runs use one seed.

The Qwen experiment starts from the official base weights and trains the language stack only. We report bits per Han character and a shared-vocabulary subset to reduce tokenizer-related bias. The base model's prior exposure to the evaluation material is unknown. See the [raw results](../benchmarks/transfer) and [interactive report](https://github.com/YuuPhonium/Verseboat/releases/download/v1.1.0/verseboat-transfer.html).

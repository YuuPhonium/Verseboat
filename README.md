![诗舟 · 从零训练的中文古诗生成器](docs/cover.svg)

# 诗舟 Verseboat

**简体中文** · [English](#english)　｜　[下载模型与数据](https://github.com/YuuPhonium/Verseboat/releases/tag/v1.0.0) · [六档同题诗集](docs/gallery.md) · [训练与复现](docs/training.md) · [语料说明](docs/data.md)

给一个诗题，选几个意象，让一艘小船从唐宋诗里驶来。

**[经史入诗 · 迁移学习实验](docs/transfer.md)**　[下载新权重](https://github.com/YuuPhonium/Verseboat/releases/tag/v1.1.0)　·　[离线对读报告](https://github.com/YuuPhonium/Verseboat/releases/download/v1.1.0/verseboat-transfer.html)

<!-- TRANSFER_CN -->
新增 2,440.94 万字古汉语训练文本，六档先预训练再微调。按验证集选出的 **259.4M** 在 4,472 首测试诗上的字符困惑度为 **73.24**，同档旧版为 82.99。预训练收益随规模而变，Tiny 这档反而从 95.87 升至 104.22。另有两组从零训练对照，以及 Qwen3.5-0.8B-Base 的文字模型继续训练实验。
<!-- END TRANSFER_CN -->

诗舟是一组用 PyTorch 从零训练的中文 Transformer，**从 297 万到 2.59 亿参数**。它能写五言、七言，四句或八句，也能按你指定的字藏头、嵌词。默认模型约 25 MiB，普通 CPU 即可离线生成，浏览器里可以把诗保存为竖排 PNG。

![诗舟本地写诗界面，左侧选择诗题与诗形，右侧是模型生成的《江南春雨》](docs/desk.jpg)

想先看看模型写得怎么样？[下载离线诗集](https://github.com/YuuPhonium/Verseboat/releases/download/v1.0.0/verseboat-gallery.html)，用浏览器打开，选两档模型并排读同题作品。诗集展示预生成样例，不需要安装 Python。

## 快速上手

使用 Python 3.10 以上版本，建议在独立虚拟环境中安装。只写诗无需下载训练数据。

```bash
git clone https://github.com/YuuPhonium/Verseboat.git
cd Verseboat
python -m pip install .
python -m verseboat download
python -m verseboat serve
```

打开 [本地写诗页](http://127.0.0.1:8719/)。界面只监听本机，生成时不需要 API 密钥。按 `Ctrl+C` 停止服务。

默认下载 `base`。也可以只下载一档，或将多档模型放在 `models/` 下，在网页右上角切换。切换时只保留当前模型。安装新权重后请重启网页服务。

```bash
python -m verseboat download --size tiny
python -m verseboat write --size tiny --title 山行 --width 5
python -m verseboat serve --size tiny
```

## 同一个题目，六种规模

下面保留第一版从零训练的基线。要使用先读古文的版本，请在下载和使用时都加上 `--transfer`。两组权重可以同时留在本机。

```bash
python -m verseboat download --transfer --size large
python -m verseboat write --transfer --size large --title 宇治川 --keywords "晚风 流水" --seed 42
python -m verseboat serve --transfer
```

**日常写诗建议从 Base 开始。** 在这次实验中，13M 的验证困惑度最低（78.74），测试困惑度为 79.68。Tiny 只需 5.8 MiB 权重，适合优先考虑响应速度的设备。参数量最大的 Max 在第 5 轮达到最佳验证表现，之后训练损失仍在下降，验证困惑度却从 81.08 升至 161.86。现有数据量和训练配置下，更大的模型更早出现了过拟合。

![六档模型在同一测试集上的困惑度、CPU 实测耗时和权重体积](docs/scales.svg)

可选 `tiny`、`base`、`large`、`xl`、`xxl`、`max`。运行 `python -m verseboat list` 查看本机已安装的版本。默认下载单个模型，使用 `python -m verseboat download --size all` 可顺序下载全部。CLI 使用随包校验值检查每份权重。

六个版本共用语料、词表、全局批量和评估口径。更宽的模型降低了峰值学习率，各档独立早停。图中橙色表示验证集最优，CPU 耗时包含 12 路采样及重排，未计入加载。详见[每档训练轮次、完整样例和下载入口](docs/gallery.md)。

## 三种写法

下面三段均为 Base 权重的实际输出，未手工改字。

### 给一幅风景

```bash
python -m verseboat write --title 秋江晚渡 --keywords "孤舟 明月" --width 5 --seed 42
```

> 孤舟泊寒水，明月照秋江。<br>
> 何处吹芦苇，萧萧霜露凉。

### 把四个字藏在句首

```bash
python -m verseboat write --title 春江花月 --acrostic 春江花月 --seed 123
```

> **春**江流水落花前，<br>
> **江**上游人忆去年。<br>
> **花**下樽前莫惆怅，<br>
> **月**明风急柳绵绵。

### 让指定意象一定出现

```bash
python -m verseboat write --title 夜泊 --keywords "孤舟 明月" --weave --seed 123
```

> 夜泊**孤舟**一叶轻，碧天**明月**满江城。<br>
> 渔人不解相思语，正听芦花暗雪声。

| 要调整的内容 | 参数 | 规则 |
| --- | --- | --- |
| 诗形 | `--width 5 --lines 8` | 每句 5 或 7 字，整首 4 或 8 句 |
| 意象 | `--keywords "清风 明月"` | 软提示，合计不超过 8 个汉字 |
| 嵌词 | `--weave` | 1 到 4 个双字词，依次放在各句第三、四字 |
| 藏头 | `--acrostic 春江花月` | 一个汉字对应一句 |
| 韵脚 | `--no-rhyme` | 默认偶数句按普通话近韵约束，可关闭 |
| 变化 | `--temperature 0.82 --seed 42` | 温度越低越保守，换种子可生成新版本 |
| 接入脚本 | `--json` | 返回分句、命中的意象、韵脚和种子 |

省略标题和关键词就可以自由生成。建议用简体字。模型不保证符合平水韵、平仄或对仗，也可能复现古诗里的句子，适合写作练习和模型实验。

## 标题对 Base 有多大帮助？

把规范化后相同的标题分到同一集合，正文去重后，训练集有 **212,516** 首，验证集 **4,527** 首，测试集 **4,472** 首。测试时不给从答案提取的关键词，只计算 172,940 个正文字符的损失。

| 相同测试集、相同词表 | 每字负对数似然 ↓ | 字级困惑度 ↓ |
|:--|--:|--:|
| 字频模型 | 7.1879 | 1323.26 |
| 二元模型 | 6.4117 | 608.93 |
| 诗舟，保留诗形、隐藏标题 | 4.4693 | 87.30 |
| **诗舟，给定诗形与标题** | **4.3780** | **79.68** |

给出标题后，测试集困惑度下降约 **8.7%**。这说明题名有助于预测下一字。诗意、连贯性和用典仍需读者判断。

![验证集困惑度从 182.11 下降到第 16 轮的 78.74](docs/curve.svg)

Base 在两张 A800 80GB 上训练 20 轮，按验证集选择第 16 轮。发布权重在 CPU 上复算得到 79.676。推理开启 KV 缓存后，同机 4 线程、12 路候选、28 步前向计算的耗时中位数从 2.12 秒降至 0.30 秒，不包含加载、采样和网页时间。

[训练记录](benchmarks/v1/history.jsonl) · [测试指标](benchmarks/v1/metrics.json) · [CPU 复核](benchmarks/v1/cpu.json) · [解码对照](benchmarks/v1/decode.json) · [7 个可复现实例](benchmarks/v1/samples.json)

## 从代码读起

| 文件 | 核心问题 |
| --- | --- |
| [data.py](verseboat/data.py) | 如何筛选唐宋诗、分组切分并仅用训练集建表？ |
| [model.py](verseboat/model.py) | 如何让因果注意力知道正在写第几句、第几个字？ |
| [train.py](verseboat/train.py) | 如何只对正文计损失，并在双卡之间按有效字数归一化？ |
| [generate.py](verseboat/generate.py) | 如何组合藏头、嵌词、近韵和多候选重排？ |
| [evaluate.py](verseboat/evaluate.py) | 怎样比较基线、消融实验和发布权重？ |

原始语料来自 [chinese-poetry](https://github.com/chinese-poetry/chinese-poetry)，其[许可与署名](docs/chinese-poetry-LICENSE.txt)保留在仓库及数据包中。

---

## English

**[Classical pretraining experiment](docs/transfer.md#english)** · [New weights](https://github.com/YuuPhonium/Verseboat/releases/tag/v1.1.0) · [Interactive report](https://github.com/YuuPhonium/Verseboat/releases/download/v1.1.0/verseboat-transfer.html)

<!-- TRANSFER_EN -->
The transfer series pretrains all six sizes on 24.41 million additional classical Chinese characters, then fine-tunes on poetry. The validation-selected **259.4M** has a test character perplexity of **73.24**, compared with 82.99 for the same size trained on poetry alone. Tiny regressed. Use `python -m verseboat download --transfer --size large` and `python -m verseboat serve --transfer` for the 53.6M checkpoint. See the report for two schedule-matched controls and an independent Qwen3.5-0.8B-Base experiment.
<!-- END TRANSFER_EN -->

[↑ 简体中文](#诗舟-verseboat) · [Release](https://github.com/YuuPhonium/Verseboat/releases/tag/v1.0.0) · [Model and training notes](docs/training.md)

Verseboat is a family of **six decoder-only Transformers, from 3M to 259M parameters**, trained from scratch on classical Chinese poetry. Generate four or eight lines of five or seven Chinese characters. Use a title and optional imagery, pin a phrase to specific positions, or spell an acrostic down the first column. A local browser interface exports printable poem cards. No cloud API is required.

```bash
git clone https://github.com/YuuPhonium/Verseboat.git
cd Verseboat
python -m pip install .
python -m verseboat download
python -m verseboat write --title 秋江晚渡 --keywords "孤舟 明月" --width 5 --seed 42
python -m verseboat serve
```

Open [the local writing desk](http://127.0.0.1:8719/). The interface is in Chinese. Use `--json` for structured output, `--acrostic 春江花月` to set line initials, and `--weave` to insert two-character terms. The rhyme option uses approximate Mandarin finals. The model does not enforce historical tone patterns or guarantee originality.

Use `--size` with `download`, `write` or `serve` to select `tiny`, `base` (default), `large`, `xl`, `xxl` or `max`. The web interface lets you switch between locally installed models. [Compare the six models](docs/gallery.md) or [download the standalone HTML gallery](https://github.com/YuuPhonium/Verseboat/releases/download/v1.0.0/verseboat-gallery.html) to compare outputs without installing Python.

The title-grouped split contains 212,516 training, 4,527 validation and 4,472 test poems. We report character-level perplexity over the poem body only, without reference keywords. Holding form fixed, the Base checkpoint scored **79.68** with the title and **87.30** without. Base had the lowest validation perplexity among the six runs. Larger variants began overfitting earlier on this corpus. The comparison uses a lower peak learning rate for wider models. All measurements, including the CPU recheck, are in [benchmarks/v1](benchmarks/v1).

The [source collection](https://github.com/chinese-poetry/chinese-poetry) is credited under its [MIT license](docs/chinese-poetry-LICENSE.txt).

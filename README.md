![诗舟 · 从零训练的中文古诗生成器](docs/cover.svg)

# 诗舟 Verseboat

**简体中文** · [English](#english)　｜　[下载模型与数据](https://github.com/YuuPhonium/Verseboat/releases/tag/v1.0.0) · [训练与复现](docs/training.md) · [语料说明](docs/data.md)

给一个诗题，选几个意象，让一艘小船从唐宋诗里驶来。

诗舟是一个用 PyTorch 从零训练的 **1,302 万参数中文 Transformer**。它能写五言、七言，四句或八句，也能按你指定的字藏头、嵌词。下载约 25 MiB 的权重后，普通 CPU 即可离线生成，浏览器里可以把诗保存为竖排 PNG。

![诗舟本地写诗界面，左侧选择诗题与诗形，右侧是模型生成的《江南春雨》](docs/desk.jpg)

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

也可以直接在终端写诗。下面三段均为发布权重的实际输出，未手工改字。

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

## 模型学到了什么？

把规范化后相同的标题分到同一集合，正文去重后，训练集有 **212,516** 首，验证集 **4,527** 首，测试集 **4,472** 首。测试时不给从答案提取的关键词，只计算 172,940 个正文字符的损失。

| 相同测试集、相同词表 | 每字负对数似然 ↓ | 字级困惑度 ↓ |
|:--|--:|--:|
| 字频模型 | 7.1879 | 1323.26 |
| 二元模型 | 6.4117 | 608.93 |
| 诗舟，保留诗形、隐藏标题 | 4.4693 | 87.30 |
| **诗舟，给定诗形与标题** | **4.3780** | **79.68** |

给出标题后，测试集困惑度下降约 **8.7%**。这说明题名有助于预测下一字。诗意、连贯性和用典仍需读者判断。

![验证集困惑度从 182.11 下降到第 16 轮的 78.74](docs/curve.svg)

两张 A800 80GB 训练 20 轮，按验证集选择第 16 轮。发布权重在 CPU 上复算得到 79.676。推理开启 KV 缓存后，同机 4 线程、12 路候选、28 步前向计算的耗时中位数从 2.12 秒降至 0.30 秒，不包含加载、采样和网页时间。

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

[↑ 简体中文](#诗舟-verseboat) · [Release](https://github.com/YuuPhonium/Verseboat/releases/tag/v1.0.0) · [Model and training notes](docs/training.md)

Verseboat is a **13M-parameter decoder-only Transformer** trained from scratch on classical Chinese poetry. Generate four or eight lines of five or seven Chinese characters. Use a title and optional imagery, pin a phrase to specific positions, or spell an acrostic down the first column. A local browser interface exports printable poem cards. No cloud API is required.

```bash
git clone https://github.com/YuuPhonium/Verseboat.git
cd Verseboat
python -m pip install .
python -m verseboat download
python -m verseboat write --title 秋江晚渡 --keywords "孤舟 明月" --width 5 --seed 42
python -m verseboat serve
```

Open [the local writing desk](http://127.0.0.1:8719/). The interface is in Chinese. Use `--json` for structured output, `--acrostic 春江花月` to set line initials, and `--weave` to insert two-character terms. The rhyme option uses approximate Mandarin finals. The model does not enforce historical tone patterns or guarantee originality.

The title-grouped split contains 212,516 training, 4,527 validation and 4,472 test poems. We report character-level perplexity over the poem body only, without reference keywords. Holding form fixed, the same checkpoint scored **79.68** with the title and **87.30** without. All measurements, including the CPU recheck, are in [benchmarks/v1](benchmarks/v1).

The [source collection](https://github.com/chinese-poetry/chinese-poetry) is credited under its [MIT license](docs/chinese-poetry-LICENSE.txt).

import json

import numpy as np
import pytest
import torch

from verseboat.data import (
    BLANK,
    BODY,
    KEY_AT,
    PAD,
    SPECIAL,
    START,
    encode,
    parse,
    prepare,
    split_for,
)
from verseboat.evaluate import baselines, transitions
from verseboat.train import conditions, token_loss


def test_four_lines_and_jsonl():
    text = "白日依山尽|黄河入海流|欲穷千里目|更上一层楼"
    assert parse("登鹳雀楼", text, str)[2] == 0
    assert parse("短句", "一二三，四五六。", str) is None
    assert parse("", text.replace("白日", "白X"), str) is None
    assert parse("", text.replace("尽", ""), str) is None
    assert parse("", "白日依山尽|" * 4, str) is None
    assert split_for("山行", "甲") == split_for("山行", "乙")


def test_grouped_dataset_and_train_only_vocabulary(tmp_path):
    from opencc import OpenCC

    convert = OpenCC("t2s").convert
    rows, seen = [], set()
    for i in range(2000):
        title = convert("诗题" + chr(0x5100 + i))
        split = split_for(title, "")
        if split in seen:
            continue
        body = (
            "春风吹小雨|明月入江南|行人归路远|秋色满青"
            + {"train": "山", "valid": "林", "test": "园"}[split]
        )
        rows.append({"title": title, "content": body})
        seen.add(split)
        if len(seen) == 3:
            break
    raw = tmp_path / "poems.jsonl"
    raw.write_text("\n".join(json.dumps(x) for x in rows + rows), encoding="utf-8")
    prepare(raw, tmp_path)
    summary = json.loads((tmp_path / "stats.json").read_text())
    vocab = json.loads((tmp_path / "vocab.json").read_text(encoding="utf-8"))
    assert summary["raw"] == 6 and summary["unique"] == 3
    assert "山" in vocab and "园" not in vocab and "林" not in vocab
    assert summary["test"]["unk"] == 1
    assert baselines(tmp_path, len(vocab))["bigram"]["chars"] == 20


def test_target_alignment_and_prompt_hints():
    row = parse("古诗", "天生一片月，人在万重山。行到江头路，云开又复还。", str)
    tokens = SPECIAL + sorted(set(row[1] + row[0]))
    x = encode([row] * 12, {c: i for i, c in enumerate(tokens)})
    left, right = transitions(x)
    assert left[0] == BODY and right[0] == tokens.index("天")
    assert len(right) == 240 and PAD not in right
    raw = torch.from_numpy(x).long()
    torch.manual_seed(42)
    changed = conditions(raw.clone())
    assert torch.equal(changed[:, START:], raw[:, START:])
    assert (changed[:, KEY_AT:START] != BLANK).any()
    assert (changed[:, KEY_AT:START] == BLANK).any()


def test_padding_ignored_and_loss_is_sum():
    target = torch.tensor([[3, 1, 0, 0]])
    logits = torch.zeros(1, 4, 5)
    logits[0, 2:, 0] = -1000
    assert token_loss(logits, target).item() == pytest.approx(2 * np.log(5))

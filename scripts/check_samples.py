"""Regenerate the curated examples and check full-body overlap after tokenization."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from verseboat.data import START, han
from verseboat.generate import Request, compose
from verseboat.model import load_model

CASES = [
    Request("江南春雨", "烟雨 归舟", seed=89),
    Request("秋江晚渡", "孤舟 明月", width=5, seed=42),
    Request("春江花月", acrostic="春江花月", seed=123),
    Request("夜泊", "孤舟 明月", weave=True, seed=123),
    Request("山中听雨", "竹林 山窗", width=5, lines=8, seed=17),
    Request("宇治川", "晚风 流水", seed=42),
    Request(width=5, seed=17),
]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=Path("models/verseboat-v1.npz"))
    p.add_argument("--data", type=Path, default=Path("data/verse"))
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    torch.set_num_threads(4)
    model, tokens = load_model(args.model)
    assert tokens == json.loads((args.data / "vocab.json").read_text(encoding="utf-8"))
    train = np.load(args.data / "train.npy", allow_pickle=False, mmap_mode="r")[:, START + 1 :]
    ids = {v: i for i, v in enumerate(tokens)}
    rows = []
    for req in CASES:
        poem = compose(model, tokens, req)
        chars = [ids[c] for c in han("".join(poem["lines"]))]
        padded = np.zeros(train.shape[1], dtype=train.dtype)
        padded[: len(chars)] = chars
        identical = bool(np.any(np.all(train == padded, axis=1)))
        rows.append({"request": vars(req), "response": poem, "exact_train_match": identical})
        print(poem["title"], " ".join(poem["lines"]), "match:", identical)
    if args.out:
        args.out.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

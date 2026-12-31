"""Matched character-level baselines and an optional title ablation."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from .data import BODY, PAD, START


def transitions(matrix):
    targets = matrix[:, START + 1 :]
    mask = targets != PAD
    return matrix[:, START:-1][mask].astype(np.int64), targets[mask].astype(np.int64)


def baselines(directory, size):
    """Unigram with add-one smoothing, bigram with 20 unigram pseudo-observations."""
    train = np.load(directory / "train.npy", mmap_mode="r", allow_pickle=False)
    test = np.load(directory / "test.npy", allow_pickle=False)
    if not (train[:, START] == BODY).all() or not (test[:, START] == BODY).all():
        raise ValueError("Unexpected sequence layout")
    unigram = np.ones(size, dtype=np.int64)
    counts = np.zeros((size, size), dtype=np.int32)
    for start in range(0, len(train), 8192):
        left, right = transitions(train[start : start + 8192])
        unigram += np.bincount(right, minlength=size)
        np.add.at(counts, (left, right), 1)
    left, right = transitions(test)
    uni = unigram[right] / unigram.sum()
    bi = (counts[left, right] + 20 * uni) / (counts.sum(1)[left] + 20)

    def summarize(p):
        nll = float(-np.log(p).mean())
        return {"nll": nll, "ppl": math.exp(nll), "chars": len(p)}

    return {"unigram": summarize(uni), "bigram": summarize(bi)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/verse"))
    p.add_argument("--model", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    tokens = json.loads((args.data / "vocab.json").read_text(encoding="utf-8"))
    result = baselines(args.data, len(tokens))
    if args.model:
        import torch

        from .model import load_model
        from .train import evaluate, read_split

        torch.set_num_threads(min(4, torch.get_num_threads()))
        model, model_tokens = load_model(args.model, args.device)
        if model_tokens != tokens:
            raise ValueError("Model and dataset vocabulary differ")
        test = read_split(args.data, "test", torch.device(args.device))
        for label, title in [("test", True), ("no_title", False)]:
            result[label] = evaluate(model, test, 64, title=title)
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

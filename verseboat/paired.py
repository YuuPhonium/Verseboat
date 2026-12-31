"""Paired resampling on the same title groups. Estimates conditional sampling error only."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .data import START, TITLE_LEN, UNK
from .model import load_model
from .sizes import SIZES
from .train import amp


def intervals(group, chars, left, right, *, count=2000):
    """Report percent change in character PPL. A negative value favors the new checkpoint."""
    lengths = np.bincount(group, weights=chars)
    delta = np.bincount(group, weights=right - left)
    rng = np.random.default_rng(42)
    scores = []
    for pos in range(0, count, 100):
        draw = rng.integers(len(lengths), size=(min(100, count - pos), len(lengths)))
        scores.extend(100 * np.expm1(delta[draw].sum(1) / lengths[draw].sum(1)))
    return {
        "change_pct": 100 * math.expm1(delta.sum() / lengths.sum()),
        "ci95_pct": np.percentile(scores, [2.5, 97.5]).tolist(),
    }


@torch.inference_mode()
def losses(path, data, vocab):
    model, tokens = load_model(path, data.device)
    if tokens != vocab:
        raise ValueError("Unexpected vocabulary")
    out = []
    for batch in data.split(96):
        with amp(data.device):
            scores = model(batch[:, :-1])
            targets = batch[:, START + 1 :]
            loss = F.cross_entropy(
                scores.flatten(0, 1), targets.flatten(), ignore_index=0, reduction="none"
            )
        out.append(loss.reshape_as(targets).sum(1))
    return torch.cat(out).double().cpu().numpy()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/verse"))
    p.add_argument("--baseline", type=Path, default=Path("runs"))
    p.add_argument("--transfer", type=Path, default=Path("runs/transfer"))
    p.add_argument("--size", nargs="+", choices=SIZES, default=list(SIZES))
    args = p.parse_args()
    vocab = json.loads((args.data / "vocab.json").read_text(encoding="utf-8"))
    arr = np.load(args.data / "test.npy", allow_pickle=False)
    known = (arr != UNK).all(axis=1)
    # Merge any titles indistinguishable in the shared vocabulary conservatively.
    _, groups = np.unique(arr[:, 1 : 1 + TITLE_LEN], axis=0, return_inverse=True)
    groups = groups.reshape(-1)
    chars = (arr[:, START + 1 :] != 0).sum(axis=1)
    data = torch.as_tensor(
        arr, dtype=torch.long, device="cuda" if torch.cuda.is_available() else "cpu"
    )
    for size in args.size:
        here = args.transfer / size
        paths = {"v1": args.baseline / size / "best.npz", "finetune": here / "finetune/best.npz"}
        if (here / "scratch/best.npz").is_file():
            paths["scratch"] = here / "scratch/best.npz"
        nll = {name: losses(path, data, vocab) for name, path in paths.items()}
        report = {
            "group_count": int(groups.max() + 1),
            "known_rows": int(known.sum()),
            "known_chars": int(chars[known].sum()),
            "replicates": 2000,
            "seed": 42,
            "known_bpc": {
                k: v[known].sum() / chars[known].sum() / math.log(2) for k, v in nll.items()
            },
            "vs": {
                k: intervals(groups, chars, v, nll["finetune"])
                for k, v in nll.items()
                if k != "finetune"
            },
        }
        print(size, json.dumps(report), flush=True)
        (here / "paired.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

"""Compare the same forward passes with and without a KV cache on CPU."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from verseboat.data import FORM, START
from verseboat.model import load_model


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="models/verseboat-v1.npz")
    p.add_argument("--data", type=Path, default=Path("data/verse"))
    p.add_argument("--out", type=Path)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    model, _ = load_model(args.model)
    test = np.load(args.data / "test.npy", allow_pickle=False)
    x = torch.tensor(test[test[:, 0] == FORM + 1][:12], dtype=torch.long)

    def passes(cached):
        cache = {} if cached else None
        return torch.cat(
            [model(x[:, : START + 1 + i], last=True, cache=cache) for i in range(28)], dim=1
        )

    a, b = passes(False), passes(True)
    torch.testing.assert_close(a, b, atol=5e-4, rtol=1e-4)
    timings = {True: [], False: []}
    for i in range(6):
        for mode in (bool(i % 2), not bool(i % 2)):
            start = perf_counter()
            passes(mode)
            timings[mode].append(perf_counter() - start)
    report = {
        "threads": args.threads,
        "torch": str(torch.__version__),
        "batch": len(x),
        "steps": 28,
        "full_ms": 1000 * median(timings[False]),
        "cached_ms": 1000 * median(timings[True]),
        "max_abs_delta": (a - b).abs().max().item(),
        "runs_per_mode": 6,
    }
    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

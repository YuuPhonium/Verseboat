"""Score fixed prompts for every installed checkpoint, one model at a time."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from verseboat.data import START, han
from verseboat.generate import Request, compose
from verseboat.model import load_model
from verseboat.sizes import SIZES, model_path

CASES = [
    Request("江南春雨", "烟雨 归舟", seed=89),
    Request("春江花月", acrostic="春江花月", seed=123),
    Request("宇治川", "晚风 流水", seed=42),
    Request("夜泊", "孤舟 明月", weave=True, seed=123),
    Request("山行", "松风 白云", width=5, seed=42),
    Request("秋江晚渡", "孤舟 明月", width=5, seed=42),
    Request("山中听雨", "竹林 山窗", width=5, lines=8, seed=17),
    Request("登楼", "落日 长江", width=7, lines=8, seed=17),
]


def compare(name, train, vocab, *, transfer=False):
    path = model_path(name, transfer=transfer)
    model, tokens = load_model(path)
    spec = SIZES[name]
    if tokens != vocab or sum(p.numel() for p in model.parameters()) != spec.parameters:
        raise ValueError("Checkpoint does not match the published vocabulary and dimensions")
    ids = {v: i for i, v in enumerate(tokens)}
    compose(model, tokens, Request("春江", seed=1))
    results = []
    for q in CASES:
        start = perf_counter()
        result = compose(model, tokens, q)
        elapsed = perf_counter() - start
        body = han("".join(result["lines"]))
        encoded = np.zeros(train.shape[1], dtype=train.dtype)
        encoded[: len(body)] = [ids[c] for c in body]
        identical = bool(np.any(np.all(train == encoded, axis=1)))
        if len(body) != q.width * q.lines:
            raise AssertionError("Poem shape mismatch")
        if q.acrostic:
            assert body[:: q.width] == q.acrostic
        if q.weave:
            assert result["hits"] == q.keywords.split()
        results.append(
            {
                "request": vars(q),
                "poem": result,
                "ms": round(elapsed * 1000, 1),
                "exact_train_match": identical,
            }
        )
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            sha.update(chunk)
    report = {
        "name": name,
        "params": spec.parameters,
        "file_bytes": path.stat().st_size,
        "sha256": sha.hexdigest(),
        "torch": str(torch.__version__),
        "threads": torch.get_num_threads(),
        "median_7x4_ms": median([entry["ms"] for entry in results[:4]]),
        "examples": results,
    }
    print(name, report["median_7x4_ms"], "".join(results[0]["poem"]["lines"]), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=["all", *SIZES], default="all")
    parser.add_argument("--transfer", action="store_true")
    parser.add_argument("--data", type=Path, default=Path("data/verse"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.out is None:
        args.out = Path("runs/transfer-comparison" if args.transfer else "runs/comparison")
    torch.set_num_threads(args.threads)
    args.out.mkdir(exist_ok=True, parents=True)
    train = np.load(args.data / "train.npy", allow_pickle=False, mmap_mode="r")[:, START + 1 :]
    tokens = json.loads((args.data / "vocab.json").read_text(encoding="utf8"))
    for name in SIZES if args.size == "all" else [args.size]:
        report = compare(name, train, tokens, transfer=args.transfer)
        (args.out / f"{name}.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
        )


if __name__ == "__main__":
    main()

"""Tokenize the same source spans for Qwen without dropping rare Han characters."""

import argparse
import hashlib
import json
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import classics
from .data import UNK, encode, parse, records, split_for

SOURCE = "Qwen/Qwen3.5-0.8B-Base"
REVISION = "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68"
TOKENIZER_SHA256 = "fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927"
WEIGHTS_SHA256 = "c2b1e5a17d9c1e27685d92ed9b382911ebb99955ecd89052d1721241adfbab6c"
FORMS = ("五言绝句", "七言绝句", "五言律诗", "七言律诗")
EOS = 248044


def prompt(form, title):
    return f"体裁：{FORMS[form]}\n题目：{title}\n正文：\n"


def original_rows(source, directory, convert):
    """Verify both order and membership before using the lossless originals."""
    vocab = json.loads((directory / "vocab.json").read_text(encoding="utf-8"))
    ids = {c: i for i, c in enumerate(vocab)}
    seen, rows = set(), defaultdict(list)
    for title, text in records(source):
        item = parse(title, text, convert)
        if item is None or item[1] in seen:
            continue
        seen.add(item[1])
        rows[split_for(*item[:2])].append(item)
    for part in ("train", "valid", "test"):
        encoded = np.load(directory / f"{part}.npy", allow_pickle=False)
        if not np.array_equal(encode(rows[part], ids), encoded):
            raise ValueError(f"Original poetry no longer matches the {part} partition")
        known = (encoded != UNK).all(axis=1)
        yield part, rows[part], known


def pack(tokenizer, rows, target, *, append_eos=False):
    """Store packed variable-length sequences, no pickle and no internal padding."""
    lengths, starts, counts, tags, arrays = [], [], [], [], []
    for pos in range(0, len(rows), 4096):
        chunk = rows[pos : pos + 4096]
        prefixes = tokenizer.encode_batch([r[0] for r in chunk], add_special_tokens=False)
        bodies = tokenizer.encode_batch([r[1] for r in chunk], add_special_tokens=False)
        buf = []
        for (_, body, known), p, b in zip(chunk, prefixes, bodies):
            context = p.ids or [EOS]
            seq = context + b.ids + ([EOS] if append_eos else [])
            if not b.ids or len(seq) > 512:
                raise ValueError("Invalid tokenization")
            lengths.append(len(seq))
            starts.append(len(context))
            counts.append(len(body))
            tags.append(known)
            buf.extend(seq)
        arrays.append(np.asarray(buf, dtype="<i4"))
    data = np.concatenate(arrays)
    np.savez_compressed(
        target,
        tokens=data,
        length=np.array(lengths, dtype="<i2"),
        start=np.array(starts, dtype="<i2"),
        chars=np.array(counts, dtype="<i2"),
        known=np.array(tags, dtype=np.bool_),
    )
    report = {
        "rows": len(lengths),
        "chars": sum(counts),
        "targets": len(data) - sum(starts),
        "known_rows": sum(map(int, tags)),
        "max_length": max(lengths),
        "sha256": hashlib.sha256(data.tobytes()).hexdigest(),
    }
    print(target.name, report, flush=True)
    return report


def main():
    from opencc import OpenCC
    from tokenizers import Tokenizer

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--poetry", type=Path, default=Path("data/chinese-poetry"))
    p.add_argument("--classics", type=Path, default=Path("data/chinese-classical-corpus"))
    p.add_argument("--verse", type=Path, default=Path("data/verse"))
    p.add_argument("--stats", type=Path, default=Path("data/classics/stats.json"))
    p.add_argument("--model", type=Path, default=Path("qwen-base"))
    p.add_argument("--out", type=Path, default=Path("data/qwen"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    token_path = args.model / "tokenizer.json"
    if hashlib.sha256(token_path.read_bytes()).hexdigest() != TOKENIZER_SHA256:
        raise ValueError("Expected the pinned Qwen3.5-0.8B-Base tokenizer")
    tokenizer = Tokenizer.from_file(str(token_path))
    convert = OpenCC("t2s").convert
    plain = defaultdict(list)

    def collect(split, prev, body):
        plain[split].append((prev, body, True))

    expected = json.loads(args.stats.read_text(encoding="utf-8"))
    stats = {"model": SOURCE, "revision": REVISION}
    with tempfile.TemporaryDirectory(dir=args.out) as tmp:
        report = classics.build(
            classics.sources(args.poetry, args.classics),
            args.verse,
            Path(tmp),
            convert,
            on_row=collect,
        )
        for split in ("valid", "train"):
            if report[split] != expected[split]:
                raise ValueError(f"Pretraining spans changed for {split}")
            key = "pre_" + split
            stats[key] = pack(tokenizer, plain.pop(split), args.out / f"{key}.npz")
    rng = np.random.default_rng(42)
    for split, poems, known in original_rows(args.poetry, args.verse, convert):
        key = "verse_" + split
        train = split == "train"
        rows = [
            (prompt(form, "" if train and rng.random() < 0.2 else title), body, flag)
            for (title, body, form), flag in zip(poems, known)
        ]
        stats[key] = pack(tokenizer, rows, args.out / f"{key}.npz", append_eos=train)
        if split == "test":
            rows = [(prompt(form, ""), body, flag) for (_, body, form), flag in zip(poems, known)]
            stats["no_title"] = pack(tokenizer, rows, args.out / "no_title.npz")
        del rows
    (args.out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

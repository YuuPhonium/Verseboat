"""Build a disjoint, character-level pretraining set from two pinned checkouts."""

import argparse
import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np

from .data import BODY, MAX_BODY, PAD, REVISION, START, UNK, fetch, han, records

CLASSICS = "09a6873e46760f20027e20bf48814f5c5cc05d66"
ORIGIN = "https://github.com/gujilab/chinese-classical-corpus.git"
EXTRA = ["宋词", "元曲", "楚辞", "五代诗词", "纳兰性德", "曹操诗集"]
WINDOW = START + MAX_BODY
MATCH = 10


def checkout(poetry, classics):
    fetch(poetry)
    subprocess.run(["git", "-C", poetry, "sparse-checkout", "add", *EXTRA], check=True)
    if not classics.exists():
        subprocess.run(
            ["git", "clone", "--filter=blob:none", "--no-checkout", ORIGIN, classics], check=True
        )
        subprocess.run(
            [
                "git",
                "-C",
                classics,
                "sparse-checkout",
                "set",
                "--no-cone",
                "/LICENSE",
                "/output/corpus.jsonl",
            ],
            check=True,
        )
        subprocess.run(["git", "-C", classics, "checkout", "--detach", CLASSICS], check=True)


def sources(poetry, classics):
    for _, text in records(poetry):
        yield "tang_song", text
    for group, pattern, field in [
        ("song_ci", "宋词/ci.song.*.json", "paragraphs"),
        ("yuan_qu", "元曲/yuanqu.json", "paragraphs"),
        ("other_verse", "楚辞/chuci.json", "content"),
        ("other_verse", "曹操诗集/caocao.json", "paragraphs"),
        ("other_verse", "五代诗词/huajianji/*-juan.json", "paragraphs"),
        ("other_verse", "五代诗词/nantang/poetrys.json", "paragraphs"),
        ("other_verse", "纳兰性德/纳兰性德诗集.json", "para"),
    ]:
        paths = sorted(poetry.glob(pattern))
        if not paths:
            raise FileNotFoundError(f"Missing {pattern}, try --fetch")
        for path in paths:
            for obj in json.loads(path.read_text(encoding="utf-8")):
                yield group, "".join(obj[field])
    with (classics / "output/corpus.jsonl").open(encoding="utf-8") as f:
        for line in f:
            doc = json.loads(line)
            if doc["category"] in ("经", "史"):
                yield doc["source"], doc["content"]


def grams(s):
    for i in range(len(s) - MATCH + 1):
        yield s[i : i + MATCH]


def protect(verse):
    # Compare the actual training IDs, so a pair of different rare characters
    # mapping to UNK can't hide a match. One Python code point per token.
    poems, held_out = set(), set()
    for split in ("train", "valid", "test"):
        rows = np.load(verse / f"{split}.npy", allow_pickle=False)
        for body in rows[:, START + 1 :].tolist():
            s = "".join(chr(i) for i in body if i != PAD)
            poems.add(s)
            if split != "train":
                held_out.update(grams(s))
    return poems, held_out


def windows(doc):
    """Each row starts with a boundary or the previous character, never another work."""
    for start in range(0, len(doc), WINDOW):
        part = doc[start : start + WINDOW]
        if len(part) < 10 or len(set(part)) < 5 or part.count(chr(UNK)) * 10 > len(part):
            continue
        context = doc[start - 1] if start else chr(BODY)
        yield start, context, part


def build(inputs, verse, out, convert, *, on_row=None):
    tokens = json.loads((verse / "vocab.json").read_text(encoding="utf-8"))
    if len(tokens) > 32768:
        raise ValueError("Expected a small character vocabulary")
    ids = {c: chr(i) for i, c in enumerate(tokens)}
    poems, protected = protect(verse)
    seen, kept, counts = set(), Counter(), Counter()
    parts = {"train": [], "valid": []}
    unknown = chr(UNK)
    for group, text in inputs:
        counts["documents"] += 1
        raw = han(convert(han(text)))
        doc = "".join(ids.get(c, unknown) for c in raw)
        if doc in poems:
            counts["in_verse"] += 1
            continue
        if any(g in protected for g in grams(doc)):
            counts["held_out_overlap"] += 1
            continue
        digest = hashlib.sha256(doc.encode("utf-16le")).digest()
        split = "valid" if int.from_bytes(digest[:4], "big") % 100 == 0 else "train"
        for start, context, part in windows(doc):
            if part in seen:
                counts["duplicate_windows"] += 1
                continue
            seen.add(part)
            kept[group] += len(part)
            if on_row is not None:
                on_row(
                    split, raw[start - 1 : start] if start else "", raw[start : start + len(part)]
                )
            row = (context + part).ljust(WINDOW + 1, chr(PAD))
            parts[split].append(row.encode("utf-16le"))
    report = {
        "filters": dict(counts),
        "chars_by_source": dict(kept),
        "match_length": MATCH,
        "protected_ngrams": len(protected),
    }
    out.mkdir(parents=True, exist_ok=True)
    for split, rows in parts.items():
        if not rows:
            raise ValueError(f"No {split} rows")
        data = np.frombuffer(b"".join(rows), dtype="<i2").reshape(-1, WINDOW + 1)
        np.save(out / f"{split}.npy", data)
        report[split] = {
            "rows": len(rows),
            "chars": int(np.count_nonzero(data[:, 1:])),
            "unk": int((data[:, 1:] == UNK).sum()),
            "sha256": hashlib.sha256(data.tobytes()).hexdigest(),
        }
    (out / "vocab.json").write_bytes((verse / "vocab.json").read_bytes())
    return report


def main():
    from opencc import OpenCC

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--poetry", type=Path, default=Path("data/chinese-poetry"))
    p.add_argument("--classics", type=Path, default=Path("data/chinese-classical-corpus"))
    p.add_argument("--verse", type=Path, default=Path("data/verse"))
    p.add_argument("--out", type=Path, default=Path("data/classics"))
    p.add_argument("--fetch", action="store_true")
    args = p.parse_args()
    if args.fetch:
        checkout(args.poetry, args.classics)
    for source, expected in [(args.poetry, REVISION), (args.classics, CLASSICS)]:
        revision = subprocess.check_output(["git", "-C", source, "rev-parse", "HEAD"], text=True)
        if revision.strip() != expected:
            raise ValueError(f"Expected {expected} in {source}")
    report = build(sources(args.poetry, args.classics), args.verse, args.out, OpenCC("t2s").convert)
    report.update(poetry_revision=REVISION, classics_revision=CLASSICS)
    result = json.dumps(report, ensure_ascii=False, indent=2)
    (args.out / "stats.json").write_text(result, encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()

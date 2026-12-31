"""Fixed-width conditioning, right-padded targets. Only the targets contribute loss."""

import argparse
import hashlib
import json
import re
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np

REVISION = "b8594f81a89752241442f2ce267d6f66f96704ee"
URL = "https://github.com/chinese-poetry/chinese-poetry.git"
FORMS = ((5, 4), (7, 4), (5, 8), (7, 8))
SPECIAL = ["<pad>", "<unk>", "<blank>", "<keywords>", "<poem>"] + [f"<{w}x{n}>" for w, n in FORMS]
PAD, UNK, BLANK, KEY, BODY = range(5)
FORM = 5
TITLE_LEN, KEY_LEN = 12, 8
KEY_AT = TITLE_LEN + 2
START = KEY_AT + KEY_LEN
MAX_BODY = 56
HAN = re.compile(r"[\u4e00-\u9fff]")


def han(s):
    return "".join(HAN.findall(s))


def fetch(path):
    """Sparse checkout avoids shipping or downloading unrelated collections."""
    if not path.exists():
        subprocess.run(
            ["git", "clone", "--filter=blob:none", "--no-checkout", URL, str(path)], check=True
        )
        subprocess.run(["git", "-C", str(path), "sparse-checkout", "set", "全唐诗"], check=True)
        subprocess.run(["git", "-C", str(path), "checkout", "--detach", REVISION], check=True)
    sha = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    if sha != REVISION:
        raise ValueError(f"Expected {REVISION}, got {sha}. Use a fresh directory.")


def split_for(title, body):
    # Short titles and serial variants should stay together. Group by the actual
    # conditioning span rather than the original heading (which may be longer).
    group = title[:TITLE_LEN] or body
    number = int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) % 100
    return "test" if number < 2 else ("valid" if number < 4 else "train")


def parse(title, text, convert):
    lines = [s for s in re.split(r"[，。！？；、：|,;!?。\n]", text.strip()) if s]
    if not lines or (len(lines[0]), len(lines)) not in FORMS:
        return None
    w, n = len(lines[0]), len(lines)
    if not all(len(line) == w for line in lines):
        return None
    raw = "".join(lines)
    if len(han(raw)) != w * n:
        return None
    body = convert(raw)
    if len(han(body)) != w * n or len(body) != w * n or len(set(body)) < w * n // 3:
        return None
    if len({body[j : j + w] for j in range(0, w * n, w)}) < n:
        return None
    title = han(convert(title))[:TITLE_LEN]
    return title, body, FORMS.index((w, n))


def records(source):
    if source.is_file():
        with source.open(encoding="utf-8-sig") as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    yield item.get("title", ""), item.get("content") or item.get("poetry", "")
        return
    files = sorted(
        p
        for p in (source / "全唐诗").glob("poet.*.json")
        if re.fullmatch(r"poet\.(song|tang)\.\d+\.json", p.name)
    )
    if not files:
        raise ValueError("Expected a chinese-poetry checkout or a JSONL file")
    for path in files:
        for item in json.loads(path.read_text(encoding="utf-8")):
            yield item["title"], "".join(item["paragraphs"])


def prefix(form, title, words, ids):
    row = np.full(START + 1, BLANK, dtype=np.int32)
    row[0], row[KEY_AT - 1], row[START] = FORM + form, KEY, BODY
    for at, text in [(1, title[:TITLE_LEN]), (KEY_AT, words[:KEY_LEN])]:
        row[at : at + len(text)] = [ids.get(c, UNK) for c in text]
    return row


def encode(rows, ids):
    out = np.zeros((len(rows), START + 1 + MAX_BODY), dtype=np.int32)
    for i, (title, body, form) in enumerate(rows):
        out[i, : START + 1] = prefix(form, title, "", ids)
        out[i, START + 1 : START + 1 + len(body)] = [ids.get(c, UNK) for c in body]
    return out


def prepare(source, dest, limit=6144):
    from opencc import OpenCC

    if limit <= len(SPECIAL):
        raise ValueError("Increase --vocab-size")
    converter = OpenCC("t2s").convert
    parts = {s: [] for s in ("train", "valid", "test")}
    seen, vocab, forms = set(), Counter(), Counter()
    count = 0
    for title, text in records(source):
        count += 1
        row = parse(title, text, converter)
        if row is None or row[1] in seen:
            continue
        title, body, form = row
        seen.add(body)
        split = split_for(title, body)
        parts[split].append(row)
        forms[SPECIAL[FORM + form]] += 1
        if split == "train":
            vocab.update(body + title)
    if not all(parts.values()):
        raise ValueError("Each partition needs at least one poem. Use more distinct titles.")
    tokens = (
        SPECIAL
        + [c for c, _ in sorted(vocab.items(), key=lambda t: (-t[1], t[0]))][: limit - len(SPECIAL)]
    )
    ids = {t: i for i, t in enumerate(tokens)}
    dest.mkdir(parents=True, exist_ok=True)
    counts = {"raw": count, "unique": len(seen), "forms": dict(forms), "vocab": len(tokens)}
    for name, rows in parts.items():
        data = encode(rows, ids)
        np.save(dest / f"{name}.npy", data.astype(np.int16 if len(tokens) <= 32768 else np.int32))
        targets = data[:, START + 1 :]
        counts[name] = {
            "poems": len(rows),
            "chars": int((targets != PAD).sum()),
            "unk": int((targets == UNK).sum()),
            "sha256": hashlib.sha256(data.astype("<i4").tobytes()).hexdigest(),
        }
    for filename, content in (("vocab", tokens), ("stats", counts)):
        (dest / f"{filename}.json").write_text(
            json.dumps(content, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    print(json.dumps(counts, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description="Prepare a grouped Tang/Song split")
    parser.add_argument("--source", type=Path, default=Path("data/chinese-poetry"))
    parser.add_argument("--out", type=Path, default=Path("data/verse"))
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--vocab-size", type=int, default=6144)
    args = parser.parse_args()
    if args.fetch:
        fetch(args.source)
    prepare(args.source, args.out, args.vocab_size)


if __name__ == "__main__":
    main()

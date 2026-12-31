"""Package only the reproducible, public poem arrays and their provenance."""

import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/verse"
reference = json.loads((ROOT / "benchmarks/v1/data.json").read_text())
if json.loads((DATA / "stats.json").read_text()) != reference:
    raise ValueError("This dataset does not match v1")
for name in ("train", "valid", "test"):
    x = np.load(DATA / f"{name}.npy", allow_pickle=False)
    digest = hashlib.sha256(x.astype("<i4").tobytes()).hexdigest()
    if reference[name]["sha256"] != digest:
        raise ValueError("Unexpected split " + name)
out = ROOT / "dist/verseboat-data-v1.zip"
out.parent.mkdir(exist_ok=True)
with zipfile.ZipFile(out, "w") as z:
    for name in (
        "train.npy",
        "valid.npy",
        "test.npy",
        "vocab.json",
        "stats.json",
        "LICENSE.txt",
        "SOURCE.md",
    ):
        src = DATA / name
        if name == "LICENSE.txt":
            src = ROOT / "docs/chinese-poetry-LICENSE.txt"
        if name == "SOURCE.md":
            src = ROOT / "docs/data.md"
        z.writestr(
            zipfile.ZipInfo("data/verse/" + name),
            src.read_bytes(),
            compress_type=zipfile.ZIP_DEFLATED,
            compresslevel=6,
        )
print(out.name, hashlib.sha256(out.read_bytes()).hexdigest())

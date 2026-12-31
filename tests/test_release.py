"""Check published evidence without fetching model weights or training data."""

import json
from pathlib import Path

from verseboat.sizes import SIZES, model_path

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmarks/v1"


def read(filename):
    return json.loads(filename.read_text(encoding="utf8"))


def test_split_manifest():
    data = read(BENCH / "data.json")
    assert data["unique"] == sum(data["forms"].values())
    assert data["unique"] == sum(data[split]["poems"] for split in ("train", "valid", "test"))
    cpu = read(BENCH / "cpu.json")
    gpu = read(BENCH / "metrics.json")
    for label in ("test", "no_title"):
        assert cpu[label]["chars"] == gpu[label]["chars"] == data["test"]["chars"]
        assert abs(cpu[label]["ppl"] - gpu[label]["ppl"]) < 0.01


def test_published_comparison_uses_common_inputs():
    manifest = {
        fn: sha
        for sha, fn in (
            line.split() for line in (ROOT / "verseboat/weights.sha256").read_text().splitlines()
        )
    }
    assert set(manifest) == {model_path(k).name for k in SIZES}
    rows = read(BENCH / "scales.json")
    assert [row["size"] for row in rows] == list(SIZES)
    reference = None
    for row in rows:
        name = row["size"]
        cfg = SIZES[name]
        folder = BENCH if name == "base" else BENCH / "scales" / name
        config = read(folder / "config.json")
        assert config["parameters"] == cfg.parameters == row["parameters"]
        assert config["world_size"] == 2
        assert config["batch"] == 512 and config["seed"] == 42
        assert config["config"]["heads"] == cfg.heads
        assert config["config"]["dim"] == cfg.dim
        assert config["config"]["layers"] == cfg.layers
        assert config["lr"] == cfg.lr
        trace = [json.loads(line) for line in (folder / "history.jsonl").read_text().splitlines()]
        assert len(trace) == row["epochs"] <= 20
        winner = min(trace, key=lambda r: r["valid_nll"])
        metrics = read(folder / "metrics.json")
        assert metrics["best_epoch"] == winner["epoch"] == row["best"]
        assert metrics["test"]["chars"] == 172940
        assert metrics["test"]["ppl"] == row["test_ppl"]
        result = read(BENCH / "comparison" / f"{name}.json")
        assert manifest[model_path(name).name] == result["sha256"]
        prompts = [e["request"] for e in result["examples"]]
        if reference is None:
            reference = prompts
        assert len(prompts) == 8 and prompts == reference
        for ex in result["examples"]:
            q, lines = ex["request"], ex["poem"]["lines"]
            assert len(lines) == q["lines"]
            assert all(len(line) == q["width"] + 1 for line in lines)
            if q["acrostic"]:
                assert "".join(line[0] for line in lines) == q["acrostic"]
            if q["weave"]:
                terms = q["keywords"].split()
                assert all(lines[i][2:4] == term for i, term in enumerate(terms))

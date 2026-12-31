"""Offline integrity checks for the transfer experiment."""

import json
import math
from pathlib import Path

import pytest

from verseboat.qwen_data import REVISION
from verseboat.sizes import SIZES, model_path

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmarks/transfer"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_alignment():
    spans = read(BENCH / "classics.json")
    tokens = read(BENCH / "qwen-data.json")
    poems = read(ROOT / "benchmarks/v1/data.json")
    assert tokens["revision"] == REVISION
    assert sum(spans["chars_by_source"].values()) == sum(
        spans[s]["chars"] for s in ("train", "valid")
    )
    for split in ("train", "valid"):
        for field in ("rows", "chars"):
            assert tokens["pre_" + split][field] == spans[split][field]
    for split in ("train", "valid", "test"):
        assert tokens["verse_" + split]["rows"] == poems[split]["poems"]
        assert tokens["verse_" + split]["chars"] == poems[split]["chars"]
    assert tokens["verse_test"]["known_rows"] == 4246
    assert tokens["verse_test"]["targets"] == tokens["no_title"]["targets"]


def test_all_transfers():
    rows = read(BENCH / "scales.json")
    assert [r["size"] for r in rows] == list(SIZES)
    manifest = {
        f: d
        for d, f in (
            l.split() for l in (ROOT / "verseboat/transfer.sha256").read_text().splitlines()
        )
    }
    assert len(manifest) == 6
    for row in rows:
        size = row["size"]
        report = read(BENCH / "comparison" / (size + ".json"))
        assert row["parameters"] == SIZES[size].parameters == report["params"]
        assert (
            row["finetune"]["sha256"]
            == manifest[model_path(size, transfer=True).name]
            == report["sha256"]
        )
        for name in ("pretrain", "finetune"):
            stage = row[name]
            assert stage["curve"][stage["best"] - 1] == min(stage["curve"]) == stage["val_ppl"]
            assert stage["targets"] > 0
            config = read(BENCH / size / name / "config.json")
            assert config["world_size"] == 2 and config["stage"] == name
        assert row["paired"]["known_rows"] == 4246
        assert row["change"] == pytest.approx(row["paired"]["vs"]["v1"]["change_pct"], abs=0.01)
        if size in ("base", "large"):
            assert row["scratch"]["lr"] == row["finetune"]["lr"]
        assert all(math.isfinite(v) and v > 0 for v in row["paired"]["known_bpc"].values())


def test_qwen_metrics():
    result = read(BENCH / "qwen/metrics.json")
    assert result["parameters"] == 752393024
    assert result["reloaded_for_generation"] is True
    assert result["revision"] == REVISION
    for name in ("original", "pretrain", "finetune"):
        test = result[name]["test"]
        assert test["all"]["chars"] == 172940
        assert test["known"]["rows"] == 4246
        assert test["all"]["tokens"] == 160326
        for metric in test.values():
            assert metric["bits_per_char"] == pytest.approx(metric["nll_per_char"] / math.log(2))

"""Small synthetic checks. No network or official weights required."""

import hashlib
import io
import math

import numpy as np
import pytest
import torch

from verseboat import __main__ as cli
from verseboat.classics import MATCH, WINDOW, grams, windows
from verseboat.data import BODY, UNK
from verseboat.model import Config, export_model
from verseboat.paired import intervals
from verseboat.qwen_train import Packed
from verseboat.sizes import available, model_path
from verseboat.train import evaluate, initialize


def test_window_boundaries_and_filtering():
    first = "山光水色雨朦胧江上月重来"
    doc = (first * 8)[: WINDOW + 12]
    a, b = list(windows(doc))
    assert a == (0, chr(BODY), doc[:WINDOW])
    assert b == (WINDOW, doc[WINDOW - 1], doc[WINDOW:])
    assert not list(windows("白" * 15))
    assert not list(windows(chr(UNK) * 3 + first))
    # The guard operates before splitting, so a quote crossing the window is still caught.
    quote = "京城故人今何在不见君"
    assert len(quote) == MATCH
    assert quote in set(grams(doc[: WINDOW - 4] + quote + doc))


def test_plain_lm_is_causal_and_reuses_weights(tmp_path):
    torch.manual_seed(42)
    cfg = Config(32, dim=16, layers=1, heads=2)
    vocab = list(map(str, range(cfg.vocab_size)))
    enc = initialize(cfg, vocab, "cpu", plain=True).eval()
    assert not enc.row.weight.requires_grad and not enc.col.weight.requires_grad
    x = torch.randint(1, 32, (3, 12))
    # No assumption that token zero must be a poetry form.
    x[:, 0] = BODY
    y = x.clone()
    y[:, 7:] = 1
    assert torch.equal(enc(x, plain=True)[:, :7], enc(y, plain=True)[:, :7])
    report = evaluate(enc, x, plain=True)
    assert report["chars"] == 33 and math.isfinite(report["ppl"])
    enc.train()
    enc(x, plain=True).sum().backward()
    assert all(p.grad is not None for p in enc.parameters() if p.requires_grad)
    path = tmp_path / "init.npz"
    export_model(enc, vocab, path)
    restored = initialize(cfg, vocab, "cpu", init=path)
    assert restored.row.weight.requires_grad
    torch.testing.assert_close(restored.embed.weight, enc.embed.weight.half().float())
    with pytest.raises(ValueError):
        initialize(cfg, list(reversed(vocab)), "cpu", init=path)
    with pytest.raises(ValueError):
        initialize(Config(32, dim=16, layers=1, heads=4), vocab, "cpu", init=path)


def test_paired_statistic():
    groups = np.array([0, 1, 1, 2])
    lengths = np.array([10, 20, 12, 30])
    left = np.full(4, 120)
    right = left - lengths * math.log(2)
    result = intervals(groups, lengths, left, right, count=120)
    assert result["change_pct"] == pytest.approx(-50)
    assert result["ci95_pct"] == pytest.approx([-50, -50])


def test_variant_isolation(tmp_path, monkeypatch):
    body = b"mock only"
    path = tmp_path / model_path("large", transfer=True).name
    assert path.name == "verseboat-large-ft.npz"
    (tmp_path / "transfer.sha256").write_text(hashlib.sha256(body).hexdigest() + "  " + path.name)
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    requests = []

    def open_weight(url, **_):
        requests.append(url)
        return io.BytesIO(body)

    monkeypatch.setattr(cli.urllib.request, "urlopen", open_weight)
    cli.download(path, "large", transfer=True)
    assert requests == [cli.TRANSFER_RELEASE + path.name]
    assert available(tmp_path, transfer=True) == {"large": path}
    assert not available(tmp_path)


def test_packed_sequence_masks(tmp_path):
    file = tmp_path / "sequences.npz"
    np.savez(
        file, tokens=np.arange(10), length=[4, 6], start=[2, 3], chars=[1, 2], known=[False, True]
    )
    packed = Packed(file, "cpu")
    assert packed.targets.tolist() == [2, 3]
    x, info = packed.take(np.array([1, 0]))
    assert info.tolist() == [[3, 6, 2, 1], [2, 4, 1, 0]]
    assert x[0].tolist() == list(range(4, 10))
    assert x[1, :4].tolist() == list(range(4))
    assert set(packed.batches(2, 42)[0]) == {0, 1}

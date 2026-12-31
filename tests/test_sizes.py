from pathlib import Path

import pytest
import torch

from verseboat.model import Config, VerseModel
from verseboat.sizes import SIZES, available, model_path


@pytest.mark.parametrize("name", SIZES)
def test_preset_matches_architecture(name):
    spec = SIZES[name]
    with torch.device("meta"):
        model = VerseModel(Config(6144, spec.dim, spec.heads, spec.layers))
    assert spec.parameters == sum(p.numel() for p in model.parameters())
    assert spec.dim // spec.heads == 64


def test_known_filenames_only(tmp_path):
    assert model_path("base") == Path("models/verseboat-v1.npz")
    assert len({model_path(k) for k in SIZES}) == len(SIZES)
    for name in ("tiny", "max"):
        (tmp_path / model_path(name).name).touch()
    (tmp_path / "user-data.npz").touch()
    assert list(available(tmp_path)) == ["tiny", "max"]
    with pytest.raises(ValueError):
        model_path("../not-a-model")

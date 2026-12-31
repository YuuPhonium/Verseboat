import pytest
import torch

from verseboat.data import FORMS, SPECIAL, START, prefix
from verseboat.generate import Request, compose, rhyme_ids
from verseboat.model import Config, VerseModel, export_model, load_model
from verseboat.server import parse_request


@pytest.fixture()
def tiny():
    torch.manual_seed(10)
    torch.set_num_threads(1)
    words = SPECIAL + list(
        dict.fromkeys("春江花月夜山风雨云树千里星明舟霞人处黄河海归来碧青天柳诗明光飞香鸟白岭")
    )
    return VerseModel(Config(len(words), 32, 4, 2, 0.0)).eval(), words


def test_no_future_leakage(tiny):
    model, tokens = tiny
    x = torch.randint(len(SPECIAL), len(tokens), (3, START + 14))
    x[:, 0] = 6
    y = x.clone()
    y[:, START + 5 :] = 0
    with torch.inference_mode():
        torch.testing.assert_close(model(x)[:, :5], model(y)[:, :5])
    assert model(x).shape == (3, 14, len(tokens))


@torch.inference_mode()
def test_cached_matches_full_and_rejects_stale_offset(tiny):
    model, tokens = tiny
    x = torch.tensor(prefix(1, "", "", {})).long()[None, :].repeat(3, 1)
    cache = {}
    for _ in range(12):
        torch.testing.assert_close(
            model(x, last=True), model(x, last=True, cache=cache), rtol=1e-4, atol=1e-5
        )
        x = torch.cat((x, torch.randint(9, len(tokens), (3, 1))), dim=1)
    with pytest.raises(ValueError):
        model(x[:, :-1], last=True, cache=cache)


def test_export_round_trip(tiny, tmp_path):
    model, tokens = tiny
    export_model(model, tokens, tmp_path / "v.npz")
    other, words = load_model(tmp_path / "v.npz")
    assert words == tokens
    for a, b in zip(model.parameters(), other.parameters()):
        assert torch.equal(a.half().float(), b)


@pytest.mark.parametrize("width,n", FORMS)
def test_forms_acrostic_and_rhyme(tiny, width, n):
    model, tokens = tiny
    heads = "春江花月夜雨青山"[:n]
    req = Request("夜", "明月 归舟", width, n, heads, candidates=3, weave=True)
    result = compose(model, tokens, req)
    assert compose(model, tokens, req) == result
    assert [s[0] for s in result["lines"]] == list(heads)
    assert all(
        len(s) == width + 1 and s[-1] == "，。"[i % 2] for i, s in enumerate(result["lines"])
    )
    assert [s[2:4] for s in result["lines"][:2]] == ["明月", "归舟"]
    assert all(s[:2] != s[2:4] for s in result["lines"][:2])
    rhyme = rhyme_ids(tuple(tokens))
    assert len({int(rhyme[tokens.index(c)]) for c in result["rhyme_chars"]}) == 1


def test_invalid_inputs(tiny):
    model, tokens = tiny
    for opts in (
        {"width": 6},
        {"lines": 3},
        {"acrostic": "花"},
        {"keywords": "云", "weave": True},
        {"temperature": float("nan")},
        {"title": "雪"},
        {"top_p": 0},
        {"candidates": 0},
    ):
        with pytest.raises(ValueError):
            compose(model, tokens, Request(**opts))
    for obj in ([], {"model": "/private"}, {"seed": True}, {"title": 3}, {"lines": "4"}):
        with pytest.raises(ValueError):
            parse_request(obj)

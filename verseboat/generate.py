"""Batched, constrained sampling. No input or output leaves the process."""

import re
from dataclasses import dataclass
from functools import lru_cache

import torch

from .data import FORMS, KEY_LEN, SPECIAL, TITLE_LEN, han, prefix


@lru_cache(maxsize=2)
def rhyme_ids(tokens):
    """Approximate modern Mandarin finals, using the default reading for each character."""
    from pypinyin import Style, lazy_pinyin

    groups = (
        "a ia ua",
        "o e uo",
        "ie ve üe",
        "ai uai",
        "ei ui uei",
        "ao iao",
        "ou iu iou",
        "an ian uan van üan",
        "en in un uen vn ün",
        "ang iang uang",
        "eng ing ong iong ueng",
        "i",
        "u",
        "v ü",
        "er",
    )
    lookup = {f: n + 1 for n, members in enumerate(groups) for f in members.split()}
    return torch.tensor(
        [
            0
            if i < len(SPECIAL)
            else lookup.get(lazy_pinyin(c, style=Style.FINALS, strict=True)[0], 0)
            for i, c in enumerate(tokens)
        ]
    )


@dataclass(frozen=True)
class Request:
    title: str = ""
    keywords: str = ""
    width: int = 7
    lines: int = 4
    acrostic: str = ""
    temperature: float = 0.82
    top_p: float = 0.92
    top_k: int = 80
    seed: int = 42
    candidates: int = 12
    rhyme: bool = True
    weave: bool = False

    def check(self):
        if (self.width, self.lines) not in FORMS:
            raise ValueError("请选择五言或七言，四句或八句。")
        if not 0.1 <= self.temperature <= 2 or not 0 < self.top_p <= 1:
            raise ValueError("温度应在 0.1 到 2 之间，top_p 应大于 0 且不超过 1。")
        if not 1 <= self.candidates <= 64 or not 1 <= self.top_k <= 512:
            raise ValueError("候选诗数量应在 1 到 64 之间，top_k 应在 1 到 512 之间。")
        if self.acrostic and (
            len(self.acrostic) != self.lines or han(self.acrostic) != self.acrostic
        ):
            raise ValueError(f"藏头请恰好填写 {self.lines} 个汉字。")
        if len(han(self.title)) > TITLE_LEN or len(han(self.keywords)) > KEY_LEN:
            raise ValueError("标题最多 12 个汉字，关键词共计最多 8 个汉字。")
        if any(s and not han(s) for s in (self.title, self.keywords)):
            raise ValueError("请用中文输入标题和关键词。")
        if self.weave:
            words = self.keywords.replace("，", " ").replace(",", " ").split()
            if not 1 <= len(words) <= 4 or any(len(w) != 2 or han(w) != w for w in words):
                raise ValueError("嵌词请填写 1 到 4 个双字词，用空格分隔。")
        if not 0 <= self.seed < 2**32:
            raise ValueError("种子需在 0 到 4294967295 之间。")


def sample(scores, req, rng):
    top, indices = (scores / req.temperature).topk(min(req.top_k, scores.shape[-1]), dim=1)
    prob = top.softmax(-1)
    prob.masked_fill_(prob.cumsum(1) - prob >= req.top_p, 0)
    return indices.gather(1, torch.multinomial(prob, 1, generator=rng)).flatten()


def punctuate(text, width):
    return [
        text[i : i + width] + ("，" if (i // width) % 2 == 0 else "。")
        for i in range(0, len(text), width)
    ]


@torch.inference_mode()
def compose(model, tokens, req):
    req.check()
    model.eval()
    ids = {v: k for k, v in enumerate(tokens)}
    width, count = req.width, req.lines
    title, keywords = han(req.title), han(req.keywords)
    missing = sorted(set(title + keywords + req.acrostic) - ids.keys())
    if missing:
        raise ValueError("以下字不在词表中，请改用常见简体字：" + "、".join(missing))
    form = FORMS.index((width, count))
    n = req.candidates
    prompt = torch.from_numpy(prefix(form, title, keywords, ids)).long()
    context = prompt.repeat(n, 1).to(next(model.parameters()).device)
    classes = rhyme_ids(tuple(tokens)) if req.rhyme else None
    generator = torch.Generator().manual_seed(req.seed)
    rows = torch.arange(n)
    history = torch.empty((n, width * count), dtype=torch.long)
    scores = torch.zeros(n)
    used = torch.zeros((n, len(tokens)))
    forced = {line * width: ids[c] for line, c in enumerate(req.acrostic)}
    if req.weave:
        for line, word in enumerate(re.split(r"[,，\s]+", req.keywords.strip(" ,，"))):
            for j, c in enumerate(word):
                forced[line * width + 2 + j] = ids[c]
    cache = {}
    for pos in range(width * count):
        raw = model(context, last=True, cache=cache)[:, 0].float().cpu()
        logits = raw - 1.15 * used
        logits[:, : len(SPECIAL)] = -torch.inf
        line, col = divmod(pos, width)
        if pos in forced:
            choice = torch.full((n,), forced[pos])
        else:
            # A prompted phrase often appears at the start of its line.
            # Reserve it for columns three and four when the user pins it.
            if col == 1 and pos + 1 in forced and pos + 2 in forced:
                repeated = history[:, pos - 1] == forced[pos + 1]
                logits[repeated, forced[pos + 2]] = -torch.inf
            if col and pos > 1:
                prev = history[:, :pos]
                r, loc = torch.where(prev[:, :-1] == prev[:, -1:])
                logits[r, prev[r, loc + 1]] -= 10.0
            if col == width - 1 and line % 2 and classes is not None:
                if line == 1:
                    logits[:, classes == 0] = -torch.inf
                else:
                    target = classes[history[:, width * 2 - 1]]
                    logits.masked_fill_(classes[None, :] != target[:, None], -torch.inf)
                    ends = history[:, 2 * width - 1 : pos : 2 * width]
                    logits.scatter_add_(1, ends, torch.full_like(ends, -12, dtype=logits.dtype))
                if not torch.isfinite(logits).any(dim=-1).all():
                    raise ValueError("当前词表不支持该韵脚，请关闭押韵后再试。")
            choice = sample(logits, req, generator)
            scores += raw.log_softmax(-1)[rows, choice]
        history[:, pos] = choice
        used[rows, choice] += 1
        if pos + 1 < width * count:
            context = torch.cat((context, choice[:, None].to(context.device)), dim=1)
    suggestions = []
    terms = [han(x) for x in re.split(r"[,，\s]+", req.keywords) if han(x)]
    for seq, logp in zip(history.tolist(), scores.tolist()):
        body = "".join(tokens[i] for i in seq)
        hits = [term for term in terms if term in body]
        bigrams = [body[i : i + 2] for i in range(len(body) - 1) if (i + 1) % width]
        score = (
            logp
            + 3 * len(hits)
            - 4 * (len(bigrams) - len(set(bigrams)))
            - 0.65 * (len(body) - len(set(body)))
        )
        suggestions.append((score, body, hits))
    _, body, hits = max(suggestions, key=lambda s: s[0])
    return {
        "title": title or "无题",
        "lines": punctuate(body, width),
        "hits": hits,
        "rhyme_chars": body[2 * width - 1 :: 2 * width],
        "seed": req.seed,
    }

"""Small decoder-only language model with explicit verse coordinates."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import FORM, FORMS, MAX_BODY, START


@dataclass(frozen=True)
class Config:
    vocab_size: int
    dim: int = 384
    heads: int = 6
    layers: int = 6
    dropout: float = 0.12

    def __post_init__(self):
        if min(self.dim, self.heads, self.layers) < 1 or self.dim % self.heads:
            raise ValueError("Positive layer count and head count dividing dim required")


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg.dim
        self.heads = cfg.heads
        hidden = (8 * d // 3 + 63) // 64 * 64
        self.attn_norm = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.ff_norm = nn.LayerNorm(d)
        self.up = nn.Linear(d, hidden * 2, bias=False)
        self.down = nn.Linear(hidden, d, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, cache=None):
        b, t, d = x.shape
        q, k, v = self.qkv(self.attn_norm(x)).reshape(b, t, 3, self.heads, -1).unbind(2)
        if cache is not None:
            if self in cache:
                prev_k, prev_v = cache[self]
                k = torch.cat((prev_k, k), dim=1)
                v = torch.cat((prev_v, v), dim=1)
            cache[self] = (k, v)
        # All padding is to the right, so no real token can attend to it.
        # With a single new query every key is in the past or present. A
        # rectangular causal mask would incorrectly keep only the first key.
        y = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=t > 1
        )
        x = x + self.drop(self.proj(y.transpose(1, 2).reshape(b, t, d)))
        gate, value = self.up(self.ff_norm(x)).chunk(2, dim=-1)
        return x + self.drop(self.down(F.silu(gate) * value))


class VerseModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        d = cfg.dim
        self.embed = nn.Embedding(cfg.vocab_size, d)
        self.positions = nn.Embedding(START + MAX_BODY, d)
        self.row = nn.Embedding(9, d)
        self.col = nn.Embedding(8, d)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.Sequential(*(Block(cfg) for _ in range(cfg.layers)))
        self.norm = nn.LayerNorm(d)
        for mod in self.modules():
            if isinstance(mod, (nn.Linear, nn.Embedding)):
                nn.init.normal_(mod.weight, std=0.02)
        for block in self.blocks:
            for layer in (block.down, block.proj):
                nn.init.normal_(layer.weight, std=0.02 / (2 * cfg.layers) ** 0.5)
        # The slot at <poem> predicts row 1, column 1. Prefix slots use coordinate 0.
        coords = [
            [(0, 0)] * START + [((i // w % 8) + 1, i % w + 1) for i in range(MAX_BODY)]
            for w, _ in FORMS
        ]
        self.register_buffer("coords", torch.tensor(coords, dtype=torch.long), persistent=False)

    def forward(self, tokens, *, last=False, cache=None, plain=False):
        n = tokens.size(1)
        if plain:
            if cache is not None or last or not 0 < n <= START + MAX_BODY:
                raise ValueError("Plain LM expects a full uncached text window")
            x = self.drop(self.embed(tokens) + self.positions.weight[:n])
            return F.linear(self.norm(self.blocks(x)), self.embed.weight)
        if not START < n <= START + MAX_BODY:
            raise ValueError("Expected a complete prefix followed by at most 55 characters")
        if cache is not None and (self.training or not last or torch.is_grad_enabled()):
            raise ValueError("The KV cache is only for inference with last=True")
        offset = 0
        if cache:
            offset = cache[self.blocks[0]][0].size(1)
            if offset + 1 != n:
                raise ValueError("Extend the cached context one character at a time")
        points = self.coords[tokens[:, 0] - FORM, offset:n]
        x = self.embed(tokens[:, offset:]) + self.positions.weight[offset:n]
        x = x + self.row(points[..., 0]) + self.col(points[..., 1])
        x = self.drop(x)
        for block in self.blocks:
            x = block(x, cache)
        x = x[:, -1:] if last else x[:, START:]
        return F.linear(self.norm(x), self.embed.weight)


def export_model(model, tokens, path):
    """A data-only, pickle-free artifact usable with just NumPy and PyTorch."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    params = {k: v.detach().half().cpu().numpy() for k, v in model.state_dict().items()}
    meta = {"format": 1, "config": asdict(model.cfg), "tokens": tokens}
    temp = path.with_suffix(".part")
    with temp.open("wb") as f:
        np.savez(f, metadata=json.dumps(meta, ensure_ascii=False), **params)
    temp.replace(path)


@torch.no_grad()
def load_model(path, device="cpu"):
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(archive["metadata"].item())
        cfg = Config(**meta["config"])
        if meta["format"] != 1 or len(meta["tokens"]) != cfg.vocab_size:
            raise ValueError("Incompatible model or vocabulary")
        model = VerseModel(cfg).to(device)
        params = model.state_dict()
        if set(archive.files) != set(params) | {"metadata"}:
            raise ValueError("Checkpoint keys do not match the architecture")
        # Loading one array at a time avoids a second full checkpoint in RAM.
        for name, param in params.items():
            value = archive[name]
            if value.shape != tuple(param.shape) or value.dtype != np.float16:
                raise ValueError(f"Incompatible tensor: {name}")
            param.copy_(torch.from_numpy(value))
    return model.eval(), meta["tokens"]

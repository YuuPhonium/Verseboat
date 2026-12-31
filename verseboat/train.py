"""Train on one device or with torchrun. Batches are sharded by poem, not token."""

import argparse
import json
import math
import os
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel

from .data import BLANK, FORM, KEY_AT, KEY_LEN, START, TITLE_LEN
from .model import Config, VerseModel, export_model, load_model
from .sizes import SIZES


def conditions(batch):
    """Random title dropout and 0–4 two-character hints from the first four lines."""
    b, device = len(batch), batch.device
    keep = torch.rand((b, 1), device=device) >= 0.20
    batch[:, 1 : 1 + TITLE_LEN].masked_fill_(~keep, BLANK)
    width = 5 + 2 * ((batch[:, 0] - FORM) % 2)
    span = torch.randint(0, 2, (b, 4), device=device) * 2
    bases = torch.arange(4, device=device)[None, :] * width[:, None] + span
    idx = (bases[:, :, None] + torch.arange(2, device=device)).reshape(b, KEY_LEN)
    chunks = batch.gather(1, START + 1 + idx)
    u = torch.rand((b, 1), device=device)
    count = (u > 0.45).long() + (u > 0.65).long() + (u > 0.83).long() + (u > 0.94).long()
    mask = torch.arange(KEY_LEN, device=device)[None, :] < count * 2
    batch[:, KEY_AT:START] = torch.where(mask, chunks, BLANK)
    return batch


def token_loss(logits, targets):
    return F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=0, reduction="sum")


def reduce_sum(values):
    if dist.is_initialized():
        dist.all_reduce(values)
    return values


def amp(device):
    return torch.autocast(
        device.type,
        dtype=torch.bfloat16,
        enabled=device.type == "cuda" and torch.cuda.is_bf16_supported(),
    )


@torch.no_grad()
def evaluate(model, data, batch_size=128, *, title=True, plain=False):
    model.eval()
    totals = torch.zeros(2, dtype=torch.float64, device=data.device)
    for batch in data.split(batch_size):
        if not len(batch):
            continue
        x = batch[:, :-1]
        if not title and not plain:
            x = x.clone()
            x[:, 1 : 1 + TITLE_LEN] = BLANK
        target = batch[:, 1:] if plain else batch[:, START + 1 :]
        with amp(batch.device):
            loss = token_loss(model(x, plain=plain), target)
        totals[0] += loss
        totals[1] += target.ne(0).sum()
    nll, count = reduce_sum(totals).tolist()
    if not count:
        raise ValueError("Empty evaluation partition")
    return {"chars": int(count), "nll": nll / count, "ppl": math.exp(nll / count)}


def read_split(directory, name, device):
    return torch.as_tensor(
        np.load(directory / (name + ".npy"), allow_pickle=False), dtype=torch.long, device=device
    )


def initialize(cfg, tokens, device, init=None, plain=False):
    if init is not None:
        model, vocab = load_model(init, device)
        if cfg != model.cfg or tokens != vocab:
            raise ValueError("Fine-tuning requires the same model configuration and vocabulary")
    else:
        model = VerseModel(cfg).to(device)
    if plain:
        # Row and column signals have no meaning in prose.
        model.row.requires_grad_(False)
        model.col.requires_grad_(False)
    return model


def run(args):
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    gpu = int(os.environ.get("LOCAL_RANK", "0"))
    cuda = torch.cuda.is_available() and args.device != "cpu"
    device = torch.device("cuda", gpu) if cuda else torch.device("cpu")
    if cuda:
        torch.cuda.set_device(gpu)
    if world > 1:
        dist.init_process_group("nccl" if cuda else "gloo")
    if args.batch <= 0 or args.batch % world:
        raise ValueError("Global batch size must be divisible by WORLD_SIZE")
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    args.out.mkdir(parents=True, exist_ok=True)
    tokens = json.loads((args.data / "vocab.json").read_text(encoding="utf-8"))
    train = read_split(args.data, "train", device)
    valid = read_split(args.data, "valid", device)[rank::world]
    if args.limit:
        train, valid = train[: args.limit], valid[: min(128, args.limit)]
    steps = len(train) // args.batch
    if steps < 1 or args.epochs < 1:
        raise ValueError("Need at least one full batch and one epoch")
    cfg = Config(len(tokens), args.dim, args.heads, args.layers, args.dropout)
    model = initialize(cfg, tokens, device, args.init, args.pretrain)
    network = (
        DistributedDataParallel(model, device_ids=[gpu] if cuda else None, broadcast_buffers=False)
        if world > 1
        else model
    )
    torch.manual_seed(args.seed + rank)
    groups = [
        {
            "params": [p for p in model.parameters() if p.requires_grad and (p.ndim >= 2) == decay],
            "weight_decay": 0.08 if decay else 0.0,
        }
        for decay in (True, False)
    ]
    opt = torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.95), fused=cuda)
    params = sum(p.numel() for p in model.parameters())
    meta = {
        "stage": "pretrain" if args.pretrain else ("finetune" if args.init else "scratch"),
        "config": asdict(model.cfg),
        "parameters": params,
        "world_size": world,
        "accelerator": torch.cuda.get_device_name() if cuda else "CPU",
        "torch": str(torch.__version__),
        "batch": args.batch,
        "seed": args.seed,
        "lr": args.lr,
        "epochs": args.epochs,
        "steps_per_epoch": steps,
        "patience": args.patience,
        "limit": args.limit,
        "precision": "bf16" if cuda and torch.cuda.is_bf16_supported() else "fp32",
    }
    if not rank:
        print(json.dumps(meta), flush=True)
        (args.out / "config.json").write_text(json.dumps(meta, indent=2))
        (args.out / "history.jsonl").write_text("")
    total = args.epochs * steps
    warmup = max(1, min(400, total // 12))
    best, best_epoch = math.inf, 0
    started = time.monotonic()
    for epoch in range(1, args.epochs + 1):
        start = time.monotonic()
        network.train()
        totals = torch.zeros(2, dtype=torch.float64, device=device)
        g = torch.Generator().manual_seed(args.seed + epoch)
        idx = torch.randperm(len(train), generator=g)[: steps * args.batch].view(steps, world, -1)
        idx = idx[:, rank].contiguous().to(device)
        for i in range(steps):
            step = (epoch - 1) * steps + i + 1
            progress = max(0, (step - warmup) / max(1, total - warmup))
            lr = args.lr * min(1.0, step / warmup) * (0.55 + 0.45 * math.cos(math.pi * progress))
            for group in opt.param_groups:
                group["lr"] = lr
            batch = train.index_select(0, idx[i])
            if args.pretrain:
                target = batch[:, 1:]
            else:
                batch = conditions(batch)
                target = batch[:, START + 1 :]
            opt.zero_grad(set_to_none=True)
            count = target.ne(0).sum()
            global_count = reduce_sum(count.clone())
            with amp(device):
                loss = token_loss(network(batch[:, :-1], plain=args.pretrain), target)
            (loss * (world / global_count)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            totals[0] += loss.detach()
            totals[1] += count
            if not rank and (step == 1 or (i + 1) % 200 == 0):
                print(
                    f"epoch={epoch} step={i + 1}/{steps} local_nll={float(totals[0] / totals[1]):.4f}"
                    f" elapsed={time.monotonic() - start:.1f}s",
                    flush=True,
                )
        train_sum, chars = reduce_sum(totals).tolist()
        metrics = evaluate(model, valid, plain=args.pretrain)
        value = metrics["nll"]
        if not math.isfinite(value):
            raise FloatingPointError("Validation loss is not finite")
        if value < best:
            best, best_epoch = value, epoch
            if not rank:
                export_model(model, tokens, args.out / "best.npz")
        if not rank:
            summary = {
                "epoch": epoch,
                "train_chars": int(chars),
                "train_nll": train_sum / chars,
                "valid_nll": value,
                "valid_ppl": metrics["ppl"],
                "lr": lr,
                "seconds": time.monotonic() - start,
                "best_epoch": best_epoch,
            }
            print(json.dumps(summary), flush=True)
            with (args.out / "history.jsonl").open("a") as out:
                print(json.dumps(summary), file=out)
        if epoch - best_epoch >= args.patience:
            break
    if world > 1:
        dist.barrier()
    if args.pretrain and not rank:
        report = {
            "best_epoch": best_epoch,
            "valid_ppl": math.exp(best),
            "seconds": time.monotonic() - started,
        }
        (args.out / "metrics.json").write_text(json.dumps(report, indent=2))
    if not args.limit and not args.pretrain:
        trained, _ = load_model(args.out / "best.npz", device)
        test = read_split(args.data, "test", device)[rank::world]
        report = {
            "best_epoch": best_epoch,
            "test": evaluate(trained, test),
            "no_title": evaluate(trained, test, title=False),
            "seconds": time.monotonic() - started,
        }
        if not rank:
            print(json.dumps(report), flush=True)
            (args.out / "metrics.json").write_text(json.dumps(report, indent=2))
    if world > 1:
        dist.destroy_process_group()


def main():
    p = argparse.ArgumentParser(description="Train Verseboat on prepared arrays")
    p.add_argument("--data", type=Path)
    stage = p.add_mutually_exclusive_group()
    stage.add_argument(
        "--pretrain", action="store_true", help="learn the next character in plain text"
    )
    stage.add_argument("--init", type=Path, help="start verse training with a pretrained NPZ")
    p.add_argument("--size", choices=SIZES, default="base")
    p.add_argument("--out", type=Path)
    p.add_argument("--dim", type=int)
    p.add_argument("--heads", type=int)
    p.add_argument("--layers", type=int)
    p.add_argument("--dropout", type=float, default=0.12)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=512, help="global batch across all ranks")
    p.add_argument("--lr", type=float)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--limit", type=int, help="smoke test only, skips test set")
    p.add_argument("--device", choices=["auto", "cpu"], default="auto")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.data is None:
        args.data = Path("data/classics" if args.pretrain else "data/verse")
    preset = SIZES[args.size]
    for key in ("dim", "layers", "heads", "lr"):
        if getattr(args, key) is None:
            setattr(args, key, getattr(preset, key))
    if args.out is None:
        phase = "pretrain" if args.pretrain else ("finetune" if args.init else "")
        args.out = Path("runs") / phase / args.size
    if args.init is not None and args.init.resolve() == (args.out / "best.npz").resolve():
        p.error("Choose an output separate from the initialization checkpoint")
    run(args)


if __name__ == "__main__":
    main()

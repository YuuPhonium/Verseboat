"""Full-parameter language-only transfer from Qwen3.5-0.8B-Base on two GPUs."""

import argparse
import contextlib
import hashlib
import json
import math
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel

from .qwen_data import EOS, REVISION, SOURCE, WEIGHTS_SHA256
from .qwen_write import generate


class Packed:
    def __init__(self, path, device):
        with np.load(path, allow_pickle=False) as d:
            tokens = d["tokens"]
            self.length = d["length"].astype(np.int64)
            starts = d["start"].astype(np.int64)
            self.targets = self.length - starts
            if self.targets.min() < 1 or starts.min() < 1 or self.length.sum() != len(tokens):
                raise ValueError("Invalid packed data")
            self.info = torch.as_tensor(
                np.stack([starts, self.length, d["chars"], d["known"]], axis=1),
                device=device,
                dtype=torch.long,
            )
        dense = np.full((len(starts), self.length.max()), EOS, dtype=np.int32)
        dense[np.arange(dense.shape[1]) < self.length[:, None]] = tokens
        self.ids = torch.as_tensor(dense, device=device, dtype=torch.long)

    def take(self, idx):
        where = torch.as_tensor(idx, device=self.ids.device, dtype=torch.long)
        return self.ids.index_select(0, where)[
            :, : int(self.length[idx].max())
        ], self.info.index_select(0, where)

    def batches(self, size, seed):
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(self.length))
        # Drop a random tail, then form length buckets. No document concatenation.
        perm = perm[: len(perm) // size * size]
        perm = perm[np.argsort(self.length[perm], kind="stable")].reshape(-1, size)
        rng.shuffle(perm, axis=0)
        return perm


class BodyLoss(nn.Module):
    def __init__(self, network):
        super().__init__()
        self.network = network

    def forward(self, ids, info):
        # All padding is on the right. No prediction can attend to future padding.
        hidden = self.network.model(
            input_ids=ids[:, :-1].contiguous(), use_cache=False
        ).last_hidden_state
        position = torch.arange(1, ids.shape[1], device=ids.device)
        mask = (position >= info[:, 0:1]) & (position < info[:, 1:2])
        # Project only scored positions through the 248k-wide tied vocabulary.
        logits = self.network.lm_head(hidden[mask])
        return F.cross_entropy(logits, ids[:, 1:][mask], reduction="none"), mask


def amp(device):
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")


def aggregate(values):
    if dist.is_initialized():
        dist.all_reduce(values)
    return values


@torch.no_grad()
def evaluate(model, ds, rank=0, world=1, bs=24):
    model.eval()
    totals = torch.zeros((2, 4), dtype=torch.float64, device=ds.ids.device)
    order = np.argsort(ds.length)[rank::world]
    for i in range(0, len(order), bs):
        ids, info = ds.take(order[i : i + bs])
        with amp(ids.device):
            loss, mask = model(ids, info)
        per_row = (
            torch.zeros_like(mask, dtype=torch.float32).masked_scatter_(mask, loss.float()).sum(1)
        )
        metrics = torch.stack(
            [per_row, mask.sum(1), info[:, 2], torch.ones_like(info[:, 2])], dim=1
        ).double()
        totals[0] += metrics.sum(0)
        totals[1] += (metrics * info[:, 3:4]).sum(0)
    result = {}
    for scope, (nll, tokens, chars, rows) in zip(("all", "known"), aggregate(totals).tolist()):
        if chars:
            result[scope] = {
                "chars": int(chars),
                "tokens": int(tokens),
                "rows": int(rows),
                "nll_per_char": nll / chars,
                "bits_per_char": nll / chars / math.log(2),
            }
    return result


def read_base(path):
    """Copy the official text stack strictly, without allocating a visual encoder."""
    from safetensors import safe_open
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    checkpoint = path / "model.safetensors-00001-of-00001.safetensors"
    digest = hashlib.sha256()
    with checkpoint.open("rb") as f:
        while block := f.read(8 << 20):
            digest.update(block)
    if digest.hexdigest() != WEIGHTS_SHA256:
        raise ValueError("Expected Qwen3.5-0.8B-Base at the documented revision")
    cfg = Qwen3_5TextConfig.from_dict(json.loads((path / "config.json").read_text())["text_config"])
    cfg._attn_implementation = "sdpa"
    cfg.dtype = torch.float32
    net = Qwen3_5ForCausalLM(cfg).float()
    prefix = "model.language_model."
    tensors = net.model.state_dict()
    with safe_open(str(checkpoint), framework="pt", device="cpu") as archive:
        names = archive.keys()
        provided = {k[len(prefix) :] for k in names if k.startswith(prefix)}
        if provided != set(tensors):
            raise ValueError(
                f"Text stack mismatch: {sorted(provided.symmetric_difference(tensors))[:5]}"
            )
        for k, param in tensors.items():
            param.copy_(archive.get_tensor(prefix + k))
    if net.lm_head.weight is not net.model.embed_tokens.weight:
        raise ValueError("Expected tied input and output weights")
    return net


def save(net, path, source):
    from safetensors.torch import save_file

    path.mkdir(exist_ok=True, parents=True)
    # Only the embedding needs to be stored for the tied language head.
    tensors = {
        f"model.{name}": t.detach().to("cpu", dtype=torch.bfloat16).contiguous()
        for name, t in net.model.state_dict().items()
    }
    save_file(tensors, str(path / "model.part"), metadata={"format": "pt"})
    (path / "model.part").replace(path / "model.safetensors")
    cfg = net.config.to_dict()
    cfg.update(architectures=["Qwen3_5ForCausalLM"], dtype="bfloat16", tie_word_embeddings=True)
    cfg.pop("_name_or_path", None)
    (path / "config.json").write_text(json.dumps(cfg, indent=2))
    for name in ("LICENSE", "tokenizer_config.json", "tokenizer.json", "merges.txt", "vocab.json"):
        f = source / name
        if f.exists():
            shutil.copyfile(f, path / name)


@torch.no_grad()
def reload_best(net, path):
    from safetensors import safe_open

    with safe_open(str(path / "model.safetensors"), framework="pt", device="cpu") as archive:
        for name, t in net.model.state_dict().items():
            t.copy_(archive.get_tensor("model." + name))


def stage(args, model, train, valid, name, epochs, peak, rank, world, device):
    net = model.module if world > 1 else model
    global_size = args.batch * world * args.accumulate
    steps = len(train.length) // global_size
    if steps < 1:
        raise ValueError("Training set smaller than batch")
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=peak,
        weight_decay=0.05,
        betas=(0.9, 0.95),
        fused=device.type == "cuda",
    )
    total = steps * epochs
    warmup = max(1, total // 20)
    best, history = math.inf, []
    started = time.monotonic()
    for epoch in range(1, epochs + 1):
        model.train()
        train_sum = torch.zeros((), device=device, dtype=torch.float64)
        count = 0
        for i, ids in enumerate(train.batches(global_size, 42 + epoch)):
            step = i + 1 + (epoch - 1) * steps
            progress = max(0, (step - warmup) / max(1, total - warmup))
            lr = peak * min(1, step / warmup) * (0.55 + 0.45 * math.cos(math.pi * progress))
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            denominator = int(train.targets[ids].sum())
            count += denominator
            batches = ids.reshape(args.accumulate, world, args.batch)
            for sub, idx in enumerate(batches[:, rank, :]):
                sync = sub == args.accumulate - 1 or world == 1
                with contextlib.nullcontext() if sync else model.no_sync():
                    x, info = train.take(idx)
                    with amp(device):
                        loss = model(x, info)[0].sum()
                    (loss * (world / denominator)).backward()
                    train_sum += loss.detach()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if i == 0 or (i + 1) % 50 == 0:
                if not torch.isfinite(grad):
                    raise FloatingPointError("Nonfinite gradients")
                if rank == 0:
                    print(
                        f"{name} epoch={epoch} step={i + 1}/{steps} local_nll={float(train_sum) * world / count:.4f} "
                        f"lr={lr:.2g} elapsed={time.monotonic() - started:.1f}s",
                        flush=True,
                    )
        mean = float(aggregate(train_sum)) / count
        val = evaluate(net, valid, rank, world)
        score = val["all"]["bits_per_char"]
        if not math.isfinite(score):
            raise FloatingPointError("Nonfinite validation loss")
        if score < best:
            best = score
            if rank == 0:
                save(net.network, args.out / name, args.model)
        history.append(
            {
                "epoch": epoch,
                "tokens": count,
                "train_nll_per_token": mean,
                "valid": val,
                "best_bpc": best,
                "seconds": time.monotonic() - started,
            }
        )
        if rank == 0:
            print(name, json.dumps(history[-1]), flush=True)
            (args.out / (name + ".json")).write_text(json.dumps(history, indent=2))
        if world > 1:
            dist.barrier()
    del opt
    model.zero_grad(set_to_none=True)
    reload_best(net.network, args.out / name)
    return history


@torch.inference_mode()
def examples(net, path):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(path / "tokenizer.json"))
    output = []
    for form, title in [(1, "江南春雨"), (0, "夜雪"), (3, "秋日登楼"), (2, "山居")]:
        with amp(net.device):
            text = generate(net, tok, form, title)
        output.append({"title": title, "form": form, "text": text})
    return output


def main():
    import transformers

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=Path("qwen-base"))
    p.add_argument("--data", type=Path, default=Path("data/qwen"))
    p.add_argument("--out", type=Path, default=Path("runs/qwen"))
    p.add_argument(
        "--resume",
        action="store_true",
        help="reuse only completed stages with the same global batch",
    )
    p.add_argument("--batch", type=int, default=48, help="per GPU microbatch")
    p.add_argument("--accumulate", type=int, default=2)
    args = p.parse_args()
    rank = int(os.getenv("RANK", "0"))
    world = int(os.getenv("WORLD_SIZE", "1"))
    gpu = int(os.getenv("LOCAL_RANK", "0"))
    torch.cuda.set_device(gpu)
    device = torch.device("cuda", gpu)
    if world > 1:
        dist.init_process_group("nccl", device_id=device)
    torch.manual_seed(42)
    args.out.mkdir(parents=True, exist_ok=True)
    model = BodyLoss(read_base(args.model)).to(device)
    ddp = (
        DistributedDataParallel(
            model, device_ids=[gpu], broadcast_buffers=False, gradient_as_bucket_view=True
        )
        if world > 1
        else model
    )
    stats = {
        "source": SOURCE,
        "revision": REVISION,
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "world_size": world,
        "precision": "bf16 autocast",
        "accelerator": torch.cuda.get_device_name(),
        "global_batch": args.batch * world * args.accumulate,
        "parameters": sum(p.numel() for p in model.parameters()),
        "seed": 42,
    }
    if rank == 0:
        print(json.dumps(stats), flush=True)

    def data(key):
        return Packed(args.data / (key + ".npz"), device)

    test = data("verse_test")
    no_title = data("no_title")
    valid = data("verse_valid")

    def score(phase):
        stats[phase] = {
            "valid": evaluate(model, valid, rank, world),
            "test": evaluate(model, test, rank, world),
            "no_title": evaluate(model, no_title, rank, world),
        }
        if rank == 0:
            print(phase, json.dumps(stats[phase]), flush=True)
            (args.out / "metrics.json").write_text(json.dumps(stats, indent=2))

    state = args.out / "metrics.json"
    if args.resume and state.is_file():
        previous = json.loads(state.read_text())
        if any(
            stats[k] != previous.get(k)
            for k in ("source", "revision", "parameters", "global_batch", "seed")
        ):
            raise ValueError("Incompatible experiment")
        stats.update(previous)
    elif state.exists():
        raise ValueError("Use a new folder or --resume for the same experiment")
    if "original" not in stats:
        score("original")
    for phase, key, epochs, peak in (("pretrain", "pre", 1, 1e-5), ("finetune", "verse", 2, 8e-6)):
        completed = args.out / (phase + ".json")
        if args.resume and completed.exists() and len(json.loads(completed.read_text())) == epochs:
            reload_best(model.network, args.out / phase)
        else:
            stage(
                args,
                ddp,
                data(key + "_train"),
                data(key + "_valid") if key == "pre" else valid,
                phase,
                epochs,
                peak,
                rank,
                world,
                device,
            )
        if phase not in stats:
            score(phase)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()
    if rank == 0:
        # Generate from a normal Transformers load of the exported, language-only model.
        from transformers import Qwen3_5ForCausalLM

        path = args.out / "finetune"
        exported, info = Qwen3_5ForCausalLM.from_pretrained(
            path,
            local_files_only=True,
            dtype=torch.bfloat16,
            output_loading_info=True,
            attn_implementation="sdpa",
        )
        if any(info.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys")):
            raise ValueError("Export does not match the language model")
        lines = examples(exported.eval().to(device), path)
        stats["reloaded_for_generation"] = True
        state.write_text(json.dumps(stats, indent=2))
        (args.out / "samples.json").write_text(
            json.dumps(lines, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(json.dumps(lines, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

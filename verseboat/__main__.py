"""Command-line inference. Weights are downloaded only on explicit request."""

import argparse
import hashlib
import json
import os
import tempfile
import urllib.request
from pathlib import Path

from .sizes import SIZES, available, model_path

ROOT = Path(__file__).resolve().parent
RELEASE = "https://github.com/YuuPhonium/Verseboat/releases/download/v1.0.0/"
TRANSFER_RELEASE = "https://github.com/YuuPhonium/Verseboat/releases/download/v1.1.0/"


def download(target, size="base", *, transfer=False):
    name = model_path(size, transfer=transfer).name
    release = TRANSFER_RELEASE if transfer else RELEASE
    manifest = "transfer.sha256" if transfer else "weights.sha256"
    checksums = {
        filename: sha
        for sha, filename in (
            line.split() for line in (ROOT / manifest).read_text().splitlines() if line.strip()
        )
    }
    if name not in checksums:
        raise ValueError(f"No published weights for {size} in this version.")
    expected = checksums[name]
    if target.exists():
        existing = hashlib.sha256()
        with target.open("rb") as source:
            while chunk := source.read(1 << 20):
                existing.update(chunk)
        if existing.hexdigest() == expected:
            print(f"Verified {target}")
            return
        raise ValueError("A different file exists. Choose another --model destination.")
    target.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        local = Path(tmp) / "weights.npz"
        with (
            urllib.request.urlopen(release + name, timeout=120) as src,
            local.open("wb") as dest,
        ):
            while chunk := src.read(1 << 20):
                digest.update(chunk)
                dest.write(chunk)
        if digest.hexdigest() != expected:
            raise ValueError("Download checksum mismatch. No model was installed.")
        local.replace(target)
    print(f"Verified {target}")


def main():
    cli = argparse.ArgumentParser(prog="verseboat", description="诗舟 · Verseboat")
    cmd = cli.add_subparsers(dest="action", required=True)
    listing = cmd.add_parser("list", help="show all model sizes and their local availability")
    fetch = cmd.add_parser("download", help="download and verify weights")
    poem = cmd.add_parser("write", help="write a poem locally")
    server = cmd.add_parser("serve", help="start the local writing desk")
    for p in (listing, fetch, poem, server):
        p.add_argument(
            "--transfer", action="store_true", help="use classical pretraining + verse fine-tuning"
        )
    for p in (fetch, poem, server):
        p.add_argument("--model", type=Path, help="custom model file or download destination")
        p.add_argument("--size", choices=list(SIZES) + (["all"] if p is fetch else []))
    for p in (poem, server):
        p.add_argument("--device", default="cpu", choices=("cpu", "cuda", "mps"))
        p.add_argument("--threads", type=int, default=min(os.cpu_count() or 1, 4))
    poem.add_argument("--title", default="")
    poem.add_argument("--keywords", default="", help="up to eight Chinese characters")
    poem.add_argument("--width", type=int, default=7, choices=(5, 7))
    poem.add_argument("--lines", type=int, default=4, choices=(4, 8))
    poem.add_argument("--acrostic", default="")
    poem.add_argument("--weave", action="store_true", help="force 1–4 two-character terms")
    poem.add_argument("--no-rhyme", action="store_true")
    poem.add_argument("--seed", type=int, default=42)
    poem.add_argument("--temperature", type=float, default=0.82)
    poem.add_argument("--top-p", type=float, default=0.92)
    poem.add_argument("--top-k", type=int, default=80)
    poem.add_argument("--candidates", type=int, default=12)
    poem.add_argument("--json", action="store_true")
    server.add_argument("--port", type=int, default=8719)
    args = cli.parse_args()
    try:
        transfer = args.transfer
        paths = available(transfer=transfer)
        if args.action == "list":
            print(f"{'Size':7} {'Parameters':>12}   {'Shape':>11}   {'Local':>5}   File")
            for name, preset in SIZES.items():
                shape = f"{preset.layers} x {preset.dim}"
                found = "yes" if name in paths else "-"
                print(
                    f"{name:7} {preset.parameters:12,}   {shape:>11}   {found:>5}   "
                    f"{model_path(name, transfer=transfer)}"
                )
            return
        default = "large" if transfer else "base"
        size = args.size or (
            default if args.action == "download" or default in paths else next(iter(paths), default)
        )
        if args.action == "download":
            if size == "all":
                if args.model:
                    cli.error("--model cannot be combined with --size all")
                for key in SIZES:
                    download(model_path(key, transfer=transfer), key, transfer=transfer)
            else:
                download(args.model or model_path(size, transfer=transfer), size, transfer=transfer)
            return
        if args.model and args.size:
            cli.error("Use either --model or --size")
        if args.model:
            size, paths = "custom", {"custom": args.model}
        if size not in paths or not paths[size].is_file():
            cli.error(
                f"No model found. Run 'python -m verseboat download "
                f"{'--transfer ' if transfer else ''}--size {size}' or pass --model."
            )
        import torch

        from .model import load_model

        torch.set_num_threads(max(1, args.threads))
        if args.action == "serve":
            from .server import serve

            serve(paths, size, args.device, args.port)
        else:
            from .generate import Request, compose

            model, tokens = load_model(paths[size], args.device)
            opts = {k: v for k, v in vars(args).items() if k in Request.__dataclass_fields__}
            result = compose(model, tokens, Request(**opts, rhyme=not args.no_rhyme))
            if args.json:
                print(json.dumps({"size": size, **result}, ensure_ascii=False))
            else:
                print("《" + result["title"] + "》")
                print("\n".join(result["lines"]))
    except (ValueError, OSError) as e:
        cli.error(str(e))


if __name__ == "__main__":
    main()

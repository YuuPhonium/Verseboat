"""Command-line inference. Weights are downloaded only on explicit request."""

import argparse
import hashlib
import json
import os
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RELEASE = "https://github.com/YuuPhonium/Verseboat/releases/download/v1.0.0/"
DEFAULT = Path("models/verseboat-v1.npz")


def download(target):
    expected = (ROOT / "weights.sha256").read_text().split()[0]
    if target.exists():
        if hashlib.sha256(target.read_bytes()).hexdigest() == expected:
            print(f"Verified {target}")
            return
        raise ValueError("A different file exists. Choose another --model destination.")
    target.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        local = Path(tmp) / "weights.npz"
        with (
            urllib.request.urlopen(RELEASE + DEFAULT.name, timeout=90) as src,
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
    fetch = cmd.add_parser("download", help="download and verify v1 weights")
    poem = cmd.add_parser("write", help="write a poem locally")
    server = cmd.add_parser("serve", help="start the local writing desk")
    for p in (fetch, poem, server):
        p.add_argument("--model", type=Path, default=DEFAULT)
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
        if args.action == "download":
            download(args.model)
            return
        if not args.model.is_file():
            cli.error("No model found. Run 'python -m verseboat download' or pass --model.")
        import torch

        from .model import load_model

        torch.set_num_threads(max(1, args.threads))
        model, tokens = load_model(args.model, args.device)
        if args.action == "serve":
            from .server import serve

            serve(model, tokens, args.port)
        else:
            from .generate import Request, compose

            opts = {k: v for k, v in vars(args).items() if k in Request.__dataclass_fields__}
            result = compose(model, tokens, Request(**opts, rhyme=not args.no_rhyme))
            if args.json:
                print(json.dumps(result, ensure_ascii=False))
            else:
                print("《" + result["title"] + "》")
                print("\n".join(result["lines"]))
    except (ValueError, OSError) as e:
        cli.error(str(e))


if __name__ == "__main__":
    main()

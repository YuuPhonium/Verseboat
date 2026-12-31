"""Generate verse from a local text-only Qwen transfer checkpoint."""

import argparse
from pathlib import Path

import torch

from .qwen_data import EOS, FORMS, prompt


@torch.inference_mode()
def generate(model, tokenizer, form, title, max_new_tokens=78):
    if not 0 <= form < len(FORMS) or len(title) > 12 or "\n" in title or "\r" in title:
        raise ValueError("Choose a known form and a single-line title of at most 12 characters")
    prefix = tokenizer.encode(prompt(form, title), add_special_tokens=False).ids
    ids = torch.tensor([prefix], device=model.device)
    full = model.generate(
        ids,
        attention_mask=torch.ones_like(ids),
        max_new_tokens=max_new_tokens,
        eos_token_id=EOS,
        pad_token_id=EOS,
        use_cache=True,
        do_sample=False,
    )
    return tokenizer.decode(full[0, len(prefix) :].tolist(), skip_special_tokens=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("runs/qwen/finetune"))
    parser.add_argument("--title", default="江南春雨")
    parser.add_argument("--form", choices=FORMS, default=FORMS[1])
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    from tokenizers import Tokenizer
    from transformers import Qwen3_5ForCausalLM

    tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    dtype = (
        torch.bfloat16
        if args.device == "cuda" and torch.cuda.is_bf16_supported()
        else torch.float32
    )
    model = (
        Qwen3_5ForCausalLM.from_pretrained(args.model, dtype=dtype, local_files_only=True)
        .to(args.device)
        .eval()
    )
    print(generate(model, tok, FORMS.index(args.form), args.title))


if __name__ == "__main__":
    main()

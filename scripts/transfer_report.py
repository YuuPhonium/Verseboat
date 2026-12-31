"""Rebuild transfer summaries, the weight manifest and a standalone model comparison."""

import argparse
import html
import json
import math
from pathlib import Path

from verseboat.sizes import SIZES, model_path

ROOT = Path(__file__).resolve().parents[1]
NEW = ROOT / "benchmarks/transfer"
OLD = ROOT / "benchmarks/v1"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )


def stage(folder):
    log = [json.loads(s) for s in (folder / "history.jsonl").read_text().splitlines()]
    best = min(log, key=lambda row: row["valid_nll"])
    result = read(folder / "metrics.json")
    config = read(folder / "config.json")
    assert result["best_epoch"] == best["epoch"]
    assert config["world_size"] == 2 and config["limit"] is None
    assert config["batch"] == 512 and config["seed"] == 42
    return {
        "best": best["epoch"],
        "epochs": len(log),
        "lr": config["lr"],
        "val_ppl": best["valid_ppl"],
        "seconds": result["seconds"],
        "targets": sum(x["train_chars"] for x in log),
        "curve": [x["valid_ppl"] for x in log],
        "sha256": (folder / "best.sha256").read_text().split()[0],
        **{k: result[k]["ppl"] for k in ("test", "no_title") if k in result},
    }


def collect(preview=False):
    baselines = {m["size"]: m for m in read(OLD / "scales.json")}
    rows, examples = [], {}
    for size, cfg in SIZES.items():
        folder = NEW / size
        compare = NEW / "comparison" / (size + ".json")
        if preview and not compare.is_file():
            continue
        pt, ft = stage(folder / "pretrain"), stage(folder / "finetune")
        original = baselines[size]
        poem = read(compare)
        earlier = read(OLD / "comparison" / (size + ".json"))
        assert poem["sha256"] == ft["sha256"] and poem["params"] == cfg.parameters
        assert [s["request"] for s in earlier["examples"]] == [
            s["request"] for s in poem["examples"]
        ]
        examples[size] = {"before": earlier["examples"], "after": poem["examples"]}
        row = {
            "size": size,
            "parameters": cfg.parameters,
            "label": cfg.label,
            "baseline": original["test_ppl"],
            "pretrain": pt,
            "finetune": ft,
            "matches": sum(s["exact_train_match"] for s in poem["examples"]),
            "change": 100 * (ft["test"] / original["test_ppl"] - 1),
        }
        if not preview or (folder / "paired.json").is_file():
            row["paired"] = read(folder / "paired.json")
        if size in {"base", "large"}:
            row["scratch"] = stage(folder / "scratch")
        rows.append(row)
    return rows, examples


def figure(rows):
    """A compact, readable graphic for the project README."""
    points = []
    for i, row in enumerate(rows):
        x = 116 + i * 148
        a, b = row["baseline"], row["finetune"]["test"]
        points.append((x, a, b))
    low = 5 * math.floor((min(min(a, b) for _, a, b in points) - 1) / 5)
    high = 5 * math.ceil((max(max(a, b) for _, a, b in points) + 1) / 5)

    def y(a):
        return 106 + (high - a) * 234 / (high - low)

    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="960" height="442" viewBox="0 0 960 442" role="img">',
        "<title>Character perplexity on 4,472 held-out poems, lower is better</title>",
        '<rect width="960" height="442" rx="20" fill="#f9f7ef"/>',
        '<g font-family="system-ui,sans-serif" fill="#1c403d">',
        '<text font-size="25" font-weight="600" x="46" y="48">Character perplexity</text>',
        '<text font-size="15" fill="#4f6561" x="46" y="74">Test · 4,472 poems · lower is better</text>',
    ]
    for value in range(low, high + 1, 5):
        svg.append(
            f'<path d="M78 {y(value):.1f}H909" stroke="#dfdfd5"/><text x="59" y="{y(value) + 5:.1f}" text-anchor="end" font-size="14">{value}</text>'
        )
    for index, ink, label, left in [
        (1, "#ad5633", "Verse only", 522),
        (2, "#057965", "Classics + verse", 711),
    ]:
        mark = (
            f'<circle r="5" fill="{ink}"/>'
            if index == 2
            else f'<rect x="-5" y="-5" width="10" height="10" fill="{ink}"/>'
        )
        svg.append(
            f'<g transform="translate({left},54)">{mark}<text x="15" y="6" font-size="18">{label}</text></g>'
        )
        coords = " ".join(f"{p[0]},{y(p[index]):.2f}" for p in points)
        style = 'stroke-dasharray="7 5"' if index == 1 else ""
        svg.append(
            f'<polyline points="{coords}" fill="none" stroke="{ink}" stroke-width="3" {style}/>'
        )
        for x, a, b in points:
            value = a if index == 1 else b
            above = (a > b) == (index == 1)
            dy = -13 if above else 25
            shift = 17 if above and abs(a - b) < 1 else 0
            svg.append(
                f'<g transform="translate({x},{y(value):.2f})">{mark}<text text-anchor="middle" '
                f'x="{shift}" y="{dy}" fill="{ink}" font-size="16" stroke="#f9f7ef" '
                f'stroke-width="4" paint-order="stroke" font-weight="600">{value:.2f}</text></g>'
            )
    for row, (x, _, _) in zip(rows, points):
        svg.append(
            f'<text text-anchor="middle" x="{x}" y="385" font-size="17" font-weight="600">{html.escape(row["label"])}</text>'
        )
    svg += [
        '<text text-anchor="middle" x="480" y="420" font-size="15" fill="#4f6561">Parameters · categorical scale</text></g></svg>'
    ]
    return "\n".join(svg) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "dist/verseboat-transfer.html")
    parser.add_argument(
        "--preview", action="store_true", help="partial local draft, no tracked files written"
    )
    args = parser.parse_args()
    rows, examples = collect(args.preview)
    document = {"rows": rows, "examples": examples, "data": read(NEW / "classics.json")}
    if not args.preview:
        document["qwen"] = read(NEW / "qwen/metrics.json")
        document["samples"] = read(NEW / "qwen/samples.json")
        assert len(rows) == 6
        write(NEW / "scales.json", rows)
        manifest = "".join(
            r["finetune"]["sha256"] + "  " + model_path(r["size"], transfer=True).name + "\n"
            for r in rows
        )
        (ROOT / "verseboat/transfer.sha256").write_text(manifest, encoding="ascii", newline="\n")
        (ROOT / "docs/transfer.svg").write_text(figure(rows), encoding="utf-8", newline="\n")
    payload = json.dumps(
        document, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("<", r"\u003c")
    template = Path(__file__).with_name("transfer.html").read_text(encoding="utf-8")
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(
        template.replace("<!--PLOT-->", figure(rows)).replace("__RESULTS__", payload),
        encoding="utf-8",
        newline="\n",
    )
    for row in rows:
        print(row["size"], round(row["finetune"]["test"], 3), round(row["change"], 2))


if __name__ == "__main__":
    main()

"""Collect completed runs without imputing missing epochs or test results."""

import json
from pathlib import Path

from verseboat.sizes import SIZES, model_path

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmarks/v1"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def collect():
    rows = []
    for name, spec in SIZES.items():
        folder = BENCH if name == "base" else BENCH / "scales" / name
        comparison = BENCH / "comparison" / f"{name}.json"
        if not comparison.exists() or not (folder / "metrics.json").exists():
            continue
        cfg = read(folder / "config.json")
        metrics = read(folder / "metrics.json")
        samples = read(comparison)
        trace = [json.loads(s) for s in (folder / "history.jsonl").read_text().splitlines()]
        best = min(trace, key=lambda p: p["valid_nll"])
        assert cfg["parameters"] == samples["params"] == spec.parameters
        assert cfg["lr"] == spec.lr and cfg["world_size"] == 2
        assert best["epoch"] == metrics["best_epoch"]
        assert metrics["test"]["chars"] == 172940
        assert len(samples["examples"]) == 8
        rows.append(
            {
                "size": name,
                "parameters": spec.parameters,
                "dim": spec.dim,
                "heads": spec.heads,
                "layers": spec.layers,
                "lr": spec.lr,
                "epochs": len(trace),
                "best": best["epoch"],
                "val_ppl": best["valid_ppl"],
                "test_ppl": metrics["test"]["ppl"],
                "no_title": metrics["no_title"]["ppl"],
                "time_s": metrics["seconds"],
                "weight_mib": samples["file_bytes"] / 1048576,
                "latency_ms": samples["median_7x4_ms"],
                "train_matches": sum(e["exact_train_match"] for e in samples["examples"]),
            }
        )
    return rows


def render(rows):
    best = min(rows, key=lambda row: row["val_ppl"])
    high = max(row["test_ppl"] for row in rows)
    low = min(row["test_ppl"] for row in rows)
    floor = max(0, int((low - 5) / 5) * 5)
    ceil = int(high / 5) * 5 + 5
    top = 74
    height = top + 58 * len(rows) + 54
    text = [
        f'''<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="{height}" viewBox="0 0 1120 {height}">
<title>Model comparison · held-out perplexity and CPU latency</title>
<rect width="1120" height="{height}" rx="16" fill="#f8f6ef"/>
<g font-family="Segoe UI,Arial,sans-serif" fill="#1d4e49">
<text x="30" y="39" font-size="18" font-weight="600">MODEL</text>
<text x="231" y="39" font-size="18" font-weight="600">TEST PPL ↓</text>
<text x="735" y="39" font-size="18" font-weight="600">CPU · 7 × 4</text>
<text x="1058" y="39" text-anchor="end" font-size="18" font-weight="600">FP16</text>
<path d="M30 56H1080" stroke="#c1d4c9"/>'''
    ]
    for i, row in enumerate(rows):
        y = top + 58 * i + 18
        x = 232 + 360 * (row["test_ppl"] - floor) / (ceil - floor)
        col = "#ad452a" if row == best else "#246a60"
        text.append(f'''<g fill="{col}">
<text x="30" y="{y + 6}" font-size="19" font-weight="600">{row["size"].upper()}</text>
<text x="124" y="{y + 6}" font-size="18">{row["parameters"] / 1e6:.1f}M</text>
<path d="M232 {y}H592" stroke="#d8e1da" stroke-width="4" stroke-linecap="round"/>
<path d="M232 {y}H{x:.1f}" stroke="{col}" stroke-width="4" stroke-linecap="round"/>
<circle cx="{x:.1f}" cy="{y}" r="7"/>
<text x="680" y="{y + 6}" font-size="19" text-anchor="end">{row["test_ppl"]:.2f}</text>
<text x="851" y="{y + 6}" font-size="19" text-anchor="end">{row["latency_ms"]:,.0f} ms</text>
<text x="1058" y="{y + 6}" font-size="19" text-anchor="end">{row["weight_mib"]:.1f} MiB</text>
</g>''')
    text.append(f'''<text x="232" y="{height - 36}" font-size="15" text-anchor="middle">{floor}</text>
<text x="592" y="{height - 36}" font-size="15" text-anchor="middle">{ceil}</text>
<text x="30" y="{height - 15}" font-size="15" fill="#ad452a">Lowest validation PPL · {best["size"].upper()}</text>
<text x="1060" y="{height - 15}" text-anchor="end" font-size="15">4 CPU threads · 12 candidates · median of 4 prompts</text>
</g></svg>''')
    (ROOT / "docs/scales.svg").write_text("\n".join(text), encoding="utf-8")


def gallery(rows):
    reports = {r["size"]: read(BENCH / "comparison" / f"{r['size']}.json") for r in rows}
    examples = next(iter(reports.values()))["examples"]
    parts = [
        "# 同题诗集",
        "[返回首页](../README.md) · [训练方法](training.md) · [原始输出](../benchmarks/v1/comparison)",
        "每个版本使用相同的 8 组输入。每次生成 12 个候选并按同一规则重排，下表保留程序返回的第一名，未手工改字。相同种子不代表不同模型会选择相同的字。可以先读诗，再看分数。",
        " · ".join(f"[{e['request']['title']}](#{e['request']['title']})" for e in examples),
        "![各档测试困惑度、CPU 写诗耗时和权重大小](scales.svg)",
        "## 训练与权重",
        "| 模型 | 层 × 维度 | 头数 | 峰值学习率 | 最优轮 / 总轮 | 验证 PPL | 测试 PPL | 去标题 PPL | 训练及评估 |",
        "|:---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        name = r["size"]
        url = (
            "https://github.com/YuuPhonium/Verseboat/releases/download/v1.0.0/"
            + model_path(name).name
        )
        parts.append(
            f"| [{name} · {SIZES[name].label}]({url}) | {r['layers']} × {r['dim']} | "
            f"{r['heads']} | {r['lr']} | {r['best']} / {r['epochs']} | "
            f"{r['val_ppl']:.2f} | {r['test_ppl']:.2f} | {r['no_title']:.2f} | "
            f"{r['time_s'] / 60:.1f} 分 |"
        )
    parts.append(
        "测试集每档均为 4,472 首。图中耗时是同机 CPU 四线程预热后，前四组七言四句任务各一次的中位数，包含采样和重排，不含装载。速度受设备和后台负载影响。橙色表示验证集最优，未用测试集挑选。"
    )
    total = len(examples) * len(rows)
    overlaps = sum(r["train_matches"] for r in rows)
    parts.append(
        f"共 {total} 首中有 {overlaps} 首的编码正文与训练集中的整首诗完全相同。单句、意象和短语仍可能重合。"
    )
    for i, e in enumerate(examples):
        q = e["request"]
        parts.append(f"## {q['title']}")
        lines = [f"{q['width']} 言 × {q['lines']} 句", f"种子 {q['seed']}"]
        if q["keywords"]:
            lines.append(("指定嵌词 " if q["weave"] else "关键词 ") + q["keywords"])
        if q["acrostic"]:
            lines.append("藏头 " + q["acrostic"])
        parts.extend([" · ".join(lines), "| 模型 | 生成结果 |", "|:---|:---|"])
        for name, report in reports.items():
            entry = report["examples"][i]
            assert entry["request"] == q
            poem = entry["poem"]["lines"]
            text = "<br>".join(a + b for a, b in zip(poem[::2], poem[1::2]))
            parts.append(f"| [{name}](../benchmarks/v1/comparison/{name}.json) | {text} |")
        parts.append("[回到目录](#同题诗集)")
    body = ""
    for part in parts:
        if body and not (part.startswith("|") and body.endswith("|\n")):
            body += "\n"
        body += part + "\n"
    (ROOT / "docs/gallery.md").write_text(body, encoding="utf-8")


if __name__ == "__main__":
    rows = collect()
    if not rows:
        raise SystemExit("No completed comparisons found")
    render(rows)
    gallery(rows)
    (BENCH / "scales.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    for r in rows:
        print(
            f"| {r['size']} | {r['parameters'] / 1e6:.2f} M | {r['layers']} × {r['dim']} | "
            f"{r['best']}/{r['epochs']} | {r['val_ppl']:.2f} | {r['test_ppl']:.2f} | "
            f"{r['latency_ms']:.0f} ms | {r['weight_mib']:.1f} MiB |"
        )

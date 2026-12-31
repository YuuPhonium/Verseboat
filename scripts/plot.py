"""Render the published learning curve directly from the per-epoch metrics."""

import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
history = [json.loads(s) for s in (root / "benchmarks/v1/history.jsonl").read_text().splitlines()]
best = min(history, key=lambda item: item["valid_ppl"])


def pos(record):
    return (
        74 + 775 * (record["epoch"] - 1) / (len(history) - 1),
        260 - (record["valid_ppl"] - 70) * 1.65,
    )


points = [pos(r) for r in history]
line = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in points)
bx, by = pos(best)
out = [
    """<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="340" viewBox="0 0 1120 340">
<title>Validation perplexity, lower is better</title>
<defs><linearGradient id="wash" x2="0" y2="1"><stop stop-color="#7daf9f" stop-opacity=".55"/><stop offset="1" stop-color="#bfd4bf" stop-opacity="0"/></linearGradient></defs>
<rect x="0" y="0" width="1120" height="340" rx="14" fill="#f8f6ee"/>
<g font-family="Segoe UI,Arial,sans-serif" fill="#214b47">
<text x="33" y="38" font-size="19" font-weight="600" letter-spacing="1.2">VALIDATION PERPLEXITY</text>
<text x="850" text-anchor="end" y="38" font-size="15">Title only · Lower is better</text>
<path d="M885 26V314" stroke="#d6ded4"/>"""
]
for y in [80, 100, 120, 140, 160, 180]:
    p = 260 - (y - 70) * 1.65
    out.append(
        f'<path d="M74 {p}h775" stroke="#d5ded4"/><text font-size="15" text-anchor="end" x="58" y="{p + 5}">{y}</text>'
    )
out.append(
    f'<path d="{line}V260H74Z" fill="url(#wash)"/><path d="{line}" fill="none" stroke="#276b62" stroke-width="3.6" stroke-linejoin="round"/>'
)
for i, (x, y) in enumerate(points, 1):
    out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.1" fill="#276b62"/>')
    if i == 1 or i % 2 == 0:
        out.append(f'<text x="{x:.1f}" y="281" text-anchor="middle" font-size="14">{i}</text>')
out.append(f'''<path d="M{bx:.1f} 182V{by:.1f}" stroke="#b65132" stroke-dasharray="4 3"/>
<circle cx="{bx:.1f}" cy="{by:.1f}" r="6.5" fill="#b65132" stroke="#fff" stroke-width="2"/>
<text x="{bx:.1f}" y="170" text-anchor="middle" fill="#ab4227" font-size="16">Best · epoch {best["epoch"]}</text>
<text x="460" y="317" font-size="16" text-anchor="middle">Epoch</text>
<text x="922" y="98" font-size="15" letter-spacing="1.2">FIRST EPOCH</text>
<text x="917" y="150" font-size="47" font-family="Georgia,serif">{history[0]["valid_ppl"]:.2f}</text>
<text x="922" y="210" font-size="15" letter-spacing="1.2">BEST EPOCH</text>
<text x="917" y="262" font-size="47" font-family="Georgia,serif" fill="#ab4227">{best["valid_ppl"]:.2f}</text>
</g></svg>''')
(root / "docs/curve.svg").write_text("\n".join(out), encoding="utf-8")

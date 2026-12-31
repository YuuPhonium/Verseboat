"""Bundle measured results and the unedited samples as an offline comparison."""

import base64
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmarks/v1"


def build():
    rows = json.loads((BENCH / "scales.json").read_text(encoding="utf8"))
    for row in rows:
        source = BENCH / "comparison" / (row["size"] + ".json")
        samples = json.loads(source.read_text(encoding="utf8"))
        row["poems"] = [x["poem"]["lines"] for x in samples["examples"]]
        row["prompts"] = [x["request"] for x in samples["examples"]]
    template = (ROOT / "scripts/gallery.html").read_text(encoding="utf8")
    art = base64.b64encode((ROOT / "verseboat/static/ink.svg").read_bytes()).decode()
    payload = json.dumps(rows, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    out = ROOT / "dist/verseboat-gallery.html"
    out.parent.mkdir(exist_ok=True)
    out.write_text(
        template.replace("__INK__", art).replace("__PAYLOAD__", payload), encoding="utf8"
    )


if __name__ == "__main__":
    build()

"""Training presets and the explicit allow-list of local model filenames."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Preset:
    dim: int
    layers: int
    heads: int
    lr: float

    @property
    def parameters(self):
        d = self.dim
        hidden = (8 * d // 3 + 63) // 64 * 64
        # Shared input/output weights, positions, verse coordinates, final norm.
        return (6144 + 78 + 9 + 8 + 2) * d + self.layers * (4 * d * d + 3 * d * hidden + 4 * d)

    @property
    def label(self):
        return f"{round(self.parameters / 1_000_000, 1):g}M"


SIZES = {
    "tiny": Preset(192, 4, 3, 0.0012),
    "base": Preset(384, 6, 6, 0.0012),
    "large": Preset(640, 10, 10, 0.00072),
    "xl": Preset(768, 12, 12, 0.0006),
    "xxl": Preset(896, 16, 14, 0.000514),
    "max": Preset(1024, 20, 16, 0.00045),
}


def model_path(size, *, transfer=False):
    if size not in SIZES:
        raise ValueError("Unknown model size")
    if transfer:
        return Path("models") / f"verseboat-{size}-ft.npz"
    suffix = "" if size == "base" else "-" + size
    return Path("models") / f"verseboat{suffix}-v1.npz"


def available(directory=Path("models"), *, transfer=False):
    paths = {name: directory / model_path(name, transfer=transfer).name for name in SIZES}
    return {name: path for name, path in paths.items() if path.is_file()}

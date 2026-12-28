"""Combine the drowsiness and distraction event matrices into one PNG.

Reads the two report PNGs, trims their white margins, scales them to a common
height, and writes a single side-by-side figure without panel titles.

Run from deep-learning-model::

    ..\\venv-dl\\Scripts\\python.exe src\\old_plots\\combine_event_matrices.py
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

from pathlib import Path

from PIL import Image, ImageChops

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = PROJECT_ROOT.parent
OUT_DIR = REPO_ROOT / "outputs" / "final_report"

PANELS = [
    OUT_DIR / "dmd_event_matrix.png",
    OUT_DIR / "dmd_distraction_event_matrix.png",
]
TARGET_HEIGHT = 900
GAP = 60


def trim(image: Image.Image) -> Image.Image:
    background = Image.new("RGB", image.size, (255, 255, 255))
    difference = ImageChops.difference(image, background)
    bounding_box = difference.getbbox()
    return image.crop(bounding_box) if bounding_box else image


def scale(image: Image.Image, height: int) -> Image.Image:
    width, original_height = image.size
    new_width = max(1, int(round(width * height / original_height)))
    return image.resize((new_width, height), Image.LANCZOS)


def main() -> None:
    images = []
    for path in PANELS:
        if not path.is_file():
            raise SystemExit(f"missing panel: {path}")
        images.append(scale(trim(Image.open(path).convert("RGB")), TARGET_HEIGHT))

    total_width = sum(image.width for image in images) + GAP * (len(images) - 1)
    canvas = Image.new("RGB", (total_width, TARGET_HEIGHT), "white")

    x = 0
    for image in images:
        canvas.paste(image, (x, 0))
        x += image.width + GAP

    output = OUT_DIR / "event_matrices.png"
    canvas.save(output, format="PNG")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()

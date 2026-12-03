"""Paper Fig. 13: the three FV-STD-1.0 charts reported by the FVC-onGoing organizers, side by side.

    python scripts/fv_std_figure.py

Inputs are the organizer's charts in data/fvc_ongoing/ (score distributions, DET curve, FMR/FNMR against the
threshold); the panels are scaled to a common height of 500 px and separated by 30 px of white.
Output: paper/figures/fvc_std_official.png.
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PANELS = ("fv_std_1_0_score_distributions.png", "fv_std_1_0_det.png", "fv_std_1_0_fmr_fnmr.png")
HEIGHT, GAP = 500, 30


def main() -> int:
    images = []
    for name in PANELS:
        im = Image.open(ROOT / "data" / "fvc_ongoing" / name).convert("RGB")
        width = round(im.width * HEIGHT / im.height)
        images.append(im if im.height == HEIGHT else im.resize((width, HEIGHT), Image.LANCZOS))
    canvas = Image.new("RGB", (sum(im.width for im in images) + GAP * (len(images) - 1), HEIGHT), "white")
    x = 0
    for im in images:
        canvas.paste(im, (x, 0))
        x += im.width + GAP
    out = ROOT / "paper" / "figures" / "fvc_std_official.png"
    canvas.save(out)
    print(out.relative_to(ROOT).as_posix())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

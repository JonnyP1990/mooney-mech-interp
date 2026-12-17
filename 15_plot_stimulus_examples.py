"""Example-stimulus figures: Figure 1 (intact) and the appendix figure (scrambled).

Writes paper/images/mooney_stim_a.png (fig:stimuli_examples) and
paper/images/mooney_stim_b.png (fig:stimuli_scrambled), same face and object in both.
Layout of each:
    row 1: face gray | face gray inverted | object gray | object gray inverted
    row 2: face Mooney | face Mooney inverted | object Mooney | object Mooney inverted

Panels are taken unchanged from the stimulus files that were shown to the model. By default each
panel is labelled with the model's P(face) (normalised over the face/object answers), read from
experiment_results/example_stimuli_pface.csv. FFHQ 45404 values come from the main extraction; the
cup (not in the main sample) was run with script 05's settings on 2026-12-17, a run that reproduced
the stored values of the face stimuli exactly.

Image rights:
    Face   FFHQ 45404 -- Flickr "9W6A4576" by BILL LIU (BillSofa), Public Domain Mark 1.0
           https://www.flickr.com/photos/123250024@N05/29766758948/
           (Alternatives considered, all CC0: 45224 -- lowest inverted-Mooney P(face), 0.47 -- 45111, 03468.)
    Object Dollar Street cups_006 (original id 5313c61e5a0b9ceec7f961cea430cf7f9ff306e0),
           Gapminder, CC BY 4.0 -- credit required.
Licences for every face stimulus: experiment_results/ffhq_stimulus_licences.csv.

Usage:
    python 15_plot_stimulus_examples.py
    python 15_plot_stimulus_examples.py --no-labels  # without P(face) beneath each panel
    python 15_plot_stimulus_examples.py --face 45224 --out-dir output/fig1_candidates/45224
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

STIM_DIR = Path("mooney_stimuli")
PANEL = 256      # native stimulus resolution
GAP = 18         # white space between panels (px)
MARGIN = 4       # white border (px)
PFACE_CSV = Path("experiment_results/example_stimuli_pface.csv")
FONT = "arial.ttf"   # matches the Arial used in the other paper figures
FONT_PX = 36         # ~8 pt when the 1086-px-wide figure is printed at full column width
LABEL_H = 46         # extra height below each row for its labels (px), at FONT_PX


def load(folder: str, name: str) -> Image.Image:
    """Load a stimulus variant; faces are .png, Dollar Street objects .jpg."""
    for ext in (".png", ".jpg"):
        p = STIM_DIR / folder / f"{name}{ext}"
        if p.exists():
            img = Image.open(p).convert("L")
            return img if img.size == (PANEL, PANEL) else img.resize((PANEL, PANEL), Image.LANCZOS)
    raise FileNotFoundError(f"{STIM_DIR / folder / name}.(png|jpg)")


def make_figure(face: str, obj: str, prefix: str, labels: dict | None = None,
                font_scale: float = 1.0) -> Image.Image:
    """2x4 grid; prefix "" for intact stimuli, "scrambled_" for scrambled ones.
    In the stimulus set "flipped" = inverted Mooney, "flipped_gray" = inverted greyscale."""
    grid = [
        [(face, f"{prefix}gray"), (face, f"{prefix}flipped_gray"), (obj, f"{prefix}gray"), (obj, f"{prefix}flipped_gray")],
        [(face, prefix.rstrip("_") or "mooney"), (face, f"{prefix}flipped"), (obj, prefix.rstrip("_") or "mooney"), (obj, f"{prefix}flipped")],
    ]
    n_rows, n_cols = len(grid), len(grid[0])
    label_h = round(LABEL_H * font_scale)
    row_h = PANEL + (label_h if labels else 0)
    w = 2 * MARGIN + n_cols * PANEL + (n_cols - 1) * GAP
    h = 2 * MARGIN + n_rows * row_h + (n_rows - 1) * GAP
    fig = Image.new("L", (w, h), 255)
    draw = ImageDraw.Draw(fig)
    font = ImageFont.truetype(FONT, round(FONT_PX * font_scale)) if labels else None
    for r, row in enumerate(grid):
        for c, (folder, name) in enumerate(row):
            x, y = MARGIN + c * (PANEL + GAP), MARGIN + r * (row_h + GAP)
            fig.paste(load(folder, name), (x, y))
            if labels:
                text = f"{labels[(folder, name)]:.2f}"
                draw.text((x + PANEL / 2, y + PANEL + label_h / 2), text, fill=0, font=font, anchor="mm")
    return fig


def load_labels() -> dict:
    """(folder, variant) -> P(face), normalised over the face/object answers."""
    df = pd.read_csv(PFACE_CSV, dtype={"folder": str})
    return {(r.folder, r.variant): r.p_face for r in df.itertuples()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--face", default="45404", help="FFHQ base-image folder (default: 45404, public domain)")
    ap.add_argument("--object", default="cups_006", help="Dollar Street base-image folder")
    ap.add_argument("--out-dir", default="paper/images")
    ap.add_argument("--no-labels", action="store_true",
                    help=f"omit the P(face) values beneath each panel (read from {PFACE_CSV})")
    args = ap.parse_args()
    labels = None if args.no_labels else load_labels()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Scale labels so both figures print them at ~8 pt. Figure 1 is 0.95\linewidth in a
    # two-column page (column ~3.18 in -> 3.02 in); the appendix is \onecolumn, so the
    # scrambled figure's 0.6\linewidth is 0.6 x 6.5 in = 3.9 in.
    fig1_in, figs_in = 0.95 * (6.5 - 10 / 72.27) / 2, 0.6 * 6.5
    for prefix, fname, font_scale in [("", "mooney_stim_a.png", 1.0),
                                      ("scrambled_", "mooney_stim_b.png", fig1_in / figs_in)]:
        fig = make_figure(args.face, args.object, prefix, labels, font_scale)
        fig.save(out_dir / fname, dpi=(300, 300))
        print(f"Saved {out_dir / fname} ({fig.width}x{fig.height})")


if __name__ == "__main__":
    main()

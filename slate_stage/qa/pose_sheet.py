"""Labelled pose-sheet grids and a 360 px-wide phone sheet (Pillow only).

Used by ``blender/rigs/pose_sheet.py`` after rendering and rebuildable from
committed sheets with::

    python -m slate_stage.qa.pose_sheet out/rigs

All inputs are rendered PNGs; no source art is committed.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

CAPTION_H = 40
PHONE_WIDTH = 360
BACKGROUND = (12, 12, 14, 255)


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # older Pillow
        return ImageFont.load_default()


def build_pose_sheet(
    entries: list[tuple[str, Path]],
    out_path: Path,
    *,
    cols: int = 3,
    cell_width: int = 360,
) -> Path:
    """Build a labelled grid. Cells keep the rendered alpha PNG's aspect."""
    if not entries:
        raise ValueError("no renders to put on the pose sheet")
    if cols < 1 or cell_width < 1:
        raise ValueError("cols and cell_width must be positive")
    with Image.open(entries[0][1]) as first:
        cell_h = round(cell_width * first.height / first.width)
    rows = -(-len(entries) // cols)
    sheet = Image.new("RGBA", (cols * cell_width, rows * (cell_h + CAPTION_H)), BACKGROUND)
    draw = ImageDraw.Draw(sheet)
    font = _font(24)
    for index in range(len(entries), rows * cols):
        x, y = (index % cols) * cell_width, (index // cols) * (cell_h + CAPTION_H)
        draw.rectangle([x, y, x + cell_width - 1, y + cell_h + CAPTION_H - 1], fill=BACKGROUND)
        draw.text(
            (x + cell_width // 2, y + cell_h // 2),
            "PADDING CELL",
            fill=(110, 110, 118, 255),
            font=font,
            anchor="mm",
        )
    for index, (label, path) in enumerate(entries):
        x, y = (index % cols) * cell_width, (index // cols) * (cell_h + CAPTION_H)
        with Image.open(path) as image:
            thumb = image.convert("RGBA").resize((cell_width, cell_h))
        sheet.alpha_composite(thumb, (x, y))
        draw.rectangle(
            [x, y + cell_h, x + cell_width - 1, y + cell_h + CAPTION_H - 1], fill=(0, 0, 0, 255)
        )
        draw.text((x + 8, y + cell_h + 4), label[:34], fill=(255, 255, 255, 255), font=font)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
    return out_path


def build_phone_sheet(
    entries: list[tuple[str, Path]],
    out_path: Path,
    *,
    width: int = PHONE_WIDTH,
) -> Path:
    """Stack rig pose sheets into one phone-legible (360 px-wide) sheet."""
    if not entries:
        raise ValueError("no pose sheets for the phone sheet")
    tiles = []
    for label, path in entries:
        with Image.open(path) as image:
            scaled_h = round(image.height * width / image.width)
            tiles.append((label, image.convert("RGBA").resize((width, scaled_h))))
    total_h = sum(image.height + CAPTION_H for _, image in tiles)
    sheet = Image.new("RGBA", (width, total_h), BACKGROUND)
    draw = ImageDraw.Draw(sheet)
    font = _font(26)
    y = 0
    for label, image in tiles:
        sheet.alpha_composite(image, (0, y))
        y += image.height
        draw.rectangle([0, y, width - 1, y + CAPTION_H - 1], fill=(0, 0, 0, 255))
        draw.text((8, y + 2), label, fill=(255, 255, 255, 255), font=font)
        y += CAPTION_H
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
    return out_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Rebuild a phone sheet from pose sheets")
    parser.add_argument("render_dir", type=Path, help="out/rigs directory")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    entries = [
        (rig, args.render_dir / f"{slug}_poses.png")
        for rig, slug in (("Nine", "nine"), ("Ferrum", "ferrum"))
        if (args.render_dir / f"{slug}_poses.png").is_file()
    ]
    if not entries:
        print(f"input error: no *_poses.png in {args.render_dir}", file=sys.stderr)
        return 2
    out = args.out or args.render_dir / "phone_poses.png"
    print(build_phone_sheet(entries, out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

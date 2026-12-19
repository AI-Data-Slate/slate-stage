"""Generic side-by-side ``LEFT | RIGHT`` pair sheet (pure Python + Pillow, no bpy).

    python -m slate_stage.qa.pair_sheet --left A.png [B.png ...] --right A2.png [B2.png ...] \\
        [--labels L1 ...] --out sheet.png [--cell WxH] [--score]
    python -m slate_stage.qa.pair_sheet --left-dir DIR_A --right-dir DIR_B --out sheet.png

Use it for ``target | render`` or ``prev | curr`` review sheets. Each input pair becomes one row
with a phone-legible caption strip above it (``left_label | right_label``). A ``--labels`` entry
is one per row: ``"left|right"`` sets both captions, a bare label becomes ``"<label> L"`` /
``"<label> R"``; without labels the file stems are used. ``--score`` appends luma-plane SSIM and
the mean-luma ratio (right / left) to the right caption, computed with ``qa.ssim`` and
``qa.plate_parity`` at 480x270.

Directories are matched by sorted filename order (index by index). The sheet is written to a
temp file next to ``--out`` and renamed into place. Exit 0 on success, 2 on a usage error,
mismatched counts, a missing or unreadable image, or invalid dimensions.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from slate_stage.qa.plate_parity import CELL as SCORE_CELL
from slate_stage.qa.plate_parity import luma_plane, mean_luma
from slate_stage.qa.ssim import UsageError, ssim_luma

DEFAULT_CELL = (480, 270)
MIN_CELL, MAX_CELL = 16, 4096
IMAGE_EXTS = {".png", ".jpg", ".jpeg"}
FORMATS = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG"}
BG = (0, 0, 0)
INK = (255, 255, 255)


def parse_cell(text: str) -> tuple[int, int]:
    """``WxH`` with both sides in [16, 4096]."""
    try:
        w, h = (int(p) for p in text.lower().split("x"))
    except ValueError as exc:
        raise UsageError(f"bad --cell {text!r}; expected WxH") from exc
    if not (MIN_CELL <= w <= MAX_CELL and MIN_CELL <= h <= MAX_CELL):
        raise UsageError(f"bad --cell {text!r}; each side must be {MIN_CELL}..{MAX_CELL}")
    return w, h


def open_rgb(path: Path) -> Image.Image:
    try:
        with Image.open(path) as img:
            out = img.convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise UsageError(f"cannot read {path}: {exc}") from exc
    if out.width < 1 or out.height < 1:
        raise UsageError(f"invalid dimensions in {path}")
    return out


def list_dir(path: Path) -> list[Path]:
    if not path.is_dir():
        raise UsageError(f"not a directory: {path}")
    files = sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if not files:
        raise UsageError(f"no images in {path}")
    return files


def _contain(img: Image.Image, size: tuple[int, int]) -> Image.Image:
    """Aspect-preserving fit centred on a black cell."""
    k = min(size[0] / img.width, size[1] / img.height)
    w, h = max(1, round(img.width * k)), max(1, round(img.height * k))
    cell = Image.new("RGB", size, BG)
    scaled = img.resize((w, h), Image.Resampling.LANCZOS)
    cell.paste(scaled, ((size[0] - w) // 2, (size[1] - h) // 2))
    return cell


def score_pair(left: Image.Image, right: Image.Image) -> tuple[float, float | None]:
    """``(ssim, mean-luma ratio right/left)``; the ratio is ``None`` for an all-black left."""
    a = luma_plane(left.resize(SCORE_CELL, Image.Resampling.LANCZOS))
    b = luma_plane(right.resize(SCORE_CELL, Image.Resampling.LANCZOS))
    base = mean_luma(a)
    ratio = mean_luma(b) / base if base > 0 else None
    value = ssim_luma(a, b)
    if not math.isfinite(value) or (ratio is not None and not math.isfinite(ratio)):
        raise UsageError("non-finite SSIM or luma ratio")
    return value, ratio


def row_captions(labels: list[str] | None, i: int, left: Path, right: Path) -> tuple[str, str]:
    if not labels:
        return left.stem, right.stem
    label = labels[i]
    if "|" in label:
        a, b = label.split("|", 1)
        return a.strip(), b.strip()
    return f"{label} L", f"{label} R"


def build_row(
    left: Image.Image,
    right: Image.Image,
    cell: tuple[int, int],
    captions: tuple[str, str],
    score: tuple[float, float | None] | None = None,
) -> Image.Image:
    strip = max(24, cell[1] // 10)
    font = ImageFont.load_default(size=max(10, strip - 10))
    row = Image.new("RGB", (cell[0] * 2, cell[1] + strip), BG)
    row.paste(_contain(left, cell), (0, strip))
    row.paste(_contain(right, cell), (cell[0], strip))
    draw = ImageDraw.Draw(row)
    right_cap = captions[1]
    if score is not None:
        ratio = "n/a" if score[1] is None else f"{score[1]:.2f}"
        right_cap = f"{right_cap}  ssim {score[0]:.3f} luma {ratio}"
    draw.text((6, 4), captions[0], fill=INK, font=font)
    draw.text((cell[0] + 6, 4), right_cap, fill=INK, font=font)
    draw.line((cell[0], 0, cell[0], row.height), fill=(90, 90, 90), width=1)
    return row


def build_sheet(
    lefts: list[Path],
    rights: list[Path],
    labels: list[str] | None = None,
    cell: tuple[int, int] = DEFAULT_CELL,
    score: bool = False,
) -> Image.Image:
    if not lefts or len(lefts) != len(rights):
        raise UsageError(f"left/right counts differ or are empty: {len(lefts)} vs {len(rights)}")
    if labels and len(labels) != len(lefts):
        raise UsageError(f"--labels count {len(labels)} != pair count {len(lefts)}")
    rows = []
    for i, (lp, rp) in enumerate(zip(lefts, rights, strict=True)):
        left, right = open_rgb(lp), open_rgb(rp)
        pair_score = score_pair(left, right) if score else None
        rows.append(build_row(left, right, cell, row_captions(labels, i, lp, rp), pair_score))
    sheet = Image.new("RGB", (rows[0].width, sum(r.height for r in rows)), BG)
    y = 0
    for r in rows:
        sheet.paste(r, (0, y))
        y += r.height
    return sheet


def write_atomic(image: Image.Image, out: Path) -> None:
    fmt = FORMATS.get(out.suffix.lower())
    if fmt is None:
        raise UsageError(f"--out must end in .png, .jpg or .jpeg: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{out.name}.", suffix=".tmp", dir=out.parent)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            image.save(fh, format=fmt, **({"quality": 92} if fmt == "JPEG" else {}))
        os.replace(tmp, out)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def resolve_inputs(args: argparse.Namespace) -> tuple[list[Path], list[Path]]:
    if bool(args.left) == bool(args.left_dir) or bool(args.right) == bool(args.right_dir):
        raise UsageError("give exactly one of --left/--left-dir and one of --right/--right-dir")
    lefts = list_dir(args.left_dir) if args.left_dir else list(args.left)
    rights = list_dir(args.right_dir) if args.right_dir else list(args.right)
    return lefts, rights


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="slate_stage.qa.pair_sheet", description=__doc__)
    parser.add_argument("--left", nargs="+", type=Path)
    parser.add_argument("--right", nargs="+", type=Path)
    parser.add_argument("--left-dir", type=Path)
    parser.add_argument("--right-dir", type=Path)
    parser.add_argument("--labels", nargs="+")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--cell", default="480x270")
    parser.add_argument("--score", action="store_true")
    try:
        args = parser.parse_args(argv)
    except SystemExit:
        return 2
    try:
        cell = parse_cell(args.cell)
        lefts, rights = resolve_inputs(args)
        sheet = build_sheet(lefts, rights, args.labels, cell, args.score)
        write_atomic(sheet, args.out)
    except (UsageError, OSError) as exc:
        print(f"pair_sheet: {exc}", file=sys.stderr)
        return 2
    print(f"pair_sheet wrote {args.out} rows={len(lefts)} size={sheet.width}x{sheet.height}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

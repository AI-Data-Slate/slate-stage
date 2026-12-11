"""RED tests for the elliptical skull alpha mask used by the Nine rig."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender"))

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def _rig():
    return json.loads((FIXTURES / "rig_R045.json").read_text(encoding="utf-8"))


def test_skull_mask_cuts_jaw_ellipse_and_keeps_scroll(tmp_path: Path):
    from rigs.nine import skull_masked_png

    rig = _rig()
    size = (100, 200)
    opaque = Image.new("RGBA", size, (200, 100, 50, 255))
    src = tmp_path / "R045.png"
    opaque.save(src)
    masked = skull_masked_png(src, rig, tmp_path / "masked.png", size)
    with Image.open(masked) as im:
        assert im.size == size
        cx = round(rig["regions"]["jaw"]["c"][0] / 100 * size[0])
        cy = round(rig["regions"]["jaw"]["c"][1] / 100 * size[1])
        assert im.getpixel((cx, cy))[3] == 0  # jaw interior removed
        # Waist/scroll starts at 51.03 %: below the ellipse it stays opaque.
        assert im.getpixel((cx, 180))[3] == 255
        assert im.getpixel((5, cy))[3] == 255  # outside ellipse on the left

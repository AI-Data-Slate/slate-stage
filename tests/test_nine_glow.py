"""RED tests for additive emission glow textures (no rectangular art patch)."""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender"))


def test_glow_png_is_radial_and_transparent_outside(tmp_path: Path):
    from rigs.nine import glow_png

    dest = glow_png(
        tmp_path / "glow.png",
        size=(100, 200),
        center=(50.0, 30.0),
        sigma=5.0,
        rgb=(1.0, 0.42, 0.14),
    )
    with Image.open(dest) as im:
        assert im.size == (100, 200)
        assert im.getpixel((50, 60))[3] > 200
        assert im.getpixel((5, 5))[3] == 0
        assert im.getpixel((50, 60))[0] > im.getpixel((50, 60))[2]


def test_glow_png_uv_crop_fades_to_zero_at_quad_edges(tmp_path: Path):
    from rigs.nine import glow_png

    dest = glow_png(
        tmp_path / "glow_crop.png",
        size=(200, 200),
        center=(50.0, 50.0),
        sigma=4.5,
        rgb=(1.0, 0.42, 0.14),
        uv_crop=(45.5, 45.5, 54.5, 54.5),
    )
    with Image.open(dest) as im:
        assert im.getpixel((100, 100))[3] > 200
        assert im.getpixel((91, 100))[3] == 0
        assert im.getpixel((109, 100))[3] == 0
        assert im.getpixel((100, 91))[3] == 0
        assert im.getpixel((100, 109))[3] == 0

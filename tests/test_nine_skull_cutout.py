"""Regression: live skull/jaw/scroll masks partition the frame exactly."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image, ImageChops

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender"))

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def _rig():
    return json.loads((FIXTURES / "rig_R045.json").read_text(encoding="utf-8"))


def test_masks_partition_source_alpha(tmp_path):
    from rigs.nine import (
        jaw_masked_png,
        scroll_masked_png,
        skull_masked_png,
    )

    from slate_stage.rigs.nine_layout import layout_for_rig

    rig = _rig()
    size = (100, 200)
    layout = layout_for_rig(rig, size)
    src = tmp_path / "R045.png"
    Image.new("RGBA", size, (200, 100, 50, 255)).save(src)
    jaw = jaw_masked_png(src, rig, tmp_path / "jaw.png", size)
    skull = skull_masked_png(src, rig, tmp_path / "skull.png", size)
    scroll = scroll_masked_png(src, rig, tmp_path / "scroll.png", size)
    with Image.open(skull) as a, Image.open(jaw) as b, Image.open(scroll) as c:
        alpha = ImageChops.lighter(
            ImageChops.lighter(a.getchannel("A"), b.getchannel("A")),
            c.getchannel("A"),
        )
    assert alpha.getextrema() == (255, 255), "live masks leave a hole"
    assert layout.jaw_card.uv_crop[3] <= layout.scroll_card.uv_crop[1]

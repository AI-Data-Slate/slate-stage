"""Nine jaw ``cut``: fixed upper teeth + dark mouth fill in the moving jaw layer.

The warp rig's ``cut`` block makes the upper teeth a fixed overlay while the
paint under the bite seam drops. The card port ignored it, so both tooth rows
moved together and the mouth never opened.
"""
from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender"))

SIZE = (100, 200)
SEAM_Y = 90
CUT = {
    "x": [40.0, 80.0],
    "search_y": [40.0, 50.0],  # rows 80..100 of 200
    "up": 5.0,  # 10 px band above the seam
    "fill": [0.05, 0.028, 0.022],
    "follow": True,
}


def _src() -> Image.Image:
    image = Image.new("RGBA", SIZE, (220, 210, 190, 255))
    for x in range(SIZE[0]):
        image.putpixel((x, SEAM_Y), (10, 10, 10, 255))  # the bite line
    return image


def test_cut_masks_keep_upper_teeth_and_fill_above_seam():
    from slate_stage.rigs.jaw_cut import jaw_cut_masks

    keep, fill = jaw_cut_masks(_src(), CUT)
    assert keep.size == SIZE and fill.size == SIZE
    assert keep.getpixel((60, 85)) > 200  # upper teeth stay fixed
    assert keep.getpixel((60, 82)) > 150  # still fixed near the top of the band
    assert keep.getpixel((60, 95)) == 0  # below the seam is the free jaw
    assert keep.getpixel((10, 85)) == 0  # outside the cut x range
    assert fill.getpixel((60, 88)) > 200  # dark mouth right above the seam
    assert fill.getpixel((60, 82)) == 0  # fill dies out toward the teeth tops
    assert fill.getpixel((60, 95)) == 0


def test_cut_masks_find_the_seam_row_by_darkest_row():
    from slate_stage.rigs.jaw_cut import seam_rows

    rows = seam_rows(_src(), CUT)
    assert set(rows.values()) == {SEAM_Y}
    assert min(rows) >= 40 and max(rows) <= 80


def test_cut_pngs_split_teeth_from_jaw(tmp_path):
    from slate_stage.rigs.jaw_cut import jaw_cut_pngs

    rig = {"cut": CUT}
    jaw_in = tmp_path / "jaw.png"
    src = _src()
    src.save(jaw_in)
    jaw_out, teeth = jaw_cut_pngs(src, jaw_in, rig, tmp_path)
    with Image.open(jaw_out) as jaw, Image.open(teeth) as up:
        assert jaw.getpixel((60, 85))[3] == 0  # teeth moved to the fixed card
        assert jaw.getpixel((60, 95))[3] == 255  # jaw body untouched
        assert up.getpixel((60, 85))[3] > 200
        assert up.getpixel((60, 95))[3] == 0


def test_cut_disabled_by_default(monkeypatch):
    from slate_stage.rigs.jaw_cut import jaw_cut_enabled

    monkeypatch.delenv("SLATE_NINE_JAW_CUT", raising=False)
    assert jaw_cut_enabled({"cut": CUT}) is False
    monkeypatch.setenv("SLATE_NINE_JAW_CUT", "1")
    assert jaw_cut_enabled({"cut": CUT}) is True
    assert jaw_cut_enabled({}) is False  # no cut block, nothing to do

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
    assert fill.getpixel((60, 82)) > 200  # dark to the top of the ``up`` band
    assert fill.getpixel((60, 70)) == 0  # but not above it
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
        assert jaw.getpixel((60, 70))[3] == 0  # paint above the teeth is fixed
        assert jaw.getpixel((60, 88))[3] == 255  # dark mouth fill rides the jaw
        assert jaw.getpixel((60, 95))[3] == 255  # jaw body untouched
        assert up.getpixel((60, 85))[3] > 200
        assert up.getpixel((60, 95))[3] == 0


def test_cut_enabled_by_default_with_overrides(monkeypatch):
    from slate_stage.rigs.jaw_cut import jaw_cut_enabled

    monkeypatch.delenv("SLATE_NINE_JAW_CUT", raising=False)
    assert jaw_cut_enabled({"cut": CUT}) is True  # default on
    assert jaw_cut_enabled({}) is False  # no cut block, nothing to do
    assert jaw_cut_enabled({"cut": CUT, "jaw_cut": False}) is False  # rig opt-out
    monkeypatch.setenv("SLATE_NINE_JAW_CUT", "0")
    assert jaw_cut_enabled({"cut": CUT}) is False  # env kill switch
    monkeypatch.setenv("SLATE_NINE_JAW_CUT", "1")
    assert jaw_cut_enabled({"cut": CUT, "jaw_cut": False}) is True  # env forces on
    assert jaw_cut_enabled({}) is False


def _gradient_src() -> Image.Image:
    """Source whose every row has a unique colour so slid pixels are detectable."""
    image = Image.new("RGBA", SIZE, (0, 0, 0, 255))
    for y in range(SIZE[1]):
        for x in range(SIZE[0]):
            image.putpixel((x, y), (y, 200, 100, 255))
    for x in range(SIZE[0]):
        image.putpixel((x, SEAM_Y), (10, 10, 10, 255))  # the bite line
    return image


def _composite(src, rig, tmp_path, shift):
    from slate_stage.rigs.jaw_cut import jaw_cut_pngs

    jaw_in = tmp_path / "jaw.png"
    src.save(jaw_in)
    jaw_out, teeth_out = jaw_cut_pngs(src, jaw_in, rig, tmp_path)
    out = Image.new("RGBA", src.size, (0, 0, 0, 255))
    with Image.open(jaw_out) as jaw, Image.open(teeth_out) as teeth:
        moved = Image.new("RGBA", src.size, (0, 0, 0, 0))
        moved.paste(jaw, (0, shift))
        out.alpha_composite(moved)
        out.alpha_composite(teeth)
    return out


def test_open_jaw_slides_no_paint_over_the_fixed_teeth(tmp_path):
    """Composited open pose: rows above the seam stay put (no tan band)."""
    rig = {"cut": CUT}
    src = _gradient_src()
    shift = 4  # jaw opens 4 px; the dark fill is 5 px tall
    out = _composite(src, rig, tmp_path, shift)
    for x in (50, 60, 70):
        for y in range(0, SEAM_Y - 1):  # everything above the bite seam
            assert out.getpixel((x, y))[:3] == src.getpixel((x, y))[:3], (x, y)


def test_open_jaw_shows_dark_mouth_then_lower_teeth(tmp_path):
    rig = {"cut": CUT}
    src = _gradient_src()
    shift = 4
    out = _composite(src, rig, tmp_path, shift)
    dark = tuple(round(255 * c) for c in CUT["fill"])
    for y in range(SEAM_Y + 1, SEAM_Y + shift):  # the gap is the dark mouth
        r, g, b, _ = out.getpixel((60, y))
        assert max(abs(r - dark[0]), abs(g - dark[1]), abs(b - dark[2])) < 12, y
    for y in range(SEAM_Y + shift + 2, SEAM_Y + 20):  # lower teeth moved down
        assert out.getpixel((60, y))[:3] == src.getpixel((60, y - shift))[:3], y


def test_wide_open_gap_is_fully_dark_to_the_top_of_the_band(tmp_path):
    """A gap as tall as ``up`` (real: ~28px open vs a ~20px fill) stays dark.

    The fill used to fade out at 0.5-0.7 of ``up``; the jaw rows exposed past
    that were raw skull paint (a flat grey strip across the open mouth).
    """
    rig = {"cut": CUT}
    src = _gradient_src()
    shift = 9  # band is 10 px
    out = _composite(src, rig, tmp_path, shift)
    dark = tuple(round(255 * c) for c in CUT["fill"])
    for x in (50, 60, 70):
        for y in range(SEAM_Y + 2, SEAM_Y + shift):
            r, g, b, _ = out.getpixel((x, y))
            assert max(abs(r - dark[0]), abs(g - dark[1]), abs(b - dark[2])) < 12, (x, y)


def test_fill_does_not_depend_on_the_jaw_cards_own_alpha(tmp_path):
    """Where the jaw card is empty (clipped by the front line) the gap is dark.

    The fill used to ride on the card's alpha, so columns the jaw mask had
    cleared let the skull behind show through as a rectangular patch.
    """
    from slate_stage.rigs.jaw_cut import jaw_cut_pngs

    rig = {"cut": CUT}
    src = _gradient_src()
    clipped = src.copy()
    for x in range(65, SIZE[0]):  # jaw mask cleared in the front columns
        for y in range(SIZE[1]):
            clipped.putpixel((x, y), (0, 0, 0, 0))
    jaw_in = tmp_path / "jaw.png"
    clipped.save(jaw_in)
    jaw_out, _ = jaw_cut_pngs(src, jaw_in, rig, tmp_path)
    with Image.open(jaw_out) as jaw:
        assert jaw.getpixel((72, SEAM_Y - 3))[3] > 200


def test_fill_never_spills_outside_the_skull_silhouette(tmp_path):
    """Where the source art is transparent the mouth fill must be too."""
    from slate_stage.rigs.jaw_cut import jaw_cut_pngs

    rig = {"cut": CUT}
    src = _gradient_src()
    for x in range(66, SIZE[0]):  # skull ends here; the rest is background
        for y in range(SIZE[1]):
            src.putpixel((x, y), (0, 0, 0, 0))
    jaw_in = tmp_path / "jaw.png"
    src.save(jaw_in)
    jaw_out, _ = jaw_cut_pngs(src, jaw_in, rig, tmp_path)
    with Image.open(jaw_out) as jaw:
        for x in (68, 72):
            assert jaw.getpixel((x, SEAM_Y - 3))[3] == 0, x


def test_closed_jaw_composite_matches_the_source(tmp_path):
    rig = {"cut": CUT}
    src = _gradient_src()
    out = _composite(src, rig, tmp_path, 0)
    for y in range(0, SIZE[1], 3):
        got, want = out.getpixel((60, y))[:3], src.getpixel((60, y))[:3]
        # seam row is dark either way
        assert max(abs(a - b) for a, b in zip(got, want, strict=True)) <= 3, y

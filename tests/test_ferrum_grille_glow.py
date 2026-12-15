"""RED: Ferrum's amber speaker grille must visibly light up on speech (GQ rework)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

WORKTREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKTREE / "blender"))
sys.path.insert(0, str(WORKTREE / "tests"))

from test_ferrum_review_fixes import FakeOverlay, FakeRoot  # noqa: E402

W, H = 200, 100
# Grille box in rig percent: x 25..75, y 20..80 -> px x 50..150, y 20..80
RIG = {"boxes": {"grille": [25.0, 20.0, 75.0, 80.0]}}


def _slatted_png(path: Path) -> Path:
    from PIL import Image

    img = Image.new("RGBA", (W, H), (200, 140, 60, 255))  # bright bronze
    px = img.load()
    for y in range(20, 80):
        if (y // 4) % 2 == 1:  # dark slat gaps, 4px bands
            for x in range(W):
                px[x, y] = (10, 6, 4, 255)
    img.save(path)
    return path


def test_grille_layer_is_amber_gaps_only_inside_box(tmp_path):
    from PIL import Image
    from rigs import ferrum

    src = _slatted_png(tmp_path / "ferrum.png")
    out = ferrum._grille_layer(src, RIG)
    assert out == tmp_path / "ferrum_grille.png"
    with Image.open(out) as image:
        layer = image.convert("RGBA")
    assert layer.size == (W, H)
    alpha = layer.getchannel("A")
    # zero outside the box (even over dark pixels at y 20..80 but x outside)
    assert alpha.getpixel((10, 22)) == 0
    assert alpha.getpixel((190, 22)) == 0
    assert alpha.getpixel((100, 5)) == 0
    assert alpha.getpixel((100, 95)) == 0
    # dark gap (y 52..55) brighter than bronze slat (y 48..51) at the centre
    gap, slat = alpha.getpixel((100, 54)), alpha.getpixel((100, 49))
    assert gap > 100 and slat < gap // 4, (gap, slat)
    assert layer.getpixel((100, 54))[:3] == (255, 130, 20)
    # horizontal bell taper: edge of the box is dimmer than the centre
    assert alpha.getpixel((52, 54)) < alpha.getpixel((100, 54))


def test_grille_layer_respects_source_alpha(tmp_path):
    from PIL import Image
    from rigs import ferrum

    src = _slatted_png(tmp_path / "ferrum.png")
    with Image.open(src) as image:
        rgba = image.convert("RGBA")
    for x in range(90, 110):
        for y in range(H):
            rgba.putpixel((x, y), rgba.getpixel((x, y))[:3] + (0,))
    rgba.save(src)
    with Image.open(ferrum._grille_layer(src, RIG)) as image:
        alpha = image.getchannel("A")
    assert alpha.getpixel((100, 54)) == 0


def test_grille_card_sits_ahead_of_head_toward_camera():
    from rigs import ferrum

    depth = ferrum._CARD_DEPTH_Y
    assert depth["grille"] < 0.0
    assert depth["monocle_iris"] == -0.00025 and depth["monocle_lid"] == -0.00050


class _Sock:
    def __init__(self):
        self.default_value = 0.0
        self.keyed: list[tuple[int, float]] = []

    def keyframe_insert(self, data_path, frame):
        self.keyed.append((frame, self.default_value))


class _Principled:
    def __init__(self):
        self.inputs = {"Emission Strength": _Sock()}


class _Mat:
    use_nodes = True

    def __init__(self):
        self.principled = _Principled()

        class Tree:
            pass

        self.node_tree = Tree()
        self.node_tree.nodes = {"Principled BSDF": self.principled}


def _overlay(name, channel):
    ov = FakeOverlay(name, channel)
    mat = _Mat()
    ov.data.materials = [mat]
    return ov, mat.principled.inputs["Emission Strength"]


def test_grille_emission_is_dark_at_rest_and_boosted_on_speech(monkeypatch):
    from rigs import ferrum

    ov, sock = _overlay("grille", "grille")
    root = FakeRoot({})
    root["ferrum_overlay_names"] = ["grille"]
    monkeypatch.setattr(ferrum, "_bpy_objects", lambda: {"grille": ov})
    ferrum._key_emission(root, "grille", [(1, 0.0), (2, 0.46)])
    keyed = dict(sock.keyed)
    assert keyed[1] == 0.0
    assert keyed[2] == pytest.approx(0.46 * ferrum.GRILLE_EMISSION_GAIN)
    assert keyed[2] > 0.46 * 4


def test_iris_emission_unscaled(monkeypatch):
    from rigs import ferrum

    ov, sock = _overlay("iris", "monocle_iris")
    root = FakeRoot({})
    root["ferrum_overlay_names"] = ["iris"]
    monkeypatch.setattr(ferrum, "_bpy_objects", lambda: {"iris": ov})
    ferrum._key_emission(root, "monocle_iris", [(1, 0.7)])
    assert dict(sock.keyed)[1] == pytest.approx(0.7)


# --- registered bottom-up reveal (review round 1) ---------------------------


@pytest.mark.parametrize("fixture", ["ferrum_rig_staff.json", "ferrum_rig_nostaff.json"])
def test_grille_bands_tile_the_card_crop_without_gaps_bottom_up(fixture):
    import json

    from rigs import ferrum

    rig = json.loads((WORKTREE / "tests" / "fixtures" / fixture).read_text("utf-8"))
    layout = ferrum.plan_layout(rig, "staff" if "nostaff" not in fixture else "nostaff")
    card = layout.card("grille")
    bands = ferrum._grille_bands(card, rig)
    assert len(bands) == ferrum.GRILLE_BANDS
    assert bands[0][0] == "grille" and [b[2] for b in bands] == list(range(len(bands)))
    cx0, cy0, cx1, cy1 = card.crop
    assert bands[0][1][3] == cy1 and bands[-1][1][1] == cy0  # margins covered
    for lower, upper in zip(bands, bands[1:], strict=False):
        assert upper[1][3] == pytest.approx(lower[1][1])  # contiguous, no overlap
        assert upper[1][1] < lower[1][1]  # later bands sit higher on the card
    assert all(b[1][0] == cx0 and b[1][2] == cx1 for b in bands)


def test_band_scale_reveals_from_the_bottom_with_partial_fill():
    from rigs import ferrum

    shown = lambda v: [k for k in range(ferrum.GRILLE_BANDS) if ferrum._band_scale(k, v) == 1.0]  # noqa: E731
    assert shown(0.0) == []  # zero fill: every band collapsed
    assert shown(0.46) == [0, 1, 2, 3, 4]
    assert shown(1.0) == list(range(ferrum.GRILLE_BANDS))


def test_band_overlay_scale_keeps_registration_instead_of_squashing(monkeypatch):
    from rigs import ferrum

    class Band(FakeOverlay):
        def get(self, key, default=None):
            if key == "ferrum_grille_band":
                return self.band
            return super().get(key, default)

    low, high = Band("g0", "grille"), Band("g9", "grille")
    low.band, high.band = 0, 9
    root = FakeRoot({})
    root["ferrum_overlay_names"] = ["g0", "g9"]
    monkeypatch.setattr(ferrum, "_bpy_objects", lambda: {"g0": low, "g9": high})
    ferrum._key_overlay_scale(root, "grille", [(1, 0.46)])
    assert low.scale == (1.0, 1.0, 1.0)  # shown at full height, not 0.46
    assert high.scale == (1.0, 1.0, 1e-4)
    ferrum._key_overlay_scale(root, "grille", [(2, 0.0)])
    assert low.scale == (1.0, 1.0, 1e-4)  # rest = fully hidden, no amber leak

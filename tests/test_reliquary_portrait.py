"""reliquary_portrait_v1: portrait math, registry art reuse, safe-zone fit, bpy-free import."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

from slate_stage.qa.gates import SHORTS_SAFE_MARGINS, safe_box
from slate_stage.sets import atmosphere_math as am
from slate_stage.sets import reliquary_math as rm

WORKTREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKTREE / "blender"))

from sets import registry  # noqa: E402


def test_portrait_crop_is_9x16_full_height_and_centred_on_the_glass():
    x0, y0, x1, y1 = rm.PORTRAIT_CROP
    assert (y0, y1) == (0.0, float(rm.FRAME_H))
    assert (x1 - x0) / (y1 - y0) == pytest.approx(9 / 16)
    assert (x0 + x1) / 2 == pytest.approx((rm.GLASS_BOX[0] + rm.GLASS_BOX[2]) / 2)


def test_portrait_frame_to_world_round_trips_the_wide_mapping():
    # portrait centre is the crop centre, so it lands on the wide-frame point of the crop centre
    cx = (rm.PORTRAIT_CROP[0] + rm.PORTRAIT_CROP[2]) / 2
    got = rm.portrait_frame_to_world(rm.PORTRAIT_W / 2, rm.PORTRAIT_H / 2, 0.6)
    assert got == pytest.approx(rm.frame_to_world(cx, rm.FRAME_H / 2, 0.6))
    assert rm.wide_to_portrait_world(100.0, 200.0, 0.6) == rm.frame_to_world(100.0, 200.0, 0.6)


def test_portrait_camera_matches_the_crop_optics():
    cam = rm.portrait_camera()
    assert cam["lens_mm"] == pytest.approx(
        rm.FOCAL_MM * rm.FRAME_W / (rm.PORTRAIT_CROP[2] - rm.PORTRAIT_CROP[0])
    )
    assert cam["shift"][1] == pytest.approx(0.0)
    assert cam["position"] == rm.STATION["position"]


def test_portrait_glass_sits_inside_the_shorts_safe_box_with_the_art_aspect():
    x0, y0, x1, y1 = rm.PORTRAIT_GLASS_BOX
    sx0, sy0, sx1, sy1 = safe_box(rm.PORTRAIT_W, rm.PORTRAIT_H, margins=SHORTS_SAFE_MARGINS)
    assert sx0 <= x0 and sy0 <= y0 and x1 <= sx1 and y1 <= sy1
    assert (x1 - x0) / (y1 - y0) == pytest.approx(852 / 712)
    r = rm.portrait_glass_rect_in_frame()
    assert r[0] <= x0 and r[1] <= y0 and r[2] >= x1 and r[3] >= y1


def test_portrait_glass_rect_world_is_ordered_at_glass_depth():
    rect = rm.portrait_glass_rect_world()
    assert rect["y"] == rm.GLASS_Y
    assert rect["x"][0] < rect["x"][1] and rect["z"][0] < rect["z"][1]


def test_portrait_layer_card_is_the_wide_card_plus_crop():
    card = rm.portrait_layer_card("wall")
    assert card["portrait_crop"] == rm.PORTRAIT_CROP
    assert {k: v for k, v in card.items() if k != "portrait_crop"} == rm.layer_card("wall")


def test_glass_pyramid_takes_a_rect_and_defaults_to_the_wide_glass():
    assert am.glass_pyramid() == am.glass_pyramid(rm.glass_rect_world())
    p = am.glass_pyramid(rm.portrait_glass_rect_world())
    assert p["x"][0] < p["x"][1] and p != am.glass_pyramid()


def test_registry_maps_portrait_to_reliquary_art_and_builder():
    assert registry.BUILDER_BY_SET["reliquary_portrait_v1"] == "sets.reliquary_portrait"
    assert registry.ART_REF_BY_SET == {"reliquary_portrait_v1": "reliquary_v1"}


def test_build_set_stages_art_from_the_referenced_set(monkeypatch, tmp_path):
    base = tmp_path / "reliquary_v1"
    (base / "layers").mkdir(parents=True)
    (base / "plate.png").write_bytes(b"x")
    for name in ("wall", "housing", "candles", "foreground"):
        (base / "layers" / f"{name}.png").write_bytes(b"x")
    seen = {}

    def builder(ctx):
        seen.update(ctx)
        return object()

    mod = types.ModuleType("sets.reliquary_portrait")
    mod.build = builder
    monkeypatch.setitem(sys.modules, "sets.reliquary_portrait", mod)
    monkeypatch.setenv("SLATE_SET_HOOKS", "off")
    setup = types.SimpleNamespace(set_ref="reliquary_portrait_v1")
    root = registry.build_set(None, setup, tmp_path, "show", {"art_root": tmp_path})
    assert root is not None
    assert seen["art_ref"] == "reliquary_v1" and seen["set_ref"] == "reliquary_portrait_v1"


def test_wide_set_ctx_is_unchanged(monkeypatch, tmp_path):
    seen = {}
    mod = types.ModuleType("sets.reliquary")
    mod.build = lambda ctx: seen.update(ctx) or object()
    monkeypatch.setitem(sys.modules, "sets.reliquary", mod)
    monkeypatch.setenv("SLATE_SET_HOOKS", "off")
    base = tmp_path / "reliquary_v1"
    (base / "layers").mkdir(parents=True)
    (base / "plate.png").write_bytes(b"x")
    for name in ("wall", "housing", "candles", "foreground"):
        (base / "layers" / f"{name}.png").write_bytes(b"x")
    setup = types.SimpleNamespace(set_ref="reliquary_v1")
    registry.build_set(None, setup, tmp_path, "show", {"art_root": tmp_path})
    assert seen["art_ref"] == "reliquary_v1"


def test_portrait_builder_imports_without_bpy_and_returns_none():
    from sets import reliquary_portrait

    assert reliquary_portrait.SET_REF == "reliquary_portrait_v1"
    assert reliquary_portrait.ART_REF == "reliquary_v1"
    assert reliquary_portrait.build({"art_root": ".", "opts": {}}) is None

"""The four reliquary set scenes match camera_for and frame the cast as documented."""

from __future__ import annotations

from pathlib import Path

import pytest

from slate_stage.camera_program import camera_state_at
from slate_stage.qa.geometry import actor_boxes
from slate_stage.sets import reliquary_math as rm
from slate_stage.validate import load_scene, validate_semantics  # noqa: I001

SCENES_DIR = Path(__file__).resolve().parents[1] / "scenes"
CAST = {
    "cog_wide": {"nine", "ferrum"},
    "cog_close": {"nine"},
    "cog_gap": {"nine"},
    "cog_feed": {"ferrum"},
}
FRAMING = {"cog_wide": "wide", "cog_close": "closeup", "cog_gap": "closeup", "cog_feed": "medium"}
W, H = 1920, 1080


def _load(cam: str):
    path = SCENES_DIR / f"set_reliquary_{cam}.yaml"
    scene, errors = load_scene(path)
    assert not errors, errors
    assert validate_semantics(scene, path) == []
    return scene


@pytest.mark.parametrize("cam", CAST)
def test_scene_matches_camera_for(cam):
    scene = _load(cam)
    want = rm.camera_for(cam)
    assert len(scene.setups) == 1
    s = scene.setups[0]
    assert s.id == cam and s.set_ref == "reliquary_v1"
    assert s.framing == FRAMING[cam]
    assert s.camera_fstop == 0.0
    assert s.camera_pos == pytest.approx(want["position"], abs=1e-4)
    assert s.camera_rotation == pytest.approx(want["rotation"], abs=1e-4)
    assert s.camera_lens_mm == pytest.approx(want["lens_mm"], abs=1e-4)
    assert s.camera_shift == pytest.approx(want["shift"], abs=1e-4)
    st = camera_state_at(scene, 1.0)
    assert st.lens_mm == pytest.approx(want["lens_mm"], abs=1e-4)


@pytest.mark.parametrize("cam", CAST)
def test_scene_contents(cam):
    scene = _load(cam)
    assert scene.meta.fps == 24
    assert tuple(scene.meta.resolution) == (W, H)
    assert {a.id for a in scene.cast} == CAST[cam]
    rigs = {a.id: (a.rig_ref, a.facing) for a in scene.cast}
    for actor, expect in {"nine": ("skull_mk3", "right"), "ferrum": ("adept_v3", "left")}.items():
        if actor in rigs:
            assert rigs[actor] == expect
    assert len(scene.beats) == len(CAST[cam])
    assert all((b.t_start, b.t_end) == (0.0, 4.0) for b in scene.beats)
    assert [(f.id, f.kind, f.t_start, f.t_end, f.intensity) for f in scene.fx] == [
        ("candles", "candle_flicker", 0.0, 4.0, 1.0),
        ("incense", "smoke", 0.0, 4.0, 1.0),
    ]
    assert scene.audio.cues_ref == "set_reliquary/cues.json"
    assert not (SCENES_DIR.parent / "scenes" / "audio" / "set_reliquary").exists()


@pytest.mark.parametrize("cam", ["cog_close", "cog_gap", "cog_feed"])
def test_punch_in_proxy_box_outside_frame(cam):
    boxes = actor_boxes(_load(cam), W, H)
    assert len(boxes) == 1
    b = boxes[0]
    assert b.x1 < 0 or b.x0 > W or b.y1 < 0 or b.y0 > H


def test_wide_boxes_inside_safe_area():
    boxes = {b.label: b for b in actor_boxes(_load("cog_wide"), W, H)}
    assert set(boxes) == {"nine", "ferrum"}
    for b in boxes.values():
        assert b.x0 >= 0.05 * W and b.x1 <= 0.95 * W
        assert b.y0 >= 0.05 * H and b.y1 <= 0.95 * H
    assert boxes["nine"].x0 == pytest.approx(127, abs=1)
    assert boxes["ferrum"].x1 == pytest.approx(1793, abs=1)

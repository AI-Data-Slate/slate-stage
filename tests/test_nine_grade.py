"""IX is graded apart from the warm set on cog_wide and cog_feed, and nowhere else."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender"))

import staging  # noqa: E402
from sets import chapel, nine_grade  # noqa: E402

from slate_stage.sets import chapel_math as cm  # noqa: E402
from slate_stage.sets import reliquary_math as rm  # noqa: E402

MECH = cm.MECHANICUS_SET


@pytest.mark.parametrize("camera", sorted(rm.BOXES))
def test_camera_is_recognised_by_its_optics(camera):
    cam = rm.camera_for(camera)
    assert cm.camera_for_optics(cam["lens_mm"], cam["shift"]) == camera
    assert cm.camera_for_optics(cam["lens_mm"] + 1.0, cam["shift"]) is None


def test_only_the_two_small_cameras_of_the_mechanicus_set_are_graded():
    assert set(cm.NINE_GRADES) == {"cog_wide", "cog_feed"}
    for camera in ("cog_close", "cog_gap", None):
        assert cm.nine_grade(MECH, camera) is None
    for camera in cm.NINE_GRADES:
        assert cm.nine_grade("reliquary_v1", camera) is None
        assert cm.nine_grade(None, camera) is None


def test_grade_values():
    wide, feed = cm.NINE_GRADES["cog_wide"], cm.NINE_GRADES["cog_feed"]
    assert (wide.key_gain, wide.rim_gain, wide.bone_range) == (10.0, 5.0, (0.0, 0.36))
    assert (feed.key_gain, feed.rim_gain, feed.bone_range) == (7.0, 5.0, (0.0, 0.34))
    for g in (wide, feed):
        assert (g.trim_gain, g.crown_gain, g.paint_mix) == (0.15, 0.42, 0.7)
        assert g.shade_opacity == 0.88
    assert (wide.optic_gain, feed.optic_gain) == (3.0, 5.0)
    assert (wide.shade_radius, feed.shade_radius) == ((0.85, 1.05), (0.95, 1.05))


@pytest.mark.parametrize("camera", sorted(cm.NINE_GRADES))
def test_bone_stays_warm_ivory(camera):
    """Same asset as on cog_close / cog_gap: a warm key and bone, never a blue cast."""
    grade = cm.NINE_GRADES[camera]
    for r, g, b in (grade.key_color, grade.bone_tint):
        assert r >= g >= b >= 0.6


@pytest.mark.parametrize("camera", ["cog_wide", "cog_feed"])
def test_shade_is_behind_ix_and_never_over_the_glass(camera):
    mark = rm.host_cast_marks_for(camera)["nine"]
    x, y, z = mark["position"]
    card = cm.nine_shade_card((x, y, z), mark["scale"], cm.NINE_GRADES[camera])
    x0, y0, x1, y1 = card["px"]
    assert x0 >= rm.GLASS_BOX[2]
    px = rm.FRAME_W / 2 + x / rm._px_to_m(y)
    py = rm.FRAME_H / 2 - (z - rm.STATION_Z) / rm._px_to_m(y)
    assert x0 < px < x1 and y0 < py < y1
    hosts = rm.host_cast_marks_for(camera).values()
    assert max(m["position"][1] for m in hosts) < card["center"][1]
    assert card["center"][1] < rm.LAYERS["candles"]


def _light(energy):
    data = types.SimpleNamespace(energy=energy, volume_factor=1.0, color=staging.KEY_COLOR)
    return types.SimpleNamespace(data=data)


@pytest.mark.parametrize(
    ("camera", "gain", "color"),
    [("cog_feed", 7.0, (1.0, 0.87, 0.70)), ("cog_gap", 12.0, staging.KEY_COLOR)],
)
def test_key_light_of_ix_changes_only_on_a_graded_camera(monkeypatch, camera, gain, color):
    lights = {f"HostKey_{a}": _light(staging.KEY_ENERGY) for a in ("nine", "ferrum")}
    objects = types.SimpleNamespace(get=lights.get)
    fake = types.SimpleNamespace(data=types.SimpleNamespace(objects=objects))
    monkeypatch.setattr(chapel, "bpy", fake)
    chapel._boost_host_lights(MECH, camera)
    assert lights["HostKey_nine"].data.energy == pytest.approx(staging.KEY_ENERGY * gain)
    assert lights["HostKey_nine"].data.color == color
    assert lights["HostKey_ferrum"].data.energy == pytest.approx(staging.KEY_ENERGY * 11)
    assert lights["HostKey_ferrum"].data.color == staging.KEY_COLOR


def test_apply_grades_only_ix_and_needs_a_grade(monkeypatch):
    def obj(name, rig=None, kind="MESH", children=()):
        o = types.SimpleNamespace(name=name, type=kind, children_recursive=list(children))
        o.get = {"slate_rig": rig}.get
        return o

    parts = [obj("nine_skull"), obj("nine_armature", kind="ARMATURE")]
    nine = obj("nine_root", cm.NINE_RIG, "EMPTY", parts)
    ferrum = obj("ferrum_root", "adept_v3", "EMPTY", [obj("ferrum_body")])
    scene = [ferrum, nine]
    monkeypatch.setattr(
        nine_grade, "bpy", types.SimpleNamespace(data=types.SimpleNamespace(objects=scene))
    )
    graded, shades = [], []
    monkeypatch.setattr(nine_grade, "_grade_card", lambda o, g: graded.append(o.name))
    monkeypatch.setattr(nine_grade, "_build_shade", lambda *a: shades.append(a[1].name))
    assert not nine_grade.apply(None, None, cm, None)
    assert nine_grade.apply(None, cm.NINE_GRADES["cog_wide"], cm, None)
    assert (graded, shades) == (["nine_skull"], ["nine_root"])
    scene.remove(nine)
    assert not nine_grade.apply(None, cm.NINE_GRADES["cog_wide"], cm, None)

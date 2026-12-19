"""Mechanicus view screen: pure-Python geometry/camera math and a bpy-free module import."""

from __future__ import annotations

import importlib
import math
import sys
from pathlib import Path

import pytest

from slate_stage.qa.geometry import camera_basis
from slate_stage.sets import mechanicus_screen_math as msm

WORKTREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKTREE / "blender"))


def test_contract_constants():
    assert msm.VARIANTS == ("reliquary", "compact")
    assert msm.DEFAULT_SCREEN_SIZES == {"reliquary": (1.60, 1.20), "compact": (1.08, 0.81)}
    assert msm.DEFAULT_DESK_Z == -1.06


def test_math_module_does_not_import_bpy():
    source = Path(msm.__file__).read_text()
    assert "import bpy" not in source and "bmesh" not in source


@pytest.mark.parametrize("variant", msm.VARIANTS)
def test_default_dimensions_nest_screen_bezel_armor(variant):
    d = msm.screen_dimensions(variant)
    w, h = msm.DEFAULT_SCREEN_SIZES[variant]
    assert (d.screen_w, d.screen_h) == (w, h)
    assert d.hw == pytest.approx(w / 2) and d.hh == pytest.approx(h / 2)
    # screen < brass bezel < gunmetal armor, on both axes
    assert d.hw < d.bezel_hw < d.hw_out
    assert d.hh < d.bezel_hh < d.hh_out
    assert d.ch_out > 0 and d.depth_housing > 0
    assert d.total_width >= 2 * d.hw_out
    assert d.total_height >= 2 * d.hh_out


def test_reliquary_reference_numbers():
    d = msm.screen_dimensions("reliquary")
    assert d.hw_out == pytest.approx(0.80 + 0.37)
    assert d.hh_out == pytest.approx(0.60 + 0.25)
    assert d.ch_out == pytest.approx(0.24)
    assert d.depth_housing == pytest.approx(0.48)
    assert d.bezel_hw == pytest.approx(0.80 + 0.148)


def test_compact_is_a_scaled_smaller_screen():
    big, small = msm.screen_dimensions("reliquary"), msm.screen_dimensions("compact")
    assert small.scale == pytest.approx(1.08 / 1.60)
    assert small.hw_out < big.hw_out and small.total_height < big.total_height


def test_custom_size_scales_extents():
    d = msm.screen_dimensions("reliquary", 3.2, 2.4)
    assert d.scale == pytest.approx(2.0)
    assert d.hw_out == pytest.approx(1.6 + 0.37 * 2.0)


def test_size_override_is_per_axis():
    d = msm.screen_dimensions("compact", screen_w=2.0)
    assert (d.screen_w, d.screen_h) == (2.0, 0.81)


@pytest.mark.parametrize("variant", ["", "hero", "Reliquary", None])
def test_unknown_variant_fails_closed(variant):
    with pytest.raises(ValueError, match="variant"):
        msm.screen_dimensions(variant)


@pytest.mark.parametrize("bad", [0, -1.0, math.nan, math.inf, True, "1.6"])
def test_non_positive_or_invalid_dimensions_fail_closed(bad):
    with pytest.raises(ValueError, match="screen_w"):
        msm.screen_dimensions("reliquary", screen_w=bad)
    with pytest.raises(ValueError, match="screen_h"):
        msm.screen_dimensions("reliquary", screen_h=bad)


def test_set_ref_maps_to_variant_and_unknown_fails():
    assert msm.variant_for_set_ref("mechanicus_screen_v1") == "reliquary"
    assert msm.variant_for_set_ref("mechanicus_screen_compact_v1") == "compact"
    with pytest.raises(ValueError, match="set_ref"):
        msm.variant_for_set_ref("reliquary_v1")


def test_camera_presets_and_shape():
    assert set(msm.CAMERA_PRESETS) == {
        "front", "three_quarter", "dialogue", "dual", "wide", "close", "gap", "feed",
    }  # fmt: skip
    for name in msm.CAMERA_PRESETS:
        cam = msm.camera_for(name)
        assert set(cam) == {"preset", "position", "target", "rotation", "lens_mm", "sensor_mm"}
        assert cam["preset"] == name and cam["sensor_mm"] == 36.0
        assert len(cam["position"]) == 3 and len(cam["target"]) == 3
        assert cam["position"][1] < cam["target"][1]  # looks towards +Y at a -Y facing screen


def test_front_and_dual_match_the_approved_framing():
    front = msm.camera_for("front")
    assert front["position"] == (0.0, -5.70, 0.02) and front["lens_mm"] == 45.0
    dual = msm.camera_for("dual")
    assert dual["position"] == (0.05, -6.30, 0.10) and dual["lens_mm"] == 42.0


def test_dialogue_has_four_percent_more_vertical_headroom():
    cam = msm.camera_for("dialogue")
    base_lens = 48.0
    # Same station as the approved grey-feed framing, a 4% wider field of view vertically.
    assert cam["position"] == (0.0, -5.05, 0.05)
    assert base_lens / cam["lens_mm"] == pytest.approx(1.04)
    # frame height per metre of distance is proportional to 1 / lens
    assert (1 / cam["lens_mm"]) / (1 / base_lens) == pytest.approx(1.04)


def test_camera_for_unknown_preset_fails_closed():
    with pytest.raises(ValueError, match="preset"):
        msm.camera_for("selfie")


def test_camera_for_returns_a_copy():
    msm.camera_for("front")["position"] = (9, 9, 9)
    assert msm.camera_for("front")["position"] == (0.0, -5.70, 0.02)


@pytest.mark.parametrize("rounded", [False, True])
@pytest.mark.parametrize("segs", [1, 4, 8])
def test_chamfer_ring_point_count_and_extent(rounded, segs):
    pts = msm.chamfer_rect_ring(0.8, 0.6, 0.2, 0.25, corner_segs=segs, rounded=rounded)
    assert len(pts) == 4 * (segs + 1)
    assert all(p[1] == 0.25 for p in pts)
    assert max(abs(p[0]) for p in pts) == pytest.approx(0.8)
    assert max(abs(p[2]) for p in pts) == pytest.approx(0.6)


def test_chamfer_ring_is_symmetric():
    pts = msm.chamfer_rect_ring(0.8, 0.6, 0.2, 0.0, corner_segs=3)
    xs = sorted(round(p[0], 9) for p in pts)
    assert xs == sorted(-x for x in xs)
    zs = sorted(round(p[2], 9) for p in pts)
    assert zs == sorted(-z for z in zs)


def test_chamfer_is_clamped_so_the_ring_never_folds():
    pts = msm.chamfer_rect_ring(0.2, 0.2, 5.0, 0.0, corner_segs=1)
    # clamped to 45% of the half extent: corners stay inside the box and distinct
    assert len(set(pts)) == len(pts)
    assert all(abs(p[0]) <= 0.2 and abs(p[2]) <= 0.2 for p in pts)


@pytest.mark.parametrize("args", [(0, 1, 0.1, 0), (1, -1, 0.1, 0)])
def test_chamfer_ring_rejects_non_positive_extents(args):
    with pytest.raises(ValueError):
        msm.chamfer_rect_ring(*args)


def test_chamfer_ring_rejects_zero_segments():
    with pytest.raises(ValueError):
        msm.chamfer_rect_ring(1, 1, 0.1, 0, corner_segs=0)


def test_lancet_outline_is_pointed_and_inside_its_box():
    pts = msm.lancet_points(0.4, 1.0, 0.24, n_arch=10)
    assert len(pts) == 3 + 2 * 10
    assert pts[0] == (-0.2, -0.5) and pts[1] == (0.2, -0.5)
    assert max(z for _, z in pts) == pytest.approx(0.5)
    assert all(abs(x) <= 0.2 + 1e-9 for x, _ in pts)
    # the arch narrows towards the apex
    mid = pts[3 + 5]
    assert abs(mid[0]) < 0.2 and mid[1] > pts[2][1]
    apex = [p for p in pts if p[1] == pytest.approx(0.5)]
    assert apex and all(abs(x) < 1e-9 for x, _ in apex)


@pytest.mark.parametrize("arch_h", [0.0, -0.1, 1.0, 2.0])
def test_lancet_rejects_bad_arch_height(arch_h):
    with pytest.raises(ValueError):
        msm.lancet_points(0.4, 1.0, arch_h)


def test_convex_crt_grid_topology():
    verts, faces, uvs = msm.convex_crt_grid(1.6, 1.2, 0.05, 0.06, nx=8, nz=6)
    assert len(verts) == len(uvs) == 9 * 7
    assert len(faces) == 8 * 6
    assert all(0 <= i < len(verts) for f in faces for i in f)
    assert min(u for u, _ in uvs) == 0.0 and max(u for u, _ in uvs) == 1.0
    assert min(v for _, v in uvs) == 0.0 and max(v for _, v in uvs) == 1.0


def test_convex_crt_grid_bulges_towards_the_camera():
    verts, _, _ = msm.convex_crt_grid(1.6, 1.2, 0.05, 0.06, nx=8, nz=6)
    ys = [v[1] for v in verts]
    centre = verts[3 * 9 + 4]
    assert centre[0] == pytest.approx(0.0) and centre[2] == pytest.approx(0.0)
    assert centre[1] == pytest.approx(0.05 - 0.06) and centre[1] == pytest.approx(min(ys))
    # the corners sit closest to the rim plane, never in front of the centre
    corner = verts[0]
    assert corner[1] == pytest.approx(0.05 - 0.06 * 0.12 * 0.12)
    assert all(y <= 0.05 for y in ys)
    xs = [v[0] for v in verts]
    assert min(xs) == pytest.approx(-0.8) and max(xs) == pytest.approx(0.8)


def test_convex_crt_grid_faces_are_consistently_wound():
    verts, faces, _ = msm.convex_crt_grid(1.0, 1.0, 0.0, 0.1, nx=4, nz=4)
    signs = set()
    for a, b, c, d in faces:
        pts = [(verts[i][0], verts[i][2]) for i in (a, b, c, d)]
        area = sum(
            pts[i][0] * pts[(i + 1) % 4][1] - pts[(i + 1) % 4][0] * pts[i][1] for i in range(4)
        )
        signs.add(area > 0)
    assert len(signs) == 1


@pytest.mark.parametrize("bad", [(0, 1), (1, 0), (-1, 1)])
def test_convex_crt_grid_rejects_bad_size(bad):
    with pytest.raises(ValueError):
        msm.convex_crt_grid(bad[0], bad[1], 0.0, 0.1)


def test_convex_crt_grid_rejects_bad_resolution():
    with pytest.raises(ValueError):
        msm.convex_crt_grid(1, 1, 0.0, 0.1, nx=0)


# --- the Blender module, imported without bpy ---------------------------------------------


@pytest.fixture
def builder():
    sys.modules.pop("sets.mechanicus_screen", None)
    return importlib.import_module("sets.mechanicus_screen")


def test_builder_imports_without_bpy_and_exposes_the_public_helpers(builder):
    assert builder.HAS_BPY is False
    for name in (
        "build_material_library",
        "make_crt_materials",
        "build_mechanicus_screen",
        "swap_screen_texture",
        "build_shrine_environment",
        "build",
    ):
        assert callable(getattr(builder, name)), name


def test_build_without_bpy_builds_nothing(builder):
    assert builder.build({"set_ref": "mechanicus_screen_v1"}) is None


def test_builder_keeps_the_approved_material_contract(builder):
    source = Path(builder.__file__).read_text()
    for name in (
        "Mat_GunmetalArmor",
        "Mat_AgedBrass",
        "Mat_DarkBronze",
        "_Phosphor_mat",
        "_GlassSpec_mat",
    ):
        assert name in source, name
    # per-pixel Bevel normal wear, never vertex Pointiness
    assert "DOT_PRODUCT" in source and 'outputs["Normal"]' in source
    assert "Pointiness" not in source.replace("vertex Pointiness", "")
    assert source.count("visible_glossy = False") >= 3
    assert "mat.use_nodes = True" in source and "mat.node_tree is None" in source


def test_builder_bakes_in_the_v31_polish(builder):
    source = Path(builder.__file__).read_text()
    flat = " ".join(source.split())
    assert "hw + 0.23 * scale" in flat and "-(hh - 0.10 * scale)" in flat
    assert "(1.0, 0.30, 0.02, 1.0), (1.0, 0.30, 0.02, 1.0), 13.5" in flat
    assert 'em.inputs["Strength"].default_value = 8.5' in source
    assert "brass_lip" in source


def test_repo_files_carry_no_private_paths(builder):
    for path in (Path(builder.__file__), Path(msm.__file__)):
        text = path.read_text()
        assert "/home/" not in text and "lab/artifacts" not in text


# ---------------------------------------------------------------------------
# Camera rotation (matches blender/camera_rig.py ``to_track_quat("-Z", "Y")`` XYZ degrees)
# ---------------------------------------------------------------------------


def test_level_aim_along_plus_y_is_90_0_0():
    assert msm.camera_rotation_deg((0.0, -5.0, 0.0), (0.0, 0.0, 0.0)) == (90.0, 0.0, 0.0)
    assert msm.camera_for("front")["rotation"] == (90.0, 0.0, 0.0)


def test_rotation_elevation_adds_to_x_and_yaw_turns_about_z():
    up = msm.camera_rotation_deg((0.0, 0.0, 0.0), (0.0, 1.0, 1.0))
    assert up == pytest.approx((135.0, 0.0, 0.0))
    right = msm.camera_rotation_deg((0.0, 0.0, 0.0), (1.0, 1.0, 0.0))
    assert right == pytest.approx((90.0, 0.0, -45.0))


def _look_dir(rotation):
    """Camera -Z axis in world space for XYZ Euler degrees (R = Rz @ Ry @ Rx)."""
    rx, ry, rz = (math.radians(d) for d in rotation)
    x, y, z = 0.0, 0.0, -1.0
    y, z = y * math.cos(rx) - z * math.sin(rx), y * math.sin(rx) + z * math.cos(rx)
    x, z = x * math.cos(ry) + z * math.sin(ry), -x * math.sin(ry) + z * math.cos(ry)
    x, y = x * math.cos(rz) - y * math.sin(rz), x * math.sin(rz) + y * math.cos(rz)
    return x, y, z


@pytest.mark.parametrize("name", sorted(msm.CAMERA_PRESETS))
def test_every_preset_rotation_aims_at_its_target(name):
    cam = msm.camera_for(name)
    d = [t - p for p, t in zip(cam["position"], cam["target"], strict=True)]
    n = math.sqrt(sum(c * c for c in d))
    assert _look_dir(cam["rotation"]) == pytest.approx([c / n for c in d], abs=1e-9)
    # cross-check against the renderer/QA basis, not only the local helper
    _right, up, fwd = camera_basis(cam["position"], cam["rotation"])
    assert fwd == pytest.approx([c / n for c in d], abs=1e-9)
    assert up[2] > 0.0  # level horizon: camera up stays in the upper hemisphere
    assert len(cam["rotation"]) == 3 and cam["rotation"][1] == 0.0


@pytest.mark.parametrize("target", [(0.0, 0.0, 0.0), (0.0, -1.0, 5.0)])
def test_rotation_rejects_coincident_or_vertical_aim(target):
    with pytest.raises(ValueError):
        msm.camera_rotation_deg((0.0, -1.0, 0.0), target) if target[1] == -1.0 else (
            msm.camera_rotation_deg(target, target)
        )

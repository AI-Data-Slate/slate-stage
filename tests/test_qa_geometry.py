"""qa.geometry.actor_boxes: placeholder cards vs ``Setup.cast_marks`` anchored by ``origin_pct``."""

from __future__ import annotations

import copy

import pytest

from slate_stage.qa import geometry
from slate_stage.rigs.manifest import RigManifest
from slate_stage.schema import Scene

W, H = 1920, 1080
F_PX = geometry.FOCAL_MM / geometry.SENSOR_MM * W
SHA = "0" * 64


def _manifest(rig_ref, height_m, files, variants):
    return RigManifest.model_validate(
        {
            "rig_ref": rig_ref,
            "native_facing": "left",
            "height_m": height_m,
            "files": [{"path": p, "sha256": SHA, "width": w, "height": h} for p, w, h in files],
            "variants": variants,
        }
    )


NINE = _manifest(
    "skull_mk3",
    1.8,
    [("a/R045.png", 887, 1909), ("a/rig_R045.json", None, None)],
    {"r045": {"png": "a/R045.png", "rig_json": "a/rig_R045.json", "origin_pct": [46.0, 28.97]}},
)
FERRUM = _manifest(
    "adept_v3",
    2.2,
    [
        ("a/full.png", 1203, 2250),
        ("a/rig.json", None, None),
        ("a/nostaff.png", 1324, 2486),
        ("a/rig_nostaff.json", None, None),
    ],
    {
        "staff": {"png": "a/full.png", "rig_json": "a/rig.json", "origin_pct": [50.0, 101.03]},
        "nostaff": {
            "png": "a/nostaff.png",
            "rig_json": "a/rig_nostaff.json",
            "origin_pct": [50.0, 100.0],
        },
    },
)
MANIFESTS = {"skull_mk3": NINE, "adept_v3": FERRUM}


def _scene(sample_yaml, marks):
    raw = copy.deepcopy(sample_yaml)
    # Frontal station camera: 50 mm, aimed along +Y from (0, -8, 1.35), so depth = y + 8.
    for setup in raw["setups"]:
        setup["camera_pos"] = [0.0, -8.0, 1.35]
        setup["camera_rotation"] = [90.0, 0.0, 0.0]
    raw["setups"][0]["cast_marks"] = marks
    raw["camera_moves"] = []
    return Scene.model_validate(raw)


def _box(boxes, actor_id):
    return next(b for b in boxes if b.label == actor_id)


def _z_px(z_m):
    return H / 2 - F_PX * (z_m - 1.35) / 8.0


def _x_px(x_m):
    return W / 2 + F_PX * x_m / 8.0


def test_without_cast_marks_the_legacy_floor_cards_are_unchanged(sample_yaml):
    scene = Scene.model_validate(sample_yaml)
    boxes = geometry.actor_boxes(scene, W, H)
    assert [b.label for b in boxes] == ["nine", "ferrum"]
    legacy = geometry.actor_boxes(scene, W, H, manifests={})
    assert [(b.x0, b.y0, b.x1, b.y1) for b in boxes] == [
        (b.x0, b.y0, b.x1, b.y1) for b in legacy
    ]


def test_nine_box_is_anchored_at_origin_pct_of_the_r045_card(sample_yaml):
    marks = {"nine": {"position": [-1.0, 0.0, 0.5], "scale": 1.0, "rig_variant": "r045"}}
    scene = _scene(sample_yaml, marks)
    box = _box(geometry.actor_boxes(scene, W, H, manifests=MANIFESTS), "nine")
    h_m = 1.8
    w_m = h_m * 887 / 1909
    ox, oy = 0.46, 0.2897
    assert box.x0 == pytest.approx(_x_px(-1.0 - ox * w_m))
    assert box.x1 == pytest.approx(_x_px(-1.0 + (1 - ox) * w_m))
    assert box.y1 == pytest.approx(_z_px(0.5 + (oy - 1.0) * h_m))  # card bottom (lowest z)
    assert box.y0 == pytest.approx(_z_px(0.5 + oy * h_m))  # card top


def test_ferrum_staff_origin_sits_one_percent_above_the_mark(sample_yaml):
    marks = {"ferrum": {"position": [1.0, 0.0, 0.0], "scale": 0.5, "rig_variant": "staff"}}
    scene = _scene(sample_yaml, marks)
    box = _box(geometry.actor_boxes(scene, W, H, manifests=MANIFESTS), "ferrum")
    h_m = 2.2 * 0.5
    assert box.y1 == pytest.approx(_z_px(0.0103 * h_m))
    assert box.y0 == pytest.approx(_z_px(1.0103 * h_m))
    w_m = h_m * 1203 / 2250
    assert box.x0 == pytest.approx(_x_px(1.0 - 0.5 * w_m))
    assert box.x1 == pytest.approx(_x_px(1.0 + 0.5 * w_m))


def test_rig_variant_is_looked_up_in_manifest_variants(sample_yaml):
    marks = {"ferrum": {"position": [0.0, 0.0, 0.0], "rig_variant": "nostaff"}}
    scene = _scene(sample_yaml, marks)
    box = _box(geometry.actor_boxes(scene, W, H, manifests=MANIFESTS), "ferrum")
    w_m = 2.2 * 1324 / 2486
    assert box.x1 - box.x0 == pytest.approx(F_PX * w_m / 8.0)
    assert box.y1 == pytest.approx(_z_px(0.0))  # origin_pct y = 100.0: the card bottom


def test_mark_variant_wins_over_the_cast_variant_and_falls_back_to_the_first(sample_yaml):
    raw = copy.deepcopy(sample_yaml)
    raw["cast"][1]["rig_variant"] = "staff"
    raw["cast"][1]["setup_id"] = "left_station"
    scene = _scene(raw, {"ferrum": {"position": [0.0, 0.0, 0.0], "rig_variant": "nostaff"}})
    box = _box(geometry.actor_boxes(scene, W, H, manifests=MANIFESTS), "ferrum")
    assert box.y1 == pytest.approx(_z_px(0.0))  # nostaff (100.0), not staff (101.03)
    unknown = _scene(raw, {"ferrum": {"position": [0.0, 0.0, 0.0], "rig_variant": "nope"}})
    box = _box(geometry.actor_boxes(unknown, W, H, manifests=MANIFESTS), "ferrum")
    w_m = 2.2 * 1203 / 2250  # first variant: staff
    assert box.x1 - box.x0 == pytest.approx(F_PX * w_m / 8.0)


def test_missing_dimensions_fall_back_to_a_square_card(sample_yaml):
    bare = _manifest(
        "skull_mk3",
        2.0,
        [("a/R045.png", None, None), ("a/rig.json", None, None)],
        {"r045": {"png": "a/R045.png", "rig_json": "a/rig.json"}},
    )
    scene = _scene(sample_yaml, {"nine": {"position": [0.0, 0.0, 0.0], "rig_variant": "r045"}})
    box = _box(geometry.actor_boxes(scene, W, H, manifests={"skull_mk3": bare}), "nine")
    assert box.x1 - box.x0 == pytest.approx(F_PX * 2.0 / 8.0)  # aspect 1.0
    assert box.x0 == pytest.approx(_x_px(-1.0))  # default origin (50, 100)
    assert box.y1 == pytest.approx(_z_px(0.0))


def test_absent_manifest_file_uses_a_card_sized_square_at_the_feet(sample_yaml, monkeypatch):
    raw = copy.deepcopy(sample_yaml)
    raw["cast"][0]["rig_ref"] = "no_such_rig"
    scene = _scene(raw, {"nine": {"position": [0.0, 0.0, 0.0], "scale": 2.0}})
    box = _box(geometry.actor_boxes(scene, W, H), "nine")
    side = geometry.CARD_SIZE * 2.0
    assert box.x1 - box.x0 == pytest.approx(F_PX * side / 8.0)
    assert box.y1 == pytest.approx(_z_px(0.0))
    assert box.y0 == pytest.approx(_z_px(side))


def test_boxes_follow_the_setup_active_at_t(sample_yaml):
    raw = copy.deepcopy(sample_yaml)
    scene = _scene(raw, {"nine": {"position": [-1.0, 0.0, 0.0], "scale": 1.0}})
    # t=5 is inside ferrum's beat in right_station, which has no marks: legacy cards there.
    marked = geometry.actor_boxes(scene, W, H, t=0.0, manifests=MANIFESTS)
    legacy = geometry.actor_boxes(scene, W, H, t=5.0, manifests=MANIFESTS)
    assert _box(marked, "nine").x0 != pytest.approx(_box(legacy, "nine").x0)

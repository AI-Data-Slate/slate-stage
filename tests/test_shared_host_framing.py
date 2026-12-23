"""Shared host shots: IX stays head-sized and both hosts stay inside the frame.

The hosts' art is private, so the numbers it contributes are recorded here: canvas sizes come
from ``assets/rigs/*/manifest.yaml``, IX's bone span from ``rig_R045.json`` (``bone``), the watch
head's from ``watch/head.png``, Ferrum's hood from ``rig.json`` (``regions.head``) and the alpha
extents from the approved PNGs.
"""

from __future__ import annotations

import pytest

from slate_stage.rigs.manifest import load_manifest
from slate_stage.rigs.paths import manifest_path
from slate_stage.sets import reliquary_math as rm
from slate_stage.tools import import_yp

MAX_BONE_HOOD = 1.1
SIDE_MARGIN_PX = 48  # 2.5 % of the 1920 frame
# variant: (rig, canvas px, origin_pct x, alpha x extent in % of canvas width)
CARDS = {
    "r045": ("skull_mk3", (887, 1909), 46.0, (0.6, 99.4)),
    "staff": ("adept_v3", (1203, 2250), 50.0, (14.4, 100.0)),
    "nostaff": ("adept_v3", (1324, 2486), 50.0, (0.8, 99.5)),
}
BONE_PCT = {
    "r045": 49.92 - 8.01,  # of the card height
    "watch": (955 - 225) / 1909 * 100,  # head.png bone, in R045 paint px
}
HOOD_PCT = 2 * 8.73  # staff and nostaff paint the same hood
TABLES = [("calibrated", c, t) for c, t in rm.CALIBRATED_CAST_MARKS.items()] + [
    ("host", c, t) for c, t in rm.HOST_FEED_CAST_MARKS.items()
]
IDS = [f"{kind}-{cam}" for kind, cam, _ in TABLES]


def _height_px(camera: str, mark: dict, rig: str) -> float:
    height_m = load_manifest(manifest_path(rig)).height_m * mark["scale"]
    return height_m / rm.frame_h_m_at(camera, mark["position"][1]) * rm.FRAME_H


def _origin_u(camera: str, mark: dict) -> float:
    x, y, _ = mark["position"]
    wide_x = x / (rm.SCALE * (y + 8.0) / rm.FRAME_W) + rm.FRAME_W / 2
    x0, _, x1, _ = rm.BOXES[camera]
    return (wide_x - x0) * rm.FRAME_W / (x1 - x0)


@pytest.mark.parametrize(("kind", "camera", "table"), TABLES, ids=IDS)
def test_nine_bone_is_head_sized(kind, camera, table):
    bone = BONE_PCT[table["nine"]["rig_variant"]] * _height_px(camera, table["nine"], "skull_mk3")
    hood = HOOD_PCT * _height_px(camera, table["ferrum"], "adept_v3")
    assert bone / hood <= MAX_BONE_HOOD


def test_cog_gap_matches_the_ep16_look():
    table = rm.CALIBRATED_CAST_MARKS["cog_gap"]
    bone = BONE_PCT["r045"] * _height_px("cog_gap", table["nine"], "skull_mk3")
    hood = HOOD_PCT * _height_px("cog_gap", table["ferrum"], "adept_v3")
    assert 0.7 <= bone / hood <= 0.8


@pytest.mark.parametrize(("kind", "camera", "table"), TABLES, ids=IDS)
def test_hosts_inside_the_frame_sideways(kind, camera, table):
    for actor, mark in table.items():
        # the watch view is layered; its safe box is covered by test_nine_watch_layout
        if mark["rig_variant"] not in CARDS:
            continue
        rig, (w, h), origin_x, alpha = CARDS[mark["rig_variant"]]
        width = _height_px(camera, mark, rig) * w / h
        left = _origin_u(camera, mark) - origin_x / 100 * width
        x0, x1 = (left + a / 100 * width for a in alpha)
        assert x0 >= SIDE_MARGIN_PX and x1 <= rm.FRAME_W - SIDE_MARGIN_PX, (actor, x0, x1)


def test_recorded_canvases_match_the_manifests():
    for variant, (rig, size, origin_x, _) in CARDS.items():
        manifest = load_manifest(manifest_path(rig))
        assert manifest.variants[variant].origin_pct[0] == origin_x
        assert import_yp._variant_dims(manifest, variant) == size


def test_importer_caps_an_oversized_nine_and_leaves_a_small_one():
    ferrum = {"position": [0.0, 0.0, 0.0], "scale": 0.688636}
    big = {"position": [0.0, 0.0, 0.0], "scale": 0.547801}
    args = ((8.01, 49.92), 8.73, 1.8, 2.2)
    capped = import_yp.cap_shared_nine(big, ferrum, *args)
    hood = HOOD_PCT * ferrum["scale"] * 2.2
    assert BONE_PCT["r045"] * capped["scale"] * 1.8 / hood == pytest.approx(0.75, abs=1e-4)
    assert import_yp.cap_shared_nine(capped, ferrum, *args) == capped  # never applied twice

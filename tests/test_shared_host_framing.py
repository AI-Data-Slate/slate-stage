"""Shared host shots: IX stays head-sized and both hosts stay inside the frame.

The hosts' art is private, so the numbers it contributes are recorded here: canvas sizes come
from ``assets/rigs/*/manifest.yaml``, IX's bone span from ``rig_R045.json`` (``bone``), the watch
head's from ``watch/head.png``, Ferrum's hood per variant from the ``ferrum_rig_*`` fixtures
(``regions.head``) and the alpha extents from the approved PNGs. The watch view is measured as
the union of its head and claw cards (binding recorded in ``test_nine_watch_layout``) and the
solved rest mesh that Blender draws in place of the flat paper card.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from test_import_yp import RIGS, SETUPS
from test_nine_watch_layout import META, SIZES

from slate_stage.rigs import nine_scroll as ns
from slate_stage.rigs import nine_watch_layout as wl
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
HOOD_PCT = {  # of the card height
    v: 2
    * json.loads((Path(__file__).parent / f"fixtures/ferrum_rig_{v}.json").read_text())["regions"][
        "head"
    ]["r"][1]
    for v in ("staff", "nostaff")
}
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


def _bone_hood(camera: str, table: dict) -> float:
    nine, ferrum = table["nine"], table["ferrum"]
    bone = BONE_PCT[nine["rig_variant"]] * _height_px(camera, nine, "skull_mk3")
    return bone / (HOOD_PCT[ferrum["rig_variant"]] * _height_px(camera, ferrum, "adept_v3"))


def _x_extent_px(camera: str, mark: dict) -> tuple[float, float]:
    """Left and right edge of one host as drawn in the camera crop."""
    variant = mark["rig_variant"]
    if variant in CARDS:
        rig, (w, h), origin_x, alpha = CARDS[variant]
        width = _height_px(camera, mark, rig) * w / h
        left = _origin_u(camera, mark) - origin_x / 100 * width
        return left + alpha[0] / 100 * width, left + alpha[1] / 100 * width
    assert variant == "watch", variant
    x, y, z = mark["position"]
    cards = wl.layout(META, SIZES)
    # The paper is not its texture card: nine_watch._make_cloth draws the solved sheet, root-local.
    paper_y = y + cards["paper"].depth_m * mark["scale"]
    us = [
        _origin_u(camera, {"position": [x + vx * mark["scale"], paper_y, z]})
        for vx, _ in ns.rest_surface()
    ]
    for name, card in cards.items():
        if name not in wl.DRAW_ORDER or name == "paper":
            continue
        (w, h), (px, py) = card.size_px, (p / 100 for p in card.pivot_pct)
        for corner in ((u, v) for u in (-px * w, (1 - px) * w) for v in (-py * h, (1 - py) * h)):
            dx = card.local_xz[0] + wl._rotate(corner, card.roll_deg)[0] * wl.MPP
            world = [x + dx * mark["scale"], y + card.depth_m * mark["scale"], z]
            us.append(_origin_u(camera, {"position": world}))
    return min(us), max(us)


def _assert_inside_frame(camera: str, table: dict) -> None:
    for actor, mark in table.items():
        x0, x1 = _x_extent_px(camera, mark)
        assert x0 >= SIDE_MARGIN_PX and x1 <= rm.FRAME_W - SIDE_MARGIN_PX, (actor, x0, x1)


@pytest.mark.parametrize(("kind", "camera", "table"), TABLES, ids=IDS)
def test_nine_bone_is_head_sized(kind, camera, table):
    assert _bone_hood(camera, table) <= MAX_BONE_HOOD


def test_cog_gap_matches_the_ep16_look():
    assert 0.7 <= _bone_hood("cog_gap", rm.CALIBRATED_CAST_MARKS["cog_gap"]) <= 0.8


@pytest.mark.parametrize(("kind", "camera", "table"), TABLES, ids=IDS)
def test_hosts_inside_the_frame_sideways(kind, camera, table):
    _assert_inside_frame(camera, table)


@pytest.mark.parametrize("setup_id", list(import_yp.CAMERA_FOR_SETUP))
def test_importer_emits_framed_head_sized_marks(setup_id):
    """Regenerating the excerpt must not bring back the oversized IX or the clipped Ferrum."""
    manifests = {r: load_manifest(manifest_path(r)) for r in ("skull_mk3", "adept_v3")}
    setups = {s["id"]: s for s in import_yp.build_setups(SETUPS, RIGS, manifests)}
    camera, marks = import_yp.CAMERA_FOR_SETUP[setup_id], setups[setup_id]["cast_marks"]
    ratio = _bone_hood(camera, marks)
    assert ratio <= MAX_BONE_HOOD
    if camera == "cog_gap":
        assert 0.7 <= ratio <= 0.8
    _assert_inside_frame(camera, marks)


def test_watch_framing_measures_the_solved_paper_mesh(monkeypatch):
    """One drawn vertex past the margin must fail, though the flat paper card still fits."""
    camera = "cog_feed"
    table = rm.HOST_FEED_CAST_MARKS[camera]
    assert table["nine"]["rig_variant"] == "watch"
    _assert_inside_frame(camera, table)
    rest = ns.rest_surface()
    monkeypatch.setattr(ns, "rest_surface", lambda: [*rest[:-1], (10.0, rest[-1][1])])
    with pytest.raises(AssertionError, match="nine"):
        _assert_inside_frame(camera, table)


def test_recorded_canvases_match_the_manifests():
    for variant, (rig, size, origin_x, _) in CARDS.items():
        manifest = load_manifest(manifest_path(rig))
        assert manifest.variants[variant].origin_pct[0] == origin_x
        assert import_yp._variant_dims(manifest, variant) == size

"""MK3_WATCH listening-view geometry (EP16 chapel-link v6 + owner's scroll-mount correction)."""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path

import pytest

from slate_stage.rigs import nine_watch_layout as wl
from slate_stage.sets import reliquary_math as rm

META = {
    "view": "MK3_WATCH",
    "donor": wl.R045_DONOR_SHA,
    "origin": [478.0, 553.0],
    "optic": [401, 605],
    "seal": [249, 399],
    "slats": [211, 582],
    "layers": {
        "head": {"hinge": None, "xy": [26, 3]},
        "far_claw": {"hinge": [211, 1023], "xy": [3, 764]},
        "near_claw": {"hinge": [859, 931], "xy": [661, 901]},
    },
    # the v7 binding (kit7 watch/angles.json): mandatory, a v6 file with paper.hinge never stages
    "parchment": {
        "albedo": "a" * 64,
        "backing": "b" * 64,
        "mount": "cranial_base.midline_aft",
        "socket": [0.0, 0.185, -0.08],
        "unit": "1000 paint px",
        "direction": "Z toward face, +Y down",
        "driver": "nine_skull",
    },
}
SIZES = {
    "head": (856, 1047),
    "far_claw": (250, 317),
    "near_claw": (223, 332),
    "paper": (247, 999),
    "body": (887, 1236),  # the v7 backing matte (R045 frame)
}


def test_layout_cards_and_draw_order():
    cards = wl.layout(META, SIZES)
    assert tuple(cards) == ("head", "far_claw", "near_claw", "paper", "body")
    assert tuple(cards) == wl.ALL_LAYERS
    assert wl.DRAW_ORDER == ("paper", "head", "far_claw", "near_claw")
    # paper rearmost of the drawn cards (largest +Y depth), claws nearest the camera
    depth = {n: c.depth_m for n, c in cards.items()}
    assert depth["paper"] > depth["head"] > depth["far_claw"] > depth["near_claw"]
    # the backing matte sits behind the cloth but is a mask, never a drawn (ghosting) card
    assert depth["body"] > depth["paper"]
    assert wl.MATTE_LAYERS == ("body",)
    assert not set(wl.MATTE_LAYERS) & set(wl.DRAW_ORDER)
    body = cards["body"]
    assert body.size_px == wl.BODY_SIZE and body.pivot_px == (0.0, 0.0) and body.roll_deg == 0.0


def test_backing_matte_size_is_pinned():
    bad = {**SIZES, "body": (856, 1047)}
    with pytest.raises(ValueError, match="backing matte size"):
        wl.layout(META, bad)
    with pytest.raises(KeyError):
        wl.layout(META, {k: v for k, v in SIZES.items() if k != "body"})


def test_paper_mount_is_cranial_midline_not_the_old_hinge():
    cards = wl.layout(META, SIZES)
    paper = cards["paper"]
    # the v6 ``paper.hinge`` (440, 862) is never the 3D mount
    assert paper.pivot_px != (440.0, 862.0)
    ox, oy = META["origin"]
    assert paper.pivot_px == (ox + wl.PAPER_SOCKET[0], oy + wl.PAPER_SOCKET[1])
    # v7 socket (0, 0.185, -0.080): zero lateral offset on the skull midline, 185 px low
    assert wl.PAPER_SOCKET_HEAD == (0.0, 0.185, -0.080)
    assert wl.PAPER_LATERAL_PX == 0.0
    # projected through the 30 deg counter-view: 40 px aft, 185 px down (scroll-v7 test_mount7)
    assert pytest.approx((40.0, 185.0)) == wl.PAPER_SOCKET
    assert paper.pivot_pct[1] == 0.0  # the sheet hangs from its top edge, vertically


def test_wrong_view_donor_or_mirror_fail_closed():
    bad = copy.deepcopy(META)
    bad["view"] = "L045"
    with pytest.raises(ValueError, match="Left angle"):
        wl.layout(bad, SIZES)
    bad = copy.deepcopy(META)
    bad["donor"] = "0" * 64
    with pytest.raises(ValueError, match="source painting"):
        wl.layout(bad, SIZES)
    bad = copy.deepcopy(META)
    bad["seal"] = [450, 399]
    with pytest.raises(ValueError, match="handedness"):
        wl.layout(bad, SIZES)


def test_claws_trail_the_skull_and_never_speech():
    assert wl.claw_settle("far_claw", 0.0, 0.0) == 0.0
    assert wl.claw_settle("near_claw", 4.0, 0.0) == pytest.approx(-0.72 * 4.0)
    assert wl.CLAW_LAG["far_claw"] < wl.CLAW_LAG["near_claw"]


def test_cog_feed_listener_marks_populated_and_ordered():
    marks = rm.host_cast_marks_for("cog_feed")
    assert set(marks) == {"nine", "ferrum"}
    assert marks["nine"]["rig_variant"] == "watch"
    assert marks["ferrum"]["rig_variant"] == "nostaff"
    assert marks["nine"]["position"][2] > marks["ferrum"]["position"][2]  # IX above Ferrum
    assert marks["nine"]["scale"] < marks["ferrum"]["scale"]  # IX smaller than Ferrum
    # other cameras keep their calibrated marks
    assert rm.host_cast_marks_for("cog_wide") == rm.cast_marks_for("cog_wide")


def test_paper_card_scale_matches_the_shared_frame():
    assert wl.paper_height_m(SIZES["paper"]) == pytest.approx(999 * wl.MPP)
    assert wl.paper_height_m(SIZES["head"]) == pytest.approx(1047 * wl.MPP)


def test_v7_binding_must_name_the_midline_socket():
    wl.layout(copy.deepcopy(META), SIZES)
    bad = copy.deepcopy(META)
    bad["parchment"]["socket"] = [0.08, 0.185, -0.08]  # lateral = temple mount
    with pytest.raises(ValueError, match="midline"):
        wl.layout(bad, SIZES)


def test_v7_binding_is_mandatory_never_skipped():
    # v6 angles.json: paper.hinge, no ``parchment`` block -> the midline guard must not be skipped
    v6 = copy.deepcopy(META)
    del v6["parchment"]
    v6["layers"]["paper"] = {"hinge": [440.0, 862.0], "xy": [-123, 0]}
    with pytest.raises(ValueError, match="v7 watch binding"):
        wl.layout(v6, SIZES)
    no_socket = copy.deepcopy(META)
    del no_socket["parchment"]["socket"]  # key missing is a failure, not a pass
    with pytest.raises(ValueError, match="midline"):
        wl.layout(no_socket, SIZES)
    for key, value, match in (
        ("mount", "temple.left", "mount"),
        ("driver", "nine_jaw", "mount"),
        ("albedo", "nope", "albedo"),
        ("backing", None, "backing"),
    ):
        bad = copy.deepcopy(META)
        bad["parchment"][key] = value
        with pytest.raises(ValueError, match=match):
            wl.layout(bad, SIZES)


def _bound_art(tmp_path):
    from PIL import Image

    meta = copy.deepcopy(META)
    for name, size in SIZES.items():
        Image.new("RGBA", size, (90, 70, 40, 255)).save(tmp_path / f"{name}.png")
    for key, name in (("albedo", "paper.png"), ("backing", "body.png")):
        meta["parchment"][key] = hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()
    return meta


def test_check_binding_pins_the_staged_albedo_and_backing_matte(tmp_path):
    meta = _bound_art(tmp_path)
    wl.check_binding(meta, tmp_path)
    (tmp_path / "body.png").unlink()  # the matte that hides the old painted paper is required
    with pytest.raises(ValueError, match="body.png missing"):
        wl.check_binding(meta, tmp_path)
    meta = _bound_art(tmp_path)
    (tmp_path / "paper.png").write_bytes(b"changed")
    with pytest.raises(ValueError, match="paper.png does not match"):
        wl.check_binding(meta, tmp_path)
    meta = _bound_art(tmp_path)
    meta["layers"]["paper"] = {"hinge": [440.0, 862.0], "xy": [-123, 0]}  # old card re-bound
    with pytest.raises(ValueError, match="v6 paper layer"):
        wl.check_binding(meta, tmp_path)


def test_station_must_bind_this_angles_json():
    station = {"LINK": {"watch": {"view": "MK3_WATCH", "degrees": -10.5, "binding": "c" * 64}}}
    wl.check_station(station, "c" * 64)
    with pytest.raises(ValueError, match="different angles.json"):
        wl.check_station(station, "d" * 64)
    station["LINK"]["watch"]["degrees"] = -9.0
    with pytest.raises(ValueError, match="station view"):
        wl.check_station(station, "c" * 64)


def test_speaking_nine_fails_closed():
    wl.check_not_speaking(0.0)
    with pytest.raises(ValueError, match="IX speaking"):
        wl.check_not_speaking(0.4)


def test_sheet_clears_both_pincers_at_rest():
    import json

    from slate_stage.rigs import nine_watch_clearance as clr

    art = Path(__file__).resolve().parents[1] / "cache" / "rig_art" / "skull_mk3"
    if not (art / "paper.png").exists():
        pytest.skip("staged watch art (cache/rig_art/skull_mk3) not present")
    meta = json.loads((art / "angles.json").read_text(encoding="utf-8"))
    wl.check_binding(meta, art)  # the staged binding is the v7 one, matte included
    res = clr.measure_rest(meta, art)
    assert res.overlap_frames == 0
    assert res.min_gap_px >= 12  # v7 LINK gate
    assert res.pin_alpha_min > 245  # mount hidden inside the opaque skull
    assert res.min_underlap_px > 0
    # the real v7 matte exactly cleans the real painted receipt, and the cloth lies over some of it
    assert res.receipt_px > 0
    assert res.receipt_under_cloth_max_px > 0


def test_cog_feed_listeners_inside_the_5pct_safe_box_and_apart():
    from slate_stage.qa import geometry as geo
    from slate_stage.schema import Scene

    marks = rm.host_cast_marks_for("cog_feed")
    scene = Scene.model_validate(
        {
            "meta": {"fps": 24, "resolution": [1920, 1080], "aspect": "16:9"},
            "cast": [
                {"id": "nine", "rig_ref": "skull_mk3", "setup_id": "cog_feed", "facing": "right"},
                {"id": "ferrum", "rig_ref": "adept_v3", "setup_id": "cog_feed", "facing": "left"},
            ],
            "setups": [
                {
                    "id": "cog_feed",
                    "set_ref": "reliquary_mechanicus_v1",
                    "camera_pos": [0.0, -8.0, 1.35],
                    "camera_rotation": [90.0, 0.0, 0.0],
                    "camera_lens_mm": 80.0,
                    "camera_shift": [-0.09166666666666666, 0.04375],
                    "framing": "medium",
                    "cast_marks": marks,
                }
            ],
            "beats": [],
            "fx": [],
            "audio": {"stems": [], "cues_ref": "set_reliquary/cues.json"},
        }
    )
    boxes = {b.label: b for b in geo.actor_boxes(scene, 1920, 1080)}
    for b in boxes.values():  # zero clipping inside the 5 % safe box
        assert b.x0 >= 96 and b.x1 <= 1824 and b.y0 >= 54 and b.y1 <= 1026, b
    assert boxes["nine"].y1 <= boxes["ferrum"].y0 + 5  # IX sits above Ferrum, no real overlap


def _fixture_art(tmp_path, near_xy):
    """Opaque rectangles in the layer frame of ``META``: a gate-machinery fixture, not real art."""
    from PIL import Image

    meta = copy.deepcopy(META)
    meta["layers"]["near_claw"]["xy"] = list(near_xy)
    for name, size in SIZES.items():
        if name != "body":
            Image.new("RGBA", size, (200, 160, 80, 255)).save(tmp_path / f"{name}.png")
    _matte_art(tmp_path)
    return meta


def _matte_art(tmp_path, *, strip=(440, 1200, 520, 1800), extra=False):
    """Synthetic R045 + backing matte: R045 = body block + an old painted receipt strip.

    The strip lies inside the receipt box (x 274-526, y >= 894) and under the hanging cloth; the
    matte is the block without it, exactly as ``body.png`` is R045 without its old paper.
    ``strip=None`` is a matte that removes nothing; ``extra`` adds ink R045 never had.
    """
    from PIL import Image, ImageDraw

    block = (100, 100, 800, 1200)
    r045 = Image.new("RGBA", wl.R045_SIZE, (0, 0, 0, 0))
    ImageDraw.Draw(r045).rectangle(block, fill=(120, 90, 60, 255))
    if strip is not None:
        ImageDraw.Draw(r045).rectangle(strip, fill=(220, 200, 150, 255))  # the old painted paper
    body = Image.new("RGBA", wl.BODY_SIZE, (0, 0, 0, 0))
    ImageDraw.Draw(body).rectangle(block, fill=(120, 90, 60, 255))
    if extra:
        ImageDraw.Draw(body).rectangle((810, 100, 860, 200), fill=(1, 2, 3, 255))
    r045.save(tmp_path / "R045.png")
    body.save(tmp_path / "body.png")
    return r045, body


def test_backing_matte_must_exactly_clean_the_old_painted_receipt(tmp_path):
    from slate_stage.rigs import nine_watch_clearance as clr

    r045, body = _matte_art(tmp_path)
    cov = clr.matte_coverage(r045, body)
    assert cov.receipt_px == 81 * 600  # the old painted strip, all removed by the matte
    assert cov.receipt_outside_box_px == 0 and cov.matte_extra_px == 0
    for kwargs, match in (
        ({"strip": None}, "removes no painted receipt"),  # a no-op matte hides nothing
        ({"strip": (600, 1200, 700, 1800)}, "outside it"),  # old paper beyond the cleared box
        ({"extra": True}, "never had"),  # matte adds ink
    ):
        r045, body = _matte_art(tmp_path, **kwargs)
        with pytest.raises(ValueError, match=match):
            clr.matte_coverage(r045, body)
    from PIL import Image

    with pytest.raises(ValueError, match="matte frame"):
        clr.matte_coverage(Image.new("RGBA", (10, 10)), body)


def test_clearance_rig_loads_the_matte_and_measures_the_old_paper_under_the_cloth(tmp_path):
    from slate_stage.rigs import nine_watch_clearance as clr

    meta = _fixture_art(tmp_path, (800, 901))
    rig = clr.Rig(meta, tmp_path)
    assert "body" in rig.alpha and "body" in rig.sizes  # the matte is part of the Rig
    res = clr.measure_rest(meta, tmp_path, frames=10)
    assert res.receipt_px == 81 * 600
    assert res.receipt_under_cloth_max_px > 0  # the cloth really lies over old painted paper
    (tmp_path / "body.png").unlink()  # no matte staged: the gate cannot run at all
    with pytest.raises(FileNotFoundError):
        clr.Rig(meta, tmp_path)


def test_visible_old_paper_needs_cloth_head_or_matte_to_cover_every_px():
    from PIL import Image, ImageDraw

    from slate_stage.rigs import nine_watch_clearance as clr

    def box(*xy):
        m = Image.new("L", (100, 100), 0)
        ImageDraw.Draw(m).rectangle(xy, fill=255)
        return m

    receipt = box(10, 10, 49, 49)  # 40 x 40 old paper
    none = Image.new("L", (100, 100), 0)
    # fully under the cloth: nothing exposed
    assert clr.visible_old_paper(receipt, none, box(0, 0, 99, 99), none) == (0, 0)
    # shrunk sheet: 10 px of paper pokes out; only the matte keeps it from showing
    assert clr.visible_old_paper(receipt, none, box(0, 0, 99, 39), none) == (400, 400)
    assert clr.visible_old_paper(receipt, receipt, box(0, 0, 99, 39), none) == (400, 0)
    # the opaque head can cover it too; moved away it no longer does
    assert clr.visible_old_paper(receipt, none, none, box(0, 0, 99, 99)) == (0, 0)
    assert clr.visible_old_paper(receipt, none, none, box(60, 60, 99, 99)) == (1600, 1600)


def test_clearance_gate_fails_when_the_matte_does_not_hide_the_exposed_old_paper(
    tmp_path, monkeypatch
):
    from PIL import Image

    from slate_stage.rigs import nine_watch_clearance as clr

    meta = _fixture_art(tmp_path, (800, 901))
    ok = clr.measure_rest(meta, tmp_path, frames=10)
    assert ok.old_paper_visible_max_px == 0 and ok.old_paper_exposed_max_px == 0  # cloth covers it
    # old paper the whole width of the receipt box is wider than the cloth: only the matte hides it
    _matte_art(tmp_path, strip=(274, 900, 525, 1900))
    ok = clr.measure_rest(meta, tmp_path, frames=10)
    assert ok.old_paper_exposed_max_px > 0
    assert ok.old_paper_visible_max_px == 0 and ok.old_paper_visible_frames == 0
    # a matte that clears nothing leaves exactly the exposed old paper composited visible
    monkeypatch.setattr(
        clr.Rig, "place_cleared", lambda self, m: Image.new("L", self.size, 0), raising=True
    )
    bad = clr.measure_rest(meta, tmp_path, frames=10)
    assert bad.old_paper_visible_max_px == bad.old_paper_exposed_max_px > 0
    assert bad.old_paper_visible_frames == 10


def test_clearance_gate_passes_when_the_claws_are_clear(tmp_path):
    from slate_stage.rigs import nine_watch_clearance as clr

    res = clr.measure_rest(_fixture_art(tmp_path, (800, 901)), tmp_path, frames=20)
    assert res.overlap_frames == 0
    assert res.min_gap_px >= 12
    assert res.pin_alpha_min == 255  # pin row sits inside the (opaque) head rectangle
    assert res.min_underlap_px > 0


def test_clearance_gate_catches_a_claw_on_the_sheet(tmp_path):
    from slate_stage.rigs import nine_watch_clearance as clr

    res = clr.measure_rest(_fixture_art(tmp_path, (470, 901)), tmp_path, frames=20)
    assert res.overlap_frames > 0
    assert res.min_gap_px == 0

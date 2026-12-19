"""blender/clearance_check.py pure filtering and verdict logic (no Blender)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"ss_{name}", ROOT / "blender" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cc = _load("clearance_check")
off_axis = _load("off_axis")


@pytest.mark.parametrize(
    "name",
    [
        "DustMotes", "haze_box", "Volumetric_Box.001", "Fog", "particles_sparks",
        "NineCard", "actor_cutout", "WindowGlass", "glass_pane_1", "FloorDust",
    ],
)  # fmt: skip
def test_non_solid_names_excluded(name):
    assert cc.is_excluded_name(name)


@pytest.mark.parametrize("name", ["Floor", "Wall_North", "Cardboard_Crate", "Pillar.003", "glassy"])
def test_solid_names_kept(name):
    assert not cc.is_excluded_name(name)


def test_custom_ignore_prefixes():
    assert cc.is_excluded_name("rig_proxy_1", ("rig_",))
    assert not cc.is_excluded_name("Floor", ("rig_",))
    assert not cc.is_excluded_name("rig_proxy_1", ("",))


def test_tiny_detail_filter():
    assert cc.is_tiny((0.04, 0.01, 0.02))
    assert not cc.is_tiny((0.05, 0.01, 0.01))
    assert not cc.is_solid("Bolt", (0.04, 0.04, 0.04))
    assert cc.is_solid("Wall", (4.0, 0.2, 3.0))
    assert not cc.is_solid("Wall", (4.0, 0.2, 3.0), ignore_prefixes=("Wall",))


def _frame(n, dist, obj="Wall"):
    return {"frame": n, "t_s": n / 24, "object": obj, "distance_m": dist, "cam_pos": [0, 0, 1]}


def test_threshold_is_strict_less_than():
    ok = cc.build_receipt([_frame(1, 0.45), _frame(2, 2.0)], objects_checked=3)
    assert ok["passed"] and ok["violations"] == [] and ok["worst_distance_m"] == 0.45
    bad = cc.build_receipt([_frame(1, 0.4499), _frame(2, 2.0)], objects_checked=3)
    assert not bad["passed"]
    assert [v["frame"] for v in bad["violations"]] == [1]
    assert bad["reasons"] and "Wall" in bad["reasons"][0]


def test_min_clearance_configurable():
    frames = [_frame(1, 0.6)]
    assert cc.build_receipt(frames, 0.5, 1)["passed"]
    assert not cc.build_receipt(frames, 0.75, 1)["passed"]


def test_fail_closed_without_data():
    assert not cc.build_receipt([], objects_checked=3)["passed"]
    assert not cc.build_receipt([_frame(1, 2.0)], objects_checked=0)["passed"]
    none_hit = cc.build_receipt([_frame(1, None, None)], objects_checked=2)
    assert not none_hit["passed"]


def test_receipt_schema_matches_merge_qa():
    r = cc.build_receipt([_frame(1, 0.1), _frame(2, 3.0)], objects_checked=2)
    assert {"passed", "min_clearance_m", "worst_distance_m", "violations", "reasons"} <= set(r)
    assert isinstance(r["passed"], bool) and isinstance(r["reasons"], list)
    assert set(r["violations"][0]) == {"frame", "t_s", "object", "distance_m", "cam_pos"}
    json.dumps(r)  # serialisable


def test_violation_list_capped_but_counted():
    frames = [_frame(i, 0.1) for i in range(1, 200)]
    r = cc.build_receipt(frames, objects_checked=1)
    assert len(r["violations"]) == cc.MAX_REPORTED and r["violation_count"] == 199


def test_merge_qa_accepts_receipt(tmp_path):
    from slate_stage.tools.stage_build import merge_qa

    (tmp_path / "render_metrics.json").write_text(
        json.dumps({"success": True, "planned_frames": 1, "verified_frames": 1})
    )
    good = cc.build_receipt([_frame(1, 1.0)], objects_checked=1)
    (tmp_path / "qa_clearance.json").write_text(json.dumps(good))
    assert merge_qa(tmp_path)[0] == 0
    bad = cc.build_receipt([_frame(1, 0.1)], objects_checked=1)
    (tmp_path / "qa_clearance.json").write_text(json.dumps(bad))
    code, verdict = merge_qa(tmp_path)
    assert code == 1 and not verdict["checks"]["qa_clearance"]["passed"]


def test_run_needs_blender():
    with pytest.raises(RuntimeError):
        cc.run(Path("."))


def test_off_axis_views_deterministic_and_distinct():
    views = off_axis.compute_views((0, 0, 1), 3.0, show_cam_pos=(0, -6, 1.5))
    assert [v["name"] for v in views] == ["three_quarter_high", "opposite_side", "rear"]
    assert views == off_axis.compute_views((0, 0, 1), 3.0, show_cam_pos=(0, -6, 1.5))
    rear = views[2]["position"]
    assert rear[1] > 0 > views[0]["position"][1] - 100  # rear is on the +Y side of the set
    assert views[0]["position"][2] > views[1]["position"][2]  # 3/4 view is elevated
    assert len({v["position"] for v in views}) == 3
    assert all(v["target"] == (0.0, 0.0, 1.0) for v in views)


def test_off_axis_default_front_when_camera_unknown():
    views = off_axis.compute_views((0, 0, 0), 2.0)
    assert views[2]["position"][1] > 0  # rear opposes the default -Y front


def test_off_axis_sheet_built(tmp_path):
    from PIL import Image

    tiles = []
    for name in ("a", "b", "c"):
        p = tmp_path / f"{name}.png"
        Image.new("RGB", (64, 36), (90, 90, 90)).save(p)
        tiles.append((name, p))
    sheet = off_axis.build_sheet(tiles, tmp_path / "off_axis_sheet.png")
    with Image.open(sheet) as img:
        assert img.size == (off_axis.TILE_W, 3 * (off_axis.TILE_H + off_axis.CAPTION_H))
    with pytest.raises(ValueError):
        off_axis.build_sheet([], tmp_path / "x.png")


def _crossing_fn(odd_axes):
    return lambda d: 1 if d in [cc.PARITY_DIRS[i] for i in odd_axes] else 2


def test_parity_inside_majority_vote():
    assert cc.parity_inside(_crossing_fn([0, 1, 2]))
    assert cc.parity_inside(_crossing_fn([0, 2]))  # one grazing ray is outvoted
    assert not cc.parity_inside(_crossing_fn([1]))
    assert not cc.parity_inside(_crossing_fn([]))


class _FakeTree:
    """Closed unit box [-1,1]^3 centred at the origin, or an open plane when ``closed`` is False."""

    def __init__(self, closed=True, dist=3.0):
        self.closed, self.dist = closed, dist

    def find_nearest(self, point):
        return (object(), None, 0, self.dist)


def test_nearest_reports_zero_inside_closed_solid(monkeypatch):
    monkeypatch.setattr(cc, "_crossings", lambda tree, p, d: 1 if tree.closed else 0)
    name, dist = cc.nearest([("Crate", _FakeTree(True, 3.0))], (0, 0, 0))
    assert (name, dist) == ("Crate", 0.0)  # 3 m to the boundary, but the camera is inside
    name, dist = cc.nearest([("Wall", _FakeTree(False, 3.0))], (0, 0, 0))
    assert (name, dist) == ("Wall", 3.0)


def test_nearest_picks_closest_outside(monkeypatch):
    monkeypatch.setattr(cc, "_crossings", lambda tree, p, d: 0)
    trees = [("Far", _FakeTree(False, 5.0)), ("Near", _FakeTree(False, 1.0))]
    assert cc.nearest(trees, (0, 0, 0)) == ("Near", 1.0)


def test_sample_frames_uses_explicit_range_and_start():
    assert cc.sample_frames(1, 3, 24.0, 2.0) == [(1, 2.0), (2, 2.0417), (3, 2.0833)]
    assert cc.sample_frames(5, 6, 10.0)[0] == (5, 0.0)  # t_s relative to range start


def test_plural_tokens_explicit_not_stemmed():
    assert cc.is_excluded_name("Cards") and cc.is_excluded_name("glass_panes")
    assert not cc.is_excluded_name("Pass_Rail") and not cc.is_excluded_name("Boss")

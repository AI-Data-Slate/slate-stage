"""SS-LONG.3: both performances stay continuous across edits (Blender-free).

Corpus: tests/fixtures/perform_continuity/ (synthetic 240-frame, two hosts,
three intra-scene cuts). Production code is called from outside, unmodified.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "blender"))

import measure_monocle as mm  # noqa: E402
import perform_continuity as pc  # noqa: E402
from ops_perform import Performance  # noqa: E402

from slate_stage.perform import build_performance  # noqa: E402
from slate_stage.perform.channels import CHANNEL_SPECS  # noqa: E402
from slate_stage.transitions import history_flush_frames  # noqa: E402
from slate_stage.validate import load_scene  # noqa: E402

FIX = REPO / "tests" / "fixtures" / "perform_continuity"
FPS = 24
FRAMES = 240
CUT = {"cut": {"x": [0, 1]}}


@pytest.fixture(scope="module")
def cues():
    return json.loads((FIX / "cues.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def scene():
    scn, errors = load_scene(FIX / "two_host_cut_scene.yaml")
    assert not errors and scn is not None
    return scn


@pytest.fixture(scope="module")
def perf(cues):
    doc = build_performance(cues)
    actors = {
        a: {c: [(int(f), float(v)) for f, v in keys] for c, keys in chans.items()}
        for a, chans in doc["actors"].items()
    }
    return Performance(fps=cues["fps"], actors=actors)


@pytest.fixture(scope="module")
def full(perf):
    return pc.plan_from_performance(perf, 0, FRAMES)


def test_fixture_is_240_frames_two_hosts(scene, cues):
    assert cues["duration"] * cues["fps"] == FRAMES
    assert {a.id for a in scene.cast} == {"nine", "ferrum"}
    assert scene.beats[-1].frame_end == FRAMES


def test_flush_only_on_true_reset_boundaries(scene):
    # frames 60 and 120 are cuts that carry history; 0 and 180 reset it.
    assert history_flush_frames(scene, FPS, 0.0, 0.0) == {0, 180}


def test_real_channels_cover_both_actors(full):
    specs = sum(len(v) for v in CHANNEL_SPECS.values())
    assert specs == 14
    assert {c for (a, c) in full if a == "nine"} == set(CHANNEL_SPECS["nine"])
    assert {c for (a, c) in full if a == "ferrum"} == set(CHANNEL_SPECS["ferrum"])


@pytest.mark.parametrize("start,count", [(0, 60), (60, 60), (100, 80), (119, 4), (180, 60)])
def test_sliced_bake_matches_full_bake(perf, full, start, count):
    sliced = pc.plan_from_performance(perf, start, count)
    res = pc.compare_full_vs_sliced_curves(full, sliced)
    assert res["ok"], res
    assert res["max_delta"] <= 1e-4


def test_compare_detects_a_discontinuity(full):
    key = ("nine", "jaw")
    bad = {key: [(f, v + 0.01) for f, v in full[key][100:110]]}
    assert pc.compare_full_vs_sliced_curves(full, bad)["ok"] is False
    assert pc.compare_full_vs_sliced_curves(full, {("nine", "nope"): [(0, 0.0)]})["ok"] is False


def test_layered_plan_is_slice_invariant_across_a_history_cut(perf, scene, full):
    whole = pc.layered_plan(full, scene, 0, FRAMES, FPS, 0.0, origin_s=0.0)
    part_plan = pc.plan_from_performance(perf, 60, 120)
    part = pc.layered_plan(part_plan, scene, 60, 120, FPS, 0.0, origin_s=0.0)
    res = pc.compare_full_vs_sliced_curves(whole, part)
    assert res["ok"], res


@pytest.mark.parametrize("actor", ["nine"])
def test_jaw_sync_and_silence(full, cues, actor):
    res = pc.check_jaw_sync_and_silence(full[(actor, "jaw")], cues, actor, FPS)
    assert res["ok"], res
    assert res["onsets"] > 0 and res["silent_max"] <= 0.01 and res["silent_px"] < 3.0


def test_jaw_sync_fails_when_jaw_is_late(full, cues):
    jaw = [(f + 6, v) for f, v in full[("nine", "jaw")]]
    assert pc.check_jaw_sync_and_silence(jaw, cues, "nine", FPS)["ok"] is False


def test_jaw_sync_fails_on_open_jaw_in_silence(full, cues):
    jaw = [(f, 0.6 if f in range(178, 184) else v) for f, v in full[("nine", "jaw")]]
    assert pc.check_jaw_sync_and_silence(jaw, cues, "nine", FPS)["ok"] is False


def test_upper_teeth_fixed_by_default(full, monkeypatch):
    monkeypatch.delenv("SLATE_NINE_JAW_CUT", raising=False)
    res = pc.check_upper_teeth_fixed(CUT, full[("nine", "jaw")])
    assert res["ok"] and res["max_offset"] == 0.0
    geo = pc.inspect_jaw_geometry(CUT, 1.0)
    assert geo["upper_teeth_dx"] == geo["upper_teeth_dz"] == geo["upper_teeth_rot_deg"] == 0.0
    assert geo["jaw_deg"] == pytest.approx(8.0)  # GAIN_DEFAULT


def test_upper_teeth_move_with_cut_disabled_negative_control(full, monkeypatch):
    monkeypatch.setenv("SLATE_NINE_JAW_CUT", "0")
    res = pc.check_upper_teeth_fixed(CUT, full[("nine", "jaw")])
    assert res["ok"] is False and res["max_offset"] > 0.0


def _monocle_px(plan, px_per_m):
    geo = pc.inspect_monocle_geometry(plan)
    return {f: v[2] * px_per_m for f, v in geo.items()}


@pytest.mark.parametrize("variant", ["staff", "nostaff"])
def test_ferrum_monocle_stable_across_cuts(full, variant):
    pred = _monocle_px(full, 300.0)
    # independent observer: same rig, observed through the quad mapping
    observed = {f: y + (0.2 if variant == "staff" else -0.2) for f, y in pred.items()}
    res = pc.check_ferrum_monocle_stability(pred, observed, cuts=(60, 120, 180))
    assert res["ok"], res


def test_ferrum_monocle_negative_controls(full):
    pred = _monocle_px(full, 300.0)
    drifted = {f: y + (f / FRAMES) * 6.0 for f, y in pred.items()}
    assert pc.check_ferrum_monocle_stability(pred, drifted)["ok"] is False
    jump = {f: y + (4.0 if f >= 100 else 0.0) for f, y in pred.items()}
    assert pc.check_ferrum_monocle_stability(pred, jump)["ok"] is False
    # the same jump AT a cut is excluded from the step limit
    only_step = pc.check_ferrum_monocle_stability(pred, jump, cuts=(99,), drift_tol=10.0)
    assert only_step["step_px"] <= 2.5


def test_nine_camera_scale_in_range(scene):
    res = pc.check_nine_camera_scale(scene)
    assert res["ok"], res
    assert set(res["ratios"]) == {"cog_wide_blank", "cog_close_blank"}


def test_nine_camera_scale_out_of_range(scene):
    setup = scene.setups[0].model_copy(deep=True)
    setup.cast_marks["nine"].scale *= 1.5
    broken = type("S", (), {"setups": [setup]})()
    assert pc.check_nine_camera_scale(broken)["ok"] is False


def test_csv_report(tmp_path, full):
    res = {
        "curves": pc.compare_full_vs_sliced_curves(full, full),
        "teeth": {"ok": False, "max_offset": 0.5},
    }
    out = pc.write_continuity_csv(tmp_path / "out" / "c.csv", res)
    rows = out.read_text(encoding="utf-8").splitlines()
    assert rows[0] == "check,ok,metrics"
    assert rows[1].startswith("curves,1,") and rows[2].startswith("teeth,0,")


def test_uv_quad_helpers():
    quad = [(0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (2.0, 0.0, 4.0), (0.0, 0.0, 4.0)]
    assert mm.uv_to_quad_local((0.5, 0.5), quad) == (1.0, 0.0, 2.0)
    assert mm.uv_to_quad_local((1.0, 1.0), quad) == (2.0, 0.0, 4.0)
    wide = [(0.0, 0.0, 0.0), (3.0, 0.0, 0.0), (3.0, 0.0, 4.0), (0.0, 0.0, 4.0)]
    assert mm.quad_edge_scales(quad, wide) == pytest.approx((1.5, 1.0))
    assert mm.SCHEMA == "slate-stage/monocle-measure/v1"

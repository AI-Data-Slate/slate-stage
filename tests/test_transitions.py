"""Tests for pure-Python shot transitions, pose blending, and history flushing."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender"))

from rigs.poses import layered_performance_plan  # noqa: E402

from slate_stage.schema import Scene  # noqa: E402
from slate_stage.transitions import (  # noqa: E402
    extract_boundaries,
    hard_cut_frames,
    history_flush_frames,
    pose_blend_schedule,
    trim_history_at_cuts,
)
from slate_stage.validate import load_scene  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def _make_scene(beats, setups=None, moves=(), cast=None) -> Scene:
    if setups is None:
        setups = [
            {
                "id": "wide",
                "set_ref": "r",
                "camera_pos": [0.0, -8.0, 1.35],
                "camera_rotation": [90.0, 0.0, 0.0],
            },
            {
                "id": "close",
                "set_ref": "r",
                "camera_pos": [2.0, -4.0, 1.35],
                "camera_rotation": [90.0, 0.0, 0.0],
            },
        ]
    if cast is None:
        cast = [
            {
                "id": "ferrum",
                "rig_ref": "adept_v3",
                "setup_id": setups[0]["id"],
                "facing": "left",
            },
            {
                "id": "nine",
                "rig_ref": "skull_mk3",
                "setup_id": setups[-1]["id"],
                "facing": "right",
            },
        ]
    return Scene.model_validate(
        {
            "meta": {"fps": 24, "resolution": [1920, 1080], "aspect": "16:9"},
            "cast": cast,
            "setups": setups,
            "beats": beats,
            "camera_moves": list(moves),
            "audio": {"stems": [], "cues_ref": "cues.json"},
        }
    )


def test_extract_boundaries_infers_hard_cut_and_hold():
    scene = _make_scene(
        beats=[
            {
                "id": "b1",
                "t_start": 0.0,
                "t_end": 1.0,
                "actor_id": "ferrum",
                "setup_id": "wide",
                "actions": {"pose": "rest"},
            },
            {
                "id": "b2",
                "t_start": 1.0,
                "t_end": 2.0,
                "actor_id": "ferrum",
                "setup_id": "wide",
                "actions": {"pose": "smug"},
            },
            {
                "id": "b3",
                "t_start": 2.0,
                "t_end": 3.0,
                "actor_id": "nine",
                "setup_id": "close",
                "actions": {"pose": "alarm"},
            },
        ]
    )
    bounds = extract_boundaries(scene)
    assert [b.beat_id for b in bounds] == ["b1", "b2", "b3"]
    assert bounds[0].is_hard_cut is False
    assert bounds[1].cut_type == "hold"
    assert bounds[1].is_hard_cut is False
    assert bounds[1].flush_history is False
    assert bounds[1].pose_ease_frames == 6
    assert bounds[2].cut_type == "hard_cut"
    assert bounds[2].is_hard_cut is True
    assert bounds[2].flush_history is True
    assert bounds[2].pose_ease_frames == 0


def test_extract_boundaries_glass_ref_sets_expect_lighting_shift():
    setups = [
        {
            "id": "green",
            "set_ref": "r",
            "camera_pos": [0.0, -8.0, 1.35],
            "glass_ref": "a.png",
        },
        {
            "id": "amber",
            "set_ref": "r",
            "camera_pos": [0.0, -8.0, 1.35],
            "glass_ref": "b.png",
        },
    ]
    scene = _make_scene(
        setups=setups,
        beats=[
            {
                "id": "b1",
                "t_start": 0.0,
                "t_end": 1.0,
                "actor_id": "ferrum",
                "setup_id": "green",
                "actions": {},
            },
            {
                "id": "b2",
                "t_start": 1.0,
                "t_end": 2.0,
                "actor_id": "ferrum",
                "setup_id": "amber",
                "actions": {},
                "transition": {"cut_type": "hold"},
            },
        ],
    )
    bounds = extract_boundaries(scene)
    assert bounds[1].expect_lighting_shift is True


def test_hard_cut_frames_marks_cut_and_skips_smooth_move_arrival():
    scene = _make_scene(
        beats=[
            {
                "id": "b1",
                "t_start": 0.0,
                "t_end": 1.0,
                "actor_id": "ferrum",
                "setup_id": "wide",
                "actions": {},
            },
            {
                "id": "b2",
                "t_start": 1.0,
                "t_end": 2.0,
                "actor_id": "nine",
                "setup_id": "close",
                "actions": {},
            },
            {
                "id": "b3",
                "t_start": 2.0,
                "t_end": 3.0,
                "actor_id": "ferrum",
                "setup_id": "wide",
                "actions": {},
            },
        ],
        moves=[
            {
                "id": "m1",
                "setup_id": "close",
                "target_setup_id": "wide",
                "t_start": 1.5,
                "t_end": 2.0,
            }
        ],
    )
    # 73 frames covering 0.0..3.0s at 24fps.
    # Hard cut at t=1.0s (frame 25 -> outgoing frame 24).
    # Smooth move close->wide from t=1.5..2.0s arrives continuously at wide on frame 49: no cut!
    cuts = hard_cut_frames(scene, start_s=0.0, frame_count=73, fps=24)
    assert cuts == {24}


def test_hard_cut_frames_sample_scene_cut_after_move_end():
    scene, errors = load_scene(REPO / "scenes" / "sample.yaml")
    assert errors == [] and scene is not None
    # In sample.yaml: move left->right runs 2..8s; at t=8.0s (frame 193) move wins
    # on right_station; at frame 194 nine_close cuts back to left_station -> cut on 193.
    cuts = hard_cut_frames(scene, start_s=0.0, frame_count=241, fps=24)
    assert 193 in cuts
    assert 192 not in cuts


def test_pose_blend_schedule_and_layered_plan_ease_on_hold_and_snap_on_cut():
    scene = _make_scene(
        beats=[
            {
                "id": "b1",
                "t_start": 0.0,
                "t_end": 1.0,
                "actor_id": "ferrum",
                "setup_id": "wide",
                "actions": {"pose": "rest"},
            },
            {
                "id": "b2",
                "t_start": 1.0,
                "t_end": 2.0,
                "actor_id": "ferrum",
                "setup_id": "wide",
                "actions": {"pose": "smug"},
                "transition": {"cut_type": "hold", "pose_ease_frames": 4},
            },
            {
                "id": "b3",
                "t_start": 2.0,
                "t_end": 3.0,
                "actor_id": "ferrum",
                "setup_id": "close",
                "actions": {"pose": "alarm"},
            },
        ]
    )
    sched = pose_blend_schedule(scene, "ferrum", start_frame=22, frame_count=30, fps=24)
    # Frame 24 is beat b2 start (t=1.0s): starts easing from rest -> smug (alpha=0.0)
    assert sched[24] == ("rest", "smug", 0.0)
    assert sched[26][0] == "rest" and sched[26][1] == "smug"
    assert sched[26][2] == pytest.approx(0.5)
    assert sched[28] == ("smug", "smug", 1.0)
    # Frame 48 is beat b3 start (t=2.0s, hard cut): snaps immediately to alarm
    assert sched[48] == ("alarm", "alarm", 1.0)

    # Verify layered_performance_plan eases non-speech channels and preserves speech channels
    frames = list(range(23, 30))
    plan = {
        ("ferrum", "head_tilt"): [(f, 0.0) for f in frames],
        ("ferrum", "grille"): [(f, 0.4) for f in frames],
    }
    layered = layered_performance_plan(
        plan, scene, start_frame=23, frame_count=7, fps=24, lead_s=0.0
    )
    tilts = dict(layered[("ferrum", "head_tilt")])
    # Ferrum smug has head_tilt=4.0, rest=0.0
    assert tilts[23] == pytest.approx(0.0)
    assert tilts[24] == pytest.approx(0.0)
    assert 0.0 < tilts[25] < tilts[26] < tilts[27] < 4.0
    assert tilts[26] == pytest.approx(2.0)
    assert tilts[28] == pytest.approx(4.0)
    # Speech channel untouched
    assert layered[("ferrum", "grille")] == [(f, 0.4) for f in frames]


def test_pose_blend_schedule_hard_cut_with_explicit_entry_pose():
    scene = _make_scene(
        beats=[
            {
                "id": "b1",
                "t_start": 0.0,
                "t_end": 1.0,
                "actor_id": "ferrum",
                "setup_id": "wide",
                "actions": {"pose": "rest"},
            },
            {
                "id": "b2",
                "t_start": 1.0,
                "t_end": 2.0,
                "actor_id": "ferrum",
                "setup_id": "close",
                "actions": {"pose": "smug"},
                "transition": {
                    "cut_type": "hard_cut",
                    "entry_pose": "droop",
                    "pose_ease_frames": 4,
                },
            },
        ]
    )
    sched = pose_blend_schedule(scene, "ferrum", start_frame=24, frame_count=6, fps=24)
    assert sched[24] == ("droop", "smug", 0.0)
    assert sched[26] == ("droop", "smug", pytest.approx(0.5))
    assert sched[28] == ("smug", "smug", 1.0)


def test_trim_history_at_cuts_flushes_pre_cut_frames():
    scene = _make_scene(
        beats=[
            {
                "id": "b1",
                "t_start": 0.0,
                "t_end": 1.0,
                "actor_id": "ferrum",
                "setup_id": "wide",
                "actions": {},
            },
            {
                "id": "b2",
                "t_start": 1.0,
                "t_end": 2.0,
                "actor_id": "nine",
                "setup_id": "close",
                "actions": {},
            },
        ]
    )
    flushes = history_flush_frames(scene, fps=24, lead_s=0.0)
    assert flushes == {24}

    history = {("nine", "bob"): [(f, float(f)) for f in range(16, 24)]}
    # Window starting right on cut frame 24 -> all pre-cut frames flushed
    trimmed_at_cut = trim_history_at_cuts(history, flushes, start_frame=24)
    assert trimmed_at_cut[("nine", "bob")] == []

    # Window starting 3 frames after cut (start_frame=27) -> keeps post-cut frames 24..26 only
    history_after = {("nine", "bob"): [(f, float(f)) for f in range(19, 27)]}
    trimmed_after = trim_history_at_cuts(history_after, flushes, start_frame=27)
    assert [f for f, _ in trimmed_after[("nine", "bob")]] == [24, 25, 26]


# --- review-fix regressions (PR #29 independent review) --------------------


def _two_setup_beats(t_cut: float, t_end: float = 2.0):
    return [
        {
            "id": "b1",
            "t_start": 0.0,
            "t_end": t_cut,
            "actor_id": "ferrum",
            "setup_id": "wide",
            "actions": {"pose": "rest"},
        },
        {
            "id": "b2",
            "t_start": t_cut,
            "t_end": t_end,
            "actor_id": "ferrum",
            "setup_id": "close",
            "actions": {"pose": "smug"},
            "transition": {"cut_type": "hard_cut", "entry_pose": "droop", "pose_ease_frames": 1},
        },
    ]


def test_fractional_cut_maps_to_first_sample_at_or_after_boundary():
    from slate_stage.transitions import boundary_local_frame

    scene = _make_scene(beats=_two_setup_beats(0.51))
    scene = scene.model_copy(update={"meta": scene.meta.model_copy(update={"fps": 10})})
    # samples at 0.0, 0.1 ... 0.5, 0.6: the camera first changes at 0.6 = frame 7.
    (b,) = [b for b in extract_boundaries(scene) if b.beat_id == "b2"]
    assert b.frame == 7
    assert boundary_local_frame(scene, b, 10, 0.0) == 7
    assert hard_cut_frames(scene, 0.0, 20, fps=10) == {6}
    # One-frame entry pose is not lost: the schedule keeps it at the cut sample.
    sched = pose_blend_schedule(scene, "ferrum", 0, 12, fps=10)
    assert sched[6][:2] == ("droop", "smug") and sched[6][2] == pytest.approx(0.0)
    assert sched[7] == ("smug", "smug", 1.0)


def test_sample_scene_cut_is_out_193_in_194():
    from slate_stage.transitions import boundary_local_frame

    scene, errors = load_scene(REPO / "scenes" / "sample.yaml")
    assert errors == [] and scene is not None
    cut_frames = {
        boundary_local_frame(scene, b, scene.meta.fps)
        for b in extract_boundaries(scene)
        if b.is_hard_cut
    }
    assert 194 in cut_frames and 193 not in cut_frames


def test_smooth_move_arrival_is_not_a_cut_and_off_grid_move_edges_are():
    from slate_stage.transitions import camera_cuts

    scene = _make_scene(
        beats=[
            {
                "id": "b1",
                "t_start": 0.0,
                "t_end": 1.0,
                "actor_id": "ferrum",
                "setup_id": "wide",
                "actions": {},
            },
            {
                "id": "b2",
                "t_start": 1.0,
                "t_end": 3.0,
                "actor_id": "ferrum",
                "setup_id": "close",
                "actions": {},
            },
        ],
        moves=[
            {
                "id": "m",
                "setup_id": "wide",
                "target_setup_id": "close",
                "t_start": 0.0,
                "t_end": 1.0,
            }
        ],
    )
    # b2's cut-to-close at t=1.0 coincides with the move arriving at close: no cut.
    assert camera_cuts(scene) == []
    assert [b.is_hard_cut for b in extract_boundaries(scene)] == [False, False]


def test_flush_inside_window_matches_full_render():
    from rigs.nine import FLUSH_KEY, pose_for_frame

    # tilt steps 0 -> 2 exactly at cut frame 30.
    full = {"tilt": [(f, 0.0 if f < 30 else 2.0) for f in range(20, 60)]}
    cropped_at_cut = {"tilt": [(f, v) for f, v in full["tilt"] if f >= 30]}
    ref = pose_for_frame(cropped_at_cut, 30, 1).tilt_deg
    unflushed = pose_for_frame(full, 20, 11).tilt_deg  # video frame 30
    assert unflushed != pytest.approx(ref)  # the bug: re-eases across the cut
    flushed = dict(full, **{FLUSH_KEY: [(30, 0.0)]})
    assert pose_for_frame(flushed, 20, 11).tilt_deg == pytest.approx(ref)
    assert pose_for_frame(flushed, 20, 14).tilt_deg == pytest.approx(
        pose_for_frame(cropped_at_cut, 30, 4).tilt_deg
    )


def test_with_history_carries_flush_frames():
    from rigs.poses import with_history

    out = with_history({"tilt": [(5, 1.0)]}, {}, "nine", [30, 12])
    assert out["_flush"] == [(12, 0.0), (30, 0.0)]
    assert "_flush" not in with_history({"tilt": [(5, 1.0)]}, {}, "nine")


def test_interrupted_blend_continues_from_effective_offset():
    scene = _make_scene(
        beats=[
            {
                "id": "b1",
                "t_start": 0.0,
                "t_end": 1.0,
                "actor_id": "ferrum",
                "setup_id": "wide",
                "actions": {"pose": "rest"},
            },
            {
                "id": "b2",
                "t_start": 1.0,
                "t_end": 1.0 + 2 / 24,
                "actor_id": "ferrum",
                "setup_id": "wide",
                "actions": {"pose": "alarm"},
            },
            {
                "id": "b3",
                "t_start": 1.0 + 2 / 24,
                "t_end": 3.0,
                "actor_id": "ferrum",
                "setup_id": "wide",
                "actions": {"pose": "rest"},
            },
        ]
    )
    from slate_stage.transitions import pose_mix_schedule

    mixes = pose_mix_schedule(scene, "ferrum", 40, 24)

    def alarm_weight(frame: int) -> float:
        return sum(w for n, w in mixes[frame] if n == "alarm")

    peak = alarm_weight(25)
    assert 0.0 < peak < 1.0
    # Returning to rest must continue from the partial blend, never jump to full alarm.
    series = [alarm_weight(f) for f in range(24, 34)]
    assert max(series) <= peak + 1e-9 or series.index(max(series)) <= 2
    assert all(b <= a + 1e-9 for a, b in zip(series[2:], series[3:], strict=False))
    assert alarm_weight(24 + 12) == pytest.approx(0.0)


def test_blank_entry_pose_is_not_an_entry_pose():
    from slate_stage.transitions import entry_pose_of

    class Tr:
        entry_pose = "   "

    assert entry_pose_of(Tr()) is None
    assert entry_pose_of(None) is None

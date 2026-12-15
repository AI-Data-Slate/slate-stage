"""Round-3 regression tests: camera-derived cuts, cut events, QA evidence and controls."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender"))

from rigs.poses import layered_performance_plan  # noqa: E402
from test_qa_transitions import _render_pattern  # noqa: E402

from slate_stage.qa.contact_sheet import build_transition_contact_sheet  # noqa: E402
from slate_stage.qa.ssim import UsageError  # noqa: E402
from slate_stage.qa.transitions import evaluate_transitions  # noqa: E402
from slate_stage.schema import Scene  # noqa: E402
from slate_stage.transitions import (  # noqa: E402
    camera_cuts,
    cut_events,
    history_flush_frames,
)
from slate_stage.validate import validate_semantics  # noqa: E402


def _setups():
    return [
        {"id": "a", "set_ref": "r", "camera_pos": [0.0, -8.0, 1.35], "camera_lens_mm": 50.0},
        {"id": "b", "set_ref": "r", "camera_pos": [0.0, -8.0, 1.35], "camera_lens_mm": 85.0},
        {"id": "c", "set_ref": "r", "camera_pos": [3.0, -8.0, 1.35], "camera_lens_mm": 50.0},
    ]


def _beat(bid, t0, t1, setup, actor="nine", **kw):
    return {
        "id": bid,
        "t_start": t0,
        "t_end": t1,
        "actor_id": actor,
        "setup_id": setup,
        "actions": {},
        **kw,
    }


def _scene(beats, moves=(), fps=10):
    return Scene.model_validate(
        {
            "meta": {"fps": fps, "resolution": [160, 90], "aspect": "16:9"},
            "cast": [
                {"id": "nine", "rig_ref": "skull_mk3", "setup_id": "a", "facing": "right"},
                {"id": "ferrum", "rig_ref": "adept_v3", "setup_id": "c", "facing": "left"},
            ],
            "setups": _setups(),
            "beats": beats,
            "camera_moves": list(moves),
            "audio": {"stems": [], "cues_ref": "cues.json"},
        }
    )


def _lens_move_scene():
    return _scene(
        [
            _beat("b1", 0.0, 1.0, "a"),
            _beat("b2", 1.0, 2.0, "b", transition={"cut_type": "camera_move"}),
        ],
        moves=[
            {"id": "m", "setup_id": "a", "target_setup_id": "b", "t_start": 0.0, "t_end": 1.0}
        ],
    )


def test_continuous_lens_move_has_no_false_cuts():
    scene = _lens_move_scene()
    assert camera_cuts(scene) == []
    assert history_flush_frames(scene, 10) == set()


def test_continuous_lens_move_validates_with_declared_camera_move():
    scene = _lens_move_scene()
    errors = validate_semantics(scene, Path("scene.yaml"), strict_continuity=True)
    assert [e for e in errors if "camera jumps" in e or "does not cut" in e] == []


def test_camera_only_cut_is_a_cut_event():
    # Off-beat setup jump: no beat starts at 0.55 but the camera cuts there.
    scene = _scene([_beat("b1", 0.0, 0.55, "a"), _beat("b2", 0.55, 1.0, "c")])
    events = cut_events(scene, 10)
    assert [e.t for e in events] == [0.55]
    assert events[0].frame == 7  # first sample at/after 0.55s at 10 fps, 1-based


def test_simultaneous_beats_collapse_to_one_cut_event():
    scene = _scene(
        [
            _beat("b1", 0.0, 0.5, "a", "nine"),
            _beat("b2", 0.5, 1.0, "c", "ferrum"),
            _beat("b3", 0.5, 1.0, "c", "nine"),
        ]
    )
    assert len(cut_events(scene, 10)) == 1


def test_identical_transform_setup_change_is_not_delayed_a_frame():
    setups = _setups()
    setups[2] = {**setups[0], "id": "c"}
    scene = _scene([_beat("b1", 0.0, 0.5, "a"), _beat("b2", 0.5, 1.0, "c")])
    setup_cls = type(scene.setups[0])
    scene = scene.model_copy(update={"setups": [setup_cls.model_validate(s) for s in setups]})
    (ev,) = cut_events(scene, 10)
    assert ev.frame == 6


def test_interrupted_blend_keeps_effective_offset_through_layering():
    scene = _scene(
        [
            _beat("b1", 0.0, 1.0, "a", "ferrum", actions={"pose": "rest"}),
            _beat("b2", 1.0, 1.0 + 2 / 24, "a", "ferrum", actions={"pose": "alarm"}),
            _beat("b3", 1.0 + 2 / 24, 3.0, "a", "ferrum", actions={"pose": "droop"}),
        ],
        fps=24,
    )
    plan = {("ferrum", "tilt"): [(f, 0.0) for f in range(0, 60)]}
    out = layered_performance_plan(plan, scene, 0, 60, 24, 0.0)
    series = [v for _, v in out[("ferrum", "tilt")]]
    # No jump back to zero on the first frame after the interruption.
    steps = [abs(b - a) for a, b in zip(series, series[1:], strict=False)]
    assert max(steps) < 0.5 * (max(abs(v) for v in series) or 1.0) + 1e-9


def _frames(tmp_path, n, cut_at, skip=()):
    for f in range(1, n + 1):
        if f in skip:
            continue
        _render_pattern(tmp_path / f"preview{f:04d}.png", "shot_a" if f < cut_at else "shot_b")


def test_qa_fails_when_cut_frames_are_missing(tmp_path):
    scene = _scene([_beat("b1", 0.0, 0.5, "a"), _beat("b2", 0.5, 1.0, "c")])
    _frames(tmp_path, 10, 6, skip=(5, 6, 7))
    res, _ = evaluate_transitions(scene, tmp_path)
    assert not res.passed
    assert any("cut_evidence" in r for r in res.reasons)


def test_qa_one_discontinuity_cannot_satisfy_two_cuts(tmp_path):
    scene = _scene(
        [_beat("b1", 0.0, 0.5, "a"), _beat("b2", 0.5, 0.7, "c"), _beat("b3", 0.7, 1.0, "a")]
    )
    _frames(tmp_path, 10, 7)  # one discontinuity at frame 7 only
    res, _ = evaluate_transitions(scene, tmp_path)
    assert not res.passed


def test_qa_camera_only_cut_is_checked(tmp_path):
    scene = _scene([_beat("b1", 0.0, 0.55, "a"), _beat("b2", 0.55, 1.0, "c")])
    _frames(tmp_path, 10, 7)
    res, report = evaluate_transitions(scene, tmp_path)
    assert res.passed, res.reasons
    assert len(report["cuts_checked"]) == 1


@pytest.mark.parametrize(
    "kw",
    [
        {"cut_threshold": float("nan")},
        {"cut_threshold": 0.0},
        {"cut_tolerance_frames": -1},
        {"freeze_frames": 0},
        {"start_s": -1.0},
        {"max_width": 0},
        {"luma_drift_abs": float("inf")},
    ],
)
def test_qa_rejects_unusable_controls(tmp_path, kw):
    scene = _scene([_beat("b1", 0.0, 0.5, "a"), _beat("b2", 0.5, 1.0, "c")])
    _frames(tmp_path, 10, 6)
    with pytest.raises(UsageError):
        evaluate_transitions(scene, tmp_path, **kw)


def test_contact_sheet_raises_on_missing_cut_frame(tmp_path):
    scene = _scene([_beat("b1", 0.0, 0.5, "a"), _beat("b2", 0.5, 1.0, "c")])
    _frames(tmp_path, 10, 6, skip=(6,))
    with pytest.raises(UsageError):
        build_transition_contact_sheet(scene, tmp_path, tmp_path / "sheet.png")


@pytest.mark.parametrize(
    "interval",
    [
        (2.0, 1.0),  # reversed
        (1.0, 1.0),  # empty
        (-5.0, -1.0),  # negative
        (0.0, float("inf")),  # non-finite
    ],
)
def test_qa_rejects_malformed_speech_intervals(tmp_path, interval):
    import json

    scene = _scene([_beat("b1", 0.0, 0.5, "a"), _beat("b2", 0.5, 1.0, "c")])
    _frames(tmp_path, 10, 6)
    cues = tmp_path / "cues.json"
    cues.write_text(
        json.dumps({"turns": [{"speech_start_s": interval[0], "speech_end_s": interval[1]}]}),
        encoding="utf-8",
    )
    with pytest.raises(UsageError):
        evaluate_transitions(scene, tmp_path, cues_path=cues)


def _two_cut_scene():
    # Cuts at 0.5s (frame 6) and 0.7s (frame 8) at 10 fps.
    return _scene(
        [_beat("b1", 0.0, 0.5, "a"), _beat("b2", 0.5, 0.7, "c"), _beat("b3", 0.7, 1.0, "a")]
    )


def _kind_frames(tmp_path, kinds):
    for f, kind in enumerate(kinds, start=1):
        _render_pattern(tmp_path / f"preview{f:04d}.png", kind)


def test_qa_ordered_matching_assigns_distinct_chronological_discontinuities(tmp_path):
    # Discontinuities at frames 5 and 7 (a|a|a|a|b|b|a|a|a|a): cut 6 -> 5, cut 8 -> 7.
    _kind_frames(tmp_path, ["shot_a"] * 4 + ["shot_b"] * 2 + ["shot_a"] * 4)
    res, report = evaluate_transitions(_two_cut_scene(), tmp_path)
    assert res.passed, res.reasons
    assert [c["matched_frame"] for c in report["cuts_checked"]] == [5, 7]


def test_qa_ordered_matching_never_crosses_matches_with_wide_tolerance(tmp_path):
    _kind_frames(tmp_path, ["shot_a"] * 4 + ["shot_b"] * 2 + ["shot_a"] * 4)
    res, report = evaluate_transitions(_two_cut_scene(), tmp_path, cut_tolerance_frames=2)
    matched = [c["matched_frame"] for c in report["cuts_checked"]]
    assert matched == sorted(matched) and len(set(matched)) == len(matched)
    assert matched == [5, 7]
    assert res.passed, res.reasons


def test_qa_huge_tolerance_is_bounded_by_available_frames(tmp_path):
    scene = _scene([_beat("b1", 0.0, 0.5, "a"), _beat("b2", 0.5, 1.0, "c")])
    _frames(tmp_path, 10, 6)
    res, report = evaluate_transitions(scene, tmp_path, cut_tolerance_frames=10**9)
    assert res.passed, res.reasons
    assert report["cuts_checked"][0]["matched_frame"] == 6

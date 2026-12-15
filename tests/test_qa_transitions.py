"""Synthetic Pillow tests for temporal transition QA and cut-pair contact sheets."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw

from slate_stage.qa.contact_sheet import (
    STRIP_H,
    build_transition_contact_sheet,
)
from slate_stage.qa.contact_sheet import (
    main as contact_sheet_main,
)
from slate_stage.qa.transitions import evaluate_transitions
from slate_stage.qa.transitions import main as transitions_main
from slate_stage.schema import Scene


def _render_pattern(path: Path, kind: str, shift: int = 0, tint=(0, 0, 0)) -> None:
    w, h = 160, 90
    im = Image.new("RGB", (w, h), (30 + tint[0], 30 + tint[1], 30 + tint[2]))
    draw = ImageDraw.Draw(im)
    if kind == "shot_a":
        draw.rectangle([10 + shift, 10, 70 + shift, 80], fill=(220, 80, 60))
        draw.ellipse([95, 20, 145, 70], fill=(60, 150, 210))
    elif kind == "shot_b":
        draw.rectangle([0, 0, w, h // 2], fill=(20, 90, 60))
        draw.polygon([(20 + shift, 80), (80 + shift, 15), (140 + shift, 80)], fill=(240, 220, 90))
    elif kind == "flash":
        draw.rectangle([0, 0, w, h], fill=(250, 250, 250))
    elif kind == "bright_a":
        im = Image.new("RGB", (w, h), (150, 150, 150))
        draw = ImageDraw.Draw(im)
        draw.rectangle([10, 10, 70, 80], fill=(250, 140, 120))
        draw.ellipse([95, 20, 145, 70], fill=(120, 200, 250))
    elif kind == "warm_a":
        im = Image.new("RGB", (w, h), (80, 30, 10))
        draw = ImageDraw.Draw(im)
        draw.rectangle([10, 10, 70, 80], fill=(255, 80, 20))
        draw.ellipse([95, 20, 145, 70], fill=(140, 120, 60))
    im.save(path)


def _beat(bid: str, t0: float, t1: float, actor: str = "nine", setup: str = "s1", **kw) -> dict:
    return {
        "id": bid,
        "t_start": t0,
        "t_end": t1,
        "actor_id": actor,
        "setup_id": setup,
        "actions": {},
        **kw,
    }


def _scene(beats, moves=(), setups=None) -> Scene:
    if setups is None:
        setups = [
            {"id": "s1", "set_ref": "r", "camera_pos": [0.0, -8.0, 1.35]},
            {"id": "s2", "set_ref": "r", "camera_pos": [2.0, -8.0, 1.35]},
        ]
    return Scene.model_validate(
        {
            "meta": {"fps": 10, "resolution": [160, 90], "aspect": "16:9"},
            "cast": [
                {"id": "nine", "rig_ref": "skull_mk3", "setup_id": "s1", "facing": "right"},
                {"id": "ferrum", "rig_ref": "adept_v3", "setup_id": "s2", "facing": "left"},
            ],
            "setups": setups,
            "beats": beats,
            "camera_moves": list(moves),
            "audio": {"stems": [], "cues_ref": "cues.json"},
        }
    )


def test_clean_scheduled_cut_passes(tmp_path):
    scene = _scene(
        beats=[
            _beat("b1", 0.0, 0.5, "nine", "s1"),
            _beat("b2", 0.5, 1.0, "ferrum", "s2"),
        ]
    )
    # 10 fps -> cut at t=0.5s is frame 6 (frames 1..5 shot_a, 6..10 shot_b)
    for f in range(1, 11):
        _render_pattern(tmp_path / f"preview{f:04d}.png", "shot_a" if f < 6 else "shot_b")

    res, report = evaluate_transitions(scene, tmp_path)
    assert res.passed, res.reasons
    assert report["passed"] is True
    assert len(report["cuts_checked"]) == 1
    assert report["cuts_checked"][0]["matched_frame"] == 6


def test_shifted_cut_fails_timing_and_unexpected_cut(tmp_path):
    scene = _scene(
        beats=[
            _beat("b1", 0.0, 0.5, "nine", "s1"),
            _beat("b2", 0.5, 1.0, "ferrum", "s2"),
        ]
    )
    # Cut happens 3 frames late (at frame 9 instead of frame 6)
    for f in range(1, 11):
        _render_pattern(tmp_path / f"preview{f:04d}.png", "shot_a" if f < 9 else "shot_b")

    res, _ = evaluate_transitions(scene, tmp_path, cut_tolerance_frames=1)
    assert not res.passed
    assert any("cut_timing" in r for r in res.reasons)
    assert any("unexpected_cut" in r for r in res.reasons)


def test_single_frame_flash_detected(tmp_path):
    scene = _scene(
        beats=[
            _beat("b1", 0.0, 1.0, "nine", "s1"),
        ]
    )
    for f in range(1, 11):
        kind = "flash" if f == 5 else "shot_a"
        _render_pattern(tmp_path / f"preview{f:04d}.png", kind)

    res, report = evaluate_transitions(scene, tmp_path)
    assert not res.passed
    assert report["flash_frames"] == [5]
    assert any("flash_frame" in r for r in res.reasons)


def test_abnormal_freeze_during_camera_move_and_speech(tmp_path):
    scene = _scene(
        beats=[
            _beat("b1", 0.0, 1.0, "nine", "s1"),
        ],
        moves=[
            {"id": "m1", "setup_id": "s1", "target_setup_id": "s2", "t_start": 0.1, "t_end": 0.9}
        ],
    )
    # Identical static frames during camera move
    for f in range(1, 11):
        _render_pattern(tmp_path / f"preview{f:04d}.png", "shot_a")

    res, _ = evaluate_transitions(scene, tmp_path, freeze_frames=5)
    assert not res.passed
    assert any("abnormal_freeze" in r for r in res.reasons)

    # Moving scene passes freeze check
    for f in range(1, 11):
        _render_pattern(tmp_path / f"preview{f:04d}.png", "shot_a", shift=f * 3)
    res_ok, _ = evaluate_transitions(scene, tmp_path, freeze_frames=5)
    assert res_ok.passed, res_ok.reasons

    # Speech freeze via cues.json
    cues_path = tmp_path / "cues.json"
    cues_path.write_text(
        json.dumps({"turns": [{"speech_start_s": 0.1, "speech_end_s": 0.9}]}),
        encoding="utf-8",
    )
    scene_no_move = _scene(
        beats=[
            _beat("b1", 0.0, 1.0, "nine", "s1"),
        ]
    )
    for f in range(1, 11):
        _render_pattern(tmp_path / f"preview{f:04d}.png", "shot_a")
    res_speech, _ = evaluate_transitions(
        scene_no_move, tmp_path, freeze_frames=5, cues_path=cues_path
    )
    assert not res_speech.passed
    assert any("abnormal_freeze" in r for r in res_speech.reasons)


def test_intra_shot_lighting_drift_detected_and_opt_in_allowed(tmp_path):
    beats = [
        _beat("b1", 0.0, 0.5, "nine", "s1"),
        _beat("b2", 0.5, 1.0, "nine", "s1"),
    ]
    scene = _scene(beats=beats)
    for f in range(1, 11):
        _render_pattern(tmp_path / f"preview{f:04d}.png", "shot_a" if f < 6 else "bright_a")

    res, _ = evaluate_transitions(scene, tmp_path, unexpected_cut_threshold=0.95)
    assert not res.passed
    assert any("lighting_drift" in r for r in res.reasons)

    # Opt-in clears the lighting drift failure
    beats[1]["transition"] = {"cut_type": "hold", "expect_lighting_shift": True}
    scene_ok = _scene(beats=beats)
    res_ok, _ = evaluate_transitions(scene_ok, tmp_path, unexpected_cut_threshold=0.95)
    assert res_ok.passed, res_ok.reasons


def test_cli_json_and_transition_contact_sheet(tmp_path, capsys):
    scene_yaml = tmp_path / "scene.yaml"
    scene = _scene(
        beats=[
            _beat("b1", 0.0, 0.5, "nine", "s1"),
            _beat("b2", 0.5, 1.0, "ferrum", "s2"),
        ]
    )
    import yaml

    scene_yaml.write_text(yaml.safe_dump(scene.model_dump(mode="json")), encoding="utf-8")
    for f in range(1, 11):
        _render_pattern(tmp_path / f"preview{f:04d}.png", "shot_a" if f < 6 else "shot_b")

    code = transitions_main([str(scene_yaml), str(tmp_path), "--json"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is True

    sheet_path = build_transition_contact_sheet(
        scene, tmp_path, tmp_path / "transitions_sheet.png", cell_width=360
    )
    im = Image.open(sheet_path)
    assert im.size == (720, round(360 * 90 / 160) + STRIP_H)

    # CLI --transitions mode
    cli_sheet = tmp_path / "cli_trans.png"
    assert (
        contact_sheet_main(
            [str(scene_yaml), str(tmp_path), "--transitions", "--out", str(cli_sheet)]
        )
        == 0
    )
    assert cli_sheet.is_file()


def test_speech_intervals_read_the_real_cues_schema(tmp_path):
    from slate_stage.qa.transitions import _load_speech_intervals

    real = Path(__file__).resolve().parents[1] / "scenes" / "ep09_s02_excerpt" / "cues.json"
    intervals = _load_speech_intervals(real)
    assert len(intervals) == 5 and all(b > a for a, b in intervals)


def test_speech_intervals_reject_unrecognized_formats(tmp_path):
    import pytest

    from slate_stage.qa.ssim import UsageError
    from slate_stage.qa.transitions import _load_speech_intervals

    for payload in (
        {"turns": [{"t0": 0.1, "t1": 0.9}]},
        {"cues": [{"start": 0.1, "end": 0.9}]},
        {"turns": [{"speech_start_s": "x", "speech_end_s": 1}]},
        [],
    ):
        path = tmp_path / "cues.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(UsageError):
            _load_speech_intervals(path)

"""RED tests for the Nine Blender rig's baked transform math.

The rig's bpy glue stays thin; all pose math lives in pure helpers so pytest
can verify clamps, frame mapping, hinge angle and the scroll lag without a
Blender install.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender"))


def test_pose_for_frame_maps_video_frames_and_clamps():
    from rigs.nine import pose_for_frame

    plan = {
        "jaw": [(10, 0.0), (11, 1.0), (12, 4.0)],
        "tilt": [(10, 99.0)],
        "push": [(10, -3.0)],
        "hover": [(12, 2.0)],
        "optic": [(10, 0.5)],
    }
    p1 = pose_for_frame(plan, start_frame=10, frame=1)
    p2 = pose_for_frame(plan, start_frame=10, frame=2)
    p3 = pose_for_frame(plan, start_frame=10, frame=3)

    assert p1.jaw == 0.0
    assert p2.jaw == 1.0
    assert p3.jaw == 1.0  # clamped from 4.0
    assert p1.tilt_deg == 5.0  # clamped
    assert p1.push == 1.0  # clamped, positive
    assert p3.hover == 0.5
    assert p1.optic == 0.5


def test_pose_rest_values_when_no_keys():
    from rigs.nine import pose_for_frame

    p = pose_for_frame({}, start_frame=0, frame=1)
    assert (p.jaw, p.optic, p.hover, p.tilt_deg, p.push) == (0.0, 0.0, 0.0, 0.0, 1.0)
    assert p.scroll_deg == 0.0


def test_pose_jaw_angle_matches_gain_and_scroll_lags():
    from rigs.nine import pose_for_frame

    plan = {"jaw": [(1, 1.0)], "tilt": [(1, 4.0)], "hover": [(1, 0.5)]}
    p = pose_for_frame(plan, start_frame=1, frame=1)
    assert p.jaw_angle_deg == pytest.approx(8.0)
    assert p.scroll_deg == pytest.approx(-0.5)  # -tilt*0.25 + hover*1.0
    assert abs(p.scroll_deg) <= 1.2


def test_scale_from_push_never_mirrors():
    from rigs.nine import scale_from_push

    assert scale_from_push(1.0) == pytest.approx((1.0, 1.0, 1.0))
    assert scale_from_push(1.05) == pytest.approx((1.05, 1.05, 1.05))
    assert scale_from_push(-9.0) == pytest.approx((1.0, 1.0, 1.0))
    assert all(v > 0 for v in scale_from_push(9.0))


def test_calibrated_hinge_limits_both_slopes_without_moving_closures():
    from rigs.nine import pose_for_frame

    values = [0.0] + [0.5] * 9 + [0.0, 1.0, 0.0]
    plan = {"jaw": list(enumerate(values))}
    poses = [pose_for_frame(plan, 0, i + 1) for i in range(len(values))]
    assert [p.jaw for p in poses] == values
    # driven cue (1.2x) clamped to +/-0.199 per frame; closures stay closed
    assert [p.jaw_angle_deg / 8 for p in poses] == pytest.approx(
        [0, 0.199, 0.398, 0.597, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0, 0.199, 0]
    )


def test_held_vowel_renders_at_its_own_drive_and_is_causal():
    from rigs.nine import pose_for_frame

    held = {"jaw": [(i, 0.5) for i in range(30)]}
    opens = [pose_for_frame(held, 0, i + 1).jaw_angle_deg / 8 for i in range(30)]
    assert opens == pytest.approx([0.6] * 30)  # no pre-roll, no attenuation
    # sustained low vowel from silence is not lifted by lookahead
    low = {"jaw": [(i, 0.0 if i < 3 else 0.10) for i in range(12)]}
    lo = [pose_for_frame(low, 0, i + 1).jaw_angle_deg / 8 for i in range(12)]
    assert lo[:3] == [0, 0, 0] and lo[3:] == pytest.approx([0.12] * 9)
    # a closure in the future never changes earlier frames
    a = {"jaw": [(i, 0.5) for i in range(10)] + [(10, 0.0)]}
    b = {"jaw": [(i, 0.5) for i in range(10)]}
    for i in range(10):
        assert pose_for_frame(a, 0, i + 1).jaw_angle_deg == pose_for_frame(
            b, 0, i + 1
        ).jaw_angle_deg
    # non-monotonic query order still matches the sequential result
    seq = [pose_for_frame(a, 0, i + 1).jaw_angle_deg for i in range(11)]
    assert pose_for_frame(a, 0, 5).jaw_angle_deg == seq[4]


def test_cavity_right_corner_fades_inside_the_fixed_teeth():
    from PIL import Image

    from slate_stage.rigs.jaw_cut import jaw_cut_masks

    src = Image.new("RGBA", (100, 200), "white")
    keep, fill = jaw_cut_masks(src, {"x": [40, 80], "search_y": [45, 50], "up": 5})
    assert keep.getpixel((76, 82)) == 255
    assert 0 < fill.getpixel((76, 82)) < fill.getpixel((76, 88)) <= 255
    assert fill.getpixel((60, 82)) == 255


def test_push_accent_eases_instead_of_stepping():
    """A 5% depth accent ramps over several frames: no sudden scale pop."""
    from rigs.nine import PUSH_EASE_FRAMES, pose_for_frame

    # dense per-frame plan, as ops_perform.build_bake_plan produces
    plan = {"push": [(f, 1.05 if 10 <= f < 60 else 1.0) for f in range(1, 100)]}
    pushes = [pose_for_frame(plan, 1, f).push for f in range(1, 100)]
    steps = [abs(b - a) for a, b in zip(pushes, pushes[1:], strict=False)]
    # eased: the largest per-frame change is a fraction of the 0.05 accent
    assert max(steps) < 0.05 / 3
    # reaches the target by the end of the ramp, holds, then returns
    assert pushes[10 + PUSH_EASE_FRAMES - 1] == pytest.approx(1.05)
    assert pushes[40] == pytest.approx(1.05)
    assert pushes[-1] == pytest.approx(1.0)
    # monotonic up then monotonic down (no overshoot, never mirrored)
    assert all(1.0 <= p <= 1.05 + 1e-9 for p in pushes)


def test_hover_and_tilt_steps_are_eased():
    """A performance whose hover/tilt start with a jump must not pop."""
    from rigs.nine import pose_for_frame

    # dense plan: rest until frame 42, then the curve starts at -0.47 / 2.5 deg
    plan = {
        "hover": [(f, 0.0 if f < 42 else -0.47) for f in range(40, 80)],
        "tilt": [(f, 0.0 if f < 42 else 2.5) for f in range(40, 80)],
    }
    poses = [pose_for_frame(plan, 40, f) for f in range(1, 41)]
    hov = [p.hover for p in poses]
    tilt = [p.tilt_deg for p in poses]
    assert max(abs(b - a) for a, b in zip(hov, hov[1:], strict=False)) < 0.47 / 2
    assert max(abs(b - a) for a, b in zip(tilt, tilt[1:], strict=False)) < 2.5 / 2
    assert hov[0] == 0.0 and hov[-1] == pytest.approx(-0.47)
    assert tilt[-1] == pytest.approx(2.5)
    # a window that opens inside a held value does not ramp in
    held = {"push": [(f, 1.05) for f in range(10, 40)]}
    assert pose_for_frame(held, 10, 1).push == pytest.approx(1.05)


def test_jaw_drive_scales_angle_and_clamps_without_changing_jaw_channel():
    from rigs.nine import pose_for_frame

    plan = {"jaw": [(1, 0.5), (8, 0.25), (15, 0.0)]}
    base = pose_for_frame(plan, start_frame=1, frame=1)
    assert base.jaw_angle_deg == pytest.approx(4.8)
    p = pose_for_frame(plan, start_frame=1, frame=1, jaw_drive=2.0)
    assert p.jaw == pytest.approx(0.5)  # cue channel untouched (sync)
    assert p.jaw_angle_deg == pytest.approx(8.0)
    # cue drops 1.0 -> 0.5 in one frame; render falls at most 0.199 per frame
    assert pose_for_frame(plan, 1, 8, jaw_drive=2.0).jaw_angle_deg == pytest.approx(
        0.801 * 8
    )
    assert pose_for_frame(plan, 1, 15, jaw_drive=2.0).jaw_angle_deg == 0.0
    # never exceeds the rig's full-open angle
    big = pose_for_frame({"jaw": [(1, 1.0)]}, 1, 1, jaw_drive=3.0)
    assert big.jaw_angle_deg == pytest.approx(8.0)


def test_jaw_drive_from_env(monkeypatch):
    from rigs.nine import jaw_drive_from_env

    monkeypatch.delenv("SLATE_NINE_JAW_DRIVE", raising=False)
    assert jaw_drive_from_env() == 1.2
    monkeypatch.setenv("SLATE_NINE_JAW_DRIVE", "2.0")
    assert jaw_drive_from_env() == 2.0
    monkeypatch.setenv("SLATE_NINE_JAW_DRIVE", "junk")
    assert jaw_drive_from_env() == 1.2
    monkeypatch.setenv("SLATE_NINE_JAW_DRIVE", "-1")
    assert jaw_drive_from_env() == 1.2


@pytest.mark.parametrize("bad", [float("inf"), float("-inf"), float("nan"), 0.0, -1.0, 99.0])
def test_jaw_drive_rejects_nonfinite_and_out_of_range(bad, monkeypatch):
    from rigs.nine import jaw_drive_from_env, pose_for_frame

    with pytest.raises(ValueError):
        pose_for_frame({"jaw": [(1, 0.0)]}, 1, 1, jaw_drive=bad)  # closed jaw must stay closed
    monkeypatch.setenv("SLATE_NINE_JAW_DRIVE", repr(bad))
    assert jaw_drive_from_env() == 1.2

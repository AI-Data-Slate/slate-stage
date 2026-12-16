"""Tests for rig fidelity gates. Gate maths uses synthetic masks only."""

from __future__ import annotations

import json

import pytest
from PIL import Image

from slate_stage.qa import rig_gates
from slate_stage.qa.rig_gates import (
    DEFAULT_COVERAGE_TOLERANCE,
    alpha_mask,
    check_limits,
    check_limits_record,
    connected_components,
    count_holes,
    coverage_delta,
    iou,
    main,
    render_checks,
)


def _mask(size, pixels):
    """Build a binary mask (set of (x, y)) from a list of filled points."""
    return frozenset(pixels)


def _rect(x0, y0, x1, y1):
    return frozenset((x, y) for x in range(x0, x1) for y in range(y0, y1))


def test_iou_identical_and_disjoint():
    a = _rect(2, 2, 8, 8)
    assert iou(a, a) == 1.0
    assert iou(a, _rect(20, 20, 30, 30)) == 0.0


def test_iou_partial_overlap():
    a = _rect(0, 0, 10, 10)
    b = _rect(5, 0, 15, 10)
    assert abs(iou(a, b) - 50 / 150) < 1e-9


def test_alpha_mask_threshold():
    image = Image.new("RGBA", (4, 4), (0, 0, 0, 0))
    image.putpixel((1, 1), (255, 255, 255, 128))  # exactly 0.5 -> in
    image.putpixel((2, 1), (255, 255, 255, 127))  # below -> out
    image.putpixel((3, 1), (255, 255, 255, 255))
    mask = alpha_mask(image)
    assert (1, 1) in mask and (3, 1) in mask and (2, 1) not in mask


def test_connected_components_counts_fragments():
    mask = _rect(0, 0, 3, 3) | _rect(10, 10, 13, 13)
    assert len(connected_components(mask)) == 2
    assert len(connected_components(_rect(0, 0, 3, 3))) == 1
    assert len(connected_components(frozenset())) == 0


def test_connected_components_diagonal_not_connected():
    mask = frozenset({(0, 0), (1, 1)})
    assert len(connected_components(mask)) == 2


def test_hole_detection():
    ring = _rect(0, 0, 10, 10) - _rect(4, 4, 6, 6)
    assert count_holes(ring, (10, 10)) == 1
    assert count_holes(_rect(0, 0, 10, 10), (10, 10)) == 0
    # A concavity open to the border is not a hole.
    concave = _rect(0, 0, 10, 10) - _rect(0, 4, 5, 6)
    assert count_holes(concave, (10, 10)) == 0


def test_coverage_delta():
    a = _rect(0, 0, 10, 10)
    b = _rect(0, 0, 11, 10)  # 10 new pixels on 100 base
    assert abs(coverage_delta(a, b) - 0.1) < 1e-9
    assert coverage_delta(a, a) == 0.0


def test_check_limits_rejects_mirror_and_zero():
    limits = {
        "renders": [
            {
                "rig": "nine",
                "label": "rest",
                "alpha": "rest.png",
                "scales_x": {"nine_root": 1.0, "nine_card": 1.02},
            },
            {
                "rig": "nine",
                "label": "push_max",
                "alpha": "push_max.png",
                "scales_x": {"nine_root": 1.05, "nine_card": -1.0},
            },
        ]
    }
    result = check_limits(limits)
    assert not result.passed
    assert any("scale.x" in reason and "nine_card" in reason for reason in result.reasons)


def test_check_limits_accepts_positive_scales():
    limits = {
        "renders": [
            {
                "rig": "nine",
                "label": "rest",
                "alpha": "rest.png",
                "scales_x": {"nine_root": 1.0},
            }
        ]
    }
    assert check_limits(limits).passed


def test_check_limits_record_flags_fragment_and_hole(tmp_path):
    rest = Image.new("RGBA", (20, 20), (0, 0, 0, 0))
    for x in range(5, 15):
        for y in range(5, 15):
            rest.putpixel((x, y), (255, 255, 255, 255))
    rest.save(tmp_path / "rest.png")
    limit = Image.new("RGBA", (20, 20), (0, 0, 0, 0))
    # Same block plus a detached 2x2 fragment and a punched hole.
    for x in range(5, 15):
        for y in range(5, 15):
            if (x, y) not in {
                (7, 7),
                (7, 8),
                (7, 9),
                (8, 7),
                (8, 8),
                (8, 9),
                (9, 7),
                (9, 8),
                (9, 9),
            }:
                limit.putpixel((x, y), (255, 255, 255, 255))
    for x in range(17, 19):
        for y in range(17, 19):
            limit.putpixel((x, y), (255, 255, 255, 255))
    limit.save(tmp_path / "limit.png")
    record = {
        "rig": "nine",
        "label": "jaw_max",
        "alpha": "limit.png",
        "scales_x": {"root": 1.0},
    }
    result = check_limits_record(record, tmp_path, (20, 20))
    assert not result.passed
    assert len(result.reasons) >= 2
    assert any("hole" in reason.lower() for reason in result.reasons)
    assert any(
        "fragment" in reason.lower() or "component" in reason.lower() for reason in result.reasons
    )


def test_check_limits_record_coverage_tolerance(tmp_path):
    rest = Image.new("RGBA", (20, 20), (0, 0, 0, 0))
    for x in range(5, 15):
        for y in range(5, 15):
            rest.putpixel((x, y), (255, 255, 255, 255))
    rest.save(tmp_path / "rest.png")
    limit = rest.copy()
    # Small edge nudge: inside the documented coverage tolerance, no hole/fragment.
    limit.putpixel((15, 7), (255, 255, 255, 255))
    limit.save(tmp_path / "limit.png")
    record = {
        "rig": "nine",
        "label": "tilt_max",
        "alpha": "limit.png",
        "scales_x": {"root": 1.0},
    }
    assert check_limits_record(record, tmp_path, (20, 20), DEFAULT_COVERAGE_TOLERANCE).passed


def _save_rect(path, size, rects, holes=()):
    image = Image.new("RGBA", size, (0, 0, 0, 0))
    for x0, y0, x1, y1 in rects:
        for x in range(x0, x1):
            for y in range(y0, y1):
                image.putpixel((x, y), (255, 255, 255, 255))
    for x0, y0, x1, y1 in holes:
        for x in range(x0, x1):
            for y in range(y0, y1):
                image.putpixel((x, y), (0, 0, 0, 0))
    image.save(path)


def _record(label="jaw_max", **extra):
    return {"rig": "nine", "label": label, "alpha": "limit.png", "scales_x": {"root": 1.0}, **extra}


def test_large_silhouette_loss_fails_and_tolerance_is_honoured(tmp_path):
    _save_rect(tmp_path / "rest.png", (40, 40), [(5, 5, 35, 35)])
    # 60% of the rest silhouette removed (still one component, no holes).
    _save_rect(tmp_path / "limit.png", (40, 40), [(5, 5, 35, 17)])
    record = _record()
    # delta = 0.6 -> passes a loose tolerance, fails a tight one.
    assert check_limits_record(record, tmp_path, (40, 40), 0.75).passed
    assert not check_limits_record(record, tmp_path, (40, 40), DEFAULT_COVERAGE_TOLERANCE).passed
    tight = check_limits_record(record, tmp_path, (40, 40), 0.06)
    assert not tight.passed
    assert any("coverage delta" in reason for reason in tight.reasons)


def test_many_new_holes_cannot_hide_behind_a_larger_rest_hole(tmp_path):
    rest_hole = [(10, 10, 20, 20)]  # 100 px at rest
    _save_rect(tmp_path / "rest.png", (60, 60), [(2, 2, 58, 58)], rest_hole)
    new = [(10, 10, 20, 20), (30, 30, 39, 39), (30, 45, 39, 54), (45, 30, 54, 39)]
    _save_rect(tmp_path / "limit.png", (60, 60), [(2, 2, 58, 58)], new)
    # 243 new hole px of 3136 rest px = 7.7% > 5%.
    result = check_limits_record(_record(), tmp_path, (60, 60), 0.75)
    assert not result.passed
    assert any("new holes" in reason for reason in result.reasons)


def test_rest_fragments_are_not_counted_as_new(tmp_path):
    rect = [(2, 2, 40, 40), (45, 45, 48, 48)]  # body plus a rest-time gap piece
    _save_rect(tmp_path / "rest.png", (60, 60), rect)
    _save_rect(tmp_path / "limit.png", (60, 60), rect)
    assert check_limits_record(_record(), tmp_path, (60, 60), 0.06).passed


def test_to_rest_frame_undoes_a_widened_posed_frame():
    from slate_stage.qa.rig_gates import to_rest_frame

    rest_frame = (10.0, 0.0, 5.0)
    posed_frame = (20.0, 0.0, 5.0)  # twice as wide: figure renders half size
    size = (20, 20)
    rest = _rect(4, 4, 16, 16)
    half = _rect(7, 7, 13, 13)  # same figure rendered at half scale
    mapped = to_rest_frame(half, size, posed_frame, rest_frame)
    assert iou(rest, mapped) > 0.95
    assert to_rest_frame(rest, size, rest_frame, rest_frame) != frozenset()


def test_cli_coverage_tolerance_flag_is_applied(tmp_path):
    _save_rect(tmp_path / "rest.png", (40, 40), [(5, 5, 35, 35)])
    _save_rect(tmp_path / "limit.png", (40, 40), [(5, 5, 35, 17)])
    _save_rect(tmp_path / "approved.png", (40, 40), [(5, 5, 35, 35)])
    limits = {
        "renders": [
            {"rig": "nine", "label": "rest", "alpha": "rest.png", "scales_x": {"r": 1.0}},
            _record(),
        ],
        "rigs": {"nine": {"width": 40, "height": 40}},
        "approved": {"nine": str(tmp_path / "approved.png")},
    }
    (tmp_path / "limits.json").write_text(json.dumps(limits))
    assert main([str(tmp_path), "--coverage-tolerance", "0.75"]) == 0
    assert main([str(tmp_path), "--coverage-tolerance", "0.06"]) == 1


def test_render_checks_rest_iou_uses_approved_alpha(tmp_path):
    """Rest IoU compares the rendered rest alpha to the approved source PNG."""
    approved = Image.new("RGBA", (20, 20), (0, 0, 0, 0))
    for x in range(4, 16):
        for y in range(2, 18):
            approved.putpixel((x, y), (255, 255, 255, 255))
    approved.save(tmp_path / "R045.png")
    rest = approved.copy()
    rest.save(tmp_path / "rest.png")
    result = render_checks(
        [{"rig": "nine", "label": "rest", "alpha": "rest.png", "scales_x": {}}],
        tmp_path,
        {"nine": (20, 20)},
        {"nine": tmp_path / "R045.png"},
    )
    assert result.passed


def test_render_checks_rejects_bad_rest_iou(tmp_path):
    approved = Image.new("RGBA", (20, 20), (0, 0, 0, 0))
    for x in range(4, 16):
        for y in range(2, 18):
            approved.putpixel((x, y), (255, 255, 255, 255))
    approved.save(tmp_path / "R045.png")
    rest = Image.new("RGBA", (20, 20), (0, 0, 0, 0))
    rest.putpixel((0, 0), (255, 255, 255, 255))
    rest.save(tmp_path / "rest.png")
    result = render_checks(
        [{"rig": "nine", "label": "rest", "alpha": "rest.png", "scales_x": {}}],
        tmp_path,
        {"nine": (20, 20)},
        {"nine": tmp_path / "R045.png"},
    )
    assert not result.passed
    assert any("IoU" in reason for reason in result.reasons)


def test_main_cli_pass_and_fail(tmp_path, capsys):
    limits = {
        "renders": [
            {
                "rig": "nine",
                "label": "rest",
                "alpha": "rest.png",
                "scales_x": {"root": 1.0},
            }
        ],
        "rigs": {"nine": {"width": 20, "height": 20}},
    }
    (tmp_path / "limits.json").write_text(json.dumps(limits))
    image = Image.new("RGBA", (20, 20), (0, 0, 0, 0))
    for x in range(4, 16):
        for y in range(2, 18):
            image.putpixel((x, y), (255, 255, 255, 255))
    image.save(tmp_path / "rest.png")
    image.save(tmp_path / "approved.png")
    limits["approved"] = {"nine": "approved.png"}
    (tmp_path / "limits.json").write_text(json.dumps(limits))
    assert main([str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "PASS" in out and "rest" in out
    # Break the mirror gate.
    limits["renders"][0]["scales_x"]["root"] = -1.0
    (tmp_path / "limits.json").write_text(json.dumps(limits))
    assert main([str(tmp_path)]) == 1
    assert "FAIL" in capsys.readouterr().out


def test_main_missing_limits_is_failure(tmp_path):
    assert main([str(tmp_path)]) == 2


# --- review round 2 -------------------------------------------------------


@pytest.fixture(autouse=True)
def _rest_only_labels(request, monkeypatch):
    """Synthetic fixtures carry only a rest render; real-label tests opt out."""
    if "real_labels" not in request.node.name:
        monkeypatch.setattr(rig_gates, "required_labels", lambda rig: ["rest"])


def test_closing_a_rest_hole_cannot_cancel_new_holes_elsewhere(tmp_path):
    body = [(2, 2, 58, 58)]
    _save_rect(tmp_path / "rest.png", (60, 60), body, [(10, 10, 20, 20)])  # 100 px
    # Rest hole closed; two new 6x16 holes (96 px each... 192 px = 6.1% > 5%).
    new = [(30, 10, 36, 26), (30, 35, 36, 51)]
    _save_rect(tmp_path / "limit.png", (60, 60), body, new)
    result = check_limits_record(_record(), tmp_path, (60, 60), 0.75)
    assert not result.passed
    assert any("new holes" in reason for reason in result.reasons)


def test_moved_fragment_cannot_hide_new_fragment(tmp_path):
    body = (2, 2, 40, 40)
    _save_rect(tmp_path / "rest.png", (80, 80), [body, (50, 5, 54, 9)])  # 16 px piece
    # The rest piece vanished; two new pieces appear elsewhere (2 x 64 px).
    _save_rect(tmp_path / "limit.png", (80, 80), [body, (50, 45, 58, 53), (50, 60, 58, 68)])
    result = check_limits_record(_record(), tmp_path, (80, 80), 0.75)
    assert not result.passed
    assert any("fragment" in reason for reason in result.reasons)


def test_real_labels_empty_limits_do_not_pass(tmp_path, capsys):
    (tmp_path / "limits.json").write_text(json.dumps({"renders": [], "rigs": {}}))
    assert main([str(tmp_path)]) == 1
    assert "no renders" in capsys.readouterr().out


def test_real_labels_rest_only_does_not_pass(tmp_path, capsys):
    image = Image.new("RGBA", (20, 20), (255, 255, 255, 255))
    image.save(tmp_path / "rest.png")
    image.save(tmp_path / "approved.png")
    limits = {
        "renders": [
            {"rig": "nine", "label": "rest", "alpha": "rest.png", "scales_x": {"root": 1.0}}
        ],
        "rigs": {"nine": {"width": 20, "height": 20}},
        "approved": {"nine": "approved.png"},
    }
    (tmp_path / "limits.json").write_text(json.dumps(limits))
    assert main([str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "missing" in out and "pose_speak" in out


def test_real_labels_complete_plan_is_accepted():
    from slate_stage.rigs.pose_specs import expected_labels

    data = {
        "rigs": {"nine": {}, "ferrum": {}},
        "renders": [
            {"rig": rig, "label": label}
            for rig in ("nine", "ferrum")
            for label in expected_labels(rig)
        ],
    }
    assert rig_gates.completeness_check(data).passed
    data["renders"].pop()
    assert not rig_gates.completeness_check(data).passed


def test_rest_render_size_must_match_approved_art(tmp_path):
    approved = Image.new("RGBA", (40, 40), (0, 0, 0, 0))
    for x in range(10, 30):
        for y in range(10, 30):
            approved.putpixel((x, y), (255, 255, 255, 255))
    approved.save(tmp_path / "approved.png")
    big = Image.new("RGBA", (80, 80), (0, 0, 0, 0))  # same silhouette, larger canvas
    for x in range(10, 30):
        for y in range(10, 30):
            big.putpixel((x, y), (255, 255, 255, 255))
    big.save(tmp_path / "rest.png")
    result = render_checks(
        [{"rig": "nine", "label": "rest", "alpha": "rest.png", "scales_x": {}}],
        tmp_path,
        {"nine": (40, 40)},
        {"nine": tmp_path / "approved.png"},
    )
    assert not result.passed
    assert any("render size" in reason for reason in result.reasons)

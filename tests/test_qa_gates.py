from pathlib import Path

from PIL import Image, ImageDraw

from slate_stage.qa.blocking import build_bbox_overlays, build_blocking_image
from slate_stage.qa.gates import (
    Box,
    check_black_frame,
    check_bounds,
    check_overlap,
    check_safe_zone,
    main,
)
from slate_stage.qa.geometry import actor_boxes
from slate_stage.validate import load_scene


def valid_frame():
    img = Image.new("RGB", (320, 180), (90, 90, 100))
    d = ImageDraw.Draw(img)
    d.rectangle([60, 50, 120, 140], fill=(220, 120, 60))
    d.rectangle([200, 50, 260, 140], fill=(60, 120, 220))
    return img


def test_valid_frame_passes_all():
    boxes = [Box(60, 50, 120, 140, "a"), Box(200, 50, 260, 140, "b")]
    assert check_black_frame(valid_frame()).passed
    assert check_bounds(boxes, 320, 180).passed
    assert check_overlap(boxes).passed
    assert check_safe_zone([], 320, 180).passed


def test_black_frame_fails():
    res = check_black_frame(Image.new("RGB", (64, 64), (0, 0, 0)))
    assert not res.passed and res.reasons


def test_flat_gray_is_empty():
    assert not check_black_frame(Image.new("RGB", (64, 64), (128, 128, 128))).passed


def test_bounds_fail():
    res = check_bounds([Box(-5, 50, 40, 100, "a")], 320, 180)
    assert not res.passed and "'a'" in res.reasons[0]


def test_overlap():
    a, b = Box(0, 0, 50, 50, "a"), Box(40, 40, 90, 90, "b")
    assert not check_overlap([a, b]).passed
    assert check_overlap([a, b], {("b", "a")}).passed
    assert check_overlap([a, Box(50, 0, 90, 50, "c")]).passed  # touching only


def test_cli_exit_codes(tmp_path):
    good = tmp_path / "g.png"
    valid_frame().save(good)
    bad = tmp_path / "b.png"
    Image.new("RGB", (64, 64)).save(bad)
    assert main(["--image", str(good)]) == 0
    assert main(["--image", str(bad), "--json"]) == 1


def test_sample_boxes_and_artifacts(tmp_path):
    scene, _ = load_scene(Path("scenes/sample.yaml"))
    boxes = actor_boxes(scene, 1920, 1080)
    assert [b.label for b in boxes] == ["nine", "ferrum"]
    assert boxes[0].x1 < boxes[1].x0  # nine left of ferrum
    assert check_bounds(boxes, 1920, 1080).passed
    assert check_overlap(boxes).passed
    Image.new("RGB", (192, 108), (50, 60, 70)).save(tmp_path / "preview0001.png")
    assert build_blocking_image(scene, tmp_path / "blocking.png").exists()
    assert (tmp_path / "bbox_overlay0001.png") in build_bbox_overlays(scene, tmp_path)


def test_punchin_skips_bounds_and_overlap_but_needs_a_box_in_frame():
    from slate_stage.qa.gates import check_any_box_in_frame, run_gates

    edge = [Box(-40, 50, 120, 140, "a"), Box(100, 60, 260, 150, "b")]  # off-edge + overlap
    assert not run_gates(valid_frame(), edge).passed
    assert run_gates(valid_frame(), edge, framing="punchin").passed
    assert not run_gates(valid_frame(), [], framing="punchin").passed
    assert not run_gates(valid_frame(), [Box(400, 400, 500, 500, "far")], framing="punchin").passed
    assert check_any_box_in_frame([Box(300, 170, 500, 500, "c")], 320, 180).passed
    assert not run_gates(Image.new("RGB", (64, 64)), edge, framing="punchin").passed


def test_cli_t_and_framing_flags(tmp_path):
    img = tmp_path / "f.png"
    valid_frame().save(img)
    scene = str(Path("scenes/ep09_s02_excerpt.yaml"))
    assert main(["--image", str(img), "--scene", scene, "--t", "25.0", "--framing", "punchin"]) == 0
    assert main(["--image", str(img), "--framing", "bogus"]) == 2


def test_zero_area_and_nonfinite_boxes_never_intersect_or_pass_bounds():
    from slate_stage.qa.gates import check_any_box_in_frame

    nan, inf = float("nan"), float("inf")
    zero = Box(10, 10, 10, 50, "line")  # zero width, inside the frame
    assert not check_any_box_in_frame([zero], 320, 180).passed
    assert not check_any_box_in_frame([Box(nan, 0, 50, 50, "n")], 320, 180).passed
    assert not check_any_box_in_frame([Box(0, 0, inf, inf, "i")], 320, 180).passed
    big = Box(0, 0, 100, 100, "big")
    assert check_overlap([big, zero]).passed  # zero-area has no overlap area...
    assert not check_bounds([zero], 320, 180).passed  # ...and is rejected as an invalid box
    assert not check_bounds([Box(60, nan, 120, 140, "n")], 320, 180).passed
    assert check_overlap([big, Box(100, 0, 200, 100, "edge")]).passed  # touching edges only
    assert not check_overlap([big, Box(99, 0, 200, 100, "o")]).passed  # 1px of real overlap


# --- 9:16 Shorts safe zone ---------------------------------------------------------------------
import json  # noqa: E402

import pytest  # noqa: E402

from slate_stage.qa.gates import SHORTS_SAFE_MARGINS, run_gates, safe_box  # noqa: E402


def portrait_frame():
    img = Image.new("RGB", (1080, 1920), (90, 90, 100))
    ImageDraw.Draw(img).rectangle([300, 600, 700, 1400], fill=(220, 120, 60))
    return img


def test_shorts_safe_box_matches_spec():
    got = safe_box(1080, 1920, margins=SHORTS_SAFE_MARGINS)
    assert got == pytest.approx([54.0, 153.6, 928.8, 1536.0], abs=1e-9)


def test_check_safe_zone_default_is_a_real_uniform_inset():
    assert check_safe_zone([Box(20, 20, 300, 160, "a")], 320, 180).passed
    res = check_safe_zone([Box(2, 20, 300, 160, "a")], 320, 180)
    assert not res.passed and "safe_zone" in res.reasons[0]


def test_check_safe_zone_margins_reject_the_bottom_ui_strip():
    ok = Box(60, 160, 900, 1500, "glass")
    low = Box(60, 160, 900, 1600, "glass")
    assert check_safe_zone([ok], 1080, 1920, margins=SHORTS_SAFE_MARGINS).passed
    assert not check_safe_zone([low], 1080, 1920, margins=SHORTS_SAFE_MARGINS).passed


def test_run_gates_portrait_checks_safe_boxes_and_keeps_cast_overlap():
    img = portrait_frame()
    cast = [Box(100, 700, 400, 1400, "a"), Box(600, 700, 900, 1400, "b")]
    glass = [Box(100, 200, 900, 600, "glass")]
    assert run_gates(img, cast, aspect="9:16", safe_boxes=glass).passed
    bad = [Box(100, 200, 1070, 600, "glass")]
    assert not run_gates(img, cast, aspect="9:16", safe_boxes=bad).passed
    crossing = [*cast, Box(300, 800, 650, 1300, "c")]
    assert not run_gates(img, crossing, aspect="9:16", safe_boxes=glass).passed


def test_cli_aspect_and_safe_boxes(tmp_path):
    img = tmp_path / "p.png"
    portrait_frame().save(img)
    sb = tmp_path / "safe_boxes.json"
    boxes = tmp_path / "boxes.json"
    boxes.write_text(json.dumps([{"x0": 100, "y0": 700, "x1": 400, "y1": 1400, "label": "a"}]))
    glass = {"x0": 100, "y0": 200, "x1": 900, "y1": 600, "label": "glass"}
    sb.write_text(json.dumps({"glass": [glass], "actor_boxes": []}))
    base = ["--image", str(img), "--boxes", str(boxes), "--aspect", "9:16"]
    assert main([*base, "--safe-boxes", str(sb)]) == 0
    sb.write_text(json.dumps({"glass": [{**glass, "y1": 1700}]}))
    assert main([*base, "--safe-boxes", str(sb)]) == 1
    sb.write_text("{not json")
    assert main([*base, "--safe-boxes", str(sb)]) == 2
    assert main(["--image", str(img), "--aspect", "4:3"]) == 2


def test_framing_flag_is_intact_with_aspect(tmp_path):
    img = tmp_path / "p.png"
    portrait_frame().save(img)
    assert main(["--image", str(img), "--framing", "wide", "--aspect", "9:16"]) == 0


def _cli(tmp_path, safe, *extra):
    import json as _json

    img = tmp_path / "f.png"
    Image.new("RGB", (1080, 1920), (90, 90, 100)).save(img)
    d = ImageDraw.Draw(Image.open(img))  # noqa: F841 - plain gray frame passes the luma gate
    frame = Image.new("RGB", (1080, 1920), (90, 90, 100))
    ImageDraw.Draw(frame).rectangle([100, 100, 900, 1800], fill=(250, 250, 250))
    frame.save(img)
    sb = tmp_path / "sb.json"
    sb.write_text(_json.dumps(safe))
    return main(["--image", str(img), "--aspect", "9:16", "--safe-boxes", str(sb), *extra])


def _box(label, x0, y0, x1, y1):
    return {"label": label, "x0": x0, "y0": y0, "x1": x1, "y1": y1}


def test_safe_boxes_alone_enforce_reported_actor_boxes(tmp_path):
    ok = {
        "glass": [_box("glass", 100, 300, 900, 900)],
        "actor_boxes": [_box("nine", 120, 1000, 500, 1500), _box("ferrum", 540, 1000, 900, 1500)],
    }
    assert _cli(tmp_path, ok) == 0
    out_of_safe = {**ok, "actor_boxes": [_box("nine", 32, 921, 528, 1988)]}
    assert _cli(tmp_path, out_of_safe) == 1  # no separate cast input needed
    touching = {
        **ok,
        "actor_boxes": [_box("nine", 120, 1000, 500, 1500), _box("ferrum", 400, 1000, 900, 1500)],
    }
    assert _cli(tmp_path, touching) == 1  # cast intersect
    on_glass = {**ok, "actor_boxes": [_box("ferrum", 361, 600, 900, 1200)]}
    assert _cli(tmp_path, on_glass) == 1  # cast over the Glass


def test_malformed_safe_boxes_are_bad_input_not_a_crash(tmp_path):
    for bad in (
        {},
        [],
        {"glass": []},
        {"glass": [{"x0": "a"}]},
        {"glass": [_box("g", True, 0, 1, 1)]},
        {"actor_boxes": "x"},
        "nope",
        {"glass": [{"x0": 0, "y0": 0, "x1": None, "y1": 1}]},
        {"glass": [_box("g", 0, 0, float("inf"), 1)]},
        {"glass": [_box("g", float("nan"), 0, 1, 1)]},
        {"glass": [_box("g", 0, 0, 10**400, 1)]},
        {"actor_boxes": [_box("a", 900, 900, 10, 10)]},
        {"actor_boxes": [_box("a", 10, 10, 10, 50)]},
    ):
        assert _cli(tmp_path, bad) == 2, bad


def test_punchin_still_checks_supplied_glass_bounds(tmp_path):
    inside = {"glass": [_box("glass", 100, 300, 900, 900)]}
    assert (
        _cli(tmp_path, inside, "--framing", "punchin", "--boxes", _write(tmp_path, inside["glass"]))
        == 0
    )
    outside = {"glass": [_box("glass", -50, 300, 900, 900)]}
    assert (
        _cli(
            tmp_path, outside, "--framing", "punchin", "--boxes", _write(tmp_path, inside["glass"])
        )
        == 1
    )


def _write(tmp_path, boxes):
    import json as _json

    p = tmp_path / "boxes.json"
    p.write_text(_json.dumps(boxes))
    return str(p)

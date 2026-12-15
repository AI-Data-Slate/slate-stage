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

"""Set gates on synthetic frames."""

from __future__ import annotations

import json
import math
from pathlib import Path

from PIL import Image

from slate_stage.qa import set_gates
from slate_stage.qa.plate_parity import glass_rect_in_camera

ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / "scenes" / "set_reliquary_cog_wide.yaml"
NO_PLATE = Path("/nonexistent/plate.png")
SIZE = (480, 270)


def _frame(index: int, flicker: bool = True) -> Image.Image:
    image = Image.new("RGB", SIZE, (60, 50, 45))
    # texture so the black-frame std check passes
    for x in range(0, SIZE[0], 20):
        image.paste((90, 80, 70), (x, 0, x + 10, SIZE[1]))
    left, top, right, bottom = glass_rect_in_camera("cog_wide", SIZE)
    image.paste((40, 200, 60), (left, top, right, bottom))
    if flicker:
        level = round(120 + 8 * math.sin(2 * math.pi * 3 * index / 24))
        # the heaviest flame cluster box is wide-frame px; flood the whole lower band
        image.paste((level, level, level), (0, 200, SIZE[0], SIZE[1]))
    return image


def _write(out: Path, count: int = 24, **kw) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for i in range(count):
        _frame(i, **kw).save(out / f"preview{i + 1:04d}.png")


def _flames(path: Path) -> Path:
    path.write_text(json.dumps({"flames": [[1000.0, 900.0]]}), encoding="utf-8")
    return path


def test_pass_with_json_shape(tmp_path):
    _write(tmp_path / "out")
    result = set_gates.analyze(
        tmp_path / "out", SCENE, plate=NO_PLATE, flames=_flames(tmp_path / "f.json")
    )
    assert set(result) == {"passed", "scene", "camera", "frames", "checks", "reasons"}
    assert result["camera"] == "cog_wide"
    assert result["frames"] == 24
    assert set(result["checks"]) == {"black_frame", "flicker", "glass", "plate_parity"}
    assert result["checks"]["plate_parity"]["skipped"] is True
    assert result["checks"]["black_frame"]["passed"] is True
    assert result["checks"]["glass"]["passed"] is True


def test_black_frame_fails(tmp_path):
    out = tmp_path / "out"
    _write(out)
    Image.new("RGB", SIZE, (0, 0, 0)).save(out / "preview0005.png")
    result = set_gates.analyze(out, SCENE, plate=NO_PLATE, flames=_flames(tmp_path / "f.json"))
    assert not result["passed"]
    assert result["checks"]["black_frame"]["failed_frames"][0]["frame"] == "preview0005.png"
    assert any(r.startswith("black_frame") for r in result["reasons"])


def test_dark_glass_fails(tmp_path):
    out = tmp_path / "out"
    _write(out)
    image = _frame(0)
    left, top, right, bottom = glass_rect_in_camera("cog_wide", SIZE)
    image.paste((10, 10, 10), (left, top, right, bottom))
    image.save(out / "preview0001.png")
    result = set_gates.analyze(out, SCENE, plate=NO_PLATE, flames=_flames(tmp_path / "f.json"))
    assert result["checks"]["glass"]["passed"] is False
    assert not result["passed"]


def test_plate_parity_never_fails(tmp_path):
    out = tmp_path / "out"
    _write(out)
    plate = tmp_path / "plate.png"
    Image.new("RGB", (1920, 1080), (255, 255, 255)).save(plate)
    result = set_gates.analyze(out, SCENE, plate=plate, flames=_flames(tmp_path / "f.json"))
    parity = result["checks"]["plate_parity"]
    assert parity["passed"] is False  # reported
    assert parity["informational"] is True
    assert "plate_parity" not in " ".join(result["reasons"])
    assert result["passed"] is True


def test_flicker_skipped_without_fx(tmp_path):
    scene = tmp_path / "scene.yaml"
    text = SCENE.read_text(encoding="utf-8")
    head = text.split("fx:")[0]
    tail = "audio:" + text.split("audio:")[1]
    scene.write_text(head + "fx: []\n\n" + tail, encoding="utf-8")
    out = tmp_path / "out"
    _write(out, count=3, flicker=False)
    result = set_gates.analyze(out, scene, plate=NO_PLATE)
    assert result["checks"]["flicker"]["skipped"] is True


def test_cli_exit_codes(tmp_path, capsys):
    out = tmp_path / "out"
    _write(out)
    flames = _flames(tmp_path / "f.json")
    base = [str(out), "--scene", str(SCENE), "--plate", str(NO_PLATE), "--flames", str(flames)]
    assert set_gates.main([*base, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["passed"] is True
    Image.new("RGB", SIZE, (0, 0, 0)).save(out / "preview0002.png")
    assert set_gates.main(base) == 1
    assert set_gates.main([str(tmp_path / "empty"), "--scene", str(SCENE)]) == 2
    assert set_gates.main([str(out)]) == 2
    assert set_gates.main([str(out), "--scene", str(tmp_path / "nope.yaml")]) == 2


def test_sheet_is_960x540_in_order(tmp_path):
    dirs = []
    colours = [(200, 0, 0), (0, 200, 0), (0, 0, 200), (200, 200, 0)]
    for i, colour in enumerate(colours):
        d = tmp_path / f"d{i}"
        d.mkdir()
        Image.new("RGB", (1920, 1080), colour).save(d / "preview0001.png")
        dirs.append(str(d))
    out = tmp_path / "sheet.png"
    assert set_gates.main(["sheet", *dirs, "--out", str(out)]) == 0
    sheet = Image.open(out)
    assert sheet.size == (960, 540)
    assert sheet.getpixel((10, 10)) == colours[0]
    assert sheet.getpixel((950, 10)) == colours[1]
    assert sheet.getpixel((10, 540 - 10)) == colours[2]
    assert sheet.getpixel((950, 530)) == colours[3]


def test_sheet_usage_errors(tmp_path):
    assert set_gates.main(["sheet", "--out", str(tmp_path / "s.png")]) == 2
    missing = str(tmp_path / "missing")
    assert set_gates.main(["sheet", missing, "--out", str(tmp_path / "s.png")]) == 2


def test_camera_override_glass_tone_and_skip_flicker(tmp_path):
    out = tmp_path / "out"
    _write(out, flicker=False)
    result = set_gates.analyze(
        out, SCENE, plate=NO_PLATE, flames=_flames(tmp_path / "f.json"),
        camera="cog_wide", glass_tone="receipt", skip_flicker=True,
    )  # fmt: skip
    assert result["camera"] == "cog_wide"
    assert result["checks"]["flicker"] == {
        "skipped": True, "passed": True, "reason": "cast visible",
    }  # fmt: skip
    assert result["passed"] is True


def test_cli_camera_glass_tone_skip_flicker_flags(tmp_path, capsys):
    out = tmp_path / "out"
    _write(out, flicker=False)
    base = [str(out), "--scene", str(SCENE), "--plate", str(NO_PLATE), "--json"]
    flags = ["--camera", "cog_wide", "--glass-tone", "receipt", "--skip-flicker"]
    assert set_gates.main([*base, *flags]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["camera"] == "cog_wide" and data["checks"]["flicker"]["reason"] == "cast visible"
    assert set_gates.main([*base, "--glass-tone", "nope"]) == 2


def _portrait_scene(tmp_path: Path) -> Path:
    import yaml

    data = yaml.safe_load(SCENE.read_text())
    data["meta"]["aspect"] = "9:16"
    data["meta"]["resolution"] = [1080, 1920]
    path = tmp_path / "portrait.yaml"
    path.write_text(yaml.safe_dump(data))
    return path


def _write_portrait(out: Path, count: int = 24) -> None:
    from slate_stage.sets.reliquary_math import PORTRAIT_H, PORTRAIT_W, portrait_glass_rect_in_frame

    out.mkdir(parents=True, exist_ok=True)
    size = (PORTRAIT_W // 4, PORTRAIT_H // 4)
    x0, y0, x1, y1 = (v // 4 for v in portrait_glass_rect_in_frame())
    for i in range(count):
        image = Image.new("RGB", size, (60, 50, 45))
        for x in range(0, size[0], 20):
            image.paste((90, 80, 70), (x, 0, x + 10, size[1]))
        image.paste((40, 200, 60), (x0, y0, x1, y1))
        image.save(out / f"preview{i + 1:04d}.png")


def test_portrait_scene_gates_use_portrait_wide_and_skip_wide_only_checks(tmp_path):
    _write_portrait(tmp_path / "out")
    result = set_gates.analyze(
        tmp_path / "out", _portrait_scene(tmp_path), plate=ROOT / "README.md",
        flames=_flames(tmp_path / "f.json"),
    )  # fmt: skip
    assert result["camera"] == "portrait_wide" and result["passed"] is True
    assert result["checks"]["flicker"]["reason"] == "portrait frame"
    assert result["checks"]["plate_parity"]["reason"] == "portrait frame"


def test_portrait_dark_glass_still_fails(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    for i in range(24):
        Image.new("RGB", (270, 480), (5, 5, 5)).save(out / f"preview{i + 1:04d}.png")
    result = set_gates.analyze(out, _portrait_scene(tmp_path), plate=NO_PLATE)
    assert result["passed"] is False

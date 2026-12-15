from pathlib import Path

import pytest
from PIL import Image

from slate_stage.camera_program import camera_state_at
from slate_stage.qa.contact_sheet import build_contact_sheet, select_keyframes
from slate_stage.validate import load_scene


def test_keyframes_sample():
    scene, _ = load_scene(Path("scenes/sample.yaml"))
    assert scene is not None
    kfs = select_keyframes(scene)
    assert [k.t for k in kfs] == [0.0, 4.0, 5.0, 8.0, 10.0]
    assert [k.setup_id for k in kfs] == [
        "left_station",
        "moving 33%",
        "moving 50%",
        "right_station",
        "left_station",
    ]
    assert camera_state_at(scene, 8.0).position[0] == pytest.approx(2.0)
    assert kfs[0].beat_id == "nine_intro"
    assert kfs[1].beat_id == "ferrum_response"
    assert kfs[-1].beat_id == "nine_close"


def test_contact_sheet_size(tmp_path):
    scene, _ = load_scene(Path("scenes/sample.yaml"))
    for i in (1, 2, 3):
        Image.new("RGB", (320, 180), (40 * i, 80, 120)).save(tmp_path / f"preview{i:04d}.png")
    out = build_contact_sheet(scene, tmp_path, tmp_path / "contact_sheet.png")
    im = Image.open(out)
    # 5 keyframes, 2 cols -> 3 rows; cell 360 x (202 + 72 strip)
    assert im.size == (720, 3 * (round(360 * 180 / 320) + 104))

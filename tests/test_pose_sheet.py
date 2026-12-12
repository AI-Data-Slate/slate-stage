"""Tests for pose-sheet grid and phone-sheet builders (synthetic images)."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from slate_stage.perform.channels import CHANNEL_SPECS
from slate_stage.qa.pose_sheet import build_phone_sheet, build_pose_sheet


def _png(path: Path, color=(200, 100, 50, 255), size=(8, 12)):
    image = Image.new("RGBA", size, color)
    image.save(path)
    return path


def test_pose_sheet_grid_labels_and_size(tmp_path):
    rest = _png(tmp_path / "rest.png")
    jaw = _png(tmp_path / "jaw_max.png", (50, 100, 200, 255))
    out = build_pose_sheet(
        [("rest", rest), ("jaw_max", jaw)], tmp_path / "nine_poses.png", cols=2,
        cell_width=160,
    )
    assert out.is_file()
    with Image.open(out) as image:
        assert image.width == 320  # 2 columns x 160
        assert image.height > 12 + 40  # one row, caption strip
        assert image.getpixel((10, 10))[:3] == (200, 100, 50)
        assert image.getpixel((170, 10))[:3] == (50, 100, 200)


def test_pose_sheet_padding_cells(tmp_path):
    rest = _png(tmp_path / "rest.png")
    out = build_pose_sheet(
        [("rest", rest)], tmp_path / "ferrum_poses.png", cols=3, cell_width=100
    )
    with Image.open(out) as image:
        assert image.width == 300  # padded to a full row
        assert image.getpixel((250, 5)) == (12, 12, 14, 255)


def test_phone_sheet_scales_to_360px(tmp_path):
    sheet = _png(tmp_path / "nine_poses.png", size=(600, 900))
    ferrum = _png(tmp_path / "ferrum_poses.png", size=(600, 900))
    out = build_phone_sheet(
        [("Nine", sheet), ("Ferrum", ferrum)], tmp_path / "phone_poses.png"
    )
    assert out.is_file()
    with Image.open(out) as image:
        assert image.width == 360
        assert image.height > 900 * 2 * 360 / 600


def test_render_specs_cover_poses_and_channel_limits():
    from blender.rigs.pose_sheet import render_specs

    for slug in ("ferrum", "nine"):
        specs = render_specs(slug)
        labels = [spec["label"] for spec in specs]
        assert labels[0] == "rest"
        assert "pose_alarm" in labels and "pose_droop" in labels
        channel_specs = CHANNEL_SPECS[slug]
        for channel in channel_specs:
            assert f"{channel}_min" in labels and f"{channel}_max" in labels
        for spec in specs:
            for channel, value in spec["values"].items():
                limits = channel_specs[channel]
                assert limits["min"] <= value <= limits["max"], (slug, spec, channel)
        # Channel-limit records carry the channel/value for limits.json.
        edges = [s for s in specs if s["label"] == "jaw_max" or s["label"] == "grille_max"]
        assert edges and all({"channel", "value"} <= set(s) for s in edges)


def test_sheet_metadata_paths_are_repo_relative():
    from types import SimpleNamespace

    from blender.rigs.pose_sheet import sheet_metadata

    meta = sheet_metadata(
        "nine",
        SimpleNamespace(native_facing="right"),
        SimpleNamespace(png="assets/skull_mk3/R045.png"),
        887,
        1909,
    )
    assert meta["approved"] == "cache/rig_art/skull_mk3/R045.png"
    assert meta["rest_alpha"] == "nine_rest.png"
    assert meta["width"] == 887 and meta["height"] == 1909

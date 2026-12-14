"""Set asset staging, masks and layer checks, on synthetic images (never the real plate)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import yaml
from PIL import Image
from pydantic import ValidationError

from slate_stage.sets.manifest import (
    SetManifest,
    cut_layers,
    layer_checks,
    load_manifest,
    load_masks,
    manifest_path,
    masks_path,
    staged_missing,
)
from slate_stage.tools import set_assets

SIZE = (688, 384)
REAL_PLATE_SHA = "85db179767e87c5ea1e91bf61aa13788033489e81d87b7d9bc8d55d7f974a83a"


@pytest.fixture
def source(tmp_path: Path):
    """A synthetic source tree, a manifest pointing at it, and the committed masks."""
    src = tmp_path / "src"
    src.mkdir()
    plate = src / "plate.png"
    Image.new("RGB", SIZE, (40, 30, 20)).save(plate)
    manifest = {
        "set_ref": "reliquary_v1",
        "plate": {
            "path": "plate.png",
            "sha256": hashlib.sha256(plate.read_bytes()).hexdigest(),
            "width": SIZE[0],
            "height": SIZE[1],
        },
        "layers": ["wall", "housing", "candles", "foreground"],
    }
    path = tmp_path / "manifest.yaml"
    path.write_text(yaml.safe_dump(manifest), encoding="utf-8")
    return src, path


def _args(command: str, src: Path, manifest: Path, dest: Path, *extra: str) -> list[str]:
    return [
        command, "--manifest", str(manifest), "--masks", str(masks_path("reliquary_v1")),
        "--source", str(src), "--dest", str(dest), *extra,
    ]  # fmt: skip


def test_committed_manifest_names_the_aired_plate():
    manifest = load_manifest(manifest_path("reliquary_v1"))
    assert manifest.plate.sha256 == REAL_PLATE_SHA
    assert (manifest.plate.width, manifest.plate.height) == (2752, 1536)
    assert manifest.layers == ["wall", "housing", "candles", "foreground"]


def test_committed_masks_are_fractions_and_cover_every_masked_layer():
    masks = load_masks(masks_path("reliquary_v1"))
    for name in ("housing", "candles", "foreground"):
        assert masks.polygons(name), name
    for poly in masks.layers:
        assert all(0.0 <= v <= 1.0 for point in poly.points for v in point)


def test_masks_in_pixels_are_rejected(tmp_path: Path):
    path = tmp_path / "masks.json"
    path.write_text(json.dumps({"layers": [
        {"name": "housing", "points": [[100, 200], [300, 200], [300, 400]], "feather_px": 3}
    ]}))  # fmt: skip
    with pytest.raises(ValidationError):
        load_masks(path)


def test_manifest_requires_wall_first():
    with pytest.raises(ValidationError):
        SetManifest.model_validate({
            "set_ref": "x", "layers": ["housing", "wall"],
            "plate": {"path": "p.png", "sha256": "0" * 64, "width": 1, "height": 1},
        })  # fmt: skip


def test_committed_masks_pass_the_layer_checks_on_a_synthetic_plate():
    manifest = load_manifest(manifest_path("reliquary_v1"))
    masks = load_masks(masks_path("reliquary_v1"))
    layers = cut_layers(Image.new("RGB", SIZE, (40, 30, 20)), manifest, masks)
    assert layer_checks(layers) == []
    assert set(layers["wall"].getchannel("A").getextrema()) == {255}


def test_layer_checks_flag_a_hole_and_a_wall_leak():
    manifest = load_manifest(manifest_path("reliquary_v1"))
    masks = load_masks(masks_path("reliquary_v1"))
    layers = cut_layers(Image.new("RGB", SIZE, (40, 30, 20)), manifest, masks)
    hole = layers["housing"].copy()
    w, h = SIZE
    hole.paste((0, 0, 0, 0), (int(0.3 * w), int(0.3 * h), int(0.4 * w), int(0.4 * h)))
    leak = layers["foreground"].copy()
    leak.paste((9, 9, 9, 255), (0, 0, SIZE[0], int(0.5 * SIZE[1])))
    errors = layer_checks({**layers, "housing": hole, "foreground": leak})
    assert any(e.startswith("housing") and "alpha >= 250" in e for e in errors)
    assert any(e.startswith("foreground") for e in errors)


def test_stage_writes_plate_and_rgba_layers_then_verify_passes(source, tmp_path: Path):
    src, manifest_file = source
    dest = tmp_path / "set_art"
    assert set_assets.run(_args("stage", src, manifest_file, dest)) == 0
    base = dest / "reliquary_v1"
    assert (base / "plate.png").is_file()
    for name in ("wall", "housing", "candles", "foreground"):
        assert Image.open(base / "layers" / f"{name}.png").mode == "RGBA"
    assert staged_missing(dest, load_manifest(manifest_file)) == []
    assert set_assets.run(_args("verify", src, manifest_file, dest)) == 0


def test_stage_refuses_a_plate_whose_hash_does_not_match(source, tmp_path: Path, capsys):
    src, manifest_file = source
    Image.new("RGB", SIZE, (1, 2, 3)).save(src / "plate.png")
    dest = tmp_path / "set_art"
    assert set_assets.run(_args("stage", src, manifest_file, dest)) == 1
    assert "sha256 mismatch" in capsys.readouterr().err
    assert not (dest / "reliquary_v1").exists()


def test_verify_fails_without_staged_art_and_on_a_broken_layer(source, tmp_path: Path):
    src, manifest_file = source
    dest = tmp_path / "set_art"
    assert set_assets.run(_args("verify", src, manifest_file, dest)) == 1
    assert set_assets.run(_args("stage", src, manifest_file, dest)) == 0
    Image.new("RGBA", SIZE, (0, 0, 0, 0)).save(dest / "reliquary_v1" / "layers" / "housing.png")
    assert set_assets.run(_args("verify", src, manifest_file, dest)) == 1


def test_sheet_puts_the_three_masked_layers_on_magenta(source, tmp_path: Path):
    src, manifest_file = source
    dest = tmp_path / "set_art"
    assert set_assets.run(_args("stage", src, manifest_file, dest)) == 0
    out = tmp_path / "sheet.png"
    assert set_assets.run(_args("sheet", src, manifest_file, dest, "--out", str(out))) == 0
    sheet = Image.open(out).convert("RGB")
    assert sheet.width == 3 * set_assets.SHEET_CELL_W
    assert sheet.getpixel((0, 0)) == (255, 0, 255)  # empty corner of the housing cell
    assert sheet.getpixel((int(0.3 * set_assets.SHEET_CELL_W), sheet.height // 2)) == (40, 30, 20)


def test_stage_writes_flame_anchors_in_wide_frame_px(source, tmp_path: Path):
    src, manifest_file = source
    plate = Image.new("RGB", SIZE, (40, 30, 20))
    # Two flame tips at plate (21, 288) and (427, 288): wide-frame px (59, 804) / (1192, 804)
    # (the 688 px wide plate scales by 1920 / 688). Both sit inside the committed ``candles``
    # polygons (flames outside them are masked away, see the masking tests below).
    for cx in (21, 427):
        plate.paste((255, 235, 120), (cx - 3, 288 - 5, cx + 3, 288 + 5))
    plate.save(src / "plate.png")
    manifest = yaml.safe_load(manifest_file.read_text(encoding="utf-8"))
    manifest["plate"]["sha256"] = hashlib.sha256((src / "plate.png").read_bytes()).hexdigest()
    manifest_file.write_text(yaml.safe_dump(manifest), encoding="utf-8")
    dest = tmp_path / "set_art"
    assert set_assets.run(_args("stage", src, manifest_file, dest)) == 0
    data = json.loads((dest / "reliquary_v1" / "flames.json").read_text(encoding="utf-8"))
    assert data["size"] == [1920, 1080]
    assert len(data["flames"]) == 2
    for (x, y), (ex, ey) in zip(sorted(data["flames"]), [(59, 804), (1192, 804)], strict=True):
        assert abs(x - ex) <= 12 and abs(y - ey) <= 12


def test_stage_writes_an_empty_flame_list_when_the_plate_has_none(source, tmp_path: Path):
    src, manifest_file = source
    dest = tmp_path / "set_art"
    assert set_assets.run(_args("stage", src, manifest_file, dest)) == 0
    data = json.loads((dest / "reliquary_v1" / "flames.json").read_text(encoding="utf-8"))
    assert data == {"size": [1920, 1080], "flames": []}


# --- flame anchors vs the candles layer (SS-SLICE.1a) -------------------------------------


def _candles(size, rect):
    layer = Image.new("RGBA", size, (0, 0, 0, 0))
    layer.paste((20, 20, 20, 255), rect)
    return layer


def test_flame_anchor_checks_accepts_anchors_on_the_candles_alpha(tmp_path: Path):
    layer = _candles(SIZE, (100, 200, 300, 330))
    k = 1920 / SIZE[0]
    flames = tmp_path / "flames.json"
    flames.write_text(
        json.dumps({"size": [1920, 1080], "flames": [[round(200 * k), round(250 * k)]]}),
        encoding="utf-8",
    )
    assert set_assets.flame_anchor_checks(flames, layer) == []


def test_flame_anchor_checks_rejects_off_layer_and_padding_rows(tmp_path: Path):
    layer = _candles(SIZE, (100, 200, 300, 330))
    k = 1920 / SIZE[0]
    flames = tmp_path / "flames.json"
    good = [round(200 * k), round(250 * k)]
    anchors = [[10, 10], good, [10, 1079]]  # off-alpha, on the layer, padding row below plate
    flames.write_text(json.dumps({"size": [1920, 1080], "flames": anchors}), encoding="utf-8")
    errors = set_assets.flame_anchor_checks(flames, layer)
    assert len(errors) == 2
    assert all("candles" in e for e in errors)


def test_flame_anchor_checks_rejects_rows_beyond_the_scaled_layer(tmp_path: Path):
    layer = _candles((688, 300), (0, 0, 688, 300))  # plate shorter than the 16:9 frame
    flames = tmp_path / "flames.json"
    flames.write_text(json.dumps({"size": [1920, 1080], "flames": [[900, 1070]]}), encoding="utf-8")
    assert len(set_assets.flame_anchor_checks(flames, layer)) == 1


def test_verify_fails_on_an_off_layer_flames_json(source, tmp_path: Path, capsys):
    src, manifest_file = source
    dest = tmp_path / "set_art"
    assert set_assets.run(_args("stage", src, manifest_file, dest)) == 0
    flames = dest / "reliquary_v1" / "flames.json"
    flames.write_text(json.dumps({"size": [1920, 1080], "flames": [[5, 5]]}), encoding="utf-8")
    assert set_assets.run(["verify", "--manifest", str(manifest_file), "--dest", str(dest)]) == 1
    assert "candles" in capsys.readouterr().err


def test_stage_masks_flames_to_the_candles_layer(source, tmp_path: Path):
    src, manifest_file = source
    plate = Image.new("RGB", SIZE, (40, 30, 20))
    # (21, 288) is inside the committed candles polygon; (172, 288) and (516, 100) are painted
    # highlights on the housing / wall that must not become flames.
    for cx, cy in ((21, 288), (172, 288), (516, 100)):
        plate.paste((255, 235, 120), (cx - 3, cy - 5, cx + 3, cy + 5))
    plate.save(src / "plate.png")
    manifest = yaml.safe_load(manifest_file.read_text(encoding="utf-8"))
    manifest["plate"]["sha256"] = hashlib.sha256((src / "plate.png").read_bytes()).hexdigest()
    manifest_file.write_text(yaml.safe_dump(manifest), encoding="utf-8")
    dest = tmp_path / "set_art"
    assert set_assets.run(_args("stage", src, manifest_file, dest)) == 0
    flames = json.loads((dest / "reliquary_v1" / "flames.json").read_text(encoding="utf-8"))
    assert len(flames["flames"]) == 1
    fx, fy = flames["flames"][0]
    assert abs(fx - 59) <= 12 and abs(fy - 804) <= 12
    assert set_assets.run(["verify", "--manifest", str(manifest_file), "--dest", str(dest)]) == 0

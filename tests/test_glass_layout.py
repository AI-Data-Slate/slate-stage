"""Public CRT text-layout engine: fonts, floors, overset, assets, spec hash, CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from slate_stage import glass_layout as gl

FIX = json.loads(
    (Path(__file__).parent / "fixtures" / "glass_layout" / "synthetic_cards.json").read_text()
)


@pytest.mark.parametrize("camera", ["cog_feed", "cog_wide"])
@pytest.mark.parametrize("name", ["ordinary_copy", "attributed_quote", "emblem"])
def test_cards_render_at_or_above_floor(camera, name):
    img, rep = gl.render_card(FIX[name], camera=camera)
    assert img.size == (1280, 960)
    floor = gl.FLOORS[camera]
    expect = {"ordinary_copy": ("title", "body"), "attributed_quote": ("quote", "attr")}
    for role in expect.get(name, ()):
        key = role if role in rep.font_sizes_px else role
        assert rep.font_sizes_px[key] >= floor[role]
    assert rep.camera == camera and rep.min_cap_height_1080_px > 0


def test_render_is_deterministic():
    a = gl.render_card(FIX["ordinary_copy"], camera="cog_feed")[1].sha256
    b = gl.render_card(FIX["ordinary_copy"], camera="cog_feed")[1].sha256
    assert a == b


def test_wide_uses_larger_text_than_feed():
    feed = gl.render_card(FIX["ordinary_copy"], camera="cog_feed")[1].font_sizes_px
    wide = gl.render_card(FIX["ordinary_copy"], camera="cog_wide")[1].font_sizes_px
    assert wide["body"] > feed["body"] and wide["title"] > feed["title"]


def test_overset_hard_fails_on_wide_but_fits_feed():
    spec = FIX["ordinary_copy_dense"]
    gl.render_card(spec, camera="cog_feed")
    with pytest.raises(gl.GlassOversetError):
        gl.render_card(spec, camera="cog_wide")


def test_line_limit_enforced():
    spec = {"title": "T", "lines": [f"line {i}" for i in range(9)]}
    with pytest.raises(gl.GlassOversetError):
        gl.render_card(spec, camera="cog_feed")


def test_missing_font_hard_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(gl, "REPO_FONT_DIR", tmp_path)
    monkeypatch.delenv(gl.FONT_ENV, raising=False)
    with pytest.raises(gl.FontNotFoundError):
        gl.render_card(FIX["ordinary_copy"], camera="cog_feed")


def test_font_dir_resolution_order_and_gothic_subdir(tmp_path, monkeypatch):
    real = Path(gl.REPO_FONT_DIR)
    (tmp_path / "gothic").mkdir()
    for f in gl.FONT_FILES.values():
        (tmp_path / "gothic" / f).write_bytes((real / f).read_bytes())
    monkeypatch.setenv(gl.FONT_ENV, str(tmp_path))
    assert gl._font_path("body", None).parent == tmp_path / "gothic"
    assert gl._font_path("body", real).parent == real  # --font-dir wins over env


def test_hot_ignores_out_of_range_indices():
    assert gl._hot([0, 1, 9, -1], 2) == {0, 1}


def test_bad_tone_and_kind_rejected():
    with pytest.raises(gl.GlassSpecError):
        gl.render_card({"title": "x", "status_tone": "magenta"}, camera="cog_feed")
    with pytest.raises(gl.GlassSpecError):
        gl.render_card({"layout_kind": "poster"}, camera="cog_feed")


def test_image_confined_to_asset_root(tmp_path):
    root = tmp_path / "assets"
    root.mkdir()
    Image.new("RGB", (64, 48), (120, 200, 120)).save(root / "ok.png")
    Image.new("RGB", (8, 8)).save(tmp_path / "outside.png")
    img, rep = gl.render_card({"image": "ok.png"}, camera="cog_wide", asset_root=root)
    assert rep.card_kind == "image" and img.size == (1280, 960)
    for bad in ("../outside.png", "/etc/passwd", "missing.png"):
        with pytest.raises(gl.GlassAssetError):
            gl.render_card({"image": bad}, camera="cog_wide", asset_root=root)
    with pytest.raises(gl.GlassAssetError):
        gl.render_card({"image": "ok.png"}, camera="cog_wide")


def test_image_card_has_no_grid_but_keeps_frame():
    bg = gl.background("image")
    assert bg.getpixel((640, 480)) in {gl.BASE, tuple(3 * c // 5 for c in gl.BASE)}
    assert bg.getpixel((100, 100)) in {gl.BASE, tuple(3 * c // 5 for c in gl.BASE)}


def test_spec_sha_verification():
    spec = dict(FIX["ordinary_copy"])
    spec["spec_sha256"] = gl.spec_digest(spec)
    assert gl.verify_spec_sha(spec) == spec["spec_sha256"]
    spec["title"] = "changed"
    with pytest.raises(gl.GlassSpecError):
        gl.verify_spec_sha(spec)


def _manifest(spec, camera="cog_feed"):
    return {
        "windows": [
            {"scene_id": "s1", "route": "candidate_stage", "camera": camera, "glass_spec": spec}
        ]
    }


def test_manifest_writes_content_addressed_pngs(tmp_path):
    spec = dict(FIX["ordinary_copy"])
    spec["spec_sha256"] = gl.spec_digest(spec)
    written = gl.render_manifest(_manifest(spec), "s1", tmp_path)
    names = {p.name for p in written}
    assert f"glass_{spec['spec_sha256'][:12]}.png" in names and "glass_blank.png" in names


def test_cli_exit_codes(tmp_path):
    spec = dict(FIX["ordinary_copy"])
    spec["spec_sha256"] = gl.spec_digest(spec)
    m = tmp_path / "m.json"
    m.write_text(json.dumps(_manifest(spec)))
    assert (
        gl.main(["--manifest", str(m), "--scene-id", "s1", "--out-dir", str(tmp_path / "o")]) == 0
    )
    spec["spec_sha256"] = "0" * 64
    m.write_text(json.dumps(_manifest(spec)))
    assert (
        gl.main(["--manifest", str(m), "--scene-id", "s1", "--out-dir", str(tmp_path / "o2")]) == 2
    )


def test_degenerate_size_rejected():
    for bad in [(100, 75), (0, 0), (2560, 1920)]:
        with pytest.raises(gl.GlassSpecError):
            gl.render_card(FIX["ordinary_copy"], camera="cog_feed", size=bad)


def test_downscaled_size_supported():
    img, _ = gl.render_card(FIX["ordinary_copy"], camera="cog_feed", size=(1000, 750))
    assert img.size == (1000, 750)


@pytest.mark.parametrize("camera", ["cog_feed", "cog_wide"])
def test_manifest_same_spec_two_cameras_is_rejected(tmp_path, camera):
    spec = dict(FIX["ordinary_copy"])
    spec["spec_sha256"] = gl.spec_digest(spec)
    m = _manifest(spec, "cog_feed")
    m["windows"].append({**m["windows"][0], "camera": "cog_wide"})
    with pytest.raises(gl.GlassSpecError):
        gl.render_manifest(m, "s1", tmp_path)

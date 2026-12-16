"""Tests for the Cogitator Primus math-video stage (no bpy/numpy required)."""

from __future__ import annotations

import hashlib
import sys
import types
from pathlib import Path

import pytest
import yaml
from PIL import Image, ImageDraw

from slate_stage.camera_program import camera_state_at
from slate_stage.sets import primus_hud, primus_math
from slate_stage.sets.manifest import load_manifest, load_masks, manifest_path, masks_path
from slate_stage.tools import set_assets
from slate_stage.validate import load_scene, validate_semantics

ROOT = Path(__file__).resolve().parents[1]
PRIMUS_PLATE_SHA = "2ff783ac592c3fe4d891db833fc85ea8fdc858b0c1ce15e7d7e596ec13570514"


def test_primus_manifest_matches_committed_plate():
    m = load_manifest(manifest_path("primus_math_v1"))
    assert m.plate.sha256 == PRIMUS_PLATE_SHA
    assert (m.plate.width, m.plate.height) == (2752, 1536)
    assert m.layers == ["wall", "housing", "vox", "candles"]
    masks = load_masks(masks_path("primus_math_v1"))
    for name in ("housing", "vox", "candles"):
        assert masks.polygons(name), name


def test_primus_camera_presets_and_geometry():
    wide = primus_math.camera_for("primus_wide")
    glass = primus_math.camera_for("primus_glass")
    macro = primus_math.camera_for("primus_macro")
    assert wide["position"][1] < glass["position"][1] < macro["position"][1] < 0.0
    assert macro["focus_m"] < glass["focus_m"] < wide["focus_m"]
    w0, h0 = primus_math.card_dims_at(0.0)
    assert w0 == pytest.approx(0.48 * 5.567, abs=1e-4)
    assert h0 == pytest.approx(w0 * (1536 / 2752), abs=1e-4)
    verts, faces, uvs = primus_math.convex_crt_mesh_data(primus_math.CRT_BOX, 0.055, 0.030, 8, 6)
    assert len(verts) == 9 * 7
    assert len(faces) == 8 * 6
    assert len(uvs) == len(verts)


def test_primus_stage_and_verify_synthetic_plate(tmp_path: Path):
    src = tmp_path / "src"
    (src / "assets" / "cogitator_primus").mkdir(parents=True)
    plate = src / "assets" / "cogitator_primus" / "plate_primus.png"
    size = (688, 384)
    Image.new("RGB", size, (40, 30, 20)).save(plate)
    manifest_file = tmp_path / "manifest.yaml"
    manifest_file.write_text(
        yaml.safe_dump({
            "set_ref": "primus_math_v1",
            "plate": {
                "path": "assets/cogitator_primus/plate_primus.png",
                "sha256": hashlib.sha256(plate.read_bytes()).hexdigest(),
                "width": size[0],
                "height": size[1],
            },
            "layers": ["wall", "housing", "vox", "candles"],
        }),
        encoding="utf-8",
    )
    dest = tmp_path / "cache"
    assert set_assets.run([
        "stage", "--set", "primus_math_v1",
        "--manifest", str(manifest_file), "--source", str(src), "--dest", str(dest),
    ]) == 0
    assert set_assets.run([
        "verify", "--set", "primus_math_v1",
        "--manifest", str(manifest_file), "--dest", str(dest),
    ]) == 0


def test_primus_hud_glyph_coverage_and_render():
    books = primus_hud.FontBook()
    for ch in "ηελ∇√θ‖₁₂ₜ₋·≤≥×σΣ":
        assert books.has_glyph("math_mono", 28, ch), f"missing {ch!r} in math_mono"
        assert books.has_glyph("math_sans", 28, ch), f"missing {ch!r} in math_sans"
    # ShareTechMono lacks Greek/subscripts: must return False to trigger fallback
    if books.paths["mono"] and "ShareTechMono" in books.paths["mono"].name:
        for ch in "θ₁₂κληβ‖∇":
            assert not books.has_glyph("mono", 28, ch), f"expected fallback for {ch!r} in mono"
    canvas = primus_hud.build_backdrop()
    assert canvas.size == (1600, 1280)
    d = ImageDraw.Draw(canvas)
    primus_hud.draw_header(d, books, "// TEST", "LINEAR OPERATOR W", "[STEP 01/48] OK")
    primus_hud.draw_watch_rows(
        d, books, "REGISTER WATCH", [("σ₁ / σ₂", "2.41 / 0.38", primus_hud.CORE)]
    )
    primus_hud.draw_invariant_banner(d, books, "Singular vectors Vᵀ rotate into orthogonal axes Σ.")


def test_primus_scenes_validate_and_dolly():
    scenes = (
        "set_primus_math_wide.yaml",
        "set_primus_math_glass.yaml",
        "set_primus_math_macro.yaml",
        "set_primus_math_dolly.yaml",
    )
    for name in scenes:
        path = ROOT / "scenes" / name
        scene, errors = load_scene(path)
        assert not errors, errors
        assert validate_semantics(scene, path) == []

    dolly, _ = load_scene(ROOT / "scenes" / "set_primus_math_dolly.yaml")
    st0 = camera_state_at(dolly, 0.5)
    st_mid = camera_state_at(dolly, 3.0)
    st1 = camera_state_at(dolly, 5.5)
    assert st0.position[1] == pytest.approx(-5.567, abs=1e-4)
    assert st1.position[1] == pytest.approx(-2.62, abs=1e-4)
    assert st0.position[1] < st_mid.position[1] < st1.position[1]


def test_registry_builds_primus_math_v1(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    sys.path.insert(0, str(ROOT / "blender"))
    from sets import registry

    art = tmp_path / "primus_math_v1"
    (art / "layers").mkdir(parents=True)
    (art / "plate.png").write_bytes(b"x")
    for layer in ("wall", "housing", "vox", "candles"):
        (art / "layers" / f"{layer}.png").write_bytes(b"x")

    calls: list[str] = []
    root = object()

    def _mod(name: str, fn):
        m = types.ModuleType(name)
        m.build = fn
        monkeypatch.setitem(sys.modules, name, m)

    _mod("sets.primus", lambda ctx: calls.append("primus") or root)
    for h in ("atmosphere", "crt_glass", "post"):
        _mod(f"sets.{h}", lambda ctx, h=h: calls.append(h))

    class Setup:
        set_ref = "primus_math_v1"
        glass_ref = None

    built = registry.build_set(None, Setup(), ROOT, "show", {"art_root": tmp_path})
    assert built is root
    assert calls == ["primus", "atmosphere", "crt_glass", "post"]


def test_primus_standby_glass_and_default_resolution():
    sys.path.insert(0, str(ROOT / "blender"))
    from sets import crt_glass

    standby = ROOT / "assets" / "sets" / "primus_math_v1" / "glass" / "standby.png"
    assert standby.is_file()
    with Image.open(standby) as im:
        assert im.size == (1600, 1280)

    class Setup:
        glass_ref = None

    resolved = crt_glass.resolve_glass_png(
        {"repo_root": ROOT, "set_ref": "primus_math_v1", "setup": Setup(), "opts": {}}
    )
    assert resolved == standby

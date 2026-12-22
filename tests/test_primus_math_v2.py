"""primus_math_v2: geometry, layer cutting, overlay staging, registry and builder (fake bpy)."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from PIL import Image

from slate_stage.sets import primus_math as pm
from slate_stage.sets.manifest import (
    cut_layers,
    layer_checks,
    load_manifest,
    load_masks,
    manifest_path,
    masks_path,
    staged_missing,
)
from slate_stage.tools import set_assets
from tests.test_primus_math import _make_fake_bpy

ROOT = Path(__file__).resolve().parent.parent
SIZE = (1360, 765)
PLATE = (pm.V2_PLATE_W, pm.V2_PLATE_H)
OVERLAYS = ("bezel_spill", "crt_reflection")


@pytest.fixture
def staged(tmp_path: Path):
    """A synthetic source tree and the committed manifest re-pinned to its hashes."""
    src = tmp_path / "src"
    src.mkdir()
    Image.new("RGB", SIZE, (90, 70, 40)).save(src / "plate.png")
    for name in OVERLAYS:
        Image.new("RGBA", SIZE, (9, 9, 9, 40)).save(src / f"layer_{name}.png")

    def sha(name: str) -> str:
        return hashlib.sha256((src / name).read_bytes()).hexdigest()

    doc = yaml.safe_load(manifest_path("primus_math_v2").read_text(encoding="utf-8"))
    doc["plate"] = {"path": "plate.png", "sha256": sha("plate.png"), "width": SIZE[0],
                    "height": SIZE[1]}
    doc["overlays"] = {name: sha(f"layer_{name}.png") for name in OVERLAYS}
    manifest_file = tmp_path / "manifest.yaml"
    manifest_file.write_text(yaml.safe_dump(doc), encoding="utf-8")
    dest = tmp_path / "set_art"

    def run(command: str) -> int:
        return set_assets.run([
            command, "--set", "primus_math_v2", "--manifest", str(manifest_file),
            "--source", str(src), "--dest", str(dest),
        ])

    return SimpleNamespace(src=src, dest=dest, manifest=load_manifest(manifest_file), run=run)


def test_v2_layers_punch_the_glass_and_pass_checks():
    manifest = load_manifest(manifest_path("primus_math_v2"))
    plate = Image.new("RGB", SIZE, (90, 70, 40))
    layers = cut_layers(plate, manifest, load_masks(masks_path("primus_math_v2")))
    assert list(layers) == manifest.layers
    assert layer_checks(layers, set_ref="primus_math_v2") == []
    assert layers["wall"].getpixel((680, 350))[0] < 20  # darkened behind the glass


def test_v2_committed_manifest_requires_both_overlays():
    assert set(load_manifest(manifest_path("primus_math_v2")).overlays) == set(OVERLAYS)


def test_v2_stage_copies_overlays_and_verify_passes(staged):
    assert staged.run("stage") == 0
    assert staged_missing(staged.dest, staged.manifest) == []
    assert staged.run("verify") == 0


@pytest.mark.parametrize("name", OVERLAYS)
@pytest.mark.parametrize("damage", ["missing", "corrupt"])
def test_v2_stage_refuses_a_bad_source_overlay_and_writes_nothing(staged, name, damage):
    src = staged.src / f"layer_{name}.png"
    src.unlink() if damage == "missing" else src.write_bytes(b"x")
    assert staged.run("stage") == 1
    assert not staged.dest.exists()


@pytest.mark.parametrize("name", OVERLAYS)
def test_v2_gates_fail_closed_on_a_bad_staged_overlay(staged, name):
    assert staged.run("stage") == 0
    path = staged.dest / "primus_math_v2" / "layers" / f"{name}.png"
    path.write_bytes(b"x")
    assert staged.run("verify") == 1
    path.unlink()
    assert staged.run("verify") == 1
    assert staged_missing(staged.dest, staged.manifest) == [name]


def test_v2_registry_needs_overlays_then_builds_the_primus_builder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    sys.path.insert(0, str(ROOT / "blender"))
    from sets import primus, registry

    root = object()
    monkeypatch.setattr(primus, "build", lambda ctx: root)
    monkeypatch.setenv("SLATE_SET_HOOKS", "off")
    layers = tmp_path / "primus_math_v2" / "layers"
    layers.mkdir(parents=True)
    (layers.parent / "plate.png").write_bytes(b"x")
    for name in ("wall", "housing", "vox"):
        (layers / f"{name}.png").write_bytes(b"x")

    def build():
        setup = SimpleNamespace(set_ref="primus_math_v2")
        return registry.build_set(None, setup, ROOT, "show", {"art_root": tmp_path})

    assert build() is None
    for name in OVERLAYS:
        (layers / f"{name}.png").write_bytes(b"x")
    assert build() is root


def test_v2_builder_and_crt_glass_with_fake_bpy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    sys.path.insert(0, str(ROOT / "blender"))
    from sets import crt_glass, primus

    bpy, _created, linked, _prefs = _make_fake_bpy()
    for module in (primus, crt_glass):
        monkeypatch.setattr(module, "HAS_BPY", True)
        monkeypatch.setattr(module, "bpy", bpy)
    still = tmp_path / "glass.png"
    still.write_bytes(b"png")
    ctx = {"art_root": tmp_path, "art_ref": "primus_math_v2", "set_ref": "primus_math_v2",
           "repo_root": ROOT, "setup": SimpleNamespace(glass_ref=None), "frame_count": 5,
           "fps": 24, "opts": {"glass_ref": str(still)}}
    ctx["root"] = primus.build(ctx)
    crt_glass.build(ctx)

    objs = {o.name: o for o in linked}
    assert {"Set_wall", "Set_housing", "Set_vox", "Set_crt_reflection", "Set_bezel_spill",
            "CRT_BrassRecess", "CRT_Phosphor", "CRT_Glass_Specular"} <= set(objs)
    assert "Set_candles" not in objs
    for name in OVERLAYS:
        assert objs[f"Set_{name}"].visible_shadow is False
    # v2 wraps the glass over its own 16:10 box, not the v1 CRT box.
    xs = [v[0] for v in objs["CRT_Phosphor"].data.verts]
    want = [pm.px_to_world(px, 0, pm.CRT_Y_PHOSPHOR, PLATE)[0] for px in pm.V2_CRT_BOX[::2]]
    assert [min(xs), max(xs)] == pytest.approx(want)


# Stations the EP18 driver (youtube-pilot ``scripts/primus3d.py``) renders from: wide and glass,
# plus the extremes of its drift and push legs. slate-stage itself has no v2 camera presets.
STATIONS = [
    (0.0, -5.567, 0.0), (-0.32, -5.567, 0.0), (0.32, -5.217, 0.0),
    (0.0, -3.66, 0.062), (0.035, -3.59, 0.062), (-0.07, -3.66, 0.062),
]


@pytest.mark.parametrize("station", STATIONS)
def test_v2_domes_cover_the_hole_from_every_station(station):
    """Each hole corner, seen from the station, lands inside the dome mesh's rim."""
    sx, sy, sz = station
    x0, y0, x1, y1 = pm.V2_CRT_HOLE
    for y_edge, bulge in ((pm.CRT_Y_PHOSPHOR, pm.CRT_BULGE_PHOSPHOR),
                          (pm.CRT_Y_GLASS, pm.CRT_BULGE_GLASS)):
        verts, _, _ = pm.convex_crt_mesh_data(pm.V2_CRT_BOX, y_edge, bulge, plate=PLATE)
        left, right = min(v[0] for v in verts), max(v[0] for v in verts)
        low, high = min(v[2] for v in verts), max(v[2] for v in verts)
        t = (y_edge - sy) / (0.0 - sy)
        for px, py in ((x0, y0), (x1, y0), (x0, y1), (x1, y1)):
            hx, _, hz = pm.px_to_world(px, py, 0.0, PLATE)
            assert left <= sx + (hx - sx) * t <= right
            assert low <= sz + (hz - sz) * t <= high


def test_v1_geometry_is_unchanged():
    assert pm.card_dims_at(0.0)[1] == pm.card_dims_at(0.0)[0] * (1536 / 2752)
    assert manifest_path("primus_math_v1").is_file()

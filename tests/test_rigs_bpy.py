"""Optional Blender integration checks with synthetic pixels and fixture geometry."""

import math
import shutil
import sys
from pathlib import Path

import pytest
from PIL import Image

from slate_stage.rigs.manifest import load_manifest
from slate_stage.rigs.paths import manifest_path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "blender"))
bpy = pytest.importorskip("bpy")


def test_registered_wells_in_blender(tmp_path):
    from rigs import ferrum

    shutil.copy(ROOT / "tests/fixtures/ferrum_rig_staff.json", tmp_path / "rig.json")
    Image.new("RGBA", (240, 450), "gray").save(tmp_path / "adept_full.png")
    root = ferrum.build("probe", tmp_path, load_manifest(manifest_path("adept_v3")))
    wells = sorted(
        (o for o in bpy.data.objects if "ferrum_grille_band" in o),
        key=lambda o: o["ferrum_grille_band"],
    )
    assert len({o.location.y for o in wells}) == len(wells) == 4
    assert all(
        o.visible_camera
        and not o.visible_diffuse
        and not o.visible_glossy
        and not o.visible_transmission
        and not o.visible_volume_scatter
        for o in wells
    )
    values = [0, 0.3, 0.5, 0.1]
    ferrum.bake(root, {f"grille_b{i}": [(0, v)] for i, v in enumerate(values)}, 0)
    for obj, value in zip(wells, values, strict=True):
        assert obj.data.materials[0].cycles.emission_sampling == "NONE"
        shader = obj.data.materials[0].node_tree.nodes["Principled BSDF"]
        assert shader.inputs["Emission Strength"].default_value == pytest.approx(value * 8)


def test_split_jaw_in_blender(tmp_path, monkeypatch):
    from rigs import nine

    monkeypatch.delenv("SLATE_NINE_JAW_DRIVE", raising=False)
    monkeypatch.delenv("SLATE_NINE_JAW_CUT", raising=False)
    shutil.copy(ROOT / "tests/fixtures/rig_R045.json", tmp_path / "rig_R045.json")
    manifest = load_manifest(manifest_path("skull_mk3"))
    src = manifest.files[0]
    assert src.width and src.height
    Image.new("RGBA", (src.width, src.height), "gray").save(tmp_path / "R045.png")
    root = nine.build("skull", tmp_path, manifest)
    assert bpy.data.objects["skull_teeth"].parent == root
    arm = bpy.data.objects["skull_jaw"].modifiers["NineJawSkin"].object
    assert not any("emission_channel" in obj for obj in root.children)
    nine.bake(root, {"jaw": [(0, 0), (1, 1), (2, 0)], "optic": [(1, 1)]}, 0)
    bpy.context.scene.frame_set(2)

    assert arm.pose.bones["jaw"].rotation_euler.x == pytest.approx(-math.radians(8 * 0.199))

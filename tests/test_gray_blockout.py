"""Gray blockout settings contract (fake bpy; no Blender)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _load():
    spec = importlib.util.spec_from_file_location("ss_profiles_gray", ROOT / "blender/profiles.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


profiles = _load()


class _Inputs(dict):
    pass


def _fake_bpy():
    bsdf = SimpleNamespace(
        inputs=_Inputs(
            {
                "Base Color": SimpleNamespace(default_value=(1, 0, 0, 1)),
                "Roughness": SimpleNamespace(default_value=0.1),
                "Metallic": SimpleNamespace(default_value=1.0),
                "Emission Strength": SimpleNamespace(default_value=5.0),
            }
        )
    )
    made = []

    def new_material(name):
        mat = SimpleNamespace(
            name=name,
            diffuse_color=(1, 0, 0, 1),
            roughness=0.1,
            metallic=1.0,
            use_nodes=False,
            node_tree=SimpleNamespace(nodes={"Principled BSDF": bsdf}),
        )
        made.append(mat)
        return mat

    def obj(name, kind, slots=1):
        mats = [SimpleNamespace(material=f"orig{i}") for i in range(slots)]
        data = SimpleNamespace(color=(1, 0.2, 0.2), materials=SimpleNamespace(append=None))
        data.materials.append = lambda m, mats=mats: mats.append(SimpleNamespace(material=m))
        return SimpleNamespace(
            name=name, type=kind, material_slots=mats, data=data, hide_render=False
        )

    objects = [
        obj("Floor", "MESH", 2),
        obj("Bare", "MESH", 0),
        obj("HazeBox", "MESH"),
        obj("WindowGlass", "MESH"),
        obj("Key", "LIGHT", 0),
        obj("Cam", "CAMERA", 0),
    ]
    bpy = SimpleNamespace(
        data=SimpleNamespace(
            materials=SimpleNamespace(new=new_material), objects=objects
        )
    )
    return bpy, made, objects, bsdf


def _scene():
    return SimpleNamespace(
        view_settings=SimpleNamespace(view_transform="Filmic", look="High Contrast"),
        world=SimpleNamespace(use_nodes=True, color=(0.1, 0.0, 0.3)),
    )


def test_contract_constants():
    g = profiles.GRAY_BLOCKOUT
    assert g["base_color"] == (0.5, 0.5, 0.5, 1.0)
    assert g["roughness"] == 0.9
    assert g["emission_strength"] == 0.0 and g["metallic"] == 0.0
    r, gg, b, _ = g["base_color"]
    assert r == gg == b  # neutral: no colour


def test_apply_overrides_materials(monkeypatch):
    bpy, made, objects, bsdf = _fake_bpy()
    monkeypatch.setitem(sys.modules, "bpy", bpy)
    scene = _scene()
    count = profiles.apply_gray_blockout(scene)
    assert count == 2 and len(made) == 1
    mat = made[0]
    assert mat.diffuse_color == (0.5, 0.5, 0.5, 1.0) and mat.roughness == 0.9
    assert bsdf.inputs["Base Color"].default_value == (0.5, 0.5, 0.5, 1.0)
    assert bsdf.inputs["Emission Strength"].default_value == 0.0
    floor, bare = objects[0], objects[1]
    assert all(s.material is mat for s in floor.material_slots)
    assert [s.material for s in bare.material_slots] == [mat]
    assert objects[2].hide_render and objects[3].hide_render  # haze, glass hidden
    assert objects[4].data.color == (1.0, 1.0, 1.0)  # lights white
    assert scene.world.color == (0.5, 0.5, 0.5) and not scene.world.use_nodes
    assert scene.view_settings.view_transform == "Standard"
    assert scene.view_settings.look == "None"


@pytest.mark.parametrize("name", ["preview", "show", "hero"])
def test_default_profiles_untouched(name):
    assert not any("gray" in k or "blockout" in k for k in profiles.get(name))
    assert set(profiles.PROFILES) == {"preview", "show", "hero"}


def test_hide_rules():
    assert profiles.gray_blockout_hides("DustMotes")
    assert profiles.gray_blockout_hides("window_glass")
    assert not profiles.gray_blockout_hides("Floor")

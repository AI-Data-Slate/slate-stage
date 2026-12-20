"""Card lift and glass emission floor reach the shader nodes (recording fake of bpy)."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender"))

from sets import crt_glass, reliquary  # noqa: E402

from slate_stage.sets import chapel_math as cm  # noqa: E402


class _Socket:
    def __init__(self, identifier: str):
        self.identifier = identifier
        self.default_value = 0.0


class _Node:
    def __init__(self, kind: str):
        self.kind = kind
        self.operation = self.blend_type = self.data_type = ""
        self.clamp_result = False
        self.image = None
        self.interpolation = ""
        names = [
            "Color", "Strength", "Factor_Float", "A_Color", "B_Color", "Result_Color",
            "Fac", "Shader", "BSDF", "Emission", "Alpha", "Surface", "Value",
        ]  # fmt: skip
        self.inputs = _Sockets(names)
        self.outputs = _Sockets(names)


class _Sockets(list):
    def __init__(self, names):
        super().__init__(_Socket(n) for n in names)

    def __getitem__(self, key):
        if isinstance(key, str):
            return next(s for s in self if s.identifier == key)
        return super().__getitem__(key)


class _Nodes(list):
    def new(self, kind: str) -> _Node:
        node = _Node(kind)
        self.append(node)
        return node

    def clear(self):
        del self[:]


class _Mat:
    def __init__(self):
        nodes = _Nodes()
        self.node_tree = types.SimpleNamespace(
            nodes=nodes, links=types.SimpleNamespace(new=lambda *a, **k: None)
        )


@pytest.fixture
def fake_bpy(monkeypatch: pytest.MonkeyPatch):
    image = types.SimpleNamespace(colorspace_settings=types.SimpleNamespace(name=""), alpha_mode="")
    fake = types.SimpleNamespace(
        data=types.SimpleNamespace(
            materials=types.SimpleNamespace(new=lambda name: _Mat()),
            images=types.SimpleNamespace(load=lambda *a, **k: image),
        )
    )
    for module in (reliquary, crt_glass):
        monkeypatch.setattr(module, "bpy", fake)
    return fake


def _emission(mat) -> _Node:
    return next(n for n in mat.node_tree.nodes if n.kind == "ShaderNodeEmission")


def test_base_layer_material_keeps_the_plate_fidelity(fake_bpy):
    """The lift belongs to the chapel hook; the base builder never lifts (hooks-off parity)."""
    plain = reliquary._layer_material("x", Path("x.png"), True)
    assert _emission(plain).inputs["Strength"].default_value == 1.0
    assert "lift" not in reliquary._layer_material.__code__.co_varnames[:4]


def test_glass_material_lightens_against_the_green_floor(fake_bpy):
    plain = crt_glass._material(Path("g.png"))
    floored = crt_glass._material(Path("g.png"), floor=True)
    assert not [n for n in plain.node_tree.nodes if n.kind == "ShaderNodeMix"]
    (mix,) = [n for n in floored.node_tree.nodes if n.kind == "ShaderNodeMix"]
    assert mix.blend_type == "LIGHTEN" and mix.data_type == "RGBA"
    assert tuple(mix.inputs["B_Color"].default_value)[:3] == cm.GLASS_FLOOR_RGB
    # only the floored reliquary_v1 glass is dialled down (too neon wide); other sets stay at 3.0
    assert pytest.approx(3.0) == crt_glass.GLASS_STRENGTH
    assert pytest.approx(2.35) == crt_glass.GLASS_STRENGTH_FLOOR
    assert _emission(plain).inputs["Strength"].default_value == pytest.approx(3.0)
    assert _emission(floored).inputs["Strength"].default_value == pytest.approx(2.35)

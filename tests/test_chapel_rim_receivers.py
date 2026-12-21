"""The warm brass rim strips must not light the CRT glass, funnel or gasket (EP17 cog_wide bug)."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender"))

from sets import chapel  # noqa: E402


class _Objs(list):
    def link(self, obj):
        self.append(obj.name)

    def __contains__(self, name):
        return list.__contains__(self, name)


class _Col:
    def __init__(self, name):
        self.name = name
        self.objects = _Objs()


def _mesh(name, mat="Mat_AgedBrass", children=()):
    mats = [types.SimpleNamespace(material=types.SimpleNamespace(name=mat))]
    return types.SimpleNamespace(
        name=name, type="MESH", material_slots=mats, children=list(children), get=lambda k: None
    )


@pytest.fixture
def fake_bpy(monkeypatch):
    cols = {}

    def new(name):
        cols[name] = _Col(name)
        return cols[name]

    monkeypatch.setattr(
        chapel,
        "bpy",
        types.SimpleNamespace(
            types=types.SimpleNamespace(ObjectLightLinking=object),
            data=types.SimpleNamespace(collections=types.SimpleNamespace(new=new)),
        ),
        raising=False,
    )
    return cols


def _root(parts):
    host = types.SimpleNamespace(
        name="MechanicusScreen_ReliquaryHost",
        type="EMPTY",
        children=parts,
        material_slots=[],
        get=lambda k: "mechanicus_screen_host" if k == "slate_set_layer" else None,
    )
    return types.SimpleNamespace(children=[host])


def test_crt_glass_funnel_gasket_are_not_rim_receivers(fake_bpy):
    s = "MechanicusScreen"
    parts = [
        _mesh(f"{s}_BrassBezel"),
        _mesh(f"{s}_Rivet", "Mat_BrassLip"),
        _mesh(f"{s}_ArmorShell", "Mat_GunmetalArmor"),
        _mesh(f"{s}_InnerFunnel", "Mat_DarkBronze"),
        _mesh(f"{s}_RubberGasket", "Mat_RubberGasket"),
        _mesh(f"{s}_BezelInnerLip"),
        _mesh(f"{s}_CRT_Phosphor", f"{s}_Phosphor_mat"),
        _mesh(f"{s}_CRT_GlassSpec", f"{s}_GlassSpec_mat"),
    ]
    groups = chapel._screen_receivers(_root(parts))
    assert set(groups["brass"].objects) == {f"{s}_BrassBezel", f"{s}_Rivet"}
    assert set(groups["steel"].objects) == {f"{s}_ArmorShell"}
    linked = set(groups["brass"].objects) | set(groups["steel"].objects)
    for part in chapel.RIM_EXCLUDED_NAME_PARTS:
        assert not any(part in n for n in linked)

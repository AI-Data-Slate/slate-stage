"""The chapel pass is routed from the atmosphere hook, for ``reliquary_v1`` only."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender"))

import staging  # noqa: E402
from sets import atmosphere, chapel  # noqa: E402

from slate_stage.sets import chapel_math as cm  # noqa: E402


class _Fx:
    def __init__(self, kind, intensity=1.0):
        self.kind, self.intensity, self.t_start, self.t_end = kind, intensity, 0.0, 4.0


def _ctx(set_ref: str, smoke: float = 1.0) -> dict:
    scene = types.SimpleNamespace(fx=[_Fx("candle_flicker"), _Fx("smoke", smoke)])
    return {
        "scene": scene,
        "set_ref": set_ref,
        "root": object(),
        "profile": "show",
        "opts": {},
        "frame_count": 4,
        "fps": 24,
        "start_s": 0.0,
    }


@pytest.fixture
def routed(monkeypatch: pytest.MonkeyPatch):
    edit = types.SimpleNamespace(keyframe_new_interpolation_type="BEZIER")
    fake = types.SimpleNamespace(
        context=types.SimpleNamespace(preferences=types.SimpleNamespace(edit=edit))
    )
    monkeypatch.setattr(atmosphere, "bpy", fake)
    monkeypatch.setattr(atmosphere, "HAS_BPY", True)
    monkeypatch.setattr(atmosphere, "_load_anchors", lambda ctx: [])
    monkeypatch.setattr(atmosphere, "_volumetrics", lambda profile: True)
    calls: dict[str, list] = {"chapel": [], "embers": [], "volume": []}
    monkeypatch.setattr(atmosphere, "_build_embers", lambda *a, **k: calls["embers"].append(1))
    monkeypatch.setattr(
        atmosphere, "_build_volume", lambda *a, **k: calls["volume"].append(k.get("density"))
    )
    monkeypatch.setattr(
        chapel, "build", lambda ctx, *a, **k: calls["chapel"].append(ctx["set_ref"])
    )
    return calls


def test_only_reliquary_v1_gets_the_chapel_pass_and_not_the_old_embers(routed):
    atmosphere.build(_ctx("reliquary_v1"))
    assert routed["chapel"] == ["reliquary_v1"]
    assert routed["embers"] == []  # the 44 old embers are replaced, never doubled
    assert routed["volume"] == [atmosphere.CHAPEL_VOLUME_DENSITY]


@pytest.mark.parametrize("set_ref", ["reliquary_portrait_v1", "primus_math_v1"])
def test_other_sets_keep_their_old_atmosphere(routed, set_ref):
    atmosphere.build(_ctx(set_ref))
    assert routed["chapel"] == []
    if set_ref != "primus_math_v1":
        assert routed["embers"] == [1]
        assert routed["volume"] == [None]  # builder default: the old density


def test_shipped_cog_feed_set_gets_the_chapel_pass():
    # reliquary_mechanicus_v1 is the EP16 cog_feed / cog_wide set: it must run #59's whole pass
    assert "reliquary_mechanicus_v1" in cm.LIFTED_SETS


def test_mechanicus_set_runs_chapel_pass(routed):
    atmosphere.build(_ctx("reliquary_mechanicus_v1"))
    assert routed["chapel"] == ["reliquary_mechanicus_v1"]
    assert routed["embers"] == []
    assert routed["volume"] == [cm.MECHANICUS_VOLUME_DENSITY]


def test_volume_densities_old_is_preserved_and_chapel_is_thicker():
    assert atmosphere.VOLUME_DENSITY == 0.03
    assert atmosphere.CHAPEL_VOLUME_DENSITY == 0.04


def test_chapel_build_is_a_noop_without_blender(monkeypatch):
    monkeypatch.setattr(chapel, "HAS_BPY", False)
    assert chapel.build(_ctx("reliquary_v1")) is None


def test_hook_contract_is_unchanged():
    from sets import registry

    assert registry.HOOKS == ("atmosphere", "crt_glass", "post")


@pytest.mark.parametrize(
    ("smoke", "volumetrics", "want"),
    [(1.0, True, True), (0.0, True, False), (1.0, False, False)],
)
def test_plume_is_gated_by_smoke_fx_and_volumetrics(monkeypatch, smoke, volumetrics, want):
    monkeypatch.setattr(atmosphere, "_volumetrics", lambda profile: volumetrics)
    assert chapel._plume_wanted(_ctx("reliquary_v1", smoke), atmosphere) is want


def test_plume_opacity_follows_the_smoke_fx_per_frame():
    fx = [_Fx("smoke", 0.5)]
    fx[0].t_start, fx[0].t_end = 1.0, 2.0
    from slate_stage.sets import atmosphere_math as am

    assert chapel._plume_scales(
        {"scene": types.SimpleNamespace(fx=fx)}, am, [(1, 0.5), (2, 1.5)]
    ) == [
        (1, 0.5, 0.0),
        (2, 1.5, 0.5),
    ]


def _fake_light(energy, volume=1.0):
    return types.SimpleNamespace(data=types.SimpleNamespace(energy=energy, volume_factor=volume))


def _fake_bpy(lights):
    return types.SimpleNamespace(
        data=types.SimpleNamespace(objects=types.SimpleNamespace(get=lights.get))
    )


def test_default_host_lights_are_boosted_per_host(monkeypatch):
    lights = {
        "HostKey_ferrum": _fake_light(staging.KEY_ENERGY),
        "HostRim_ferrum": _fake_light(staging.RIM_ENERGY),
        "HostKey_nine": _fake_light(staging.KEY_ENERGY),
        "HostRim_nine": _fake_light(staging.RIM_ENERGY),
    }
    monkeypatch.setattr(chapel, "bpy", _fake_bpy(lights))
    chapel._boost_host_lights()
    assert lights["HostKey_ferrum"].data.energy == pytest.approx(staging.KEY_ENERGY * 24)
    assert lights["HostRim_ferrum"].data.energy == pytest.approx(staging.RIM_ENERGY * 6)
    assert lights["HostKey_ferrum"].data.volume_factor == 0.03
    assert lights["HostRim_ferrum"].data.volume_factor == 0.03
    assert lights["HostKey_nine"].data.energy == pytest.approx(staging.KEY_ENERGY * 6)
    assert lights["HostRim_nine"].data.energy == pytest.approx(staging.RIM_ENERGY * 3)
    assert lights["HostKey_nine"].data.volume_factor == 0.08


def test_user_host_light_overrides_are_never_multiplied(monkeypatch):
    lights = {
        "HostKey_ferrum": _fake_light(staging.KEY_ENERGY * 24, 0.03),  # --host-light-gain 24,x
        "HostRim_ferrum": _fake_light(staging.RIM_ENERGY, 0.5),  # default gain, user volume
        "HostKey_nine": _fake_light(100.0),
    }
    monkeypatch.setattr(chapel, "bpy", _fake_bpy(lights))
    chapel._boost_host_lights()  # missing lights (no HostRim_nine) are skipped
    assert lights["HostKey_ferrum"].data.energy == staging.KEY_ENERGY * 24
    assert lights["HostRim_ferrum"].data.energy == staging.RIM_ENERGY
    assert lights["HostRim_ferrum"].data.volume_factor == 0.5
    assert (
        lights["HostKey_nine"].data.energy == 100.0
        and lights["HostKey_nine"].data.volume_factor == 1.0
    )


class _Node:
    def __init__(self, idname):
        self.bl_idname = idname
        self.inputs = {"Strength": types.SimpleNamespace(default_value=1.0)}


def _card(layer):
    nodes = [_Node("ShaderNodeTexImage"), _Node("ShaderNodeEmission")]
    mat = types.SimpleNamespace(node_tree=types.SimpleNamespace(nodes=nodes))
    obj = types.SimpleNamespace(
        data=types.SimpleNamespace(materials=[mat]), props={"slate_set_layer": layer}
    )
    obj.get = obj.props.get
    return obj, nodes[1]


def test_chapel_lifts_the_layer_card_emission_not_the_base_builder():
    cards = {name: _card(name) for name in ("wall", "housing", "candles", "foreground", "glass")}
    root = types.SimpleNamespace(children=[c for c, _ in cards.values()])
    chapel._apply_lift(root, cm)
    for name, (_, emission) in cards.items():
        want = cm.layer_lift("reliquary_v1", name)
        assert emission.inputs["Strength"].default_value == want
    assert cards["glass"][1].inputs["Strength"].default_value == 1.0


def test_mechanicus_host_boost_and_lift_are_scoped_to_that_set(monkeypatch):
    lights = {
        "HostKey_ferrum": _fake_light(staging.KEY_ENERGY),
        "HostRim_nine": _fake_light(staging.RIM_ENERGY),
    }
    monkeypatch.setattr(chapel, "bpy", _fake_bpy(lights))
    chapel._boost_host_lights("reliquary_mechanicus_v1")
    assert lights["HostKey_ferrum"].data.energy == pytest.approx(staging.KEY_ENERGY * 11)
    assert lights["HostRim_nine"].data.energy == pytest.approx(staging.RIM_ENERGY * 2.5)

    card, emission = _card("wall")
    chapel._apply_lift(types.SimpleNamespace(children=[card]), cm, "reliquary_mechanicus_v1")
    assert emission.inputs["Strength"].default_value == 1.15

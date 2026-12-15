"""blender/staging.py: pure helpers import without bpy."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "blender"))
_spec = importlib.util.spec_from_file_location("staging", REPO / "blender" / "staging.py")
staging = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(staging)


def _meta(facing="right"):
    return [{"id": "nine", "facing": facing, "position": (1.0, 2.0, 3.0), "height_m": 0.5}]


def test_host_light_specs_warm_key_and_cool_rim():
    key, rim = staging.host_light_specs(_meta("right"))
    assert key["energy"] == 25.0 and rim["energy"] == 12.0
    assert key["color"] == (1.0, 0.72, 0.42) and rim["color"] == (0.45, 0.62, 1.0)
    assert key["radius"] == 0.35 and rim["radius"] == 0.45
    assert key["actor_id"] == rim["actor_id"] == "nine"
    # facing right: sign_x = -1 -> key at px + 0.8, rim at px - 0.9
    assert key["location"] == pytest.approx((1.8, 0.8, 3.55))
    assert rim["location"] == pytest.approx((0.1, 1.2, 3.65))


def test_host_light_specs_mirrors_for_left_facing():
    key, rim = staging.host_light_specs(_meta("left"))
    assert key["location"][0] == pytest.approx(0.2)
    assert rim["location"][0] == pytest.approx(1.9)


def test_host_light_specs_positive_scale_heights():
    specs = staging.host_light_specs([{**_meta()[0], "height_m": 2.0}])
    assert all(s["location"][2] > 3.0 for s in specs)


def test_add_host_lights_skips_without_light_linking(monkeypatch, capsys):
    monkeypatch.setattr(staging, "HAS_BPY", True)
    monkeypatch.setattr(staging, "bpy", SimpleNamespace(types=SimpleNamespace()))
    assert staging.add_host_lights(SimpleNamespace(cast=[]), {}, None) is None
    assert "ObjectLightLinking unavailable" in capsys.readouterr().out


def test_add_host_lights_skips_without_bpy(capsys):
    assert staging.HAS_BPY is False
    staging.add_host_lights(SimpleNamespace(cast=[]), {}, None)
    assert "ObjectLightLinking unavailable" in capsys.readouterr().out


def test_build_stage_actors_uses_marks_and_placeholder(monkeypatch):
    class Card:
        def __init__(self):
            self.scale = (1, 1, 1)
            self.location = (0, 0, 0)

    built = {}
    monkeypatch.setattr(
        staging,
        "_build_actor",
        lambda *a, **k: built.setdefault("args", (a, k)) and None,
    )
    mark = SimpleNamespace(position=(0.5, 0.1, 1.2), scale=0.4, rig_variant="r045")
    setup = SimpleNamespace(cast_marks={"nine": mark})
    actor = SimpleNamespace(id="nine", rig_ref="skull_mk3", facing="right", rig_variant=None)
    scene = SimpleNamespace(cast=[actor])
    calls = []

    def placeholder(name, pos, actor_id="", facing="right"):
        calls.append((name, pos, actor_id, facing))
        return Card()

    out = staging.build_stage_actors(scene, setup, Path("."), placeholder)
    assert built["args"][0][3] == (0.0, 0.0, 0.0)
    assert built["args"][1]["variant"] == "r045"
    assert calls[0][1] == pytest.approx((0.5, 0.1, 1.4))
    assert out["nine"].scale == (0.4, 0.4, 0.4)

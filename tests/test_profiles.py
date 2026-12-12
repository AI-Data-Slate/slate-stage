"""blender/profiles.py is importable and testable without bpy."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _load():
    spec = importlib.util.spec_from_file_location("ss_profiles", ROOT / "blender" / "profiles.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


profiles = _load()
REQUIRED = {"engine", "samples", "volumetrics", "dof", "denoise"}


def fake_scene(with_cam: bool = True):
    cam_data = SimpleNamespace(dof=SimpleNamespace(use_dof=True))
    return SimpleNamespace(
        render=SimpleNamespace(engine="X"),
        eevee=SimpleNamespace(),
        cycles=SimpleNamespace(),
        view_settings=SimpleNamespace(view_transform="AgX", look="Medium Contrast"),
        camera=SimpleNamespace(data=cam_data) if with_cam else None,
    )


def test_profile_names_and_keys():
    assert set(profiles.PROFILES) == {"preview", "show", "hero"}
    for name, cfg in profiles.PROFILES.items():
        assert set(cfg) >= REQUIRED, name


def test_profile_shapes():
    p = profiles.PROFILES
    assert p["preview"]["engine"] == "EEVEE" and not p["preview"]["volumetrics"]
    assert p["preview"]["dof"] is False
    assert p["show"]["engine"] == "EEVEE"
    assert p["hero"]["engine"] == "CYCLES"
    assert p["hero"]["samples"] == 64 and p["hero"]["denoise"] is True


def test_get_unknown_raises():
    with pytest.raises(ValueError):
        profiles.get("nope")
    assert profiles.get("show") == profiles.PROFILES["show"]


def test_get_returns_copy():
    cfg = profiles.get("show")
    cfg["samples"] = 999
    assert profiles.PROFILES["show"]["samples"] != 999


def test_apply_color_sets_standard_none():
    scene = fake_scene()
    profiles.apply_color(scene)
    assert scene.view_settings.view_transform == "Standard"
    assert scene.view_settings.look == "None"


def test_apply_preview_disables_dof_and_color():
    scene = fake_scene()
    profiles.apply(scene, "preview")
    assert scene.camera.data.dof.use_dof is False
    assert scene.view_settings.view_transform == "Standard"
    assert scene.render.engine == "BLENDER_EEVEE"
    assert scene.eevee.taa_render_samples == profiles.PROFILES["preview"]["samples"]


def test_apply_show_keeps_dof_and_sets_samples():
    scene = fake_scene()
    profiles.apply(scene, "show")
    assert scene.camera.data.dof.use_dof is True
    assert scene.eevee.taa_render_samples == profiles.PROFILES["show"]["samples"]


def test_apply_without_camera_is_fine():
    profiles.apply(fake_scene(with_cam=False), "preview")


def test_apply_unknown_raises():
    with pytest.raises(ValueError):
        profiles.apply(fake_scene(), "nope")


def test_apply_opts_override():
    scene = fake_scene()
    profiles.apply(scene, "show", {"samples": 7})
    assert scene.eevee.taa_render_samples == 7


def test_apply_hero_sets_cycles():
    scene = fake_scene()
    profiles.apply(scene, "hero", {"skip_device": True})
    assert scene.render.engine == "CYCLES"
    assert scene.cycles.samples == 64
    assert scene.cycles.use_denoising is True


def test_device_check_unexpected_device_raises(monkeypatch):
    gpu = types.SimpleNamespace(
        init=lambda: None,
        platform=types.SimpleNamespace(
            backend_type_get=lambda: "VULKAN",
            renderer_get=lambda: "Some Other GPU",
            vendor_get=lambda: "ACME",
        ),
    )
    bpy = types.SimpleNamespace(app=types.SimpleNamespace(version_string="5.3.1"))
    monkeypatch.setitem(sys.modules, "gpu", gpu)
    monkeypatch.setitem(sys.modules, "bpy", bpy)
    monkeypatch.setattr(profiles.sys, "platform", "win32")
    with pytest.raises(RuntimeError):
        profiles.device_check("EEVEE")
    gpu.platform.renderer_get = lambda: "NVIDIA GeForce RTX 3080"
    out = profiles.device_check("EEVEE")
    assert set(out) == {"backend", "device", "blender"}
    assert out["blender"] == "5.3.1"


def test_device_check_unknown_engine_raises(monkeypatch):
    monkeypatch.setitem(sys.modules, "bpy", types.SimpleNamespace())
    with pytest.raises(ValueError):
        profiles.device_check("NOPE")

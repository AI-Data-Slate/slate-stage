"""Render profiles (preview / show / hero). Importable without bpy.

``PROFILES`` maps a name to a settings dict; ``apply`` pushes one onto a Blender
scene. Every profile carries ``engine``, ``samples``, ``volumetrics``, ``dof`` and
``denoise``; ``show`` adds the tuned EEVEE keys (shadows, volumetric sampling).
Properties are set only when the running Blender exposes them, so a property that
a Blender release renames is skipped rather than fatal.
"""

from __future__ import annotations

import sys

PROFILES: dict[str, dict] = {
    "preview": {
        "engine": "EEVEE",
        "samples": 8,
        "volumetrics": False,
        "dof": False,
        "denoise": False,
        "shadow_ray_count": 1,
        "shadow_step_count": 2,
    },
    "show": {
        "engine": "EEVEE",
        "samples": 8,
        "volumetrics": True,
        "dof": True,
        "denoise": False,
        "shadow_ray_count": 1,
        "shadow_step_count": 2,
        "volumetric_samples": 8,
        "volumetric_tile_size": "8",
        "use_volumetric_shadows": False,
        "use_raytracing": False,
        "use_fast_gi": False,
    },
    "hero": {
        "engine": "CYCLES",
        "samples": 64,
        "volumetrics": True,
        "dof": True,
        "denoise": True,
    },
}

# EEVEE scene properties copied verbatim from the profile when present.
_EEVEE_KEYS = (
    "shadow_ray_count",
    "shadow_step_count",
    "volumetric_samples",
    "volumetric_tile_size",
    "use_volumetric_shadows",
    "use_raytracing",
    "use_fast_gi",
)


def get(name: str) -> dict:
    """Return a copy of the named profile; ``ValueError`` when unknown."""
    if name not in PROFILES:
        raise ValueError(f"unknown profile {name!r}; expected one of {sorted(PROFILES)}")
    return dict(PROFILES[name])


def apply_color(bpy_scene) -> None:
    """View transform Standard, look None: painted colours render as painted."""
    bpy_scene.view_settings.view_transform = "Standard"
    bpy_scene.view_settings.look = "None"


def _eevee_engine_id(scene) -> str:
    try:
        items = {i.identifier for i in scene.render.bl_rna.properties["engine"].enum_items}
    except (AttributeError, KeyError):
        return "BLENDER_EEVEE"
    return "BLENDER_EEVEE" if "BLENDER_EEVEE" in items else "BLENDER_EEVEE_NEXT"


def cycles_backend() -> str:
    """Cycles compute backend for this OS: OptiX on Windows and Linux, Metal otherwise."""
    return "OPTIX" if sys.platform in ("win32", "linux") else "METAL"


def _usable_gpu(device, backend: str) -> bool:
    """A device whose Cycles ``type`` is ``backend``.

    Selection is by backend only: an OptiX device is NVIDIA hardware by definition, and its
    marketing name need not say so (``Tesla T4``). CPU/software devices never match.
    """
    return device.type == backend


def enable_cycles_device(scene) -> str:
    """Select the GPU backend for ``scene``; return the enabled device names.

    The single Cycles device-selection path (profiles and ``bench/bench_scene.py``).
    Raises ``RuntimeError`` when no device of the platform backend exists.
    """
    import bpy

    prefs = bpy.context.preferences.addons["cycles"].preferences
    backend = cycles_backend()
    prefs.compute_device_type = backend
    prefs.get_devices()
    for d in prefs.devices:
        d.use = _usable_gpu(d, backend)
    device = ", ".join(d.name for d in prefs.devices if d.use)
    if not device:
        raise RuntimeError(f"No {backend} render device available")
    scene.cycles.device = "GPU"
    return device


def _apply_cycles(scene, cfg: dict, skip_device: bool) -> None:
    scene.render.engine = "CYCLES"
    if not skip_device:
        enable_cycles_device(scene)
    scene.cycles.samples = cfg["samples"]
    scene.cycles.use_denoising = bool(cfg["denoise"])
    scene.cycles.use_adaptive_sampling = False


def apply(bpy_scene, name: str, opts: dict | None = None) -> dict:
    """Configure ``bpy_scene`` for profile ``name``; ``opts`` overrides profile keys.

    ``opts["skip_device"]`` skips the Cycles device lookup (used by tests).
    Returns the effective settings.
    """
    cfg = get(name)
    opts = dict(opts or {})
    skip_device = bool(opts.pop("skip_device", False))
    cfg.update(opts)
    apply_color(bpy_scene)
    if cfg["engine"] == "CYCLES":
        _apply_cycles(bpy_scene, cfg, skip_device)
    else:
        bpy_scene.render.engine = _eevee_engine_id(bpy_scene)
        eevee = bpy_scene.eevee
        eevee.taa_render_samples = cfg["samples"]
        for key in _EEVEE_KEYS:
            if key in cfg and hasattr(eevee, key):
                setattr(eevee, key, cfg[key])
    cam = getattr(bpy_scene, "camera", None)
    if not cfg["dof"] and cam is not None and getattr(cam, "data", None) is not None:
        cam.data.dof.use_dof = False
    return cfg


def _check_eevee_gpu(backend: str, vendor: str, device: str) -> None:
    """Raise ``RuntimeError`` unless the EEVEE GL/Vulkan/Metal device is the expected real GPU."""
    if sys.platform == "win32":
        if "rtx 3080" not in device.lower():
            raise RuntimeError(f"Unexpected EEVEE device: {vendor} / {device}")
    elif sys.platform == "linux":
        # Headless Linux needs Xvfb + NVIDIA GLX; plain EGL falls back to Mesa llvmpipe.
        if "llvmpipe" in device.lower() or "software" in device.lower():
            raise RuntimeError(f"Software renderer: {vendor} / {device}")
        if "nvidia" not in vendor.lower():
            raise RuntimeError(f"Unexpected EEVEE vendor: {vendor} / {device}")
        if backend not in ("OPENGL", "VULKAN"):
            raise RuntimeError(f"Unexpected EEVEE backend: {backend} / {vendor}")
    elif backend != "METAL" or "apple" not in vendor.lower():
        raise RuntimeError(f"Unexpected EEVEE backend: {backend} / {vendor}")


def device_check(engine: str) -> dict:
    """Return ``{"backend", "device", "blender"}`` for a profile ``engine`` value.

    ``"CYCLES"``: OptiX (Windows, Linux) / Metal device enumeration. ``"EEVEE"``: the
    ``gpu.platform`` vendor/renderer check (NVIDIA GLX on Linux; ``llvmpipe`` or any
    software renderer is an error). Raises ``RuntimeError`` on an unexpected device.
    """
    import bpy

    if engine == "CYCLES":
        prefs = bpy.context.preferences.addons["cycles"].preferences
        backend = cycles_backend()
        prefs.compute_device_type = backend
        prefs.get_devices()
        device = ", ".join(d.name for d in prefs.devices if _usable_gpu(d, backend))
        if not device:
            raise RuntimeError(f"No {backend} render device available")
        return {"backend": backend, "device": device, "blender": bpy.app.version_string}
    if engine != "EEVEE":
        raise ValueError(f"unknown engine {engine!r}")
    import gpu

    gpu.init()
    backend = gpu.platform.backend_type_get()
    device = gpu.platform.renderer_get()
    vendor = gpu.platform.vendor_get()
    _check_eevee_gpu(backend, vendor, device)
    return {
        "backend": backend,
        "device": f"{vendor} / {device}",
        "blender": bpy.app.version_string,
    }

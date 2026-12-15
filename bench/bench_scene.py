"""Representative cutout stage; invoked inside Blender by run_bench.sh.

bench_scene.build(profile) constructs the scene and configures the renderer.
It never calls bpy.ops.render itself; run_bench.sh drives rendering and timing.
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import bpy  # noqa: E402  (only runs inside Blender)

HERE = Path(__file__).resolve().parent
DEFAULT_FRAMES = 48


def clear_scene():
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)


def material(name: str, obj):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    obj.data.materials.clear()
    obj.data.materials.append(mat)
    return mat.node_tree


def add_box(name, loc, scale):
    bpy.ops.mesh.primitive_cube_add(size=2, location=loc)
    obj = bpy.context.object
    obj.name, obj.scale = name, scale
    return obj


def add_light(loc, color):
    bpy.ops.object.light_add(type="POINT", location=loc)
    light = bpy.context.object.data
    light.color = color
    light.shadow_soft_size = 0.35
    light.use_shadow = True
    if hasattr(light, "use_shadow_jitter"):
        light.use_shadow_jitter = True
    return light


def bench_frames() -> int:
    """Frame count: ``SLATE_BENCH_FRAMES`` when set, else the recorded-baseline 48."""
    return int(os.environ.get("SLATE_BENCH_FRAMES", DEFAULT_FRAMES))


def build(profile: str, lights: int = 6) -> dict:
    # blender/ is not on sys.path inside a bare `blender -P bench/run_bench.py`.
    sys.path.insert(0, str(HERE.parent / "blender"))
    import profiles

    frames = bench_frames()
    clear_scene()
    s = bpy.context.scene
    s.render.resolution_x, s.render.resolution_y, s.render.resolution_percentage = 1920, 1080, 100
    s.frame_start, s.frame_end = 1, frames
    s.render.fps, s.render.fps_base = 48, 5
    s.render.image_settings.file_format = "PNG"

    # room box
    for name, loc, scale in [
        ("floor", (0, 0, -0.1), (6, 6, 0.1)),
        ("back", (0, 3, 2), (6, 0.1, 3)),
        ("left", (-5, 0, 2), (0.1, 4, 3)),
        ("right", (5, 0, 2), (0.1, 4, 3)),
    ]:
        obj = add_box(name, loc, scale)
        tree = material(name, obj)
        tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.09, 0.11, 0.15, 1)

    # three alpha-textured character cutouts
    for name, x, y in [("nine", -1.9, 0.2), ("scum", 0, 0.65), ("ferrum", 1.9, 0.0)]:
        bpy.ops.mesh.primitive_plane_add(size=2.5, location=(x, y, 1.25))
        card = bpy.context.object
        card.name = name
        card.rotation_euler[0] = math.radians(90)  # upright, facing camera (-Y)
        tree = material(name, card)
        tex = tree.nodes.new("ShaderNodeTexImage")
        img = bpy.data.images.load(str(HERE / "cards" / f"{name}.png"))
        tex.image = img
        card.scale = (img.size[0] / img.size[1], 1.0, 1.0)
        shader = tree.nodes["Principled BSDF"]
        for out, dest in (("Color", "Base Color"), ("Alpha", "Alpha")):
            tree.links.new(tex.outputs[out], shader.inputs[dest])
        shader.inputs["Alpha"].default_value = 1.0  # set with link above

    # N point lights with flicker keyframes (N=6 is the legacy bank); total energy
    # is constant in N.
    cols = math.ceil(lights / 2)
    for i in range(lights):
        loc = ((i % cols - (cols - 1) / 2) * 4 / max(cols - 1, 1), -2 + 4 * (i // cols), 2.8)
        light = add_light(loc, (1, 0.55, 0.28) if i % 2 else (0.55, 0.75, 1))
        for frame in range(1, 51, 3):
            light.energy = (450 + 110 * math.sin(frame * 0.85 + i)) * 6 / lights
            light.keyframe_insert(data_path="energy", frame=frame)

    # fog volume (skipped for eevee_fast)
    if profile != "eevee_fast":
        obj = add_box("fog", (0, 0, 2), (5, 3, 2))
        tree = material("fog", obj)
        tree.nodes.remove(tree.nodes["Principled BSDF"])
        scatter = tree.nodes.new("ShaderNodeVolumeScatter")
        scatter.inputs["Density"].default_value = 0.065
        tree.links.new(scatter.outputs[0], tree.nodes["Material Output"].inputs["Volume"])

    # DOF camera with a 5 s dolly
    cam_data = bpy.data.cameras.new("dolly")
    cam = bpy.data.objects.new("dolly", cam_data)
    bpy.context.collection.objects.link(cam)
    cam.location = (0, -10, 1.5)
    cam.rotation_euler = (math.radians(90), 0, 0)
    cam.data.lens = 46
    cam.data.dof.use_dof = True
    cam.data.dof.focus_distance = 10
    cam.data.dof.aperture_fstop = 3.5
    bpy.context.scene.camera = cam
    cam.keyframe_insert(data_path="location", frame=1)
    cam.location = (0.25, -9, 1.55)
    cam.keyframe_insert(data_path="location", frame=frames)

    # renderer config + device verification
    if profile == "cycles_64":
        s.render.engine = "CYCLES"
        profiles.enable_cycles_device(s)
        s.cycles.samples = 64
        s.cycles.use_denoising = True
        s.cycles.use_adaptive_sampling = False
        return profiles.device_check("CYCLES")
    s.render.engine = "BLENDER_EEVEE"
    if profile == "eevee_show":
        profiles.apply(s, "show")
    elif profile == "eevee_show_ref":
        profiles.apply_color(s)  # untuned render, same colour management
        s.eevee.taa_render_samples = 64
    return profiles.device_check("EEVEE")

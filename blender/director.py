"""Director stub: builds an empty Blender scene from a scene.yaml file.

Runs inside Blender: blender -b --factory-startup -P blender/director.py -- scene.yaml out_dir

This stub creates placeholder cards for actors, a camera from the scene, and renders N
preview frames. Exports out_dir/scene.glb for Godot-readiness smoke testing.

bpy imports are isolated so pytest runs without Blender.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Isolate bpy imports: only available when running inside Blender
try:
    import math

    import bpy
    from mathutils import Vector

    HAS_BPY = True
except ImportError:
    HAS_BPY = False
    bpy = None  # type: ignore
    Vector = None  # type: ignore
    math = None  # type: ignore


def clear_scene():
    """Remove all objects from the current scene."""
    if not HAS_BPY:
        return
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)


def create_placeholder_card(name: str, position: tuple[float, float, float], size: float = 1.0):
    """Create a simple upright mesh card (plane) at the given position."""
    if not HAS_BPY:
        return None
    bpy.ops.mesh.primitive_plane_add(size=size, location=position)
    plane = bpy.context.active_object
    plane.name = name
    # 2.5D cutout cards stand upright facing -Y (toward the stub camera on -Y).
    plane.rotation_euler[0] = math.radians(90)
    # Give the placeholder a visible solid color in Workbench preview renders.
    mat = bpy.data.materials.new(f"{name}_placeholder")
    mat.diffuse_color = (0.8, 0.4, 0.2, 1.0)
    plane.data.materials.append(mat)
    return plane


def create_camera(
    name: str,
    position: tuple[float, float, float],
    rotation: tuple[float, float, float],
):
    """Create a camera at the given position and rotation."""
    if not HAS_BPY:
        return None
    cam_data = bpy.data.cameras.new(name)
    cam_obj = bpy.data.objects.new(name, cam_data)
    bpy.context.collection.objects.link(cam_obj)
    cam_obj.location = position
    cam_obj.rotation_euler = [math.radians(deg) for deg in rotation]
    # Default scene camera rotation (0,0,0) points straight down; aim at the
    # origin so placeholder cards at z=0 are visible in the preview.
    if all(abs(deg) < 0.001 for deg in rotation):
        direction = Vector((0.0, 0.0, 0.0)) - cam_obj.location
        cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.camera = cam_obj
    return cam_obj


def render_frames(
    out_dir: Path,
    frame_count: int = 3,
    fps: int = 24,
    fast: bool = False,
    resolution: tuple[int, int] | None = None,
):
    """Render preview frames to out_dir."""
    if not HAS_BPY:
        print("Blender (bpy) not available; skipping render.", file=sys.stderr)
        return

    scene = bpy.context.scene
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = str(out_dir / "preview")

    # Set up engine: EEVEE by default, Workbench if fast
    if fast:
        scene.render.engine = "BLENDER_WORKBENCH"
        scene.display.shading.light = "FLAT"
        scene.display.shading.color_type = "MATERIAL"
        scene.display.shading.show_shadows = False
    else:
        scene.render.engine = "BLENDER_EEVEE_NEXT"

    if resolution is not None:
        scene.render.resolution_x, scene.render.resolution_y = resolution
        scene.render.resolution_percentage = 100
    scene.frame_start = 1
    scene.frame_end = frame_count

    bpy.ops.render.render(animation=True)


def export_glb(out_dir: Path):
    """Export the scene to GLB for Godot-readiness smoke testing."""
    if not HAS_BPY:
        print("Blender (bpy) not available; skipping export.", file=sys.stderr)
        return

    out_path = out_dir / "scene.glb"
    bpy.ops.export_scene.gltf(filepath=str(out_path), export_format="GLB")
    print(f"Exported {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Slate Stage director stub")
    parser.add_argument("scene", type=Path, help="Path to scene.yaml")
    parser.add_argument("out_dir", type=Path, help="Output directory for renders and GLB")
    parser.add_argument("--frames", type=int, default=3, help="Number of preview frames to render")
    parser.add_argument(
        "--qa",
        action="store_true",
        help="Also write blocking.png, bbox_overlay*.png and contact_sheet.png",
    )
    parser.add_argument("--fast", action="store_true", help="Use Workbench instead of EEVEE")
    parser.add_argument(
        "--resolution",
        type=str,
        default=None,
        metavar="WxH",
        help="Override render resolution (e.g., 320x180)",
    )

    # Blender passes its own flags in sys.argv; only parse args after `--`.
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    args = parser.parse_args(argv)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if not HAS_BPY:
        print("Error: bpy not available. This script must run inside Blender.", file=sys.stderr)
        print(
            "Usage: blender -b --factory-startup -P blender/director.py -- scene.yaml out_dir",
            file=sys.stderr,
        )
        sys.exit(1)

    # Blender's embedded Python may ignore PYTHONPATH; honor explicit override.
    import os

    extra_site = os.environ.get("SLATE_SITE_PACKAGES")
    if extra_site and extra_site not in sys.path:
        sys.path.insert(0, extra_site)
    # Import the scene validator (works without Blender).
    # When run via `blender -P`, sys.path[0] is the script's dir, not the repo root.
    repo_root = Path(__file__).resolve().parent.parent
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from slate_stage.validate import load_scene, validate_semantics

    scene, errors = load_scene(args.scene)
    if errors:
        for err in errors:
            print(f"Scene error: {err}", file=sys.stderr)
        sys.exit(1)
    assert scene is not None

    errors = validate_semantics(scene, args.scene)
    if errors:
        for err in errors:
            print(f"Scene error: {err}", file=sys.stderr)
        sys.exit(1)

    print(f"Loaded scene: {len(scene.cast)} actors, {len(scene.beats)} beats")

    # Clear and build scene
    clear_scene()

    # Create a wide camera from the first setup. If the scene uses the stub
    # convention (all rotations zero), place it on -Y looking at the origin
    # so both actor cards are visible in the preview.
    if scene.setups:
        setup = scene.setups[0]
        pos = setup.camera_pos
        if all(abs(r) < 0.001 for r in setup.camera_rotation):
            pos = (0.0, -8.0, 1.6)
        create_camera("MainCamera", pos, setup.camera_rotation)

    # Create placeholder cards for each actor
    for actor in scene.cast:
        x = -2.0 if actor.facing == "right" else 2.0
        create_placeholder_card(f"Actor_{actor.id}", (x, 0.0, 0.0))

    # Render preview frames
    resolution = None
    if args.resolution:
        w, h = args.resolution.lower().split("x")
        resolution = (int(w), int(h))
    render_frames(out_dir, args.frames, scene.meta.fps, args.fast, resolution)

    # Export GLB
    export_glb(out_dir)

    if args.qa:
        from slate_stage.qa.blocking import build_bbox_overlays, build_blocking_image
        from slate_stage.qa.contact_sheet import build_contact_sheet

        build_blocking_image(scene, out_dir / "blocking.png")
        build_bbox_overlays(scene, out_dir)
        build_contact_sheet(scene, out_dir, out_dir / "contact_sheet.png")
        print(f"QA artifacts written to {out_dir}")

    print(f"Director complete: outputs in {out_dir}")


if __name__ == "__main__":
    main()

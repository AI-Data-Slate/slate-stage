"""Build staged rigs and camera, export scene.glb and render preview frames.

Runs inside Blender: blender -b --factory-startup -P blender/director.py -- scene.yaml out_dir
"""

from __future__ import annotations

import argparse
import json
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


ACTOR_COLORS = {
    "nine": (0.90, 0.35, 0.27, 1.0),
    "ferrum": (0.27, 0.63, 0.90, 1.0),
}


def create_placeholder_card(
    name: str,
    position: tuple[float, float, float],
    size: float = 1.0,
    actor_id: str = "",
    facing: str = "right",
):
    """Create an upright mesh card with a per-actor color and facing marker.

    The distinct colors and the '>' / '<' marker make the placeholder legible
    to the vision QA gate (identity and facing in every rendered cell).
    """
    if not HAS_BPY:
        return None
    bpy.ops.mesh.primitive_plane_add(size=size, location=position)
    plane = bpy.context.active_object
    plane.name = name
    # 2.5D cutout cards stand upright facing -Y (toward the stub camera on -Y).
    plane.rotation_euler[0] = math.radians(90)
    mat = bpy.data.materials.new(f"{name}_placeholder")
    mat.diffuse_color = ACTOR_COLORS.get(actor_id, (0.8, 0.4, 0.2, 1.0))
    plane.data.materials.append(mat)

    marker = ">"
    if facing == "left":
        marker = "<"
    elif facing == "up":
        marker = "^"
    elif facing == "down":
        marker = "v"
    label = f"{actor_id} {marker}" if actor_id else marker
    font = bpy.data.curves.new(f"{name}_label", type="FONT")
    font.body = label
    font.size = 0.22
    font.align_x = "CENTER"
    text = bpy.data.objects.new(f"{name}_label", font)
    bpy.context.collection.objects.link(text)
    text.location = (position[0], position[1] - 0.05, position[2] + size / 2 + 0.12)
    text_mat = bpy.data.materials.new(f"{name}_label")
    text_mat.diffuse_color = (1.0, 1.0, 1.0, 1.0)
    font.materials.append(text_mat)
    return plane


def create_camera(
    name: str,
    position: tuple[float, float, float],
    rotation: tuple[float, float, float],
):
    """Create a camera at the given position and rotation (see camera_rig)."""
    if not HAS_BPY:
        return None
    import camera_rig

    return camera_rig.create_camera(name, position, rotation)


def apply_camera_state(cam, state):
    """Place a camera from a CameraState (see camera_rig)."""
    if not HAS_BPY or cam is None:
        return
    import camera_rig

    camera_rig.apply_camera_state(cam, state)


def keyframe_camera(cam, scene_model, frame_count: int, fps: int, start_s: float = 0.0):
    """Keyframe the camera for every rendered frame from the camera program.

    Per-frame keys make cuts and moves exact at the frame the QA captions
    describe (including the cut to the target station at a move's end).
    ``start_s`` shifts the sampled scene time in lockstep with --performance.
    """
    if not HAS_BPY or cam is None:
        return
    import camera_rig

    from slate_stage.camera_program import camera_state_at

    for frame in range(1, frame_count + 1):
        t = start_s + (frame - 1) / fps
        apply_camera_state(cam, camera_state_at(scene_model, t))
        cam.keyframe_insert(data_path="location", frame=frame)
        cam.keyframe_insert(data_path="rotation_euler", frame=frame)
        if getattr(cam, "data", None) is not None:
            camera_rig.key_optics(cam, frame)
    cuts: set[int] = set()
    racks: set[int] = set()
    if getattr(scene_model, "setups", None):
        from slate_stage.camera_program import rack_focus_frames
        from slate_stage.transitions import hard_cut_frames

        span = {"start_s": start_s, "frame_count": frame_count, "fps": fps}
        racks, cuts = rack_focus_frames(scene_model, **span), hard_cut_frames(scene_model, **span)
    if getattr(cam, "data", None) is not None:
        camera_rig.finish_optics(cam, cuts, racks)
    camera_rig.finish_camera_motion(cam, cuts)


def render_frames(
    out_dir: Path,
    frame_count: int = 3,
    fps: int = 24,
    fast: bool = False,
    resolution: tuple[int, int] | None = None,
    profile: str | None = None,
):
    """Render preview frames to out_dir (``profile`` is a blender/profiles.py name)."""
    if not HAS_BPY:
        print("Blender (bpy) not available; skipping render.", file=sys.stderr)
        return

    scene = bpy.context.scene
    scene.render.fps = fps
    scene.render.fps_base = 1.0
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = str(out_dir / "preview")

    # Set up engine: EEVEE by default, Workbench if fast
    if fast:
        scene.render.engine = "BLENDER_WORKBENCH"
        scene.display.shading.light = "FLAT"
        scene.display.shading.color_type = "TEXTURE"
        scene.display.shading.show_shadows = False
    elif profile is not None:
        import profiles

        cfg = profiles.apply(scene, profile)
        if cfg["engine"] != "CYCLES":  # Cycles is verified inside apply()
            profiles.device_check("EEVEE")  # software/llvmpipe renders are errors
    else:
        engines = {i.identifier for i in scene.render.bl_rna.properties["engine"].enum_items}
        engine = "BLENDER_EEVEE" if "BLENDER_EEVEE" in engines else "BLENDER_EEVEE_NEXT"
        scene.render.engine = engine

    if resolution is not None:
        scene.render.resolution_x, scene.render.resolution_y = resolution
        scene.render.resolution_percentage = 100
    scene.frame_start = 1
    scene.frame_end = frame_count

    status = bpy.ops.render.render(animation=True)
    if status is not None and "FINISHED" not in status:
        raise RuntimeError(f"render did not finish ({sorted(status)})")


def resolve_bake_inputs(
    cues_path: Path | None, explicit: Path | None, expected_fps: int | None = None
):
    """Resolve, load and validate performance inputs; exit 1 on a bad artifact.

    Every parse of performance.json/cues.json goes through this guarded path so
    Blender -P never exits 0 silently after a malformed or mismatched input.
    Returns ``(path, lead_s, performance_or_None)``; absent auto-resolved
    artifacts return ``(None, 0.0, None)`` and the bake is skipped.
    """
    from ops_perform import load_performance, read_lead_s, resolve_performance_path

    try:
        perf_path = resolve_performance_path(explicit, cues_path)
        if perf_path is None:
            return None, 0.0, None
        lead_s = read_lead_s(cues_path)
        perf = load_performance(perf_path)
        if expected_fps is not None and perf.fps != expected_fps:
            raise ValueError(f"{perf_path}: fps {perf.fps} does not match scene fps {expected_fps}")
        return perf_path, lead_s, perf
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        # A bad --performance path or artifact is an input error: the process
        # must fail so automation cannot mistake a missing export for success.
        print(f"Performance input error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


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
        "--profile", choices=("preview", "show", "hero"), default=None, help="Render profile"
    )
    parser.add_argument("--hide-cast", action="store_true", help="Hide actors in the render")
    parser.add_argument(
        "--allow-placeholder-rigs", action="store_true",
        help="Allow substitute cards for synthetic fixtures without staged rigs",
    )
    parser.add_argument(
        "--start",
        type=float,
        default=0.0,
        metavar="SECONDS",
        help="Scene-time offset for frame 1 (use to reach later turns in a short preview)",
    )
    parser.add_argument(
        "--performance",
        type=Path,
        default=None,
        help="performance.json (default: next to scene audio.cues_ref; skip if absent)",
    )
    parser.add_argument(
        "--resolution",
        type=str,
        default=None,
        metavar="WxH",
        help="Override render resolution (e.g., 320x180)",
    )
    parser.add_argument("--host-light-gain", default=None, metavar="KEY,RIM")  # default 1,1
    parser.add_argument("--host-light-volume", type=float, default=1.0, metavar="F")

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
    # Import the scene validator (works without Blender). Blender -P does not
    # reliably add the script's own dir to sys.path, so add both roots.
    repo_root = Path(__file__).resolve().parent.parent
    for entry in (str(repo_root), str(Path(__file__).resolve().parent)):
        if entry not in sys.path:
            sys.path.insert(0, entry)
    from slate_stage.camera_program import camera_state_at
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

    # One camera, driven by the shared camera program: beats cut to the
    # acting cast member's setup and camera_moves interpolate between setups.
    cam = None
    if scene.setups:
        state = camera_state_at(scene, args.start)
        cam = create_camera("MainCamera", state.position, state.rotation)
        keyframe_camera(cam, scene, args.frames, scene.meta.fps, args.start)

    # Cards per actor: marks of the setup active at --start place and scale them;
    # placeholders require explicit fixture opt-in. Host lights are linked per actor.
    import staging
    from sets.registry import build_set, hide_cast, should_hide_cast

    from slate_stage.camera_program import active_setup

    setup0 = active_setup(scene, args.start)
    actor_objects = staging.build_stage_actors(
        scene, setup0, repo_root, create_placeholder_card,
        allow_placeholder_rigs=args.allow_placeholder_rigs,
    )
    key_gain, rim_gain = staging.parse_host_light_gain(args.host_light_gain)
    staging.check_host_light_volume(args.host_light_volume)
    staging.add_host_lights(scene, actor_objects, setup0, None, key_gain, rim_gain,
                            args.host_light_volume)  # fmt: skip

    # The set of that setup (None: unknown set_ref or no staged art).
    if args.fast and args.profile:
        print(f"Warning: --fast wins over --profile {args.profile}", file=sys.stderr)
        args.profile = None
    set_opts = {"frame_count": args.frames, "fps": scene.meta.fps, "start_s": args.start}
    build_set(scene, setup0, repo_root, args.profile, set_opts)

    # Resolve performance inputs and bake the layered pose + performance onto
    # the actor cards. Scenes without cues_ref/performance.json skip the bake.
    from ops_perform import scene_start_frame
    from rigs.poses import director_bake_and_export

    cues_path = None
    if scene.audio is not None and scene.audio.cues_ref is not None:
        cues_path = args.scene.parent / scene.audio.cues_ref
    perf_path, lead_s, perf = resolve_bake_inputs(
        cues_path, args.performance, expected_fps=scene.meta.fps
    )
    start_frame = scene_start_frame(args.start, scene.meta.fps, lead_s)
    baked = director_bake_and_export(
        out_dir,
        scene,
        actor_objects,
        scene.meta.fps,
        start_frame,
        args.frames,
        lead_s,
        cues_path,
        perf_path,
        perf,
        bool(perf_path),
        repo_root,
        start_s=args.start,
    )
    if baked:
        print(f"Baked pose Actions: {', '.join(baked)}")

    # Render preview frames
    resolution = None
    if args.resolution:
        w, h = args.resolution.lower().split("x")
        resolution = (int(w), int(h))
    if args.hide_cast or should_hide_cast(setup0):
        hide_cast(actor_objects, bpy.data.objects)
    render_frames(out_dir, args.frames, scene.meta.fps, args.fast, resolution, args.profile)

    if args.qa:
        from slate_stage.qa.blocking import build_bbox_overlays, build_blocking_image
        from slate_stage.qa.contact_sheet import build_contact_sheet

        build_blocking_image(scene, out_dir / "blocking.png")
        build_bbox_overlays(scene, out_dir, args.start)
        build_contact_sheet(
            scene,
            out_dir,
            out_dir / "contact_sheet.png",
            start_s=args.start,
            end_s=args.start + (args.frames - 1) / scene.meta.fps,
        )
        import probe_scene

        probe_scene.write_probe(out_dir)
        print(f"QA artifacts written to {out_dir}")

    print(f"Director complete: outputs in {out_dir}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        # Blender can otherwise exit successfully after a Python exception.
        print(f"Director failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

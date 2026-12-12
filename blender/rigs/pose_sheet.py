"""Render a labelled rig pose sheet plus per-render alpha images and limits.json.

    blender -b --factory-startup -P blender/rigs/pose_sheet.py -- \
        --rig ferrum --rig nine out/rigs

Needs staged art (``uv run python -m slate_stage.tools.rig_assets stage``) and
``SLATE_SITE_PACKAGES=$PWD/.bsite`` (see docs/QA.md). Every render is an
orthographic, transparent PNG at the approved source PNG's pixel size. The
rest render, every library pose and every SS-PERF channel at min and max are
captured; ``slate_stage.qa.rig_gates`` consumes the result.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _setup_path() -> None:
    import os

    extra = os.environ.get("SLATE_SITE_PACKAGES")
    if extra and extra not in sys.path:
        sys.path.insert(0, extra)
    for entry in (str(REPO_ROOT), str(REPO_ROOT / "blender"), str(REPO_ROOT / "blender" / "rigs")):
        if entry not in sys.path:
            sys.path.insert(0, entry)


_setup_path()

from slate_stage.perform.channels import CHANNEL_SPECS  # noqa: E402
from slate_stage.rigs.manifest import load_manifest  # noqa: E402
from slate_stage.rigs.paths import manifest_path  # noqa: E402
from slate_stage.rigs.poses import RIG_TO_ACTOR, library_for_rig  # noqa: E402

try:
    import bpy
    from mathutils import Vector

    HAS_BPY = True
except ImportError:  # pytest can exercise the pure helpers without Blender
    bpy = None  # type: ignore[assignment]
    Vector = None  # type: ignore[assignment]
    HAS_BPY = False

RIGS = {"ferrum": "adept_v3", "nine": "skull_mk3"}


def sheet_metadata(slug: str, manifest, variant, width: int, height: int) -> dict:
    """Pure metadata for limits.json; paths are repo-relative for portability."""
    return {
        "width": width,
        "height": height,
        "rig_ref": RIGS[slug],
        "source": Path(variant.png).name,
        "native_facing": manifest.native_facing,
        "approved": str(Path("cache") / "rig_art" / RIGS[slug] / Path(variant.png).name),
        "rest_alpha": f"{slug}_rest.png",
    }


def render_specs(rig_slug: str) -> list[dict]:
    """Ordered render plan: rest, every library pose, every channel min/max.

    Pure Python: no bpy, no art, so the plan is unit-testable in CI. Values are
    absolute channel targets, already inside the documented clamp table.
    """
    rig_ref = RIGS[rig_slug]
    actor = RIG_TO_ACTOR[rig_ref]
    library = library_for_rig(rig_ref, REPO_ROOT / "assets" / "poses")
    if library is None:
        raise ValueError(f"no pose library for {rig_slug}")
    specs = CHANNEL_SPECS[actor]
    rest = {name: float(spec["rest"]) for name, spec in specs.items()}
    out = [{"label": "rest", "values": dict(rest)}]
    for pose_name in library.poses:
        if pose_name == "rest":
            continue
        values = dict(rest)
        values.update(library.offsets(pose_name))
        out.append({"label": f"pose_{pose_name}", "values": values})
    for channel, spec in specs.items():
        for edge in ("min", "max"):
            values = dict(rest)
            values[channel] = float(spec[edge])
            out.append(
                {
                    "label": f"{channel}_{edge}",
                    "channel": channel,
                    "value": float(spec[edge]),
                    "values": values,
                }
            )
    return out


def _clear_scene() -> None:
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)


def _camera(width: int, height: int, height_m: float, slug: str,
            calibration: tuple[float, float, float] | None = None):
    """Orthographic camera mapping the source card 1:1 onto the render.

    In Blender an orthographic camera's ``ortho_scale`` is the vertical view
    extent when the render is portrait (both approved cards are tall). The
    full source PNG therefore fills the frame when ``ortho_scale == height_m``
    and the camera looks at the midpoint of the card's world-space Y/Z bbox.
    ``calibration`` is ``(ortho_scale, cx, cz)`` measured once at build time.
    """
    if calibration is not None:
        scale, cx, cz = calibration
    else:
        # Trial camera: frame the actual card meshes before calibration.
        xs, zs = [], []
        for obj in bpy.data.objects:
            if "slate_card" not in obj or obj.hide_render:
                continue
            for corner in obj.bound_box:
                point = obj.matrix_world @ Vector(corner)
                xs.append(point.x)
                zs.append(point.z)
        scale = height_m if zs else 1.0
        cx = (min(xs) + max(xs)) / 2 if xs else 0.0
        cz = (min(zs) + max(zs)) / 2 if zs else height_m / 2
    data = bpy.data.cameras.new("SheetCamera")
    data.type = "ORTHO"
    data.ortho_scale = scale
    camera = bpy.data.objects.new("SheetCamera", data)
    bpy.context.collection.objects.link(camera)
    camera.location = (cx, -10.0, cz)
    direction = Vector((cx, 0.0, cz)) - camera.location
    camera.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.camera = camera
    scene = bpy.context.scene
    scene.render.resolution_x, scene.render.resolution_y = width, height
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    engines = {item.identifier for item in scene.render.bl_rna.properties["engine"].enum_items}
    scene.render.engine = "BLENDER_EEVEE" if "BLENDER_EEVEE" in engines else "BLENDER_EEVEE_NEXT"
    scene.view_settings.view_transform = "Standard"
    if scene.world is None:
        scene.world = bpy.data.worlds.new("SheetWorld")
    scene.world.use_nodes = True
    bg = next((n for n in scene.world.node_tree.nodes if n.type == "BACKGROUND"), None)
    if bg is not None:
        bg.inputs[0].default_value = (1.0, 1.0, 1.0, 1.0)
        bg.inputs[1].default_value = 1.1
    light_data = bpy.data.lights.new("SheetKey", type="SUN")
    light_data.energy = 1.6
    light = bpy.data.objects.new("SheetKey", light_data)
    bpy.context.collection.objects.link(light)
    light.location = (cx, -6.0, cz + 1.0)
    aim = Vector((cx, 0.0, cz)) - light.location
    light.rotation_euler = aim.to_track_quat("-Z", "Y").to_euler()
    return camera


def _fit_posed_calibration(
    calibration: tuple[float, float, float], width: int, height: int,
) -> tuple[float, float, float]:
    """Expand ortho framing only when a posed card exceeds the rest frame."""
    scale, cx, cz = calibration
    aspect = width / height if height else 1.0
    xs, zs = [], []
    bpy.context.view_layer.update()
    for obj in bpy.data.objects:
        if "slate_card" not in obj or obj.hide_render:
            continue
        for corner in obj.bound_box:
            pt = obj.matrix_world @ Vector(corner)
            xs.append(pt.x)
            zs.append(pt.z)
    if not xs or not zs:
        return calibration
    min_x, max_x = min(xs), max(xs)
    min_z, max_z = min(zs), max(zs)
    half_h = scale * 0.5
    half_w = half_h * aspect
    if (min_x >= cx - half_w and max_x <= cx + half_w
            and min_z >= cz - half_h and max_z <= cz + half_h):
        return calibration
    pad = 1.06
    need_h = (max_z - min_z) * pad
    need_w_as_h = ((max_x - min_x) * pad) / aspect if aspect else need_h
    new_scale = max(scale, need_h, need_w_as_h)
    return (new_scale, (min_x + max_x) * 0.5, (min_z + max_z) * 0.5)


def _render(
    root, spec: dict, out_dir: Path, slug: str,
    width: int, height: int, height_m: float,
    calibration: tuple[float, float, float] | None = None,
) -> dict:
    """Bake one spec at frame 1, render it and record scale.x of every object."""
    from importlib import import_module

    bake_fn = import_module("rigs.ferrum" if slug == "ferrum" else "rigs.nine").bake
    plan = {channel: [(1, value)] for channel, value in spec["values"].items()}
    bake_fn(root, plan, 1)
    bpy.context.scene.frame_set(1)
    # Ferrum's excursions are rotations of a few degrees: one fixed camera keeps
    # every render registered with rest. Nine's hover/push channels translate
    # and scale the whole figure out of the rest frame, so only that rig may
    # widen the ortho frame for a posed render (rest always uses the 1:1 frame).
    cam_cal = calibration
    if slug == "nine" and cam_cal is not None and spec["label"] != "rest":
        cam_cal = _fit_posed_calibration(cam_cal, width, height)
    camera = _camera(width, height, height_m, slug, cam_cal)
    frame = [
        float(camera.data.ortho_scale),
        float(camera.location.x),
        float(camera.location.z),
    ]
    name = f"{slug}_{spec['label']}"
    path = out_dir / f"{name}.png"
    bpy.context.scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    scales = {
        obj.name: float(obj.scale.x)
        for obj in bpy.data.objects
        if obj.type in {"MESH", "ARMATURE", "EMPTY"} and obj.name != "SheetCamera"
    }
    record = {
        "rig": slug,
        "label": spec["label"],
        "alpha": path.name,
        "scales_x": scales,
        # (ortho_scale, cx, cz): lets rig_gates map a widened posed frame back
        # into the rest frame before comparing silhouettes.
        "frame": frame,
    }
    if "channel" in spec:
        record["channel"] = spec["channel"]
        record["value"] = spec["value"]
    return record


def run(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render rig pose sheets")
    parser.add_argument("--rig", choices=tuple(RIGS), action="append", required=True)
    parser.add_argument("out_dir", type=Path)
    if argv is None:  # Blender -P leaves its own args in sys.argv
        argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    args = parser.parse_args(list(argv))
    if not HAS_BPY:
        print("Error: bpy not available; run inside Blender", file=sys.stderr)
        return 2
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    from registry import build_actor

    art_root = REPO_ROOT / "cache" / "rig_art"
    data: dict = {"renders": [], "rigs": {}, "approved": {}}
    sheets: list[tuple[str, Path]] = []
    for slug in args.rig:
        rig_ref = RIGS[slug]
        manifest = load_manifest(manifest_path(rig_ref))
        variant_name = next(iter(manifest.variants))
        variant = manifest.variants[variant_name]
        from PIL import Image

        with Image.open(art_root / rig_ref / Path(variant.png).name) as image:
            width, height = image.size
        meta = sheet_metadata(slug, manifest, variant, width, height)
        data["approved"][slug] = meta.pop("approved")
        rest_alpha = meta.pop("rest_alpha")
        data["rigs"][slug] = meta
        rendered: list[tuple[str, Path]] = []
        plans = render_specs(slug)
        # One fixed camera per rig: the card meshes already map the approved
        # PNG 1:1, so no render-based calibration is needed (and a calibration
        # fitted to the alpha bbox would crowd the silhouette).
        _clear_scene()
        build_actor(
            slug, rig_ref, REPO_ROOT, (0.0, 0.0, 0.0), art_root=art_root,
            variant=variant_name,
        )
        bpy.context.view_layer.update()
        trial_camera = _camera(width, height, manifest.height_m, slug)
        calibration = (
            float(trial_camera.data.ortho_scale),
            float(trial_camera.location.x),
            float(trial_camera.location.z),
        )
        _clear_scene()
        print(f"camera {slug}: scale={calibration[0]:.4f} "
              f"cx={calibration[1]:.4f} cz={calibration[2]:.4f}")
        for spec in plans:
            _clear_scene()
            root = build_actor(
                slug, rig_ref, REPO_ROOT, (0.0, 0.0, 0.0), art_root=art_root,
                variant=variant_name,
            )
            if root is None:
                print(f"error: could not build {slug} rig (stage art first)", file=sys.stderr)
                return 2
            record = _render(root, spec, out_dir, slug, width, height,
                             manifest.height_m, calibration)
            data["renders"].append(record)
            rendered.append((spec["label"], out_dir / record["alpha"]))
            print(f"rendered {slug}/{spec['label']}: {record['alpha']}")
        for record in data["renders"]:
            if record["rig"] == slug and record["label"] != "rest":
                record["rest_alpha"] = rest_alpha
        from slate_stage.qa.pose_sheet import build_pose_sheet

        sheet = build_pose_sheet(
            rendered, out_dir / f"{slug}_poses.png", cols=2, cell_width=360
        )
        sheets.append((slug.capitalize(), sheet))
    from slate_stage.qa.pose_sheet import build_phone_sheet

    build_phone_sheet(sheets, out_dir / "phone_poses.png")
    (out_dir / "limits.json").write_text(
        json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"Wrote {out_dir / 'limits.json'} and {len(sheets)} pose sheets")
    return 0


if __name__ == "__main__":
    raise SystemExit(run())

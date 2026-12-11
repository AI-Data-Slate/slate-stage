"""Production-path regression for the Ferrum rig (run inside Blender).

This is the real build/bake/export check the unit tests cannot do: it builds
both variants from the staged approved art, asserts every card's world-space
vertices match the unparented rest placement, checks the staff crop and the
nostaff bone set, bakes the SS-PERF channels, and verifies the GLB carries the
facial overlay scale channels alongside the armature action.

Run on mbp (never on skavenblight/squig):

  media-run run --target mbp --dir <worktree> \
    --sync blender --sync slate_stage --sync assets --sync cache/rig_art \
    -- blender -b --factory-startup \
       --python blender/rigs/ferrum_production_check.py

The script exits non-zero on the first failed assertion.
"""

import json
import sys
from pathlib import Path

# Blender's embedded Python needs the repo roots and a site-packages shim.
W = Path.cwd()
for entry in (str(W / ".bsite"), str(W), str(W / "blender")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import bpy  # noqa: E402
from mathutils import Vector  # noqa: E402

from rigs import ferrum  # noqa: E402
from rigs.cards import card_quad  # noqa: E402
from slate_stage.rigs.ferrum_layout import plan_layout  # noqa: E402
from slate_stage.rigs.manifest import load_manifest  # noqa: E402


def main() -> None:
    art_dir = W / "cache" / "rig_art" / "adept_v3"
    manifest = load_manifest(W / "assets" / "rigs" / "adept_v3" / "manifest.yaml")

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    bpy.context.view_layer.update()

    for variant in ("staff", "nostaff"):
        root = ferrum.build("FERRUM", art_dir, manifest, variant)
        assert root is not None, variant
        arm = bpy.data.objects[root["ferrum_armature"]]
        rig = ferrum._variant_rig(art_dir, manifest, variant)
        layout = plan_layout(rig, variant)
        ferrum._plane_aspect(art_dir, manifest, variant)
        from PIL import Image

        with Image.open(art_dir / Path(manifest.variants[variant].png).name) as im:
            width_px, height_px = im.size
        height = manifest.height_m
        for card in layout.cards:
            obj = bpy.data.objects.get(f"FERRUM_{card.name}")
            assert obj is not None, card.name
            pivot = layout.pivots[card.pivot_name]
            left, right, bottom, top, _ = card_quad(
                height, pivot, card.crop, width_px, height_px
            )
            expected = [
                Vector((x, 0.0, z))
                for x, z in (
                    (left, bottom),
                    (right, bottom),
                    (right, top),
                    (left, top),
                )
            ]
            actual = [obj.matrix_world @ v.co for v in obj.data.vertices]
            for index, (want, got) in enumerate(
                zip(expected, actual, strict=False)
            ):
                assert (want - got).length < 1e-4, (
                    variant,
                    card.name,
                    index,
                    tuple(want),
                    tuple(got),
                )
            zspan = max(v.z for v in actual) - min(v.z for v in actual)
            assert zspan > 0.01, (variant, card.name, "flat", zspan)
        print("REST_UPRIGHT", variant, len(layout.cards), "cards pixel-exact")
        if variant == "staff":
            staff = layout.card("staff")
            assert staff.crop[1] < 40.0 and staff.crop[3] > 90.0, staff.crop
            print("STAFF_CROP", staff.crop)
        else:
            assert "staff" not in arm.pose.bones
        bpy.ops.object.select_all(action="SELECT")
        bpy.ops.object.delete(use_global=False)
        bpy.context.view_layer.update()

    root = ferrum.build("FERRUM", art_dir, manifest, "staff")
    plan = {
        "grille": [(10, 0.0), (12, 1.0)],
        "head_lift": [(10, 1.0)],
        "staff_lift": [(10, 0.018)],
        "monocle_iris": [(10, 0.7), (12, 0.2)],
        "monocle_lid": [(10, 0.0), (12, 1.0)],
        "head_tilt": [(10, 5.0)],
    }
    ferrum.bake(root, plan, start_frame=10)

    root_curves = ferrum._action_curves(root.animation_data.action)
    grille_curve = next(
        c for c in root_curves if c.data_path == '["ferrum_grille"]'
    )
    assert [
        (int(key.co[0]), round(key.co[1], 3))
        for key in grille_curve.keyframe_points
    ] == [(1, 0.0), (3, 1.0)]
    print("ROOT_KEY_READBACK frame1=0 frame3=1")

    grille = bpy.data.objects["FERRUM_grille"]
    for material in grille.data.materials:
        for curve in ferrum._action_curves(
            material.node_tree.animation_data.action
        ):
            assert all(
                key.interpolation == "CONSTANT" for key in curve.keyframe_points
            )
    print("MATERIAL_INTERPOLATION CONSTANT")

    for name in ("grille", "monocle_lid", "monocle_iris"):
        obj = bpy.data.objects[f"FERRUM_{name}"]
        curves = ferrum._action_curves(obj.animation_data.action)
        assert curves, name
        assert all(
            key.interpolation == "CONSTANT"
            for curve in curves
            for key in curve.keyframe_points
        ), name
        print(
            "OVERLAY_SCALE_KEYS",
            name,
            [
                (int(key.co[0]), curve.array_index, round(key.co[1], 3))
                for curve in curves
                for key in curve.keyframe_points
            ],
        )

    out = W / "out_probe"
    out.mkdir(exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(out / "scene.glb"),
        export_format="GLB",
        export_animations=True,
    )
    raw = (out / "scene.glb").read_bytes()
    data = json.loads(raw[20 : 20 + int.from_bytes(raw[12:16], "little")])
    channels = [
        (data["nodes"][ch["target"]["node"]]["name"], ch["target"]["path"])
        for anim in data["animations"]
        for ch in anim["channels"]
    ]
    for name in ("grille", "monocle_lid", "monocle_iris"):
        assert (f"FERRUM_{name}", "scale") in channels, name
    print("GLB_FACIAL_CHANNELS grille/lid/iris scale present")
    print("FERRUM_PRODUCTION_REGRESSION PASSED")


if __name__ == "__main__":
    main()

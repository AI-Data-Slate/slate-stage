"""Optics gate (runs inside Blender): the QA projection agrees with Blender's own.

blender -b --factory-startup --python-exit-code 1 -P blender/optics_check.py

For the four reliquary cameras, projects the layer and glass corners with
Blender (``world_to_camera_view``) and with ``slate_stage.qa.geometry.project``
at 1920x1080 and requires agreement within 0.5 px. Exit code 1 otherwise.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

TOLERANCE_PX = 0.5
WIDTH, HEIGHT = 1920, 1080


def _setup_paths() -> None:
    extra = os.environ.get("SLATE_SITE_PACKAGES")
    if extra and extra not in sys.path:
        sys.path.insert(0, extra)
    here = Path(__file__).resolve().parent
    for entry in (str(here.parent), str(here)):
        if entry not in sys.path:
            sys.path.insert(0, entry)


def corners() -> list[tuple[str, tuple[float, float, float]]]:
    from slate_stage.sets import reliquary_math as rm

    pts = []
    for name in rm.LAYERS:
        card = rm.layer_card(name)
        for sx in (-1, 1):
            for z in (card["top_z"], card["bottom_z"]):
                pts.append((f"{name}", (sx * card["width"] / 2, card["y"], z)))
    g = rm.glass_rect_world()
    for x in g["x"]:
        for z in g["z"]:
            pts.append(("glass", (x, g["y"], z)))
    return pts


def main() -> int:
    _setup_paths()
    import bpy
    import camera_rig
    from bpy_extras.object_utils import world_to_camera_view
    from mathutils import Vector

    from slate_stage.camera_program import CameraState
    from slate_stage.qa.geometry import camera_basis, project
    from slate_stage.sets import reliquary_math as rm

    scene = bpy.context.scene
    scene.render.resolution_x = WIDTH
    scene.render.resolution_y = HEIGHT
    scene.render.resolution_percentage = 100

    worst = 0.0
    failures = 0
    for cam_id in rm.BOXES:
        c = rm.camera_for(cam_id)
        state = CameraState(
            cam_id,
            tuple(c["position"]),
            tuple(c["rotation"]),
            None,
            c["lens_mm"],
            tuple(c["shift"]),
        )
        cam = camera_rig.create_camera(cam_id, state.position, state.rotation)
        camera_rig.apply_camera_state(cam, state)
        bpy.context.view_layer.update()
        basis = camera_basis(state.position, state.rotation)
        cam_worst = 0.0
        for label, p in corners():
            v = world_to_camera_view(scene, cam, Vector(p))
            blender_px = (v.x * WIDTH, (1.0 - v.y) * HEIGHT)
            qa_px = project(p, state.position, basis, WIDTH, HEIGHT, state.lens_mm, state.shift)
            err = max(abs(blender_px[0] - qa_px[0]), abs(blender_px[1] - qa_px[1]))
            cam_worst = max(cam_worst, err)
            if err > TOLERANCE_PX:
                failures += 1
                print(
                    f"FAIL {cam_id} {label} {tuple(round(q, 3) for q in p)}: "
                    f"blender {blender_px[0]:.2f},{blender_px[1]:.2f} "
                    f"qa {qa_px[0]:.2f},{qa_px[1]:.2f}"
                )
        worst = max(worst, cam_worst)
        print(
            f"{cam_id}: lens {state.lens_mm:.3f} shift {state.shift[0]:+.5f},"
            f"{state.shift[1]:+.5f} worst {cam_worst:.4f} px over {len(corners())} corners"
        )
    print(f"optics_check: worst {worst:.4f} px, tolerance {TOLERANCE_PX} px, {failures} failures")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

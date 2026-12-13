"""Camera creation and placement for the director (runs inside Blender).

Owns lens, lens shift, sensor fit, depth of field and the per-frame optics
keys. Placement follows the pure camera program (``slate_stage.camera_program``)
so QA projections and the renderer see the same frame.

bpy imports are isolated so pytest can import this module without Blender.
"""

from __future__ import annotations

try:
    import math

    import bpy
    from mathutils import Vector

    HAS_BPY = True
except ImportError:  # pragma: no cover - exercised only outside Blender
    HAS_BPY = False
    bpy = None  # type: ignore
    Vector = None  # type: ignore
    math = None  # type: ignore

SENSOR_MM = 36.0


def create_camera(name, position, rotation, lens_mm: float = 50.0, shift=(0.0, 0.0)):
    """Create the scene camera: 36 mm sensor, horizontal fit, lens and shift."""
    if not HAS_BPY:
        return None
    cam_data = bpy.data.cameras.new(name)
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.sensor_width = SENSOR_MM
    cam_data.lens = lens_mm
    cam_data.shift_x, cam_data.shift_y = shift
    cam_obj = bpy.data.objects.new(name, cam_data)
    bpy.context.collection.objects.link(cam_obj)
    cam_obj.location = position
    cam_obj.rotation_euler = [math.radians(deg) for deg in rotation]
    bpy.context.scene.camera = cam_obj
    return cam_obj


def apply_camera_state(cam, state):
    """Place a camera and set its optics from a CameraState.

    Zero rotation keeps the stub convention: aim at the shared look-at point so
    the upright actor cards stay in frame; any other rotation is used verbatim.
    """
    if not HAS_BPY or cam is None:
        return
    cam.location = state.position
    if all(abs(deg) < 0.001 for deg in state.rotation):
        from slate_stage.camera_program import STUB_LOOKAT

        direction = Vector(STUB_LOOKAT) - cam.location
        cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    else:
        cam.rotation_euler = [math.radians(deg) for deg in state.rotation]
    data = getattr(cam, "data", None)
    if data is None:
        return
    data.sensor_fit = "HORIZONTAL"
    data.sensor_width = SENSOR_MM
    data.lens = state.lens_mm
    data.shift_x, data.shift_y = state.shift
    data.dof.use_dof = state.fstop > 0
    if state.fstop > 0:
        data.dof.aperture_fstop = state.fstop
        data.dof.focus_distance = state.focus_m


OPTICS_PATHS = ("lens", "shift_x", "shift_y")
DOF_PATHS = ("dof.use_dof", "dof.aperture_fstop", "dof.focus_distance")


def _fcurves(data):
    action = data.animation_data.action if data.animation_data else None
    if action is None:
        return []
    if hasattr(action, "fcurves"):
        return list(action.fcurves)
    return [
        fc
        for layer in getattr(action, "layers", [])
        for strip in getattr(layer, "strips", [])
        for bag in getattr(strip, "channelbags", [])
        for fc in getattr(bag, "fcurves", [])
    ]


def key_optics(cam, frame: int):
    """Key lens, lens shift and depth of field on the camera data at ``frame``.

    Lens and shift interpolate linearly with the camera position; the DOF
    channels are CONSTANT because fstop and focus come from the active setup
    and are never interpolated.
    """
    if not HAS_BPY or cam is None or getattr(cam, "data", None) is None:
        return
    for path in OPTICS_PATHS + DOF_PATHS:
        cam.data.keyframe_insert(data_path=path, frame=frame)


def finish_optics(cam):
    """Set interpolation once after the bake (not per frame).

    Lens/shift go LINEAR, DOF channels CONSTANT. Only these data paths are
    touched, so the object's location/rotation curves are left alone even
    when Blender 5 puts both in one action.
    """
    if not HAS_BPY or cam is None or getattr(cam, "data", None) is None:
        return
    for fcurve in _fcurves(cam.data):
        mode = "CONSTANT" if fcurve.data_path in DOF_PATHS else "LINEAR"
        if fcurve.data_path not in OPTICS_PATHS + DOF_PATHS:
            continue
        for key in fcurve.keyframe_points:
            key.interpolation = mode

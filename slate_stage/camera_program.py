"""Time-based camera program shared by the Blender director and QA captions.

Pure Python: no bpy import, so pytest and the contact-sheet tooling can use it.

Conventions inherited from the original director stub:

* A setup whose rotation is all zeros is a stylised 2.5D station: pull the
  camera back along -Y (``STUB_Y``) and aim it at the world origin. The
  director applies the aiming in Blender; this module supplies the position.
* A setup with a non-zero rotation uses its declared position and rotation
  verbatim.
* beats cut to the setup of the acting cast member; camera_moves interpolate
  between two setups over their time range and take precedence at their end.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from slate_stage.schema import Scene, Setup

STUB_Y = -8.0
# World point a zero-rotation (stub) camera aims at. Shared by the Blender
# director and the QA projection (slate_stage.qa.geometry) so bbox overlays
# and bounds gates see the same frame the renderer produces.
STUB_LOOKAT: tuple[float, float, float] = (0.0, 0.0, 1.35)
Vec3 = tuple[float, float, float]


@dataclass(frozen=True)
class CameraState:
    """Render-ready camera state at a point in the timeline.

    ``setup_id`` is the caption shown on the contact sheet. During a move it
    reads ``moving NN%`` so the label never claims a station the render does
    not show. ``move_progress`` is None outside moves.
    """

    setup_id: str
    position: Vec3
    rotation: Vec3
    move_progress: float | None = None


def _is_stub_rotation(rotation: Vec3) -> bool:
    return all(abs(r) < 1e-3 for r in rotation)


def station_position(setup: Setup) -> Vec3:
    """Position the camera for one setup, applying the stub -Y pull-back."""
    x, y, z = setup.camera_pos
    if _is_stub_rotation(setup.camera_rotation):
        return (x, y + STUB_Y, z)
    return (x, y, z)


def _lerp(a: Vec3, b: Vec3, alpha: float) -> Vec3:
    return (
        a[0] + (b[0] - a[0]) * alpha,
        a[1] + (b[1] - a[1]) * alpha,
        a[2] + (b[2] - a[2]) * alpha,
    )


def _beat_setup_id(scene: Scene, t: float) -> str | None:
    beat = None
    for b in scene.beats:
        if b.t_start <= t < b.t_end:
            beat = b
            break
    if beat is None:
        # t == scene end belongs to the beat that ends there.
        for b in scene.beats:
            if abs(b.t_end - t) < 1e-9:
                beat = b
                break
    if beat is None:
        return None
    for actor in scene.cast:
        if actor.id == beat.actor_id:
            return actor.setup_id
    return None


def camera_state_at(scene: Scene, t: float) -> CameraState:
    """Camera station/position/rotation at time ``t`` in seconds.

    Camera moves win over beat cuts at their shared boundary, so the final
    frame of a move shows the target station even when a beat starts at the
    same instant.
    """
    setups = {s.id: s for s in scene.setups}
    if not setups:
        return CameraState("—", (0.0, STUB_Y, 1.6), (0.0, 0.0, 0.0))

    for move in reversed(scene.camera_moves):
        if move.t_start <= t <= move.t_end:
            start = setups.get(move.setup_id)
            end = setups.get(move.target_setup_id) if move.target_setup_id else None
            if start is None or end is None:
                continue
            alpha = min(1.0, max(0.0, (t - move.t_start) / (move.t_end - move.t_start)))
            position = _lerp(station_position(start), station_position(end), alpha)
            rotation = _lerp(start.camera_rotation, end.camera_rotation, alpha)
            label = (
                end.id
                if alpha >= 1.0
                else f"moving {alpha * 100:.0f}%"
            )
            return CameraState(label, position, rotation, alpha)

    setup_id = _beat_setup_id(scene, t)
    setup = setups.get(setup_id) if setup_id else None
    if setup is None:
        setup = scene.setups[0]
    return CameraState(setup.id, station_position(setup), setup.camera_rotation)

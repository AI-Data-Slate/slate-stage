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

from slate_stage import camera_moves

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
    not show, and it is ``—`` for a scene without setups: never look a setup
    up by it, use :func:`active_setup`. ``move_progress`` is None outside
    moves. ``lens_mm`` and ``shift`` interpolate with a move; ``fstop`` and
    ``focus_m`` come from :func:`active_setup` and never interpolate.
    """

    setup_id: str
    position: Vec3
    rotation: Vec3
    move_progress: float | None = None
    lens_mm: float = 50.0
    shift: tuple[float, float] = (0.0, 0.0)
    fstop: float = 0.0
    focus_m: float = 0.0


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
    if beat.setup_id:
        return beat.setup_id
    for actor in scene.cast:
        if actor.id == beat.actor_id:
            return actor.setup_id
    return None


def _active_move(scene: Scene, t: float, setups: dict[str, Setup]):
    """(move, start, end, alpha) of the move running at ``t``; later moves win.

    ``end`` is None only for named trajectories (orbit, rack, ...) without a
    ``target_setup_id``; a plain lerp move needs both setups.
    """
    for move in reversed(scene.camera_moves):
        if move.t_start <= t <= move.t_end:
            start = setups.get(move.setup_id)
            end = setups.get(move.target_setup_id) if move.target_setup_id else None
            needs_end = move.move_kind in (None, "lerp")
            if start is None or (end is None and needs_end):
                continue
            alpha = min(1.0, max(0.0, (t - move.t_start) / (move.t_end - move.t_start)))
            return move, start, end, alpha
    return None


def _beat_setup(scene: Scene, t: float, setups: dict[str, Setup]) -> Setup:
    setup_id = _beat_setup_id(scene, t)
    setup = setups.get(setup_id) if setup_id else None
    return setup if setup is not None else scene.setups[0]


def active_setup(scene: Scene, t: float) -> Setup | None:
    """The setup that owns non-interpolated state (depth of field, set) at ``t``.

    The start setup of a running move until its alpha reaches 1.0, the target
    setup from then on; outside a move the setup ``camera_state_at`` picks
    (the beat's setup, else ``scene.setups[0]``). None without setups.
    """
    setups = {s.id: s for s in scene.setups}
    if not setups:
        return None
    move = _active_move(scene, t, setups)
    if move is not None:
        _, start, end, alpha = move
        return end if alpha >= 1.0 and end is not None else start
    return _beat_setup(scene, t, setups)


def _lerp2(a: tuple[float, float], b: tuple[float, float], alpha: float):
    return (a[0] + (b[0] - a[0]) * alpha, a[1] + (b[1] - a[1]) * alpha)


def _anchor(setup: Setup) -> camera_moves.Anchor:
    return camera_moves.Anchor(
        station_position(setup),
        setup.camera_rotation,
        setup.camera_lens_mm,
        tuple(setup.camera_shift),
        setup.camera_fstop,
        setup.camera_focus_m,
    )


def _named_move_state(move, start, end, alpha, owner, dof) -> CameraState:
    """State for orbit/dolly_zoom/path/rack/walk moves (see camera_moves)."""
    smp = camera_moves.sample(
        move.move_kind,
        move.id,
        move.params,
        _anchor(start),
        _anchor(end) if end is not None else None,
        alpha,
        move.t_end - move.t_start,
    )
    if smp.focus_m is not None:
        dof = {**dof, "focus_m": smp.focus_m}
    label = end.id if alpha >= 1.0 and end is not None else f"moving {alpha * 100:.0f}%"
    return CameraState(label, smp.position, smp.rotation, alpha, smp.lens_mm, smp.shift, **dof)


def camera_state_at(scene: Scene, t: float) -> CameraState:
    """Camera station/position/rotation/optics at time ``t`` in seconds.

    Camera moves win over beat cuts at their shared boundary, so the final
    frame of a move shows the target station even when a beat starts at the
    same instant.
    """
    setups = {s.id: s for s in scene.setups}
    owner = active_setup(scene, t)
    if owner is None:
        return CameraState("—", (0.0, STUB_Y, 1.6), (0.0, 0.0, 0.0))

    dof = {"fstop": owner.camera_fstop, "focus_m": owner.camera_focus_m}
    move = _active_move(scene, t, setups)
    if move is not None and move[0].move_kind not in (None, "lerp"):
        return _named_move_state(*move, owner, dof)
    if move is not None:
        _, start, end, alpha = move
        position = _lerp(station_position(start), station_position(end), alpha)
        rotation = _lerp(start.camera_rotation, end.camera_rotation, alpha)
        lens = start.camera_lens_mm + (end.camera_lens_mm - start.camera_lens_mm) * alpha
        shift = _lerp2(tuple(start.camera_shift), tuple(end.camera_shift), alpha)
        label = end.id if alpha >= 1.0 else f"moving {alpha * 100:.0f}%"
        return CameraState(label, position, rotation, alpha, lens, shift, **dof)

    return CameraState(
        owner.id,
        station_position(owner),
        owner.camera_rotation,
        None,
        owner.camera_lens_mm,
        tuple(owner.camera_shift),
        **dof,
    )


def rack_focus_frames(
    scene: Scene, start_s: float = 0.0, frame_count: int = 0, fps: int = 24
) -> set[int]:
    """1-based render frames whose focus key ramps to the next key (``rack`` moves).

    A frame qualifies while a rack move owns the camera and has not yet ended,
    so the last frame of the move (and anything outside it) keeps CONSTANT
    depth of field.
    """
    setups = {s.id: s for s in scene.setups}
    frames: set[int] = set()
    for frame in range(1, frame_count + 1):
        t = start_s + (frame - 1) / fps
        active = _active_move(scene, t, setups)
        if active is None:
            continue
        move, _, _, alpha = active
        if move.move_kind == "rack" and alpha < 1.0:
            frames.add(frame)
    return frames

"""Shot-transition planning, pose-bridge schedules, and continuity checks.

Pure Python (no Blender/bpy imports) so validation, Blender rigging, and
temporal QA gates share one authoritative cut and transition timeline.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import TYPE_CHECKING

from slate_stage.camera_program import active_setup, camera_state_at
from slate_stage.rigs.poses import REST, library_for_rig

if TYPE_CHECKING:
    from slate_stage.schema import Beat, Scene

DEFAULT_POSE_EASE_FRAMES = 6
AXIS_DEADZONE_PX = 5.0


@dataclass(frozen=True)
class ShotBoundary:
    """Resolved entry transition contract for one beat."""

    frame: int
    t: float
    prev_beat_id: str | None
    beat_id: str
    prev_setup_id: str | None
    setup_id: str | None
    cut_type: str
    is_hard_cut: bool
    flush_history: bool
    pose_ease_frames: int
    allow_axis_cross: bool
    expect_lighting_shift: bool
    explicit: bool = False


def beat_setup_id(scene: Scene, beat: Beat) -> str | None:
    """Return the setup id targeted by a beat (explicit beat.setup_id or actor default)."""
    if beat.setup_id:
        return beat.setup_id
    for actor in scene.cast:
        if actor.id == beat.actor_id:
            return actor.setup_id
    return None


def inside_camera_move(scene: Scene, t: float) -> bool:
    """True when ``t`` falls strictly inside an active camera move."""
    for move in scene.camera_moves:
        if move.target_setup_id and move.t_start + 1e-9 < t < move.t_end - 1e-9:
            return True
    return False


def extract_boundaries(scene: Scene, fps: int | None = None) -> list[ShotBoundary]:
    """Build the ordered shot-boundary timeline for every beat in ``scene``."""
    rate = fps if fps is not None else scene.meta.fps
    setups = {s.id: s for s in scene.setups}
    indexed = sorted(enumerate(scene.beats), key=lambda pair: (pair[1].t_start, pair[0]))

    boundaries: list[ShotBoundary] = []
    prev_beat: Beat | None = None
    prev_setup_id: str | None = None
    last_group_start: float | None = None
    prior_group_beat: Beat | None = None
    prior_group_setup: str | None = None

    for _, beat in indexed:
        if last_group_start is None or beat.t_start > last_group_start + 1e-9:
            prior_group_beat = prev_beat
            prior_group_setup = prev_setup_id
            last_group_start = beat.t_start

        curr_setup_id = beat_setup_id(scene, beat)
        tr = beat.transition
        explicit = tr is not None
        frame = round(beat.t_start * rate) + 1

        if prior_group_beat is None:
            cut_type = tr.cut_type if tr is not None else "hold"
            is_hard_cut = False
            flush_history = (
                tr.flush_rig_history
                if (tr is not None and tr.flush_rig_history is not None)
                else False
            )
            pose_ease_frames = (
                tr.pose_ease_frames
                if (tr is not None and tr.entry_pose is not None)
                else 0
            )
            expect_lighting = bool(tr.expect_lighting_shift) if tr is not None else False
        else:
            if tr is not None:
                cut_type = tr.cut_type
                is_hard_cut = cut_type in ("hard_cut", "match_cut")
                flush_history = (
                    tr.flush_rig_history
                    if tr.flush_rig_history is not None
                    else is_hard_cut
                )
                pose_ease_frames = (
                    0
                    if (is_hard_cut and tr.entry_pose is None)
                    else tr.pose_ease_frames
                )
            elif inside_camera_move(scene, beat.t_start):
                cut_type = "camera_move"
                is_hard_cut = False
                flush_history = False
                pose_ease_frames = DEFAULT_POSE_EASE_FRAMES
            elif curr_setup_id != prior_group_setup:
                cut_type = "hard_cut"
                is_hard_cut = True
                flush_history = True
                pose_ease_frames = 0
            else:
                cut_type = "hold"
                is_hard_cut = False
                flush_history = False
                pose_ease_frames = DEFAULT_POSE_EASE_FRAMES

            prev_glass = (
                setups[prior_group_setup].glass_ref if prior_group_setup in setups else None
            )
            curr_glass = (
                setups[curr_setup_id].glass_ref if curr_setup_id in setups else None
            )
            expect_lighting = bool(
                (tr is not None and tr.expect_lighting_shift) or (prev_glass != curr_glass)
            )

        boundaries.append(
            ShotBoundary(
                frame=frame,
                t=beat.t_start,
                prev_beat_id=prior_group_beat.id if prior_group_beat is not None else None,
                beat_id=beat.id,
                prev_setup_id=prior_group_setup,
                setup_id=curr_setup_id,
                cut_type=cut_type,
                is_hard_cut=is_hard_cut,
                flush_history=flush_history,
                pose_ease_frames=pose_ease_frames,
                allow_axis_cross=bool(tr.allow_axis_cross) if tr is not None else False,
                expect_lighting_shift=expect_lighting,
                explicit=explicit,
            )
        )
        prev_beat = beat
        prev_setup_id = curr_setup_id

    return boundaries


def hard_cut_frames(
    scene: Scene,
    start_s: float = 0.0,
    frame_count: int | None = None,
    fps: int | None = None,
) -> set[int]:
    """Return outgoing local 1-based frames right before a camera hard cut.

    Setting ``CONSTANT`` interpolation on each returned frame in Blender holds
    the outgoing camera pose/optics until the cut frame, preventing linear smear
    across hard cuts during sub-frame sampling or glTF playback.
    """
    if not getattr(scene, "setups", None):
        return set()
    rate = fps if fps is not None else scene.meta.fps
    if frame_count is None:
        ends = [b.t_end for b in scene.beats] + [m.t_end for m in scene.camera_moves]
        end_s = max(ends, default=start_s)
        frame_count = max(1, round((end_s - start_s) * rate) + 1)

    def _move_target_at(t: float) -> str | None:
        for move in reversed(scene.camera_moves):
            if move.target_setup_id and move.t_start <= t <= move.t_end:
                return move.target_setup_id
        return None

    cuts: set[int] = set()
    prev_owner = active_setup(scene, start_s)
    prev_state = camera_state_at(scene, start_s)
    prev_move_target = _move_target_at(start_s)
    for frame in range(2, frame_count + 1):
        t = start_s + (frame - 1) / rate
        state = camera_state_at(scene, t)
        owner = active_setup(scene, t)
        move_target = _move_target_at(t)
        arriving_from_move = (
            prev_state.move_progress is not None
            and prev_state.move_progress < 1.0 - 1e-9
            and owner is not None
            and owner.id == prev_move_target
        )
        discontinuous = (
            (state.move_progress is None or state.move_progress <= 1e-9)
            and not arriving_from_move
        )
        if (
            discontinuous
            and prev_owner is not None
            and owner is not None
            and owner.id != prev_owner.id
        ):
            cuts.add(frame - 1)
        prev_owner = owner
        prev_state = state
        prev_move_target = move_target
    return cuts


def smoothstep(x: float) -> float:
    """Cubic smoothstep clamped to [0, 1]."""
    clamped = max(0.0, min(1.0, x))
    return clamped * clamped * (3.0 - 2.0 * clamped)


def _resolved_pose_at(
    scene: Scene, actor_id: str, t_s: float, assets: Path | None = None
) -> str:
    actor = next((a for a in scene.cast if a.id == actor_id), None)
    if actor is None:
        return REST
    library = library_for_rig(actor.rig_ref, assets)
    if library is None:
        return REST
    beat = next(
        (
            b
            for b in scene.beats
            if b.actor_id == actor_id and b.t_start - 1e-9 <= t_s < b.t_end - 1e-9
        ),
        None,
    )
    if beat is None:
        return REST
    return library.resolve(beat.actions.pose, beat.actions.emotion)


def pose_blend_schedule(
    scene: Scene,
    actor_id: str,
    start_frame: int,
    frame_count: int,
    fps: int,
    lead_s: float = 0.0,
    assets: Path | None = None,
) -> dict[int, tuple[str, str, float]]:
    """Map each frame in ``[start_frame, start_frame + frame_count)`` to ``(from, to, alpha)``.

    Intra-shot beat transitions ease non-speech pose offsets smoothly over
    ``pose_ease_frames``; hard cuts snap immediately (``alpha=1.0``) unless an
    explicit ``transition.entry_pose`` is provided.
    """
    actor = next((a for a in scene.cast if a.id == actor_id), None)
    if actor is None:
        return {
            f: (REST, REST, 1.0) for f in range(start_frame, start_frame + frame_count)
        }
    library = library_for_rig(actor.rig_ref, assets)
    if library is None:
        return {
            f: (REST, REST, 1.0) for f in range(start_frame, start_frame + frame_count)
        }

    boundaries_by_id = {b.beat_id: b for b in extract_boundaries(scene, fps)}
    actor_beats = sorted(
        (b for b in scene.beats if b.actor_id == actor_id),
        key=lambda b: b.t_start,
    )

    schedule: dict[int, tuple[str, str, float]] = {}
    for frame in range(start_frame, start_frame + frame_count):
        t_s = frame / fps - lead_s
        beat = next(
            (b for b in actor_beats if b.t_start - 1e-9 <= t_s < b.t_end - 1e-9),
            None,
        )
        if beat is None:
            schedule[frame] = (REST, REST, 1.0)
            continue

        to_pose = library.resolve(beat.actions.pose, beat.actions.emotion)
        boundary = boundaries_by_id.get(beat.id)
        ease_frames = boundary.pose_ease_frames if boundary is not None else 0
        beat_start_frame = round((beat.t_start + lead_s) * fps)
        offset = frame - beat_start_frame

        if ease_frames <= 0 or offset >= ease_frames or offset < 0:
            schedule[frame] = (to_pose, to_pose, 1.0)
            continue

        if beat.transition is not None and beat.transition.entry_pose:
            from_pose = library.resolve(beat.transition.entry_pose, None)
        else:
            prev_t = (beat_start_frame - 1) / fps - lead_s
            from_pose = _resolved_pose_at(scene, actor_id, prev_t, assets)

        if from_pose == to_pose:
            schedule[frame] = (to_pose, to_pose, 1.0)
        else:
            alpha = smoothstep(offset / ease_frames)
            schedule[frame] = (from_pose, to_pose, alpha)

    return schedule


def history_flush_frames(scene: Scene, fps: int, lead_s: float = 0.0) -> set[int]:
    """Scene-timeline frames where local rig easing history must be flushed."""
    return {
        round((b.t + lead_s) * fps)
        for b in extract_boundaries(scene, fps)
        if b.flush_history
    }


def trim_history_at_cuts(
    history_plan: dict[tuple[str, str], list[tuple[int, float]]],
    flush_frames: set[int],
    start_frame: int,
) -> dict[tuple[str, str], list[tuple[int, float]]]:
    """Drop pre-cut history frames so rig easing never bleeds across a hard cut."""
    latest_cut = max((c for c in flush_frames if c <= start_frame), default=None)
    if latest_cut is None:
        return {k: list(v) for k, v in history_plan.items()}
    return {
        key: [(frame, val) for frame, val in keys if frame >= latest_cut]
        for key, keys in history_plan.items()
    }


def check_screen_axis(scene: Scene, *, only_explicit: bool = False) -> list[str]:
    """Check 180-degree screen-space L/R continuity of visible actor pairs across cuts.

    When ``only_explicit`` is True, only beats that explicitly declare a
    ``transition`` block are checked (preserving backwards compatibility with
    legacy imported scenes that cross the axis intentionally without metadata).
    """
    from slate_stage.qa.geometry import actor_boxes

    errors: list[str] = []
    w, h = scene.meta.resolution
    eps = 1.0 / (scene.meta.fps * 4.0)

    def visible_centers(t: float) -> dict[str, float]:
        out: dict[str, float] = {}
        for box in actor_boxes(scene, w, h, t):
            if box.x1 > 0 and box.x0 < w and box.y1 > 0 and box.y0 < h:
                out[box.label] = 0.5 * (box.x0 + box.x1)
        return out

    for boundary in extract_boundaries(scene):
        if not boundary.is_hard_cut or boundary.allow_axis_cross:
            continue
        if only_explicit and not boundary.explicit:
            continue
        if boundary.prev_setup_id == boundary.setup_id:
            continue

        t_before = max(0.0, boundary.t - eps)
        t_after = boundary.t + eps
        before = visible_centers(t_before)
        after = visible_centers(t_after)
        shared = sorted(set(before) & set(after))
        for a, b in combinations(shared, 2):
            dx_before = before[a] - before[b]
            dx_after = after[a] - after[b]
            if abs(dx_before) < AXIS_DEADZONE_PX or abs(dx_after) < AXIS_DEADZONE_PX:
                continue
            if (dx_before < 0) != (dx_after < 0):
                errors.append(
                    f"Beat '{boundary.beat_id}' ({boundary.prev_setup_id} -> {boundary.setup_id}) "
                    f"flips screen-space L/R order for ({a}, {b}); "
                    f"set transition.allow_axis_cross=true if intentional"
                )
    return errors

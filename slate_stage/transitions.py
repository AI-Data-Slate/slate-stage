"""Shot-transition planning, pose-bridge schedules, and continuity checks.

Pure Python (no Blender/bpy imports) so validation, Blender rigging, and
temporal QA gates share one authoritative cut and transition timeline.

The timeline is derived from the *resolved camera* (``camera_program``), not
from beat targets: a cut exists exactly where the rendered camera pose jumps.
Every consumer maps a boundary time to the first rendered sample at or after it
(:func:`first_sample_index`), never to the nearest frame.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import TYPE_CHECKING

from slate_stage import camera_moves
from slate_stage.camera_program import active_setup, camera_state_at
from slate_stage.rigs.poses import REST, library_for_rig

if TYPE_CHECKING:
    from slate_stage.schema import Beat, Scene

DEFAULT_POSE_EASE_FRAMES = 6
AXIS_DEADZONE_PX = 5.0
# Tolerance (in frames) when mapping a time to a sample index, so float noise
# such as 1.0000000000002s * 24 never bumps a boundary a frame late.
_SAMPLE_TOL = 1e-6
# Probe offset for one-sided limits. Tiny on purpose: the continuous change of a
# move across the probe is removed by slope compensation (see ``_jump``).
_CUT_EPS_S = 1e-9
_POSE_TOL = 1e-5
_TIME_MATCH_S = 1e-7

PoseMix = tuple[tuple[str, float], ...]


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
    declared_cut_type: str | None = None


@dataclass(frozen=True)
class CameraCut:
    """A discontinuity of the rendered camera at boundary time ``t``."""

    t: float
    prev_setup_id: str | None
    setup_id: str | None


def first_sample_index(t: float, rate: float, start_s: float = 0.0) -> int:
    """0-based index of the first sample ``start_s + n / rate`` at or after ``t``."""
    return math.ceil((t - start_s) * rate - _SAMPLE_TOL)


def entry_pose_of(tr) -> str | None:
    """Normalized explicit entry pose (stripped, lowercase), or None when blank."""
    if tr is None or tr.entry_pose is None:
        return None
    name = tr.entry_pose.strip().lower()
    return name or None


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


def _vec(state) -> tuple[float, ...]:
    # A stub (all-zero) rotation is rendered aimed at the stub look-at point, so
    # compare the rotation that is actually on screen, not the raw Euler triple.
    rotation = camera_moves.explicit_rotation(state.position, state.rotation)
    return (*state.position, *rotation, *state.shift, state.lens_mm)


def _same_pose(a, b) -> bool:
    return all(abs(x - y) <= _POSE_TOL for x, y in zip(_vec(a), _vec(b), strict=True))


def _setup_id_at(scene: Scene, t: float) -> str | None:
    owner = active_setup(scene, t)
    return owner.id if owner is not None else None


def _move_ends_at(scene: Scene, t: float) -> bool:
    return any(m.target_setup_id and abs(m.t_end - t) < 1e-9 for m in scene.camera_moves)


def _outgoing_t(scene: Scene, t: float) -> float:
    """Time whose camera is the *outgoing* side of a boundary at ``t``.

    A move owns its inclusive end, so the target station is still on screen at
    exactly ``t_end``; anywhere else the left limit is just before ``t``.
    """
    return t if _move_ends_at(scene, t) else t - _CUT_EPS_S


def _jump(scene: Scene, t: float) -> float:
    """Largest slope-compensated pose discontinuity of the camera at ``t``.

    Interpolation across the probe offset is predicted from each side's slope
    and removed, so only a true jump (not a fast continuous move) is left.
    """
    e = _CUT_EPS_S
    t_out = _outgoing_t(scene, t)
    out_now = _vec(camera_state_at(scene, t_out))
    out_prev = _vec(camera_state_at(scene, t_out - e))
    in_now = _vec(camera_state_at(scene, t + e))
    in_next = _vec(camera_state_at(scene, t + 2 * e))
    span = (t + e) - t_out
    worst = 0.0
    for b, bp, a, an in zip(out_now, out_prev, in_now, in_next, strict=True):
        slope = 0.5 * ((b - bp) / e + (an - a) / e)
        worst = max(worst, abs(a - b - slope * span))
    return worst


def camera_cuts(scene: Scene) -> list[CameraCut]:
    """Every time the resolved camera jumps (limit from the left != limit from the right).

    Candidates are all beat/move edges. A cut is a slope-compensated pose jump
    or a change of owning setup (cast marks / set / glass) that is not a move's
    own smooth arrival; the outgoing owner at a move's inclusive end is the
    move's target. Off-grid move starts/ends, gaps and overlapping beats are
    judged by the same program the renderer keyframes.
    """
    if not getattr(scene, "setups", None):
        return []
    ends = [b.t_end for b in scene.beats] + [m.t_end for m in scene.camera_moves]
    scene_end = max(ends, default=0.0)
    times: list[float] = []
    for t in sorted(
        {b.t_start for b in scene.beats}
        | {b.t_end for b in scene.beats}
        | {m.t_start for m in scene.camera_moves}
        | {m.t_end for m in scene.camera_moves}
    ):
        if t <= 1e-9 or t >= scene_end - 1e-9:
            continue
        if times and abs(t - times[-1]) < 1e-9:
            continue
        times.append(t)
    cuts: list[CameraCut] = []
    for t in times:
        prev_id = _setup_id_at(scene, _outgoing_t(scene, t))
        next_id = _setup_id_at(scene, t + _CUT_EPS_S)
        if prev_id == next_id and _jump(scene, t) <= _POSE_TOL:
            continue
        cuts.append(CameraCut(t=t, prev_setup_id=prev_id, setup_id=next_id))
    return cuts


def cut_sample_index(scene: Scene, cut: CameraCut, rate: float, start_s: float = 0.0) -> int:
    """0-based index of the first rendered sample that shows the post-cut camera.

    Samples sit at ``start_s + n / rate``. A sample landing exactly on ``cut.t``
    shows the incoming camera only when the resolved owner there already is the
    incoming one (a beat boundary); a move's inclusive end still shows the
    outgoing target, so that sample is skipped. Identical-transform setup
    changes are therefore not delayed a frame.
    """
    n = first_sample_index(cut.t, rate, start_s)
    t_n = start_s + n / rate
    if abs(t_n - cut.t) <= _TIME_MATCH_S:
        state = camera_state_at(scene, cut.t)
        owner = _setup_id_at(scene, cut.t)
        outgoing = camera_state_at(scene, _outgoing_t(scene, cut.t))
        incoming = owner == cut.setup_id and (
            cut.setup_id != cut.prev_setup_id or not _same_pose(state, outgoing)
        )
        if not incoming:
            n += 1
    return n


def cut_local_frame(scene: Scene, cut: CameraCut, rate: float, start_s: float = 0.0) -> int:
    """1-based render frame (``t = start_s + (f - 1) / rate``) that first shows the cut."""
    return cut_sample_index(scene, cut, rate, start_s) + 1


def _cut_at(cuts: list[CameraCut], t: float) -> CameraCut | None:
    return next((c for c in cuts if abs(c.t - t) < 1e-7), None)


@dataclass(frozen=True)
class CutEvent:
    """One physical camera cut with the 1-based render frame that first shows it."""

    cut: CameraCut
    frame: int
    entering: tuple[ShotBoundary, ...]

    @property
    def t(self) -> float:
        return self.cut.t

    @property
    def label(self) -> str:
        """Entering beat ids, or ``camera`` when no beat starts at the cut."""
        return "+".join(b.beat_id for b in self.entering) or "camera"


def cut_events(scene: Scene, rate: float, start_s: float = 0.0) -> list[CutEvent]:
    """Resolved camera cuts as events (QA and sheets share this, not beat entries).

    Simultaneous beats entering one cut collapse into a single event; cuts that
    no beat starts on (off-grid move edges, gaps) are still events.
    """
    bounds = extract_boundaries(scene)
    events: list[CutEvent] = []
    for cut in camera_cuts(scene):
        entering = tuple(b for b in bounds if abs(b.t - cut.t) < 1e-7)
        events.append(
            CutEvent(cut=cut, frame=cut_local_frame(scene, cut, rate, start_s), entering=entering)
        )
    return events


def boundary_local_frame(
    scene: Scene, boundary: ShotBoundary, rate: float, start_s: float = 0.0
) -> int:
    """1-based render frame of a window starting at ``start_s`` that first shows ``boundary``."""
    cut = _cut_at(camera_cuts(scene), boundary.t)
    if cut is not None:
        return cut_local_frame(scene, cut, rate, start_s)
    return first_sample_index(boundary.t, rate, start_s) + 1


def extract_boundaries(scene: Scene, fps: int | None = None) -> list[ShotBoundary]:
    """Build the ordered shot-boundary timeline for every beat in ``scene``."""
    rate = fps if fps is not None else scene.meta.fps
    setups = {s.id: s for s in scene.setups}
    cuts = camera_cuts(scene)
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
        entry = entry_pose_of(tr)
        # The first beat after a leading gap still enters on a camera cut.
        cut = _cut_at(cuts, beat.t_start)
        frame = first_sample_index(beat.t_start, rate) + 1
        from_setup, to_setup = prior_group_setup, curr_setup_id

        if prior_group_beat is None and cut is None:
            cut_type = tr.cut_type if tr is not None else "hold"
            is_hard_cut = False
            flush_history = (
                tr.flush_rig_history
                if (tr is not None and tr.flush_rig_history is not None)
                else False
            )
            pose_ease_frames = tr.pose_ease_frames if entry is not None else 0
            expect_lighting = bool(tr.expect_lighting_shift) if tr is not None else False
        else:
            is_hard_cut = cut is not None
            if cut is not None:
                from_setup, to_setup = cut.prev_setup_id, cut.setup_id
                frame = cut_local_frame(scene, cut, rate)
                cut_type = (
                    tr.cut_type
                    if tr is not None and tr.cut_type in ("hard_cut", "match_cut")
                    else "hard_cut"
                )
            elif inside_camera_move(scene, beat.t_start):
                cut_type = "camera_move"
            else:
                cut_type = "hold"
            flush_history = (
                tr.flush_rig_history
                if (tr is not None and tr.flush_rig_history is not None)
                else is_hard_cut
            )
            if is_hard_cut and entry is None:
                pose_ease_frames = 0
            else:
                pose_ease_frames = (
                    tr.pose_ease_frames if tr is not None else DEFAULT_POSE_EASE_FRAMES
                )

            prev_glass = setups[from_setup].glass_ref if from_setup in setups else None
            curr_glass = setups[to_setup].glass_ref if to_setup in setups else None
            expect_lighting = bool(
                (tr is not None and tr.expect_lighting_shift) or (prev_glass != curr_glass)
            )

        boundaries.append(
            ShotBoundary(
                frame=frame,
                t=beat.t_start,
                prev_beat_id=prior_group_beat.id if prior_group_beat is not None else None,
                beat_id=beat.id,
                prev_setup_id=from_setup,
                setup_id=to_setup,
                cut_type=cut_type,
                is_hard_cut=is_hard_cut,
                flush_history=flush_history,
                pose_ease_frames=pose_ease_frames,
                allow_axis_cross=bool(tr.allow_axis_cross) if tr is not None else False,
                expect_lighting_shift=expect_lighting,
                explicit=explicit,
                declared_cut_type=tr.cut_type if tr is not None else None,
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
    across hard cuts during sub-frame sampling in Blender. ``scene.glb`` does not
    export the camera, so this guarantee does not extend to glTF playback.
    """
    if not getattr(scene, "setups", None):
        return set()
    rate = fps if fps is not None else scene.meta.fps
    if frame_count is None:
        ends = [b.t_end for b in scene.beats] + [m.t_end for m in scene.camera_moves]
        end_s = max(ends, default=start_s)
        frame_count = max(1, round((end_s - start_s) * rate) + 1)
    cuts: set[int] = set()
    for cut in camera_cuts(scene):
        incoming = cut_local_frame(scene, cut, rate, start_s)
        if 2 <= incoming <= frame_count:
            cuts.add(incoming - 1)
    return cuts


def smoothstep(x: float) -> float:
    """Cubic smoothstep clamped to [0, 1]."""
    clamped = max(0.0, min(1.0, x))
    return clamped * clamped * (3.0 - 2.0 * clamped)


def _blend_mix(start: PoseMix, target: str, alpha: float) -> PoseMix:
    weights: dict[str, float] = {}
    for name, w in start:
        weights[name] = weights.get(name, 0.0) + w * (1.0 - alpha)
    weights[target] = weights.get(target, 0.0) + alpha
    # Target last, so callers can read (from..., target, alpha).
    target_w = weights.pop(target)
    mix = [(n, w) for n, w in weights.items() if w > 1e-12]
    mix.append((target, target_w))
    return tuple(mix)


def pose_mix_schedule(
    scene: Scene,
    actor_id: str,
    last_frame: int,
    fps: int,
    lead_s: float = 0.0,
    assets: Path | None = None,
    origin_s: float | None = None,
) -> dict[int, PoseMix]:
    """Effective pose weights ``((pose, w), ..., (target, w))`` for frames ``0..last_frame``.

    The simulation always runs from frame 0, so a cropped preview window sees
    the same effective offsets as a full render. A new beat blends *from the
    current effective mix* (an interrupted blend continues rather than jumping
    to the previous target); camera cuts snap; an actor with no active beat
    eases back to rest unless a cut lands on that frame.

    Performance frame ``f`` shows scene time ``origin_s + f / fps``. ``origin_s``
    defaults to ``-lead_s``; render windows pass the actual sampling origin
    (``start_s - start_frame / fps``) so poses, flushes and the camera agree
    for fractional ``--start`` and off-grid audio lead. A beat is active from
    the frame its entering camera cut (or boundary) first shows.
    """
    origin = -lead_s if origin_s is None else origin_s
    actor = next((a for a in scene.cast if a.id == actor_id), None)
    library = library_for_rig(actor.rig_ref, assets) if actor is not None else None
    if library is None:
        return {f: ((REST, 1.0),) for f in range(0, last_frame + 1)}

    boundaries = {b.beat_id: b for b in extract_boundaries(scene, fps)}
    actor_beats = sorted(
        (b for b in scene.beats if b.actor_id == actor_id), key=lambda b: b.t_start
    )
    cuts = camera_cuts(scene)
    cut_frames = {cut_sample_index(scene, c, fps, origin) for c in cuts}

    def edge_frame(t: float) -> int:
        cut = _cut_at(cuts, t)
        if cut is not None:
            return cut_sample_index(scene, cut, fps, origin)
        return first_sample_index(t, fps, origin)

    spans = [(edge_frame(b.t_start), edge_frame(b.t_end), b) for b in actor_beats]

    out: dict[int, PoseMix] = {}
    current: PoseMix = ((REST, 1.0),)
    blend: tuple[PoseMix, str, int, int] | None = None  # start mix, target, frame, ease
    unset = "\0unset"
    prev_key: str | None = unset
    for frame in range(0, last_frame + 1):
        beat = next((b for lo, hi, b in spans if lo <= frame < hi), None)
        key = beat.id if beat is not None else None
        target = (
            library.resolve(beat.actions.pose, beat.actions.emotion) if beat is not None else REST
        )
        if key != prev_key:
            if beat is not None:
                boundary = boundaries.get(beat.id)
                ease = boundary.pose_ease_frames if boundary is not None else 0
                entry = entry_pose_of(beat.transition)
                if entry is not None:
                    blend = (((library.resolve(entry, None), 1.0),), target, frame, ease)
                elif ease <= 0 or frame in cut_frames:
                    blend = None
                    current = ((target, 1.0),)
                else:
                    blend = (current, target, frame, ease)
            elif prev_key == unset or frame in cut_frames:
                blend = None
                current = ((REST, 1.0),)
            else:
                blend = (current, REST, frame, DEFAULT_POSE_EASE_FRAMES)
            prev_key = key
        elif blend is not None and frame in cut_frames and frame != blend[2]:
            blend = None
            current = ((target, 1.0),)

        if blend is not None:
            start_mix, blend_target, begin, ease = blend
            offset = frame - begin
            if ease > 0 and 0 <= offset < ease:
                current = _blend_mix(start_mix, blend_target, smoothstep(offset / ease))
            else:
                blend = None
                current = ((blend_target, 1.0),)
        out[frame] = current
    return out


def pose_blend_schedule(
    scene: Scene,
    actor_id: str,
    start_frame: int,
    frame_count: int,
    fps: int,
    lead_s: float = 0.0,
    assets: Path | None = None,
    origin_s: float | None = None,
) -> dict[int, tuple[str, str, float]]:
    """Map each frame in ``[start_frame, start_frame + frame_count)`` to ``(from, to, alpha)``.

    Compatibility view over :func:`pose_mix_schedule`: ``to`` is the active
    target and ``alpha`` its weight; ``from`` is the dominant remaining pose.
    Intra-shot beat transitions ease non-speech pose offsets smoothly over
    ``pose_ease_frames``; hard cuts snap immediately (``alpha=1.0``) unless an
    explicit ``transition.entry_pose`` is provided.
    """
    last = start_frame + frame_count - 1
    mixes = pose_mix_schedule(scene, actor_id, max(last, 0), fps, lead_s, assets, origin_s)
    schedule: dict[int, tuple[str, str, float]] = {}
    for frame in range(start_frame, start_frame + frame_count):
        mix = mixes.get(frame, ((REST, 1.0),))
        target, weight = mix[-1]
        if len(mix) == 1:
            schedule[frame] = (target, target, 1.0)
            continue
        source = max(mix[:-1], key=lambda item: item[1])[0]
        schedule[frame] = (source, target, weight)
    return schedule


def history_flush_frames(
    scene: Scene, fps: int, lead_s: float = 0.0, origin_s: float | None = None
) -> set[int]:
    """Scene-timeline frames where local rig easing history must be flushed.

    Every camera cut flushes (unless a beat entering at that cut sets
    ``flush_rig_history=false``); an explicit ``flush_rig_history=true`` on a
    beat also flushes at that beat's first sample.
    """
    origin = -lead_s if origin_s is None else origin_s
    cuts = camera_cuts(scene)
    boundaries = extract_boundaries(scene, fps)
    frames: set[int] = set()
    for cut in cuts:
        entering = [b for b in boundaries if abs(b.t - cut.t) < 1e-7]
        if any(b.explicit and not b.flush_history for b in entering):
            continue
        frames.add(cut_sample_index(scene, cut, fps, origin))
    for b in boundaries:
        if b.flush_history and _cut_at(cuts, b.t) is None:
            frames.add(first_sample_index(b.t, fps, origin))
    return frames


def trim_history_at_cuts(
    history_plan: dict[tuple[str, str], list[tuple[int, float]]],
    flush_frames: set[int],
    start_frame: int,
) -> dict[tuple[str, str], list[tuple[int, float]]]:
    """Drop pre-cut history frames so rig easing never bleeds across a hard cut.

    Cuts *inside* the window are handled by the rig itself through the
    ``FLUSH_KEY`` plan entry (see ``blender/rigs/poses.py``).
    """
    latest_cut = max((c for c in flush_frames if c <= start_frame), default=None)
    if latest_cut is None:
        return {k: list(v) for k, v in history_plan.items()}
    return {
        key: [(frame, val) for frame, val in keys if frame >= latest_cut]
        for key, keys in history_plan.items()
    }


def check_screen_axis(scene: Scene, *, only_explicit: bool = False) -> list[str]:
    """Check 180-degree screen-space L/R continuity of visible actor pairs across cuts.

    Cuts are the rendered camera's discontinuities, so declared ``hold`` /
    ``camera_move`` labels cannot hide a setup jump. When ``only_explicit`` is
    True, only cuts that coincide with a beat declaring a ``transition`` block
    are checked (preserving backwards compatibility with legacy imported
    scenes that cross the axis intentionally without metadata).
    """
    from slate_stage.qa.geometry import actor_boxes

    errors: list[str] = []
    w, h = scene.meta.resolution
    boundaries = extract_boundaries(scene)

    def visible_centers(t: float) -> dict[str, float]:
        out: dict[str, float] = {}
        for box in actor_boxes(scene, w, h, t):
            if box.x1 > 0 and box.x0 < w and box.y1 > 0 and box.y0 < h:
                out[box.label] = 0.5 * (box.x0 + box.x1)
        return out

    for cut in camera_cuts(scene):
        entering = [b for b in boundaries if abs(b.t - cut.t) < 1e-7]
        if any(b.allow_axis_cross for b in entering):
            continue
        if only_explicit and not any(b.explicit for b in entering):
            continue
        if cut.prev_setup_id == cut.setup_id:
            continue

        before = visible_centers(max(0.0, _outgoing_t(scene, cut.t)))
        after = visible_centers(cut.t + _CUT_EPS_S)
        label = f"Beat '{entering[0].beat_id}'" if entering else f"Camera cut at t={cut.t:.3f}s"
        shared = sorted(set(before) & set(after))
        for a, b in combinations(shared, 2):
            dx_before = before[a] - before[b]
            dx_after = after[a] - after[b]
            if abs(dx_before) < AXIS_DEADZONE_PX or abs(dx_after) < AXIS_DEADZONE_PX:
                continue
            if (dx_before < 0) != (dx_after < 0):
                errors.append(
                    f"{label} ({cut.prev_setup_id} -> {cut.setup_id}) "
                    f"flips screen-space L/R order for ({a}, {b}); "
                    f"set transition.allow_axis_cross=true if intentional"
                )
    return errors

"""Scene validator CLI: semantic checks beyond schema validation.

Usage: python -m slate_stage.validate scenes/sample.yaml
Exit 0 if valid, 1 with readable errors otherwise.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import yaml
from pydantic import ValidationError

from .schema import Scene


def load_scene(path: Path) -> tuple[Scene | None, list[str]]:
    """Load a scene from YAML. Returns (scene, errors)."""
    errors: list[str] = []
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None, [f"Scene file not found: {path}"]
    except yaml.YAMLError as exc:
        return None, [f"Invalid YAML in {path}: {exc}"]

    if not isinstance(raw, dict):
        return None, [f"Scene root must be a mapping, got {type(raw).__name__}"]

    try:
        scene = Scene.model_validate(raw)
    except ValidationError as exc:
        for err in exc.errors():
            loc = ".".join(str(part) for part in err["loc"])
            errors.append(f"{loc}: {err['msg']}")
        return None, errors
    return scene, errors


def validate_semantics(
    scene: Scene, scene_path: Path, *, strict_continuity: bool = False
) -> list[str]:
    """Run semantic checks on a parsed scene. Returns error messages."""
    errors: list[str] = []

    actor_ids = {c.id for c in scene.cast}
    setup_ids = {s.id for s in scene.setups}

    # Unique beat ids and minimum cut duration (prevent 1-frame flash slivers)
    seen_beats: set[str] = set()
    min_beat_s = 2.0 / scene.meta.fps
    for beat in scene.beats:
        if beat.id in seen_beats:
            errors.append(f"Duplicate beat id '{beat.id}'")
        seen_beats.add(beat.id)
        if (beat.t_end - beat.t_start) < min_beat_s - 1e-9:
            errors.append(
                f"Beat '{beat.id}' duration {beat.t_end - beat.t_start:.4f}s is shorter "
                f"than 2 frames ({min_beat_s:.4f}s at {scene.meta.fps} fps)"
            )

    # Unknown actor in beats
    for beat in scene.beats:
        if beat.actor_id not in actor_ids:
            errors.append(f"Beat '{beat.id}' references unknown actor '{beat.actor_id}'")

    for beat in scene.beats:
        if beat.setup_id is not None and beat.setup_id not in setup_ids:
            errors.append(f"Beat '{beat.id}' references unknown setup '{beat.setup_id}'")
    for setup in scene.setups:
        for mark_actor in setup.cast_marks:
            if mark_actor not in actor_ids:
                errors.append(
                    f"Setup '{setup.id}' cast_marks references unknown actor '{mark_actor}'"
                )

    # Unknown setup in cast and camera moves
    for actor in scene.cast:
        if actor.setup_id not in setup_ids:
            errors.append(f"Actor '{actor.id}' references unknown setup '{actor.setup_id}'")
    for move in scene.camera_moves:
        if move.setup_id not in setup_ids:
            errors.append(f"Camera move '{move.id}' references unknown setup '{move.setup_id}'")
        if move.target_setup_id and move.target_setup_id not in setup_ids:
            errors.append(
                f"Camera move '{move.id}' references unknown target setup '{move.target_setup_id}'"
            )

    move_errors = _camera_move_errors(scene)

    # Overlapping beats for the same actor
    by_actor: dict[str, list] = {}
    for beat in scene.beats:
        by_actor.setdefault(beat.actor_id, []).append(beat)
    for actor_id, beats in by_actor.items():
        ordered = sorted(beats, key=lambda b: b.t_start)
        for prev, curr in zip(ordered, ordered[1:], strict=False):
            if curr.t_start < prev.t_end:
                errors.append(
                    f"Overlapping beats for actor '{actor_id}': "
                    f"'{prev.id}' ends at {prev.t_end}s but '{curr.id}' starts at {curr.t_start}s"
                )

    # Beats past audio end (from cues.json if present and readable)
    audio_end = _read_audio_end(scene, scene_path)
    if audio_end is not None:
        for beat in scene.beats:
            if beat.t_end > audio_end + 0.001:
                errors.append(
                    f"Beat '{beat.id}' ends at {beat.t_end}s, past audio end {audio_end}s"
                )

    # Mirrored asymmetric actors / manifest-backed facing (never mirror).
    from slate_stage.rigs.manifest import load_manifest, mirror_allowed
    from slate_stage.rigs.paths import manifest_path

    marks_by_actor: dict[str, list[tuple[str, str]]] = {}
    for setup in scene.setups:
        for mark_actor, mark in setup.cast_marks.items():
            if mark.rig_variant is not None:
                marks_by_actor.setdefault(mark_actor, []).append((setup.id, mark.rig_variant))

    for actor in scene.cast:
        if actor.mirror and not mirror_allowed(actor.rig_ref):
            errors.append(
                f"Actor '{actor.id}' has mirror=true but rig '{actor.rig_ref}' is asymmetric"
            )
        path = manifest_path(actor.rig_ref)
        if not path.is_file():
            continue
        try:
            manifest = load_manifest(path)
        except (OSError, ValueError, yaml.YAMLError):
            # Malformed manifests are non-fatal: the director's placeholder
            # fallback must still render the scene.
            continue
        if actor.facing != manifest.native_facing:
            errors.append(
                f"Actor '{actor.id}' facing '{actor.facing}' contradicts "
                f"rig '{actor.rig_ref}' native_facing '{manifest.native_facing}'"
            )
        if actor.rig_variant is not None and actor.rig_variant not in manifest.variants:
            errors.append(
                f"Actor '{actor.id}' requests unknown rig variant "
                f"'{actor.rig_variant}' for rig '{actor.rig_ref}'; "
                f"known variants: {', '.join(sorted(manifest.variants))}"
            )
        for setup_id, variant in marks_by_actor.get(actor.id, []):
            if variant not in manifest.variants:
                errors.append(
                    f"Setup '{setup_id}' cast_marks for actor '{actor.id}' requests unknown "
                    f"rig variant '{variant}' for rig '{actor.rig_ref}'; "
                    f"known variants: {', '.join(sorted(manifest.variants))}"
                )

    # Also check look_at references
    for beat in scene.beats:
        if beat.actions.look_at and beat.actions.look_at not in actor_ids:
            errors.append(
                f"Beat '{beat.id}' look_at references unknown actor '{beat.actions.look_at}'"
            )

    # Explicit pose references must exist for the actor's rig. Free-text
    # emotions are aliases (unknown -> rest), never validation failures.
    from slate_stage.rigs.poses import library_for_rig, validate_scene_poses
    from slate_stage.transitions import check_screen_axis, extract_boundaries, inside_camera_move

    errors.extend(validate_scene_poses(scene))
    if move_errors:
        # The checks below sample the camera program; never feed it invalid params.
        return [*errors, *move_errors]
    bounds = extract_boundaries(scene)

    # Shot-transition contract checks
    rigs_by_actor = {actor.id: actor.rig_ref for actor in scene.cast}
    for beat in scene.beats:
        tr = beat.transition
        if tr is None:
            continue
        if tr.cut_type in ("hard_cut", "match_cut") and inside_camera_move(scene, beat.t_start):
            errors.append(
                f"Beat '{beat.id}' declares cut_type='{tr.cut_type}' at t={beat.t_start}s "
                f"inside an active camera_move; use cut_type='camera_move' or align move bounds"
            )
        actual = next((b for b in bounds if b.beat_id == beat.id), None)
        if actual is not None:
            # A first beat after a leading gap still enters on a real camera cut,
            # so the contradiction check does not require a preceding beat.
            if tr.cut_type in ("hold", "camera_move") and actual.is_hard_cut:
                errors.append(
                    f"Beat '{beat.id}' declares cut_type='{tr.cut_type}' at t={beat.t_start}s "
                    f"but the camera jumps ({actual.prev_setup_id} -> {actual.setup_id}); "
                    f"use cut_type='hard_cut' or 'match_cut'"
                )
            elif (
                tr.cut_type in ("hard_cut", "match_cut")
                and not actual.is_hard_cut
                and actual.prev_beat_id is not None
            ):
                errors.append(
                    f"Beat '{beat.id}' declares cut_type='{tr.cut_type}' at t={beat.t_start}s "
                    f"but the camera does not cut there; use cut_type='hold' or 'camera_move'"
                )
        if tr.entry_pose is not None and not tr.entry_pose.strip():
            errors.append(
                f"Beat '{beat.id}' transition.entry_pose is blank; omit it or name a pose"
            )
        entry_pose = (tr.entry_pose or "").strip().lower()
        if entry_pose:
            rig_ref = rigs_by_actor.get(beat.actor_id)
            library = library_for_rig(rig_ref) if rig_ref else None
            if library is None:
                errors.append(
                    f"Beat '{beat.id}' transition.entry_pose '{entry_pose}' has no pose "
                    f"library for rig {rig_ref!r}"
                )
            elif entry_pose not in library.poses:
                known = ", ".join(sorted(library.poses))
                errors.append(
                    f"Beat '{beat.id}' transition.entry_pose references unknown pose "
                    f"'{entry_pose}' for rig '{rig_ref}'; known poses: {known}"
                )

    errors.extend(check_screen_axis(scene, only_explicit=not strict_continuity))

    return errors


def _camera_move_errors(scene: Scene) -> list[str]:
    """Fail-closed checks for named camera-move trajectories."""
    from slate_stage import camera_moves
    from slate_stage.camera_program import station_position

    setups = {s.id: s for s in scene.setups}
    errors: list[str] = []
    seen: set[str] = set()
    for move in scene.camera_moves:
        kind = move.move_kind or "lerp"
        label = f"Camera move '{move.id}' ({kind})"
        if move.id in seen:
            errors.append(f"Duplicate camera move id '{move.id}'")
        seen.add(move.id)
        bad = [f"{label}: {e}" for e in camera_moves.param_errors(kind, move.params)]
        errors.extend(bad)
        if kind == "lerp" or bad:
            continue
        start = setups.get(move.setup_id)
        if start is None:
            continue
        if kind == "rack" and start.camera_fstop <= 0:
            errors.append(f"{label}: start setup '{start.id}' needs camera_fstop > 0")
        if kind == "dolly_zoom":
            pos, target = station_position(start), move.params["target"]
            if math.dist(pos, tuple(target)) < 1e-6:
                errors.append(f"{label}: start camera position coincides with target")
            if abs(move.params["lens_start_mm"] - start.camera_lens_mm) > 1e-6:
                errors.append(
                    f"{label}: lens_start_mm must equal start setup '{start.id}' "
                    f"camera_lens_mm ({start.camera_lens_mm})"
                )
            if move.target_setup_id:
                errors.append(f"{label}: dolly_zoom owns its end optics; omit target_setup_id")
    return errors


def _read_audio_end(scene: Scene, scene_path: Path) -> float | None:
    """Try to derive audio duration from cues.json. Returns None if unavailable."""
    cues_ref = scene.audio.cues_ref
    cue_path = Path(cues_ref)
    if not cue_path.is_absolute():
        cue_path = scene_path.parent / cue_path
    if not cue_path.exists():
        return None
    try:
        data = json.loads(cue_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    # Accept common cue formats: {"duration": N} or {"cues": [{"end": N}]}
    if isinstance(data, dict) and "duration" in data:
        try:
            return float(data["duration"])
        except (TypeError, ValueError):
            return None
    cues = data.get("cues") if isinstance(data, dict) else data
    if isinstance(cues, list):
        ends = []
        for cue in cues:
            if isinstance(cue, dict) and "end" in cue:
                try:
                    ends.append(float(cue["end"]))
                except (TypeError, ValueError):
                    continue
        if ends:
            return max(ends)
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate a Slate Stage scene.yaml")
    parser.add_argument("scene", type=Path, help="Path to scene.yaml")
    parser.add_argument(
        "--strict-continuity",
        action="store_true",
        help="Enforce 180-degree screen-axis continuity across all cuts (even without transition:)",
    )
    args = parser.parse_args(argv)

    scene_path = args.scene
    scene, errors = load_scene(scene_path)
    if errors:
        return _report(errors)

    assert scene is not None
    errors = validate_semantics(scene, scene_path, strict_continuity=args.strict_continuity)
    if errors:
        return _report(errors)

    print(f"OK: {scene_path} ({len(scene.beats)} beats, {len(scene.cast)} actors)")
    return 0


def _report(errors: list[str]) -> int:
    print(f"ERROR: {len(errors)} problem(s) found:", file=sys.stderr)
    for err in errors:
        print(f"  - {err}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())

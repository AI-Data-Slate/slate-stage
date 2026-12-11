"""Pose + mood library (pure Python; no bpy import).

A pose is a named set of absolute channel targets for one rig, authored from
the approved warp-rig channels (see ``slate_stage.perform.channels``).  Poses
are BASE offsets: the director bakes them as a steady layer and SS-PERF curves
remain additive on top, so ``performance.json`` semantics and the qa.sync gate
are untouched.  Every target is clamped against the same rig clamp table the
producer uses, so a pose can never push a channel past STYLE_GUIDE §6 limits.

Scene resolution rules (documented in docs/SCENE_FORMAT.md):
  * ``beats[].actions.pose`` wins when present;
  * otherwise ``actions.emotion`` is looked up in the rig's alias table
    (case/whitespace-insensitive);
  * unknown or missing emotion resolves to ``rest``.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

from slate_stage.perform.channels import CHANNEL_SPECS, clamp
from slate_stage.schema import Beat

DEFAULT_ASSETS = Path(__file__).resolve().parents[2] / "assets" / "poses"
REST = "rest"

# Rig manifest ids use the art name; actor channel specs use the cast name.
RIG_TO_ACTOR = {"adept_v3": "ferrum", "skull_mk3": "nine"}
ACTOR_TO_RIG = {actor: rig for rig, actor in RIG_TO_ACTOR.items()}


class PoseSpec(BaseModel):
    """One named pose: absolute channel targets plus its documented purpose."""

    description: str = Field(default="", description="Human-readable pose note")
    offsets: dict[str, float] = Field(
        default_factory=dict, description="Channel name -> absolute target value"
    )

    @field_validator("offsets")
    @classmethod
    def finite_values(cls, value: dict[str, float]) -> dict[str, float]:
        for channel, target in value.items():
            if not isinstance(target, (int, float)) or isinstance(target, bool):
                raise ValueError(f"pose offset {channel!r} must be a number")
            if target != target or target in (float("inf"), float("-inf")):
                raise ValueError(f"pose offset {channel!r} must be finite")
        return value


class PoseLibrary(BaseModel):
    """Poses, aliases and rig identity from one ``assets/poses/*.yaml`` file."""

    rig_ref: str = Field(min_length=1, description="Rig manifest id (adept_v3/skull_mk3)")
    poses: dict[str, PoseSpec] = Field(description="Named poses; 'rest' is required")
    emotion_aliases: dict[str, str] = Field(
        default_factory=dict, description="Free-text emotion -> pose name"
    )

    @model_validator(mode="after")
    def check_poses(self) -> PoseLibrary:
        if REST not in self.poses:
            raise ValueError(f"pose library for {self.rig_ref!r} needs a {REST!r} pose")
        actor = RIG_TO_ACTOR.get(self.rig_ref)
        if actor is None:
            raise ValueError(f"pose library has unknown rig_ref {self.rig_ref!r}")
        specs = CHANNEL_SPECS.get(actor, {})
        names = set(self.poses)
        for name, spec in self.poses.items():
            for channel, target in spec.offsets.items():
                if channel not in specs:
                    raise ValueError(
                        f"pose {name!r} uses unknown channel {channel!r} "
                        f"for rig {self.rig_ref!r}"
                    )
                limited = clamp(channel, float(target), actor)
                if abs(limited - float(target)) > 1e-9:
                    raise ValueError(
                        f"pose {name!r} channel {channel!r}={target} exceeds "
                        f"{self.rig_ref} clamp [{specs[channel]['min']}, "
                        f"{specs[channel]['max']}]"
                    )
        for emotion, pose in self.emotion_aliases.items():
            if pose not in names:
                raise ValueError(
                    f"emotion alias {emotion!r} points to unknown pose {pose!r}"
                )
        return self

    def resolve(self, pose: str | None, emotion: str | None) -> str:
        """Explicit pose wins; then emotion alias; unknown falls back to rest."""
        if pose:
            name = pose.strip().lower()
            if name in self.poses:
                return name
            return REST
        alias = (emotion or "").strip().lower()
        return self.emotion_aliases.get(alias, REST)

    def offsets(self, pose: str) -> dict[str, float]:
        """Clamped absolute channel targets for a pose (empty for rest)."""
        name = pose.strip().lower()
        if name not in self.poses:
            raise KeyError(f"unknown pose {pose!r} for rig {self.rig_ref!r}")
        return {
            channel: clamp(channel, float(target), RIG_TO_ACTOR[self.rig_ref])
            for channel, target in self.poses[name].offsets.items()
        }


def load_library(path: Path) -> PoseLibrary:
    """Load and validate a pose YAML file; malformed assets fail loudly."""
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: pose library must be a mapping")
    library = PoseLibrary.model_validate(raw)
    return library


def library_for_rig(rig_ref: str, assets: Path | None = None) -> PoseLibrary | None:
    """Load the committed YAML for a rig; None when no library is installed."""
    root = DEFAULT_ASSETS if assets is None else Path(assets)
    slug = {"adept_v3": "ferrum", "skull_mk3": "nine"}.get(rig_ref)
    if slug is None:
        return None
    path = root / f"{slug}.yaml"
    return load_library(path) if path.is_file() else None


def resolve_pose(
    beat: Beat, rig_ref: str, assets: Path | None = None
) -> str:
    """Resolve a beat to a pose name for its actor's rig (unknown -> rest)."""
    library = library_for_rig(rig_ref, assets)
    if library is None:
        return REST
    return library.resolve(beat.actions.pose, beat.actions.emotion)


def validate_scene_poses(scene, assets: Path | None = None) -> list[str]:
    """Semantic check: explicit beat poses must exist for the actor's rig.

    Free-text emotions are deliberately NOT rejected: the alias table maps
    unknown emotions to ``rest`` (epic SS-CAST1 scope 4).
    """
    errors: list[str] = []
    rigs = {actor.id: actor.rig_ref for actor in scene.cast}
    for beat in scene.beats:
        pose = (beat.actions.pose or "").strip().lower()
        if not pose:
            continue
        rig_ref = rigs.get(beat.actor_id)
        library = library_for_rig(rig_ref, assets) if rig_ref else None
        if library is None:
            errors.append(
                f"Beat '{beat.id}' references pose '{pose}' but actor "
                f"'{beat.actor_id}' has no pose library for rig {rig_ref!r}"
            )
        elif pose not in library.poses:
            known = ", ".join(sorted(library.poses))
            errors.append(
                f"Beat '{beat.id}' references unknown pose '{pose}' for rig "
                f"'{rig_ref}'; known poses: {known}"
            )
    return errors

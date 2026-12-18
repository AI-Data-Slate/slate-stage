"""Pydantic models for the scene.yaml format.

Every field is documented in docs/SCENE_FORMAT.md.
Keep this module free of Blender/bpy imports.
"""

from __future__ import annotations

import enum
import re
from typing import Any, Literal

from pydantic import BaseModel as _BaseModel
from pydantic import ConfigDict, Field, field_validator, model_validator


class BaseModel(_BaseModel):
    """Strict base: unknown keys are rejected on every scene model."""

    model_config = ConfigDict(extra="forbid")


class Aspect(enum.Enum):
    """Allowed aspect ratios for the scene."""

    LANDSCAPE_16_9 = "16:9"
    PORTRAIT_9_16 = "9:16"


class Meta(BaseModel):
    """Scene metadata: timing, resolution, aspect ratio."""

    fps: int = Field(ge=1, le=120, description="Frames per second")
    resolution: tuple[int, int] = Field(description="Width, height in pixels")
    aspect: Aspect = Field(description="Aspect ratio: 16:9 or 9:16")


class CastEntry(BaseModel):
    """One actor on the stage."""

    id: str = Field(min_length=1, description="Unique actor identifier")
    rig_ref: str = Field(
        min_length=1,
        pattern=r"^[a-z0-9_]+$",
        description="Safe identifier: used as a single filesystem path component",
    )
    setup_id: str = Field(description="Which setup/station this actor occupies")
    facing: Literal["left", "right", "up", "down"] = Field(
        description="Facing direction; never mirrored for asymmetric rigs"
    )
    mirror: bool = Field(
        default=False,
        description="True only if symmetric; forbidden for asymmetric rigs",
    )
    rig_variant: str | None = Field(
        default=None,
        description="Optional rig variant (e.g. 'nostaff'); null uses the default variant",
    )

    @model_validator(mode="after")
    def check_mirroring(self) -> CastEntry:
        # Placeholder: later cards will check against a rig manifest for asymmetry
        if self.mirror and self.rig_ref not in ("symmetric_placeholder",):
            raise ValueError(f"Cannot mirror asymmetric rig '{self.rig_ref}' (actor {self.id})")
        return self


class ActorPlacement(BaseModel):
    """Where one actor stands in a setup: world position, uniform scale, optional variant."""

    position: tuple[float, float, float] = Field(description="World position (x, y, z) in m")
    scale: float = Field(default=1.0, gt=0, description="Uniform card scale; must be > 0")
    rig_variant: str | None = Field(
        default=None, description="Rig variant for this mark; null uses the cast entry's"
    )


class Setup(BaseModel):
    """Camera station or set location."""

    id: str = Field(min_length=1, description="Unique setup identifier")
    set_ref: str = Field(description="Reference to set geometry (e.g., 'reliquary_table')")
    camera_pos: tuple[float, float, float] = Field(description="Camera position (x, y, z)")
    camera_rotation: tuple[float, float, float] = Field(
        default=(0.0, 0.0, 0.0), description="Camera Euler rotation in degrees"
    )
    framing: Literal["wide", "medium", "closeup"] = Field(
        default="medium", description="Framing style for the setup"
    )
    camera_lens_mm: float = Field(
        default=50.0, ge=1, description="Focal length in mm (36 mm sensor, horizontal fit)"
    )
    camera_shift: tuple[float, float] = Field(
        default=(0.0, 0.0),
        description="Lens shift (x, y) in units of the frame width; +x right, +y up",
    )
    camera_fstop: float = Field(default=0.0, ge=0, description="f-stop; 0 turns depth of field off")
    camera_focus_m: float = Field(
        default=0.0, ge=0, description="Focus distance in metres (used when fstop > 0)"
    )
    cast_marks: dict[str, ActorPlacement] = Field(
        default_factory=dict,
        description="Per-actor marks (actor id -> placement) staged when this setup is active",
    )
    glass_ref: str | None = Field(
        default=None,
        description="Glass PNG for this setup (repo-relative or absolute); null = default still",
    )
    glass_sha256: str | None = Field(
        default=None, description="SHA-256 of the glass PNG bytes (long-manifest imports)"
    )

    @field_validator("glass_sha256")
    @classmethod
    def check_glass_sha256(cls, v: str | None) -> str | None:
        if v is not None and not re.fullmatch(r"[0-9a-f]{64}", v):
            raise ValueError("glass_sha256 must be 64 lowercase hex chars")
        return v

    @model_validator(mode="after")
    def check_dof_focus(self) -> Setup:
        if self.camera_fstop > 0 and self.camera_focus_m <= 0:
            raise ValueError(f"setup {self.id}: camera_fstop > 0 needs camera_focus_m > 0")
        return self


class ActorAction(BaseModel):
    """What an actor does in a beat."""

    pose: str | None = Field(default=None, description="Pose library reference")
    emotion: str | None = Field(
        default=None, description="Emotion tag (e.g., 'curious', 'ominous')"
    )
    look_at: str | None = Field(default=None, description="Actor id to look at")
    move_to: tuple[float, float, float] | None = Field(
        default=None, description="Target position (x, y, z)"
    )
    gesture: str | None = Field(default=None, description="Gesture library reference")


class BeatTransition(BaseModel):
    """How a beat enters from the preceding beat (optional; inferred if omitted)."""

    cut_type: Literal["hard_cut", "match_cut", "hold", "camera_move"] = Field(
        default="hard_cut",
        description="Boundary type on beat entry; 'hold' keeps the prior setup with pose easing",
    )
    pose_ease_frames: int = Field(
        default=6,
        ge=0,
        le=30,
        description=(
            "Frames to ease non-speech pose offsets on intra-shot transitions; ignored on hard cuts"
        ),
    )
    flush_rig_history: bool | None = Field(
        default=None,
        description=(
            "Override cut-time history flush (default: True on hard/match cut, False on hold/move)"
        ),
    )
    entry_pose: str | None = Field(
        default=None,
        description="Optional explicit starting pose override before easing into actions.pose",
    )
    allow_axis_cross: bool = Field(
        default=False,
        description=(
            "Explicit opt-in when this cut intentionally reverses L/R screen order (180-deg cross)"
        ),
    )
    expect_lighting_shift: bool = Field(
        default=False,
        description=(
            "Allow intentional luma/white-balance step on this beat "
            "(auto-allowed when setup glass_ref changes)"
        ),
    )


class Beat(BaseModel):
    """A timed beat with actor actions."""

    id: str = Field(min_length=1, description="Unique beat identifier")
    t_start: float = Field(ge=0, description="Start time in seconds")
    t_end: float = Field(ge=0, description="End time in seconds")
    actor_id: str = Field(description="Which actor performs actions in this beat")
    actions: ActorAction = Field(description="Actor actions during the beat")
    cue_ref: str | None = Field(default=None, description="Optional audio cue reference")
    setup_id: str | None = Field(
        default=None, description="Setup this beat cuts to; null uses the actor's setup_id"
    )
    transition: BeatTransition | None = Field(
        default=None,
        description="Optional shot-entry transition contract; inferred from setup changes if null",
    )

    frame_start: int | None = Field(
        default=None, ge=0, description="Scene-relative first frame (long-manifest scenes)"
    )
    frame_end: int | None = Field(
        default=None, gt=0, description="Scene-relative end frame, exclusive"
    )

    @model_validator(mode="after")
    def check_duration(self) -> Beat:
        if self.t_end <= self.t_start:
            raise ValueError(f"Beat '{self.id}': t_end must be > t_start")
        if (self.frame_start is None) != (self.frame_end is None):
            raise ValueError(f"Beat '{self.id}': frame_start and frame_end go together")
        if self.frame_start is not None and self.frame_end - self.frame_start < 2:
            raise ValueError(f"Beat '{self.id}': frame_end - frame_start must be >= 2")
        return self


class CameraMove(BaseModel):
    """Camera movement during the scene."""

    id: str = Field(min_length=1, description="Unique camera move identifier")
    setup_id: str = Field(description="Starting setup")
    target_setup_id: str | None = Field(
        default=None, description="Ending setup (None = stationary)"
    )
    t_start: float = Field(ge=0, description="Start time in seconds")
    t_end: float = Field(ge=0, description="End time in seconds")

    move_kind: Literal["lerp", "orbit", "dolly_zoom", "path", "rack", "walk"] | None = Field(
        default=None,
        description="Trajectory kind; None/'lerp' interpolates between the two setups",
    )
    params: dict[str, Any] = Field(
        default_factory=dict,
        description="Per-kind parameters (checked by slate_stage.validate)",
    )

    @model_validator(mode="after")
    def check_duration(self) -> CameraMove:
        if self.t_end <= self.t_start:
            raise ValueError(f"Camera move '{self.id}': t_end must be > t_start")
        return self

    @model_validator(mode="after")
    def check_params_have_kind(self) -> CameraMove:
        if self.params and self.move_kind is None:
            raise ValueError(f"Camera move '{self.id}': params require a move_kind")
        return self


class FX(BaseModel):
    """Visual effects (candle flicker, smoke, shake)."""

    id: str = Field(min_length=1, description="Unique FX identifier")
    kind: Literal["candle_flicker", "smoke", "shake"] = Field(description="FX type")
    t_start: float = Field(ge=0, description="Start time in seconds")
    t_end: float = Field(ge=0, description="End time in seconds")
    intensity: float = Field(default=1.0, ge=0.0, le=5.0, description="FX intensity multiplier")

    @model_validator(mode="after")
    def check_duration(self) -> FX:
        if self.t_end <= self.t_start:
            raise ValueError(f"FX '{self.id}': t_end must be > t_start")
        return self


class Audio(BaseModel):
    """Audio stems and cue references."""

    stems: list[str] = Field(description="Audio stem paths (relative to scene or absolute)")
    cues_ref: str = Field(description="Path to cues.json (lip sync data)")


class Scene(BaseModel):
    """Top-level scene structure."""

    meta: Meta
    cast: list[CastEntry]
    setups: list[Setup]
    beats: list[Beat]
    camera_moves: list[CameraMove] = Field(default_factory=list)
    fx: list[FX] = Field(default_factory=list)
    audio: Audio

    @model_validator(mode="after")
    def check_cast_unique(self) -> Scene:
        ids = [c.id for c in self.cast]
        if len(ids) != len(set(ids)):
            raise ValueError("Cast entries must have unique ids")
        return self

    @model_validator(mode="after")
    def check_frame_invariants(self) -> Scene:
        """All-or-none frame indexing; framed scenes must agree with t/fps and not overlap."""
        framed = [b for b in self.beats if b.frame_start is not None]
        if not framed:
            return self
        if len(framed) != len(self.beats):
            raise ValueError("beats must all carry frame_start/frame_end or none may")
        fps = self.meta.fps
        for b in self.beats:
            if abs(b.t_start - b.frame_start / fps) > 1e-6:
                raise ValueError(f"Beat '{b.id}': t_start disagrees with frame_start/fps")
            if abs(b.t_end - b.frame_end / fps) > 1e-6:
                raise ValueError(f"Beat '{b.id}': t_end disagrees with frame_end/fps")
        ordered = sorted(self.beats, key=lambda b: (b.frame_start, b.frame_end))
        for a, b in zip(ordered, ordered[1:], strict=False):
            if a.frame_end > b.frame_start:
                raise ValueError(f"Beats '{a.id}' and '{b.id}' overlap in frames")
        return self

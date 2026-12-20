"""Pure-Python rig asset manifests: load, validate, hash-verify and describe.

No bpy import here (pytest runs without Blender). Paths in a manifest are
relative to the youtube-pilot source root, e.g. ``adept_v3/adept_full.png``;
the full-resolution art is intentionally NOT committed to this public repo.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

Facing = str  # "left" | "right" | "up" | "down" (kept loose for YAML friendliness)


def mirror_allowed(rig_ref: str) -> bool:
    """Only explicitly symmetric placeholder rigs may be mirrored.

    Production rule shared by the scene validator and the Blender registry:
    asymmetric cast rigs (every manifest-backed rig) keep scale.x > 0.
    """
    return rig_ref == "symmetric_placeholder"


class SourceFile(BaseModel):
    """One source file referenced by a rig manifest."""

    path: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    width: int | None = Field(default=None, ge=1)
    height: int | None = Field(default=None, ge=1)
    root: str | None = Field(
        default=None,
        pattern=r"^[a-z][a-z0-9_]*$",
        description=(
            "Named external root this path is relative to (e.g. ``watch_kit``), supplied by an "
            "explicit staging flag instead of the default ``--source``. Null = the --source root."
        ),
    )

    @field_validator("path")
    @classmethod
    def _portable(cls, value: str) -> str:
        parts = Path(value).parts
        if Path(value).is_absolute() or ".." in parts:
            raise ValueError(f"source path {value!r} must be relative with no '..' component")
        return value


class Variant(BaseModel):
    """A named image + warp-rig JSON pair for one rig variant."""

    png: str = Field(min_length=1)
    rig_json: str = Field(min_length=1)
    origin_pct: tuple[float, float] = Field(
        default=(50.0, 100.0),
        description="Card point (x of width, y of height, percent) placed on a cast mark",
    )


class Emitter(BaseModel):
    """A hand-placed emission polygon in rig-percent units (x of width, y of height)."""

    name: str = Field(min_length=1)
    polygon: list[tuple[float, float]] = Field(min_length=3)
    channel: str | None = Field(default=None, description="SS-PERF channel driving this emission")

    @field_validator("polygon", mode="before")
    @classmethod
    def _pairs(cls, value: object) -> object:
        if isinstance(value, list):
            return [tuple(point) for point in value]  # type: ignore[arg-type]
        return value


class RigManifest(BaseModel):
    """Manifest for one rig_ref under ``assets/rigs/<rig_ref>/manifest.yaml``."""

    rig_ref: str = Field(min_length=1, pattern=r"^[a-z0-9_]+$")
    description: str = ""
    native_facing: Facing
    height_m: float = Field(gt=0, description="World height of the full cut-out (1 m = 1 unit)")
    files: list[SourceFile] = Field(min_length=1)
    variants: dict[str, Variant] = Field(default_factory=dict)
    emitters: list[Emitter] = Field(default_factory=list)
    source_root: str | None = Field(
        default=None,
        description=(
            "Optional source root override for synthetic fixtures. Absolute or "
            "repo-relative; null means use the staging CLI --source."
        ),
    )

    @field_validator("native_facing")
    @classmethod
    def _facing(cls, value: str) -> str:
        if value not in ("left", "right", "up", "down"):
            raise ValueError(f"native_facing must be left/right/up/down, got {value!r}")
        return value

    @model_validator(mode="after")
    def _known_sources(self) -> RigManifest:
        paths = {source.path for source in self.files}
        # Staging flattens every source to <dest>/<rig_ref>/<basename>; two
        # paths sharing a basename would overwrite each other silently. The
        # Mac render volume is case-insensitive, so compare case-folded names.
        basenames: set[str] = set()
        for source in self.files:
            name = Path(source.path).name.casefold()
            if name in basenames:
                raise ValueError(f"duplicate staged basename {Path(source.path).name!r} in files")
            basenames.add(name)
        for name, variant in self.variants.items():
            for label, path in (("png", variant.png), ("rig_json", variant.rig_json)):
                if path not in paths:
                    raise ValueError(f"variant {name!r} {label} {path!r} is not listed in files")
        return self


def resolve_source_root(manifest: RigManifest, fallback: Path, manifest_dir: Path) -> Path:
    """Per-manifest source root override, resolved relative to the manifest dir."""
    if manifest.source_root is None:
        return Path(fallback)
    candidate = Path(manifest.source_root)
    return candidate if candidate.is_absolute() else manifest_dir / candidate


def load_manifest(path: Path) -> RigManifest:
    """Load and validate a YAML manifest."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: manifest must be a mapping")
    return RigManifest.model_validate(raw)


def file_root(source: SourceFile, source_root: Path, roots: Mapping[str, Path] | None) -> Path:
    """Directory ``source.path`` is relative to: the source root or its named external root."""
    if source.root is None:
        return Path(source_root)
    if not roots or source.root not in roots:
        raise KeyError(source.root)
    return Path(roots[source.root])


def verify(
    manifest: RigManifest, source_root: Path, roots: Mapping[str, Path] | None = None
) -> list[str]:
    """Check every referenced file exists and matches its sha256/size.

    ``roots`` maps the named external roots (``SourceFile.root``) to directories; a file naming a
    root that was not supplied is an error, never a skip. Returns a list of human-readable errors
    (empty means verified). Checksums are streamed so the ~3 MB character PNGs do not need to be
    held in memory.
    """
    errors: list[str] = []
    for source in manifest.files:
        try:
            root = file_root(source, source_root, roots)
        except KeyError:
            flag = (source.root or "").replace("_", "-")
            errors.append(
                f"{source.path}: needs the {source.root!r} root (pass it explicitly, "
                f"e.g. --{flag} <dir>)"
            )
            continue
        path = root / source.path
        if not path.is_file():
            errors.append(f"{source.path}: missing source file under {root}")
            continue
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        if digest.hexdigest() != source.sha256:
            errors.append(
                f"{source.path}: sha256 mismatch (expected {source.sha256}, "
                f"got {digest.hexdigest()})"
            )
            continue  # size checks on a corrupt PNG would raise from Pillow
        if source.width is not None or source.height is not None:
            from PIL import Image

            try:
                with Image.open(path) as image:
                    size = image.size
            except OSError as exc:
                errors.append(f"{source.path}: cannot read image size: {exc}")
                continue
            if source.width is not None and size[0] != source.width:
                errors.append(
                    f"{source.path}: width {size[0]} does not match manifest {source.width}"
                )
            if source.height is not None and size[1] != source.height:
                errors.append(
                    f"{source.path}: height {size[1]} does not match manifest {source.height}"
                )
    return errors

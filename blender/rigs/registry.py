"""Lazy rig_ref -> module registry and the director's fallback-safe entry point.

Importing this module does NOT import bpy or any rig module. ``build_actor``
returns ``None`` (and logs exactly one line) when the rig module is missing,
the manifest is absent/malformed, or staged art is missing/hash-mismatched;
the director then uses its existing placeholder card.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from types import ModuleType

from slate_stage.rigs.manifest import RigManifest, SourceFile, load_manifest, verify
from slate_stage.rigs.paths import manifest_path

MODULE_BY_RIG: dict[str, str] = {
    "adept_v3": "rigs.ferrum",  # ticket 2
    "skull_mk3": "rigs.nine",  # ticket 3
    "_test_card": "rigs._test_card",  # synthetic seam proof
}

ART_ROOT = Path(__file__).resolve().parents[2] / "cache" / "rig_art"


def module_name_for(rig_ref: str) -> str | None:
    return MODULE_BY_RIG.get(rig_ref)


def load_rig_module(rig_ref: str) -> ModuleType | None:
    """Import a rig module lazily; return None if it is not installed yet."""
    name = module_name_for(rig_ref)
    if name is None:
        return None
    try:
        return importlib.import_module(name)
    except (ImportError, SyntaxError):
        return None


def mirror_allowed(rig_ref: str) -> bool:
    """Asymmetric cast (both shipped rigs) is never mirrored.

    Kept in sync with the validator: the scene validator imports the same
    helper so a disallowed mirror is rejected before the director runs.
    """
    from slate_stage.rigs.manifest import mirror_allowed as _allowed

    return _allowed(rig_ref)


def _log_fallback(message: str) -> None:
    print(f"[rigs] fallback to placeholder card: {message}")


def staged_manifest(rig_ref: str, art_root: Path | None = None) -> tuple[RigManifest, Path] | None:
    """Load a rig manifest and verify its staged art. None means fall back."""
    path = manifest_path(rig_ref)
    if not path.is_file():
        return None
    try:
        manifest = load_manifest(path)
        root = ART_ROOT if art_root is None else art_root
        art_dir = Path(root) / rig_ref
        # Render hosts have only the staged copy, not youtube-pilot: verify the
        # staged files' hashes/sizes directly against the committed manifest.
        # Verify EVERY file, including rig JSON: tickets 2/3 read those points.
        staged = [
            SourceFile(
                path=Path(source.path).name,
                sha256=source.sha256,
                width=source.width,
                height=source.height,
            )
            for source in manifest.files
        ]
        if verify(RigManifest(
            rig_ref=rig_ref,
            native_facing=manifest.native_facing,
            height_m=manifest.height_m,
            files=staged,
        ), art_dir):
            return None
        variant = next(iter(manifest.variants.values()), None)
        if variant is None or not (art_dir / Path(variant.png).name).is_file():
            return None
    except (OSError, ValueError, ImportError):
        return None
    return manifest, art_dir


def build_actor(
    actor_id: str,
    rig_ref: str,
    repo_root: Path,
    position: tuple[float, float, float],
    art_root: Path | None = None,
    variant: str | None = None,
):
    """Build the rig root, or return None to request the placeholder fallback.

    ``variant`` selects a named entry from the manifest; None uses the first
    declared variant (the approved default, ``staff`` for Ferrum). It is passed
    to the rig module's ``build`` so the planner can read the matching warp rig
    JSON. Every step is guarded: the contract is one log line and a usable
    scene, never an exception from missing art, missing Pillow, or a bpy error.
    """
    try:
        module = load_rig_module(rig_ref)
        staged = staged_manifest(rig_ref, art_root)
        if staged is None:
            _log_fallback(f"actor {actor_id}: manifest or staged art for {rig_ref!r} unavailable")
            return None
        manifest, art_dir = staged
        chosen = variant or next(iter(manifest.variants), None)
        if chosen is None or chosen not in manifest.variants:
            _log_fallback(f"actor {actor_id}: {rig_ref} has no variant {chosen!r}")
            return None
        if module is None:
            # Tickets 2/3 not landed yet: show the approved cut-out as one alpha
            # card rather than a colored placeholder.
            from .cards import build_card

            card_variant = manifest.variants[chosen]
            card = build_card(
                f"Actor_{actor_id}",
                art_dir / Path(card_variant.png).name,
                manifest.height_m,
                location=position,
            )
            if card is None:
                _log_fallback(f"actor {actor_id}: {rig_ref} alpha card could not be built")
                return None
            card["slate_rig"] = rig_ref
            return card
        root = module.build(actor_id, art_dir, manifest, variant=chosen)
        if root is None:
            _log_fallback(f"actor {actor_id}: {rig_ref} build returned no root")
            return None
        lift = float(root.get("slate_rest_lift_m", 0.0)) if hasattr(root, "get") else 0.0
        root.location = (position[0], position[1], position[2] + lift)
        root["slate_rig"] = rig_ref
        return root
    except Exception as exc:  # a rig/art/bpy error must never kill the scene
        _log_fallback(f"actor {actor_id}: {rig_ref} build failed: {exc}")
        return None

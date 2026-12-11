"""Shared rig-manifest directory helpers (pure Python, no bpy)."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RIGS_ROOT = REPO_ROOT / "assets" / "rigs"


def manifest_path(rig_ref: str) -> Path:
    """Path to ``assets/rigs/<rig_ref>/manifest.yaml``."""
    return RIGS_ROOT / rig_ref / "manifest.yaml"


def rig_refs() -> list[str]:
    """All committed rig_refs, sorted for deterministic iteration."""
    if not RIGS_ROOT.is_dir():
        return []
    return sorted(path.name for path in RIGS_ROOT.iterdir() if path.is_dir())

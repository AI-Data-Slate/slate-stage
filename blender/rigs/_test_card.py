"""Synthetic one-card rig proving the docs/RIGS.md contract end to end.

Not a cast member: used by tests and the CI smoke fallback path only. Ticket 2
(Ferrum) and ticket 3 (Nine) add sibling modules under blender/rigs/.
"""

from __future__ import annotations

from pathlib import Path

from slate_stage.rigs.manifest import RigManifest

from .cards import build_card

CHANNELS = ("grille",)


def build(actor, art_dir: Path, manifest: RigManifest, variant: str | None = None):
    """One alpha card, pivot at the manifest's first variant (centre by default)."""
    selected = manifest.variants["staff"]
    png = Path(art_dir) / Path(selected.png).name
    card = build_card(
        f"{actor}_card",
        png,
        manifest.height_m,
        origin_pct=(50.0, 50.0),
        location=(0.0, 0.0, 0.0),
    )
    return card


def bake(root_obj, plan: dict[str, list[tuple[int, float]]], start_frame: int) -> None:
    """Key location.z from the grille channel; video frames map to render frames."""
    if root_obj is None:
        return
    for value_frame, value in plan.get("grille", []):
        render_frame = value_frame - start_frame + 1
        root_obj.location.z = float(value)
        root_obj.keyframe_insert(data_path="location", frame=render_frame)

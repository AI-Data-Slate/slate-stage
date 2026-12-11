"""Rig modules — Blender-side only. Every module implements the docs/RIGS.md contract:

    CHANNELS: tuple[str, ...]
    build(actor, art_dir: Path, manifest: RigManifest) -> root_obj
    bake(root_obj, plan: dict[str, list[tuple[int, float]]], start_frame: int) -> None

No drivers: ``bake`` writes baked keyframes only. No character is ever mirrored
(scale.x must remain > 0). bpy imports stay inside modules so pytest can import
the registry without Blender.
"""

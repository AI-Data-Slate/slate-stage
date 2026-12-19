"""``director.py --qa`` artifacts: blocking view, bbox overlays, contact sheet, scene
probe and the camera clearance receipt. Runs inside Blender after the preview render."""

from __future__ import annotations

from pathlib import Path


def run_qa(scene, out_dir: Path, frames: int, start_s: float) -> None:
    """Write every ``--qa`` artifact for ``scene`` (a validated scene model) to ``out_dir``."""
    from slate_stage.qa.blocking import build_bbox_overlays, build_blocking_image
    from slate_stage.qa.contact_sheet import build_contact_sheet

    build_blocking_image(scene, out_dir / "blocking.png")
    build_bbox_overlays(scene, out_dir, start_s)
    build_contact_sheet(
        scene,
        out_dir,
        out_dir / "contact_sheet.png",
        start_s=start_s,
        end_s=start_s + (frames - 1) / scene.meta.fps,
    )
    import clearance_check
    import probe_scene

    probe_scene.write_probe(out_dir)
    clearance_check.run(out_dir, start_s=start_s, frame_start=1, frame_end=frames)
    print(f"QA artifacts written to {out_dir}")

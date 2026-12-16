"""Contact sheet: labeled grid of keyframes from preview renders.

CLI: python -m slate_stage.contact_sheet scene.yaml render_dir
     [--out contact_sheet.png] [--cols 2] [--cell-width 360]
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from slate_stage.camera_program import camera_state_at
from slate_stage.schema import Scene

STRIP_H = 104
_FRAME_RE = re.compile(r"preview.*?(\d+)\.png$")


@dataclass(frozen=True)
class Keyframe:
    t: float
    beat_id: str
    setup_id: str


JPEG_QUALITY = 92


def save_sheet(sheet, out_path) -> None:
    """PNG by default; ``.jpg``/``.jpeg`` paths are written as JPEG at quality 92."""
    if str(out_path).lower().endswith((".jpg", ".jpeg")):
        sheet.convert("RGB").save(out_path, format="JPEG", quality=JPEG_QUALITY)
    else:
        sheet.save(out_path)


def _active_beat(scene: Scene, t: float):
    for b in scene.beats:
        if b.t_start <= t < b.t_end:
            return b
    # t == scene end belongs to the last beat that ends there
    for b in scene.beats:
        if abs(b.t_end - t) < 1e-9:
            return b
    return None


def _setup_at(scene: Scene, t: float, beat) -> str:
    """Caption from the same camera program the director keyframes."""
    return camera_state_at(scene, t).setup_id


def select_keyframes(
    scene: Scene, start_s: float = 0.0, end_s: float | None = None
) -> list[Keyframe]:
    """Start, end, every beat start, every camera-move midpoint; sorted, deduped.

    With a preview window, only keyframes inside [start_s, end_s] are captioned
    (the render dir contains only that window's frames).
    """
    ends = [b.t_end for b in scene.beats] + [m.t_end for m in scene.camera_moves]
    times = {start_s, max(ends, default=start_s)}
    times.update(b.t_start for b in scene.beats)
    times.update((m.t_start + m.t_end) / 2 for m in scene.camera_moves)
    out = []
    for t in sorted(times):
        if t < start_s - 1e-9 or (end_s is not None and t > end_s + 1e-9):
            continue
        beat = _active_beat(scene, t)
        out.append(Keyframe(t, beat.id if beat else "-", _setup_at(scene, t, beat)))
    return out


def find_frames(render_dir: Path) -> dict[int, Path]:
    frames = {}
    for p in sorted(Path(render_dir).glob("preview*.png")):
        m = _FRAME_RE.search(p.name)
        if m:
            frames[int(m.group(1))] = p
    return frames


def pick_frame(frames: dict[int, Path], t: float, fps: int, start_s: float = 0.0) -> Path:
    want = round((t - start_s) * fps) + 1
    return frames[min(frames, key=lambda i: (abs(i - want), i))]


def build_contact_sheet(
    scene: Scene,
    render_dir: Path,
    out_path: Path,
    cols: int = 2,
    cell_width: int = 360,
    start_s: float = 0.0,
    end_s: float | None = None,
) -> Path:
    frames = find_frames(render_dir)
    if not frames:
        raise FileNotFoundError(f"no preview*.png frames in {render_dir}")
    kfs = select_keyframes(scene, start_s, end_s)
    w, h = scene.meta.resolution
    thumb_h = round(cell_width * h / w)
    cell_h = thumb_h + STRIP_H
    rows = -(-len(kfs) // cols)
    sheet = Image.new("RGB", (cols * cell_width, rows * cell_h), (20, 20, 24))
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.load_default(size=28)
    except TypeError:  # old Pillow
        font = ImageFont.load_default()
    for i in range(len(kfs), rows * cols):
        cx, cy = (i % cols) * cell_width, (i // cols) * cell_h
        draw.rectangle(
            [cx, cy, cx + cell_width - 1, cy + cell_h - 1],
            fill=(12, 12, 14),
            outline=(110, 110, 118),
        )
        draw.text(
            (cx + cell_width // 2, cy + cell_h // 2 - 16),
            "PADDING CELL",
            fill=(190, 190, 198),
            font=font,
            anchor="mm",
        )
        draw.text(
            (cx + cell_width // 2, cy + cell_h // 2 + 16),
            "no keyframe here",
            fill=(130, 130, 140),
            font=font,
            anchor="mm",
        )
    for i, kf in enumerate(kfs):
        cx, cy = (i % cols) * cell_width, (i // cols) * cell_h
        src = Image.open(pick_frame(frames, kf.t, scene.meta.fps, start_s)).convert("RGB")
        sheet.paste(src.resize((cell_width, thumb_h)), (cx, cy))
        draw.rectangle([cx, cy + thumb_h, cx + cell_width - 1, cy + cell_h - 1], fill=(0, 0, 0))
        ty = cy + thumb_h
        draw.text((cx + 8, ty + 4), f"t={kf.t:.2f}s", fill=(255, 255, 255), font=font)
        draw.text((cx + 8, ty + 38), f"beat: {kf.beat_id}", fill=(255, 220, 120), font=font)
        draw.text((cx + 8, ty + 72), f"setup: {kf.setup_id}", fill=(150, 200, 255), font=font)
        draw.rectangle([cx, cy, cx + cell_width - 1, cy + cell_h - 1], outline=(60, 60, 70))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_sheet(sheet, out_path)
    return out_path


def build_transition_contact_sheet(
    scene: Scene,
    render_dir: Path,
    out_path: Path,
    cell_width: int = 360,
    start_s: float = 0.0,
    end_s: float | None = None,
) -> Path:
    """Build a 2-column outgoing/incoming cut-pair sheet for shot transitions."""
    from slate_stage.qa.ssim import UsageError
    from slate_stage.transitions import cut_events

    frames = find_frames(render_dir)
    if not frames:
        raise FileNotFoundError(f"no preview*.png frames in {render_dir}")
    fps = scene.meta.fps
    ordered_ids = sorted(frames)
    min_frame, max_frame = ordered_ids[0], ordered_ids[-1]
    window_end = end_s if end_s is not None else start_s + (max_frame - 1) / fps
    # One row per resolved camera cut (camera-only cuts included, simultaneous
    # beats collapsed) whose incoming frame lies inside the rendered window.
    boundaries = [
        ev
        for ev in cut_events(scene, fps, start_s)
        if min_frame < ev.frame <= max_frame and ev.t <= window_end + 1e-9
    ]
    for ev in boundaries:
        missing = [i for i in (ev.frame - 1, ev.frame) if i not in frames]
        if missing:
            raise UsageError(
                f"cut '{ev.label}' at t={ev.t:.2f}s needs frames {missing} "
                f"(OUT {ev.frame - 1} / IN {ev.frame}) but they are missing from {render_dir}"
            )

    w, h = scene.meta.resolution
    thumb_h = round(cell_width * h / w)
    cell_h = thumb_h + STRIP_H
    cols = 2
    rows = max(1, len(boundaries))
    sheet = Image.new("RGB", (cols * cell_width, rows * cell_h), (20, 20, 24))
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.load_default(size=24)
    except TypeError:  # old Pillow
        font = ImageFont.load_default()

    if not boundaries:
        draw.rectangle(
            [0, 0, cols * cell_width - 1, cell_h - 1],
            fill=(12, 12, 14),
            outline=(110, 110, 118),
        )
        draw.text(
            (cols * cell_width // 2, cell_h // 2),
            "NO TRANSITIONS IN WINDOW",
            fill=(190, 190, 198),
            font=font,
            anchor="mm",
        )
    else:
        for row_idx, b in enumerate(boundaries):
            cy = row_idx * cell_h
            in_id = b.frame
            out_id = in_id - 1
            out_t = start_s + (out_id - 1) / fps
            in_t = start_s + (in_id - 1) / fps
            kind = b.entering[0].cut_type if b.entering else "camera_cut"
            prev_beat = next((e.prev_beat_id for e in b.entering if e.prev_beat_id), None)
            cells = [
                (
                    0,
                    out_id,
                    f"OUT f={out_id} t={out_t:.2f}s",
                    f"beat: {prev_beat or '-'}",
                    f"setup: {b.cut.prev_setup_id or '-'}",
                ),
                (
                    cell_width,
                    in_id,
                    f"IN f={in_id} t={in_t:.2f}s [{kind}]",
                    f"beat: {b.label}",
                    f"setup: {b.cut.setup_id or '-'}",
                ),
            ]
            for cx, fid, line1, line2, line3 in cells:
                src = Image.open(frames[fid]).convert("RGB")
                sheet.paste(src.resize((cell_width, thumb_h)), (cx, cy))
                draw.rectangle(
                    [cx, cy + thumb_h, cx + cell_width - 1, cy + cell_h - 1],
                    fill=(0, 0, 0),
                )
                ty = cy + thumb_h
                draw.text((cx + 8, ty + 6), line1, fill=(255, 255, 255), font=font)
                draw.text((cx + 8, ty + 38), line2, fill=(255, 220, 120), font=font)
                draw.text((cx + 8, ty + 70), line3, fill=(150, 200, 255), font=font)
                draw.rectangle(
                    [cx, cy, cx + cell_width - 1, cy + cell_h - 1],
                    outline=(60, 60, 70),
                )

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_sheet(sheet, out_path)
    return out_path


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Build a QA contact sheet")
    p.add_argument("scene", type=Path)
    p.add_argument("render_dir", type=Path)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--cols", type=int, default=2)
    p.add_argument("--cell-width", type=int, default=360)
    p.add_argument("--start", type=float, default=0.0, help="Scene time of frame 1 (s)")
    p.add_argument(
        "--transitions",
        action="store_true",
        help="Build a 2-column outgoing/incoming cut-pair sheet instead of the keyframe grid",
    )
    args = p.parse_args(argv)

    from slate_stage.validate import load_scene

    scene, errors = load_scene(args.scene)
    if errors or scene is None:
        print("\n".join(errors), file=sys.stderr)
        return 2
    if args.transitions:
        out = args.out or args.render_dir / "transitions_sheet.png"
        print(
            build_transition_contact_sheet(
                scene, args.render_dir, out, args.cell_width, start_s=args.start
            )
        )
    else:
        out = args.out or args.render_dir / "contact_sheet.png"
        print(
            build_contact_sheet(
                scene, args.render_dir, out, args.cols, args.cell_width, start_s=args.start
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

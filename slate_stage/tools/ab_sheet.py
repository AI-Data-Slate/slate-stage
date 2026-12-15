"""A/B parity packet for the ``GQ`` owner gate (SS-SLICE.3).

    python -m slate_stage.tools.ab_sheet --ref <ref_scene02.mp4> --ref-window 407,1559 \\
        --stage <stage.mp4> --cues <cues.json> --perf <performance.json> \\
        --wide-frame <png> [--ref-wide <scene_01.mp4>] --metrics <render_metrics.json> \\
        --out <out_dir>

Writes six files to ``--out`` (default location ``out/gq/``, gitignored):
``ab_sheet.png`` (1920x5400), ``ab_phone.png`` (720x2030), ``ab_stage.mp4``,
``ab_side_by_side.mp4`` (3840x1080), ``ab_metrics.json`` and ``GQ.md``.

Ten rows: nine scored excerpt timestamps (reference frame ``window_start +
round(t*30)`` vs stage frame ``round(t*30)``) and one unscored wide-set row
(reference ``scene_01`` frame 660 vs the supplied wide frame). Exit 0 = packet
written, 1 = a gate failed (sync, frame counts, audio length), 2 = bad input.

ffmpeg / ffprobe are heavy: run this on a media worker (``media-run``), never on
the control host. The runner is injectable so tests need no media binaries.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from slate_stage.qa import sync as qa_sync
from slate_stage.qa.plate_parity import CELL, luma_plane, mean_luma
from slate_stage.qa.ssim import ssim_luma

FPS = 30
EXCERPT_FRAMES = 1152
EXCERPT_DUR = 38.4
AUDIO_TOL_S = 0.05
MAX_SYNC_FRAMES = 1
TIMES = [0.65, 3.50, 8.50, 14.50, 20.00, 24.10, 28.00, 33.50, 37.20]
WIDE_T = 22.00
WIDE_REF_INDEX = round(WIDE_T * FPS)  # 660
ROWS = 10
SHEET_CELL = (960, 540)
PHONE_CELL = (360, 203)
CAPTION_H = 36
PACKET = (
    "ab_sheet.png", "ab_phone.png", "ab_stage.mp4", "ab_side_by_side.mp4",
    "ab_metrics.json", "GQ.md",
)


class AbError(Exception):
    def __init__(self, message: str, code: int = 1) -> None:
        super().__init__(message)
        self.code = code


def ref_index(t: float, start: int) -> int:
    return start + round(t * FPS)


def stage_index(t: float) -> int:
    return round(t * FPS)


def cam_for_time(t: float, shots: list[dict]) -> str:
    """Camera of the shot that is on screen at excerpt time ``t``."""
    cam = shots[0]["cam"]
    for shot in sorted(shots, key=lambda s: s["start"]):
        if shot["start"] <= t + 1e-6:
            cam = shot["cam"]
    return cam


def _run(runner, argv):
    res = runner([str(a) for a in argv], capture_output=True, text=True)
    if res.returncode != 0:
        raise AbError(f"{Path(str(argv[0])).name} failed: {res.stderr}", 1)
    return res


def extract_frame(runner, video: Path, idx: int, dest: Path) -> Path:
    _run(
        runner,
        ["ffmpeg", "-y", "-v", "error", "-i", video, "-vf", f"select='eq(n\\,{idx})'",
         "-fps_mode", "passthrough", "-frames:v", "1", dest],
    )
    if not dest.exists():
        raise AbError(f"ffmpeg wrote no frame {idx} from {video.name}", 1)
    return dest


def probe(runner, video: Path) -> dict:
    res = _run(
        runner,
        ["ffprobe", "-v", "error", "-count_packets", "-show_streams", "-of", "json", video],
    )
    doc = json.loads(res.stdout)
    streams = doc.get("streams", [])
    v = next((s for s in streams if s.get("codec_type") == "video"), {})
    a = next((s for s in streams if s.get("codec_type") == "audio"), {})
    try:
        frames = int(str(v.get("nb_read_packets")))
    except (TypeError, ValueError) as exc:
        raise AbError(f"{video.name}: no video packet count", 1) from exc
    dur = a.get("duration")
    return {"frames": frames, "audio_duration": float(dur) if dur is not None else None}


def _font(size: int):
    return ImageFont.load_default(size=size)


def _fit(img: Image.Image, size: tuple[int, int]) -> Image.Image:
    return img.convert("RGB").resize(size, Image.Resampling.LANCZOS)


def _row(ref: Image.Image, stage: Image.Image, cell: tuple[int, int], caption: str) -> Image.Image:
    row = Image.new("RGB", (cell[0] * 2, cell[1]), (0, 0, 0))
    row.paste(_fit(ref, cell), (0, 0))
    row.paste(_fit(stage, cell), (cell[0], 0))
    draw = ImageDraw.Draw(row)
    strip = CAPTION_H if cell[1] >= 400 else 22
    draw.rectangle((0, 0, row.width, strip), fill=(0, 0, 0))
    draw.text((6, 3), caption, fill=(255, 255, 255), font=_font(strip - 10))
    return row


def build_sheets(pairs: list[tuple[Image.Image, Image.Image]], captions: list[str],
                 out_sheet: Path, out_phone: Path) -> None:
    for cell, path in ((SHEET_CELL, out_sheet), (PHONE_CELL, out_phone)):
        sheet = Image.new("RGB", (cell[0] * 2, cell[1] * ROWS), (0, 0, 0))
        for i, ((ref, stage), cap) in enumerate(zip(pairs, captions, strict=True)):
            sheet.paste(_row(ref, stage, cell, cap), (0, i * cell[1]))
        sheet.save(path)


def score_pair(ref: Image.Image, stage: Image.Image) -> tuple[float, float]:
    a = luma_plane(_fit(ref, CELL))
    b = luma_plane(_fit(stage, CELL))
    mean_ref = mean_luma(a)
    return ssim_luma(a, b), (mean_luma(b) / mean_ref if mean_ref > 0 else float("inf"))


def parse_window(text: str) -> tuple[int, int]:
    try:
        lo, hi = (int(p) for p in text.split(","))
    except ValueError as exc:
        raise AbError(f"--ref-window must be 'start,end' ints, got {text!r}", 2) from exc
    if hi - lo != EXCERPT_FRAMES or lo < 0:
        raise AbError(f"--ref-window must span {EXCERPT_FRAMES} frames, got {lo},{hi}", 2)
    return lo, hi


def side_by_side(runner, ref: Path, stage: Path, win: tuple[int, int], out: Path) -> None:
    lo, hi = win
    graph = (
        f"[0:v]trim=start_frame={lo}:end_frame={hi},setpts=PTS-STARTPTS,fps={FPS}[a];"
        f"[1:v]setpts=PTS-STARTPTS,fps={FPS}[b];[a][b]hstack=inputs=2[v]"
    )
    _run(
        runner,
        ["ffmpeg", "-y", "-v", "error", "-i", ref, "-i", stage, "-filter_complex", graph,
         "-map", "[v]", "-map", "1:a", "-c:v", "libx264", "-pix_fmt", "yuv420p",
         "-r", str(FPS), "-c:a", "aac", "-b:a", "192k", "-shortest", out],
    )


def render_gq_md(m: dict, rows: list[dict], unscored_cam: str, shas: dict) -> str:
    lines = [
        "# GQ — EP09 scene_02 excerpt: aired (PIL) vs Stage (Blender) parity packet",
        "",
        f"Reference window: source frames [{m['ref_window'][0]}, {m['ref_window'][1]}) "
        f"(zero-based output index 0..{m['frames_stage'] - 1}).",
        "",
        "## Counts and sync",
        f"- frames_ref: {m['frames_ref']}",
        f"- frames_stage: {m['frames_stage']}",
        f"- sync_max_offset_frames: {m['sync_max_offset_frames']} (gate: <= {MAX_SYNC_FRAMES})",
        f"- mean_ssim (rows 1-9, luma, {CELL[0]}x{CELL[1]}): {m['mean_ssim']:.4f}",
        "",
        "## Per-row SSIM",
        "| row | t_s | cam | SSIM | luma ratio |",
        "| --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        lines.append(
            f"| {r['row']} | {r['t_s']:.2f} | {r['cam']} | {r['ssim']:.4f} | "
            f"{r['luma_ratio']:.3f} |"
        )
    lines += [
        f"| 10 | {WIDE_T:.2f} | {unscored_cam} | UNSCORED | UNSCORED |",
        "",
        "Row 10 is the unscored wide-set row (reference scene_01 frame "
        f"{WIDE_REF_INDEX} vs the Stage wide frame); it is excluded from mean_ssim.",
        "",
        "## Wall-clock",
        "| metric | value |",
        "| --- | --- |",
        f"| blender_wall_s | {m['blender_wall_s']:.2f} |",
        f"| blender_sec_per_frame | {m['blender_sec_per_frame']:.4f} |",
        f"| pil_sec_per_frame | {m['pil_sec_per_frame']:.4f} |",
        f"| pil_equiv_1152_s | {m['pil_equiv_1152_s']:.2f} |",
        f"| wall_ratio (blender / pil) | {m['wall_ratio']:.2f} |",
        "",
        "## Review notes",
        "- Parity of quality, not pixel identity; all objective gates still apply.",
        "- The aired i/30 selection changes one frame later than the rounded Stage cut at "
        "source frames 407, 447 and 1100 (PREP.1). Inspect those pairs and neighbours "
        "separately from speech sync; the aired side is not retimed and cuts are not "
        "claimed frame-identical.",
        "- Compare each distinct cut against aired staging, apparent host size and motion "
        "extrema; inspect closed/open Nine jaw crops, speech motion and the Ferrum grille "
        "with audio (ab_side_by_side.mp4).",
        "- Time parity: the honest wall_ratio above; Ian rules whether it stays a hard "
        "requirement or moves to SS-PIPE.",
        "",
        "## Files (sha256)",
    ]
    lines += [f"- {name}: `{sha}`" for name, sha in sorted(shas.items())]
    lines += [
        "",
        "## Verdict (owner only)",
        "",
        "`SIGN | REWORK` — to be recorded by Ian on the actual packet. Not inferred from a "
        "merge, a kickoff or this document.",
        "",
    ]
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="GQ A/B parity packet")
    p.add_argument("--ref", type=Path, required=True)
    p.add_argument("--ref-window", default="407,1559")
    p.add_argument("--stage", type=Path, required=True)
    p.add_argument("--cues", type=Path, required=True)
    p.add_argument("--perf", type=Path, required=True)
    p.add_argument("--wide-frame", type=Path, required=True)
    p.add_argument("--ref-wide", type=Path, default=None,
                   help="reference scene_01 mp4 (default: scene_01.mp4 next to --ref)")
    p.add_argument("--metrics", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    return p


def _sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run(args, runner) -> None:
    win = parse_window(args.ref_window)
    ref_wide = args.ref_wide or args.ref.parent / "scene_01.mp4"
    for path in (args.ref, args.stage, args.cues, args.perf, args.wide_frame, args.metrics,
                 ref_wide):
        if not path.exists():
            raise AbError(f"missing input: {path}", 2)
    try:
        render = json.loads(args.metrics.read_text(encoding="utf-8"))
        shots = render["shots"]
        timing = {k: float(render[k]) for k in (
            "blender_wall_s", "blender_sec_per_frame", "pil_sec_per_frame",
            "pil_equiv_1152_s", "wall_ratio")}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise AbError(f"bad --metrics: {exc}", 2) from exc

    try:
        sync_res = qa_sync.analyze(args.cues, args.perf)
    except (OSError, ValueError) as exc:
        raise AbError(f"sync input error: {exc}", 2) from exc
    if not sync_res["passed"] or sync_res["max_offset_frames"] > MAX_SYNC_FRAMES:
        raise AbError(
            f"sync gate failed: passed={sync_res['passed']} "
            f"max_offset_frames={sync_res['max_offset_frames']} {sync_res['reasons'][:3]}", 1)

    stage_probe, ref_probe = probe(runner, args.stage), probe(runner, args.ref)
    if stage_probe["frames"] != EXCERPT_FRAMES:
        raise AbError(f"stage frames {stage_probe['frames']} != {EXCERPT_FRAMES}", 1)
    if ref_probe["frames"] < win[1]:
        raise AbError(f"reference has {ref_probe['frames']} frames < window end {win[1]}", 1)
    dur = stage_probe["audio_duration"]
    if dur is None or abs(dur - EXCERPT_DUR) > AUDIO_TOL_S:
        raise AbError(f"stage audio duration {dur} != {EXCERPT_DUR} +- {AUDIO_TOL_S}", 1)

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="ab_sheet_", dir=out))
    try:
        pairs, rows, captions = [], [], []
        for n, t in enumerate(TIMES, start=1):
            r_img = Image.open(extract_frame(runner, args.ref, ref_index(t, win[0]),
                                             tmp / f"r{n}_ref.png")).convert("RGB")
            s_img = Image.open(extract_frame(runner, args.stage, stage_index(t),
                                             tmp / f"r{n}_stage.png")).convert("RGB")
            ssim, ratio = score_pair(r_img, s_img)
            cam = cam_for_time(t, shots)
            rows.append({"row": n, "t_s": t, "cam": cam, "ssim": ssim, "luma_ratio": ratio})
            captions.append(f"row {n} | t={t:.2f}s | cam={cam} | SSIM={ssim:.4f}")
            pairs.append((r_img, s_img))
        wide_ref = Image.open(extract_frame(runner, ref_wide, WIDE_REF_INDEX,
                                            tmp / "r10_ref.png")).convert("RGB")
        pairs.append((wide_ref, Image.open(args.wide_frame).convert("RGB")))
        captions.append(f"row 10 | t={WIDE_T:.2f}s | cam=cog_wide | [UNSCORED cog_wide]")
        build_sheets(pairs, captions, out / "ab_sheet.png", out / "ab_phone.png")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    shutil.copyfile(args.stage, out / "ab_stage.mp4")
    side_by_side(runner, args.ref, args.stage, win, out / "ab_side_by_side.mp4")

    metrics = {
        "ref_window": list(win),
        "frames_ref": win[1] - win[0],
        "frames_stage": stage_probe["frames"],
        "sync_max_offset_frames": sync_res["max_offset_frames"],
        "per_row_ssim": rows,
        "mean_ssim": sum(r["ssim"] for r in rows) / len(rows),
        **timing,
    }
    (out / "ab_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    shas = {n: _sha256(out / n) for n in PACKET if n != "GQ.md"}
    (out / "GQ.md").write_text(render_gq_md(metrics, rows, "cog_wide", shas), encoding="utf-8")


def main(argv: list[str] | None = None, runner=subprocess.run) -> int:
    args = build_parser().parse_args(argv)
    try:
        run(args, runner)
    except AbError as exc:
        print(f"ab_sheet: {exc}", file=sys.stderr)
        return exc.code
    print(f"ab_sheet: ok -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

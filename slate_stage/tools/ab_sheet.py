"""A/B parity packet for the ``GQ`` owner gate (SS-SLICE.3).

    python -m slate_stage.tools.ab_sheet --ref <ref_scene02.mp4> --ref-window 407,1559 \\
        --stage <stage.mp4> --cues <cues.json> --perf <performance.json> \\
        --wide-frame <png> [--ref-wide <scene_01.mp4>] --metrics <render_metrics.json> \\
        --out <out_dir>

Writes six files to ``--out`` (default location ``out/gq/``, gitignored):
``ab_sheet.png`` (1920x5400), ``ab_phone.png`` (720x2030), ``ab_stage.mp4``,
``ab_side_by_side.mp4`` (3840x1080), ``ab_metrics.json`` and ``GQ.md``.

Ten rows: nine scored excerpt timestamps (reference frame ``407 + round(t*30)``
vs stage frame ``round(t*30)``) and one unscored wide-set row (reference
``scene_01`` frame 660 vs the supplied wide frame). Exit 0 = packet written,
1 = a gate failed (sync, frame counts, audio length, media shape), 2 = bad input.

The packet is built and verified in a staging directory and only then published,
so a failed rerun leaves the previous valid packet untouched.

ffmpeg / ffprobe are heavy: run this on a media worker (``media-run``), never on
the control host. The runner is injectable so tests need no media binaries.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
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
REF_WINDOW = (407, 1559)
FRAME_SIZE = (1920, 1080)
SBS_SIZE = (3840, 1080)
TIMES = [0.65, 3.50, 8.50, 14.50, 20.00, 24.10, 28.00, 33.50, 37.20]
WIDE_T = 22.00
WIDE_REF_INDEX = round(WIDE_T * FPS)  # 660
ROWS = 10
SHEET_CELL = (960, 540)
PHONE_CELL = (360, 203)
CAPTION_H = 36
SHOT_FRAMES = [40, 323, 330, 62, 397]
EXCERPT_CAST = {"DRONE": "nine", "ADEPT": "ferrum"}
EXCERPT_TURNS = ["ferrum", "nine", "ferrum", "nine", "ferrum"]
TIMING_KEYS = (
    "blender_wall_s",
    "blender_sec_per_frame",
    "pil_sec_per_frame",
    "pil_equiv_1152_s",
    "wall_ratio",
)
PACKET = (
    "ab_sheet.png",
    "ab_phone.png",
    "ab_stage.mp4",
    "ab_side_by_side.mp4",
    "ab_metrics.json",
    "GQ.md",
)


class AbError(Exception):
    def __init__(self, message: str, code: int = 1) -> None:
        super().__init__(message)
        self.code = code


def ref_index(t: float, start: int) -> int:
    return start + round(t * FPS)


def stage_index(t: float) -> int:
    return round(t * FPS)


def _finite(value: object, what: str, code: int = 2) -> float:
    """A real, finite number (bool, str, NaN and +-inf are rejected)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AbError(f"{what} must be a finite number, got {value!r}", code)
    try:
        number = float(value)  # a huge int raises OverflowError here
    except OverflowError as exc:
        raise AbError(f"{what} is not representable as a number", code) from exc
    if not math.isfinite(number):
        raise AbError(f"{what} must be a finite number, got {value!r}", code)
    return number


def _is_exit(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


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
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            video,
            "-vf",
            f"select='eq(n\\,{idx})'",
            "-fps_mode",
            "passthrough",
            "-frames:v",
            "1",
            dest,
        ],
    )
    if not dest.exists():
        raise AbError(f"ffmpeg wrote no frame {idx} from {video.name}", 1)
    return dest


def _rate(text: object) -> float | None:
    try:
        num, _, den = str(text).partition("/")
        value = float(num) / float(den or 1)
    except (ValueError, ZeroDivisionError):
        return None
    return value if math.isfinite(value) else None


def probe(runner, video: Path) -> dict:
    """Decoded frame count, size, rate and audio duration of a finished media file."""
    res = _run(
        runner,
        ["ffprobe", "-v", "error", "-count_frames", "-show_streams", "-of", "json", video],
    )
    try:
        doc = json.loads(res.stdout)
        streams = doc.get("streams", [])
        v = next((s for s in streams if s.get("codec_type") == "video"), {})
        a = next((s for s in streams if s.get("codec_type") == "audio"), {})
    except (ValueError, AttributeError, TypeError) as exc:
        raise AbError(f"{video.name}: unreadable ffprobe output: {exc}", 1) from exc
    try:
        frames = int(str(v.get("nb_read_frames")))
    except (TypeError, ValueError) as exc:
        raise AbError(f"{video.name}: no decoded video frame count", 1) from exc
    dur = None
    if a.get("duration") is not None:
        try:
            dur = float(a["duration"])
        except (TypeError, ValueError):
            dur = None
        if dur is not None and not math.isfinite(dur):
            dur = None
    return {
        "frames": frames,
        "size": (v.get("width"), v.get("height")),
        "fps": _rate(v.get("r_frame_rate")),
        "avg_fps": _rate(v.get("avg_frame_rate", v.get("r_frame_rate"))),
        "audio_duration": dur,
        "has_audio": bool(a),
    }


def check_media(
    info: dict,
    name: str,
    *,
    size: tuple[int, int],
    frames: int | None = None,
    min_frames: int | None = None,
    audio: bool = False,
) -> None:
    """Gate a probed file: dimensions, rate, decoded frame count and audio length."""
    if tuple(info["size"]) != size:
        raise AbError(f"{name} size {info['size']} != {size}", 1)
    for key in ("fps", "avg_fps"):
        if info[key] is None or abs(info[key] - FPS) > 1e-6:
            raise AbError(f"{name} {key} {info[key]} != {FPS}", 1)
    if frames is not None and info["frames"] != frames:
        raise AbError(f"{name} frames {info['frames']} != {frames}", 1)
    if min_frames is not None and info["frames"] < min_frames:
        raise AbError(f"{name} has {info['frames']} frames < {min_frames}", 1)
    if audio:
        dur = info["audio_duration"]
        # round: 38.450 - 38.400 is 0.05000000000000426 in binary floating point
        if dur is None or round(abs(dur - EXCERPT_DUR), 6) > AUDIO_TOL_S:
            raise AbError(f"{name} audio duration {dur} != {EXCERPT_DUR} +- {AUDIO_TOL_S}", 1)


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


def build_sheets(
    pairs: list[tuple[Image.Image, Image.Image]],
    captions: list[str],
    out_sheet: Path,
    out_phone: Path,
) -> None:
    for cell, path in ((SHEET_CELL, out_sheet), (PHONE_CELL, out_phone)):
        sheet = Image.new("RGB", (cell[0] * 2, cell[1] * ROWS), (0, 0, 0))
        for i, ((ref, stage), cap) in enumerate(zip(pairs, captions, strict=True)):
            sheet.paste(_row(ref, stage, cell, cap), (0, i * cell[1]))
        sheet.save(path)


def score_pair(ref: Image.Image, stage: Image.Image) -> tuple[float, float]:
    a = luma_plane(_fit(ref, CELL))
    b = luma_plane(_fit(stage, CELL))
    mean_ref = mean_luma(a)
    if not mean_ref > 0:
        # An all-black reference frame is a broken capture, never a parity target.
        raise AbError("reference frame is black (mean luma 0): cannot score parity", 1)
    ratio = mean_luma(b) / mean_ref
    value = ssim_luma(a, b)
    if not (math.isfinite(value) and math.isfinite(ratio)):
        raise AbError("non-finite SSIM or luma ratio", 1)
    return value, ratio


def parse_window(text: str) -> tuple[int, int]:
    try:
        lo, hi = (int(p) for p in text.split(","))
    except ValueError as exc:
        raise AbError(f"--ref-window must be 'start,end' ints, got {text!r}", 2) from exc
    if (lo, hi) != REF_WINDOW:
        raise AbError(f"--ref-window must be {REF_WINDOW[0]},{REF_WINDOW[1]}, got {lo},{hi}", 2)
    return lo, hi


def side_by_side(runner, ref: Path, stage: Path, win: tuple[int, int], out: Path) -> None:
    lo, hi = win
    graph = (
        f"[0:v]trim=start_frame={lo}:end_frame={hi},setpts=PTS-STARTPTS,fps={FPS}[a];"
        f"[1:v]setpts=PTS-STARTPTS,fps={FPS}[b];[a][b]hstack=inputs=2[v]"
    )
    _run(
        runner,
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            ref,
            "-i",
            stage,
            "-filter_complex",
            graph,
            "-map",
            "[v]",
            "-map",
            "1:a",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-r",
            str(FPS),
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            out,
        ],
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
        f"- stage mp4_sha256 (verified against render_metrics.json): `{m['stage_mp4_sha256']}`",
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
        "claimed frame-identical. Recorded observations live in the private evidence "
        "notes beside this packet, not in this generated file.",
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
    p.add_argument(
        "--ref-wide",
        type=Path,
        default=None,
        help="reference scene_01 mp4 (default: scene_01.mp4 next to --ref)",
    )
    p.add_argument("--metrics", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    return p


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_render_metrics(path: Path, stage: Path) -> tuple[list[dict], dict, str]:
    """Validate the SS-SLICE.2 render receipt against the stage MP4 it describes."""
    try:
        render = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(render, dict):
            raise TypeError("must be a JSON object")
        timing = {k: _finite(render.get(k), k) for k in TIMING_KEYS}
        shots = render["shots"]
        if not isinstance(shots, list) or len(shots) != len(SHOT_FRAMES):
            raise TypeError(f"'shots' must list {len(SHOT_FRAMES)} shots")
        first = 0
        for n, (shot, want) in enumerate(zip(shots, SHOT_FRAMES, strict=True), start=1):
            if (
                not isinstance(shot, dict)
                or not isinstance(shot.get("cam"), str)
                or not shot["cam"]
            ):
                raise TypeError(f"bad shot entry {shot!r}")
            if (
                shot.get("index") != n
                or isinstance(shot.get("index"), bool)
                or shot.get("beat") != f"shot_{n:02d}"
            ):
                raise TypeError(
                    f"shot {n} has wrong identity {shot.get('index')!r}/{shot.get('beat')!r}"
                )
            if shot.get("frames") != want or isinstance(shot.get("frames"), bool):
                raise TypeError(f"shot frames {shot.get('frames')!r} != {want}")
            if abs(_finite(shot.get("start"), "shot start") - first / FPS) > 1e-4:
                raise TypeError(f"shot {n} start {shot.get('start')!r} != {first / FPS:.6f}")
            first += want
        if first != EXCERPT_FRAMES:
            raise TypeError("shot frames do not sum to the excerpt")
        if render.get("frames") != EXCERPT_FRAMES or render.get("fps") != FPS:
            raise TypeError("receipt is not the 1152-frame 30 fps excerpt")
        if abs(_finite(render.get("duration_s"), "duration_s") - EXCERPT_DUR) > 1e-6:
            raise TypeError(f"receipt duration_s != {EXCERPT_DUR}")
        gates = render.get("gates")
        want_gates = {f"shot_{n}" for n in range(1, len(SHOT_FRAMES) + 1)}
        if not isinstance(gates, dict) or set(gates) != want_gates:
            raise TypeError(f"receipt gates must be exactly {sorted(want_gates)}")
        for name, g in gates.items():
            if (
                not isinstance(g, dict)
                or set(g) != {"gates", "set_gates"}
                or not all(_is_exit(v) for v in g.values())
            ):
                raise TypeError(f"upstream gate {name} is malformed: {g!r}")
            if any(v != 0 for v in g.values()):
                raise TypeError(f"upstream gate {name} did not pass: {g!r}")
        sync = render.get("sync")
        if (
            not isinstance(sync, dict)
            or not _is_exit(sync.get("exit"))
            or sync.get("passed") is not (sync["exit"] == 0)
        ):
            raise TypeError("receipt sync result is malformed or inconsistent")
        if sync["exit"] != 0:
            raise TypeError("receipt sync gate did not pass")
        sha = render.get("mp4_sha256")
        if not isinstance(sha, str) or len(sha) != 64:
            raise TypeError("receipt has no mp4_sha256")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise AbError(f"bad --metrics: {exc}", 2) from exc
    except AbError as exc:
        raise AbError(f"bad --metrics: {exc}", 2) from exc
    return shots, timing, sha


def snapshot_stage(stage: Path, dest: Path, want_sha: str) -> str:
    """Copy ``--stage`` once, hashing the bytes actually copied, and require the receipt hash.

    Everything after this reads the verified snapshot, so a mutable input cannot change
    between the identity check and the published copy.
    """
    h = hashlib.sha256()
    with stage.open("rb") as src, dest.open("wb") as out:
        for chunk in iter(lambda: src.read(1 << 20), b""):
            h.update(chunk)
            out.write(chunk)
    actual = h.hexdigest()
    if actual != want_sha:
        dest.unlink(missing_ok=True)
        raise AbError(f"--stage sha256 {actual} != render_metrics mp4_sha256 {want_sha}", 2)
    return actual


def check_excerpt_docs(cues_path: Path, perf_path: Path) -> dict:
    """Run qa.sync and pin cues/performance to the 30 fps zero-lead excerpt."""
    try:
        cues = json.loads(cues_path.read_text(encoding="utf-8"))
        perf = json.loads(perf_path.read_text(encoding="utf-8"))
        sync_res = qa_sync.analyze(cues_path, perf_path)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise AbError(f"sync input error: {exc}", 2) from exc
    try:
        ok = (
            cues["fps"] == FPS
            and cues["lead_s"] == 0
            and abs(_finite(cues["duration"], "cues duration") - EXCERPT_DUR) <= 1e-6
        )
        turns, visemes = cues["turns"], cues["visemes"]
        sequence = [t["actor"] for t in turns]
        spoken = {v["actor"] for v in visemes}
        ends = [_finite(t["end_s"], "turn end_s") for t in turns]
        bound = (
            cues.get("cast_map") == EXCERPT_CAST
            and sequence == EXCERPT_TURNS
            and spoken == {"nine", "ferrum"}
            and set(perf["actors"]) == {"nine", "ferrum"}
            and bool(perf["actors"]["nine"]["jaw"])
            and bool(perf["actors"]["ferrum"]["grille"])
            and max(ends) <= EXCERPT_DUR
        )
        ok = ok and bound
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError) as exc:
        raise AbError(f"cues are not the excerpt performance: {exc}", 2) from exc
    if not ok:
        raise AbError(
            "cues are not the scene_02 excerpt (need fps 30, lead_s 0, duration 38.4, "
            f"turns {EXCERPT_TURNS}, Nine and Ferrum visemes and channels)",
            2,
        )
    if not sync_res["passed"] or sync_res["max_offset_frames"] > MAX_SYNC_FRAMES:
        raise AbError(
            f"sync gate failed: passed={sync_res['passed']} "
            f"max_offset_frames={sync_res['max_offset_frames']} {sync_res['reasons'][:3]}",
            1,
        )
    return sync_res


def _open_rgb(path: Path, what: str) -> Image.Image:
    try:
        with Image.open(path) as img:
            return img.convert("RGB")
    except (OSError, ValueError) as exc:
        raise AbError(
            f"{what} is not a readable image: {exc}", 2 if what == "--wide-frame" else 1
        ) from exc


def build_packet(args, runner, stage_dir: Path, win, shots, timing, stage_sha, sync_res) -> None:
    """Build and verify all six packet files inside ``stage_dir``."""
    work = Path(tempfile.mkdtemp(prefix="frames_", dir=stage_dir))
    try:
        pairs, rows, captions = [], [], []
        for n, t in enumerate(TIMES, start=1):
            r_img = _open_rgb(
                extract_frame(runner, args.ref, ref_index(t, win[0]), work / f"r{n}_ref.png"),
                "reference frame",
            )
            s_img = _open_rgb(
                extract_frame(runner, args.stage, stage_index(t), work / f"r{n}_stage.png"),
                "stage frame",
            )
            ssim, ratio = score_pair(r_img, s_img)
            cam = cam_for_time(t, shots)
            rows.append({"row": n, "t_s": t, "cam": cam, "ssim": ssim, "luma_ratio": ratio})
            captions.append(f"row {n} | t={t:.2f}s | cam={cam} | SSIM={ssim:.4f}")
            pairs.append((r_img, s_img))
        wide_ref = _open_rgb(
            extract_frame(runner, args.ref_wide, WIDE_REF_INDEX, work / "r10_ref.png"),
            "reference wide frame",
        )
        pairs.append((wide_ref, _open_rgb(args.wide_frame, "--wide-frame")))
        captions.append(f"row 10 | t={WIDE_T:.2f}s | cam=cog_wide | [UNSCORED cog_wide]")
        build_sheets(pairs, captions, stage_dir / "ab_sheet.png", stage_dir / "ab_phone.png")
    finally:
        shutil.rmtree(work, ignore_errors=True)

    # args.stage is the verified snapshot (stage_dir/ab_stage.mp4), see run()
    side_by_side(runner, args.ref, args.stage, win, stage_dir / "ab_side_by_side.mp4")
    stage_out = probe(runner, stage_dir / "ab_stage.mp4")
    check_media(stage_out, "ab_stage.mp4", size=FRAME_SIZE, frames=EXCERPT_FRAMES, audio=True)
    sbs_out = probe(runner, stage_dir / "ab_side_by_side.mp4")
    check_media(sbs_out, "ab_side_by_side.mp4", size=SBS_SIZE, frames=EXCERPT_FRAMES, audio=True)

    metrics = {
        "ref_window": list(win),
        "frames_ref": sbs_out["frames"],  # decoded frames of the trimmed reference half
        "frames_stage": stage_out["frames"],
        "sync_max_offset_frames": sync_res["max_offset_frames"],
        "per_row_ssim": rows,
        "mean_ssim": sum(r["ssim"] for r in rows) / len(rows),
        "stage_mp4_sha256": stage_sha,
        **timing,
    }
    try:
        text = json.dumps(metrics, indent=2, allow_nan=False) + "\n"
    except ValueError as exc:
        raise AbError(f"non-finite value in ab_metrics.json: {exc}", 1) from exc
    (stage_dir / "ab_metrics.json").write_text(text, encoding="utf-8")
    shas = {n: _sha256(stage_dir / n) for n in PACKET if n != "GQ.md"}
    (stage_dir / "GQ.md").write_text(
        render_gq_md(metrics, rows, "cog_wide", shas), encoding="utf-8"
    )
    missing = [n for n in PACKET if not (stage_dir / n).is_file()]
    if missing:
        raise AbError(f"packet incomplete: {missing}", 1)


def publish(stage_dir: Path, out: Path) -> None:
    """Move the verified packet into ``out``; roll back to the old files on failure."""
    # Refuse before touching anything: only plain files may be replaced, never a directory
    # or symlink that happens to carry a packet name.
    for name in PACKET:
        dest = out / name
        if (dest.exists() or dest.is_symlink()) and (dest.is_symlink() or not dest.is_file()):
            raise AbError(f"refusing to replace non-file destination: {dest}", 2)
    backup = Path(tempfile.mkdtemp(prefix=".prev_", dir=out))
    moved: list[str] = []
    try:
        for name in PACKET:
            if (out / name).exists():
                os.replace(out / name, backup / name)
            moved.append(name)
            os.replace(stage_dir / name, out / name)
    except OSError as exc:
        failed: list[str] = []
        for name in moved:
            try:
                if (backup / name).exists():
                    os.replace(backup / name, out / name)
                elif (out / name).exists():
                    (out / name).unlink()
            except OSError:
                failed.append(name)
        if failed:
            # Restoration failed: the backup holds the only copy, so it is kept.
            raise AbError(
                f"could not publish packet ({exc}) and could not restore {failed}; "
                f"previous files are preserved in {backup}",
                1,
            ) from exc
        shutil.rmtree(backup, ignore_errors=True)
        raise AbError(f"could not publish packet: {exc}", 1) from exc
    shutil.rmtree(backup, ignore_errors=True)


def run(args, runner) -> None:
    win = parse_window(args.ref_window)
    if args.ref_wide is None:
        args.ref_wide = args.ref.parent / "scene_01.mp4"
    for path in (
        args.ref,
        args.stage,
        args.cues,
        args.perf,
        args.wide_frame,
        args.metrics,
        args.ref_wide,
    ):
        if not path.is_file():
            raise AbError(f"missing input: {path}", 2)
    shots, timing, want_sha = load_render_metrics(args.metrics, args.stage)
    sync_res = check_excerpt_docs(args.cues, args.perf)
    _open_rgb(args.wide_frame, "--wide-frame")

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(prefix=".stage_", dir=out))
    try:
        stage_sha = snapshot_stage(args.stage, stage_dir / "ab_stage.mp4", want_sha)
        args.stage = stage_dir / "ab_stage.mp4"  # verified snapshot: the only stage read
        check_media(
            probe(runner, args.stage), "--stage", size=FRAME_SIZE, frames=EXCERPT_FRAMES, audio=True
        )
        check_media(probe(runner, args.ref), "--ref", size=FRAME_SIZE, min_frames=win[1])
        check_media(
            probe(runner, args.ref_wide),
            "--ref-wide",
            size=FRAME_SIZE,
            min_frames=WIDE_REF_INDEX + 1,
        )
        build_packet(args, runner, stage_dir, win, shots, timing, stage_sha, sync_res)
        if _sha256(stage_dir / "ab_stage.mp4") != stage_sha:
            raise AbError("ab_stage.mp4 changed while the packet was built", 1)
        publish(stage_dir, out)
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)


def main(argv: list[str] | None = None, runner=subprocess.run) -> int:
    args = build_parser().parse_args(argv)
    try:
        run(args, runner)
    except AbError as exc:
        print(f"ab_sheet: {exc}", file=sys.stderr)
        return exc.code
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
        print(f"ab_sheet: unexpected input error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(f"ab_sheet: ok -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

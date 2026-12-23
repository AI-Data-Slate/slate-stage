"""Look parity gate: a host frame must not be brighter or washed out against the aired EP16 v7.

    python -m slate_stage.qa.look_parity --image F --camera cog_gap --set-ref SET [--glass-ref G]
    python -m slate_stage.qa.look_parity --run RUN_DIR [--json OUT] [--config FILE]

Exit 0 pass, 1 gate failure, 2 input error. Pure Python (Pillow + the ffmpeg binary, no bpy).
Rules, thresholds, camera scoping and the glass rule are documented in ``docs/QA.md``.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml
from PIL import Image, ImageDraw

from slate_stage.qa.ssim import UsageError
from slate_stage.sets import mechanicus_screen_math as msm
from slate_stage.sets import reliquary_math as rm
from slate_stage.sets.chapel_math import BRASS_RIM_SETS
from slate_stage.tools.fsutil import atomic_write_text

SIZE = (rm.FRAME_W, rm.FRAME_H)
REFERENCE_PATH = Path(__file__).with_name("reference") / "ep16_v7_look.json"
REC709 = (0.2126, 0.7152, 0.0722)
CLIP_LEVEL = 0.95  # a pixel above this is clipped
DARK_LEVEL = 0.12  # a pixel below this is dark

MAX_MEAN = 0.24
MAX_CLIP_FRACTION = 0.005
MAX_RAIL_P95 = 190  # 0-255
MIN_DARK_FRACTION = 0.35
MAX_DARK_FRACTION = 0.70
DEFAULT_THRESHOLDS: dict[str, float] = {
    "max_mean": MAX_MEAN,
    "max_clip_fraction": MAX_CLIP_FRACTION,
    "max_rail_p95": MAX_RAIL_P95,
    "min_dark_fraction": MIN_DARK_FRACTION,
    "max_dark_fraction": MAX_DARK_FRACTION,
}

SAMPLE_INSET_S = 0.5  # opening / end samples stay this far inside the window (cuts, fades)
_EPISODE_RE = re.compile(r"[a-z0-9_]+")
_SCENE_RE = re.compile(r"[A-Za-z0-9_]+")


class FrameError(ValueError):
    """One frame cannot be measured (the gate fails)."""


# --- geometry ----------------------------------------------------------------------------------


def rail_box(camera: str) -> tuple[int, int, int, int] | None:
    """Camera-frame px box of the right-hand brass rim rail of ``reliquary_mechanicus_v1``.

    The outer front chamfer of the 3D bezel (the face that mirrors the ``right`` rim strip),
    over the straight part of its height, projected from the render station through the camera
    crop. ``None`` when it is out of frame.
    """
    place = rm.host_screen_placement()
    dims = msm.screen_dimensions("reliquary", place["screen_w"], place["screen_h"])
    cx, cy, cz = place["center"]
    bx0, by0, bx1, _ = rm.BOXES[camera]
    zoom = SIZE[0] / (bx1 - bx0)

    def project(x: float, z: float, y: float) -> tuple[float, float]:
        ppm = rm.FRAME_W / (rm.SCALE * (y + 8.0))  # wide-frame px per metre at depth y
        wx = rm.FRAME_W / 2 + x * ppm
        wy = rm.FRAME_H / 2 - (z - rm.STATION_Z) * ppm
        return (wx - bx0) * zoom, (wy - by0) * zoom

    s = dims.scale
    flange_y = cy + msm.BEZEL_FLANGE_Y * s
    half_h = dims.bezel_hh - dims.bezel_chamfer
    inner_x = cx + dims.bezel_hw - msm.BEZEL_EDGE_STEP * s
    x0 = project(inner_x, cz, cy + msm.BEZEL_FRONT_Y * s)[0]
    x1, top = project(cx + dims.bezel_hw, cz + half_h, flange_y)
    bottom = project(cx + dims.bezel_hw, cz - half_h, flange_y)[1]
    box = (
        max(round(x0), 0),
        max(round(top), 0),
        min(round(x1), SIZE[0]),
        min(round(bottom), SIZE[1]),
    )
    return box if box[0] < box[2] and box[1] < box[3] else None


def glass_box(camera: str, set_ref: str) -> tuple[int, int, int, int] | None:
    """On-screen part of the CRT glass rect (``reliquary_math.glass_rect_for_set``), or ``None``."""
    x0, y0, x1, y1 = rm.glass_rect_for_set(set_ref, camera, SIZE)
    box = (max(x0, 0), max(y0, 0), min(x1, SIZE[0]), min(y1, SIZE[1]))
    return box if box[0] < box[2] and box[1] < box[3] else None


# --- statistics --------------------------------------------------------------------------------


def luma_image(frame: Image.Image) -> Image.Image:
    """8-bit Rec.709 luma of the (gamma-encoded) RGB values."""
    return frame.convert("RGB").convert("L", (*REC709, 0))


def _percentile(hist: list[int], q: float) -> int:
    """Nearest-rank percentile of a 256-bin histogram, 0-255."""
    need, seen = q * sum(hist), 0
    for level, count in enumerate(hist):
        seen += count
        if seen >= need and seen:
            return level
    return 255


def stats_from_histogram(hist: list[int]) -> dict:
    total = sum(hist)
    if not total:
        raise FrameError("no pixels to measure")
    return {
        "mean": sum(i * n for i, n in enumerate(hist)) / total / 255,
        "p50": _percentile(hist, 0.50) / 255,
        "p90": _percentile(hist, 0.90) / 255,
        "clip_fraction": sum(n for i, n in enumerate(hist) if i / 255 > CLIP_LEVEL) / total,
        "dark_fraction": sum(n for i, n in enumerate(hist) if i / 255 < DARK_LEVEL) / total,
    }


def frame_stats(
    frame: Image.Image, camera: str, set_ref: str, glass_ref: str | None = None
) -> dict:
    """Luma stats of one 1920x1080 frame, plus ``rail_p95`` where the set has a rim rail.

    With a ``glass_ref`` the emissive CRT card is not part of the look: the on-screen glass rect
    is left out of every statistic except the rail.
    """
    if frame.size != SIZE:
        raise FrameError(f"frame is {frame.width}x{frame.height}, expected {SIZE[0]}x{SIZE[1]}")
    if camera not in rm.BOXES:
        raise FrameError(f"unknown camera {camera!r}")
    luma = luma_image(frame)
    mask = None
    excluded = glass_box(camera, set_ref) if glass_ref else None
    if excluded:
        mask = Image.new("L", SIZE, 255)
        x0, y0, x1, y1 = excluded
        ImageDraw.Draw(mask).rectangle((x0, y0, x1 - 1, y1 - 1), fill=0)
    out = stats_from_histogram(luma.histogram(mask))
    out["glass_excluded"] = list(excluded) if excluded else None
    box = rail_box(camera) if set_ref in BRASS_RIM_SETS else None
    out["rail_p95"] = _percentile(luma.crop(box).histogram(), 0.95) if box else None
    return out


# --- thresholds and reference ------------------------------------------------------------------


def load_thresholds(config: Path | None = None) -> tuple[dict[str, float], dict | None]:
    """``(thresholds, override record)``; the only override is an explicit JSON config file."""
    values = dict(DEFAULT_THRESHOLDS)
    if config is None:
        return values, None
    try:
        raw = Path(config).read_bytes()
        doc = json.loads(raw)
    except (OSError, ValueError) as exc:
        raise UsageError(f"cannot read config {config}: {exc}") from None
    if not isinstance(doc, dict) or not doc:
        raise UsageError("config must be a non-empty JSON object")
    unknown = sorted(set(doc) - set(values))
    if unknown:
        raise UsageError(f"unknown config keys {unknown}; allowed: {sorted(values)}")
    for key, value in doc.items():
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise UsageError(f"config {key} must be a number")
        if not math.isfinite(value):
            raise UsageError(f"config {key} must be finite")
    values.update(doc)
    record = {"config": Path(config).name, "sha256": hashlib.sha256(raw).hexdigest(), "values": doc}
    return values, record


def load_reference() -> dict:
    try:
        ref = json.loads(REFERENCE_PATH.read_text(encoding="utf-8"))
        ref["applies_to"] = {s: list(c) for s, c in ref["applies_to"].items()}
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise UsageError(f"bad reference {REFERENCE_PATH.name}: {exc}") from None
    return ref


def _applies(reference: dict, camera: object, set_ref: object) -> str | None:
    """Reason why the reference does not cover ``(camera, set_ref)``, else ``None``."""
    if not isinstance(set_ref, str) or set_ref not in reference["applies_to"]:
        return f"unknown set {set_ref!r}"
    if camera not in reference["applies_to"][set_ref]:
        return f"unknown camera {camera!r} for set {set_ref!r}"
    return None


# --- judging -----------------------------------------------------------------------------------


def judge(stats: dict, thresholds: dict) -> list[str]:
    """Failure reasons of one frame's stats (empty = pass)."""
    t = thresholds
    out = []
    if not stats["mean"] <= t["max_mean"]:
        out.append(f"mean {stats['mean']:.3f} > {t['max_mean']}")
    if not stats["clip_fraction"] <= t["max_clip_fraction"]:
        out.append(f"clip {stats['clip_fraction']:.4f} > {t['max_clip_fraction']}")
    dark = stats["dark_fraction"]
    if not dark <= t["max_dark_fraction"]:
        out.append(f"dark {dark:.3f} > {t['max_dark_fraction']}")
    if not dark >= t["min_dark_fraction"]:
        out.append(f"dark {dark:.3f} < {t['min_dark_fraction']}")
    rail = stats["rail_p95"]  # None only where the set has no rail or it is out of frame
    if rail is not None and not rail <= t["max_rail_p95"]:
        out.append(f"rail p95 {rail} > {t['max_rail_p95']}")
    return out


def _check_frame(
    source: Path | Image.Image,
    camera: str,
    set_ref: str,
    glass_ref: str | None,
    thresholds: dict,
) -> dict:
    try:
        if isinstance(source, Image.Image):
            frame = source
        else:
            frame = Image.open(source)
            frame.load()
        stats = frame_stats(frame, camera, set_ref, glass_ref)
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        return {"passed": False, "reasons": [f"unreadable frame: {exc}"]}
    reasons = judge(stats, thresholds)
    return {"passed": not reasons, "reasons": reasons, "stats": stats}


def check_frames(
    frames: list,
    camera: str,
    set_ref: str,
    glass_ref: str | None = None,
    *,
    config: Path | None = None,
) -> dict:
    """Report for the frames (paths or PIL images) of one host window."""
    thresholds, override = load_thresholds(config)
    reference = load_reference()
    why = _applies(reference, camera, set_ref)
    results = [] if why else [
        _check_frame(f, camera, set_ref, glass_ref, thresholds) for f in frames
    ]  # fmt: skip
    reasons = [why] if why else [r for res in results for r in res["reasons"]]
    if not frames:
        reasons.append("no frames")
    return {
        "passed": not reasons,
        "camera": camera,
        "set_ref": set_ref,
        "glass_ref": glass_ref,
        "reasons": reasons,
        "frames": results,
        "reference": reference,
        "thresholds": thresholds,
        "override": override,
    }


def stage_qa_check(
    frames: list,
    camera: str,
    set_ref: str,
    glass_ref: str | None = None,
    *,
    config: Path | None = None,
) -> dict:
    """``{"rc", "report"}`` entry for ``stage_qa.json`` ``windows[wid].checks["look_parity"]``."""
    try:
        report = check_frames(frames, camera, set_ref, glass_ref, config=config)
    except UsageError as exc:
        return {"rc": 2, "report": json.dumps({"passed": False, "reasons": [str(exc)]}, indent=2)}
    report.pop("reference")
    return {"rc": 0 if report["passed"] else 1, "report": json.dumps(report, indent=2)}


# --- run mode ----------------------------------------------------------------------------------


def sample_frames(start: int, end: int, fps: float) -> list[tuple[str, int]]:
    """``(label, absolute frame)`` for the opening, middle and end of window ``[start, end)``."""
    n = end - start
    inset = min(round(SAMPLE_INSET_S * fps), (n - 1) // 2)
    return [("opening", start + inset), ("middle", start + n // 2), ("end", end - 1 - inset)]


def extract_frame(video: Path, frame: int, fps: float) -> Image.Image:
    """Decode frame ``frame`` of ``video`` with ffmpeg (BT.709 matrix)."""
    seek = max(frame - 0.5, 0) / fps  # half a frame early: the first frame at or after is ``frame``
    argv = [
        "ffmpeg", "-v", "error", "-nostdin", "-ss", f"{seek:.6f}", "-i", str(video),
        "-map", "0:v:0", "-frames:v", "1", "-vf", "scale=in_color_matrix=bt709,format=rgb24",
        "-f", "image2pipe", "-c:v", "png", "-",
    ]  # fmt: skip
    try:
        done = subprocess.run(argv, capture_output=True, timeout=300, check=False)  # noqa: S603
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise FrameError(f"ffmpeg: {exc}") from None
    if done.returncode or not done.stdout:
        tail = done.stderr.decode(errors="replace").strip()[-200:]
        raise FrameError(f"no frame {frame} in {video.name} (ffmpeg rc {done.returncode}) {tail}")
    image = Image.open(io.BytesIO(done.stdout))
    image.load()
    return image


def _load_scene(run: Path, scene_id: str) -> dict:
    path = run / "stage_scenes" / scene_id / "scene.yaml"
    try:
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        setups = {s["id"]: s for s in doc["setups"]}
        beats = {(b["frame_start"], b["frame_end"]): b["setup_id"] for b in doc["beats"]}
    except (OSError, UnicodeError, yaml.YAMLError, KeyError, TypeError) as exc:
        raise FrameError(
            f"cannot read stage_scenes/{scene_id}/scene.yaml: {type(exc).__name__}"
        ) from None
    return {"setups": setups, "beats": beats}


def _optics_match(setup: dict, camera: str) -> bool:
    """The setup really frames ``camera`` (no manifest/scene mix-up)."""
    want = rm.camera_for(camera)
    try:
        return math.isclose(setup["camera_lens_mm"], want["lens_mm"], abs_tol=1e-3) and all(
            math.isclose(a, b, abs_tol=1e-6)
            for a, b in zip(setup["camera_shift"], want["shift"], strict=True)
        )
    except (KeyError, TypeError, ValueError):
        return False


def _resolve(
    window: dict, origin: int, scene: dict, reference: dict
) -> tuple[str, str, str | None]:
    """``(camera, set_ref, glass_ref)`` of one host window, or ``FrameError``."""
    key = (window["start_frame"] - origin, window["end_frame"] - origin)
    setup = scene["setups"].get(scene["beats"].get(key))
    if setup is None:
        raise FrameError(f"no scene.yaml beat covers frames {key[0]}-{key[1]} of the scene")
    camera, set_ref = window.get("camera"), setup.get("set_ref")
    why = _applies(reference, camera, set_ref)
    if why:
        raise FrameError(why)
    if not _optics_match(setup, camera):
        raise FrameError(f"setup {setup.get('id')!r} optics do not match camera {camera!r}")
    return camera, set_ref, setup.get("glass_ref")


def _read_manifest(run: Path) -> tuple[dict, list[dict], dict[str, int], float]:
    """``(manifest, host windows, scene origin frames, fps)``; ``UsageError`` when unusable."""
    path = run / "manifest" / "long_manifest.json"
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        fps = doc["fps_num"] / doc["fps_den"]
        episode, windows = doc["episode"], doc["windows"]
        origins: dict[str, int] = {}
        for w in windows:
            origins.setdefault(w["scene_id"], w["start_frame"])
        hosts = [w for w in windows if w["kind"] == "host"]
        ids = [w["window_id"] for w in hosts]
        ok = (
            fps > 0
            and isinstance(episode, str)
            and _EPISODE_RE.fullmatch(episode)
            and len(set(ids)) == len(ids)
            and all(
                _SCENE_RE.fullmatch(w["scene_id"])
                and type(w["start_frame"]) is int
                and type(w["end_frame"]) is int
                and 0 <= w["start_frame"] < w["end_frame"]
                for w in hosts
            )
        )
    except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError) as exc:
        raise UsageError(f"cannot use {path}: {type(exc).__name__}: {exc}") from None
    if not ok:
        raise UsageError(f"cannot use {path}: invalid fps, episode or host windows")
    if not hosts:
        raise UsageError("manifest has zero host windows")
    return doc, hosts, origins, fps


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_run(run: Path, *, config: Path | None = None, jobs: int = 4) -> dict:
    """Gate every host window of a stage run; ``UsageError`` on unusable input."""
    thresholds, override = load_thresholds(config)
    reference = load_reference()
    run = Path(run)
    doc, hosts, origins, fps = _read_manifest(run)
    video = run / "final" / f"{doc['episode']}_final.mp4"
    if not video.is_file():
        raise UsageError(f"missing video final/{video.name}")
    if not shutil.which("ffmpeg"):
        raise UsageError("ffmpeg not found")
    video_sha = _sha256(video)
    scenes: dict[str, dict | FrameError] = {}
    for sid in {w["scene_id"] for w in hosts}:
        try:
            scenes[sid] = _load_scene(run, sid)
        except FrameError as exc:
            scenes[sid] = exc

    def one(window: dict) -> dict:
        result: dict = {"passed": False, "reasons": [], "frames": []}
        try:
            scene = scenes[window["scene_id"]]
            if isinstance(scene, FrameError):
                raise scene
            camera, set_ref, glass_ref = _resolve(
                window, origins[window["scene_id"]], scene, reference
            )
        except (FrameError, KeyError, TypeError, AttributeError) as exc:
            result["reasons"] = [str(exc)]
            return result
        result.update(camera=camera, set_ref=set_ref, glass_ref=glass_ref)
        for label, n in sample_frames(window["start_frame"], window["end_frame"], fps):
            try:
                source = extract_frame(video, n, fps)
                res = _check_frame(source, camera, set_ref, glass_ref, thresholds)
            except (FrameError, OSError) as exc:
                res = {"passed": False, "reasons": [str(exc)]}
            result["frames"].append({"sample": label, "frame": n, **res})
        result["reasons"] = [
            f"{f['sample']}: {r}" for f in result["frames"] for r in f["reasons"]
        ]  # fmt: skip
        result["passed"] = not result["reasons"]
        return result

    with ThreadPoolExecutor(max_workers=max(jobs, 1)) as pool:
        results = list(pool.map(one, hosts))
    windows = {w["window_id"]: r for w, r in zip(hosts, results, strict=True)}
    failed = [wid for wid, r in windows.items() if not r["passed"]]
    return {
        "passed": not failed,
        "episode": doc["episode"],
        "video_sha256": video_sha,
        "manifest_sha256": doc.get("manifest_sha256"),
        "reasons": [f"{len(failed)} of {len(windows)} host windows failed"] if failed else [],
        "windows": windows,
        "reference": reference,
        "thresholds": thresholds,
        "override": override,
    }


# --- CLI ---------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="slate_stage.qa.look_parity", description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--image", type=Path)
    mode.add_argument("--run", type=Path, metavar="RUN_DIR")
    p.add_argument("--camera", help="with --image")
    p.add_argument("--set-ref", help="with --image")
    p.add_argument("--glass-ref", help="with --image: the setup's glass_ref (masks the glass)")
    p.add_argument("--config", type=Path, help="JSON file overriding thresholds (recorded)")
    p.add_argument("--json", type=Path, metavar="OUT", help="write the report here")
    try:
        args = p.parse_args(argv)
    except SystemExit as exc:
        return 2 if exc.code else 0
    try:
        if args.image:
            if not args.camera or not args.set_ref:
                raise UsageError("--image needs --camera and --set-ref")
            try:
                with Image.open(args.image) as probe:
                    probe.load()
                    frame = probe.copy()
            except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
                raise UsageError(f"cannot read {args.image}: {exc}") from None
            report = check_frames(
                [frame], args.camera, args.set_ref, args.glass_ref, config=args.config
            )
        else:
            if args.camera or args.set_ref or args.glass_ref:
                raise UsageError("--camera, --set-ref and --glass-ref belong to --image")
            report = check_run(args.run, config=args.config)
        code = 0 if report["passed"] else 1
    except UsageError as exc:
        print(f"look_parity: {exc}", file=sys.stderr)
        report, code = {"passed": False, "reasons": [str(exc)]}, 2
    text = json.dumps(report, indent=2) + "\n"
    if args.json:
        try:
            atomic_write_text(args.json, text)
        except OSError as exc:
            print(f"look_parity: cannot write the report: {exc}", file=sys.stderr)
            return 2
    else:
        print(text, end="")
    if args.json and code != 2:
        summary = "PASS" if code == 0 else "FAIL: " + "; ".join(report["reasons"])
        print(f"look_parity {summary}")
    return code


if __name__ == "__main__":
    sys.exit(main())

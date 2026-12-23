"""Look parity gate: a host frame must not be brighter or washed out against the aired EP16 v7.

    python -m slate_stage.qa.look_parity --image F --camera cog_gap --set-ref SET [--glass-ref G]
    python -m slate_stage.qa.look_parity --run RUN_DIR [--json OUT] [--config FILE]

Exit 0 pass, 1 gate failure, 2 input error. Pure Python (Pillow + the ffmpeg binary, no bpy).
Rules, thresholds, camera scoping and the glass rule are documented in ``docs/QA.md``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

import yaml
from PIL import Image, ImageDraw, ImageMath
from pydantic import ValidationError

from slate_stage.camera_program import active_setup, camera_state_at
from slate_stage.qa.ssim import UsageError
from slate_stage.routing import load_matrix
from slate_stage.schema import Scene
from slate_stage.sets import mechanicus_screen_math as msm
from slate_stage.sets import reliquary_math as rm
from slate_stage.sets.chapel_math import BRASS_RIM_SETS
from slate_stage.tools.fsutil import atomic_write_text
from slate_stage.tools.import_long_manifest import ImportErr, validate_manifest

SIZE = (rm.FRAME_W, rm.FRAME_H)
REFERENCE_PATH = Path(__file__).with_name("reference") / "ep16_v7_look.json"
REC709 = (0.2126, 0.7152, 0.0722)
LUMA_ONE = 10_000  # exact luma is an integer: 1/10000 of an 8-bit level
LUMA_WEIGHTS = tuple(round(w * LUMA_ONE) for w in REC709)
LUMA_WHITE = 255 * LUMA_ONE
CLIP_LEVEL = 0.95  # a pixel above this is clipped
DARK_LEVEL = 0.12  # a pixel below this is dark

MAX_MEAN = 0.24
MAX_CLIP_FRACTION = 0.005
MAX_RAIL_P95 = 190  # 0-255
RAIL_STRIP_PX = 8  # width of the vertical strips of the rail box that are measured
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
MAX_NUMBER = 1e12  # no config, manifest or scene number is anywhere near this
MAX_FPS = 1000
DECODE_TIMEOUT_S = 1800
_SHOWINFO_CONFIG_RE = re.compile(r"config in time_base: (\d+/\d+), frame_rate: (\d+/\d+)")
_SHOWINFO_FRAME_RE = re.compile(r"\[Parsed_showinfo\S* @ \S+\] \[info\] n: *(\d+) pts: *(\S+)")


class FrameError(ValueError):
    """One frame cannot be measured (the gate fails)."""


def _check_numbers(value: object, where: str) -> None:
    """``UsageError`` on a NaN, infinite or absurdly large number anywhere in ``value``."""
    if isinstance(value, dict):
        for key, item in value.items():
            _check_numbers(item, f"{where}.{key}")
    elif isinstance(value, list | tuple):
        for i, item in enumerate(value):
            _check_numbers(item, f"{where}[{i}]")
    elif isinstance(value, int | float) and not -MAX_NUMBER <= value <= MAX_NUMBER:
        raise UsageError(f"{where} is not a usable number (must be finite and below 1e12)")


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
    """8-bit Rec.709 luma of the (gamma-encoded) RGB values: for reported values, not limits."""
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


def _exact_luma(rgb: Image.Image) -> Image.Image:
    """32-bit integer luma in 1/10000 of an 8-bit level (no rounding)."""
    r, g, b = rgb.split()
    wr, wg, wb = LUMA_WEIGHTS
    return ImageMath.lambda_eval(
        lambda a: a["r"] * wr + a["g"] * wg + a["b"] * wb, r=r, g=g, b=b
    )  # fmt: skip


def _exact_stats(rgb: Image.Image, luma: Image.Image, mask: Image.Image | None) -> dict:
    """The gated whole-frame statistics, from integer sums and counts."""
    hist = rgb.histogram(mask)
    total = sum(hist[:256])
    level_sum = sum(
        weight * level * count
        for c, weight in enumerate(LUMA_WEIGHTS)
        for level, count in enumerate(hist[c * 256 : (c + 1) * 256])
    )

    def share(test) -> float:
        hits = ImageMath.lambda_eval(lambda a: test(a["y"]), y=luma).convert("L")
        return hits.histogram(mask)[1] / total

    clip, dark = round(CLIP_LEVEL * LUMA_WHITE), round(DARK_LEVEL * LUMA_WHITE)
    return {
        "mean": level_sum / (total * LUMA_WHITE),
        "clip_fraction": share(lambda y: y > clip),
        "dark_fraction": share(lambda y: y < dark),
    }


def _strip_p95(luma: Image.Image) -> float:
    """Largest nearest-rank 95th percentile of any ``RAIL_STRIP_PX``-wide vertical strip, 0-255.

    The strip slides by 1px; a narrower image is measured whole.
    """
    values = memoryview(luma.tobytes()).cast("i").tolist()
    width, height = luma.size
    strip = min(RAIL_STRIP_PX, width)
    columns = [values[x::width] for x in range(width)]
    rank = (95 * strip * height + 99) // 100 - 1
    return (
        max(
            sorted(v for column in columns[x : x + strip] for v in column)[rank]
            for x in range(width - strip + 1)
        )
        / LUMA_ONE
    )


def _glass_problem(glass_ref: object) -> str | None:
    """Reason why ``glass_ref`` cannot switch the glass rule, else ``None``."""
    if glass_ref is None or (isinstance(glass_ref, str) and glass_ref.strip()):
        return None
    return f"glass_ref must be a non-empty string or null, got {glass_ref!r}"


def frame_stats(
    frame: Image.Image, camera: str, set_ref: str, glass_ref: str | None = None
) -> dict:
    """Luma stats of one 1920x1080 frame, plus ``rail_p95`` where the set has a rim rail.

    With a ``glass_ref`` the emissive CRT card is not part of the look: the on-screen glass rect
    is left out of every statistic except the rail. Gated values are exact; p50 and p90 are
    8-bit levels.
    """
    if frame.size != SIZE:
        raise FrameError(f"frame is {frame.width}x{frame.height}, expected {SIZE[0]}x{SIZE[1]}")
    if camera not in rm.BOXES:
        raise FrameError(f"unknown camera {camera!r}")
    problem = _glass_problem(glass_ref)
    if problem:
        raise FrameError(problem)
    rgb = frame.convert("RGB")
    luma = _exact_luma(rgb)
    mask = None
    excluded = glass_box(camera, set_ref) if glass_ref else None
    if excluded:
        mask = Image.new("L", SIZE, 255)
        x0, y0, x1, y1 = excluded
        ImageDraw.Draw(mask).rectangle((x0, y0, x1 - 1, y1 - 1), fill=0)
    out = stats_from_histogram(luma_image(rgb).histogram(mask))
    out.update(_exact_stats(rgb, luma, mask))
    out["glass_excluded"] = list(excluded) if excluded else None
    box = rail_box(camera) if set_ref in BRASS_RIM_SETS else None
    out["rail_p95"] = _strip_p95(luma.crop(box)) if box else None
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
    except (OSError, ValueError, RecursionError) as exc:
        raise UsageError(f"cannot read config {config}: {exc}") from None
    if not isinstance(doc, dict) or not doc:
        raise UsageError("config must be a non-empty JSON object")
    unknown = sorted(set(doc) - set(values))
    if unknown:
        raise UsageError(f"unknown config keys {unknown}; allowed: {sorted(values)}")
    for key, value in doc.items():
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise UsageError(f"config {key} must be a number")
        _check_numbers(value, f"config {key}")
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
        out.append(f"mean {stats['mean']:.6g} > {t['max_mean']}")
    if not stats["clip_fraction"] <= t["max_clip_fraction"]:
        out.append(f"clip {stats['clip_fraction']:.6g} > {t['max_clip_fraction']}")
    dark = stats["dark_fraction"]
    if not dark <= t["max_dark_fraction"]:
        out.append(f"dark {dark:.6g} > {t['max_dark_fraction']}")
    if not dark >= t["min_dark_fraction"]:
        out.append(f"dark {dark:.6g} < {t['min_dark_fraction']}")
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
    problem = _glass_problem(glass_ref)
    if problem:
        why, glass_ref = why or problem, repr(glass_ref)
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
    """``(label, absolute frame)`` for the opening, middle and end of window ``[start, end)``.

    The three frames are distinct in every window of three frames or more.
    """
    n = end - start
    inset = min(round(SAMPLE_INSET_S * fps), max((n + 1) // 2 - 2, 0))
    return [("opening", start + inset), ("middle", start + n // 2), ("end", end - 1 - inset)]


def _select_expression(frames: list[int]) -> str:
    """``select`` expression for the frame indices; a balanced tree (ffmpeg limits the depth)."""
    if len(frames) == 1:
        return f"eq(n,{frames[0]})"
    half = len(frames) // 2
    return f"({_select_expression(frames[:half])}+{_select_expression(frames[half:])})"


def _read_ppm(stream) -> Image.Image | None:
    """Next binary PPM of ffmpeg's image pipe, ``None`` at the end."""
    if not stream.readline().startswith(b"P6"):
        return None
    try:
        width, height = map(int, stream.readline().split())
        stream.readline()  # maximum value
        return Image.frombytes("RGB", (width, height), stream.read(width * height * 3))
    except ValueError as exc:
        raise FrameError(f"broken image from ffmpeg: {exc}") from None


def _check_timeline(log: str, fps: Fraction, total_frames: int | None) -> None:
    """``FrameError`` unless ``showinfo`` saw a constant ``fps`` (and ``total_frames`` frames)."""
    config = _SHOWINFO_CONFIG_RE.search(log)
    if not config:
        raise FrameError("cannot read the video frame rate")
    time_base, rate = config.groups()
    if rate.endswith("/0") or Fraction(rate) != fps:
        raise FrameError(f"video frame rate {rate} is not the expected {fps}")
    seen = _SHOWINFO_FRAME_RE.findall(log)
    if total_frames is not None and len(seen) != total_frames:
        raise FrameError(f"video has {len(seen)} decoded frames, the manifest {total_frames}")
    ticks = 1 / (fps * Fraction(time_base))  # per frame
    try:
        times = [int(pts) for _, pts in seen]
    except ValueError:
        raise FrameError("video frame rate is unknown: a frame has no timestamp") from None
    for n, pts in enumerate(times):
        # one tick of slack: the time base of some containers cannot hold the exact time
        if abs(pts - times[0] - n * ticks) > (0 if ticks.denominator == 1 else 1):
            raise FrameError(f"video frame rate is not a constant {fps}: frame {n} is off")


def decode_frames(
    video: Path, frames: list[int], fps: float | Fraction, total_frames: int | None = None
) -> Iterator[tuple[int, Image.Image]]:
    """Yield ``(index, image)`` for the ascending decoded-frame indices ``frames`` (BT.709 matrix).

    One decode pass, no seeking. With ``total_frames`` the whole video is decoded and must hold
    exactly that many frames; without it decoding stops at the last wanted frame. The frame rate
    must be ``fps`` and constant. A violation raises ``FrameError`` at the END of the iteration:
    trust the images only once the iterator is exhausted.
    """
    filters = (
        f"showinfo=checksum=0,select='{_select_expression(frames)}',"
        "scale=in_color_matrix=bt709,format=rgb24"
    )
    argv = [
        "ffmpeg", "-hide_banner", "-nostats", "-nostdin", "-v", "level+info", "-i", str(video),
        "-map", "0:v:0", "-vf", filters, "-fps_mode", "passthrough",
        *([] if total_frames is not None else ["-frames:v", str(len(frames))]),
        "-f", "image2pipe", "-c:v", "ppm", "-",
    ]  # fmt: skip
    with tempfile.TemporaryFile() as log_file:
        try:
            proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=log_file)  # noqa: S603
        except OSError as exc:
            raise FrameError(f"ffmpeg: {exc}") from None
        timer = threading.Timer(DECODE_TIMEOUT_S, proc.kill)
        timer.start()
        got = 0
        try:
            while (image := _read_ppm(proc.stdout)) is not None:
                if got == len(frames):
                    raise FrameError("ffmpeg returned more frames than selected")
                yield frames[got], image
                got += 1
            code = proc.wait()
        finally:
            timer.cancel()
            proc.kill()
            proc.stdout.close()
            proc.wait()
        log_file.seek(0)
        log = log_file.read().decode(errors="replace")
    if code:
        errors = [line for line in log.splitlines() if "[error]" in line or "[fatal]" in line]
        raise FrameError(f"cannot decode {video.name} (ffmpeg rc {code}) {' '.join(errors)[-200:]}")
    _check_timeline(log, Fraction(fps).limit_denominator(1_000_000), total_frames)
    if got != len(frames):
        raise FrameError(f"no frame {frames[got]} in {video.name}")


def extract_frame(video: Path, frame: int, fps: float) -> Image.Image:
    """Decoded frame number ``frame`` of ``video``, which must run at ``fps`` (BT.709 matrix)."""
    ((_, image),) = decode_frames(Path(video), [frame], fps)
    return image


def _load_scene(run: Path, scene_id: str) -> Scene:
    """The validated scene; ``UsageError`` on unusable numbers, ``FrameError`` on the rest."""
    name = f"stage_scenes/{scene_id}/scene.yaml"
    try:
        doc = yaml.safe_load((run / name).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise FrameError(f"cannot read {name}: {type(exc).__name__}") from None
    except (ValueError, RecursionError) as exc:  # e.g. an integer with too many digits
        raise UsageError(f"cannot use {name}: {exc}") from None
    _check_numbers(doc, name)
    try:
        scene = Scene.model_validate(doc)
    except ValidationError as exc:
        first = exc.errors()[0]
        where = ".".join(map(str, first["loc"]))
        raise FrameError(f"cannot use {name}: {where}: {first['msg']}") from None
    _check_numbers(scene.model_dump(), name)  # again: numbers may have been quoted strings
    return scene


def _framing_problem(scene: Scene, t: float, camera: str) -> str | None:
    """How the effective camera at ``t`` differs from the calibrated ``camera``, else ``None``."""
    want, got = rm.camera_for(camera), camera_state_at(scene, t)
    for name, have, expected, tolerance in (
        ("position", got.position, want["position"], 1e-6),
        ("rotation", got.rotation, want["rotation"], 1e-6),
        ("lens", (got.lens_mm,), (want["lens_mm"],), 1e-3),
        ("shift", got.shift, want["shift"], 1e-6),
    ):
        if not all(
            math.isclose(a, b, rel_tol=0, abs_tol=tolerance)
            for a, b in zip(have, expected, strict=True)
        ):
            return f"{name} {tuple(have)} does not match camera {camera!r} {tuple(expected)}"
    return None


def _resolve(
    window: dict, origin: int, scene: Scene, reference: dict, fps: Fraction, frames: list[int]
) -> tuple[str, str, str | None]:
    """``(camera, set_ref, glass_ref)`` of one host window, or ``FrameError``.

    The effective setup is checked at the render timestamp of each of the absolute ``frames``
    to be scored, and must be the same one at all of them.
    """
    if scene.meta.fps != fps:
        raise FrameError(f"scene.yaml fps {scene.meta.fps} is not the manifest's {fps}")
    start, end = window["start_frame"] - origin, window["end_frame"] - origin
    beat = next((b for b in scene.beats if (b.frame_start, b.frame_end) == (start, end)), None)
    if beat is None:
        raise FrameError(f"no scene.yaml beat covers frames {start}-{end} of the scene")
    # Half a frame of slack on both sides: a move that ends on a cut still owns the first frame.
    first, last = (start - 0.5) / fps, (end - 0.5) / fps
    for move in scene.camera_moves:
        if move.t_start <= last and move.t_end >= first:
            raise FrameError(f"camera move {move.id!r} is active in the window")
    camera = window.get("camera")
    setup = None
    for n in sorted(set(frames)):
        # the renderer's time of a scene frame (blender/director.py keyframe_camera), bit for bit
        t = (n - origin) / scene.meta.fps
        shown = active_setup(scene, t)
        where = f"beat {beat.id!r}: frame {n}"
        if shown is None:
            raise FrameError(f"{where} has no setup")
        expected = beat.setup_id or (setup.id if setup else shown.id)
        if shown.id != expected:
            raise FrameError(f"{where} renders setup {shown.id!r}, not {expected!r}")
        setup = shown
        why = (
            _applies(reference, camera, setup.set_ref)
            or _glass_problem(setup.glass_ref)
            or _framing_problem(scene, t, camera)
        )
        if why:
            raise FrameError(f"setup {setup.id!r}: {why}")
    return camera, setup.set_ref, setup.glass_ref


def _route_problem(window: dict, matrix: dict) -> str | None:
    """``"field: reason"`` where a window contradicts the routing matrix, else ``None``."""
    for field in ("setup", "kind", "camera", "route"):
        if field not in window:
            return f"{field}: missing {field}"
    setup = window["setup"]
    spec = matrix["setups"].get(setup) if isinstance(setup, str) else None
    if spec is None:
        return f"setup: unknown setup {setup!r}"
    controls = window.get("controls")
    if controls is not None and not isinstance(controls, dict):
        return "controls: must be an object"
    want = {key: spec[key] for key in ("kind", "camera", "route")}
    if spec["kind"] == "host" and (controls or {}).get("curse"):
        want["route"] = matrix["censor"]["route"]
    for field, expected in want.items():
        if window[field] != expected:
            return f"{field}: {window[field]!r}, but setup {setup!r} requires {expected!r}"
    return None


def _read_manifest(run: Path) -> tuple[dict, list[dict], dict[str, int], Fraction]:
    """``(manifest, host windows, scene origin frames, fps)``; ``UsageError`` when unusable.

    The whole manifest is validated (structure, digest, contiguous windows, every window against
    the routing matrix) before any window is picked by ``kind``.
    """
    path = run / "manifest" / "long_manifest.json"
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        _check_numbers(doc, "manifest")
        validate_manifest(doc)
        windows = doc["windows"]
        fps = Fraction(doc["fps_num"], doc["fps_den"])
        if fps > MAX_FPS:
            raise UsageError(f"cannot use {path}: fps {fps} is above {MAX_FPS}")
        if not (isinstance(doc["episode"], str) and _EPISODE_RE.fullmatch(doc["episode"])):
            raise UsageError(f"cannot use {path}: invalid episode")
        origins: dict[str, int] = {}
        for w in windows:
            wid = w["window_id"]
            problem = _route_problem(w, load_matrix())
            if problem:
                raise UsageError(f"cannot use {path}: {wid}: {problem}")
            if type(w["start_frame"]) is not int or type(w["end_frame"]) is not int:
                raise UsageError(f"cannot use {path}: {wid}: frames must be integers")
            if not _SCENE_RE.fullmatch(w["scene_id"]):
                raise UsageError(f"cannot use {path}: {wid}: invalid scene_id")
            origins.setdefault(w["scene_id"], w["start_frame"])
    except ImportErr as exc:
        raise UsageError(f"cannot use {path}: {exc}") from None
    except (
        OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError
    ) as exc:  # fmt: skip
        raise UsageError(f"cannot use {path}: {type(exc).__name__}: {exc}") from None
    hosts = [w for w in windows if w["kind"] == "host"]
    if not hosts:
        raise UsageError("manifest has zero host windows")
    return doc, hosts, origins, fps


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _measure(video: Path, wanted: dict[int, tuple], fps: Fraction, total: int, jobs: int) -> dict:
    """``{frame: result}`` of the ``wanted`` ``{frame: _check_frame arguments}``, in one decode."""
    results: dict[int, Future] = {}
    slots = threading.Semaphore(2 * jobs)  # bounds the decoded frames held in memory
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for n, image in decode_frames(video, sorted(wanted), fps, total):
            slots.acquire()
            results[n] = pool.submit(_check_frame, image, *wanted[n])
            results[n].add_done_callback(lambda _: slots.release())
    return {n: future.result() for n, future in results.items()}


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
    scenes: dict[str, Scene | FrameError] = {}
    for sid in {w["scene_id"] for w in hosts}:
        try:
            scenes[sid] = _load_scene(run, sid)
        except FrameError as exc:
            scenes[sid] = exc

    windows: dict[str, dict] = {}
    samples: dict[str, list[tuple[str, int]]] = {}
    wanted: dict[int, tuple] = {}
    for w in hosts:
        wid, scene = w["window_id"], scenes[w["scene_id"]]
        windows[wid] = result = {"passed": False, "reasons": [], "frames": []}
        try:
            if isinstance(scene, FrameError):
                raise scene
            labelled = sample_frames(w["start_frame"], w["end_frame"], float(fps))
            camera, set_ref, glass_ref = _resolve(
                w, origins[w["scene_id"]], scene, reference, fps, [n for _, n in labelled]
            )  # fmt: skip
        except FrameError as exc:
            result["reasons"] = [str(exc)]
            continue
        result.update(camera=camera, set_ref=set_ref, glass_ref=glass_ref)
        samples[wid] = labelled
        wanted.update({n: (camera, set_ref, glass_ref, thresholds) for _, n in labelled})

    measured, problem = {}, None
    if wanted:
        try:
            measured = _measure(video, wanted, fps, doc["total_frames"], max(jobs, 1))
        except FrameError as exc:
            problem = str(exc)  # nothing decoded from this video can be trusted
    for wid, labelled in samples.items():
        result = windows[wid]
        if problem is None:
            result["frames"] = [{"sample": s, "frame": n, **measured[n]} for s, n in labelled]
            result["reasons"] = [
                f"{f['sample']}: {r}" for f in result["frames"] for r in f["reasons"]
            ]
        else:
            result["reasons"] = [problem]
        result["passed"] = not result["reasons"]
    failed = [wid for wid, r in windows.items() if not r["passed"]]
    return {
        "passed": not failed,
        "episode": doc["episode"],
        "video_sha256": video_sha,
        "manifest_sha256": doc["manifest_sha256"],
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
        text = json.dumps(report, indent=2) + "\n"
    except Exception as exc:  # whatever happened, an earlier green receipt must not survive
        why = str(exc) if isinstance(exc, UsageError) else f"{type(exc).__name__}: {exc}"
        print(f"look_parity: {why}", file=sys.stderr)
        report, code = {"passed": False, "reasons": [why]}, 2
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

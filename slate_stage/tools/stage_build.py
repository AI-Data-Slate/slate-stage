"""Build a scene on the media-run pool: shot jobs on mbp/gaming/felix/squig, staged, resumable.

    python -m slate_stage.tools.stage_build --scene scenes/ep09_s02.yaml --out out/ep09
        [--target HOST[+HOST...]|colab] [--profile show] [--resolution WxH] (mbp,gaming,felix,squig)
        [--dry-run] [--resume] [--jobs N] [--repo .]
    python -m slate_stage.tools.stage_build --merge-qa OUT_DIR [--json PATH]

The control host only talks to ``media-run run --target <host> --dir <repo>`` (see ``dispatch``).
Shots are the setup segments of the scene's resolved camera, laid on one global sample timeline
(``transitions``: a cut is where the rendered pose or owning setup jumps, mapped to the first
sample at or after it), so a job never straddles a set/cast change and same-setup beats stay
together. Each shot renders into ``<out>/.stage/shot_N`` and is renamed to
``<out>/shots/shot_N`` only after the host reported success and the complete canonical frame
sequence verifies, so a failed shot never touches a prior valid output. ``--resume`` skips shots
whose ``.receipt.json`` matches the plan *and* the effective render inputs (scene, Glass, cues,
performance, profile, resolution) and whose frames still verify.

Audio is not a step of this tool (``--no-audio`` is accepted for compatibility and changes
nothing); ``short_scene`` writes an empty ``performance.json`` that a separate audio step fills.

Exit 0 ok, 1 render/QA failure, 2 bad input or budget refusal (nothing dispatched).
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import NotRequired

from slate_stage import budget
from slate_stage.qa.png_integrity import verify_png_sequence
from slate_stage.sets import mechanicus_screen_math
from slate_stage.tools import dispatch
from slate_stage.tools.fsutil import atomic_write_text

MAX_SCENE_S = 86_400.0  # a scene longer than a day is a typo, not a render
MAX_FRAMES = 2_000_000
HOSTS = ("mbp", "gaming", "felix", "squig")
# felix (M4) is weighted as a slow overflow host. The weight favors other hosts but caps nothing:
# with enough work queued on them, LPT can still give felix a long shot.
HOST_SEC_PER_FRAME = {"mbp": 0.23, "gaming": 0.34, "felix": 0.50, "squig": 0.23}
COLAB_CU_PER_FRAME = 0.002  # planning estimate only; colab is dry-run/mocked in this repo
# Same contract as slice_render.SYNC_FILES: render_scene.py imports bench/batch.py and the set,
# rig and Glass art live under cache/. Entries missing from the checkout are not synced.
SYNC_FILES = [
    "slate_stage", "blender", "tools", "bench", "assets", "scenes",
    "cache/set_art", "cache/rig_art", "cache/slice_glass",
]  # fmt: skip
RECEIPT = ".receipt.json"
BLENDER_VERSION_PIN = "5.3"  # recorded in every shot digest; never probes a local Blender
ABSENT = "<absent>"
# Same names as ``blender/sets/registry.PROCEDURAL_SETS`` (that module imports bpy-side code).
PROCEDURAL_SETS = frozenset(mechanicus_screen_math.SET_REF_VARIANTS)
# Sets that reuse another set's staged art (``registry.ART_REF_BY_SET``, portrait excluded).
ART_REF_BY_SET = {"reliquary_mechanicus_v1": "reliquary_v1"}
# Production renderer / rig / set / perform / layout sources a shot render executes. QA-only
# modules (perform_continuity, measure_monocle) are deliberately not listed.
RENDERER_FILES = sorted([
    *(f"blender/{n}.py" for n in ("camera_rig", "director", "ops_perform", "profiles", "staging")),
    *(f"blender/rigs/{n}.py" for n in (
        "__init__", "cards", "ferrum", "nine", "nine_watch", "poses", "registry",
    )),
    *(f"blender/sets/{n}.py" for n in (
        "__init__", "atmosphere", "crt_glass", "mechanicus_screen", "post", "primus", "registry",
        "reliquary", "reliquary_mechanicus", "reliquary_portrait",
    )),
    *(f"slate_stage/perform/{n}.py" for n in ("actors", "channels", "curves")),
    *(f"slate_stage/rigs/{n}.py" for n in (
        "ferrum_layout", "jaw_cut", "manifest", "nine_layout", "nine_scroll",
        "nine_watch_clearance", "nine_watch_layout", "paths", "pose_specs", "poses",
    )),
    *(f"slate_stage/sets/{n}.py" for n in (
        "atmosphere_math", "look_math", "manifest", "mechanicus_screen_math", "primus_hud",
        "primus_math", "reliquary_math",
    )),
    "slate_stage/camera_program.py",
    "slate_stage/transitions.py",
])  # fmt: skip
FRESH_SLACK_S = 120.0  # clock-skew allowance for frames pulled back from a worker
WALL_SEMANTICS = "blender_wall_s = sum of per-shot render subprocess durations (CPU-seconds-like)"
_FRAME_NAME_RE = re.compile(r"preview(\d{4})\.png", re.ASCII)


class StageJob(dispatch.Job):
    beat_id: str
    setup_id: str
    final_rel: str
    start_frame: NotRequired[int]
    end_frame: NotRequired[int]
    beat_ids: NotRequired[list[str]]


class BuildError(Exception):
    def __init__(self, msg: str, code: int = 1):
        super().__init__(msg)
        self.code = code


def parse_target(target: str) -> list[str]:
    parts = [p for p in target.split("+") if p]
    if parts == ["colab"]:
        return ["colab"]
    if not parts or any(p not in HOSTS for p in parts) or len(set(parts)) != len(parts):
        raise BuildError(
            f"bad --target {target!r}: want {', '.join(HOSTS)} (joined with '+') or colab", 2
        )
    return sorted(parts, key=lambda p: p == "felix")  # overflow host last, others as given


def parse_resolution(text: str | None, default: tuple[int, int]) -> tuple[int, int]:
    if not text:
        return default
    try:
        w, h = (int(v) for v in text.lower().split("x"))
    except ValueError:
        raise BuildError(f"bad --resolution {text!r}: want WxH", 2) from None
    if w < 2 or h < 2:
        raise BuildError(f"bad --resolution {text!r}", 2)
    return w, h


# --- path confinement --------------------------------------------------------------------------

# media-run and ssh put these paths into command lines for POSIX, PowerShell and cmd shells.
_SHELL_SAFE_RE = re.compile(r"[\w .+@=,/-]+")


def check_shell_safe(paths) -> None:
    """Refuse any path carrying shell syntax before it can reach a worker."""
    for p in paths:
        if not _SHELL_SAFE_RE.fullmatch(str(p)):
            raise BuildError(
                f"path {str(p)!r} is unsafe for remote shells: "
                "use letters, digits, space and _.+@=,/- only",
                2,
            )


def confine(repo: Path, p: Path | str, what: str) -> str:
    """Repo-relative form of ``p``: no ``..``, inside ``repo`` and no symlink on the way down."""
    q = Path(p)
    full = q if q.is_absolute() else repo / q
    if ".." in full.parts:
        raise BuildError(f"{what} {str(p)!r}: '..' is not allowed", 2)
    full = Path(os.path.normpath(full))
    try:
        rel = full.relative_to(repo)
    except ValueError:
        raise BuildError(f"{what} {str(p)!r} is not under the repo {repo}", 2) from None
    cur = repo
    for part in rel.parts:
        cur = cur / part
        if cur.is_symlink():
            raise BuildError(f"{what} {str(p)!r}: {cur} is a symlink", 2)
    return rel.as_posix()


# --- planning ----------------------------------------------------------------------------------


def check_times(scene) -> None:
    """Every scene time and the fps must be a finite, representable, bounded number.

    Run before anything samples the timeline: ``inf``/``nan`` or an astronomically large value
    would otherwise surface as an uncaught OverflowError deep in the planner.
    """

    def ok(v) -> bool:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return False
        try:
            f = float(v)
        except OverflowError:
            return False
        return math.isfinite(f) and 0 <= f <= MAX_SCENE_S

    fps = scene.meta.fps
    if isinstance(fps, bool) or not isinstance(fps, (int, float)) or not (0 < fps <= 1000):
        raise BuildError(f"bad fps {fps!r}", 2)
    items = [(f"beat {b.id}", b.t_start, b.t_end) for b in scene.beats]
    items += [(f"camera move {i}", m.t_start, m.t_end)
              for i, m in enumerate(getattr(scene, "camera_moves", []))]  # fmt: skip
    for what, t0, t1 in items:
        if not (ok(t0) and ok(t1)):
            raise BuildError(f"{what}: times must be finite and within 0..{MAX_SCENE_S:.0f} s", 2)


def plan_shots(scene, out_rel: str, run_id: str = "") -> list[StageJob]:
    """Setup segments on one global sample timeline starting at t=0 (leading gaps included).

    A shot boundary is wherever the render must restart: the resolved camera's cuts
    (``transitions.camera_cuts`` mapped with ``cut_sample_index``) *and* any sample whose owning
    setup differs from the previous sample's (a smooth camera-move arrival is deliberately not
    a cut, but the director fixes set, cast marks and Glass at a job's start). Simultaneous or
    overlapping beats just share a segment. The frame count is the number of samples before the
    scene end (``first_sample_index``), so ``sum(frames)`` is the whole scene.

    ``run_id`` isolates this run's staging directories (``.stage/<run_id>/shot_N``): anything
    found there was produced by this run, never by an earlier one (locally or on a worker).
    """
    from slate_stage.camera_program import active_setup
    from slate_stage.transitions import camera_cuts, cut_sample_index, first_sample_index

    beats = list(scene.beats)
    if not beats:
        raise BuildError("scene has no beats", 2)
    check_times(scene)
    fps = scene.meta.fps
    if all(b.frame_start is not None for b in beats):
        return _plan_framed(scene, out_rel, run_id)
    ends = [b.t_end for b in beats] + [m.t_end for m in getattr(scene, "camera_moves", [])]
    nf = first_sample_index(max(ends), fps)
    if nf < 1:
        raise BuildError("scene has no frames", 2)
    if nf > MAX_FRAMES:
        raise BuildError(f"scene is {nf} frames; the limit is {MAX_FRAMES}", 2)
    starts = {0}
    for cut in camera_cuts(scene):
        n = cut_sample_index(scene, cut, fps)
        if 0 < n < nf:
            starts.add(n)
    prev = None
    for n in range(nf):
        o = active_setup(scene, n / fps)
        oid = o.id if o is not None else ""
        if n and oid != prev:
            starts.add(n)
        prev = oid
    order = sorted(starts)
    stage_root = f"{out_rel}/.stage/{run_id}" if run_id else f"{out_rel}/.stage"
    shots: list[StageJob] = []
    for i, n0 in enumerate(order, 1):
        n1 = order[i] if i < len(order) else nf
        t0 = n0 / fps
        owner = active_setup(scene, t0)
        beat = next((b for b in beats if b.t_start <= t0 + 1e-9 < b.t_end), None)
        hits = [b.id for b in beats if b.t_start < n1 / fps - 1e-9 and b.t_end > t0 + 1e-9]
        shots.append({
            "shot": i, "beat_id": beat.id if beat else "",
            "setup_id": owner.id if owner is not None else "",
            "frames": n1 - n0, "t_start": float(t0),
            "rel_dir": f"{stage_root}/shot_{i}",
            "final_rel": f"{out_rel}/shots/shot_{i}",
            "start_frame": n0, "end_frame": n1, "beat_ids": hits,
        })  # fmt: skip
    return shots


def _plan_framed(scene, out_rel: str, run_id: str) -> list[StageJob]:
    """Shots of a long-manifest scene: only covered beat intervals, never retained gaps.

    A new shot opens at a retained gap, a change of owning setup (camera or Glass) or a camera
    cut; consecutive same-setup beats share one shot. ``frames``/``start_frame`` are scene-frame
    exact, so ``route_plan``/assembly can bind shots by ``(shot, start_frame, frames)``.
    """
    from slate_stage.camera_program import active_setup
    from slate_stage.transitions import camera_cuts, cut_sample_index

    fps = scene.meta.fps
    beats = sorted(scene.beats, key=lambda b: (b.frame_start, b.frame_end))
    if max(b.frame_end for b in beats) > MAX_FRAMES:
        raise BuildError(f"scene is over the {MAX_FRAMES} frame limit", 2)
    cut_frames = {cut_sample_index(scene, c, fps) for c in camera_cuts(scene)}
    spans: list[list] = []  # [start, end, setup_id, [beats]]
    for b in beats:
        owner = active_setup(scene, b.t_start)
        sid = owner.id if owner is not None else ""
        last = spans[-1] if spans else None
        if last is None or b.frame_start > last[1] or sid != last[2] or b.frame_start in cut_frames:
            spans.append([b.frame_start, b.frame_end, sid, [b]])
        else:
            last[1] = max(last[1], b.frame_end)
            last[3].append(b)
    stage_root = f"{out_rel}/.stage/{run_id}" if run_id else f"{out_rel}/.stage"
    shots: list[StageJob] = []
    for i, (f0, f1, sid, members) in enumerate(spans, 1):
        shots.append({
            "shot": i, "beat_id": members[0].id, "setup_id": sid,
            "frames": f1 - f0, "t_start": float(f0 / fps),
            "rel_dir": f"{stage_root}/shot_{i}", "final_rel": f"{out_rel}/shots/shot_{i}",
            "start_frame": f0, "end_frame": f1, "beat_ids": [m.id for m in members],
        })  # fmt: skip
    return shots


# --- argv / sync -------------------------------------------------------------------------------


PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _check_format(path: Path, kind: str | None, what: str, ref: str) -> None:
    """Content/format gate so an unrelated checkout file can never ride the sync list."""
    if kind is None:
        return
    if kind == "png":
        if path.suffix.lower() != ".png":
            raise BuildError(f"{what} {ref!r}: expected a .png file", 2)
        with path.open("rb") as fh:
            head = fh.read(len(PNG_MAGIC))
        if head != PNG_MAGIC:
            raise BuildError(f"{what} {ref!r}: not a PNG (bad signature)", 2)
    elif kind == "json":
        if path.suffix.lower() != ".json":
            raise BuildError(f"{what} {ref!r}: expected a .json file", 2)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise BuildError(f"{what} {ref!r}: not valid JSON ({exc})", 2) from exc
        if not isinstance(data, (dict, list)):
            raise BuildError(f"{what} {ref!r}: JSON must be an object or array", 2)


def _input_file(repo: Path, ref: str, base: Path, what: str, kind: str | None = None) -> Path:
    """A scene-referenced input: confined, a regular non-symlink file of the expected ``kind``."""
    p = Path(ref)
    full = Path(os.path.normpath(p if p.is_absolute() else base / p))
    rel = confine(repo, full, what)  # raises when outside the repo or behind a symlink
    path = repo / rel
    if not path.is_file():
        raise BuildError(f"{what} {ref!r}: not a regular file in the repo ({rel})", 2)
    _check_format(path, kind, what, ref)
    return path


def input_files(repo: Path, scene_file: Path, scene) -> list[Path]:
    """Scene-specific inputs a render reads: the scene, its Glass PNGs, cues and performance.

    ``performance.json`` is resolved exactly as the renderer does: beside ``cues_ref`` (not
    beside the scene). Every entry is a confined regular file; a missing or escaping reference
    is an error (the renderer would otherwise silently drop the Glass or the performance).
    """
    files = [scene_file]
    for s in getattr(scene, "setups", []):
        if s.glass_ref:
            files.append(_input_file(repo, s.glass_ref, repo, f"setup {s.id} glass_ref", "png"))
    audio = getattr(scene, "audio", None)
    if audio is not None and getattr(audio, "cues_ref", None):
        cues = _input_file(repo, audio.cues_ref, scene_file.parent, "audio.cues_ref", "json")
        files.append(cues)
        perf = cues.parent / "performance.json"
        if perf.exists() or perf.is_symlink():
            files.append(_input_file(repo, str(perf), repo, "performance.json", "json"))
    seen: set[Path] = set()
    return [f for f in files if not (f in seen or seen.add(f))]


def sync_list(repo: Path, extra: list[Path] | None = None) -> list[str]:
    out: list[str] = []
    rels = [e.resolve().relative_to(repo).as_posix() for e in extra or []]
    for item in [*SYNC_FILES, *rels]:
        if item not in out and (repo / item).exists():
            out.append(item)
    return out


def render_cmd(
    host: str, job: StageJob, scene_rel: str, profile: str, res: tuple[int, int]
) -> list:
    return [
        "python", "tools/render_scene.py", host, scene_rel, job["rel_dir"],
        "--start", dispatch.start_of(job), "--frames", str(job["frames"]),
        "--profile", profile, "--resolution", f"{res[0]}x{res[1]}",
    ]  # fmt: skip


def job_argv(
    host: str,
    job: StageJob,
    repo: Path,
    scene_rel: str,
    profile: str,
    res,
    media_run=None,
    sync=None,
) -> list[str]:
    flags = dispatch.render_flags(host, job, sync=SYNC_FILES if sync is None else sync)
    cmd = render_cmd(host, job, scene_rel, profile, res)
    return dispatch.media_argv(host, repo, *flags, cmd=cmd, media_run=media_run)


def preflight_sites(runner: Callable, hosts: list[str], repo: Path, media_run=None) -> None:
    """Prepare Blender's site-packages once per host (``render_scene.py --site-only``)."""
    for host in hosts:
        cmd = ["python", "tools/render_scene.py", host, "--site-only"]
        argv = dispatch.media_argv(
            host, repo, "--sync", "tools", "--sync", "bench", cmd=cmd, media_run=media_run
        )
        res = runner(argv, capture_output=True, text=True)
        if res.returncode != 0:
            raise BuildError(
                f"site preflight failed on {host}: {getattr(res, 'stderr', '') or res.returncode}",
                2,
            )


# --- receipts / frames -------------------------------------------------------------------------


def inputs_digest(repo: Path, scene_file: Path, scene, profile: str, res) -> str:
    """Hash of everything a render depends on besides the job's own frames/start."""
    h = hashlib.sha256()
    h.update(json.dumps([profile, list(res), scene.meta.fps]).encode())
    for p in input_files(repo, scene_file, scene):
        h.update(b"\0" + p.relative_to(repo).as_posix().encode() + b"\0")
        try:
            h.update(p.read_bytes())
        except OSError:
            h.update(b"<missing>")
    return h.hexdigest()


def _sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tracked(repo: Path, rel: str, strict: bool, what: str) -> list[str]:
    """``[rel, sha256]`` of a repo file; ``confine`` runs first in both modes.

    A missing file raises under ``strict`` and is tagged ``<absent>`` otherwise, so adding it
    later changes the digest.
    """
    rel = confine(repo, rel, what)
    path = repo / rel
    if not path.is_file():
        if strict:
            raise BuildError(f"{what} {rel!r} is missing in the repo (--strict-assets)", 2)
        return [rel, ABSENT]
    return [rel, _sha_file(path)]


def _glass_entry(repo: Path, setup, strict: bool) -> list:
    ref = setup.glass_ref
    if ref:
        path = _input_file(repo, ref, repo, f"setup {setup.id} glass_ref", "png")
        sha = _sha_file(path)
        if setup.glass_sha256 and setup.glass_sha256 != sha:
            raise BuildError(f"setup {setup.id}: glass_sha256 does not match {ref!r}", 2)
        return ["glass", path.relative_to(repo).as_posix(), sha, setup.glass_sha256 or ""]
    if strict:
        raise BuildError(f"setup {setup.id}: --strict-assets needs an explicit glass_ref", 2)
    if setup.set_ref in PROCEDURAL_SETS:
        return ["glass-fallback", "procedural-standby", setup.set_ref]
    still = "assets/sets/primus_math_v1/glass/standby.png"
    if not setup.set_ref.startswith("primus_math_"):
        still = "assets/sets/reliquary_v1/glass/pict-display.png"
    return ["glass-fallback", *_tracked(repo, still, False, "fallback glass")]


def shot_digest(
    repo: Path,
    scene_path: Path,
    scene,
    job: StageJob,
    profile: str,
    resolution: tuple[int, int],
    *,
    blender_version: str = BLENDER_VERSION_PIN,
    strict_assets: bool = False,
) -> str:
    """Content hash of exactly what one shot's render depends on (never other shots' Glass).

    Deliberately does not call ``input_files``/``inputs_digest``: those enumerate every setup's
    ``glass_ref`` of the whole scene, so one shot's Glass would invalidate its neighbours.
    """
    from slate_stage.transitions import camera_cuts

    fps = scene.meta.fps
    sf = job["start_frame"] if "start_frame" in job else round(float(job["t_start"]) * fps)
    ef = job["end_frame"] if "end_frame" in job else sf + job["frames"]
    t0, t1 = sf / fps, ef / fps
    hits = [b for b in scene.beats if b.t_start < t1 - 1e-9 and b.t_end > t0 + 1e-9]
    beat_ids = job["beat_ids"] if "beat_ids" in job else [b.id for b in hits]
    setup = next((s for s in scene.setups if s.id == job["setup_id"]), None)
    if setup is None:
        raise BuildError(f"shot_{job['shot']}: unknown setup {job['setup_id']!r}", 2)
    cuts = sorted(round(c.t, 9) for c in camera_cuts(scene))
    before = [c for c in cuts if c <= t0 + 1e-9]
    history = ([before[-1]] if before else []) + [c for c in cuts if t0 + 1e-9 < c < t1 - 1e-9]

    def beat_doc(b) -> dict:
        tr = b.transition
        return {
            "id": b.id, "t": [b.t_start, b.t_end], "frames": [b.frame_start, b.frame_end],
            "actor_id": b.actor_id, "setup_id": b.setup_id,
            "actions": b.actions.model_dump(mode="json"),
            "transition": None if tr is None else {
                k: getattr(tr, k)
                for k in ("cut_type", "pose_ease_frames", "flush_rig_history", "entry_pose")
            },
        }  # fmt: skip

    moves = [
        m.model_dump(mode="json")
        for m in scene.camera_moves
        if m.t_start < t1 - 1e-9 and m.t_end > t0 + 1e-9
    ]
    files: list = [_glass_entry(repo, setup, strict_assets)]
    audio = scene.audio
    cues = _input_file(repo, audio.cues_ref, scene_path.parent, "audio.cues_ref", "json")
    files.append(["cues", cues.relative_to(repo).as_posix(), _sha_file(cues)])
    perf = cues.parent / "performance.json"
    if perf.exists() or perf.is_symlink():
        perf = _input_file(repo, str(perf), repo, "performance.json", "json")
        files.append(["performance", perf.relative_to(repo).as_posix(), _sha_file(perf)])
    elif strict_assets:
        raise BuildError("performance.json is missing beside cues (--strict-assets)", 2)
    else:
        files.append(["performance", perf.relative_to(repo).as_posix(), ABSENT])
    rels = [f"assets/rigs/{c.rig_ref}/manifest.yaml" for c in scene.cast]
    if setup.set_ref not in PROCEDURAL_SETS:  # procedural sets have no staged-art manifest
        art_ref = ART_REF_BY_SET.get(setup.set_ref, setup.set_ref)
        rels.append(f"assets/sets/{art_ref}/manifest.yaml")
    rels += RENDERER_FILES
    files += [
        ["file", *_tracked(repo, r, strict_assets, "render input")] for r in sorted(set(rels))
    ]
    payload = {
        "v": 1,
        "job": {
            "shot": job["shot"], "beat_id": job["beat_id"], "beat_ids": list(beat_ids),
            "setup_id": job["setup_id"], "start": dispatch.start_of(job), "frames": job["frames"],
        },
        "setup": setup.model_dump(mode="json", exclude={"id", "glass_ref", "glass_sha256"}),
        "cast": sorted(
            (c.model_dump(mode="json", include={"id", "rig_ref", "facing", "mirror", "rig_variant"})
             for c in scene.cast),
            key=lambda d: d["id"],
        ),
        "camera_moves": moves,
        "beats": [beat_doc(b) for b in hits],
        "history": history,
        "files": files,
        "render": [profile, list(resolution), fps, blender_version],
    }  # fmt: skip
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def check_frames(
    d: Path,
    n: int,
    fresh_after: float | None = None,
    frame_hashes: Mapping[str, str] | None = None,
) -> str | None:
    """None if ``d`` holds exactly previewNNNN.png for 1..n (regular, non-empty, fresh).

    With ``frame_hashes`` every frame's on-disk SHA-256 must match too.
    """
    if d.is_symlink() or not d.is_dir():
        return f"{d} is not a directory"
    found: dict[int, Path] = {}
    for p in sorted(d.iterdir()):
        if not p.name.startswith("preview"):
            continue
        m = _FRAME_NAME_RE.fullmatch(p.name)
        if not m or p.is_symlink() or not p.is_file():
            return f"non-canonical frame entry {p.name!r}"
        found[int(m.group(1))] = p
    if len(found) != n:
        return f"{len(found)} frames rendered, plan says {n}"
    if set(found) != set(range(1, n + 1)):
        return f"frame numbering is not 1..{n}"
    for idx, p in found.items():
        st = p.stat()
        if st.st_size == 0:
            return f"frame {idx} is empty"
        if fresh_after is not None and st.st_mtime < fresh_after - FRESH_SLACK_S:
            return f"frame {idx} is stale (older than this dispatch)"
        if frame_hashes is not None and frame_hashes.get(p.name) != _sha_file(p):
            return f"frame {idx} does not match its receipt hash"
    return None


def _count_frames(d: Path) -> int:
    return len(list(d.glob("preview*.png"))) if d.is_dir() else 0


def receipt_ok(
    final: Path, job: StageJob, digest: str | None = None, size: tuple[int, int] | None = None
) -> bool:
    """True when the receipt matches ``job``/``digest`` and every frame still verifies on disk.

    Pass ``size`` (the planned resolution) so a structurally valid frame of the wrong size is
    rejected; without it the check pins to the receipt's recorded ``qa_png`` dimensions, else to the
    first frame's."""
    try:
        rec = json.loads((final / RECEIPT).read_text())
    except (OSError, ValueError):
        return False
    if not isinstance(rec, dict) or not isinstance(rec.get("shot_digest"), str):
        return False  # pre-per-shot receipts cannot vouch for a shot: rebuild it
    hashes = rec.get("frame_hashes")
    qa = rec.get("qa_png")
    if size is None and isinstance(qa, dict):  # no caller size: pin to the dims promote() recorded
        w, h = qa.get("width"), qa.get("height")
        if isinstance(w, int) and isinstance(h, int):
            size = (w, h)
    names = {f"preview{i:04d}.png" for i in range(1, job["frames"] + 1)}
    return (
        isinstance(hashes, dict)
        and set(hashes) == names
        and rec.get("frames") == job["frames"]
        and rec.get("start") == dispatch.start_of(job)
        and (digest is None or rec["shot_digest"] == digest)
        and check_frames(final, job["frames"], frame_hashes=hashes) is None
        and verify_png_sequence(final, job["frames"], size).ok  # fail closed on a corrupt PNG
    )


def _parked(final: Path) -> Path:
    return final.with_name(final.name + ".prev")


def recover_parked(final: Path) -> None:
    """Finish or undo an interrupted swap: a parked previous output without a final is restored;
    next to a final it is stale (the new output landed) and is dropped."""
    parked = _parked(final)
    if not (parked.exists() or parked.is_symlink()):
        return
    if not (final.exists() or final.is_symlink()):
        parked.rename(final)
    else:
        _remove(parked)


def _remove(p: Path) -> None:
    if p.is_symlink() or p.is_file():
        p.unlink()
    elif p.exists():
        shutil.rmtree(p)


def promote(
    stage: Path,
    final: Path,
    job: StageJob,
    digest: str = "",
    fresh_after: float | None = None,
    *,
    host: str = "",
    completed_at: str | None = None,
    size: tuple[int, int] | None = None,
) -> None:
    """Stage -> final. The previous valid output is parked and restored if the swap fails."""
    problem = check_frames(stage, job["frames"], fresh_after)
    if problem:
        raise BuildError(f"shot_{job['shot']}: {problem}")
    png = verify_png_sequence(stage, job["frames"], size)
    if not png.ok:
        raise BuildError(f"shot_{job['shot']}: PNG integrity: {png.first_error()}")
    frame_hashes = {p.name: _sha_file(p) for p in sorted(stage.glob("preview*.png"))}
    receipt = {
        "shot_id": job["shot"], "shot_digest": digest, "digest": digest,
        "frames": job["frames"], "start": dispatch.start_of(job), "frame_hashes": frame_hashes,
        "host": host, "completed_at": completed_at or datetime.now(UTC).isoformat(),
        "qa_png": {"ok": True, "frames": png.frames, "width": png.width, "height": png.height},
    }  # fmt: skip
    atomic_write_text(stage / RECEIPT, json.dumps(receipt))  # tmp + os.replace, never a symlink
    final.parent.mkdir(parents=True, exist_ok=True)
    recover_parked(final)  # secure any interrupted previous swap before touching anything
    parked = _parked(final)
    if final.exists() or final.is_symlink():
        final.rename(parked)
    try:
        stage.rename(final)
    except BaseException:
        if parked.exists() and not final.exists():
            parked.rename(final)
        raise
    with contextlib.suppress(OSError):  # new output is in place; recover_parked retries later
        _remove(parked)


def discard_stage(stage: Path) -> None:
    _remove(stage)


def estimate_cu(shots: list[StageJob]) -> float:
    return round(sum(s["frames"] for s in shots) * COLAB_CU_PER_FRAME, 6)


# --- pool --------------------------------------------------------------------------------------


def run_pool(
    runner: Callable,
    queues: dict[str, list[StageJob]],
    repo: Path,
    scene_rel: str,
    profile: str,
    res,
    out: Path,
    *,
    jobs: int = 0,
    media_run=None,
    digest: str = "",
    sync=None,
    done: set[int] | None = None,
    shot_digests: Mapping[int, str] | None = None,
) -> tuple[dict[str, float], dict[int, float], list[str]]:
    """Hosts run concurrently (``jobs`` caps how many), each host's queue strictly in order.

    Every failure of a worker, however it arises, ends up in the returned error list.
    """
    errors: list[str] = []
    host_wall: dict[str, float] = {}
    shot_wall: dict[int, float] = {}
    lock = threading.Lock()
    gate = threading.Semaphore(jobs if jobs > 0 else max(1, len(queues)))

    def note(msg: str) -> None:
        with lock:
            errors.append(msg)

    def quiet_discard(stage: Path, tag: str) -> None:
        try:
            discard_stage(stage)
        except OSError as exc:
            note(f"{tag}: could not clean {stage}: {exc}")

    def one(host: str, job: StageJob) -> bool:
        tag = f"{host} shot_{job['shot']}"
        stage = repo / job["rel_dir"]
        t0 = time.monotonic()
        wall0 = time.time()
        try:
            discard_stage(stage)  # a stale half-render (or a file squatting there)
            argv = job_argv(host, job, repo, scene_rel, profile, res, media_run, sync)
            rc, _, _ = dispatch.dispatch_host(runner, host, [job], lambda h, j, a=argv: a)
        except BaseException as exc:  # noqa: BLE001 - a dying worker must fail the run
            rc, msg = 1, f"{tag}: {type(exc).__name__}: {exc}"
        else:
            msg = f"{tag}: exit {rc}"
        dt = time.monotonic() - t0
        with lock:
            shot_wall[job["shot"]] = dt
            host_wall[host] = host_wall.get(host, 0.0) + dt
        if rc != 0:
            note(msg)
            quiet_discard(stage, tag)
            return False
        try:
            d = shot_digests[job["shot"]] if shot_digests is not None else digest
            promote(stage, repo / job["final_rel"], job, d, wall0, host=host, size=tuple(res))
        except BaseException as exc:  # noqa: BLE001
            note(
                f"{tag}: {exc}"
                if isinstance(exc, BuildError)
                else f"{tag}: {type(exc).__name__}: {exc}"
            )
            quiet_discard(stage, tag)
            return False
        if done is not None:
            with lock:
                done.add(job["shot"])  # promoted by THIS run (not merely present on disk)
        return True

    def work(host: str, queue: list[StageJob]) -> None:
        try:
            with gate:
                for job in queue:
                    if not one(host, job):
                        return  # later shots of this host stay queued for --resume
        except BaseException as exc:  # noqa: BLE001
            note(f"{host}: {type(exc).__name__}: {exc}")

    threads = [threading.Thread(target=work, args=(h, q)) for h, q in queues.items() if q]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return host_wall, shot_wall, errors


# --- metrics / QA ------------------------------------------------------------------------------


def write_metrics(
    out: Path,
    shots: list[StageJob],
    shot_wall: dict[int, float],
    host_wall,
    *,
    success: bool = True,
    errors=(),
    failed: frozenset[int] = frozenset(),
    run_id: str = "",
    verified_frames: int | None = None,
) -> dict:
    """Metrics of *this* build.

    ``frames`` counts what was rendered now; ``verified_frames`` is the output coverage (every
    planned shot whose frames and receipt verify, rendered now or kept by ``--resume``) and is
    what the QA merge compares with ``planned_frames``. ``success`` is the run.
    """
    planned = sum(s["frames"] for s in shots)
    ran = [s for s in shots if s["shot"] in shot_wall and s["shot"] not in failed]
    nf = sum(s["frames"] for s in ran)
    blender = round(sum(shot_wall.values()), 6)
    data = {
        "success": bool(success),
        "run_id": run_id or uuid.uuid4().hex,
        "frames": nf,
        "verified_frames": nf if verified_frames is None else verified_frames,
        "planned_frames": planned,
        "shots_rendered": len(ran),
        "shots_planned": len(shots),
        "errors": [str(e) for e in errors],
        "blender_wall_s": blender,
        "sec_per_frame": round(blender / nf, 6) if nf else 0.0,
        "host_wall_s": {h: round(v, 6) for h, v in sorted(host_wall.items())},
        "wall_semantics": WALL_SEMANTICS,
    }
    atomic_write_text(out / "render_metrics.json", json.dumps(data, indent=2) + "\n")
    return data


def metrics_current(out: Path, plan: dict, verified: int) -> bool:
    """A no-op resume may keep the metrics file only if it already records full success."""
    try:
        m = json.loads((out / "render_metrics.json").read_text())
    except (OSError, ValueError):
        return False
    planned = sum(s["frames"] for s in plan["shots"])
    return (
        isinstance(m, dict)
        and m.get("success") is True
        and m.get("planned_frames") == planned
        and m.get("verified_frames") == verified == planned
    )


def _int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def merge_qa(out: Path, extra_json: Path | None = None) -> tuple[int, dict]:
    """Merge render_metrics.json + qa_*.json into OUT_DIR/qa.json; exit 1 on any failure.

    Fails closed and always persists the verdict: a missing/unreadable/failed render, a receipt
    that is unreadable, malformed, not ``passed: true`` or older than the metrics (a previous
    build's) all produce a failing ``qa.json`` instead of leaving an old green one behind.
    """
    metrics = out / "render_metrics.json"
    reasons: list[str] = []
    render: object = None
    loaded = False
    try:
        render = json.loads(metrics.read_text())
        loaded = True
    except OSError as exc:
        reasons.append(f"{metrics.name}: {exc.strerror or exc}")
    except ValueError as exc:
        reasons.append(f"{metrics.name}: {exc}")
    if loaded:  # a literal ``null`` (or any non-object) is a loaded-but-invalid file
        if not isinstance(render, dict):
            reasons.append("render_metrics.json: not an object")
        else:
            if render.get("success") is not True:
                reasons.append("render did not succeed")
            covered, planned = render.get("verified_frames"), render.get("planned_frames")
            if not _int(covered) or not _int(planned) or planned < 1 or covered != planned:
                reasons.append(f"verified output covers {covered!r} of {planned!r} planned frames")
    try:
        mtime = metrics.stat().st_mtime
    except OSError:
        mtime = None
    checks: dict[str, dict] = {}
    for p in sorted(out.glob("qa_*.json")):
        try:
            d = json.loads(p.read_text())
            fresh = mtime is None or p.stat().st_mtime >= mtime
        except (OSError, ValueError):
            checks[p.stem] = {"passed": False, "reasons": ["unreadable receipt"]}
            continue
        if not isinstance(d, dict):
            checks[p.stem] = {"passed": False, "reasons": ["malformed receipt"]}
            continue
        ok = d.get("passed") is True and fresh
        why = [] if ok else (d.get("reasons") or ["failed"])
        if not fresh:
            why = ["stale: older than render_metrics.json"]
        checks[p.stem] = {"passed": ok, "reasons": why}
    if not checks:
        reasons.append("no qa_*.json receipts found")
    passed = not reasons and all(c["passed"] for c in checks.values())
    verdict: dict = {"passed": passed, "checks": checks, "render": render}
    if reasons:
        verdict["reasons"] = reasons
    text = json.dumps(verdict, indent=2) + "\n"
    try:
        atomic_write_text(out / "qa.json", text)
        if extra_json:
            atomic_write_text(extra_json, text)
    except OSError as exc:
        raise BuildError(f"cannot write the verdict: {exc}", 2) from None
    if not loaded and not metrics.exists():
        raise BuildError(f"{metrics} missing: nothing to merge", 2)
    return (0 if passed else 1), verdict


def clear_stale_qa(out: Path) -> None:
    """A new build invalidates the previous build's QA receipts and verdict."""
    for p in [out / "qa.json", out / "render_metrics.json", *out.glob("qa_*.json")]:
        if p.is_file() or p.is_symlink():
            p.unlink()


def build_plan(
    args, scene, repo: Path, scene_rel: str, out_rel: str, sync=None, run_id: str = ""
) -> dict:
    res = parse_resolution(args.resolution, tuple(scene.meta.resolution))
    targets = parse_target(args.target)
    shots = plan_shots(scene, out_rel, run_id)
    nf = sum(s["frames"] for s in shots)
    est = estimate_cu(shots)
    hosts = [h for h in targets if h != "colab"]
    queues = dispatch.lpt_assign(shots, hosts, HOST_SEC_PER_FRAME) if hosts else {}
    # Host and shot come from the same queue: the first host may have been given no shots.
    host0, first = next(((h, q[0]) for h, q in queues.items() if q), ("", None))
    sample = job_argv(host0, first, repo, scene_rel, args.profile, res, sync=sync) if first else []
    return {
        "scene": str(args.scene), "out_dir": str(args.out), "profile": args.profile,
        "target": args.target, "resolution": list(res), "shots": shots, "frames": nf,
        "steps": ["plan", "budget", "render", "promote", "metrics"],
        "est_colab_cu": est if "colab" in targets else 0.0,
        "dir": str(repo), "cmd": sample,
        "actual_cu_spent": 0.0, "est_cu": est, "probed": False,
        "queues": {h: [j["shot"] for j in q] for h, q in queues.items()},
    }  # fmt: skip


def _real_runner(argv, **kw):
    if Path(argv[0]) != dispatch.MEDIA_RUN:
        raise BuildError(f"refusing to exec {argv[0]!r} on the control host", 2)
    return subprocess.run(argv, check=False, **kw)  # noqa: S603


def main(argv=None, runner: Callable = _real_runner) -> int:
    p = argparse.ArgumentParser(description="Pool-render a scene")
    p.add_argument("--scene", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--target", default="mbp+gaming")
    p.add_argument("--profile", default="show", choices=("preview", "show", "hero"))
    p.add_argument("--resolution", default=None, metavar="WxH")
    p.add_argument(
        "--no-audio", action="store_true",
        help="accepted for compatibility; stage_build has no audio step, so it changes nothing",
    )  # fmt: skip
    p.add_argument(
        "--strict-assets", action="store_true",
        help="missing glass_ref / performance / rig, set or renderer files are errors (production)",
    )  # fmt: skip
    p.add_argument("--blender-version", default=BLENDER_VERSION_PIN, help="recorded, never probed")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--jobs", type=int, default=0, help="max hosts rendering at once (0 = all)")
    p.add_argument("--repo", type=Path, default=Path("."))
    p.add_argument("--merge-qa", type=Path, metavar="OUT_DIR")
    p.add_argument("--json", type=Path, help="extra copy of the --merge-qa verdict")
    try:
        args = p.parse_args(argv)
    except SystemExit as exc:
        return 2 if exc.code else 0
    try:
        if args.merge_qa:
            code, verdict = merge_qa(args.merge_qa, args.json)
            print(json.dumps({"passed": verdict["passed"], "qa": str(args.merge_qa / "qa.json")}))
            return code
        if not args.scene or not args.out:
            raise BuildError("--scene and --out are required", 2)
        from slate_stage.validate import load_scene, validate_semantics

        repo = args.repo.resolve()
        scene_rel = confine(repo, args.scene, "--scene")
        out_rel = confine(repo, args.out, "--out")
        if out_rel == ".":
            raise BuildError("--out must be a directory below the repo", 2)
        scene_file = repo / scene_rel
        scene, errors = load_scene(scene_file)
        if scene is not None and not errors:
            errors = validate_semantics(scene, scene_file)
        if errors or scene is None:
            raise BuildError("\n".join(errors) or "scene failed to load", 2)
        sync = sync_list(repo, [f for f in input_files(repo, scene_file, scene) if f.exists()])
        run_id = uuid.uuid4().hex[:12]
        targets = parse_target(args.target)
        remote = "colab" not in targets  # colab only plans locally: no shell ever sees its paths
        if remote:
            check_shell_safe([repo, scene_rel, out_rel, *sync])
        plan = build_plan(args, scene, repo, scene_rel, out_rel, sync, run_id)
        if remote:
            check_shell_safe(s[k] for s in plan["shots"] for k in ("rel_dir", "final_rel"))
        for s in plan["shots"]:
            confine(repo, s["rel_dir"], "stage path")
            confine(repo, s["final_rel"], "shot path")
            confine(repo, s["final_rel"] + ".prev", "parked path")
        if not remote:
            try:
                budget.check_colab(
                    budget.current_month(), plan["est_cu"], path=repo / "budget" / "colab.jsonl"
                )
            except budget.BudgetError as exc:
                raise BuildError(str(exc), 2) from None
            if not args.dry_run:
                raise BuildError("--target colab is dry-run only in this repo", 2)
        if args.dry_run:
            print(json.dumps({k: v for k, v in plan.items() if k != "queues"}, indent=2))
            return 0
        res = tuple(plan["resolution"])
        digests = {
            s["shot"]: shot_digest(
                repo, scene_file, scene, s, args.profile, res,
                blender_version=args.blender_version, strict_assets=args.strict_assets,
            )
            for s in plan["shots"]
        }  # fmt: skip
        out = repo / out_rel
        out.mkdir(parents=True, exist_ok=True)
        for s in plan["shots"]:
            recover_parked(repo / s["final_rel"])  # an interrupted swap never loses an output
        todo = [
            s for s in plan["shots"]
            if not (args.resume and receipt_ok(repo / s["final_rel"], s, digests[s["shot"]], res))
        ]  # fmt: skip
        hosts = [h for h in targets if h != "colab"]
        if todo:
            # The previous build's metrics and receipts must not vouch for this one.
            clear_stale_qa(out)
            try:
                preflight_sites(runner, hosts, repo, dispatch.MEDIA_RUN)
            except BuildError as exc:
                write_metrics(
                    out, plan["shots"], {}, {}, success=False, errors=[str(exc)],
                    run_id=run_id, verified_frames=0,
                )  # fmt: skip
                raise
        queues = dispatch.lpt_assign(todo, hosts, HOST_SEC_PER_FRAME)
        done: set[int] = set()
        host_wall, shot_wall, errors = run_pool(
            runner, queues, repo, scene_rel, args.profile, res, out, jobs=args.jobs,
            media_run=dispatch.MEDIA_RUN, sync=sync, done=done, shot_digests=digests,
        )  # fmt: skip
        failed: set[int] = set()
        for s in todo:  # this run must have promoted the shot AND its output must verify
            if s["shot"] not in done or not receipt_ok(
                repo / s["final_rel"], s, digests[s["shot"]], res
            ):
                failed.add(s["shot"])
                if not any(f"shot_{s['shot']}" in e for e in errors):
                    errors.append(f"shot_{s['shot']}: not completed")
        verified = sum(
            s["frames"]
            for s in plan["shots"]
            if receipt_ok(repo / s["final_rel"], s, digests[s["shot"]], res)
        )
        if todo or not metrics_current(out, plan, verified):
            write_metrics(
                out, plan["shots"], shot_wall, host_wall, success=not errors,
                errors=errors, failed=frozenset(failed), run_id=run_id, verified_frames=verified,
            )  # fmt: skip
        with contextlib.suppress(OSError):
            discard_stage(repo / out_rel / ".stage" / run_id)
        for e in errors:
            print(f"stage_build: {e}", file=sys.stderr)
        return 1 if errors else 0
    except BuildError as exc:
        print(f"stage_build: {exc}", file=sys.stderr)
        return exc.code
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        print(f"stage_build: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

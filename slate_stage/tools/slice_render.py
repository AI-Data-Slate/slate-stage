"""Render the EP09 scene_02 excerpt shot by shot on the mbp + gaming pool, mux and gate it.

    python -m slate_stage.tools.slice_render scenes/ep09_s02_excerpt.yaml
        [--hosts mbp,gaming] [--profile show] [--out out/slice] [--repo .]
        [--pil-metrics JSON] [--pilot ~/lab/youtube-pilot] [--mux-host mbp|gaming]

Steps: WAV slice check on skavenblight; one-time ``--site-only`` preflight per host; LPT split of
the five shots over the hosts (each host's queue strictly sequential, hosts concurrent); 1152-frame
check; ffmpeg concat + mux of the trimmed mix with PCM, ``ffprobe`` verification and the 5x2 contact
sheet on ``--mux-host`` (mbp or gaming); ``qa.sync``, per-shot ``qa.gates`` and ``qa.set_gates`` on
skavenblight; and, strictly after the pool finished, the PIL compositor re-timed on mbp. Writes
``render_metrics.json``. Exit 0 ok, 1 failure, 2 preflight/input failure.
The 3-of-3 vision read of ``contact_sheet.png`` is an agent step, not part of this exit code.

The control host (omarchy) never runs ffmpeg, ffprobe, PIL sheet building or QA: ``main`` only talks
to ``media-run run --target <host> --dir <repo>`` with explicit ``--sync`` staging and
``--pull-on-success`` of the remote result. The far end is
``python -m slate_stage.tools.slice_render --worker audio|mux|qa``, which refuses to start unless
media-run's ``MEDIA_WORKER`` env names the expected host. A pulled result is accepted only
with a matching run id, host, frame digest, hashes and a fresh mtime; any transport error,
missing/stale output or host mismatch fails the run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import socket
import subprocess
import sys
import sysconfig
import tempfile
import threading
import time
import tomllib
import uuid
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # control-host only: the media-run worker venvs have no pydantic/jsonschema
    from slate_stage.schema import Scene

MEDIA_RUN = Path(os.environ.get("SLATE_LAB_ROOT") or Path.home() / "lab") / "bin" / "media-run"
HOST_SEC_PER_FRAME = {"mbp": 0.23, "gaming": 0.34, "felix": 15.2}
TOTAL_FRAMES = 1152
EXCERPT_T0 = 407 / 30
EXCERPT_DUR = 38.400
PIL_FRAMES = 2134
PIL_RE = re.compile(r"\bin\s+(\d+(?:\.\d+)?)\s*s\b")
SCENE_REL = "scenes/ep09_s02_excerpt.yaml"
PERF_REL = "scenes/ep09_s02_excerpt/performance.json"
CUES_REL = "scenes/ep09_s02_excerpt/cues.json"
WAV_REL = "cache/ep09_s02_excerpt/scene_02_mix.wav"
# per-beat camera / glass tone; setup ids are not qa.glass BOXES keys
SHOT_CAMS = {
    "cog_sermon": ("cog_close", "green"),
    "cog_intercept_amber": ("cog_feed", "receipt"),
    "cog_skull_cam": ("cog_gap", "green"),
    "cog_intercept_green": ("cog_feed", "receipt"),
}
# Slice-only host lighting: the global show defaults leave hosts underlit against the
# set (measured: x6 key / x4 rim with host-light volume scatter off lifts host crops
# while the set plate stays within noise). Global defaults are untouched.
HOST_LIGHT_GAIN = "6,4"
HOST_LIGHT_VOLUME = "0"
# Slice-only Nine bite: fixed upper teeth + dark mouth (opt-in env; rig default is off).
JAW_CUT_ENV = "SLATE_NINE_JAW_CUT=1"
# Aired mouth = voice envelope (~1.0 on loud syllables); viseme keys top out at 0.5-0.6.
JAW_DRIVE_ENV = "SLATE_NINE_JAW_DRIVE=1.5"
# Opt-in Ferrum speech-light calibration (EP09 show only; rig default is off).
GRILLE_CALIBRATION_ENV = "SLATE_FERRUM_GRILLE_CALIBRATION=ep09_show"
JAW_DRIVE_SHOTS = frozenset({4})  # only the measured shot; other Nine shots stay at baseline
SYNC_FILES = [
    "blender", "slate_stage", "tools", "bench", "assets", SCENE_REL, "scenes/ep09_s02_excerpt",
    "cache/set_art", "cache/rig_art", "cache/slice_glass",
]  # fmt: skip
# Off-box routing (#182). media-run mirrors a directory under the local lab root at the same
# lab-relative path on the worker. The local root is configuration (``SLATE_LAB_ROOT``, default
# ``~/lab``); the remote root is never spelled out: the worker derives it from its own cwd.
LAB_ROOT = Path(os.environ.get("SLATE_LAB_ROOT") or Path.home() / "lab")
PILOT_WAV_REL = "renders/ep09/scene_02_mix.wav"
OFFBOX_REL = "out/slice/offbox"
SHOTS_REL = "out/slice/shots"
MUX_HOSTS = ("mbp", "gaming")  # ffmpeg / ffprobe / PIL sheet run here
QA_HOST = "skavenblight"  # audio check, qa.sync, qa.gates, qa.set_gates run here
WORKER_HOSTS = frozenset({*MUX_HOSTS, QA_HOST})
CONTROL_HOSTNAMES = frozenset({"ikitclaw", "omarchy"})
FRESH_SLACK_S = 120  # remote/local clock skew allowance; the run-id nonce is the real authority
PLAN_REL = f"{OFFBOX_REL}/plan.json"  # compact stdlib-JSON plan written by the control host
MANIFEST_REL = f"{OFFBOX_REL}/manifest.json"  # immutable per-run input manifest (WAV + frames)
LISTING_DIR_REL = "out/slice"  # concat listing sits above the shots so ffmpeg runs ``-safe 1``
WORKER_SYNC = ["slate_stage", PLAN_REL, MANIFEST_REL]
STRIP_H = 104  # contact-sheet caption strip (same value as slate_stage.qa.contact_sheet)
_FRAME_RE = re.compile(r"preview.*?(\d+)\.png$")  # loose twin of qa.contact_sheet (QA tooling)
_FRAME_NAME_RE = re.compile(r"preview(\d{4})\.png", re.ASCII)  # the only names the pipeline accepts
WAV_RATE = 48000
FRAME_MAX = 9999
# media-run worker venvs (mbp, skavenblight) carry PIL/numpy/yaml but NOT pydantic; the QA CLIs load
# the scene through pydantic, so the qa worker installs this pinned set (uv.lock) once per host.
QA_LOCKED_PACKAGES = ("pydantic", "pydantic-core", "annotated-types", "typing-extensions",
                      "typing-inspection")  # fmt: skip
QA_DEPS_ROOT = Path.home() / ".cache" / "slate-stage" / "qa-deps"
QA_LOCK_REL = f"{OFFBOX_REL}/uv-lock.toml"  # media-run excludes ``*.lock``, so stage a renamed copy
QA_SYNC_FILES = [*SYNC_FILES, QA_LOCK_REL]
RENDER_BINARIES = frozenset({"ffmpeg", "ffprobe"})


class SliceError(Exception):
    def __init__(self, msg: str, code: int = 1):
        super().__init__(msg)
        self.code = code


def _hostname() -> str:
    return socket.gethostname().split(".")[0].lower()


def _require_worker(expect_host: str | None = None) -> str:
    """Return the media-run worker host or raise. media-run exports MEDIA_WORKER=1 and
    MEDIA_WORKER_HOST=<target>; without both (and a non-control hostname) nothing heavy may run."""
    host = os.environ.get("MEDIA_WORKER_HOST", "")
    if os.environ.get("MEDIA_WORKER") != "1" or host not in WORKER_HOSTS:
        raise SliceError("refusing to run: not inside a media-run worker (MEDIA_WORKER[_HOST])", 2)
    if _hostname() in CONTROL_HOSTNAMES:
        raise SliceError(f"refusing to run on control host {_hostname()!r}", 2)
    if expect_host is not None and host != expect_host:
        raise SliceError(f"wrong host: media-run worker is {host!r}, expected {expect_host!r}", 2)
    return host


@dataclass(frozen=True)
class Shot:
    index: int  # 1-based
    beat_id: str
    setup_id: str
    t_start: float
    frames: int
    cam: str
    tone: str
    base: str = SHOTS_REL  # per-run isolated shot root: ``out/slice/shots/<run_id>``

    @property
    def start_arg(self) -> str:
        return repr(self.t_start)

    @property
    def rel_dir(self) -> str:
        return f"{self.base}/shot_{self.index}"


def _reject_symlinked_ancestors(root: Path, trusted: Path) -> None:
    """``root`` must sit under ``trusted`` with no symlink on any path component below it."""
    try:
        rel = root.relative_to(trusted)
    except ValueError as exc:
        raise SliceError(f"{root}: not under the trusted shots root {trusted}", 1) from exc
    cur = trusted
    for part in rel.parts:
        cur = cur / part
        if cur.is_symlink():
            raise SliceError(f"{root}: path component {cur} is a symlink", 1)
    try:
        inside = root.resolve().is_relative_to(trusted.resolve())
    except OSError:
        inside = False
    if not inside:
        raise SliceError(f"{root}: resolves outside the trusted shots root {trusted}", 1)


def find_frames(render_dir: Path, trusted_root: Path | None = None) -> dict[int, Path]:
    """Canonical frames of one shot directory: ``previewNNNN.png`` (ASCII digits) regular,
    non-symlink files that live directly in ``render_dir``. Any other ``preview*`` entry (alias,
    symlink, odd name, sub-directory, duplicate index) is an error rather than being skipped, so
    nothing unvalidated reaches ffmpeg. With ``trusted_root`` no component between it and the
    shot directory may be a symlink. Stdlib twin of ``slate_stage.qa.contact_sheet.find_frames``
    (that module needs pydantic)."""
    root = Path(render_dir)
    if trusted_root is not None:
        _reject_symlinked_ancestors(root, Path(trusted_root))
    if root.is_symlink():
        raise SliceError(f"{root}: shot directory is a symlink", 1)
    if not root.is_dir():
        return {}
    real_root = root.resolve()
    frames: dict[int, Path] = {}
    for p in sorted(root.iterdir()):
        if not p.name.startswith("preview"):
            continue
        m = _FRAME_NAME_RE.fullmatch(p.name)
        if not m or p.is_symlink() or not p.is_file() or p.resolve().parent != real_root:
            raise SliceError(f"{root}: non-canonical frame entry {p.name!r}", 1)
        idx = int(m.group(1))
        if idx in frames:
            raise SliceError(f"{root}: duplicate frame index {idx}", 1)
        frames[idx] = p
    return frames


def shot_frames(shot: Shot, shot_dir) -> dict[int, Path]:
    """``find_frames`` for one shot, anchored at the repo root the shot's rel_dir hangs off."""
    d = Path(shot_dir(shot))
    try:
        trusted = d.parents[len(Path(shot.rel_dir).parts) - 1]
    except IndexError:
        trusted = None
    return find_frames(d, trusted_root=trusted)


def plan_shots(scene: Scene, run_id: str | None = None) -> list[Shot]:
    base = f"{SHOTS_REL}/{run_id}" if run_id else SHOTS_REL
    shots = []
    for i, beat in enumerate(scene.beats, 1):
        setup = beat.setup_id or ""
        cam, tone = SHOT_CAMS[setup]
        frames = round((beat.t_end - beat.t_start) * scene.meta.fps)
        shots.append(Shot(i, beat.id, setup, beat.t_start, frames, cam, tone, base))
    return shots


def assign_lpt(shots: list[Shot], hosts: list[str]) -> dict[str, list[Shot]]:
    """Longest first; each shot to the host with the earliest projected finish."""
    queues: dict[str, list[Shot]] = {h: [] for h in hosts}
    done = dict.fromkeys(hosts, 0)
    for shot in sorted(shots, key=lambda s: (-s.frames, s.index)):
        host = min(hosts, key=lambda h: ((done[h] + shot.frames) * HOST_SEC_PER_FRAME[h],
                                         hosts.index(h)))  # fmt: skip
        queues[host].append(shot)
        done[host] += shot.frames
    return queues


def _run(runner, argv, **kw):
    return runner([str(a) for a in argv], **kw)


def _media(host: str, repo: Path, *flags: str, cmd: list[str]) -> list[str]:
    return [str(MEDIA_RUN), "run", "--target", host, "--dir", str(repo), *flags, "--", *cmd]


def render_argv(host: str, shot: Shot, repo: Path, profile: str) -> list[str]:
    flags = ["--free-gpu"] if host == "gaming" else []
    flags += ["--env", JAW_CUT_ENV]
    if profile == "show":
        flags += ["--env", GRILLE_CALIBRATION_ENV]
    if shot.index in JAW_DRIVE_SHOTS:
        flags += ["--env", JAW_DRIVE_ENV]
    for rel in SYNC_FILES:
        flags += ["--sync", rel]
    flags += ["--pull", shot.rel_dir, "--force-pull"]
    cmd = ["python", "tools/render_scene.py", host, SCENE_REL, shot.rel_dir,
           "--start", shot.start_arg, "--frames", str(shot.frames),
           "--performance", PERF_REL, "--profile", profile,
           "--host-light-gain", HOST_LIGHT_GAIN,
           "--host-light-volume", HOST_LIGHT_VOLUME]  # fmt: skip
    return _media(host, repo, *flags, cmd=cmd)


def preflight_sites(runner, hosts: list[str], repo: Path) -> None:
    for host in hosts:
        cmd = ["python", "tools/render_scene.py", host, "--site-only"]
        res = _run(runner, _media(host, repo, "--sync", "tools", "--sync", "bench", cmd=cmd))
        if res.returncode != 0:
            raise SliceError(f"site preflight failed on {host}: {res.stderr}", 2)


def run_pool(runner, queues: dict[str, list[Shot]], repo: Path, profile: str) -> dict[str, float]:
    """Hosts concurrently, each host's shots strictly in order."""
    walls: dict[str, float] = {}
    errors: list[str] = []
    for queue in queues.values():  # a run only ever sees frames pulled by this run
        for shot in queue:
            _fresh_dir(repo / shot.rel_dir)

    def work(host: str, queue: list[Shot]) -> None:
        t0 = time.monotonic()
        try:
            for shot in queue:
                res = _run(runner, render_argv(host, shot, repo, profile))
                if res.returncode != 0:
                    errors.append(f"{host} shot_{shot.index}: exit {res.returncode}")
                    break
        except BaseException as exc:  # noqa: BLE001 - a dying thread must fail the run
            errors.append(f"{host}: {type(exc).__name__}: {exc}")
        else:
            walls[host] = time.monotonic() - t0

    threads = [threading.Thread(target=work, args=(h, q)) for h, q in queues.items() if q]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    expected = {h for h, q in queues.items() if q}
    if errors or set(walls) != expected:
        missing = sorted(expected - set(walls))
        detail = errors or [f"no wall time for {missing}"]
        raise SliceError("render failed: " + "; ".join(detail), 1)
    return walls


def pil_retime(runner, pilot: Path, blender_wall_s: float, host_wall_s: dict) -> dict:
    sync = ["--sync", "scripts", "--sync", "assets", "--sync", "audio/ep09", "--sync", "captures"]
    ep = ["python3", "scripts/episode.py", "ep09", "scene_02"]
    plan = _run(runner, _media("mbp", pilot, *sync, cmd=[*ep, "plan"]))
    if plan.returncode != 0:
        raise SliceError(f"PIL preflight failed: {plan.stderr}", 2)
    res = _run(runner, _media("mbp", pilot, *sync, cmd=["env", "SKIP_SCENE_PHONE=1", *ep]))
    if res.returncode != 0:
        raise SliceError(f"PIL render failed: exit {res.returncode}", 1)
    m = PIL_RE.search(res.stdout or "")
    if not m:
        raise SliceError("PIL render: no 'in <N>s' timing in stdout", 1)
    wall = float(m.group(1))
    return _timing(wall, blender_wall_s, host_wall_s)


def _timing(pil_wall_s: float, blender_wall_s: float, host_wall_s: dict) -> dict:
    per = pil_wall_s / PIL_FRAMES
    equiv = TOTAL_FRAMES * per
    return {
        "pil_wall_s": pil_wall_s, "pil_frames": PIL_FRAMES, "pil_sec_per_frame": per,
        "pil_equiv_1152_s": equiv, "blender_wall_s": blender_wall_s, "host_wall_s": host_wall_s,
        "blender_sec_per_frame": blender_wall_s / TOTAL_FRAMES,
        "wall_ratio": blender_wall_s / equiv if equiv else None,
    }  # fmt: skip


def check_frame_total(shots: list[Shot], shot_dir) -> int:
    total = 0
    for s in shots:
        got = sorted(shot_frames(s, shot_dir))
        if got != list(range(1, s.frames + 1)):
            raise SliceError(
                f"shot_{s.index}: frame indices {got[:3]}..{got[-3:]} ({len(got)}) are not the "
                f"contiguous 1..{s.frames} sequence", 1)  # fmt: skip
        total += len(got)
    if total != TOTAL_FRAMES:
        raise SliceError(f"total {total} frames, expected {TOTAL_FRAMES}", 1)
    return total


def _pcm(path: Path, t0: float = 0.0, dur: float | None = None) -> tuple[bytes, int]:
    with wave.open(str(path), "rb") as r:
        rate = r.getframerate()
        r.setpos(round(t0 * rate))
        n = r.getnframes() - r.tell() if dur is None else round(dur * rate)
        return r.readframes(n), rate


def wav_manifest(path: Path) -> dict:
    """Format + PCM identity of a WAV: the immutable audio input every later stage must match."""
    with wave.open(str(path), "rb") as r:
        info = {"rate": r.getframerate(), "channels": r.getnchannels(),
                "sampwidth": r.getsampwidth(), "samples": r.getnframes()}  # fmt: skip
        pcm = r.readframes(info["samples"])
    return {**info, "pcm_sha256": hashlib.sha256(pcm).hexdigest()}


def verify_wav_slice(src: Path, dst: Path, t0: float = EXCERPT_T0, dur: float = EXCERPT_DUR) -> str:
    return verify_wav_slice_manifest(src, dst, t0, dur)["pcm_sha256"]


def verify_wav_slice_manifest(src: Path, dst: Path, t0: float = EXCERPT_T0,
                              dur: float = EXCERPT_DUR) -> dict:  # fmt: skip
    want, _ = _pcm(src, t0, dur)
    got = wav_manifest(dst)
    with wave.open(str(src), "rb") as r:
        fmt = (r.getframerate(), r.getnchannels(), r.getsampwidth())
    if fmt != (got["rate"], got["channels"], got["sampwidth"]):
        have = (got["rate"], got["channels"], got["sampwidth"])
        raise SliceError(f"trimmed wav format (rate, channels, width) {have} != source {fmt}", 1)
    a = hashlib.sha256(want).hexdigest()
    if a != got["pcm_sha256"]:
        raise SliceError(f"trimmed wav PCM sha256 {got['pcm_sha256']} != source slice {a}", 1)
    if got["rate"] != WAV_RATE or got["samples"] != round(dur * WAV_RATE):
        raise SliceError(f"trimmed wav is {got['rate']} Hz x {got['samples']} samples, expected "
                         f"{WAV_RATE} Hz x {round(dur * WAV_RATE)}", 1)  # fmt: skip
    return got


def verify_audio_inputs(pilot: Path, repo: Path) -> str:
    _require_worker()  # PCM hashing of the WAVs belongs on a worker, never the control host
    return verify_wav_slice(pilot / PILOT_WAV_REL, repo / WAV_REL)


def _finite(value, what: str) -> float:
    try:
        x = float(value)
    except (TypeError, ValueError):
        raise SliceError(f"{what} is not a number: {value!r}", 1) from None
    if not math.isfinite(x):
        raise SliceError(f"{what} is not finite: {value!r}", 1)
    return x


def verify_probe(probe: dict) -> None:
    streams = probe.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), {})
    audio = next((s for s in streams if s.get("codec_type") == "audio"), {})
    if (video.get("width"), video.get("height")) != (1920, 1080):
        raise SliceError("video is not 1920x1080", 1)
    if video.get("r_frame_rate") != "30/1":
        raise SliceError(f"fps {video.get('r_frame_rate')} != 30/1", 1)
    if _finite(video.get("nb_read_packets", 0), "video packets") != TOTAL_FRAMES:
        raise SliceError(f"video packets {video.get('nb_read_packets')} != {TOTAL_FRAMES}", 1)
    if audio.get("codec_name") != "aac":
        raise SliceError("no aac audio stream", 1)
    if not abs(_finite(audio.get("duration"), "audio duration") - EXCERPT_DUR) <= 0.05:
        raise SliceError(f"audio duration {audio.get('duration')} != {EXCERPT_DUR}", 1)


def probe_mp4(runner, mp4: Path, cwd: Path | None = None) -> dict:
    _require_worker()
    res = _run(runner, ["ffprobe", "-v", "error", "-count_packets", "-show_streams",
                        "-of", "json", mp4], **({"cwd": cwd} if cwd else {}))  # fmt: skip
    if res.returncode != 0:
        raise SliceError(f"ffprobe failed: {res.stderr}", 1)
    return json.loads(res.stdout)


def frame_listing(shots: list[Shot], shot_dir, base: Path) -> list[str]:
    """Ordered frame paths (shot order, then frame number), POSIX-relative to ``base``. Built only
    from ``find_frames`` output, so every entry is a validated canonical regular file."""
    out = []
    for s in shots:
        for _, p in sorted(shot_frames(s, shot_dir).items()):
            out.append(Path(os.path.relpath(os.path.abspath(p), os.path.abspath(base))).as_posix())
    return out


def frames_digest(shots: list[Shot], shot_dir, base: Path) -> str:
    """sha256 over ordered ``relpath:sha256(file)`` lines; equal on both hosts iff exact."""
    h = hashlib.sha256()
    for rel in frame_listing(shots, shot_dir, base):
        h.update(f"{rel}:{_sha256_file(base / rel)}\n".encode())
    return h.hexdigest()


def mux(runner, shots: list[Shot], shot_dir, wav: Path, out_mp4: Path, listing: Path) -> list[str]:
    """Concat + mux. Every path in the listing and the ffmpeg argv is relative to the listing's
    directory (portable across mbp/gaming/skavenblight); the concat runs with that cwd."""
    _require_worker()
    base = listing.parent
    rels = frame_listing(shots, shot_dir, base)
    lines = []
    for rel in rels:
        parts = Path(rel).parts
        if (os.path.isabs(rel) or ".." in parts or not _FRAME_NAME_RE.fullmatch(parts[-1])
                or "'" in rel or "\n" in rel):  # fmt: skip
            # ffmpeg runs with ``-safe 1``: the listing must sit above every frame it names
            raise SliceError(f"frame path {rel!r} is not a contained canonical path", 1)
        lines += [f"file '{rel}'", f"duration {1 / 30:.8f}"]
    listing.write_text("\n".join(lines) + "\n")

    def rel_to(p: Path) -> str:
        return Path(os.path.relpath(os.path.abspath(p), os.path.abspath(base))).as_posix()

    res = _run(runner, ["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "1", "-i",
                        listing.name, "-i", rel_to(wav), "-vf", "setpts=N/(30*TB)",
                        "-fps_mode", "cfr", "-r", 30, "-frames:v", TOTAL_FRAMES,
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
                        "-ar", 48000, "-map", "0:v", "-map", "1:a", rel_to(out_mp4)],
               cwd=base)  # fmt: skip
    if res.returncode != 0:
        raise SliceError(f"ffmpeg mux failed: {res.stderr}", 1)
    return rels


def gates_argv(shot: Shot, shot_dir: Path) -> dict[str, list[str]]:
    py = [sys.executable, "-m"]
    return {
        "gates": [*py, "slate_stage.qa.gates", "--image", str(shot_dir / "preview0001.png"),
                  "--scene", SCENE_REL, "--t", repr(shot.t_start), "--framing", "punchin",
                  "--json"],
        "set_gates": [*py, "slate_stage.qa.set_gates", str(shot_dir), "--scene", SCENE_REL,
                      "--camera", shot.cam, "--glass-tone", shot.tone, "--skip-flicker", "--json"],
    }  # fmt: skip


def locked_requirements(lock: Path, names=QA_LOCKED_PACKAGES) -> str:
    """pip requirements text pinning ``names`` to the exact uv.lock version with every wheel hash
    (sdists are excluded: they would run build code). Fails closed on a missing package/wheel."""
    try:
        data = tomllib.loads(Path(lock).read_text())
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise SliceError(f"QA dependency lock unreadable: {lock}: {exc}", 2) from exc
    pkgs = {p.get("name"): p for p in data.get("package", [])}
    lines = []
    for name in names:
        pkg = pkgs.get(name)
        hashes = sorted({w["hash"] for w in (pkg or {}).get("wheels", []) if w.get("hash")})
        if not pkg or not pkg.get("version") or not hashes:
            raise SliceError(f"QA dependency {name} has no locked wheel hashes in {lock}", 2)
        lines.append(f"{name}=={pkg['version']} \\\n    " + " \\\n    ".join(
            f"--hash={h}" for h in hashes))  # fmt: skip
    return "\n".join(lines) + "\n"


def _deps_valid(deps_dir: Path, key: str) -> bool:
    """A published QA deps dir: marker matches AND pydantic is a real package (has Python code)."""
    marker = deps_dir / ".lock-digest"
    try:
        return (marker.is_file() and marker.read_text() == key
                and (deps_dir / "pydantic" / "__init__.py").is_file())  # fmt: skip
    except OSError:
        return False


def ensure_qa_deps(runner, deps_dir: Path | None = None, lock: Path | None = None) -> dict | None:
    """The QA CLIs load the scene through pydantic, which the media-run worker venvs lack.
    ALWAYS uses the uv.lock-pinned, hash-verified set (no deps resolution, wheels only): an
    ambient pydantic is never trusted and a missing lock fails closed. The cache directory is
    keyed by lock digest AND interpreter ABI; an install is staged in a sibling directory and
    published with one atomic rename, so the live import directory never holds a partial install.
    Returns the child env (PYTHONPATH -> the published dir)."""
    _require_worker()
    reqs = locked_requirements(lock if lock is not None else Path.cwd() / QA_LOCK_REL)
    digest = hashlib.sha256(reqs.encode()).hexdigest()
    abi = f"{sys.implementation.cache_tag}-{sys.platform}-{sysconfig.get_platform()}"
    key = hashlib.sha256(f"{digest}\0{abi}".encode()).hexdigest()
    deps_dir = deps_dir if deps_dir is not None else QA_DEPS_ROOT / key[:16]
    if not _deps_valid(deps_dir, key):
        deps_dir.parent.mkdir(parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix=f".{deps_dir.name}.stage-", dir=deps_dir.parent))
        try:
            reqfile = stage / "requirements.txt"
            reqfile.write_text(reqs)
            target = stage / "site"
            res = _run(runner, [sys.executable, "-m", "pip", "install", "--quiet",
                                "--require-hashes", "--no-deps", "--only-binary=:all:",
                                "--target", target, "-r", reqfile])  # fmt: skip
            if res.returncode != 0:
                raise SliceError(f"QA dependency install failed: {res.stderr}", 2)
            if target.is_dir():
                (target / ".lock-digest").write_text(key)
            if not _deps_valid(target, key):
                raise SliceError("QA dependency install produced no usable pydantic package", 2)
            try:
                target.rename(deps_dir)  # atomic publish (same filesystem)
            except OSError:
                if _deps_valid(deps_dir, key):  # another publisher won: keep its valid dir
                    pass
                else:  # invalid leftover: move it aside (never delete a possible winner), retry
                    aside = deps_dir.parent / f".{deps_dir.name}.stale-{uuid.uuid4().hex}"
                    deps_dir.rename(aside)
                    try:
                        target.rename(deps_dir)
                    except OSError:
                        if not _deps_valid(deps_dir, key):
                            raise
                    shutil.rmtree(aside, ignore_errors=True)
        finally:
            shutil.rmtree(stage, ignore_errors=True)
    old = os.environ.get("PYTHONPATH")
    return {**os.environ, "PYTHONPATH": f"{deps_dir}{os.pathsep}{old}" if old else str(deps_dir)}


def run_shot_gates(
    runner, shots: list[Shot], shot_dir, repo: Path, env: dict | None = None
) -> dict:
    kw = {"env": env} if env else {}
    out: dict[str, dict] = {}
    for s in shots:
        out[f"shot_{s.index}"] = {
            name: _run(runner, argv, cwd=repo, **kw).returncode
            for name, argv in gates_argv(s, shot_dir(s)).items()
        }
    return out


def run_sync_gate(runner, repo: Path, env: dict | None = None) -> dict:
    res = _run(runner, [sys.executable, "-m", "slate_stage.qa.sync", repo / CUES_REL,
                        repo / PERF_REL, "--json", "--tolerance-frames", 1], cwd=repo,
               **({"env": env} if env else {}))  # fmt: skip
    return {"passed": res.returncode == 0, "exit": res.returncode, "output": res.stdout}


def contact_captions(shots: list[Shot], fps: float) -> list[dict]:
    """Two cells per shot (first and middle frame) with their final caption text."""
    cells = []
    for s in shots:
        for idx in (1, max(1, s.frames // 2 + 1)):
            cells.append({
                "shot": s.index, "frame": idx,
                "lines": [f"t={s.t_start + (idx - 1) / fps:.2f}s", f"beat: {s.beat_id}",
                          f"setup: {s.setup_id} ({s.cam})"],
            })  # fmt: skip
    return cells


def write_plan(scene: Scene, shots: list[Shot], repo: Path) -> Path:
    """Control host: serialise everything the pydantic-free workers need into one JSON file."""
    fps = scene.meta.fps
    plan = {
        "meta": {"fps": fps, "frames": TOTAL_FRAMES, "scene": SCENE_REL},
        "shots": [
            {
                "base": s.base,
                "index": s.index,
                "beat_id": s.beat_id,
                "setup_id": s.setup_id,
                "t_start": s.t_start,
                "frames": s.frames,
                "cam": s.cam,
                "tone": s.tone,
            }
            for s in shots
        ],  # fmt: skip
        "captions": contact_captions(shots, fps),
    }
    path = repo / PLAN_REL
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plan, indent=2) + "\n")
    # media-run never syncs ``*.lock``: stage a byte copy of the lock under a non-excluded name
    try:
        shutil.copyfile(repo / "uv.lock", repo / QA_LOCK_REL)
    except OSError as exc:
        raise SliceError(f"cannot stage uv.lock for the QA worker: {exc}", 2) from exc
    return path


def load_plan(path: Path) -> tuple[list[Shot], dict, list[dict]]:
    """Worker side: stdlib ``json`` only (no pydantic, no jsonschema)."""
    try:
        plan = json.loads(Path(path).read_text())
        shots = [Shot(d["index"], d["beat_id"], d["setup_id"], d["t_start"], d["frames"],
                      d["cam"], d["tone"], d["base"]) for d in plan["shots"]]  # fmt: skip
        for s in shots:  # the plan is staged input: keep shot dirs inside the shots tree
            rel = _safe_rel(s.base, "plan shot base")
            if rel.parts[:3] != Path(SHOTS_REL).parts:
                raise SliceError(f"plan shot base {s.base!r} is outside {SHOTS_REL}", 2)
        return shots, plan["meta"], plan["captions"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise SliceError(f"unreadable worker plan {path}: {exc!r}", 2) from exc


def build_slice_contact_sheet(captions: list[dict], dirs: dict, out_path: Path,
                              cols: int = 2, cell_width: int = 640) -> Path:  # fmt: skip
    _require_worker()  # in-process sheet building is a worker-only step
    from PIL import Image, ImageDraw, ImageFont

    thumb_h = round(cell_width * 9 / 16)
    cell_h = thumb_h + STRIP_H
    rows = -(-len(captions) // cols)
    sheet = Image.new("RGB", (cols * cell_width, rows * cell_h), (20, 20, 24))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=28)
    colors = [(255, 255, 255), (255, 220, 120), (150, 200, 255)]
    for i, cell in enumerate(captions):
        path = find_frames(Path(dirs[cell["shot"]]))[cell["frame"]]
        cx, cy = (i % cols) * cell_width, (i // cols) * cell_h
        sheet.paste(Image.open(path).convert("RGB").resize((cell_width, thumb_h)), (cx, cy))
        draw.rectangle([cx, cy + thumb_h, cx + cell_width - 1, cy + cell_h - 1], fill=(0, 0, 0))
        for j, (line, color) in enumerate(zip(cell["lines"], colors, strict=False)):
            draw.text((cx + 8, cy + thumb_h + 4 + 34 * j), line, fill=color, font=font)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
    return Path(out_path)


def build_metrics(blender_wall_s, host_wall_s, pil, shots, gates, sync, mp4_sha256, wav_sha256):
    return {
        "frames": TOTAL_FRAMES, "fps": 30, "duration_s": EXCERPT_DUR,
        "blender_wall_s": blender_wall_s, "host_wall_s": host_wall_s,
        "blender_sec_per_frame": blender_wall_s / TOTAL_FRAMES,
        "shots": [{"index": s.index, "beat": s.beat_id, "frames": s.frames, "start": s.t_start,
                   "cam": s.cam} for s in shots],  # fmt: skip
        "gates": gates, "sync": sync, "mp4_sha256": mp4_sha256, "wav_pcm_sha256": wav_sha256,
        **pil,
    }  # fmt: skip


def _real_runner(argv, **kw):
    """The only thing the control host may exec is media-run; ffmpeg, ffprobe, python QA modules
    and friends are worker-only (``_require_worker``), so there is no local fallback."""
    if str(argv[0]) != str(MEDIA_RUN):
        _require_worker()
    return subprocess.run(argv, capture_output=True, text=True, **kw)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---- control side: route every heavy step through media-run -------------------------------------
def _lab_rel(local: Path) -> str:
    """Lab-relative POSIX path of ``local`` (the same relative path exists on every worker)."""
    try:
        rel = Path(local).resolve().relative_to(LAB_ROOT.resolve())
    except ValueError:
        raise SliceError(
            f"{local} is not under the lab root {LAB_ROOT} (set SLATE_LAB_ROOT); "
            "cannot map it to a remote path", 2
        ) from None  # fmt: skip
    return rel.as_posix()


def _safe_rel(rel: str, what: str) -> Path:
    p = Path(rel)
    if not rel or p.is_absolute() or ".." in p.parts:
        raise SliceError(f"{what} must be a plain relative path, got {rel!r}", 2)
    return p


def _worker_lab_root(repo_rel: str, cwd: Path | None = None) -> Path:
    """Worker side: the lab root is cwd with the repo's lab-relative suffix stripped."""
    cwd = (cwd or Path.cwd()).resolve()
    rel = _safe_rel(repo_rel, "--repo-rel")
    n = len(rel.parts)
    if n == 0 or tuple(cwd.parts[-n:]) != rel.parts:
        raise SliceError(f"worker cwd {cwd} does not end with the repo path {repo_rel!r}", 2)
    return Path(*cwd.parts[:-n])


def _offbox(runner, host: str, repo: Path, what: str, *, sync: list[str], pull_ok: list[str],
            cmd: list[str], env: list[str] = ()) -> None:  # fmt: skip
    """One ``media-run run --target host --dir repo`` call; any failure raises (fail closed)."""
    flags = ["--include-renders", "--force-pull"]
    for e in env:
        flags += ["--env", e]
    for rel in sync:
        flags += ["--sync", rel]
    for rel in pull_ok:
        flags += ["--pull-on-success", rel]
    res = _run(runner, _media(host, repo, *flags, cmd=cmd))
    if res.returncode != 0:
        raise SliceError(f"{what} failed on {host}: exit {res.returncode} {res.stderr}", 1)
    seen = re.findall(r"\btarget=(\S+)", res.stderr or "")
    if seen and seen[-1] != host:
        raise SliceError(f"{what}: media-run ran on {seen[-1]}, expected {host}", 1)


def _worker_cmd(worker: str, host: str, run_id: str, *extra: str) -> list[str]:
    return ["python", "-m", "slate_stage.tools.slice_render", "--worker", worker,
            "--expect-host", host, "--run-id", run_id, *extra]  # fmt: skip


def _fresh_dir(path: Path) -> None:
    """Drop any previous local result so only a pull from THIS run can satisfy the checks."""
    if path.exists():
        shutil.rmtree(path)


def _load_result(local: Path, host: str, run_id: str, started: float, what: str) -> dict:
    p = local / "result.json"
    if not p.is_file():
        raise SliceError(f"{what}: result.json missing after pull from {host}", 1)
    try:
        data = json.loads(p.read_text())
    except ValueError as exc:
        raise SliceError(f"{what}: unreadable result.json: {exc}", 1) from exc
    if data.get("run_id") != run_id:
        raise SliceError(f"{what}: stale result (run_id {data.get('run_id')!r} != {run_id!r})", 1)
    if data.get("host") != host:
        raise SliceError(f"{what}: result from {data.get('host')!r}, expected {host!r}", 1)
    for f in local.rglob("*"):
        if f.is_file() and f.stat().st_mtime < started - FRESH_SLACK_S:
            raise SliceError(f"{what}: stale output {f.name} (mtime predates this run)", 1)
    return data


def remote_audio_check(runner, pilot: Path, repo: Path, run_id: str) -> dict:
    """Stage the pilot WAV (an ignored ``renders/`` path) and the trimmed WAV on skavenblight and
    compare PCM there."""
    started = time.time()
    pilot_rel = _lab_rel(pilot)
    _offbox(runner, QA_HOST, pilot, "pilot WAV staging", sync=[PILOT_WAV_REL], pull_ok=[],
            cmd=["test", "-s", PILOT_WAV_REL])  # fmt: skip
    local = repo / OFFBOX_REL / "audio"
    _fresh_dir(local)
    _offbox(runner, QA_HOST, repo, "audio check", sync=["slate_stage", WAV_REL],
            pull_ok=[f"{OFFBOX_REL}/audio"],
            cmd=_worker_cmd("audio", QA_HOST, run_id,
                            "--src-wav-rel", f"{pilot_rel}/{PILOT_WAV_REL}",
                            "--repo-rel", _lab_rel(repo)))  # fmt: skip
    data = _load_result(local, QA_HOST, run_id, started, "audio check")
    return _check_wav_info(data.get("wav"), "audio check")


def _check_wav_info(wav, what: str) -> dict:
    keys = {"rate", "channels", "sampwidth", "samples", "pcm_sha256"}
    if not isinstance(wav, dict) or set(wav) != keys:
        raise SliceError(f"{what}: malformed WAV manifest", 1)
    if not re.fullmatch(r"[0-9a-f]{64}", str(wav["pcm_sha256"])):
        raise SliceError(f"{what}: no wav pcm_sha256 in result", 1)
    if not all(isinstance(wav[k], int) and not isinstance(wav[k], bool) and wav[k] > 0
               for k in keys - {"pcm_sha256"}):  # fmt: skip
        raise SliceError(f"{what}: WAV format fields must be positive integers", 1)
    if wav["rate"] != WAV_RATE or wav["samples"] != round(EXCERPT_DUR * WAV_RATE):
        raise SliceError(f"{what}: WAV is {wav['rate']} Hz x {wav['samples']} samples", 1)
    return wav


def build_manifest(shots: list[Shot], shot_dir, repo: Path, run_id: str, wav: dict) -> dict:
    """The one immutable input manifest every later stage must reproduce byte for byte."""
    return {"run_id": run_id, "wav": wav, "frame_count": TOTAL_FRAMES,
            "frames_digest": frames_digest(shots, shot_dir, repo)}  # fmt: skip


def stage_manifest(repo: Path, manifest: dict) -> str:
    path = repo / MANIFEST_REL
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return _sha256_file(path)


def load_manifest(repo: Path, expect_sha: str) -> dict:
    """Worker side: the staged manifest must hash to the value given on the command line."""
    path = repo / MANIFEST_REL
    try:
        got = _sha256_file(path)
        if got != expect_sha:
            raise SliceError(f"input manifest sha256 {got} != expected {expect_sha}", 1)
        return json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise SliceError(f"unreadable input manifest {path}: {exc!r}", 2) from exc


def _bound(data: dict, manifest: dict, msha: str, what: str) -> None:
    """A stage result must echo the exact manifest it was run against."""
    if data.get("manifest_sha256") != msha:
        raise SliceError(f"{what}: result is not bound to this run's input manifest", 1)
    if data.get("frames_digest") != manifest["frames_digest"]:
        raise SliceError(f"{what}: staged frames differ from the manifest", 1)
    if data.get("wav_pcm_sha256") != manifest["wav"]["pcm_sha256"]:
        raise SliceError(f"{what}: staged WAV PCM differs from the manifest", 1)


def remote_mux(runner, host: str, shots: list[Shot], repo: Path, out: Path, run_id: str,
               scene: Scene, manifest: dict) -> dict:  # fmt: skip
    """ffmpeg concat+mux, ffprobe and the contact sheet on ``host``; pulled only on success."""
    started = time.time()
    write_plan(scene, shots, repo)
    msha = stage_manifest(repo, manifest)
    shot_dir = lambda s: repo / s.rel_dir  # noqa: E731
    local = repo / OFFBOX_REL / "mux"
    _fresh_dir(local)
    want_frames = frame_listing(shots, shot_dir, repo / LISTING_DIR_REL)
    _offbox(runner, host, repo, "mux/sheet", sync=[*WORKER_SYNC, shots[0].base, WAV_REL],
            pull_ok=[f"{OFFBOX_REL}/mux"],
            cmd=_worker_cmd("mux", host, run_id, "--manifest-sha256", msha))  # fmt: skip
    data = _load_result(local, host, run_id, started, "mux/sheet")
    _bound(data, manifest, msha, "mux/sheet")
    if data.get("frame_listing") != want_frames or len(want_frames) != TOTAL_FRAMES:
        raise SliceError("mux/sheet: remote frame order/count differs from the local shots", 1)
    mp4, sheet, listing = (local / n for n in ("ep09_s02_excerpt.mp4", "contact_sheet.png",
                                               "frames.txt"))  # fmt: skip
    for f in (mp4, sheet, listing):
        if not f.is_file() or f.stat().st_size == 0:
            raise SliceError(f"mux/sheet: {f.name} missing after pull from {host}", 1)
    if _sha256_file(mp4) != data.get("mp4_sha256"):
        raise SliceError("mux/sheet: pulled mp4 does not match the remote hash", 1)
    if _sha256_file(sheet) != data.get("sheet_sha256"):
        raise SliceError("mux/sheet: pulled contact sheet does not match the remote hash", 1)
    if _sha256_file(listing) != data.get("listing_sha256"):
        raise SliceError("mux/sheet: pulled frames.txt does not match the remote hash", 1)
    verify_probe(data.get("probe") or {})
    out.mkdir(parents=True, exist_ok=True)
    for f in (mp4, sheet):
        shutil.copy2(f, out / f.name)
    publish_listing(shots, shot_dir, out, out / "frames.txt")
    return data


def publish_listing(shots: list[Shot], shot_dir, out: Path, dest: Path) -> list[str]:
    """Regenerate the published frame list relative to its OWN location (the pulled copy's paths
    are relative to the worker's directory) and require every entry to exist."""
    rels = frame_listing(shots, shot_dir, dest.parent)
    missing = [r for r in rels if not (dest.parent / r).is_file()]
    if missing or len(rels) != TOTAL_FRAMES:
        raise SliceError(f"published frames.txt: {len(missing)} of {len(rels)} entries missing", 1)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(f"file '{r}'\nduration {1 / 30:.8f}" for r in rels) + "\n")
    return rels


def remote_qa(runner, shots: list[Shot], repo: Path, run_id: str,
              scene: Scene, manifest: dict) -> tuple[dict, dict]:  # fmt: skip
    """qa.sync and the per-shot gates on skavenblight over explicitly staged shots."""
    started = time.time()
    write_plan(scene, shots, repo)
    msha = stage_manifest(repo, manifest)
    local = repo / OFFBOX_REL / "qa"
    _fresh_dir(local)
    _offbox(runner, QA_HOST, repo, "qa gates",
            sync=[*QA_SYNC_FILES, PLAN_REL, MANIFEST_REL, shots[0].base, WAV_REL],
            pull_ok=[f"{OFFBOX_REL}/qa"],
            cmd=_worker_cmd("qa", QA_HOST, run_id, "--manifest-sha256", msha))  # fmt: skip
    data = _load_result(local, QA_HOST, run_id, started, "qa gates")
    _bound(data, manifest, msha, "qa gates")
    sync, gates = data.get("sync"), data.get("gates")
    if not isinstance(sync, dict) or not isinstance(gates, dict):
        raise SliceError("qa gates: malformed result", 1)
    if set(gates) != {f"shot_{s.index}" for s in shots}:
        raise SliceError("qa gates: result does not cover every shot", 1)
    if not _is_exit(sync.get("exit")) or sync.get("passed") is not (sync["exit"] == 0):
        raise SliceError("qa gates: malformed or inconsistent sync result", 1)
    for key, per_shot in gates.items():
        if not isinstance(per_shot, dict) or set(per_shot) != set(QA_GATE_NAMES):
            raise SliceError(f"qa gates: {key} must report exactly {list(QA_GATE_NAMES)}", 1)
        if not all(_is_exit(v) for v in per_shot.values()):
            raise SliceError(f"qa gates: {key} has a non-integer exit code", 1)
    return sync, gates


QA_GATE_NAMES = ("gates", "set_gates")


def _is_exit(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


# ---- worker side (runs only under media-run on mbp / gaming / skavenblight) ----------------
def _write_result(outdir: Path, data: dict) -> None:
    tmp = outdir / "result.json.tmp"
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(outdir / "result.json")  # written last: its presence marks a complete run


def worker_main(argv=None, runner=_real_runner) -> int:
    """Far end of the routed steps. Guarded first: no ffmpeg/PIL/QA before the host check."""
    p = argparse.ArgumentParser(prog="slate_stage.tools.slice_render --worker")
    p.add_argument("--worker", required=True, choices=["audio", "mux", "qa"])
    p.add_argument("--expect-host", required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--src-wav-rel", default=None, help="lab-relative pilot WAV (audio worker)")
    p.add_argument("--repo-rel", default=None, help="lab-relative repo path (audio worker)")
    p.add_argument("--manifest-sha256", default=None, help="input manifest hash (mux/qa)")
    args = p.parse_args(argv)
    try:
        host = _require_worker(args.expect_host)
        repo = Path.cwd()
        outdir = repo / OFFBOX_REL / args.worker
        _fresh_dir(outdir)  # a stale remote result can never be pulled as this run's
        outdir.mkdir(parents=True)
        base = {"run_id": args.run_id, "host": host, "worker": args.worker}
        if args.worker == "audio":
            if not args.src_wav_rel or not args.repo_rel:
                raise SliceError("--src-wav-rel and --repo-rel required", 2)
            src = _worker_lab_root(args.repo_rel, repo) / _safe_rel(
                args.src_wav_rel, "--src-wav-rel"
            )
            wav = verify_wav_slice_manifest(src, repo / WAV_REL)
            _write_result(outdir, {**base, "wav": wav})
            return 0
        if not args.manifest_sha256:
            raise SliceError("--manifest-sha256 required", 2)
        manifest = load_manifest(repo, args.manifest_sha256)
        shots, _meta, captions = load_plan(repo / PLAN_REL)

        def shot_dir(s: Shot) -> Path:
            return repo / s.rel_dir

        # every stage re-derives its inputs and must match the one immutable manifest
        wav = wav_manifest(repo / WAV_REL)
        if wav != manifest.get("wav"):
            raise SliceError(f"staged WAV {wav} differs from the input manifest", 1)
        check_frame_total(shots, shot_dir)
        digest = frames_digest(shots, shot_dir, repo)
        if digest != manifest.get("frames_digest"):
            raise SliceError("staged frames differ from the input manifest", 1)
        bound = {"manifest_sha256": args.manifest_sha256, "frames_digest": digest,
                 "wav_pcm_sha256": wav["pcm_sha256"]}  # fmt: skip
        if args.worker == "qa":
            if host != QA_HOST:
                raise SliceError(f"qa runs on {QA_HOST}, not {host}", 2)
            qa_env = ensure_qa_deps(runner)
            sync = run_sync_gate(runner, repo, env=qa_env)
            gates = run_shot_gates(runner, shots, shot_dir, repo, env=qa_env)
            _write_result(outdir, {**base, **bound, "sync": sync, "gates": gates})
            return 0
        if host not in MUX_HOSTS:
            raise SliceError(f"mux/sheet runs on {MUX_HOSTS}, not {host}", 2)
        mp4, listing = outdir / "ep09_s02_excerpt.mp4", outdir / "frames.txt"
        concat = repo / LISTING_DIR_REL / "frames.txt"  # above the shots: ffmpeg runs -safe 1
        concat.parent.mkdir(parents=True, exist_ok=True)
        rels = mux(runner, shots, shot_dir, repo / WAV_REL, mp4, concat)
        shutil.copyfile(concat, listing)
        probe = probe_mp4(runner, Path(mp4.name), cwd=outdir)
        verify_probe(probe)
        sheet = build_slice_contact_sheet(captions, {s.index: shot_dir(s) for s in shots},
                                          outdir / "contact_sheet.png")  # fmt: skip
        _write_result(outdir, {**base, **bound, "frame_listing": rels,
                               "probe": probe, "mp4_sha256": _sha256_file(mp4),
                               "sheet_sha256": _sha256_file(sheet),
                               "listing_sha256": _sha256_file(listing)})  # fmt: skip
        return 0
    except SliceError as exc:
        print(f"slice_render worker: {exc}", file=sys.stderr)
        return exc.code


def main(argv=None, runner=_real_runner) -> int:
    p = argparse.ArgumentParser(prog="slate_stage.tools.slice_render", description=__doc__)
    p.add_argument("scene", type=Path)
    p.add_argument("--hosts", default="mbp,gaming")
    p.add_argument("--profile", default="show")
    p.add_argument("--out", type=Path, default=Path("out/slice"))
    p.add_argument("--repo", type=Path, default=Path.cwd())
    p.add_argument("--pilot", type=Path, default=LAB_ROOT / "youtube-pilot")
    p.add_argument("--pil-metrics", type=Path, default=None, help="skip the PIL run (dev/tests)")
    p.add_argument("--mux-host", default=None, help="mbp or gaming (default: first of --hosts)")
    args = p.parse_args(argv)
    repo = args.repo.resolve()
    out = repo / args.out if not args.out.is_absolute() else args.out
    hosts = [h for h in args.hosts.split(",") if h]
    run_id = uuid.uuid4().hex
    try:
        from slate_stage.validate import load_scene  # control host only (needs pydantic)

        scene_path = repo / args.scene if not args.scene.is_absolute() else args.scene
        if scene_path.resolve() != (repo / SCENE_REL).resolve():
            # rendering, QA, performance and cues are all pinned to the EP09 excerpt files
            raise SliceError(f"unsupported scene {args.scene}: only {SCENE_REL} can be sliced", 2)
        scene, errors = load_scene(scene_path)
        if errors or scene is None:
            raise SliceError("scene invalid: " + "; ".join(errors), 2)
        unknown = [h for h in hosts if h not in HOST_SEC_PER_FRAME]
        if unknown:
            raise SliceError(f"unknown hosts {unknown}", 2)
        mux_host = args.mux_host or next((h for h in hosts if h in MUX_HOSTS), None)
        if mux_host not in MUX_HOSTS:
            raise SliceError(f"--mux-host must be one of {MUX_HOSTS}, got {mux_host!r}", 2)
        shots = plan_shots(scene, run_id)
        queues = assign_lpt(shots, hosts)
        _fresh_dir(repo / SHOTS_REL / run_id)  # only THIS run's tree; earlier runs are kept
        wav = remote_audio_check(runner, args.pilot, repo, run_id)
        preflight_sites(runner, hosts, repo)
        t0 = time.monotonic()
        host_wall = run_pool(runner, queues, repo, args.profile)
        blender_wall = time.monotonic() - t0

        def shot_dir(s: Shot) -> Path:
            return repo / s.rel_dir

        check_frame_total(shots, shot_dir)
        manifest = build_manifest(shots, shot_dir, repo, run_id, wav)
        mp4 = out / "ep09_s02_excerpt.mp4"
        mux_data = remote_mux(runner, mux_host, shots, repo, out, run_id, scene, manifest)
        sync, gates = remote_qa(runner, shots, repo, run_id, scene, manifest)
        if frames_digest(shots, shot_dir, repo) != manifest["frames_digest"]:
            raise SliceError("local frames changed after the input manifest was bound", 1)
        if args.pil_metrics:
            pil = _timing(json.loads(args.pil_metrics.read_text())["pil_wall_s"], blender_wall,
                          host_wall)  # fmt: skip
        else:
            pil = pil_retime(runner, args.pilot, blender_wall, host_wall)
        metrics = build_metrics(blender_wall, host_wall, pil, shots, gates, sync,
                                mux_data["mp4_sha256"], wav["pcm_sha256"])  # fmt: skip
        (out / "render_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        failed = [k for k, v in gates.items() if any(v.values())]
        if not sync["passed"] or failed:
            raise SliceError(f"gates failed: sync={sync['passed']} shots={failed}", 1)
    except SliceError as exc:
        print(f"slice_render: {exc}", file=sys.stderr)
        return exc.code
    print(f"slice_render: ok -> {out} (mp4 {mp4})")
    return 0


if __name__ == "__main__":
    sys.exit(worker_main() if "--worker" in sys.argv[1:] else main())

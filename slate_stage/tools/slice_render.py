"""Render the EP09 scene_02 excerpt shot by shot on the mbp + gaming pool, mux and gate it.

    python -m slate_stage.tools.slice_render scenes/ep09_s02_excerpt.yaml
        [--hosts mbp,gaming] [--profile show] [--out out/slice] [--repo .]
        [--pil-metrics JSON] [--pilot ~/lab/youtube-pilot]

Steps: one-time ``--site-only`` preflight per host; LPT split of the five shots over the hosts
(each host's queue strictly sequential, hosts concurrent); 1152-frame check; ffmpeg concat + mux of
the trimmed mix with PCM and ``ffprobe`` verification; ``qa.sync``, per-shot ``qa.gates`` and
``qa.set_gates``; a 5x2 contact sheet; and, strictly after the pool finished, the PIL compositor
re-timed on mbp. Writes ``render_metrics.json``. Exit 0 ok, 1 failure, 2 preflight/input failure.
The 3-of-3 vision read of ``contact_sheet.png`` is an agent step, not part of this exit code.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import threading
import time
import wave
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from slate_stage.qa.contact_sheet import STRIP_H, find_frames
from slate_stage.schema import Scene
from slate_stage.validate import load_scene

MEDIA_RUN = Path.home() / "lab" / "bin" / "media-run"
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
JAW_DRIVE_SHOTS = frozenset({4})  # only the measured shot; other Nine shots stay at baseline
SYNC_FILES = [
    "blender", "slate_stage", "tools", "bench", "assets", SCENE_REL, "scenes/ep09_s02_excerpt",
    "cache/set_art", "cache/rig_art", "cache/slice_glass",
]  # fmt: skip


class SliceError(Exception):
    def __init__(self, msg: str, code: int = 1):
        super().__init__(msg)
        self.code = code


@dataclass(frozen=True)
class Shot:
    index: int  # 1-based
    beat_id: str
    setup_id: str
    t_start: float
    frames: int
    cam: str
    tone: str

    @property
    def start_arg(self) -> str:
        return repr(self.t_start)

    @property
    def rel_dir(self) -> str:
        return f"out/slice/shots/shot_{self.index}"


def plan_shots(scene: Scene) -> list[Shot]:
    shots = []
    for i, beat in enumerate(scene.beats, 1):
        setup = beat.setup_id or ""
        cam, tone = SHOT_CAMS[setup]
        frames = round((beat.t_end - beat.t_start) * scene.meta.fps)
        shots.append(Shot(i, beat.id, setup, beat.t_start, frames, cam, tone))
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

    def work(host: str, queue: list[Shot]) -> None:
        t0 = time.monotonic()
        for shot in queue:
            res = _run(runner, render_argv(host, shot, repo, profile))
            if res.returncode != 0:
                errors.append(f"{host} shot_{shot.index}: exit {res.returncode}")
                break
        walls[host] = time.monotonic() - t0

    threads = [threading.Thread(target=work, args=(h, q)) for h, q in queues.items() if q]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise SliceError("render failed: " + "; ".join(errors), 1)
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
        n = len(find_frames(shot_dir(s)))
        if n != s.frames:
            raise SliceError(f"shot_{s.index}: {n} frames, expected {s.frames}", 1)
        total += n
    if total != TOTAL_FRAMES:
        raise SliceError(f"total {total} frames, expected {TOTAL_FRAMES}", 1)
    return total


def _pcm(path: Path, t0: float = 0.0, dur: float | None = None) -> tuple[bytes, int]:
    with wave.open(str(path), "rb") as r:
        rate = r.getframerate()
        r.setpos(round(t0 * rate))
        n = r.getnframes() - r.tell() if dur is None else round(dur * rate)
        return r.readframes(n), rate


def verify_wav_slice(src: Path, dst: Path, t0: float = EXCERPT_T0, dur: float = EXCERPT_DUR) -> str:
    want, _ = _pcm(src, t0, dur)
    got, _ = _pcm(dst)
    a, b = hashlib.sha256(want).hexdigest(), hashlib.sha256(got).hexdigest()
    if a != b:
        raise SliceError(f"trimmed wav PCM sha256 {b} != source slice {a}", 1)
    return b


def verify_audio_inputs(pilot: Path, repo: Path) -> str:
    return verify_wav_slice(pilot / "renders/ep09/scene_02_mix.wav", repo / WAV_REL)


def verify_probe(probe: dict) -> None:
    streams = probe.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), {})
    audio = next((s for s in streams if s.get("codec_type") == "audio"), {})
    if (video.get("width"), video.get("height")) != (1920, 1080):
        raise SliceError("video is not 1920x1080", 1)
    if video.get("r_frame_rate") != "30/1":
        raise SliceError(f"fps {video.get('r_frame_rate')} != 30/1", 1)
    if int(video.get("nb_read_packets", 0)) != TOTAL_FRAMES:
        raise SliceError(f"video packets {video.get('nb_read_packets')} != {TOTAL_FRAMES}", 1)
    if audio.get("codec_name") != "aac":
        raise SliceError("no aac audio stream", 1)
    if abs(float(audio.get("duration", 0)) - EXCERPT_DUR) > 0.05:
        raise SliceError(f"audio duration {audio.get('duration')} != {EXCERPT_DUR}", 1)


def probe_mp4(runner, mp4: Path) -> dict:
    res = _run(runner, ["ffprobe", "-v", "error", "-count_packets", "-show_streams",
                        "-of", "json", mp4])  # fmt: skip
    if res.returncode != 0:
        raise SliceError(f"ffprobe failed: {res.stderr}", 1)
    return json.loads(res.stdout)


def mux(runner, shots: list[Shot], shot_dir, wav: Path, out_mp4: Path, listing: Path) -> None:
    lines = []
    for s in shots:
        for _, p in sorted(find_frames(shot_dir(s)).items()):
            lines += [f"file '{p.resolve()}'", f"duration {1 / 30:.8f}"]
    listing.write_text("\n".join(lines) + "\n")
    res = _run(runner, ["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", listing,
                        "-i", wav, "-frames:v", TOTAL_FRAMES, "-r", 30, "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-ar", 48000,
                        "-map", "0:v", "-map", "1:a", out_mp4])  # fmt: skip
    if res.returncode != 0:
        raise SliceError(f"ffmpeg mux failed: {res.stderr}", 1)


def gates_argv(shot: Shot, shot_dir: Path) -> dict[str, list[str]]:
    py = [sys.executable, "-m"]
    return {
        "gates": [*py, "slate_stage.qa.gates", "--image", str(shot_dir / "preview0001.png"),
                  "--scene", SCENE_REL, "--t", repr(shot.t_start), "--framing", "punchin",
                  "--json"],
        "set_gates": [*py, "slate_stage.qa.set_gates", str(shot_dir), "--scene", SCENE_REL,
                      "--camera", shot.cam, "--glass-tone", shot.tone, "--skip-flicker", "--json"],
    }  # fmt: skip


def run_shot_gates(runner, shots: list[Shot], shot_dir, repo: Path) -> dict:
    out: dict[str, dict] = {}
    for s in shots:
        out[f"shot_{s.index}"] = {
            name: _run(runner, argv, cwd=repo).returncode
            for name, argv in gates_argv(s, shot_dir(s)).items()
        }
    return out


def run_sync_gate(runner, repo: Path) -> dict:
    res = _run(runner, [sys.executable, "-m", "slate_stage.qa.sync", repo / CUES_REL,
                        repo / PERF_REL, "--json", "--tolerance-frames", 1], cwd=repo)  # fmt: skip
    return {"passed": res.returncode == 0, "exit": res.returncode, "output": res.stdout}


def build_slice_contact_sheet(scene: Scene, shots: list[Shot], dirs: dict, out_path: Path,
                              cols: int = 2, cell_width: int = 640) -> Path:  # fmt: skip
    thumb_h = round(cell_width * 9 / 16)
    cell_h = thumb_h + STRIP_H
    cells = []
    for s in shots:
        frames = find_frames(Path(dirs[s.index]))
        for idx in (1, max(1, s.frames // 2 + 1)):
            cells.append((s, idx, frames[idx]))
    rows = -(-len(cells) // cols)
    sheet = Image.new("RGB", (cols * cell_width, rows * cell_h), (20, 20, 24))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=28)
    for i, (s, idx, path) in enumerate(cells):
        cx, cy = (i % cols) * cell_width, (i // cols) * cell_h
        sheet.paste(Image.open(path).convert("RGB").resize((cell_width, thumb_h)), (cx, cy))
        draw.rectangle([cx, cy + thumb_h, cx + cell_width - 1, cy + cell_h - 1], fill=(0, 0, 0))
        t = s.t_start + (idx - 1) / scene.meta.fps
        ty = cy + thumb_h
        draw.text((cx + 8, ty + 4), f"t={t:.2f}s", fill=(255, 255, 255), font=font)
        draw.text((cx + 8, ty + 38), f"beat: {s.beat_id}", fill=(255, 220, 120), font=font)
        draw.text((cx + 8, ty + 72), f"setup: {s.setup_id} ({s.cam})", fill=(150, 200, 255),
                  font=font)  # fmt: skip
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
    return subprocess.run(argv, capture_output=True, text=True, **kw)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv=None, runner=_real_runner) -> int:
    p = argparse.ArgumentParser(prog="slate_stage.tools.slice_render", description=__doc__)
    p.add_argument("scene", type=Path)
    p.add_argument("--hosts", default="mbp,gaming")
    p.add_argument("--profile", default="show")
    p.add_argument("--out", type=Path, default=Path("out/slice"))
    p.add_argument("--repo", type=Path, default=Path.cwd())
    p.add_argument("--pilot", type=Path, default=Path.home() / "lab/youtube-pilot")
    p.add_argument("--pil-metrics", type=Path, default=None, help="skip the PIL run (dev/tests)")
    args = p.parse_args(argv)
    repo = args.repo.resolve()
    out = repo / args.out if not args.out.is_absolute() else args.out
    hosts = [h for h in args.hosts.split(",") if h]
    try:
        scene, errors = load_scene(
            repo / args.scene if not args.scene.is_absolute() else args.scene
        )
        if errors or scene is None:
            raise SliceError("scene invalid: " + "; ".join(errors), 2)
        unknown = [h for h in hosts if h not in HOST_SEC_PER_FRAME]
        if unknown:
            raise SliceError(f"unknown hosts {unknown}", 2)
        shots = plan_shots(scene)
        queues = assign_lpt(shots, hosts)
        wav_sha = verify_audio_inputs(args.pilot, repo)
        preflight_sites(runner, hosts, repo)
        t0 = time.monotonic()
        host_wall = run_pool(runner, queues, repo, args.profile)
        blender_wall = time.monotonic() - t0

        def shot_dir(s: Shot) -> Path:
            return repo / s.rel_dir

        check_frame_total(shots, shot_dir)
        mp4 = out / "ep09_s02_excerpt.mp4"
        out.mkdir(parents=True, exist_ok=True)
        mux(runner, shots, shot_dir, repo / WAV_REL, mp4, out / "frames.txt")
        verify_probe(probe_mp4(runner, mp4))
        sync = run_sync_gate(runner, repo)
        gates = run_shot_gates(runner, shots, shot_dir, repo)
        build_slice_contact_sheet(scene, shots, {s.index: shot_dir(s) for s in shots},
                                  out / "contact_sheet.png")  # fmt: skip
        if args.pil_metrics:
            pil = _timing(json.loads(args.pil_metrics.read_text())["pil_wall_s"], blender_wall,
                          host_wall)  # fmt: skip
        else:
            pil = pil_retime(runner, args.pilot, blender_wall, host_wall)
        metrics = build_metrics(blender_wall, host_wall, pil, shots, gates, sync,
                                _sha256_file(mp4) if mp4.exists() else "", wav_sha)  # fmt: skip
        (out / "render_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        failed = [k for k, v in gates.items() if any(v.values())]
        if not sync["passed"] or failed:
            raise SliceError(f"gates failed: sync={sync['passed']} shots={failed}", 1)
    except SliceError as exc:
        print(f"slice_render: {exc}", file=sys.stderr)
        return exc.code
    print(f"slice_render: ok -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

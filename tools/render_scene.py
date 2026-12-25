"""Render a set scene with the director on a render host (stdlib only).

    python tools/render_scene.py <host> <scene> <out> [--profile P] [--frames N] [--qa]
        [--hide-cast] [--bare-set] [--timing] [--ensure-site] [--start S] [--performance P]
        [--resolution WxH]
    python tools/render_scene.py <host> --site-only

Runs ON the host (``media-run run --target <host> ... -- python tools/render_scene.py ...``):
resolves Blender as ``bench/batch.py`` does, sets ``SLATE_SITE_PACKAGES=<repo>/.bsite``, runs
``blender/director.py`` with ``--python-exit-code 1`` and returns Blender's exit code.

``--bare-set`` sets ``SLATE_SET_HOOKS=off`` for Blender (set builder only, no atmosphere, glass or
post hook); it cannot be combined with ``--timing``.

``--ensure-site`` builds ``.bsite/`` with the Blender install's own Python (no ``sh``, no
``uv``) unless it already imports ``pydantic``, ``yaml`` and ``PIL``.

``--site-only`` runs just ``--ensure-site`` (no scene or out needed). ``--start``,
``--performance`` and ``--resolution`` reach the director only when given; a relative
``--performance`` is resolved like ``scene`` and ``out``.

``--timing`` renders one frame (into ``<out>.t1``), then ``N`` frames into ``<out>``, and writes
``bench/results/<host>-<scene stem>-<profile>.json`` with
``sec_per_frame = (wall_s - wall_1_s) / (N - 1)``.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
from batch import blender_binary  # noqa: E402

SITE_PACKAGES = ("PyYAML", "pydantic", "Pillow")
SITE_IMPORT = "import sys; sys.path.insert(0, sys.argv[1]); import pydantic, yaml, PIL"
HOSTS = ("gaming", "mbp", "felix", "squig")


class SubprocessRunner:
    """The real process runner; tests replace it with a recorder."""

    def run(self, argv, env=None) -> int:
        return subprocess.run(argv, env=env, check=False).returncode

    def capture(self, argv) -> str:
        try:
            done = subprocess.run(argv, capture_output=True, text=True, check=False)
        except OSError:
            return ""
        return done.stdout


def blender_python(blender: Path) -> Path | None:
    """First ``python*`` executable in the install's ``5.3/python/bin`` directory."""
    for base in (blender.parent, blender.parent.parent / "Resources"):
        bins = base / "5.3" / "python" / "bin"
        if bins.is_dir():
            found = sorted(
                p
                for p in bins.glob("python*")
                if p.is_file() and not p.stem.endswith(("w", "-config"))
            )
            if found:
                return found[0]
    return None


def site_env(root: Path, base: dict | None = None) -> dict:
    env = dict(os.environ if base is None else base)
    env["SLATE_SITE_PACKAGES"] = str(root / ".bsite")
    return env


def director_argv(
    blender: Path,
    root: Path,
    scene: Path,
    out: Path,
    profile,
    frames: int,
    qa: bool,
    hide_cast,
    start: float | str | None = None,
    performance: Path | None = None,
    resolution: str | None = None,
    host_light_gain: str | None = None,
    host_light_volume: float | None = None,
) -> list[str]:
    argv = [
        str(blender),
        "-b",
        "--factory-startup",
        "--python-exit-code",
        "1",
        "-P",
        str(root / "blender" / "director.py"),
        "--",
        str(scene),
        str(out),
        "--frames",
        str(frames),
    ]
    if profile:
        argv += ["--profile", profile]
    if qa:
        argv.append("--qa")
    if hide_cast:
        argv.append("--hide-cast")
    if start is not None:
        argv += ["--start", str(start)]
    if performance is not None:
        argv += ["--performance", str(performance)]
    if resolution is not None:
        argv += ["--resolution", resolution]
    if host_light_gain is not None:
        argv += ["--host-light-gain", host_light_gain]
    if host_light_volume is not None:
        argv += ["--host-light-volume", str(host_light_volume)]
    return argv


def ensure_site(runner, blender: Path, root: Path) -> int:
    """Build ``.bsite/`` with the host Blender's own Python; 0 on success."""
    python = blender_python(blender)
    if python is None:
        print(f"render_scene: no Blender python found next to {blender}", file=sys.stderr)
        return 1
    site = root / ".bsite"
    if runner.run([str(python), "-c", SITE_IMPORT, str(site)]) == 0:
        print(f"render_scene: {site} already imports pydantic, yaml, PIL")
        return 0
    if runner.run([str(python), "-m", "pip", "--version"]) != 0:
        code = runner.run([str(python), "-m", "ensurepip"])
        if code != 0:
            return code
    return runner.run([str(python), "-m", "pip", "install", "--target", str(site), *SITE_PACKAGES])


def png_size(path: Path) -> tuple[int, int] | None:
    try:
        with open(path, "rb") as handle:
            head = handle.read(24)
    except OSError:
        return None
    if len(head) < 24 or head[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    return struct.unpack(">II", head[16:24])


def timing_record(host, scene, profile, frames, size, wall_s, wall_1_s, blender_version) -> dict:
    return {
        "host": host,
        "scene": scene.name,
        "profile": profile,
        "frames": frames,
        "width": size[0] if size else None,
        "height": size[1] if size else None,
        "wall_s": round(wall_s, 3),
        "wall_1_s": round(wall_1_s, 3),
        "sec_per_frame": round((wall_s - wall_1_s) / (frames - 1), 4),
        "blender": blender_version,
    }


def blender_version(runner, blender: Path) -> str:
    for line in runner.capture([str(blender), "--version"]).splitlines():
        if line.startswith("Blender "):
            return line.split()[1]
    return "unknown"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="render_scene.py", description=__doc__)
    parser.add_argument("host", choices=HOSTS)
    parser.add_argument("scene", type=Path, nargs="?", default=None)
    parser.add_argument("out", type=Path, nargs="?", default=None)
    parser.add_argument("--profile", choices=("preview", "show", "hero"), default=None)
    parser.add_argument("--frames", type=int, default=3)
    parser.add_argument("--qa", action="store_true")
    parser.add_argument("--hide-cast", action="store_true")
    parser.add_argument("--bare-set", action="store_true")
    parser.add_argument("--timing", action="store_true")
    parser.add_argument("--ensure-site", action="store_true")
    parser.add_argument("--site-only", action="store_true")
    parser.add_argument("--start", type=float, default=None)
    parser.add_argument("--performance", type=Path, default=None)
    parser.add_argument("--resolution", default=None, metavar="WxH")
    parser.add_argument("--host-light-gain", default=None, metavar="KEY,RIM")
    parser.add_argument("--host-light-volume", type=float, default=None, metavar="F")
    return parser


def main(argv=None, runner=None, clock=time.monotonic, root: Path = ROOT) -> int:
    try:
        args = build_parser().parse_args(argv)
    except SystemExit as exc:
        return 2 if exc.code else 0
    runner = runner or SubprocessRunner()
    if not args.site_only and (args.scene is None or args.out is None):
        print("render_scene: scene and out are required unless --site-only", file=sys.stderr)
        return 2
    if args.frames < 1 or (args.timing and args.frames < 2):
        print("render_scene: --frames must be >= 1 (>= 2 with --timing)", file=sys.stderr)
        return 2
    if args.bare_set and args.timing:
        print("render_scene: --bare-set cannot be combined with --timing", file=sys.stderr)
        return 2
    # Blender resolves relative frame paths against its own cwd (C:\ on gaming), so pass
    # absolute paths: frames must land under the repo for media-run to pull them.
    blender = blender_binary(args.host)
    if args.site_only:
        return ensure_site(runner, blender, root)
    args.scene = args.scene.resolve()
    args.out = args.out.resolve()
    if args.performance is not None:
        args.performance = args.performance.resolve()
    if args.ensure_site:
        code = ensure_site(runner, blender, root)
        if code != 0:
            print(f"render_scene: --ensure-site failed with exit code {code}", file=sys.stderr)
            return code or 1
    env = site_env(root)
    if args.bare_set:
        env["SLATE_SET_HOOKS"] = "off"

    def render(out: Path, frames: int) -> int:
        argv = director_argv(
            blender, root, args.scene, out, args.profile, frames, args.qa, args.hide_cast,
            args.start, args.performance, args.resolution,
            args.host_light_gain, args.host_light_volume,
        )  # fmt: skip
        return runner.run(argv, env)

    if not args.timing:
        return render(args.out, args.frames)

    probe = args.out.with_name(args.out.name + ".t1")
    started = clock()
    code = render(probe, 1)
    wall_1 = clock() - started
    if code != 0:
        return code
    started = clock()
    code = render(args.out, args.frames)
    wall = clock() - started
    if code != 0:
        return code
    profile = args.profile or "preview"
    size = png_size(args.out / "preview0001.png")
    record = timing_record(
        args.host,
        args.scene,
        profile,
        args.frames,
        size,
        wall,
        wall_1,
        blender_version(runner, blender),
    )
    results = root / "bench" / "results"
    results.mkdir(parents=True, exist_ok=True)
    target = results / f"{args.host}-{args.scene.stem}-{profile}.json"
    with open(target, "w", encoding="utf-8", newline="\n") as handle:  # LF on Windows too
        handle.write(json.dumps(record, indent=2) + "\n")
    print(f"render_scene: {target.name} sec_per_frame={record['sec_per_frame']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

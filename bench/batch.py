"""Host-side batch: one Blender process per profile; encode proof media outside git."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


LEGACY = ("eevee_full", "eevee_fast", "cycles_64")


def blender_binary(host):
    """The Blender 5.3 executable on a render host (shared with tools/render_scene.py)."""
    if host == "gaming":
        return Path.home() / "tools/blender-5.3/blender.exe"
    return Path("/Applications/Blender.app/Contents/MacOS/Blender")


def run(host, profiles=None, lights=None):
    windows = host == "gaming"
    blender = blender_binary(host)
    for profile in profiles or LEGACY:
        extra = ["--lights", str(lights)] if lights is not None else []
        subprocess.run(
            [
                str(blender),
                "-b",
                "--factory-startup",
                "--python-exit-code",
                "1",
                "-P",
                str(ROOT / "bench/run_bench.py"),
                "--",
                "--host",
                host,
                "--profile",
                profile,
                "--out",
                str(ROOT / "bench"),
                *extra,
            ],
            check=True,
        )
        if profile == "eevee_full":
            tag = profile if lights is None else f"{profile}-l{lights}"
            os.chdir(ROOT / "bench/out" / host / tag)
            base = [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-framerate",
                "48/5",
                "-start_number",
                "1",
                "-i",
                "frame%04d.png",
            ]
            subprocess.run(
                [
                    *base,
                    "-c:v",
                    "h264_nvenc" if windows else "h264_videotoolbox",
                    "-pix_fmt",
                    "yuv420p",
                    "-b:v",
                    "6M",
                    f"{host}.mp4",
                ],
                check=True,
            )
            subprocess.run(
                [
                    *base,
                    "-vf",
                    "select='not(mod(n,9))',scale=400:225,tile=3x2",
                    "-frames:v",
                    "1",
                    f"{host}.png",
                ],
                check=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("host", choices=("gaming", "mbp", "felix", "squig"))
    parser.add_argument(
        "--profile", action="append", dest="profiles", help="run only this profile (repeatable)"
    )
    parser.add_argument("--lights", type=int, default=None, help="N-light bank for every profile")
    ns = parser.parse_args()
    run(ns.host, ns.profiles, ns.lights)

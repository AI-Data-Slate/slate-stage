"""Host-side batch: one Blender process per profile; encode proof media outside git."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run(host):
    windows = host == "gaming"
    blender = (
        Path.home() / "tools/blender-5.3/blender.exe"
        if windows
        else Path("/Applications/Blender.app/Contents/MacOS/Blender")
    )
    for profile in ("eevee_full", "eevee_fast", "cycles_64"):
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
            ],
            check=True,
        )
        if profile == "eevee_full":
            os.chdir(ROOT / "bench/out" / host / profile)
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
    parser.add_argument("host", choices=("gaming", "mbp", "felix"))
    run(parser.parse_args().host)

"""Self-contained remote Colab render script (no inline source patching).

Runs on a fresh Google Colab VM, normally through
``media-run run --target colab -- python tools/colab_render.py ...``. It

1. downloads and SHA256-verifies the Blender 5.3.1 Linux tarball,
2. clones ``--ref`` of slate-stage (the Linux GPU device logic lives in ``blender/profiles.py``),
3. builds ``.bsite/`` with Blender's own Python (``pip install --target``),
4. renders ``--scene`` with ``blender/director.py`` under Xvfb + NVIDIA GLX,
5. writes ``--tar-out``: ``preview*.png`` at the archive root, no directory entries.

Nothing here runs on import; ``tests/test_colab_render.py`` pins the pure helpers.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

BLENDER_VERSION = "5.3.1"
BLENDER_BASE = "https://download.blender.org/release/Blender5.3/"
BLENDER_TAR = f"blender-{BLENDER_VERSION}-linux-x64.tar.xz"
REPO_URL = "https://github.com/AI-Data-Slate/slate-stage.git"
WORKDIR = Path("/content")
SITE_PACKAGES = ["PyYAML", "pydantic", "Pillow"]
XVFB = ["xvfb-run", "-a", "-s", "-screen 0 1920x1080x24"]


def progress(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(cmd: list[str], env: dict | None = None, timeout: int = 600) -> None:
    progress(f"RUN: {' '.join(cmd)}")
    full_env = dict(os.environ)
    full_env.update(env or {})
    if subprocess.run(cmd, env=full_env, timeout=timeout).returncode:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="colab_render", description=__doc__.splitlines()[0])
    p.add_argument("--scene", required=True, help="scene.yaml, relative to the repo root")
    p.add_argument("--profile", choices=("preview", "show", "hero"), default="show")
    p.add_argument("--frames", type=int, default=48)
    p.add_argument("--resolution", default=None, metavar="WxH")
    p.add_argument("--start", type=float, default=None)
    p.add_argument("--performance", default=None, help="performance.json, relative to repo root")
    p.add_argument("--ref", default="main", help="slate-stage git ref to render with")
    p.add_argument("--out", default=str(WORKDIR / "work" / "out"), help="render output directory")
    p.add_argument("--tar-out", default=str(WORKDIR / "work" / "preview.tar"))
    return p


def shot_argv(
    blender: Path,
    repo: Path,
    scene: str,
    out: Path,
    profile: str,
    frames: int,
    resolution: str | None = None,
    start: float | None = None,
    performance: str | None = None,
) -> list[str]:
    """The Xvfb-wrapped Blender argv for one director render."""
    argv = [
        *XVFB,
        str(blender),
        "-b",
        "--factory-startup",
        "--python-exit-code",
        "1",
        "-P",
        str(repo / "blender" / "director.py"),
        "--",
        str(repo / scene),
        str(out),
        "--profile",
        profile,
        "--frames",
        str(frames),
    ]
    if start is not None:
        argv += ["--start", str(start)]
    if performance is not None:
        argv += ["--performance", str(repo / performance)]
    if resolution is not None:
        argv += ["--resolution", resolution]
    return argv


def shot_env(repo: Path) -> dict:
    return {"SLATE_SITE_PACKAGES": str(repo / ".bsite"), "__GLX_VENDOR_LIBRARY_NAME": "nvidia"}


def bsite_install_cmd(python: Path, repo: Path) -> list[str]:
    """Install the director's pure-Python deps into ``<repo>/.bsite`` with Blender's Python."""
    return [str(python), "-m", "pip", "install", "--target", str(repo / ".bsite"), *SITE_PACKAGES]


def blender_python(blender_dir: Path) -> Path:
    bins = blender_dir / "5.3" / "python" / "bin"
    found = sorted(
        p for p in bins.glob("python*") if p.is_file() and not p.stem.endswith("-config")
    )
    if not found:
        raise RuntimeError(f"no Blender python under {bins}")
    return found[0]


def write_tar_out(out_dir: Path, tar_path: Path) -> list[str]:
    """Pack ``preview*.png`` from ``out_dir`` at the archive root (no directory entries)."""
    frames = sorted(p for p in Path(out_dir).glob("preview*.png") if p.is_file())
    if not frames:
        raise RuntimeError(f"no preview*.png in {out_dir}")
    Path(tar_path).parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "w") as tf:
        for f in frames:
            tf.add(f, arcname=f.name, recursive=False)
    return [f.name for f in frames]


def verify_sha256(tarball: Path, checksums: str) -> None:
    expected = next(
        (line.split()[0] for line in checksums.splitlines() if BLENDER_TAR in line), None
    )
    if not expected:
        raise RuntimeError("No linux tarball checksum found")
    actual = hashlib.sha256(tarball.read_bytes()).hexdigest()
    if actual != expected:
        raise RuntimeError(f"SHA256 mismatch: expected {expected}, got {actual}")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    t0 = time.time()
    tarball = WORKDIR / BLENDER_TAR
    run(["curl", "-sSL", "--retry", "3", "-o", str(tarball), BLENDER_BASE + BLENDER_TAR])
    sha_file = WORKDIR / "checksums.txt"
    run(["curl", "-sSL", "-o", str(sha_file), BLENDER_BASE + f"blender-{BLENDER_VERSION}.sha256"])
    verify_sha256(tarball, sha_file.read_text())
    progress("Checksum verified")
    run(["tar", "-xf", str(tarball), "-C", str(WORKDIR)])
    blender_dir = next(d for d in WORKDIR.glob("blender-*") if d.is_dir())

    repo = WORKDIR / "slate-stage"
    run(["git", "clone", "-q", REPO_URL, str(repo)])
    run(["git", "-C", str(repo), "checkout", "-q", args.ref])
    run(bsite_install_cmd(blender_python(blender_dir), repo))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cmd = shot_argv(
        blender_dir / "blender",
        repo,
        args.scene,
        out,
        args.profile,
        args.frames,
        args.resolution,
        args.start,
        args.performance,
    )
    run(cmd, env=shot_env(repo), timeout=3600)
    names = write_tar_out(out, Path(args.tar_out))
    progress(f"packed {len(names)} frames into {args.tar_out} in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Self-contained remote Colab render script (no inline source patching).

Runs on a fresh Google Colab VM, normally through
``media-run run --target colab -- python tools/colab_render.py ...``. It

1. downloads and SHA256-verifies the Blender 5.3.1 Linux tarball,
2. picks the repo: the synchronized working tree when ``--scene`` is given and ``cwd`` carries
   ``blender/director.py`` (keeps branch edits, private scenes, staged artwork), else a clone
   checked out at ``--commit`` (verified) or ``--ref`` (default ``main``),
3. without ``--scene``: runs the standalone benchmark ``bench/run_bench.py --frames N``;
4. with ``--scene``: builds ``.bsite/`` with Blender's own Python and renders with
   ``blender/director.py`` under Xvfb + NVIDIA GLX, requiring the complete fresh
   ``preview0001..N.png`` sequence,
5. writes ``--tar-out`` (``.tar.gz``): ``preview*.png`` at the archive root, no directory entries.

Nothing here runs on import; ``tests/test_colab_render.py`` pins the pure helpers.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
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
BENCH_PROFILES = ("cycles_64", "eevee_fast", "eevee_show", "eevee_show_ref")
FRAME_RE = re.compile(r"preview\d{4,}\.png")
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
    p.add_argument("--scene", default=None, help="scene.yaml (repo-relative); omit for benchmark")
    p.add_argument("--profile", choices=("preview", "show", "hero"), default="show")
    p.add_argument("--frames", type=int, default=48)
    p.add_argument("--resolution", default=None, metavar="WxH")
    p.add_argument("--start", type=float, default=None)
    p.add_argument("--performance", default=None, help="performance.json, relative to repo root")
    p.add_argument("--ref", default="main", help="git ref to clone when no synced tree is present")
    p.add_argument("--commit", default=None, help="exact commit SHA to check out (wins over --ref)")
    p.add_argument(
        "--bench-profile",
        choices=BENCH_PROFILES,
        default="cycles_64",
        help="bench profile when no --scene",
    )
    p.add_argument("--out", default="out/colab_render", help="render output directory")
    p.add_argument("--tar-out", default=None, help="write a .tar.gz of preview*.png here")
    return p


def checkout_target(args: argparse.Namespace) -> str:
    """The git revision to render: ``--commit`` if given, else ``--ref`` (never a pinned SHA)."""
    return args.commit or args.ref


def synced_repo(cwd: Path, scene: str | None) -> Path | None:
    """``cwd`` when media-run synced a working tree (carries ``blender/director.py``)."""
    if scene is not None and (cwd / "blender" / "director.py").is_file():
        return cwd
    return None


def verify_commit(actual: str, requested: str | None) -> None:
    """Raise unless the checked-out ``actual`` SHA matches an explicit ``requested`` SHA."""
    if requested is None:
        return
    if not re.fullmatch(r"[0-9a-fA-F]{7,40}", requested):
        raise RuntimeError(f"--commit must be a hex SHA (got {requested!r})")
    if not actual.lower().startswith(requested.lower()):
        raise RuntimeError(f"checked out {actual}, expected commit {requested}")


def resolve_revision(repo: Path, target: str) -> str:
    """Resolve ``target`` to a full commit SHA; ``RuntimeError`` unless it names a commit.

    ``git checkout <name>`` also accepts a tracked file as a pathspec and leaves HEAD alone, so
    the ref is resolved with ``rev-parse --verify <target>^{commit}`` first.
    """
    if not target or target.startswith("-"):
        raise RuntimeError(f"invalid git ref {target!r}")
    for name in (target, f"origin/{target}"):  # a clone only has local ``main``
        done = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "--verify", "-q", f"{name}^{{commit}}"],
            capture_output=True,
            text=True,
        )
        sha = done.stdout.strip()
        if done.returncode == 0 and re.fullmatch(r"[0-9a-f]{40}", sha):
            return sha
    raise RuntimeError(f"ref {target!r} does not resolve to a commit")


def expected_frame_names(frames: int) -> list[str]:
    if frames < 1:
        raise RuntimeError(f"--frames must be positive (got {frames})")
    return [f"preview{i:04d}.png" for i in range(1, frames + 1)]


def clean_stale_frames(out_dir: Path) -> None:
    """Remove numbered ``preview####.png`` frames of earlier runs (nothing else, e.g. a
    ``preview_reference.png``) so only this run's frames can pass."""
    for old in Path(out_dir).glob("preview*.png"):
        if FRAME_RE.fullmatch(old.name):
            old.unlink()


def validate_frames(out_dir: Path, frames: int, since: float) -> list[Path]:
    """The complete, fresh, regular-file ``preview0001..N.png`` sequence, else ``RuntimeError``."""
    paths = []
    for name in expected_frame_names(frames):
        path = Path(out_dir) / name
        if path.is_symlink() or not path.is_file():
            raise RuntimeError(f"missing or non-regular frame {path}")
        st = path.stat()
        if st.st_size <= 0:
            raise RuntimeError(f"empty frame {path}")
        if st.st_mtime < since:
            raise RuntimeError(f"stale frame {path} (older than this run)")
        paths.append(path)
    wanted = {p.name for p in paths}
    extra = sorted(
        p.name
        for p in Path(out_dir).glob("preview*.png")
        if FRAME_RE.fullmatch(p.name) and p.name not in wanted
    )
    if extra:
        raise RuntimeError(f"unexpected extra frames {extra[:3]}")
    return paths


def bench_argv(blender: Path, repo: Path, profile: str, out: Path, frames: int) -> list[str]:
    """Standalone benchmark: ``bench/run_bench.py`` inside Blender (no ``.bsite``/``cache``)."""
    xvfb = XVFB if profile.startswith("eevee") else []
    return [
        *xvfb,
        str(blender),
        "-b",
        "--factory-startup",
        "--python-exit-code",
        "1",
        "-P",
        str(repo / "bench" / "run_bench.py"),
        "--",
        "--host",
        "colab",
        "--profile",
        profile,
        "--out",
        str(out),
        "--frames",
        str(frames),
    ]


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
    """The Xvfb-wrapped Blender argv for one director render (absolute scene/out paths)."""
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
        str(Path(out).resolve()),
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


def write_tar_out(out_dir: Path, tar_path: Path, names: list[str] | None = None) -> list[str]:
    """Pack regular ``preview*.png`` files at the root of a ``.tar.gz`` (no directory entries)."""
    out_dir = Path(out_dir)
    if names is None:
        frames = sorted(
            p
            for p in out_dir.glob("preview*.png")
            if FRAME_RE.fullmatch(p.name) and p.is_file() and not p.is_symlink()
        )
    else:
        frames = [out_dir / n for n in names]
    if not frames:
        raise RuntimeError(f"no preview*.png in {out_dir}")
    for f in frames:
        if f.is_symlink() or not f.is_file():
            raise RuntimeError(f"refusing non-regular frame {f}")
    Path(tar_path).parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "w:gz") as tf:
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
    if args.frames < 1:
        print("colab_render: --frames must be positive", file=sys.stderr)
        return 2
    t0 = time.time()
    tarball = WORKDIR / BLENDER_TAR
    run(["curl", "-sSL", "--retry", "3", "-o", str(tarball), BLENDER_BASE + BLENDER_TAR])
    sha_file = WORKDIR / "checksums.txt"
    run(["curl", "-sSL", "-o", str(sha_file), BLENDER_BASE + f"blender-{BLENDER_VERSION}.sha256"])
    verify_sha256(tarball, sha_file.read_text())
    progress("Checksum verified")
    run(["tar", "-xf", str(tarball), "-C", str(WORKDIR)])
    blender_dir = next(d for d in WORKDIR.glob("blender-*") if d.is_dir())
    blender = blender_dir / "blender"

    repo = synced_repo(Path.cwd(), args.scene)
    if repo is None:
        repo = WORKDIR / "slate-stage"
        run(["git", "clone", "-q", REPO_URL, str(repo)])
        wanted = resolve_revision(repo, checkout_target(args))
        run(["git", "-C", str(repo), "checkout", "-q", "--detach", wanted])
        head = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        verify_commit(head, args.commit)
        if head != wanted:
            raise RuntimeError(f"checked out {head}, expected {wanted} ({checkout_target(args)})")
        progress(f"cloned {checkout_target(args)} at {head}")
    else:
        progress(f"using synced working tree {repo} (--commit/--ref not applied)")

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    since = time.time()
    if args.scene is None:
        run(
            bench_argv(blender, repo, args.bench_profile, out, args.frames),
            env={"__GLX_VENDOR_LIBRARY_NAME": "nvidia"},
            timeout=3600,
        )
        result = out / "results" / f"colab-{args.bench_profile}.json"
        if not result.is_file() or result.stat().st_mtime < since:
            raise RuntimeError(f"benchmark wrote no fresh {result}")
        progress(f"benchmark done in {time.time() - t0:.0f}s: {result}")
        return 0

    run(bsite_install_cmd(blender_python(blender_dir), repo))
    clean_stale_frames(out)
    since = time.time()
    cmd = shot_argv(
        blender,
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
    names = [p.name for p in validate_frames(out, args.frames, since)]
    if args.tar_out:
        write_tar_out(out, Path(args.tar_out).resolve(), names)
        progress(f"packed {len(names)} frames into {args.tar_out} in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Self-contained remote Colab benchmark script.

Runs on a fresh Google Colab VM via `colab run --gpu L4 --timeout 0 tools/colab_render.py`.
Downloads Blender 5.3.1 Linux tarball, fetches repo at pinned commit, runs EEVEE (xvfb + NVIDIA GL)
and Cycles (OptiX) benchmark profiles, outputs JSON timing results with device verification.
"""
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

BLENDER_VERSION = "5.3.1"
BLENDER_BASE = "https://download.blender.org/release/Blender5.3/"
BLENDER_TAR = f"blender-{BLENDER_VERSION}-linux-x64.tar.xz"
REPO_COMMIT = "6b0624a1bcd3b676742fbd3218605f544d995160"
REPO_URL = "https://github.com/AI-Data-Slate/slate-stage.git"
WORKDIR = Path("/content")
FRAMES = 12


def progress(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(cmd, env=None, timeout=600):
    progress(f"RUN: {' '.join(cmd)}")
    full_env = dict(os.environ)
    if env:
        full_env.update(env)
    result = subprocess.run(cmd, env=full_env, timeout=timeout)
    if result.returncode:
        raise RuntimeError(f"Command failed ({result.returncode}): {' '.join(cmd)}")
    return result


def main():
    t0 = time.time()
    progress(f"START {REPO_COMMIT[:7]}")

    tarball = WORKDIR / BLENDER_TAR
    run(
        ["curl", "-sSL", "--retry", "3", "-o", str(tarball), BLENDER_BASE + BLENDER_TAR],
        timeout=600,
    )

    sha_file = WORKDIR / "checksums.txt"
    run(
        ["curl", "-sSL", "-o", str(sha_file), BLENDER_BASE + f"blender-{BLENDER_VERSION}.sha256"],
        timeout=60,
    )
    expected = next((line.split()[0] for line in sha_file.read_text().splitlines()
                     if BLENDER_TAR in line), None)
    if not expected:
        raise RuntimeError("No linux tarball checksum found")
    actual = hashlib.sha256(tarball.read_bytes()).hexdigest()
    if actual != expected:
        raise RuntimeError(f"SHA256 mismatch: expected {expected}, got {actual}")
    progress("Checksum verified")

    run(["tar", "-xf", str(tarball), "-C", str(WORKDIR)])
    blender_dir = next(d for d in WORKDIR.glob("blender-*") if d.is_dir())
    blender = blender_dir / "blender"

    repo = WORKDIR / "slate-stage"
    run(["git", "clone", "-q", REPO_URL, str(repo)])
    run(["git", "-C", str(repo), "checkout", "-q", REPO_COMMIT])

    # Patch bench_scene for Linux headless GPU
    scene_py = repo / "bench" / "bench_scene.py"
    src = scene_py.read_text()
    src = src.replace(
        'backend = "OPTIX" if sys.platform == "win32" else "METAL"',
        'backend = "OPTIX" if sys.platform in ("win32", "linux") else "METAL"',
    )
    # Linux: EEVEE uses OpenGL via NVIDIA GLX under Xvfb; accept NVIDIA vendor
    linux_check = (
        'if sys.platform == "linux":\n'
        '            if "llvmpipe" in device.lower() or "software" in device.lower():\n'
        '                raise RuntimeError(f"Software renderer: {vendor} / {device}")\n'
        '            if "nvidia" not in vendor.lower() and "nvidia" not in device.lower():\n'
        '                raise RuntimeError(f"Unexpected EEVEE vendor: {vendor} / {device}")\n'
        '        elif sys.platform == "win32":\n'
        '            if "rtx 3080" not in device.lower():'
    )
    src = src.replace(
        'if sys.platform == "win32":\n            if "rtx 3080" not in device.lower():',
        linux_check,
    )
    src = src.replace(
        "s.frame_start, s.frame_end = 1, 48",
        f"s.frame_start, s.frame_end = 1, {FRAMES}",
    )
    src = src.replace(
        'elif backend != "METAL" or "apple" not in vendor.lower():',
        'elif sys.platform == "darwin" and (backend != "METAL" or "apple" not in vendor.lower()):',
    )
    scene_py.write_text(src)

    run_bench_py = repo / "bench" / "run_bench.py"
    run_bench_py.write_text(run_bench_py.read_text().replace("FRAMES = 48", f"FRAMES = {FRAMES}"))

    progress(f"Patched bench scripts for Linux + {FRAMES} frames")

    results = {}
    out = WORKDIR / "bench_out"
    out.mkdir(exist_ok=True)

    for profile in ("eevee_fast", "eevee_full", "cycles_64"):
        progress(f"=== {profile} ===")
        start = time.time()
        log_file = WORKDIR / f"bench_{profile}.log"
        try:
            cmd = [
                str(blender),
                "-b",
                "--factory-startup",
                "--python-exit-code",
                "1",
                "-P",
                str(run_bench_py),
                "--",
                "--host",
                "colab",
                "--profile",
                profile,
                "--out",
                str(out),
            ]
            env = dict(os.environ)
            if profile.startswith("eevee"):
                # EEVEE on headless Linux needs Xvfb + NVIDIA GLX
                cmd = ["xvfb-run", "-a", "-s", "-screen 0 1920x1080x24"] + cmd
                env["__GLX_VENDOR_LIBRARY_NAME"] = "nvidia"
            full_env = dict(os.environ)
            full_env.update(env)
            with log_file.open("w") as log:
                result = subprocess.run(
                    cmd, env=full_env, timeout=360, stdout=log, stderr=subprocess.STDOUT
                )
            elapsed = time.time() - start
            if result.returncode:
                tail = "\n".join(log_file.read_text().splitlines()[-30:])
                progress(f"{profile} log tail:\n{tail}")
                raise RuntimeError(f"Blender exit {result.returncode}")
            results[profile] = {"status": "ok", "wall_s": round(elapsed, 3)}
            progress(f"{profile}: {elapsed:.1f}s")
        except Exception as e:
            elapsed = time.time() - start
            tail = "\n".join(log_file.read_text().splitlines()[-20:]) if log_file.exists() else ""
            results[profile] = {
                "status": "error",
                "wall_s": round(elapsed, 3),
                "error": str(e),
                "log_tail": tail,
            }
            progress(f"{profile}: ERROR after {elapsed:.1f}s: {e}")

    summary = {
        "blender": BLENDER_VERSION,
        "commit": REPO_COMMIT,
        "frames": FRAMES,
        "total_wall_s": round(time.time() - t0, 3),
        "profiles": results,
    }
    progress("SUMMARY_JSON=" + json.dumps(summary))


if __name__ == "__main__":
    main()
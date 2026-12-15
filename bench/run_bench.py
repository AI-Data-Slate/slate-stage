"""Render one profile and record wall time + device. Invoked inside Blender:

    blender -b --factory-startup -P bench/run_bench.py -- \
        --host HOST --profile PROFILE --out DIR [--lights N] [--frames N]

Renders 48 frames (1920x1080; ``--frames`` overrides, but the recorded baselines are valid
only at 48), writes DIR/out/<HOST>/<PROFILE>/frameNNNN.png and
DIR/results/<HOST>-<PROFILE>.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import bpy  # noqa: E402  (only runs inside Blender)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bench_scene  # noqa: E402

FRAMES = 48


def expected_frames() -> int:
    """Frame count for this run: ``SLATE_BENCH_FRAMES`` (set by ``--frames``) else ``FRAMES``."""
    return int(os.environ.get("SLATE_BENCH_FRAMES", FRAMES))


def measure(host: str, profile: str, out_dir: Path, lights: int | None = None) -> dict:
    tag = profile if lights is None else f"{profile}-l{lights}"
    frames = out_dir / "out" / host / tag
    frames.mkdir(parents=True, exist_ok=True)
    count = expected_frames()
    device = bench_scene.build(profile, 6 if lights is None else lights)
    if count < 1:
        raise RuntimeError(f"{profile}: frame count must be positive (got {count})")
    for stale in frames.glob("frame*.png"):  # isolate this run from earlier ones
        stale.unlink()
    bpy.context.scene.render.filepath = str(frames / "frame")
    wall_start = time.time()
    start = time.perf_counter()
    status = bpy.ops.render.render(animation=True)
    wall = time.perf_counter() - start
    if status is not None and "FINISHED" not in status:
        raise RuntimeError(f"{profile}: render did not finish ({sorted(status)})")
    produced = sorted(frames.glob("frame*.png"))
    if len(produced) != count:
        raise RuntimeError(f"{profile}: expected {count} frames, got {len(produced)}")
    for path in produced:
        if path.is_symlink() or not path.is_file():
            raise RuntimeError(f"{profile}: non-regular frame {path}")
        stat = path.stat()
        if stat.st_size <= 0 or stat.st_mtime < wall_start - 1:
            raise RuntimeError(f"{profile}: empty or stale frame {path}")
    record = dict(
        host=host,
        profile=profile,
        frames=count,
        width=1920,
        height=1080,
        wall_s=round(wall, 3),
        sec_per_frame=round(wall / count, 4),
        **device,
    )
    if lights is not None:
        record["lights"] = lights
    if sys.platform == "darwin":
        import resource

        record["process_peak_rss_kb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    results = out_dir / "results"
    results.mkdir(parents=True, exist_ok=True)
    (results / f"{host}-{tag}.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record), flush=True)
    return record


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True)
    ap.add_argument("--profile", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lights", type=int, default=None, help="N-light bank; tags <profile>-l<N>")
    ap.add_argument("--frames", type=int, default=FRAMES, help="frames to render (baselines: 48)")
    args = ap.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    os.environ["SLATE_BENCH_FRAMES"] = str(args.frames)
    measure(args.host, args.profile, Path(args.out), args.lights)


if __name__ == "__main__":
    main()

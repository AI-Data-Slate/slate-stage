"""Render one profile and record wall time + device. Invoked inside Blender:

    blender -b --factory-startup -P bench/run_bench.py -- \
        --host HOST --profile PROFILE --out DIR

Renders 48 frames (1920x1080), writes DIR/out/<HOST>/<PROFILE>/frameNNNN.png and
DIR/results/<HOST>-<PROFILE>.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import bpy  # noqa: E402  (only runs inside Blender)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bench_scene  # noqa: E402

FRAMES = 48


def measure(host: str, profile: str, out_dir: Path, lights: int | None = None) -> dict:
    tag = profile if lights is None else f"{profile}-l{lights}"
    frames = out_dir / "out" / host / tag
    frames.mkdir(parents=True, exist_ok=True)
    device = bench_scene.build(profile, 6 if lights is None else lights)
    bpy.context.scene.render.filepath = str(frames / "frame")
    start = time.perf_counter()
    bpy.ops.render.render(animation=True)
    wall = time.perf_counter() - start
    produced = [p for p in sorted(frames.glob("frame*.png"))]
    if len(produced) != FRAMES:
        raise RuntimeError(f"{profile}: expected {FRAMES} frames, got {len(produced)}")
    record = dict(
        host=host,
        profile=profile,
        frames=FRAMES,
        width=1920,
        height=1080,
        wall_s=round(wall, 3),
        sec_per_frame=round(wall / FRAMES, 4),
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
    args = ap.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    measure(args.host, args.profile, Path(args.out), args.lights)


if __name__ == "__main__":
    main()

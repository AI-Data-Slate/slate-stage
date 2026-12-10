"""Quick single-frame smoke: builds the scene, renders one 640x360 ffame, prints device.

Usage: blender -b --factory-startup -P bench/smoke.py -- --profile eevee_fast --out PATH
"""

import argparse
import sys
from pathlib import Path

import bpy

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bench_scene  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = bench_scene.build(args.profile)
    bpy.context.scene.render.resolution_x, bpy.context.scene.render.resolution_y = 640, 360
    bpy.context.scene.render.resolution_percentage = 100
    bpy.context.scene.frame_set(1)
    bpy.context.scene.render.filepath = str(out / "smoke")
    bpy.context.scene.render.image_settings.file_format = "PNG"
    bpy.ops.render.render(write_still=True)
    print("DEVICE:", device, flush=True)


if __name__ == "__main__":
    main()

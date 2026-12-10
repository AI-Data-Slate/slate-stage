#!/bin/sh
# Smoke-test the director stub on a host with Blender installed.
# Usage: media-run run --target mbp --dir <repo> --env SLATE_SITE_PACKAGES=<site-packages> \
#          -- sh tools/smoke_blender.sh
set -eu
BASE="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
cd "$BASE"
mkdir -p out
BLENDER="${BLENDER:-/Applications/Blender.app/Contents/MacOS/Blender}"
"$BLENDER" -b --factory-startup -P blender/director.py -- \
  scenes/sample.yaml out --frames 2 --fast --resolution 320x180
ls -la out/
test -f out/scene.glb
test -f out/preview0001.png

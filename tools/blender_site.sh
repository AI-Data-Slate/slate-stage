#!/bin/sh
# Build .bsite/ with the Python packages Blender's embedded interpreter needs
# to run blender/director.py (PyYAML, pydantic, Pillow).
#
# Usage (on a render host, from the repo root):
#   sh tools/blender_site.sh [path/to/blender-python]
#
# The default path is the macOS Blender 5.3 app bundle. Override BLENDER_PY
# for other hosts, e.g. a Linux tarball:
#   BLENDER_PY=/opt/blender/5.3/python/bin/python3.13 sh tools/blender_site.sh
set -eu

BASE="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
cd "$BASE"

BLENDER_PY="${BLENDER_PY:-/Applications/Blender.app/Contents/Resources/5.3/python/bin/python3.13}"
if [ "$#" -gt 0 ]; then
  BLENDER_PY="$1"
fi

# uv often lives outside PATH on media hosts (mise/Homebrew shells add it).
if ! command -v uv >/dev/null 2>&1; then
  for _uv in "$HOME/.local/bin/uv" /opt/homebrew/bin/uv /usr/local/bin/uv; do
    if [ -x "$_uv" ]; then
      UV="$_uv"
      break
    fi
  done
else
  UV="$(command -v uv)"
fi
if [ -z "${UV:-}" ]; then
  echo "uv not found on PATH; install it first" >&2
  exit 1
fi

if [ ! -x "$BLENDER_PY" ]; then
  echo "Blender embedded Python not found: $BLENDER_PY" >&2
  exit 1
fi

"$UV" pip install --python "$BLENDER_PY" --target .bsite pyyaml 'pydantic>=2' pillow
echo "Built .bsite/ for $BLENDER_PY"
echo "Now run Blender with: SLATE_SITE_PACKAGES=$PWD/.bsite"

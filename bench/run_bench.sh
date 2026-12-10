#!/bin/sh
# Host-side batch runner (optional convenience). The canonical entry is bench/batch.py,
# which loops all three profiles and builds proof media. media-run dispatches either
# directly; batch.py is what the benchmark uses.
#
#   BLENDER   path to the Blender binary (required)
#   HOST      host label (default: $HOSTNAME)
#   PROFILE   one of eevee_fast | eevee_full | cycles_64 (default: eevee_full)
#   OUTDIR    results dir (default: <repo>/bench)
set -eu
BASE="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
cd "$BASE"
HOST="${HOST:-$(hostname)}"
PROFILE="${PROFILE:-eevee_full}"
OUTDIR="${OUTDIR:-$BASE/bench}"
mkdir -p "$OUTDIR/results"
"$BLENDER" -b --factory-startup --python-exit-code 1 -P bench/run_bench.py -- \
  --host "$HOST" --profile "$PROFILE" --out "$OUTDIR"

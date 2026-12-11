#!/bin/sh
# Run Rhubarb Lip Sync on sliced per-turn WAVs inside a staged work directory.
# Intended to run on skavenblight via media-run:
#   media-run run --target skavenblight --dir <repo> \
#     --sync tools/rhubarb_turns.sh --sync work/ep09_scene_02 \
#     --pull work/ep09_scene_02/rhubarb --force-pull \
#     -- sh tools/rhubarb_turns.sh work/ep09_scene_02 [pocketSphinx|phonetic] [turn_00 ...]
set -eu

if [ $# -lt 1 ]; then
    echo "Usage: $0 <work_dir> [recognizer] [turn_stem ...]" >&2
    exit 2
fi

WORK_DIR="$1"
shift

RECOGNIZER="pocketSphinx"
if [ $# -ge 1 ]; then
    case "$1" in
        pocketSphinx|phonetic)
            RECOGNIZER="$1"
            shift
            ;;
    esac
fi

if [ -n "${RHUBARB:-}" ]; then
    RHUBARB_BIN="$RHUBARB"
elif [ -x /opt/media-worker/venv/bin/rhubarb ]; then
    RHUBARB_BIN="/opt/media-worker/venv/bin/rhubarb"
else
    RHUBARB_BIN="$(command -v rhubarb || true)"
fi

if [ -z "$RHUBARB_BIN" ] || [ ! -x "$RHUBARB_BIN" ]; then
    echo "ERROR: rhubarb binary not found (checked /opt/media-worker/venv/bin/rhubarb and PATH)" >&2
    exit 1
fi

OUT_DIR="$WORK_DIR/rhubarb"
mkdir -p "$OUT_DIR"

run_turn() {
    stem="$1"
    wav="$WORK_DIR/${stem}.wav"
    txt="$WORK_DIR/${stem}.txt"
    out="$OUT_DIR/${stem}.json"
    if [ ! -f "$wav" ]; then
        echo "ERROR: missing turn WAV: $wav" >&2
        exit 1
    fi
    if [ "$RECOGNIZER" = "phonetic" ]; then
        "$RHUBARB_BIN" -q -f json --extendedShapes GHX -r phonetic -o "$out" "$wav"
    elif [ -f "$txt" ]; then
        "$RHUBARB_BIN" -q -f json --extendedShapes GHX --dialogFile "$txt" -o "$out" "$wav"
    else
        "$RHUBARB_BIN" -q -f json --extendedShapes GHX -o "$out" "$wav"
    fi
}

if [ $# -gt 0 ]; then
    for stem in "$@"; do
        run_turn "$stem"
    done
else
    found=0
    for wav in "$WORK_DIR"/turn_*.wav; do
        [ -f "$wav" ] || continue
        found=1
        base="$(basename "$wav" .wav)"
        run_turn "$base"
    done
    if [ "$found" -eq 0 ]; then
        echo "ERROR: no turn_*.wav files in $WORK_DIR" >&2
        exit 1
    fi
fi

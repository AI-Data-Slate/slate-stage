"""Run the per-frame parchment clearance gate over a real Scene skull track.

    uv run python -m slate_stage.tools.scroll_clearance \\
        --art cache/rig_art/skull_mk3 --motion <scroll_motion.npz> [--out clearance.json]

``--motion`` is the private scroll-v7 bake (``kit7/scroll_motion.npz``: ``root`` = the 3,671-frame
Scene 05 skull carrier). The npz is read with the standard library only (no numpy) and is never
copied into the repo. The skull roll becomes the engine ``tilt`` channel (clamped to the rig's
+/-5 degrees) and the skull lift the ``hover`` channel; the same cloth + layers the Blender bake
places are then swept frame by frame (``nine_watch_clearance.measure_track``). Exit 1 if any gate
fails: overlap on any frame, a gap under 12 px (v7 LINK), a pin not fully opaque or no underlap.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import struct
import sys
import time
import zipfile
from array import array
from pathlib import Path

from slate_stage.rigs import nine_scroll as ns
from slate_stage.rigs import nine_watch_clearance as clr

TILT_CLAMP = 5.0  # nine_layout clamp_channel("tilt")
MIN_GAP_PX = 12.0  # scroll-v7 gate7/bind.json LINK ``closest_claw_px``


def read_npy(npz_path: Path, member: str) -> tuple[tuple[int, ...], list[float]]:
    """A float64 C-order array out of an ``.npz`` using only zipfile/struct."""
    with zipfile.ZipFile(npz_path) as zf, zf.open(f"{member}.npy") as fh:
        if fh.read(6) != b"\x93NUMPY":
            raise ValueError(f"{member}: not an npy member")
        major, _minor = fh.read(2)
        (hlen,) = struct.unpack("<H" if major == 1 else "<I", fh.read(2 if major == 1 else 4))
        header = ast.literal_eval(fh.read(hlen).decode("latin1"))
        if header["descr"] not in ("<f8", "|f8") or header["fortran_order"]:
            raise ValueError(f"{member}: expected little-endian float64 C order")
        count = math.prod(header["shape"])
        data = array("d")
        data.frombytes(fh.read(8 * count))
        return tuple(header["shape"]), list(data)


def channels_from_carrier(root: list[float], frames: int):
    """Skull tilt (deg) and hover (px) channels from a scroll-v7 ``root`` (x, y, z, roll)."""
    rows = [root[i * 4 : i * 4 + 4] for i in range(frames)]
    sy = ns.wl.PAPER_SOCKET_HEAD[1]
    roll0 = rows[0][3]
    cy0 = rows[0][1] - sy * math.cos(rows[0][3])
    tilt, hover, clamped = [], [], 0
    for _x, y, _z, roll in rows:
        deg = math.degrees(roll - roll0)
        if abs(deg) > TILT_CLAMP:
            clamped += 1
            deg = math.copysign(TILT_CLAMP, deg)
        tilt.append(deg)
        hover.append(-1000.0 * ((y - sy * math.cos(roll)) - cy0))
    return tilt, hover, clamped


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--art", type=Path, required=True, help="staged skull_mk3 watch art dir")
    ap.add_argument("--motion", type=Path, required=True, help="scroll-v7 scroll_motion.npz")
    ap.add_argument("--out", type=Path, help="write the measured numbers as JSON")
    ap.add_argument("--frames", type=int, help="limit to the first N frames (debug)")
    args = ap.parse_args(argv)

    meta = json.loads((args.art / "angles.json").read_text(encoding="utf-8"))
    shape, root = read_npy(args.motion, "root")
    if len(shape) != 2 or shape[1] != 4:
        raise SystemExit(f"unexpected root shape {shape}")
    frames = min(shape[0], args.frames) if args.frames else shape[0]
    tilt, hover, clamped = channels_from_carrier(root, frames)
    t0 = time.time()
    result = clr.measure_track(
        meta,
        args.art,
        tilt,
        hover,
        progress=lambda t, n: print(f"  frame {t}/{n} ({time.time() - t0:.0f}s)", file=sys.stderr),
    )
    report = {
        **result.as_dict(),
        "tilt_range_deg": [min(tilt), max(tilt)],
        "tilt_clamped_frames": clamped,
        "hover_range_px": [min(hover), max(hover)],
        "gate": {"min_gap_px": MIN_GAP_PX, "pin_alpha_min": 245, "min_underlap_px": 1},
    }
    ok = (
        result.overlap_frames == 0
        and result.min_gap_px >= MIN_GAP_PX
        and result.pin_alpha_min > 245
        and result.min_underlap_px > 0
    )
    report["pass"] = ok
    print(json.dumps(report, indent=2))
    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

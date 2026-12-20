"""Run the per-frame parchment clearance gate over the real Scene skull carrier.

    uv run python -m slate_stage.tools.scroll_clearance \\
        --art cache/rig_art/skull_mk3 --motion <scroll_motion.npz> [--out clearance.json]

``--motion`` is the private scroll-v7 scene bake (``kit7/scroll_motion.npz``; never copied into the
repo). Its ``root`` is the real 3,671-frame Scene 05 skull carrier and its ``points`` the sheet
solved from it. Nothing is reconstructed: the carrier is projected as baked (the same projection
the v7 ``clearance7`` gate uses), the skull roll / lift / side shift are read straight out of it
(``scroll_motion.skull_channels``, no clamp), and the bake is refused unless its ``socket``,
``fps``, ``parameters`` and ``rig`` signature match this rig's v7 ``parchment`` binding and the
sheet is pinned to the carrier (``scroll_motion.load``, the ``Parchment.__init__`` rebake checks).

Exit 0 only if no frame overlaps a pincer, the smallest claw gap is >= 12 px (v7 LINK), every top
row pin is fully opaque, the sheet always underlaps the skull and no old painted paper is ever
composited visible (covered by none of the opaque cloth, the opaque head and the matte); exit 1
on a gate failure and exit 2 if the bake or the staged binding is rejected.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from slate_stage.rigs import nine_scroll as ns
from slate_stage.rigs import nine_watch_clearance as clr
from slate_stage.rigs import nine_watch_layout as wl
from slate_stage.rigs import scroll_motion as sm

MIN_GAP_PX = 12.0  # scroll-v7 gate7/bind.json LINK ``closest_claw_px``
PIN_ALPHA_GATE = 245
GAP_LIMIT = 160  # px, far above the 12 px gate; min_gap_px is measured exactly below it
SOLVER_TOLERANCE = 1e-3  # units (1 paint px): engine solver vs the bake's own ``points``


def solver_deviation(motion: sm.Motion) -> float:
    """Largest |engine solve(root) - baked points| in paint px (the bake is float32)."""
    solved = ns.solve(motion.drive)
    worst = 0.0
    for mine, theirs in zip(solved, motion.surface, strict=True):
        for a, b in zip(mine, theirs, strict=True):
            worst = max(worst, abs(a[0] - b[0]), abs(a[1] - b[1]), abs(a[2] - b[2]))
    return 1000.0 * worst


def run(args: argparse.Namespace) -> dict:
    art = args.art
    meta = json.loads((art / "angles.json").read_text(encoding="utf-8"))
    wl.check_angles(meta)
    wl.check_binding(meta, art)
    motion = sm.load(args.motion, meta)
    if args.frames:
        motion = motion.limit(args.frames)
    tilt, hover, lateral = sm.skull_channels(motion.drive)
    t0 = time.time()
    result = clr.measure_track(
        meta,
        art,
        tilt,
        hover,
        lateral_px=lateral,
        drive=motion.drive,
        surface=motion.surface,
        gap_limit=args.gap_limit,
        progress=lambda t, n: print(f"  frame {t}/{n} ({time.time() - t0:.0f}s)", file=sys.stderr),
    )
    report = {
        **result.as_dict(),
        "carrier": "scroll_motion.npz root (real scene carrier, projected as baked)",
        "motion": {
            "socket": list(motion.socket),
            "fps": motion.fps,
            "parameters": motion.parameters,
            "signature": motion.signature,
        },
        "tilt_range_deg": [min(tilt), max(tilt)],
        "hover_range_px": [min(hover), max(hover)],
        "lateral_range_px": [min(lateral), max(lateral)],
        "gate": {
            "min_gap_px": MIN_GAP_PX,
            "pin_alpha_min": PIN_ALPHA_GATE,
            "min_underlap_px": 1,
            "old_paper_visible_max_px": 0,
        },
    }
    if result.min_gap_px >= args.gap_limit:
        raise ValueError(f"min gap is at the {args.gap_limit} px measuring cap: raise --gap-limit")
    if not args.skip_solver_check:
        dev = solver_deviation(motion)
        report["engine_solver_max_dev_px"] = dev
        if dev > 1000.0 * SOLVER_TOLERANCE:
            raise ValueError(f"Engine cloth solver drifted {dev:.3f} px from the bake: rebake")
    report["pass"] = (
        result.overlap_frames == 0
        and result.min_gap_px >= MIN_GAP_PX
        and result.pin_alpha_min > PIN_ALPHA_GATE
        and result.min_underlap_px > 0
        and result.old_paper_visible_max_px == 0
    )
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--art", type=Path, required=True, help="staged skull_mk3 watch art dir")
    ap.add_argument("--motion", type=Path, required=True, help="scroll-v7 scroll_motion.npz")
    ap.add_argument("--out", type=Path, help="write the measured numbers as JSON")
    ap.add_argument("--frames", type=int, help="limit to the first N frames (debug)")
    ap.add_argument(
        "--gap-limit", type=int, default=GAP_LIMIT, help="gaps are measured exactly up to this px"
    )
    ap.add_argument(
        "--skip-solver-check",
        action="store_true",
        help="do not re-solve the cloth with the engine port to compare against the bake",
    )
    args = ap.parse_args(argv)
    try:
        report = run(args)
    except (ValueError, KeyError, OSError) as exc:
        print(f"REJECTED: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2))
    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

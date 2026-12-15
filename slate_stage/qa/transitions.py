"""Temporal shot-transition QA gate (pure Python + Pillow, no vision model).

CLI:
    python -m slate_stage.qa.transitions scene.yaml render_dir \
        [--start 0.0] [--cut-tolerance-frames 1] [--freeze-frames 45] \
        [--cues cues.json] [--check-axis] [--json]

Exit codes: 0 = pass, 1 = fail, 2 = input/usage error.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from slate_stage.qa.contact_sheet import find_frames
from slate_stage.qa.gates import GateResult
from slate_stage.qa.ssim import UsageError, ssim_luma
from slate_stage.schema import Scene
from slate_stage.transitions import (
    boundary_local_frame,
    check_screen_axis,
    cut_events,
    extract_boundaries,
    first_sample_index,
)

DEFAULT_MAX_WIDTH = 320


@dataclass(frozen=True)
class _FrameStats:
    luma: list[list[float]]
    mean_luma: float
    rb_ratio: float


def _load_frame_stats(path: Path, max_width: int = DEFAULT_MAX_WIDTH) -> _FrameStats:
    try:
        img = Image.open(path).convert("RGB")
    except OSError as exc:
        raise UsageError(f"cannot read {path}: {exc}") from exc

    w, h = img.size
    if w > max_width and max_width >= 8:
        scale = max_width / w
        new_h = max(8, round(h * scale))
        img = img.resize((max_width, new_h), Image.Resampling.BILINEAR)
        w, h = img.size
    if w < 8 or h < 8:
        raise UsageError(f"frame smaller than 8x8: {path} ({w}x{h})")

    data = img.tobytes()
    r, g, b = data[0::3], data[1::3], data[2::3]
    luma = [
        [
            0.2126 * r[i] + 0.7152 * g[i] + 0.0722 * b[i]
            for i in range(row * w, (row + 1) * w)
        ]
        for row in range(h)
    ]
    n = w * h
    mean_luma = sum(sum(row) for row in luma) / n
    mean_r = sum(r) / n
    mean_b = sum(b) / n
    rb_ratio = (mean_r + 1.0) / (mean_b + 1.0)
    return _FrameStats(luma=luma, mean_luma=mean_luma, rb_ratio=rb_ratio)


def _mad(a: list[list[float]], b: list[list[float]]) -> float:
    total = 0.0
    count = 0
    for ra, rb in zip(a, b, strict=True):
        for va, vb in zip(ra, rb, strict=True):
            total += abs(va - vb)
            count += 1
    return total / count if count else 0.0


def _load_speech_intervals(cues_path: Path | None) -> list[tuple[float, float]]:
    if cues_path is None:
        return []
    try:
        raw = json.loads(cues_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise UsageError(f"cannot read cues {cues_path}: {exc}") from exc
    # schema/cues.schema.json: turns[] with absolute scene-second speech_start_s
    # / speech_end_s. Anything else is an input error, never a silent no-op.
    entries = raw.get("turns") if isinstance(raw, dict) else None
    if not isinstance(entries, list):
        raise UsageError(f"cues {cues_path}: expected a 'turns' list (schema/cues.schema.json)")
    intervals: list[tuple[float, float]] = []
    for i, item in enumerate(entries):
        start = item.get("speech_start_s") if isinstance(item, dict) else None
        end = item.get("speech_end_s") if isinstance(item, dict) else None
        numeric = all(
            isinstance(v, (int, float)) and not isinstance(v, bool) for v in (start, end)
        )
        if not numeric:
            raise UsageError(
                f"cues {cues_path}: turns[{i}] needs numeric speech_start_s and speech_end_s"
            )
        if (
            not isinstance(start, (int, float))
            or not isinstance(end, (int, float))
            or not (_finite(start) and _finite(end))
            or start < 0
            or end <= start
        ):
            raise UsageError(
                f"cues {cues_path}: turns[{i}] speech interval [{start}, {end}] must be "
                "finite, non-negative and strictly increasing"
            )
        intervals.append((float(start), float(end)))
    return intervals


def _finite(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _validate_controls(
    *,
    start_s: float,
    cut_tolerance_frames: int,
    thresholds: dict[str, float],
    luma_drift_abs: float,
    freeze_frames: int,
    max_width: int,
) -> None:
    """Reject unusable controls up front (documented usage error, exit 2)."""
    if not _finite(start_s) or start_s < 0:
        raise UsageError(f"start must be a finite number >= 0, got {start_s!r}")
    if (
        isinstance(cut_tolerance_frames, bool)
        or not isinstance(cut_tolerance_frames, int)
        or cut_tolerance_frames < 0
    ):
        raise UsageError(
            f"cut_tolerance_frames must be an integer >= 0, got {cut_tolerance_frames!r}"
        )
    for name, value in thresholds.items():
        if not _finite(value) or not 0.0 < value <= 1.0:
            raise UsageError(f"{name} must be a finite number in (0, 1], got {value!r}")
    if not _finite(luma_drift_abs) or luma_drift_abs < 0:
        raise UsageError(f"luma_drift_abs must be a finite number >= 0, got {luma_drift_abs!r}")
    if isinstance(freeze_frames, bool) or not isinstance(freeze_frames, int) or freeze_frames < 1:
        raise UsageError(f"freeze_frames must be an integer >= 1, got {freeze_frames!r}")
    if isinstance(max_width, bool) or not isinstance(max_width, int) or max_width < 8:
        raise UsageError(f"max_width must be an integer >= 8, got {max_width!r}")


def _in_intervals(t: float, intervals: list[tuple[float, float]]) -> bool:
    return any(a <= t <= b for a, b in intervals)


def evaluate_transitions(
    scene: Scene,
    render_dir: Path,
    *,
    start_s: float = 0.0,
    cut_tolerance_frames: int = 1,
    cut_threshold: float = 0.15,
    unexpected_cut_threshold: float = 0.35,
    flash_neighbor_ssim: float = 0.75,
    flash_bridge_ssim: float = 0.92,
    freeze_frames: int = 45,
    freeze_mad: float = 0.2,
    luma_drift_ratio: float = 0.12,
    luma_drift_abs: float = 0.0,
    wb_drift_ratio: float = 0.10,
    cues_path: Path | None = None,
    check_axis: bool = False,
    max_width: int = DEFAULT_MAX_WIDTH,
) -> tuple[GateResult, dict]:
    """Evaluate temporal shot-transition quality across ``preview*.png`` frames."""
    _validate_controls(
        start_s=start_s,
        cut_tolerance_frames=cut_tolerance_frames,
        thresholds={
            "cut_threshold": cut_threshold,
            "unexpected_cut_threshold": unexpected_cut_threshold,
            "flash_neighbor_ssim": flash_neighbor_ssim,
            "flash_bridge_ssim": flash_bridge_ssim,
            "freeze_mad": freeze_mad,
            "luma_drift_ratio": luma_drift_ratio,
            "wb_drift_ratio": wb_drift_ratio,
        },
        luma_drift_abs=luma_drift_abs,
        freeze_frames=freeze_frames,
        max_width=max_width,
    )
    frames = find_frames(render_dir)
    if not frames:
        raise UsageError(f"no preview*.png frames in {render_dir}")

    fps = scene.meta.fps
    ordered_ids = sorted(frames)
    stats = {idx: _load_frame_stats(frames[idx], max_width=max_width) for idx in ordered_ids}

    pair_ssim: dict[int, float] = {}
    pair_mad: dict[int, float] = {}
    for prev_id, curr_id in zip(ordered_ids, ordered_ids[1:], strict=False):
        if curr_id != prev_id + 1:
            continue
        pair_ssim[curr_id] = ssim_luma(stats[prev_id].luma, stats[curr_id].luma)
        pair_mad[curr_id] = _mad(stats[prev_id].luma, stats[curr_id].luma)

    res = GateResult()
    min_frame, max_frame = ordered_ids[0], ordered_ids[-1]
    boundaries = extract_boundaries(scene, fps)

    def frame_time(frame_idx: int) -> float:
        return start_s + (frame_idx - 1) / fps

    # 1. Single-frame flash glitch detection
    flash_frames: set[int] = set()
    for f in ordered_ids:
        if (f - 1) not in stats or (f + 1) not in stats:
            continue
        s_prev = pair_ssim.get(f)
        s_next = pair_ssim.get(f + 1)
        if s_prev is None or s_next is None:
            continue
        if s_prev < flash_neighbor_ssim and s_next < flash_neighbor_ssim:
            bridge = ssim_luma(stats[f - 1].luma, stats[f + 1].luma)
            if bridge >= flash_bridge_ssim:
                flash_frames.add(f)
                res.fail(
                    f"flash_frame: frame {f} (t={frame_time(f):.2f}s) isolated glitch "
                    f"(ssim_prev={s_prev:.3f}, ssim_next={s_next:.3f}, bridge={bridge:.3f})"
                )

    # 2. Resolved camera cuts: each one needs its own real discontinuity. The
    # events come from the camera program (not beat entries), so camera-only
    # cuts are checked, simultaneous beats count once, and a single
    # discontinuity can never satisfy two scheduled cuts.
    scheduled_frames: set[int] = set()
    checked_cuts: list[dict] = []
    # Ordered one-to-one matching: cuts are processed chronologically and each
    # takes the earliest valid discontinuity strictly after the previous match
    # (optimal for monotone windows), so matches are distinct and in order.
    last_matched = -1

    def window_of(center: int) -> range:
        # Clamp to frames that can have a pair, so a huge tolerance can never
        # materialise an unbounded range.
        lo = max(center - cut_tolerance_frames, min_frame + 1)
        hi = min(center + cut_tolerance_frames, max_frame)
        return range(lo, hi + 1)

    for ev in sorted(cut_events(scene, fps, start_s), key=lambda e: e.frame):
        local_f = ev.frame
        if local_f <= min_frame or local_f > max_frame:
            continue  # cut outside the rendered window
        window = window_of(local_f)
        scheduled_frames.update(window)
        candidates = [(k, 1.0 - pair_ssim[k]) for k in window if k in pair_ssim]
        if not candidates:
            res.fail(
                f"cut_evidence: cut '{ev.label}' at t={ev.t:.2f}s (frame {local_f}) has no "
                f"consecutive rendered frame pair within +/-{cut_tolerance_frames}f "
                "(missing frames)"
            )
            continue
        valid = [c for c in candidates if c[1] >= cut_threshold]
        ordered = [c for c in valid if c[0] > last_matched]
        if ordered:
            best_frame, best_delta = min(ordered, key=lambda item: item[0])
            last_matched = best_frame
        else:
            best_frame, best_delta = max(
                candidates, key=lambda item: (item[1], -abs(item[0] - local_f))
            )
        checked_cuts.append(
            {
                "beat_id": ev.label,
                "t": ev.t,
                "expected_frame": local_f,
                "matched_frame": best_frame,
                "delta": round(best_delta, 4),
            }
        )
        if not ordered and valid:
            res.fail(
                f"cut_timing: cut '{ev.label}' at t={ev.t:.2f}s (frame {local_f}) only "
                "reuses a discontinuity already matched to an earlier cut"
            )
        elif not ordered:
            res.fail(
                f"cut_timing: cut '{ev.label}' at t={ev.t:.2f}s (frame {local_f}) "
                f"max delta {best_delta:.3f} < {cut_threshold:.2f} within "
                f"+/-{cut_tolerance_frames}f"
            )

    # Camera move endpoints and opted-in lighting shifts are also scheduled frames
    for move in scene.camera_moves:
        for edge_t in (move.t_start, move.t_end):
            edge_f = first_sample_index(edge_t, fps, start_s) + 1
            scheduled_frames.update(window_of(edge_f))
    for b in boundaries:
        if b.expect_lighting_shift and b.prev_beat_id is not None:
            lf = boundary_local_frame(scene, b, fps, start_s)
            scheduled_frames.update(window_of(lf))

    # 3. Unscheduled hard discontinuities
    for f, score in sorted(pair_ssim.items()):
        delta = 1.0 - score
        if delta < unexpected_cut_threshold:
            continue
        if f in scheduled_frames or f in flash_frames or (f - 1) in flash_frames:
            continue
        res.fail(
            f"unexpected_cut: unscheduled discontinuity at frame {f} "
            f"(t={frame_time(f):.2f}s), delta={delta:.3f} >= {unexpected_cut_threshold:.2f}"
        )

    # 4. Abnormal freezes during camera moves or speech turns
    active_intervals = [
        (m.t_start, m.t_end) for m in scene.camera_moves if m.target_setup_id
    ]
    active_intervals.extend(_load_speech_intervals(cues_path))

    if active_intervals and freeze_frames > 0:
        run_start: int | None = None
        run_len = 0
        last_f: int | None = None

        def flush_run() -> None:
            nonlocal run_start, run_len, last_f
            if run_start is not None and last_f is not None and run_len >= freeze_frames:
                res.fail(
                    f"abnormal_freeze: {run_len} frozen frame steps "
                    f"[{run_start}..{last_f}] "
                    f"(t={frame_time(run_start):.2f}s..{frame_time(last_f):.2f}s)"
                )
            run_start = None
            run_len = 0
            last_f = None

        for f in sorted(pair_mad):
            in_active = _in_intervals(frame_time(f), active_intervals)
            if in_active and pair_mad[f] < freeze_mad:
                if run_start is None or (last_f is not None and f != last_f + 1):
                    flush_run()
                    run_start = f - 1
                    run_len = 1
                else:
                    run_len += 1
                last_f = f
            else:
                flush_run()
        flush_run()

    # 5. Intra-shot lighting / white-balance drift across hold boundaries
    for b in boundaries:
        # Only same-setup holds: camera cuts and moves legitimately change lighting.
        if (
            b.is_hard_cut
            or b.prev_beat_id is None
            or b.expect_lighting_shift
            or b.cut_type == "camera_move"
        ):
            continue
        local_f = boundary_local_frame(scene, b, fps, start_s)
        if (local_f - 1) not in stats or local_f not in stats:
            continue
        prev_st, curr_st = stats[local_f - 1], stats[local_f]
        luma_abs = abs(curr_st.mean_luma - prev_st.mean_luma)
        luma_rel = luma_abs / max(prev_st.mean_luma, 1.0)
        wb_rel = abs(curr_st.rb_ratio - prev_st.rb_ratio) / max(prev_st.rb_ratio, 1e-6)
        if luma_rel > luma_drift_ratio and luma_abs > luma_drift_abs:
            res.fail(
                f"lighting_drift: beat '{b.beat_id}' (t={b.t:.2f}s, frame {local_f}) "
                f"luma jumped {prev_st.mean_luma:.1f} -> {curr_st.mean_luma:.1f} ({luma_rel:.1%})"
            )
        if wb_rel > wb_drift_ratio:
            res.fail(
                f"lighting_drift: beat '{b.beat_id}' (t={b.t:.2f}s, frame {local_f}) "
                f"R/B white balance shifted {prev_st.rb_ratio:.3f} -> "
                f"{curr_st.rb_ratio:.3f} ({wb_rel:.1%})"
            )

    # 6. Screen-axis continuity
    for err in check_screen_axis(scene, only_explicit=not check_axis):
        res.fail(f"screen_axis: {err}")

    report = {
        "passed": res.passed,
        "frames": len(ordered_ids),
        "pairs_checked": len(pair_ssim),
        "cuts_checked": checked_cuts,
        "flash_frames": sorted(flash_frames),
        "reasons": res.reasons,
    }
    return res, report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="slate_stage.qa.transitions",
        description="Temporal shot-transition QA gate",
    )
    parser.add_argument("scene", type=Path, help="Path to scene.yaml")
    parser.add_argument("render_dir", type=Path, help="Directory with preview*.png frames")
    parser.add_argument("--start", type=float, default=0.0, help="Scene time of frame 1 (s)")
    parser.add_argument("--cut-tolerance-frames", type=int, default=1)
    parser.add_argument("--cut-threshold", type=float, default=0.15)
    parser.add_argument("--unexpected-cut-threshold", type=float, default=0.35)
    parser.add_argument("--freeze-frames", type=int, default=45)
    parser.add_argument(
        "--cues",
        type=Path,
        default=None,
        help="Optional cues.json for speech freeze check",
    )
    parser.add_argument(
        "--check-axis",
        action="store_true",
        help="Enforce 180-deg axis on all cuts",
    )
    parser.add_argument("--json", action="store_true", help="Output JSON report")
    try:
        args = parser.parse_args(argv)
    except SystemExit:
        return 2

    from slate_stage.validate import load_scene

    scene, errors = load_scene(args.scene)
    if errors or scene is None:
        for err in errors:
            print(f"input error: {err}", file=sys.stderr)
        return 2

    try:
        res, report = evaluate_transitions(
            scene,
            args.render_dir,
            start_s=args.start,
            cut_tolerance_frames=args.cut_tolerance_frames,
            cut_threshold=args.cut_threshold,
            unexpected_cut_threshold=args.unexpected_cut_threshold,
            freeze_frames=args.freeze_frames,
            cues_path=args.cues,
            check_axis=args.check_axis,
        )
    except UsageError as exc:
        print(f"input error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print("PASS" if res.passed else "FAIL")
        for reason in res.reasons:
            print(f"  - {reason}")
    return 0 if res.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

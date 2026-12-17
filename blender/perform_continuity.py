"""Pure-Python continuity measurements for baked performances (SS-LONG.3).

Nothing here needs Blender. ``blender/ops_perform.py``, ``blender/rigs/poses.py``
and ``blender/director.py`` stay untouched (400-LOC budget); this module wraps
them from outside. The Blender-side observer lives in ``blender/measure_monocle.py``.

Every ``check_*`` function returns ``{"ok": bool, ...numbers}`` so tests and the
CSV writer share one shape. Plans are ``dict[(actor, channel)] -> [(frame, value)]``.
"""

from __future__ import annotations

import csv
import math
import os
from pathlib import Path

Plan = dict[tuple[str, str], list[tuple[int, float]]]

CURVE_TOL = 1e-4  # max |full - sliced| for a baked channel value
PX_TOL = 0.5  # same, in pixels, for derived positions
JAW_ONSET_FRAMES = 1  # jaw must open within one frame of the cue
JAW_SILENT_MAX = 0.01  # jaw value outside speech
JAW_SILENT_PX = 3.0  # jaw displacement outside speech
MONOCLE_DRIFT_PX = 2.5
MONOCLE_STEP_PX = 2.5
NINE_SCALE_RANGE = (0.85, 1.15)
HEAD_LIFT_M = 0.02  # ferrum.py: keyed head lift is value * 0.02 m
BODY_LIFT_M = -0.007  # body hem lift per unit of head_lift (-0.35 * 0.02)

SHAPE_OPEN = {
    "X": 0.0,
    "A": 0.0,
    "B": 0.25,
    "C": 0.5,
    "D": 1.0,
    "E": 0.6,
    "F": 0.3,
    "G": 0.2,
    "H": 0.45,
}


def _held(keys: list[tuple[int, float]], frame: int, rest: float = 0.0) -> float:
    value = rest
    for f, v in keys:
        if f > frame:
            break
        value = float(v)
    return value


def plan_from_performance(perf, start_frame: int, frame_count: int) -> Plan:
    """Bake a window with the unchanged production sampler (outside call)."""
    from ops_perform import build_bake_plan

    return build_bake_plan(perf, start_frame, frame_count)


def layered_plan(
    plan: Plan,
    scene,
    start_frame: int,
    frame_count: int,
    fps: int,
    lead_s: float,
    origin_s: float | None = None,
) -> Plan:
    """Layer beat poses with the unchanged production layering (outside call)."""
    from rigs.poses import layered_performance_plan

    return layered_performance_plan(
        plan, scene, start_frame, frame_count, fps, lead_s, origin_s=origin_s
    )


# --- 1. full vs sliced ------------------------------------------------------


def compare_full_vs_sliced_curves(full: Plan, sliced: Plan, tol: float = CURVE_TOL) -> dict:
    """Max |delta| between a full bake and slices over the frames they share."""
    worst, where, compared = 0.0, None, 0
    for key, s_keys in sliced.items():
        f_keys = full.get(key)
        if f_keys is None:
            return {"ok": False, "reason": f"missing channel {key}", "max_delta": math.inf}
        f_map = dict(f_keys)
        for frame, value in s_keys:
            if frame not in f_map:
                continue
            compared += 1
            delta = abs(float(f_map[frame]) - float(value))
            if delta > worst:
                worst, where = delta, (key, frame)
    return {
        "ok": compared > 0 and worst <= tol,
        "max_delta": worst,
        "worst": where,
        "compared": compared,
    }


# --- 2. jaw sync and silence ------------------------------------------------


def check_jaw_sync_and_silence(
    jaw: list[tuple[int, float]],
    cues: dict,
    actor_id: str,
    fps: int,
    lead_s: float = 0.0,
    gain: float = 8.0,
    jaw_len_px: float = 40.0,
) -> dict:
    """Jaw hits each viseme's target within +-1 frame and stays shut in silence.

    Onsets reuse the production gate ``slate_stage.qa.sync.check_onsets`` (the
    shape's actual target value must be on the curve within the window; one frame
    early or late passes, two fail). Empty visemes/turns for ``actor_id`` fail
    rather than pass vacuously.
    """
    from slate_stage.qa.sync import check_onsets

    if actor_id != "nine":
        return {"ok": False, "reason": "jaw sync is defined for nine only", "onsets": 0}
    onsets = [v for v in cues.get("visemes", []) if v.get("actor") == actor_id]
    spans = [
        (float(t["start_s"]) + lead_s, float(t["end_s"]) + lead_s)
        for t in cues.get("turns", [])
        if t.get("actor") == actor_id
    ]
    if not onsets or not spans or not jaw:
        return {
            "ok": False,
            "reason": "no visemes/turns/jaw to verify (vacuous pass refused)",
            "onsets": len(onsets),
        }
    gate = check_onsets(
        {**cues, "fps": fps, "lead_s": lead_s},
        {"actors": {actor_id: {"jaw": [list(k) for k in jaw]}}},
        JAW_ONSET_FRAMES,
    )
    worst_onset = 0 if gate.passed else JAW_ONSET_FRAMES + 1
    silent_max, silent_px = 0.0, 0.0
    for frame, value in jaw:
        t = frame / fps
        if any(a <= t <= b for a, b in spans):
            continue
        silent_max = max(silent_max, abs(value))
        silent_px = max(silent_px, jaw_displacement_px(value, gain, jaw_len_px))
    ok = (
        worst_onset <= JAW_ONSET_FRAMES
        and silent_max <= JAW_SILENT_MAX
        and silent_px < JAW_SILENT_PX
    )
    return {
        "ok": ok,
        "onsets": len(onsets),
        "onset_frames": worst_onset,
        "silent_max": silent_max,
        "silent_px": silent_px,
    }


def jaw_displacement_px(openness: float, gain: float, jaw_len_px: float) -> float:
    from slate_stage.rigs.nine_layout import jaw_angle_deg

    return abs(math.sin(math.radians(jaw_angle_deg(openness, gain)))) * jaw_len_px


# --- 3. upper teeth fixed ---------------------------------------------------


def inspect_jaw_geometry(rig: dict, openness: float, gain: float = 8.0) -> dict:
    """Analytical upper-teeth offset for one jaw value under the current env/rig.

    With the cut port on, the upper teeth card is a fixed sibling of the jaw bone
    (zero offset). Off, both tooth rows ride the jaw rotation.
    """
    from slate_stage.rigs.jaw_cut import jaw_cut_enabled
    from slate_stage.rigs.nine_layout import jaw_angle_deg

    angle = jaw_angle_deg(openness, gain)
    fixed = jaw_cut_enabled(rig)
    return {
        "jaw_deg": angle,
        "cut": fixed,
        "upper_teeth_dx": 0.0 if fixed else math.sin(math.radians(angle)),
        "upper_teeth_dz": 0.0 if fixed else 1.0 - math.cos(math.radians(angle)),
        "upper_teeth_rot_deg": 0.0 if fixed else angle,
    }


def check_upper_teeth_fixed(rig: dict, jaw: list[tuple[int, float]], gain: float = 8.0) -> dict:
    worst = 0.0
    for _, value in jaw:
        g = inspect_jaw_geometry(rig, value, gain)
        worst = max(
            worst, abs(g["upper_teeth_dx"]), abs(g["upper_teeth_dz"]), abs(g["upper_teeth_rot_deg"])
        )
    return {
        "ok": worst == 0.0,
        "max_offset": worst,
        "env": os.environ.get("SLATE_NINE_JAW_CUT", ""),
    }


# --- 4. ferrum monocle stability -------------------------------------------


def inspect_monocle_geometry(
    plan: Plan, actor_id: str = "ferrum"
) -> dict[int, tuple[float, float, float]]:
    """frame -> (head_lift_y_m, body_lift_y_m, monocle_dy_m) from the baked plan.

    The monocle rides the head card, so its vertical motion is the head lift
    (``0.02 * L``); the body hem moves ``-0.007 * L`` independently.
    """
    keys = plan.get((actor_id, "head_lift"), [])
    out = {}
    for frame, value in keys:
        head = HEAD_LIFT_M * float(value)
        body = BODY_LIFT_M * float(value)
        out[frame] = (head, body, head)
    return out


def check_ferrum_monocle_stability(
    predicted_px: dict[int, float],
    observed_px: dict[int, float],
    cuts=(),
    drift_tol: float = MONOCLE_DRIFT_PX,
    step_tol: float = MONOCLE_STEP_PX,
) -> dict:
    """Compare analytical monocle y (px) against observed y; skip {cut, cut+1} steps."""
    frames = sorted(set(predicted_px) & set(observed_px))
    drift = max((abs(predicted_px[f] - observed_px[f]) for f in frames), default=math.inf)
    skip = {c for cut in cuts for c in (cut, cut + 1)}
    step = 0.0
    for a, b in zip(frames, frames[1:], strict=False):
        if b in skip or b != a + 1:
            continue
        step = max(step, abs(observed_px[b] - observed_px[a]))
    return {
        "ok": bool(frames) and drift <= drift_tol and step <= step_tol,
        "drift_px": drift,
        "step_px": step,
        "frames": len(frames),
    }


# --- 5. nine camera scale ---------------------------------------------------


def check_nine_camera_scale(scene, actor_id: str = "nine", lo_hi=NINE_SCALE_RANGE) -> dict:
    """Each setup's Nine mark scale vs the calibrated mark of its camera.

    ``setup.id`` is ``<camera>_<suffix>``; the camera is the longest calibrated
    key that prefixes it.
    """
    from slate_stage.sets.reliquary_math import CALIBRATED_CAST_MARKS

    ratios, unmapped = {}, []
    for setup in scene.setups:
        mark = setup.cast_marks.get(actor_id)
        if mark is None:
            continue  # setup without a Nine mark has nothing to scale
        cams = [c for c in CALIBRATED_CAST_MARKS if setup.id == c or setup.id.startswith(c + "_")]
        if not cams:
            unmapped.append(setup.id)  # typo / new camera: fail, never skip
            continue
        cam = max(cams, key=len)
        ratios[setup.id] = mark.scale / CALIBRATED_CAST_MARKS[cam][actor_id]["scale"]
    ok = bool(ratios) and not unmapped and all(lo_hi[0] <= r <= lo_hi[1] for r in ratios.values())
    return {"ok": ok, "ratios": ratios, "unmapped": unmapped, "n_unmapped": len(unmapped)}


# --- 6. CSV -----------------------------------------------------------------


def write_continuity_csv(path: Path, results: dict[str, dict]) -> Path:
    """One row per check: name, ok, then every scalar metric as ``key=value``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["check", "ok", "metrics"])
        for name in sorted(results):
            res = results[name]
            metrics = ";".join(
                f"{k}={v}"
                for k, v in sorted(res.items())
                if k != "ok" and isinstance(v, (int, float, str))
            )
            writer.writerow([name, int(bool(res.get("ok"))), metrics])
    return path

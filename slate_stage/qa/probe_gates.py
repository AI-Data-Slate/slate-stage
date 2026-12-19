"""Scene health gate: judge the ``probe.json`` written by ``blender/probe_scene.py``.

    python -m slate_stage.qa.probe_gates probe.json [--out qa_probe.json]
        [--allow-missing-assets] [--json]

Checks (all must pass):

- ``color_management``: ``view_transform`` is ``Standard`` and ``look`` is ``None``.
- ``unit_scale``: the scene unit scale is 1.0 (one Blender unit is one metre).
- ``bounds``: the world bounds are present, finite and ordered (min <= max).
- ``missing_images`` / ``unresolved_sequences`` / ``missing_libraries``: none listed;
  ``--allow-missing-assets`` waives these three (reported with ``waived: true``).
- ``device``: when the probe ran with ``--strict-device`` a GPU compute device is active.

Receipt (``--out``, default ``qa_probe.json`` next to the probe, picked up by
``stage_build --merge-qa``): ``{"passed", "checks": {name: {"passed", ...}}, "reasons": [],
"probe_path"}``. Exit 0 pass, 1 gate failure, 2 unreadable or malformed input.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

EXPECTED_VIEW_TRANSFORM = "Standard"
EXPECTED_LOOK = "None"
EXPECTED_UNIT_SCALE = 1.0
GPU_FREE_DEVICES = ("NONE", "CPU")
_REQUIRED = (
    "color_management",
    "units",
    "bounds",
    "missing_images",
    "unresolved_sequences",
    "missing_libraries",
)
_LISTS = ("missing_images", "unresolved_sequences", "missing_libraries")


class ProbeError(ValueError):
    """The probe file is unreadable or not shaped like a ``probe.json`` (exit 2)."""


def _finite(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def load_probe(path: Path) -> dict:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ProbeError(f"cannot read {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ProbeError(f"{path}: not a JSON object")
    missing = [k for k in _REQUIRED if k not in data]
    if missing:
        raise ProbeError(f"{path}: missing keys {', '.join(missing)}")
    if not isinstance(data["color_management"], dict) or not isinstance(data["units"], dict):
        raise ProbeError(f"{path}: color_management and units must be objects")
    for key in _LISTS:
        if not isinstance(data[key], list):
            raise ProbeError(f"{path}: {key} must be a list")
    return data


def _check_bounds(bounds: object) -> tuple[bool, str | None]:
    if not isinstance(bounds, dict):
        return False, "bounds: no world bounds recorded"
    lo, hi = bounds.get("min"), bounds.get("max")
    for name, vec in (("min", lo), ("max", hi)):
        if not (isinstance(vec, list) and len(vec) == 3 and all(_finite(v) for v in vec)):
            return False, f"bounds: {name} is not a finite 3-vector"
    if any(a > b for a, b in zip(lo, hi, strict=True)):
        return False, "bounds: min exceeds max"
    return True, None


def evaluate(probe: dict, allow_missing_assets: bool = False) -> dict:
    """Return the receipt body (without ``probe_path``) for a loaded probe."""
    checks: dict[str, dict] = {}
    reasons: list[str] = []

    cm = probe["color_management"]
    view, look = cm.get("view_transform"), cm.get("look")
    ok = view == EXPECTED_VIEW_TRANSFORM and look == EXPECTED_LOOK
    checks["color_management"] = {"passed": ok, "view_transform": view, "look": look}
    if not ok:
        reasons.append(
            f"color_management: view_transform={view!r} look={look!r} "
            f"(expected {EXPECTED_VIEW_TRANSFORM!r}/{EXPECTED_LOOK!r})"
        )

    scale = probe["units"].get("scale_length")
    ok = _finite(scale) and math.isclose(scale, EXPECTED_UNIT_SCALE, rel_tol=0, abs_tol=1e-6)
    checks["unit_scale"] = {"passed": ok, "scale_length": scale}
    if not ok:
        reasons.append(f"unit_scale: scale_length={scale!r} (expected {EXPECTED_UNIT_SCALE})")

    ok, why = _check_bounds(probe["bounds"])
    checks["bounds"] = {"passed": ok}
    if why:
        reasons.append(why)

    for key in _LISTS:
        items = probe[key]
        waived = bool(items) and allow_missing_assets
        checks[key] = {"passed": not items or waived, "count": len(items)}
        if waived:
            checks[key]["waived"] = True
        if items and not waived:
            reasons.append(f"{key}: {len(items)} listed ({items[0]})")

    device = probe.get("device")
    if isinstance(device, dict) and device.get("strict"):
        kind = str(device.get("type", "NONE")).upper()
        ok = kind not in GPU_FREE_DEVICES
        checks["device"] = {"passed": ok, "type": kind, "strict": True}
        if not ok:
            reasons.append(f"device: strict device check but active device is {kind}")
    else:
        checks["device"] = {"passed": True, "skipped": True, "reason": "not strict"}

    return {"passed": not reasons, "checks": checks, "reasons": reasons}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Scene health gate (probe.json)")
    parser.add_argument("probe", type=Path, help="probe.json written by blender/probe_scene.py")
    parser.add_argument("--out", type=Path, default=None, help="receipt (default qa_probe.json)")
    parser.add_argument("--allow-missing-assets", action="store_true")
    parser.add_argument("--json", action="store_true", help="print the receipt on stdout")
    args = parser.parse_args(argv)
    try:
        probe = load_probe(args.probe)
    except ProbeError as exc:
        print(f"input error: {exc}", file=sys.stderr)
        return 2
    receipt = evaluate(probe, args.allow_missing_assets)
    receipt["probe_path"] = str(args.probe)
    out = args.out or args.probe.with_name("qa_probe.json")
    try:
        out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    except OSError as exc:
        print(f"input error: cannot write {out}: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(receipt, indent=2))
    else:
        print(f"probe gate: {'PASS' if receipt['passed'] else 'FAIL'}")
        for reason in receipt["reasons"]:
            print(f"  - {reason}")
    return 0 if receipt["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

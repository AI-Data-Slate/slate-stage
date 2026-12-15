"""One-command QA over a finished render directory, with device proof and budget status.

    python -m slate_stage.tools.qa_suite OUT_DIR --scene SCENE.yaml
        [--device-json JSON] [--expect-platform linux|win32|darwin]
        [--post-on PNG --post-off PNG] [--camera C] [--skip-flicker]
        [--colab-ledger JSONL] [--json]

Checks (each reported under ``checks``):

- ``device``: the host telemetry recorded with the render (``{"backend", "device", "blender"}``,
  as ``blender/profiles.py::device_check`` or ``bench/results/*.json`` hold it) must exist and
  name a real GPU. A configured GPU is never reported as a measured one: no JSON, a software
  renderer (``llvmpipe``/``software``), or on Linux a non-NVIDIA device all fail.
- ``set_gates``: ``slate_stage.qa.set_gates.analyze`` (black frame, flicker, glass, plate parity).
- ``post_delta``: ``slate_stage.qa.post_delta.compare`` when both PNGs are given.
- ``budget``: monthly Colab CU used versus the cap (informational, never fails the suite).

The 3-of-3 vision read of the contact sheet is an agent step (see docs/QA.md), not this exit code.
Exit 0 pass, 1 a check failed, 2 usage error or unreadable input.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from slate_stage import budget
from slate_stage.qa import post_delta, set_gates
from slate_stage.qa.ssim import UsageError

SOFTWARE = ("llvmpipe", "software", "softpipe", "swrast")
REQUIRED_KEYS = ("backend", "device", "blender")


def check_device(path: Path | None, platform: str | None = None) -> dict:
    """Validate the recorded device telemetry; ``platform`` defaults to the current host."""
    if path is None:
        return {"passed": False, "reason": "no device telemetry (--device-json) was provided"}
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise UsageError(f"cannot read device json {path}: {exc}") from exc
    if not isinstance(doc, dict):
        raise UsageError(f"device json {path} is not an object")
    missing = [k for k in REQUIRED_KEYS if not str(doc.get(k) or "").strip()]
    if missing:
        return {"passed": False, "reason": f"device json lacks {', '.join(missing)}", **_pick(doc)}
    device = str(doc["device"])
    lowered = device.lower()
    result = _pick(doc)
    if any(word in lowered for word in SOFTWARE):
        return {"passed": False, "reason": f"software renderer: {device}", **result}
    if (platform or sys.platform) == "linux" and "nvidia" not in lowered:
        return {"passed": False, "reason": f"non-NVIDIA device on linux: {device}", **result}
    return {"passed": True, **result}


def _pick(doc: dict) -> dict:
    return {k: doc.get(k) for k in REQUIRED_KEYS}


def run_suite(
    out_dir: Path,
    scene: Path,
    device_json: Path | None = None,
    platform: str | None = None,
    post_on: Path | None = None,
    post_off: Path | None = None,
    camera: str | None = None,
    skip_flicker: bool = False,
    colab_ledger: Path = budget.COLAB,
) -> dict:
    checks: dict[str, dict] = {}
    reasons: list[str] = []

    checks["device"] = check_device(device_json, platform)
    if not checks["device"]["passed"]:
        reasons.append(f"device: {checks['device']['reason']}")

    gates = set_gates.analyze(Path(out_dir), Path(scene), camera=camera, skip_flicker=skip_flicker)
    checks["set_gates"] = gates
    reasons.extend(gates["reasons"])

    if (post_on is None) != (post_off is None):
        raise UsageError("--post-on and --post-off must be given together")
    if post_on is not None and post_off is not None:
        images = []
        for path in (post_on, post_off):
            try:
                image = post_delta.Image.open(path)
                image.load()
            except OSError as exc:
                raise UsageError(f"cannot read {path}: {exc}") from exc
            images.append(image)
        res = post_delta.compare(images[0], images[1])
        checks["post_delta"] = res
        if not res["passed"]:
            reasons.append(
                f"post_delta: drop {res['ratio_drop']:.4f}, mad {res['mean_abs_luma_diff']:.3f}"
            )
    else:
        checks["post_delta"] = {"skipped": True, "passed": True, "reason": "no on/off pair"}

    used = budget.colab_month_used(colab_ledger)
    checks["budget"] = {
        "informational": True,
        "passed": True,
        "colab_cu_month_used": used,
        "colab_cu_month_cap": budget.CU_MONTH_CAP,
    }

    return {
        "passed": not reasons,
        "scene": str(scene),
        "out_dir": str(out_dir),
        "checks": checks,
        "reasons": reasons,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="slate_stage.tools.qa_suite", description=__doc__)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--scene", required=True, type=Path)
    parser.add_argument("--device-json", type=Path, default=None)
    parser.add_argument("--expect-platform", choices=("linux", "win32", "darwin"), default=None)
    parser.add_argument("--post-on", type=Path, default=None)
    parser.add_argument("--post-off", type=Path, default=None)
    parser.add_argument("--camera", default=None)
    parser.add_argument("--skip-flicker", action="store_true")
    parser.add_argument("--colab-ledger", type=Path, default=budget.COLAB)
    parser.add_argument("--json", action="store_true")
    try:
        args = parser.parse_args(argv)
    except SystemExit:
        return 2
    try:
        result = run_suite(
            args.out_dir, args.scene, args.device_json, args.expect_platform,
            args.post_on, args.post_off, args.camera, args.skip_flicker, args.colab_ledger,
        )  # fmt: skip
    except UsageError as exc:
        print(f"qa_suite: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(result, indent=2, default=str))
    else:
        print(f"qa_suite passed={result['passed']}")
        for reason in result["reasons"]:
            print(f"  FAIL {reason}")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())

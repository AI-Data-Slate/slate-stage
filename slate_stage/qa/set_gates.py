"""Set gates: the numeric checks of one ``--hide-cast`` set render, and a 2x2 sheet.

    python -m slate_stage.qa.set_gates <out_dir> --scene <yaml> [--camera C]
        [--glass-tone green|receipt] [--skip-flicker] [--json]
    python -m slate_stage.qa.set_gates sheet <out_dir>... --out PNG

``<out_dir>`` holds the director's ``preview%04d.png`` frames. Checks:

- ``black_frame``: ``gates.check_black_frame`` on every frame.
- ``flicker``: ``qa.flicker`` when the scene has a ``candle_flicker`` fx (skipped otherwise,
  and when the series is shorter than ``flicker.MIN_FRAMES``).
- ``glass``: ``qa.glass`` on frame 1.
- ``plate_parity``: ``qa.plate_parity`` with the glass masked; reported, never failing.

JSON: ``{"passed", "scene", "camera", "frames", "checks": {name: {"passed" | "skipped", ...}},
"reasons": []}``. Exit 0 pass, 1 fail, 2 usage error. ``sheet`` writes the first frame of up to
four render dirs into a 2x2 sheet of 480x270 cells (960x540), in the order given.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image

from slate_stage.qa import flicker, glass, plate_parity
from slate_stage.qa.gates import check_black_frame
from slate_stage.qa.ssim import UsageError

CELL = (480, 270)
SHEET_MAX = 4


def _load_scene(path: Path):
    from slate_stage.validate import load_scene

    scene, errors = load_scene(path)
    if errors or scene is None:
        detail = "; ".join(str(e) for e in errors) or "unreadable"
        raise UsageError(f"cannot load scene {path}: {detail}")
    if not scene.setups:
        raise UsageError(f"scene {path} has no setups")
    return scene


def _open(path: Path) -> Image.Image:
    try:
        image = Image.open(path)
        image.load()
    except OSError as exc:
        raise UsageError(f"cannot read {path}: {exc}") from exc
    return image


def analyze(
    out_dir: Path,
    scene_path: Path,
    plate: Path = plate_parity.DEFAULT_PLATE,
    flames: Path = flicker.DEFAULT_FLAMES,
    camera: str | None = None,
    glass_tone: str = "green",
    skip_flicker: bool = False,
) -> dict:
    scene = _load_scene(Path(scene_path))
    portrait = scene.meta.aspect.value == "9:16"
    camera = camera or (glass.PORTRAIT_CAMERA if portrait else scene.setups[0].id)
    files = flicker.frame_files(Path(out_dir))
    reasons: list[str] = []
    checks: dict[str, dict] = {}

    bad = []
    for path in files:
        res = check_black_frame(_open(path))
        if not res.passed:
            bad.append({"frame": path.name, "reasons": res.reasons})
    checks["black_frame"] = {"passed": not bad, "failed_frames": bad}
    if bad:
        reasons.append(f"black_frame: {len(bad)} of {len(files)} frames fail ({bad[0]['frame']})")

    fps = float(scene.meta.fps)
    if portrait:
        checks["flicker"] = {"skipped": True, "passed": True, "reason": "portrait frame"}
    elif skip_flicker:
        checks["flicker"] = {"skipped": True, "passed": True, "reason": "cast visible"}
    elif not any(fx.kind == "candle_flicker" for fx in scene.fx):
        checks["flicker"] = {"skipped": True, "passed": True, "reason": "no candle_flicker fx"}
    elif len(files) < flicker.MIN_FRAMES:
        checks["flicker"] = {"skipped": True, "passed": True, "reason": "too few frames"}
    else:
        res = flicker.analyze(Path(out_dir), camera, fps, Path(flames))
        res.setdefault("passed", bool(res.get("skipped")))
        checks["flicker"] = res
        if not res["passed"]:
            reasons.extend(f"flicker: {r}" for r in res.get("reasons", ["failed"]))

    first = _open(files[0])
    res = glass.check(first, camera, glass_tone)
    checks["glass"] = res
    if not res["passed"]:
        reasons.append(
            f"glass: luma {res.get('mean_luma', 0):.1f} / green ratio below the gate on frame 1"
        )

    if portrait or not Path(plate).is_file():
        why = "portrait frame" if portrait else "plate not staged"
        checks["plate_parity"] = {"skipped": True, "passed": True, "reason": why}
    else:
        res = plate_parity.compare(first, _open(Path(plate)), camera, mask_glass=True)
        res["informational"] = True
        checks["plate_parity"] = res

    return {
        "passed": not reasons,
        "scene": str(scene_path),
        "camera": camera,
        "frames": len(files),
        "checks": checks,
        "reasons": reasons,
    }


def build_sheet(out_dirs: list[Path]) -> Image.Image:
    if not 1 <= len(out_dirs) <= SHEET_MAX:
        raise UsageError(f"sheet takes 1 to {SHEET_MAX} render dirs, got {len(out_dirs)}")
    sheet = Image.new("RGB", (CELL[0] * 2, CELL[1] * 2), (0, 0, 0))
    for index, out_dir in enumerate(out_dirs):
        frame = _open(flicker.frame_files(Path(out_dir))[0]).convert("RGB")
        cell = frame.resize(CELL, Image.Resampling.LANCZOS)
        sheet.paste(cell, ((index % 2) * CELL[0], (index // 2) * CELL[1]))
    return sheet


def _sheet_main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="slate_stage.qa.set_gates sheet")
    parser.add_argument("out_dirs", nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    try:
        args = parser.parse_args(argv)
    except SystemExit:
        return 2
    try:
        sheet = build_sheet(args.out_dirs)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(args.out)
    except UsageError as exc:
        print(f"set_gates: {exc}", file=sys.stderr)
        return 2
    print(f"wrote {args.out} ({sheet.width}x{sheet.height})")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "sheet":
        return _sheet_main(argv[1:])
    parser = argparse.ArgumentParser(prog="slate_stage.qa.set_gates", description=__doc__)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--scene", required=True, type=Path)
    parser.add_argument("--plate", type=Path, default=plate_parity.DEFAULT_PLATE)
    parser.add_argument("--flames", type=Path, default=flicker.DEFAULT_FLAMES)
    parser.add_argument("--camera", default=None)
    parser.add_argument("--glass-tone", default="green")
    parser.add_argument("--skip-flicker", action="store_true")
    parser.add_argument("--json", action="store_true")
    try:
        args = parser.parse_args(argv)
    except SystemExit:
        return 2
    try:
        result = analyze(
            args.out_dir, args.scene, args.plate, args.flames,
            args.camera, args.glass_tone, args.skip_flicker,
        )  # fmt: skip
    except UsageError as exc:
        print(f"set_gates: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        for name, res in result["checks"].items():
            state = "skipped" if res.get("skipped") else ("pass" if res["passed"] else "FAIL")
            print(f"{name}: {state}")
        for reason in result["reasons"]:
            print(f"  {reason}")
        print(f"set_gates {result['camera']} frames={result['frames']} passed={result['passed']}")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())

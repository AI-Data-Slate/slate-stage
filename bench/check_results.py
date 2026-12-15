"""Compare a new bench run with the recorded baseline (bpy-free; runs on any host).

    uv run python -m bench.check_results --host gaming --profile cycles_64 \\
        --new out/replay_cycles/results/gaming-cycles_64.json --check

The recorded baseline is ``bench/results/<host>-<profile>.json``. The check passes when
``abs(new - recorded) / recorded <= 0.10`` on ``sec_per_frame``. The 10 % band is a chosen
acceptance threshold, not a measured run-to-run spread. Exit 0 pass, 1 breach, 2 usage error.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from fractions import Fraction
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"
TOLERANCE = 0.10
BASELINE_FRAMES = 48


class CheckError(Exception):
    """Unusable input (missing/malformed file, host or non-positive timing)."""


def split_tag(profile: str) -> tuple[str, int | None]:
    """``eevee_show-l12`` -> ``("eevee_show", 12)``; a plain profile has no light tag."""
    match = re.fullmatch(r"(.+)-l(\d+)", profile)
    return (match.group(1), int(match.group(2))) if match else (profile, None)


def baseline_path(host: str, profile: str, results: Path = RESULTS) -> Path:
    return results / f"{host}-{profile}.json"


def _load(path: Path, label: str) -> dict:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CheckError(f"cannot read {label} {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise CheckError(f"{label} {path} is not a JSON object")
    return data


def _spf(data: dict, label: str) -> float:
    try:
        value = float(data["sec_per_frame"])
    except (KeyError, TypeError, ValueError) as exc:
        raise CheckError(f"{label} has no numeric sec_per_frame") from exc
    if not math.isfinite(value) or value <= 0:
        raise CheckError(f"{label} sec_per_frame must be finite and > 0 (got {value})")
    return value


def compare(
    host: str, profile: str, new_path: Path, results: Path = RESULTS, tolerance: float = TOLERANCE
) -> dict:
    """Return ``{passed, host, profile, recorded, new, delta_pct, tolerance_pct, ...}``."""
    base, _ = split_tag(profile)
    recorded_path = baseline_path(host, profile, results)
    recorded_doc = _load(recorded_path, "baseline")
    new_doc = _load(new_path, "new run")
    for label, doc in (("baseline", recorded_doc), ("new run", new_doc)):
        if doc.get("host") != host:
            raise CheckError(f"{label} host is {doc.get('host')!r}, expected {host!r}")
        if doc.get("profile") != base:
            raise CheckError(f"{label} profile is {doc.get('profile')!r}, expected {base!r}")
        if doc.get("frames") != BASELINE_FRAMES:
            raise CheckError(
                f"{label} frame count is {doc.get('frames')!r}; baselines are valid only at "
                f"{BASELINE_FRAMES} (a short run is not comparable)"
            )
    for key in ("width", "height", "lights", "backend"):
        if recorded_doc.get(key) != new_doc.get(key):
            raise CheckError(
                f"{key} differs: baseline {recorded_doc.get(key)!r} vs new {new_doc.get(key)!r}"
            )
    recorded, new = _spf(recorded_doc, "baseline"), _spf(new_doc, "new run")
    # Exact decimal arithmetic: 12.9502 -> 11.65518 is exactly 10 % and must pass.
    delta = abs(Fraction(str(new)) - Fraction(str(recorded))) / Fraction(str(recorded))
    return {
        "passed": delta <= Fraction(str(tolerance)),
        "host": host,
        "profile": profile,
        "baseline": str(recorded_path),
        "recorded_sec_per_frame": recorded,
        "new_sec_per_frame": new,
        "delta_pct": round(float(delta) * 100, 3),
        "tolerance_pct": round(tolerance * 100, 3),
        "device": new_doc.get("device"),
        "backend": new_doc.get("backend"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bench.check_results", description=__doc__)
    parser.add_argument("--host", required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--new", required=True, type=Path)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--check", action="store_true", help="exit 1 when outside the band")
    try:
        args = parser.parse_args(argv)
    except SystemExit:
        return 2
    try:
        result = compare(args.host, args.profile, args.new, args.results)
    except CheckError as exc:
        print(f"check_results: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] or not args.check else 1


if __name__ == "__main__":
    sys.exit(main())

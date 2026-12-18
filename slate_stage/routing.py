"""Closed routing matrix (``routing-matrix/v1``): which setup renders where, with which controls.

Pure Python. ``route_shot`` fails closed: unknown setups, controls and enum values raise
``RoutingError``; the CLI exits ``2`` on any violation (``validate.py`` keeps its own exit 1).

    python -m slate_stage.routing --shots shots.json     # list of {"setup","display","controls"}
"""

from __future__ import annotations

import argparse
import json
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

MATRIX_PATH = Path(__file__).resolve().parents[1] / "schema" / "routing_matrix.v1.json"


class RoutingError(ValueError):
    """A shot violates the closed routing matrix."""


class RouteDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    setup: str
    kind: str
    camera: str | None
    route: str
    renderer: str | None
    display: str


@lru_cache(maxsize=1)
def load_matrix() -> dict:
    return json.loads(MATRIX_PATH.read_text(encoding="utf-8"))


def _num(v: Any) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool)


def _fail(msg: str) -> None:
    raise RoutingError(msg)


def _check_enum(name: str, value: Any, allowed: list[str]) -> None:
    if value not in allowed:
        _fail(f"{name}={value!r} not in {allowed}")


def _text_or_lines(value: Any) -> bool:
    return isinstance(value, str) or (
        isinstance(value, list) and bool(value) and all(isinstance(line, str) for line in value)
    )


def _check_receipt(receipt: Any, m: dict) -> None:
    if not isinstance(receipt, dict):
        _fail("over.glass.receipt must be an object")
    extra = set(receipt) - set(m["receipt_keys"])
    if extra:
        _fail(f"unknown over.glass.receipt keys {sorted(extra)}")
    if "quote" in receipt and not _text_or_lines(receipt["quote"]):
        _fail("over.glass.receipt.quote must be a string or a non-empty list of strings")
    for k in ("tag", "source"):
        if k in receipt and not isinstance(receipt[k], str):
            _fail(f"over.glass.receipt.{k} must be a string")
    hot = receipt.get("hot", [])
    if not isinstance(hot, list) or any(isinstance(i, bool) or not isinstance(i, int) for i in hot):
        _fail("over.glass.receipt.hot must be a list of 0-based ints")
    for item in receipt.get("metrics", []):
        if not (isinstance(item, list | tuple) and len(item) == 3):
            _fail("over.glass.receipt.metrics items must be [label, value, tone]")
        if not all(isinstance(x, str) for x in item):
            _fail("over.glass.receipt.metrics items must be strings")
        _check_enum("metric tone", item[2], m["enums"]["metric_tone"])
    if "metrics" in receipt and not isinstance(receipt["metrics"], list):
        _fail("over.glass.receipt.metrics must be a list")


def _check_glass(glass: Any, spec: dict, m: dict) -> None:
    if not isinstance(glass, dict):
        _fail("over.glass must be an object")
    allowed = spec["glass"]
    if allowed is not None:  # specialists carry free-form glass (feed panels etc.)
        extra = set(glass) - set(allowed)
        if extra:
            _fail(f"unknown over.glass keys {sorted(extra)} (allowed {allowed})")
    if "status_tone" in glass:
        _check_enum("status_tone", glass["status_tone"], m["enums"]["status_tone"])
    if "receipt" in glass:
        _check_receipt(glass["receipt"], m)


def derive_display(setup: str, over: dict) -> str:
    """``window.display`` per precedence: bookend, clip, no glass, then glass content."""
    spec = load_matrix()["setups"][setup]
    if spec["kind"] == "bookend":
        return "none"
    if setup == "exhibit":
        return "clip"
    glass = over.get("glass")
    if glass is None:
        return "none"
    if "feed" in glass:
        return "feed"
    if "receipt" in glass:
        return "receipt"
    if "ask" in glass:
        return "copy+ask"
    return "copy"


_OVER_CHECKS = {
    "adept_mood": lambda v: isinstance(v, str),
    "pause_look_at_skull": lambda v: isinstance(v, bool),
    "scum_hype": lambda v: _num(v) and 0.0 <= v <= 1.0,
    "mask_charges": lambda v: isinstance(v, int) and not isinstance(v, bool) and v >= 0,
    "mask_shatter_at": lambda v: _num(v) and v >= 0,
    "credit": lambda v: isinstance(v, str),
    "caption": _text_or_lines,
}
_OVER_ENUMS = {
    "scum_variant": "scum_variant",
    "mood": "primus_mood",
    "mask_state": "mask_state",
    "d20_mood": "d20_mood",
    "drz_pose": "drz_pose",
}
_SHOT_CHECKS = {
    "hold_after_s": lambda v: _num(v) and v >= 0,
    "pause_before_s": lambda v: _num(v) and v >= 0,
    "hard_cut_out": lambda v: isinstance(v, bool),
    "until": lambda v: _num(v) or isinstance(v, str),
}


def route_shot(
    setup: str, display: str | None = None, controls: dict | None = None
) -> RouteDecision:
    """Route one normalized shot; raises ``RoutingError`` on anything outside the matrix."""
    m = load_matrix()
    if controls is not None and not isinstance(controls, dict):
        _fail("controls must be an object")
    controls = dict(controls or {})
    if not isinstance(setup, str):
        _fail("setup must be a string")
    spec = m["setups"].get(setup)
    if spec is None:
        _fail(f"unknown setup {setup!r}")
    over = controls.pop("over", None) or {}
    if not isinstance(over, dict):
        _fail("controls.over must be an object")
    allowed_shot = m["shot_controls"][
        spec["kind"] if spec["kind"] in m["shot_controls"] else "specialist"
    ]
    bad = set(controls) - set(allowed_shot)
    if bad:
        _fail(f"unknown shot controls {sorted(bad)} for {setup} (allowed {allowed_shot})")
    for k, v in controls.items():
        if k in _SHOT_CHECKS and not _SHOT_CHECKS[k](v):
            _fail(f"invalid shot control {k}={v!r}")
    bad = set(over) - set(spec["over"])
    if bad:
        _fail(f"unknown over controls {sorted(bad)} for {setup} (allowed {spec['over']})")
    for k, v in over.items():
        if k == "glass":
            if v is not None:
                _check_glass(v, spec, m)
        elif k in _OVER_ENUMS:
            _check_enum(k, v, m["enums"][_OVER_ENUMS[k]])
        elif k in _OVER_CHECKS and not _OVER_CHECKS[k](v):
            _fail(f"invalid over control {k}={v!r}")
    if setup in ("cog_sermon", "cog_skull_cam") and over.get("glass") is not None:
        _fail(f"{setup} cannot carry over.glass")
    derived = derive_display(setup, over)
    if display is None:
        display = derived
    _check_enum("display", display, spec["displays"])
    if spec["kind"] == "host" and display != derived:
        _fail(f"display {display!r} disagrees with over.glass content ({derived!r})")
    route, renderer = spec["route"], spec.get("renderer")
    if spec["kind"] == "host" and controls.get("curse"):
        route, renderer = m["censor"]["route"], m["censor"]["renderer"]
    if route == "candidate_stage" and display in ("clip", "feed"):
        _fail(f"candidate_stage window cannot display {display!r}")
    return RouteDecision(
        setup=setup, kind=spec["kind"], camera=spec["camera"], route=route,
        renderer=renderer, display=display,
    )  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Validate shots against routing-matrix/v1")
    ap.add_argument("--shots", required=True, help="JSON list of {setup, display?, controls?}")
    args = ap.parse_args(argv)
    try:
        shots = json.loads(Path(args.shots).read_text(encoding="utf-8"))
        if not isinstance(shots, list) or not all(isinstance(s, dict) for s in shots):
            raise RoutingError("shots must be a JSON list of objects")
        out = [
            route_shot(s["setup"], s.get("display"), s.get("controls")).model_dump() for s in shots
        ]
    except (
        RoutingError, OSError, KeyError, TypeError, ValueError, AttributeError,
        json.JSONDecodeError,
    ) as e:  # fmt: skip
        print(f"routing: {e}", file=sys.stderr)
        return 2
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

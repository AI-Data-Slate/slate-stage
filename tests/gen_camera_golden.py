"""Regenerate tests/fixtures/camera_golden.json (committed-scene camera states).

Run from the repo root: ``uv run python tests/gen_camera_golden.py``.
Only regenerate on a deliberate change to existing camera behaviour.
"""

from __future__ import annotations

import json
from pathlib import Path

from slate_stage.camera_program import camera_state_at
from slate_stage.validate import load_scene

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tests" / "fixtures" / "camera_golden.json"


def snapshot() -> dict:
    out: dict = {}
    for idx, path in enumerate(sorted((ROOT / "scenes").glob("*.yaml"))):
        scene, errors = load_scene(path)
        if scene is None or errors:
            continue
        ends = [b.t_end for b in scene.beats] + [m.t_end for m in scene.camera_moves]
        horizon = max(ends, default=1.0)
        times = [round(horizon * i / 12, 6) for i in range(13)]
        rows = []
        for t in times:
            s = camera_state_at(scene, t)
            rows.append(
                [
                    t,
                    s.setup_id,
                    list(s.position),
                    list(s.rotation),
                    s.move_progress,
                    s.lens_mm,
                    list(s.shift),
                    s.fstop,
                    s.focus_m,
                ]
            )
        out[f"scene_{idx:02d}"] = rows
    return out


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(snapshot(), indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")

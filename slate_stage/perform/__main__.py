"""CLI for the acting map (python -m slate_stage.perform)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from .actors import build_performance, scene_emotions_from_scene


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build performance.json from cues.json")
    parser.add_argument("cues", type=Path, help="cues.json v1 input")
    parser.add_argument("--out", type=Path, required=True, help="performance.json output")
    parser.add_argument("--scene", type=Path, help="optional scene.yaml (beat emotions)")
    args = parser.parse_args(argv)

    cues = json.loads(args.cues.read_text(encoding="utf-8"))
    if cues.get("version") != 1:
        parser.error(f"unsupported cues version {cues.get('version')!r}; expected 1")
    emotions = None
    if args.scene is not None:
        scene = yaml.safe_load(args.scene.read_text(encoding="utf-8"))
        emotions = scene_emotions_from_scene(scene)
    performance = build_performance(cues, emotions)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(performance, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Turn a youtube-pilot Short spec into a 9:16 portrait scene for ``stage_build``.

    python -m slate_stage.tools.short_scene --spec short01_spec.json --timeline turns.json \\
        --out scenes/shorts/short01 [--pilot ~/lab/youtube-pilot] [--dry-run]

``--timeline`` is ``{"turns": [{"t0": s, "t1": s, "actor": "nine"|"ferrum"}, ...]}``: where every
spoken turn sits, indexed by the spec's ``beat["turns"]``. Per beat the tool

1. maps the beat ``kind`` to a cogitator ``Glass`` spec (``signoff_seal`` carries
   ``{"emblem": True}``) and renders it with ``tools/glass_export.py`` run by the pilot's own
   interpreter (``<pilot>/.venv/bin/python --spec-file --out-dir --name --width 852 --height 712``);
2. adds a setup ``short_<beat id>`` on ``reliquary_portrait_v1`` whose ``glass_ref`` is that PNG
   and whose ``cast_marks`` place both actors below the glass inside the Shorts safe box;
3. emits one scene beat per entry of ``beat["turns"]`` with ``Beat.setup_id`` = that setup.

Outputs in ``--out``: ``scene.yaml`` (9:16, ``fx: []``), ``performance.json`` (v1, no acting
curves yet: the audio step fills them), ``safe_boxes.json`` (``glass`` + ``actor_boxes`` for
``qa.gates --aspect 9:16 --safe-boxes``) and ``glass/<beat>.png``. Exit 0 ok, 2 bad input.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import yaml

from slate_stage.sets import reliquary_math as rm

SET_REF = "reliquary_portrait_v1"
GLASS_SIZE = (852, 712)
FPS = 30
ACTORS = ("nine", "ferrum")
CAST = [
    {"id": "nine", "rig_ref": "skull_mk3", "facing": "right", "mirror": False},
    {"id": "ferrum", "rig_ref": "adept_v3", "facing": "left", "mirror": False},
]
# Actor feet in portrait px (below the glass, inside the Shorts safe box) and their QA boxes.
ACTOR_PX = {"nine": (260.0, 1230.0), "ferrum": (710.0, 1230.0)}
ACTOR_BOXES = {"nine": (80, 960, 440, 1500), "ferrum": (520, 960, 900, 1500)}
ACTOR_DEPTH_Y = 0.0
# beat kind -> (status, tone, emblem). Every kind the pilot ships; unknown kinds fail closed.
KINDS: dict[str, tuple[str, str, bool]] = {
    "hook_slam": ("INCOMING", "amber", False),
    "terminal_brief": ("BRIEF", "green", False),
    "scorecard": ("SCORED", "green", False),
    "bar_compare": ("RECEIPT", "amber", False),
    "stat_callout": ("RECEIPT", "amber", False),
    "fullscreen_ladder": ("RANKED", "amber", False),
    "scum_crt": ("INTERCEPT", "green", False),
    "primus_stage": ("TRANSMIT", "amber", False),
    "drz_stage": ("TRANSMIT", "amber", False),
    "agency_roll": ("ROLL CALL", "amber", False),
    "signoff_seal": ("SIGNED OFF", "amber", True),
}


class ShortError(Exception):
    pass


def glass_spec(beat: dict) -> dict:
    """Beat -> cogitator Glass spec. ``signoff_seal`` gets the seal emblem."""
    kind = beat.get("kind")
    if kind not in KINDS:
        raise ShortError(f"beat {beat.get('id')!r}: unknown kind {kind!r}")
    status, tone, emblem = KINDS[kind]
    lines = [str(beat[k]) for k in ("title", "line1", "line2") if beat.get(k)]
    spec: dict = {
        "status": status,
        "status_tone": tone,
        "kicker": str(beat.get("kicker") or beat.get("sub") or kind.upper()),
        "title": lines or [str(beat.get("id", kind)).upper()],
    }
    if emblem:
        spec["emblem"] = True
    return spec


def cast_marks() -> dict:
    return {
        a: {
            "position": [
                round(v, 6) for v in rm.portrait_frame_to_world(*ACTOR_PX[a], ACTOR_DEPTH_Y)
            ]
        }
        for a in ACTORS
    }


def setup_for(beat_id: str, glass_ref: str) -> dict:
    cam = rm.portrait_camera()
    return {
        "id": f"short_{beat_id}",
        "set_ref": SET_REF,
        "framing": "wide",
        "camera_pos": list(cam["position"]),
        "camera_rotation": list(cam["rotation"]),
        "camera_lens_mm": round(cam["lens_mm"], 6),
        "camera_shift": [round(v, 6) for v in cam["shift"]],
        "camera_fstop": 0.0,
        "camera_focus_m": 0.0,
        "cast_marks": cast_marks(),
        "glass_ref": glass_ref,
    }


def safe_boxes() -> dict:
    x0, y0, x1, y1 = rm.portrait_glass_rect_in_frame()
    box = lambda label, b: dict(zip(("x0", "y0", "x1", "y1"), b, strict=True), label=label)  # noqa: E731
    return {
        "glass": [box("glass", (x0, y0, x1, y1))],
        "actor_boxes": [box(a, ACTOR_BOXES[a]) for a in ACTORS],
    }


def load_turns(timeline: dict, need: set[int]) -> dict[int, dict]:
    turns = timeline.get("turns")
    if not isinstance(turns, list):
        raise ShortError("timeline needs a 'turns' list")
    out = {}
    for i in sorted(need):
        try:
            t = turns[i]
            t0, t1, actor = float(t["t0"]), float(t["t1"]), t["actor"]
        except (IndexError, KeyError, TypeError, ValueError):
            raise ShortError(f"timeline has no usable turn {i}") from None
        if actor not in ACTORS or not (0 <= t0 < t1):
            raise ShortError(f"turn {i}: bad actor/times ({actor!r}, {t0}, {t1})")
        out[i] = {"t0": t0, "t1": t1, "actor": actor}
    return out


def build_scene(spec: dict, timeline: dict, glass_refs: dict[str, str], audio: list[str]) -> dict:
    beats_in = spec.get("beats")
    if not isinstance(beats_in, list) or not beats_in:
        raise ShortError("spec has no beats")
    need = {int(i) for b in beats_in for i in b.get("turns", [])}
    turns = load_turns(timeline, need)
    setups, beats = [], []
    for b in beats_in:
        bid, idx = b.get("id"), b.get("turns")
        if not bid or not idx:
            raise ShortError(f"beat {bid!r} needs an id and non-empty turns")
        setups.append(setup_for(bid, glass_refs[bid]))
        for i in idx:
            t = turns[int(i)]
            beats.append({
                "id": f"{bid}_t{i}", "t_start": t["t0"], "t_end": t["t1"],
                "actor_id": t["actor"], "actions": {}, "setup_id": f"short_{bid}",
            })  # fmt: skip
    beats.sort(key=lambda x: x["t_start"])
    first = setups[0]["id"]
    cast = [{**c, "setup_id": first} for c in CAST]
    return {
        "meta": {"fps": FPS, "resolution": [rm.PORTRAIT_W, rm.PORTRAIT_H], "aspect": "9:16"},
        "cast": cast, "setups": setups, "beats": beats, "camera_moves": [], "fx": [],
        "audio": {"stems": audio, "cues_ref": "cues.json"},
    }  # fmt: skip


def export_glass(
    runner: Callable, pilot: Path, repo: Path, spec: dict, out: Path
) -> dict[str, str]:
    """Render one glass PNG per beat with the pilot interpreter; return ``beat id -> glass_ref``."""
    py = pilot / ".venv" / "bin" / "python"
    refs: dict[str, str] = {}
    (out / "glass").mkdir(parents=True, exist_ok=True)
    for b in spec["beats"]:
        bid = b["id"]
        sf = out / "glass" / f"{bid}.glass_spec.json"
        sf.write_text(json.dumps(glass_spec(b), indent=2, ensure_ascii=False) + "\n")
        argv = [
            str(py), str(repo / "tools" / "glass_export.py"), "--source", str(pilot),
            "--spec-file", str(sf), "--out-dir", str(out / "glass"), "--name", bid,
            "--width", str(GLASS_SIZE[0]), "--height", str(GLASS_SIZE[1]),
        ]  # fmt: skip
        res = runner(argv)
        if res.returncode != 0:
            raise ShortError(f"glass_export failed for beat {bid!r} (exit {res.returncode})")
        png = out / "glass" / f"{bid}.png"
        try:
            refs[bid] = str(png.relative_to(repo))
        except ValueError:
            refs[bid] = str(png)
    return refs


def main(argv=None, runner: Callable = lambda a: subprocess.run(a, check=False)) -> int:  # noqa: B008
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--spec", type=Path, required=True)
    p.add_argument("--timeline", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pilot", type=Path, default=Path.home() / "lab" / "youtube-pilot")
    p.add_argument("--repo", type=Path, default=Path("."))
    p.add_argument("--audio-stem", action="append", default=[])
    p.add_argument("--dry-run", action="store_true", help="print the scene, run nothing")
    try:
        args = p.parse_args(argv)
    except SystemExit as exc:
        return 2 if exc.code else 0
    try:
        spec = json.loads(args.spec.read_text())
        timeline = json.loads(args.timeline.read_text())
        repo, out = args.repo.resolve(), args.out.resolve()
        if args.dry_run:
            refs = {b["id"]: f"{out}/glass/{b['id']}.png" for b in spec.get("beats", [])}
            for b in spec.get("beats", []):
                glass_spec(b)
        else:
            refs = export_glass(runner, args.pilot.expanduser(), repo, spec, out)
        scene = build_scene(spec, timeline, refs, args.audio_stem)
        from slate_stage.schema import Scene

        Scene.model_validate(scene)
        if args.dry_run:
            print(yaml.safe_dump(scene, sort_keys=False))
            return 0
        out.mkdir(parents=True, exist_ok=True)
        (out / "scene.yaml").write_text(yaml.safe_dump(scene, sort_keys=False))
        (out / "performance.json").write_text(
            json.dumps({"version": 1, "fps": FPS, "actors": {}}, indent=2) + "\n"
        )
        (out / "safe_boxes.json").write_text(json.dumps(safe_boxes(), indent=2) + "\n")
    except (ShortError, OSError, ValueError, KeyError) as exc:
        print(f"short_scene: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

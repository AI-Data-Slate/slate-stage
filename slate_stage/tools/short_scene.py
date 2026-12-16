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
curves yet: written once and never overwritten, an audio step outside this tool fills it),
``safe_boxes.json`` (``glass`` + ``actor_boxes`` for
``qa.gates --aspect 9:16 --safe-boxes``) and ``glass/<beat>.png``. Exit 0 ok, 2 bad input.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import yaml

from slate_stage.sets import reliquary_math as rm
from slate_stage.tools.fsutil import atomic_write_text

SET_REF = "reliquary_portrait_v1"
GLASS_SIZE = (852, 712)
FPS = 30
ACTORS = ("nine", "ferrum")
CAST = [
    {"id": "nine", "rig_ref": "skull_mk3", "facing": "right", "mirror": False},
    {"id": "ferrum", "rig_ref": "adept_v3", "facing": "left", "mirror": False},
]
# Actor bottom-centre in portrait px (below the glass, inside the Shorts safe box) and card
# height; placements and the reported QA boxes are both solved from the rig manifests.
ACTOR_FEET = {"nine": (270.0, 1500.0), "ferrum": (690.0, 1500.0)}
ACTOR_TARGET_H = 580.0
ACTOR_RIGS = {str(c["id"]): str(c["rig_ref"]) for c in CAST}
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


def _project_card(rig_ref: str, position, scale: float, width: int, height: int):
    """Screen box of one actor card, projected exactly as ``qa.geometry.actor_boxes`` does."""
    from types import SimpleNamespace

    from slate_stage.qa import geometry as geo

    cam = rm.portrait_camera()
    basis = geo.camera_basis(cam["position"], cam["rotation"])
    actor = SimpleNamespace(rig_ref=rig_ref, rig_variant=None)
    mark = SimpleNamespace(position=tuple(position), scale=scale, rig_variant=None)
    pts = [
        geo.project(c, cam["position"], basis, width, height, cam["lens_mm"], cam["shift"])
        for c in geo._mark_corners(actor, mark, None)  # noqa: SLF001
    ]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


def fit_placements() -> dict[str, dict]:
    """Mark position + scale per actor, solved from the rig manifest geometry.

    The card projects affinely at a fixed depth, so scale and position follow from one probe
    box: scale it to ``ACTOR_TARGET_H`` px tall, then move its bottom-centre onto ``ACTOR_FEET``.
    """
    w, h = rm.PORTRAIT_W, rm.PORTRAIT_H
    out = {}
    for a, rig in ACTOR_RIGS.items():
        p0 = rm.portrait_frame_to_world(w / 2, h / 2, ACTOR_DEPTH_Y)
        ax = _project_point(p0, w, h)
        x0, y0, x1, y1 = _project_card(rig, p0, 1.0, w, h)
        s = ACTOR_TARGET_H / (y1 - y0)
        fx, fy = ACTOR_FEET[a]
        nax = fx - s * ((x0 + x1) / 2 - ax[0])
        nay = fy - s * (y1 - ax[1])
        pos = rm.portrait_frame_to_world(nax, nay, ACTOR_DEPTH_Y)
        out[a] = {"position": [round(v, 6) for v in pos], "scale": round(s, 6)}
    return out


def _project_point(p, w: int, h: int):
    from slate_stage.qa import geometry as geo

    cam = rm.portrait_camera()
    basis = geo.camera_basis(cam["position"], cam["rotation"])
    return geo.project(p, cam["position"], basis, w, h, cam["lens_mm"], cam["shift"])


def cast_marks() -> dict:
    return fit_placements()


def actor_boxes_px() -> dict[str, tuple[int, int, int, int]]:
    """Actor boxes reported to the QA: the projection of the placements actually emitted."""
    w, h = rm.PORTRAIT_W, rm.PORTRAIT_H
    out = {}
    for a, m in fit_placements().items():
        x0, y0, x1, y1 = _project_card(ACTOR_RIGS[a], m["position"], m["scale"], w, h)
        out[a] = (math.floor(x0), math.floor(y0), math.ceil(x1), math.ceil(y1))
    return out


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
        "actor_boxes": [box(a, b) for a, b in actor_boxes_px().items()],
    }


STEM_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")


def _num(v, what: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ShortError(f"{what}: not a finite number ({v!r})")
    try:
        f = float(v)
    except OverflowError:
        raise ShortError(f"{what}: number out of range") from None
    if not math.isfinite(f):
        raise ShortError(f"{what}: not a finite number ({v!r})")
    return f


def check_spec(spec) -> list[dict]:
    """Beats of a spec, fully validated: plain unique id stems, known kinds, int turn indices."""
    beats = spec.get("beats") if isinstance(spec, dict) else None
    if not isinstance(beats, list) or not beats:
        raise ShortError("spec has no beats")
    seen: set[str] = set()
    for b in beats:
        if not isinstance(b, dict):
            raise ShortError(f"beat {b!r}: not an object")
        bid = b.get("id")
        if not isinstance(bid, str) or not STEM_RE.fullmatch(bid):
            raise ShortError(f"beat id {bid!r}: want a plain stem [A-Za-z0-9_-], no path parts")
        if bid in seen:
            raise ShortError(f"duplicate beat id {bid!r}")
        seen.add(bid)
        if b.get("kind") not in KINDS:
            raise ShortError(f"beat {bid!r}: unknown kind {b.get('kind')!r}")
        idx = b.get("turns")
        if not isinstance(idx, list) or not idx:
            raise ShortError(f"beat {bid!r} needs an id and non-empty turns")
        if any(isinstance(i, bool) or not isinstance(i, int) or i < 0 for i in idx):
            raise ShortError(f"beat {bid!r}: turns must be non-negative integers ({idx!r})")
    return beats


def load_turns(timeline: dict, need: set[int]) -> dict[int, dict]:
    turns = timeline.get("turns") if isinstance(timeline, dict) else None
    if not isinstance(turns, list):
        raise ShortError("timeline needs a 'turns' list")
    out = {}
    for i in sorted(need):
        try:
            t = turns[i]
            actor = t["actor"]
            t0, t1 = _num(t["t0"], f"turn {i} t0"), _num(t["t1"], f"turn {i} t1")
        except (IndexError, KeyError, TypeError):
            raise ShortError(f"timeline has no usable turn {i}") from None
        if actor not in ACTORS or not (0 <= t0 < t1):
            raise ShortError(f"turn {i}: bad actor/times ({actor!r}, {t0}, {t1})")
        out[i] = {"t0": t0, "t1": t1, "actor": actor}
    return out


def build_scene(spec: dict, timeline: dict, glass_refs: dict[str, str], audio: list[str]) -> dict:
    beats_in = check_spec(spec)
    need = {i for b in beats_in for i in b["turns"]}
    turns = load_turns(timeline, need)
    setups, beats = [], []
    for b in beats_in:
        bid, idx = b["id"], b["turns"]
        setups.append(setup_for(bid, glass_refs[bid]))
        for i in idx:
            t = turns[i]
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
        bid = b["id"]  # a validated plain stem: it cannot leave out/glass
        if (out / "glass").is_symlink():
            raise ShortError(f"{out / 'glass'} is a symlink")
        sf = out / "glass" / f"{bid}.glass_spec.json"
        png = out / "glass" / f"{bid}.png"
        for leaf in (png, sf):  # protect every leaf BEFORE the exporter writes anything
            if leaf.is_symlink():
                raise ShortError(f"{leaf} is a symlink")
        if png.exists():  # a previous run's PNG must not satisfy this run's export
            png.unlink()
        atomic_write_text(sf, json.dumps(glass_spec(b), indent=2, ensure_ascii=False) + "\n")
        argv = [
            str(py), str(repo / "tools" / "glass_export.py"), "--source", str(pilot),
            "--spec-file", str(sf), "--out-dir", str(out / "glass"), "--name", bid,
            "--width", str(GLASS_SIZE[0]), "--height", str(GLASS_SIZE[1]),
        ]  # fmt: skip
        res = runner(argv)
        if res.returncode != 0:
            raise ShortError(f"glass_export failed for beat {bid!r} (exit {res.returncode})")
        if png.is_symlink() or not png.is_file() or png.stat().st_size == 0:
            raise ShortError(f"glass_export produced no PNG for beat {bid!r}")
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
        # Everything is validated (inputs, schema, scene semantics) before any side effect.
        beats = check_spec(spec)
        for b in beats:
            glass_spec(b)
        placeholder = {b["id"]: f"{out}/glass/{b['id']}.png" for b in beats}
        scene = build_scene(spec, timeline, placeholder, args.audio_stem)
        from slate_stage.schema import Scene
        from slate_stage.validate import validate_semantics

        model = Scene.model_validate(scene)
        problems = validate_semantics(model, out / "scene.yaml")
        if problems:
            raise ShortError("invalid scene: " + "; ".join(problems))
        if args.dry_run:
            print(yaml.safe_dump(scene, sort_keys=False))
            return 0
        refs = export_glass(runner, args.pilot.expanduser(), repo, spec, out)
        scene = build_scene(spec, timeline, refs, args.audio_stem)
        Scene.model_validate(scene)
        out.mkdir(parents=True, exist_ok=True)
        atomic_write_text(out / "scene.yaml", yaml.safe_dump(scene, sort_keys=False))
        perf = out / "performance.json"
        if not perf.exists() and not perf.is_symlink():  # the audio step owns it once filled
            empty = {"version": 1, "fps": FPS, "actors": {}}
            atomic_write_text(perf, json.dumps(empty, indent=2) + "\n")
        atomic_write_text(out / "safe_boxes.json", json.dumps(safe_boxes(), indent=2) + "\n")
    except (ShortError, OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        print(f"short_scene: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

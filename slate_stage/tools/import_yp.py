"""Import the five EP09 scene_02 shots (excerpt 13.567-51.967 s) from youtube-pilot.

Usage::

    uv run python -m slate_stage.tools.import_yp --pilot ~/lab/youtube-pilot

Writes the excerpt scene YAML, 30 fps cues + performance JSON, the trimmed mix wav
and the two per-shot glass PNGs. Nothing private is committed: ``cache/`` and
``work/`` are gitignored. Cast marks are projected from the aired setup landmarks
(never hand-typed), so apparent character size matches the aired cut per setup.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import subprocess
import sys
import tempfile
import wave
from fractions import Fraction
from pathlib import Path

import yaml

from slate_stage.cues.builder import sha256_file
from slate_stage.perform.actors import build_performance, scene_emotions_from_scene
from slate_stage.rigs.manifest import RigManifest, load_manifest
from slate_stage.rigs.paths import manifest_path
from slate_stage.sets import reliquary_math as rm
from slate_stage.tools import cues_build

FPS = 30
T0 = 407 / FPS
T1 = 1559 / FPS
DUR = round(T1 - T0, 3)
KEPT_TURNS = (1, 2, 3, 4, 5)
BEAT_FRAMES = (0, 40, 363, 693, 755, 1152)
SKULL_BONE_TARGET = 72.5
# IX bone height over Ferrum hood height in a shared shot (EP16 v7 parity): the aired
# skull-cam crop is larger than MAX, so it is brought down to TARGET.
SHARED_BONE_HOOD_MAX = 1.1
SHARED_BONE_HOOD_TARGET = 0.75
CAMERA_FOR_SETUP = {
    "cog_sermon": "cog_close",
    "cog_intercept_amber": "cog_feed",
    "cog_skull_cam": "cog_gap",
    "cog_intercept_green": "cog_feed",
}
SETUP_SOURCE = {
    "cog_sermon": "cog_sermon",
    "cog_intercept_amber": "cog_intercept",
    "cog_skull_cam": "cog_skull_cam",
    "cog_intercept_green": "cog_intercept",
}
BEATS = (
    ("ferrum", "cog_sermon"),
    ("nine", "cog_intercept_amber"),
    ("ferrum", "cog_sermon"),
    ("nine", "cog_skull_cam"),
    ("ferrum", "cog_intercept_green"),
)
GLASS_SHOTS = {"shot2_amber": 2, "shot5_green": 5}
GLASS_BOX = (1232, 934)
WORK_REL = Path("work/ep09_scene_02")


def slice_cues(full: dict, t0: float = T0, dur: float = DUR, fps: int = FPS) -> dict:
    """Slice ``full`` to ``[t0, t0+dur)``, keep turns 1..5 renumbered 0..4, lead_s 0."""
    lead = float(full["lead_s"])
    delta = lead - t0
    rate = full["envelope"]["rate"]

    def clamp(v: float) -> float:
        return round(min(dur, max(0.0, v)), 6)

    by_i = {t["i"]: t for t in full["turns"]}
    turns = []
    for old in KEPT_TURNS:
        t = dict(by_i[old])
        t["i"] = old - 1
        for key in ("start_s", "end_s", "speech_start_s", "speech_end_s"):
            t[key] = clamp(t[key] + delta)
        turns.append(t)

    words = []
    for w in full["words"]:
        if w["turn"] not in KEPT_TURNS:
            continue
        n = {**w, "turn": w["turn"] - 1, "t0": w["t0"] + delta, "t1": w["t1"] + delta}
        if n["t1"] <= 0.0 or n["t0"] >= dur:
            continue
        n["t0"], n["t1"] = clamp(n["t0"]), clamp(n["t1"])
        words.append(n)

    lo = by_i[KEPT_TURNS[0]]["start_s"] - 1e-6
    hi = by_i[KEPT_TURNS[-1]]["end_s"] + 1e-6
    visemes = []
    for v in full["visemes"]:
        if not lo <= v["t0"] <= hi:
            continue
        n = {**v, "t0": v["t0"] + delta, "t1": v["t1"] + delta}
        if n["t1"] <= 0.0 or n["t0"] >= dur:
            continue
        n["t0"], n["t1"] = clamp(n["t0"]), clamp(n["t1"])
        visemes.append(n)

    start = round((t0 - lead) * rate)
    count = round(dur * rate)
    envelope: dict = {"rate": rate}
    for actor in full["cast_map"].values():
        samples = list(full["envelope"].get(actor, []))[max(start, 0) : start + count]
        envelope[actor] = samples + [0.0] * (count - len(samples))
    return {
        "version": 1,
        "fps": fps,
        "lead_s": 0.0,
        "duration": dur,
        "source": dict(full["source"]),
        "cast_map": dict(full["cast_map"]),
        "turns": turns,
        "words": words,
        "visemes": visemes,
        "envelope": envelope,
    }


def trim_wav(src: Path, dst: Path, t0: float = T0, dur: float = DUR) -> int:
    """Trim ``src`` to ``[t0, t0+dur)`` with the stdlib wave module; returns frames."""
    with wave.open(str(src), "rb") as r:
        sr = r.getframerate()
        r.setpos(round(t0 * sr))
        frames = r.readframes(round(dur * sr))
        params = r.getparams()
    dst.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(dst), "wb") as w:
        w.setparams(params)
        w.writeframes(frames)
    return len(frames) // (params.sampwidth * params.nchannels)


def frame_edges(frames: tuple[int, ...] = BEAT_FRAMES, fps: int = FPS) -> list[float]:
    """Beat edges in seconds, floored to 6 decimals.

    Rounding could land above ``f / fps`` (755/30 -> 25.166667), which would
    leave frame f's own timestamp inside the previous beat. Flooring keeps
    ``edge <= f / fps`` so every cut frame belongs to the beat it opens.
    """
    return [float(math.floor(Fraction(f, fps) * 10**6)) / 10**6 for f in frames]


def cues_ref_for(scene_out: Path, cues_out: Path) -> str:
    """``audio.cues_ref`` (relative to the scene file's folder) for ``cues_out``."""
    return Path(os.path.relpath(cues_out, scene_out.parent)).as_posix()


# --- cast mark projection -------------------------------------------------------


def _crop_to_wide(camera: str, u: float, v: float) -> tuple[float, float]:
    x0, y0, x1, y1 = rm.BOXES[camera]
    return x0 + u / rm.FRAME_W * (x1 - x0), y0 + v / rm.FRAME_H * (y1 - y0)


def _mark(camera: str, uv: tuple[float, float], y_m: float, h_px: float, height_m: float) -> dict:
    wx, wy = _crop_to_wide(camera, *uv)
    pos = rm.frame_to_world(wx, wy, y_m)
    scale = (h_px / rm.FRAME_H * rm.frame_h_m_at(camera, y_m)) / height_m
    return {"position": [round(c, 6) for c in pos], "scale": round(scale, 6)}


def _variant_dims(manifest: RigManifest, variant: str) -> tuple[int, int]:
    png = manifest.variants[variant].png
    for f in manifest.files:
        if f.path == png and f.width and f.height:
            return f.width, f.height
    raise ValueError(f"manifest has no dimensions for variant {variant!r}")


def ferrum_mark(
    setup: dict, camera: str, rig: dict, manifest: RigManifest, rig_variant: str, y_m: float
) -> dict:
    a = setup["adept"]
    ox, oy = manifest.variants[rig_variant].origin_pct
    head = rig["regions"]["head"]["c"]
    w, h = _variant_dims(manifest, rig_variant)
    h_px = float(a["h"])
    hood_u, hood_v = a["hood"]
    uv = (
        hood_u + (ox - head[0]) / 100.0 * (h_px * w / h),
        hood_v + (oy - head[1]) / 100.0 * h_px,
    )
    out = _mark(camera, uv, y_m, h_px, manifest.height_m)
    out["rig_variant"] = rig_variant
    return out


def resolve_skull(setup: dict) -> dict:
    """Aired Mk III skull dict for a setup (``mk2`` then ``mk3`` overrides applied)."""
    k = dict(setup["skull"])
    for ver in ("mk2", "mk3"):
        o = k.get(ver)
        if isinstance(o, dict):
            k.update(o)
        elif isinstance(o, str):
            k["view"] = o
    return k


def nine_mark(
    setup: dict, camera: str, bone: tuple[float, float], manifest: RigManifest, y_m: float
) -> dict:
    k = resolve_skull(setup)
    fit = SKULL_BONE_TARGET / (bone[1] - bone[0])
    out = _mark(camera, tuple(k["at"]), y_m, k["h"] * fit, manifest.height_m)
    out["rig_variant"] = "r045"
    return out


def cap_shared_nine(
    nine: dict,
    ferrum: dict,
    bone: tuple[float, float],
    head_ry: float,
    nine_height_m: float,
    ferrum_height_m: float,
) -> dict:
    """Shrink IX (about its bone centre anchor) when it would dwarf Ferrum's hood."""
    nine_depth = nine["position"][1] + 8.0
    ferrum_depth = ferrum["position"][1] + 8.0
    hood = 2 * head_ry / 100 * ferrum["scale"] * ferrum_height_m / ferrum_depth
    size = (bone[1] - bone[0]) / 100 * nine["scale"] * nine_height_m / nine_depth
    if size / hood <= SHARED_BONE_HOOD_MAX:
        return nine
    return {**nine, "scale": round(nine["scale"] * SHARED_BONE_HOOD_TARGET * hood / size, 6)}


def depth_for(setup_id: str, setup: dict) -> tuple[float, float]:
    """(ferrum_y, nine_y): fixed offsets keep cards off a shared plane (no z-fighting)."""
    ferrum_y = 0.08 if setup_id == "cog_skull_cam" else 0.0
    if setup_id.startswith("cog_intercept"):
        nine_y = -0.02
    elif setup_id == "cog_skull_cam":
        nine_y = 0.0
    else:
        nine_y = 0.08 if setup.get("skull", {}).get("layer") == "behind" else 0.0
    return ferrum_y, nine_y


def build_setups(
    setups_json: dict,
    rigs: dict,
    manifests: dict,
    glass_dir: Path = Path("cache/slice_glass"),
) -> list[dict]:
    glass_refs = {
        "cog_intercept_amber": (glass_dir / "shot2_amber.png").as_posix(),
        "cog_intercept_green": (glass_dir / "shot5_green.png").as_posix(),
    }
    setups = []
    for sid, cam in CAMERA_FOR_SETUP.items():
        src = setups_json[SETUP_SOURCE[sid]]
        cfg = rm.camera_for(cam)
        ferrum_y, nine_y = depth_for(sid, src)
        rig_path = src["adept"]["rig"]
        variant = "nostaff" if rig_path.endswith("rig_nostaff.json") else "staff"
        marks = {
            "nine": nine_mark(src, cam, tuple(rigs["nine_bone"]), manifests["skull_mk3"], nine_y),
            "ferrum": ferrum_mark(
                src, cam, rigs[variant], manifests["adept_v3"], variant, ferrum_y
            ),
        }
        marks["nine"] = cap_shared_nine(
            marks["nine"],
            marks["ferrum"],
            tuple(rigs["nine_bone"]),
            rigs[variant]["regions"]["head"]["r"][1],
            manifests["skull_mk3"].height_m,
            manifests["adept_v3"].height_m,
        )
        setups.append(
            {
                "id": sid,
                "set_ref": "reliquary_v1",
                "framing": "closeup",
                "camera_pos": list(cfg["position"]),
                "camera_rotation": list(cfg["rotation"]),
                "camera_lens_mm": round(cfg["lens_mm"], 6),
                "camera_shift": [round(c, 6) for c in cfg["shift"]],
                "camera_fstop": 0.0,
                "camera_focus_m": 0.0,
                "cast_marks": marks,
                "glass_ref": glass_refs.get(sid),
            }
        )
    return setups


JAW_REST_FLOOR = 0.04  # fraction of the actor's own envelope peak
JAW_MAX_STEP = 0.375  # largest per-frame jaw step the original keys already use
JAW_REST_MIN_FRAMES = 4  # >= 133 ms; shorter dips are syllable articulation


def _short_tail_closes(f, end, dense, protected, onsets, quiet, min_frames) -> bool:
    """True for a < min_frames unprotected tail that lies inside a sustained
    silence and runs straight into a closing-to-zero boundary.

    A protected onset/ramp key can split one long pause into pieces that are
    each too short to shut; this finds the tail whose next key is the closing
    ramp (or a zero key) so the jaw is not held open through true silence.
    """
    nxt = end + 1
    if nxt not in protected or not quiet(nxt):
        return False
    if dense.get(nxt, 0.0) != 0.0:
        ramp = nxt not in onsets and dense[nxt] > dense.get(nxt + 1, 0.0) == 0.0
        if not (ramp and quiet(nxt + 1)):
            return False
    lo, hi = f, end + 1
    while quiet(lo - 1):
        lo -= 1
    while quiet(hi + 1):
        hi += 1
    return hi - lo + 1 >= min_frames


def close_jaw_on_rests(
    jaw: list[list],
    cues: dict,
    actor: str = "nine",
    floor: float = JAW_REST_FLOOR,
    min_frames: int = JAW_REST_MIN_FRAMES,
) -> list[list]:
    """Shut the jaw across sustained silences inside the actor's own turns.

    Rhubarb holds the last shape until the next cue, so a pause between words
    leaves the mouth open. A rest is a run of >= `min_frames` frames inside the
    actor's turn where that actor's envelope is below `floor` of its own peak.
    Viseme onset frames (and an existing ease ramp key right before one) are
    never touched; the first rest frame is half-open, the rest are shut.
    """
    from slate_stage.perform.curves import frame_at

    if not jaw:
        return jaw
    fps, lead = cues["fps"], cues["lead_s"]
    rate = cues["envelope"]["rate"]
    env = cues["envelope"].get(actor, [])
    turns = [t for t in cues["turns"] if t["actor"] == actor]
    windows = [(t["speech_start_s"], t["speech_end_s"]) for t in turns]
    if not env or not windows:
        return jaw
    in_win = [
        env[i] for s, e in windows for i in range(int(s * rate), min(int(e * rate) + 1, len(env)))
    ]
    if not in_win or max(in_win) <= 0:
        return jaw
    limit = floor * max(in_win)
    first, last = jaw[0][0], jaw[-1][0]
    key_frames = {f for f, _ in jaw}
    onsets = {frame_at(v["t0"], fps, lead) for v in cues["visemes"] if v["actor"] == actor}
    protected = set(onsets) | {o - 1 for o in onsets if o - 1 in key_frames}
    dense: dict[int, float] = {}
    value = 0.0
    keys = {int(f): float(v) for f, v in jaw}
    for f in range(first, last + 1):
        value = keys.get(f, value)
        dense[f] = value

    def quiet(f: int) -> bool:
        t = f / fps - lead
        if not any(s <= t <= e for s, e in windows):
            return False
        i = int(t * rate)
        return 0 <= i < len(env) and env[i] < limit

    out = dict(dense)
    f = first
    while f <= last:
        if not quiet(f) or f in protected:
            f += 1
            continue
        end = f
        while end + 1 <= last and quiet(end + 1) and end + 1 not in protected:
            end += 1
        if end - f + 1 < min_frames and _short_tail_closes(
            f, end, dense, protected, onsets, quiet, min_frames
        ):
            out[f] = dense[f] * 0.5
            for g in range(f + 1, end + 2):
                out[g] = 0.0
        elif end - f + 1 >= min_frames:
            for g in range(f, end + 1):
                out[g] = 0.0
            out[f] = dense[f] * 0.5 if f > first else 0.0
            nxt = dense.get(end + 1, 0.0)
            if nxt > JAW_MAX_STEP and end > f:
                out[end] = nxt * 0.5  # lead-in frame: no 0 -> big-open jump
            ramp = end + 1
            # Closing ramp into a silent onset: the jaw is already shut, so a
            # 0 -> small -> 0 blip would only re-open it for one frame.
            if (
                ramp in protected
                and ramp not in onsets
                and out[end] == 0.0
                and dense.get(ramp, 0.0) > dense.get(ramp + 1, 0.0)
            ):
                out[ramp] = 0.0
        f = end + 1
    points: list[list] = []
    previous: float | None = None
    for g in range(first, last + 1):
        if previous is None or out[g] != previous or g == last:
            points.append([g, out[g]])
            previous = out[g]
    return points


def build_scene(setups: list[dict], cues_ref: str = "ep09_s02_excerpt/cues.json") -> dict:
    edges = frame_edges()
    beats = []
    for n, (actor, setup_id) in enumerate(BEATS, start=1):
        beats.append(
            {
                "id": f"shot_{n:02d}",
                "t_start": edges[n - 1],
                "t_end": edges[n],
                "actor_id": actor,
                "setup_id": setup_id,
                "actions": {"emotion": "neutral", "look_at": None},
            }
        )
    return {
        "meta": {"fps": FPS, "resolution": [1920, 1080], "aspect": "16:9"},
        "cast": [
            {
                "id": "nine",
                "rig_ref": "skull_mk3",
                "setup_id": "cog_intercept_amber",
                "facing": "right",
                "mirror": False,
            },
            {
                "id": "ferrum",
                "rig_ref": "adept_v3",
                "setup_id": "cog_sermon",
                "facing": "left",
                "mirror": False,
            },
        ],
        "setups": setups,
        "beats": beats,
        "camera_moves": [],
        "fx": [
            {
                "id": "candles",
                "kind": "candle_flicker",
                "t_start": 0.0,
                "t_end": DUR,
                "intensity": 1.0,
            },
            {"id": "incense", "kind": "smoke", "t_start": 0.0, "t_end": DUR, "intensity": 1.0},
        ],
        "audio": {"stems": [], "cues_ref": cues_ref},
    }


def glass_specs(shots: dict, setups_json: dict) -> dict[str, dict]:
    """Per-shot glass spec: aired ``over.glass`` merged over the intercept glass."""
    base = copy.deepcopy(setups_json["cog_intercept"]["glass"])
    out: dict[str, dict] = {}
    for name, turn in GLASS_SHOTS.items():
        over = next(s for s in shots if s["turns"] == [turn, turn])["over"]["glass"]
        out[name] = {**base, **over, "box": [0, 0, *GLASS_BOX]}
    return out


def export_glass(pilot: Path, specs: dict[str, dict], out_dir: Path, runner=subprocess.run) -> None:
    py = pilot / ".venv" / "bin" / "python"
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
        for name, spec in specs.items():
            spec_file = Path(tmp) / f"{name}.json"
            spec_file.write_text(json.dumps(spec), encoding="utf-8")
            runner(
                [
                    str(py),
                    "tools/glass_export.py",
                    "--source",
                    str(pilot),
                    "--spec-file",
                    str(spec_file),
                    "--out-dir",
                    str(out_dir),
                    "--name",
                    name,
                    "--width",
                    str(GLASS_BOX[0]),
                    "--height",
                    str(GLASS_BOX[1]),
                ],
                check=True,
            )


# --- CLI ---------------------------------------------------------------------------


def preflight_rhubarb(root: Path) -> list[Path]:
    missing = [
        root / WORK_REL / "rhubarb" / f"turn_{i:02d}.json"
        for i in KEPT_TURNS
        if not (root / WORK_REL / "rhubarb" / f"turn_{i:02d}.json").is_file()
    ]
    return missing


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot", type=Path, default=cues_build.DEFAULT_PILOT)
    p.add_argument("--out", type=Path, default=Path("scenes/ep09_s02_excerpt.yaml"))
    p.add_argument("--cues-out", type=Path, default=Path("scenes/ep09_s02_excerpt/cues.json"))
    p.add_argument(
        "--perf-out", type=Path, default=Path("scenes/ep09_s02_excerpt/performance.json")
    )
    p.add_argument("--wav-out", type=Path, default=Path("cache/ep09_s02_excerpt/scene_02_mix.wav"))
    p.add_argument("--glass-dir", type=Path, default=Path("cache/slice_glass"))
    p.add_argument("--skip-rhubarb", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.perf_out.parent != args.cues_out.parent or args.perf_out.name != "performance.json":
        print(
            "error: --perf-out must be <cues-out dir>/performance.json "
            "(the director resolves performance.json beside cues_ref)",
            file=sys.stderr,
        )
        return 2
    pilot = args.pilot.expanduser()
    root = Path.cwd()
    if args.skip_rhubarb:
        missing = preflight_rhubarb(root)
        if missing:
            print(
                "error: --skip-rhubarb needs existing Rhubarb output; missing: "
                + ", ".join(str(m) for m in missing)
                + " (rerun without --skip-rhubarb)",
                file=sys.stderr,
            )
            return 2

    work = root / WORK_REL
    work.mkdir(parents=True, exist_ok=True)
    full = cues_build.run_build(
        ep="ep09",
        scene="scene_02",
        out_path=work / "full_cues_30fps.json",
        pilot_dir=pilot,
        skip_rhubarb=args.skip_rhubarb,
        fps=FPS,
    )
    cues = slice_cues(full)
    trim_wav(pilot / "renders/ep09/scene_02_mix.wav", args.wav_out)
    cues["source"] = {
        "wav": "scene_02_mix.wav",
        "wav_sha256": sha256_file(args.wav_out),
        "timings": full["source"]["timings"],
        "words": full["source"]["words"],
    }

    setups_json = json.loads((pilot / "assets/stage/setups.json").read_text())
    setups_json = setups_json.get("setups", setups_json)
    shots = json.loads((pilot / "scripts/ep09_shots.json").read_text())["scene_02"]
    rigs = {
        "staff": json.loads((pilot / "assets/adept_v3/rig.json").read_text()),
        "nostaff": json.loads((pilot / "assets/adept_v3/rig_nostaff.json").read_text()),
        "nine_bone": json.loads((pilot / "assets/skull_mk3/rig_R045.json").read_text())["bone"],
    }
    manifests = {r: load_manifest(manifest_path(r)) for r in ("skull_mk3", "adept_v3")}
    scene = build_scene(
        build_setups(setups_json, rigs, manifests, args.glass_dir),
        cues_ref_for(args.out, args.cues_out),
    )

    from slate_stage.cues import validate_cues
    from slate_stage.schema import Scene

    errors = validate_cues(cues)
    if errors:
        print(
            "error: excerpt cues failed validation:\n  - " + "\n  - ".join(errors), file=sys.stderr
        )
        return 1
    model = Scene.model_validate(scene)

    for path in (args.out, args.cues_out, args.perf_out):
        path.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(yaml.safe_dump(scene, sort_keys=False), encoding="utf-8")
    args.cues_out.write_text(json.dumps(cues, indent=2) + "\n", encoding="utf-8")
    perf = build_performance(cues, scene_emotions_from_scene(model.model_dump()))
    if "nine" in perf["actors"]:
        nine = perf["actors"]["nine"]
        nine["jaw"] = close_jaw_on_rests(nine["jaw"], cues)
    args.perf_out.write_text(json.dumps(perf, indent=2) + "\n", encoding="utf-8")

    export_glass(pilot, glass_specs(shots, setups_json), args.glass_dir)
    print(f"wrote {args.out}, {args.cues_out}, {args.perf_out}, {args.wav_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

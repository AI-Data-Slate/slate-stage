"""Consume a ``slate-stage/long-manifest/v1`` and emit scene.yaml + cues.json + performance.json.

    python -m slate_stage.tools.import_long_manifest --manifest M --scene-id S \\
        --out-scene DIR/scene.yaml --out-cues DIR/cues.json [--out-perf DIR/performance.json] \\
        [--cues-source cues.json] [--repo-root R] [--glass-dir R/work/.../glass] \\
        [--allow-placeholder-glass]

Exit ``2`` on any contract violation (never ``1``: that is ``validate.py``'s semantic code).
Pure Python: no Blender, no subprocess.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path, PurePosixPath
from typing import Any, NoReturn

import yaml
from pydantic import BaseModel, ConfigDict

from slate_stage.cues.envelope import DEFAULT_RATE
from slate_stage.cues.validate import validate_cues
from slate_stage.perform.actors import build_performance, scene_emotions_from_scene
from slate_stage.schema import (
    ActorAction,
    ActorPlacement,
    Audio,
    Beat,
    BeatTransition,
    CastEntry,
    Meta,
    Scene,
    Setup,
)
from slate_stage.sets import mechanicus_screen_math as msm
from slate_stage.sets import reliquary_math
from slate_stage.tools.fsutil import atomic_write_text

SCHEMA_VERSION = "slate-stage/long-manifest/v1"
TOL = 1e-6
PATH_KEYS = ("rel_path", "stem_rel_path", "words_rel_path", "rhubarb_rel_path", "renderer")
DEFAULT_CAST_MAP = {"DRONE": "nine", "ADEPT": "ferrum"}
STAGE_CAST_IDS = frozenset(DEFAULT_CAST_MAP.values())
DEFAULT_SET_REF = "reliquary_v1"
DEFAULT_SCREEN_PRESET = "front"
# Host-capable studio: the reliquary diorama (layers + calibrated cast marks) with the flat
# painted bezel replaced by the 3D brass Mechanicus screen. Never carries ``cast = {}``.
HOST_SCREEN_SET_REF = "reliquary_mechanicus_v1"
HOST_SET_REFS = frozenset({DEFAULT_SET_REF, HOST_SCREEN_SET_REF})
HOST_CAMERAS = frozenset({"cog_wide", "cog_close", "cog_gap"})


class ImportErr(Exception):
    """Contract violation (CLI exit 2)."""


class SceneArtifacts(BaseModel):
    """Everything one imported scene writes (kept strict: no stray keys)."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    scene: Scene
    cues: dict
    performance: dict


def _fail(msg: str) -> NoReturn:
    raise ImportErr(msg)


def canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def manifest_digest(m: dict) -> str:
    return sha256_text(canonical({k: v for k, v in m.items() if k != "manifest_sha256"}))


def spec_digest(spec: dict) -> str:
    return sha256_text(canonical({k: v for k, v in spec.items() if k != "spec_sha256"}))


def _check_rel(value: Any, where: str) -> None:
    if value is None:
        return
    if not isinstance(value, str) or not value:
        _fail(f"{where}: path must be a non-empty string")
    p = PurePosixPath(value)
    if value.startswith("/") or p.is_absolute() or ".." in p.parts or "\\" in value:
        _fail(f"{where}: path {value!r} must be relative POSIX without '..'")


def _walk_paths(m: dict) -> None:
    for k in m.get("inputs", {}):
        _check_rel(k, "inputs")
    _check_rel(m.get("audio_master", {}).get("rel_path"), "audio_master.rel_path")
    for w in m["windows"]:
        _check_rel(w.get("renderer"), f"window {w.get('window_id')}.renderer")
        for a in w.get("assets", []):
            _check_rel(a.get("rel_path"), f"window {w.get('window_id')}.assets")
    for t in m["speech_turns"]:
        for key in PATH_KEYS:
            _check_rel(t.get(key), f"turn {t.get('turn_id')}.{key}")


def _check_finite(v: Any, where: str) -> None:
    """Reject NaN/Infinity anywhere in the manifest (json.loads accepts them)."""
    if isinstance(v, float) and not math.isfinite(v):
        _fail(f"non-finite number at {where}")
    elif isinstance(v, dict):
        for k, x in v.items():
            _check_finite(x, f"{where}.{k}")
    elif isinstance(v, list):
        for i, x in enumerate(v):
            _check_finite(x, f"{where}[{i}]")


def validate_manifest(m: Any) -> None:
    """Structural + digest + window-contiguity checks; raises ``ImportErr``."""
    if not isinstance(m, dict) or m.get("schema_version") != SCHEMA_VERSION:
        _fail(f"schema_version must be {SCHEMA_VERSION!r}")
    for key in ("episode", "fps_num", "fps_den", "sample_rate", "total_frames", "total_samples",
                "audio_master", "inputs", "windows", "speech_turns", "bookends", "exceptions",
                "manifest_sha256"):  # fmt: skip
        if key not in m:
            _fail(f"manifest missing {key!r}")
    _check_finite(m, "manifest")
    if not isinstance(m["windows"], list) or not all(isinstance(w, dict) for w in m["windows"]):
        _fail("windows must be a list of objects")
    if not isinstance(m["speech_turns"], list) or not all(
        isinstance(t, dict) for t in m["speech_turns"]
    ):
        _fail("speech_turns must be a list of objects")
    if not isinstance(m["audio_master"], dict):
        _fail("audio_master must be an object")
    for key in ("fps_num", "fps_den", "sample_rate", "total_frames", "total_samples"):
        if not isinstance(m[key], int) or isinstance(m[key], bool) or m[key] <= 0:
            _fail(f"{key} must be a positive int")
    if m["fps_num"] % m["fps_den"]:
        _fail("fps_num must be divisible by fps_den")
    if manifest_digest(m) != m["manifest_sha256"]:
        _fail("manifest_sha256 mismatch")
    _walk_paths(m)
    wins = m["windows"]
    if not wins or wins[0]["start_frame"] != 0 or wins[-1]["end_frame"] != m["total_frames"]:
        _fail("windows must tile [0, total_frames)")
    ids = set()
    for a, b in zip(wins, wins[1:], strict=False):
        if a["end_frame"] != b["start_frame"]:
            _fail(f"windows not contiguous at {a['window_id']}")
    for w in wins:
        if w["window_id"] in ids:
            _fail(f"duplicate window_id {w['window_id']}")
        ids.add(w["window_id"])
        if w["end_frame"] <= w["start_frame"]:
            _fail(f"{w['window_id']}: empty window")
        if w["route"] == "candidate_stage" and w["end_frame"] - w["start_frame"] < 2:
            _fail(f"{w['window_id']}: candidate_stage window shorter than 2 frames")
        spec = w.get("glass_spec")
        if spec is not None and spec_digest(spec) != spec.get("spec_sha256"):
            _fail(f"{w['window_id']}: glass_spec.spec_sha256 mismatch")
        if w["route"] == "candidate_stage" and w["display"] in ("clip", "feed"):
            _fail(f"{w['window_id']}: candidate_stage cannot display {w['display']!r}")


def _scene_slice(m: dict, scene_id: str) -> tuple[list[dict], list[dict], int, int]:
    wins = [w for w in m["windows"] if w["scene_id"] == scene_id]
    if not wins:
        _fail(f"scene {scene_id!r} has no windows")
    origin = wins[0]["start_frame"]
    nf = wins[-1]["end_frame"] - origin
    if wins[-1]["end_sample"] - wins[0]["start_sample"] != nf * (
        m["sample_rate"] // (m["fps_num"] // m["fps_den"])
    ):
        _fail("scene sample span disagrees with frame span")
    turns = sorted(
        (t for t in m["speech_turns"] if t["scene_id"] == scene_id), key=lambda t: t["turn_index"]
    )
    return wins, turns, origin, nf


def _glass_binding(
    h: str | None, repo_root: Path | None, glass_dir: Path | None, placeholder: bool
) -> tuple[str | None, str | None]:
    if placeholder:
        return None, None
    if glass_dir is None:
        _fail("--glass-dir is required unless --allow-placeholder-glass")
    name = f"glass_{h[:12]}.png" if h else "glass_blank.png"
    path = Path(glass_dir) / name
    if repo_root is None:
        if path.is_absolute():
            _fail("glass dir must be repo-relative when --repo-root is omitted")
        return path.as_posix(), None
    root = Path(repo_root).resolve()
    full = (root / path).resolve() if not path.is_absolute() else path.resolve()
    if not full.is_relative_to(root):
        _fail(f"glass PNG {name} escapes --repo-root")
    if not full.is_file():
        _fail(f"glass PNG missing: {full}")
    return full.relative_to(root).as_posix(), hashlib.sha256(full.read_bytes()).hexdigest()


def _setup_target(
    w: dict,
    cam: str,
    view_screen_set: str | None,
    all_cameras: bool = False,
    listeners: bool = False,
) -> tuple[str, str]:
    """``(set_ref, screen_preset)`` of one window; default reliquary, fails closed otherwise."""
    wid = w.get("window_id")
    set_ref = w.get("set_ref")
    feed_with_glass = cam == "cog_feed" and bool(w.get("glass_spec"))
    host_cam = cam in HOST_CAMERAS and w.get("screen_preset") is None
    if set_ref is None and view_screen_set and listeners and feed_with_glass:
        set_ref = HOST_SCREEN_SET_REF  # chapel-link: guest on the 3D screen, both hosts listening
    elif set_ref is None and view_screen_set and all_cameras and host_cam:
        set_ref = HOST_SCREEN_SET_REF  # hosts stay on stage: reliquary diorama + 3D screen
    elif set_ref is None and view_screen_set and (all_cameras or feed_with_glass):
        set_ref = view_screen_set
    if set_ref is None:
        if w.get("screen_preset") is not None:
            _fail(f"{wid}: screen_preset needs a mechanicus screen set_ref")
        return DEFAULT_SET_REF, ""
    if set_ref in HOST_SET_REFS:
        if w.get("screen_preset") is not None:
            _fail(f"{wid}: screen_preset needs a mechanicus screen set_ref")
        return set_ref, ""
    if set_ref not in msm.SET_REF_VARIANTS:
        _fail(f"{wid}: unknown set_ref {set_ref!r}")
    preset = w.get("screen_preset")
    if preset is None:  # each camera has its own framing: wide/close/gap never need reliquary
        preset = msm.CAMERA_PRESET_FOR_CAM.get(cam, DEFAULT_SCREEN_PRESET)
    if not isinstance(preset, str) or preset not in msm.CAMERA_PRESETS:
        _fail(f"{wid}: unknown screen_preset {preset!r}")
    return set_ref, preset


def _declared_hosts(w: dict) -> list[str]:
    """Host actors (nine/ferrum) a window declares visible, from ``visible_actors``,
    ``binding.visible_actors`` or ``performance.visible_actors`` (any may be absent)."""
    found: set[str] = set()
    for holder in (w, w.get("binding"), w.get("performance")):
        va = holder.get("visible_actors") if isinstance(holder, dict) else None
        if isinstance(va, list):
            found.update(a for a in va if a in STAGE_CAST_IDS)
    return sorted(found)


def _require_declared_hosts_placed(
    cand: list[dict],
    setups: list[Setup],
    key_to_id: dict[tuple[str, str | None, str, str], str],
    view_screen_set: str | None,
    all_cameras: bool,
    listeners: bool,
) -> None:
    """Fail closed when a window lists a host as visible but its Setup has no cast mark for them.

    EP16: a standalone ``mechanicus_screen_v1`` (or ``--view-screen-listeners`` omitted) silently
    produced ``cast_marks={}``; every host was deleted from 34 cog_feed windows and the render
    (9.5 h) was thrown away. The importer must refuse instead.
    """
    by_id = {s.id: s for s in setups}
    for w in cand:
        want = _declared_hosts(w)
        if not want:
            continue
        h = (w.get("glass_spec") or {}).get("spec_sha256")
        set_ref, preset = _setup_target(w, w["camera"], view_screen_set, all_cameras, listeners)
        setup = by_id[key_to_id[(w["camera"], h, set_ref, preset)]]
        missing = [a for a in want if a not in setup.cast_marks]
        if missing:
            _fail(
                f"{w.get('window_id')}: visible_actors {want} but setup {setup.id!r} "
                f"(set_ref {setup.set_ref!r}) has no cast_marks for {missing}; a host-capable set "
                f"({sorted(HOST_SET_REFS)}) is required (cog_feed: pass --view-screen-listeners "
                f"with reliquary_mechanicus_v1)"
            )


def _dominant_actor(turns: list[dict], f0: int, f1: int) -> str:
    """Stage-cast actor with the most overlap; guest turns never own a beat (not in Scene.cast)."""
    best, best_ov = "ferrum", 0
    for t in turns:  # turn_index order: strict '>' keeps the earliest on ties
        ov = min(f1, t["scene_end_frame"]) - max(f0, t["scene_start_frame"])
        if t.get("actor_id") in STAGE_CAST_IDS and ov > best_ov:
            best, best_ov = t["actor_id"], ov
    return best


def build_scene_model(
    manifest: dict,
    scene_id: str,
    *,
    repo_root: Path | None = None,
    glass_dir: Path | None = None,
    allow_placeholder_glass: bool = False,
    view_screen_set: str | None = None,
    view_screen_all_cameras: bool = False,
    view_screen_listeners: bool = False,
) -> Scene:
    """Map one scene of a validated manifest to a ``Scene`` (deterministic ``Setup.id``s).

    ``view_screen_set`` (a mechanicus screen ``set_ref``) routes ``cog_feed`` windows that carry
    a ``glass_spec`` to that procedural set; a per-window ``set_ref`` wins. Default: reliquary.
    ``view_screen_all_cameras`` removes the flat TV bezel everywhere: ``cog_feed`` windows go to
    the standalone set (per-camera preset in ``msm.CAMERA_PRESET_FOR_CAM``), while the host
    cameras (cog_wide/close/gap) go to ``reliquary_mechanicus_v1`` which keeps the calibrated
    cast marks, so Nine and Ferrum are never hidden.
    """
    if view_screen_set is not None and view_screen_set not in msm.SET_REF_VARIANTS:
        _fail(f"unknown view_screen_set {view_screen_set!r}")
    validate_manifest(manifest)
    fps = manifest["fps_num"] // manifest["fps_den"]
    wins, turns, origin, nf = _scene_slice(manifest, scene_id)
    cand = [w for w in wins if w["route"] == "candidate_stage"]
    if not cand:
        _fail(f"scene {scene_id!r} has no candidate_stage windows")
    setups: list[Setup] = []
    key_to_id: dict[tuple[str, str | None, str, str], str] = {}
    for w in cand:
        cam = w["camera"]
        if cam not in reliquary_math.BOXES:
            _fail(f"{w['window_id']}: unknown camera {cam!r}")
        h = (w.get("glass_spec") or {}).get("spec_sha256")
        set_ref, preset = _setup_target(
            w, cam, view_screen_set, view_screen_all_cameras, view_screen_listeners
        )
        key = (cam, h, set_ref, preset)
        if key in key_to_id:
            continue
        sid = f"{cam}_{h[:8]}" if h else f"{cam}_blank"
        if set_ref != DEFAULT_SET_REF:
            sid = f"{sid}_{set_ref}" + (f"_{preset}" if preset else "")
        ref, sha = _glass_binding(h, repo_root, glass_dir, allow_placeholder_glass)
        if set_ref in HOST_SET_REFS:
            cf = reliquary_math.camera_for(cam)
            # Chapel-link (EP16 #49/v6): on the host-capable 3D screen set, cog_feed keeps both
            # live listeners (Nine's left-facing watch view above Ferrum) instead of ``{}``.
            marks = (
                reliquary_math.host_cast_marks_for(cam)
                if set_ref == HOST_SCREEN_SET_REF
                else reliquary_math.cast_marks_for(cam)
            )
            cast = {a: ActorPlacement(**mk) for a, mk in marks.items()}
            shift = tuple(cf["shift"])
        else:
            cf = msm.camera_for(preset)
            cast, shift = {}, (0.0, 0.0)
        setups.append(
            Setup(
                id=sid, set_ref=set_ref, camera_pos=tuple(cf["position"]),
                camera_rotation=tuple(cf["rotation"]), camera_lens_mm=cf["lens_mm"],
                camera_shift=shift,
                framing={"cog_wide": "wide", "cog_feed": "medium"}.get(cam, "closeup"),
                cast_marks=cast, glass_ref=ref, glass_sha256=sha,
            )
        )  # fmt: skip
        key_to_id[key] = sid
    _require_declared_hosts_placed(
        cand, setups, key_to_id, view_screen_set, view_screen_all_cameras, view_screen_listeners
    )
    first = setups[0].id
    beats: list[Beat] = []
    prev_f1: int | None = None
    prev_id: str | None = None
    prev_h: str | None = None
    for idx, w in enumerate(cand):
        f0, f1 = w["start_frame"] - origin, w["end_frame"] - origin
        h = (w.get("glass_spec") or {}).get("spec_sha256")
        tgt = _setup_target(
            w, w["camera"], view_screen_set, view_screen_all_cameras, view_screen_listeners
        )
        sid = key_to_id[(w["camera"], h, *tgt)]
        gap_before = (idx == 0 and f0 > 0) or (idx > 0 and f0 > prev_f1)
        setup_before = first if gap_before or prev_id is None else prev_id
        ctl = w.get("controls") or {}
        beats.append(
            Beat(
                id=f"b{idx + 1:03d}", t_start=f0 / fps, t_end=f1 / fps,
                frame_start=f0, frame_end=f1, setup_id=sid,
                actor_id=_dominant_actor(turns, f0, f1),
                actions=ActorAction(
                    pose="rest", emotion=ctl.get("adept_mood"),
                    look_at="nine" if ctl.get("pause_look_at_skull") else None,
                ),
                transition=BeatTransition(
                    cut_type="hard_cut" if (idx == 0 or sid != setup_before) else "hold",
                    flush_rig_history=True if gap_before else bool(w["reset_rig_history"]),
                    expect_lighting_shift=(idx > 0 and prev_h != h),
                    # Calibrated marks are fixed per camera; wide->close style cuts legitimately
                    # reverse the screen L/R order of the two hosts.
                    allow_axis_cross=sid != setup_before,
                ),
            )
        )  # fmt: skip
        prev_f1, prev_id, prev_h = f1, sid, h
    stems, cues_ref = _scene_stems(manifest, scene_id, turns)
    return Scene(
        meta=Meta(fps=fps, resolution=(1920, 1080), aspect="16:9"),
        cast=[
            CastEntry(id="nine", rig_ref="skull_mk3", setup_id=first, facing="right", mirror=False),
            CastEntry(id="ferrum", rig_ref="adept_v3", setup_id=first, facing="left", mirror=False),
        ],
        setups=setups, beats=beats, audio=Audio(stems=stems, cues_ref=cues_ref),
    )  # fmt: skip


def _scene_stems(m: dict, scene_id: str, turns: list[dict]) -> tuple[list[str], str]:
    stem, _ = _stem_info(m, scene_id, turns)
    return ([stem] if stem else []), "cues.json"


def _stem_info(m: dict, scene_id: str, turns: list[dict]) -> tuple[str, str]:
    host = [t for t in turns if t.get("actor_id")]
    if host:
        stems = {(t["stem_rel_path"], t["stem_sha256"]) for t in host}
        if len(stems) != 1:
            _fail(f"scene {scene_id!r}: host turns do not share one scene stem")
        return next(iter(stems))
    for rel, sha in sorted(m["inputs"].items()):
        if rel.endswith(f"/{scene_id}.wav"):
            return rel, sha
    return "", ""


def _clamp_t(t: float, dur: float) -> float:
    if t < -TOL or t > dur + TOL:
        _fail(f"shifted timestamp {t:.6f}s outside [0, {dur:.6f}]")
    return min(max(t, 0.0), dur)


def build_cues(m: dict, scene_id: str, scene: Scene, src: dict | None = None) -> dict[str, Any]:
    fps = scene.meta.fps
    _, turns, _, nf = _scene_slice(m, scene_id)
    dur = nf / fps
    host = [t for t in turns if t.get("actor_id")]
    for t in turns:
        if not (0.0 <= t["scene_start_s"] <= t["scene_end_s"] <= dur + TOL):
            _fail(f"turn {t['turn_id']}: outside scene duration")
    stem, stem_sha = _stem_info(m, scene_id, turns)
    base = stem[:-4] if stem.endswith(".wav") else stem
    cast_map = dict(DEFAULT_CAST_MAP)
    for t in host:
        cast_map[t["speaker"]] = t["actor_id"]
    n = math.ceil(dur * DEFAULT_RATE)
    env: dict[str, Any] = {"rate": DEFAULT_RATE, **{a: [0.0] * n for a in set(cast_map.values())}}
    cues: dict[str, Any] = {
        "version": 1, "fps": fps, "lead_s": 0.0, "duration": dur,
        "source": {"wav": stem, "wav_sha256": stem_sha, "timings": f"{base}.timings.json",
                   "words": f"{base}.words.json"},
        "cast_map": cast_map, "turns": [], "words": [], "visemes": [], "envelope": env,
    }  # fmt: skip
    if src is None:
        for i, t in enumerate(host):
            s, e = t["scene_start_s"], t["scene_end_s"]
            cues["turns"].append(
                {"i": i, "speaker": t["speaker"], "actor": t["actor_id"], "start_s": s,
                 "end_s": e, "speech_start_s": s, "speech_end_s": e, "text": ""}
            )  # fmt: skip
            lo, hi = max(0, int(s * DEFAULT_RATE)), min(n, math.ceil(e * DEFAULT_RATE))
            for k in range(lo, hi):
                env[t["actor_id"]][k] = 0.6
        return cues
    _rebase_cues(cues, src, host, dur, stem_sha)
    return cues


def _rebase_cues(cues: dict, src: dict, host: list[dict], dur: float, stem_sha: str) -> None:
    if validate_cues(src):
        _fail(f"--cues-source invalid: {validate_cues(src)[:3]}")
    if src["fps"] != cues["fps"]:
        _fail("--cues-source fps mismatch")
    if src["source"]["wav_sha256"] != stem_sha:
        _fail("--cues-source wav_sha256 != scene stem sha256")
    sturns = sorted(src["turns"], key=lambda t: t["i"])
    if len(sturns) != len(host):
        _fail(f"--cues-source has {len(sturns)} turns, manifest has {len(host)} host turns")
    n = len(cues["envelope"][next(a for a in cues["envelope"] if a != "rate")])
    cues["cast_map"] = dict(src["cast_map"])
    cues["source"] = dict(src["source"])
    senv = src["envelope"]
    for a in set(cues["cast_map"].values()):
        cues["envelope"].setdefault(a, [0.0] * n)
    for st, ht in zip(sturns, host, strict=True):
        if st["actor"] != ht["actor_id"] or st["speaker"] != ht["speaker"]:
            _fail(f"--cues-source turn {st['i']} speaker/actor disagrees with manifest")
        d = ht["scene_start_s"] - ht["raw_start_s"]
        lo_r, hi_r = ht["raw_start_s"] - TOL, ht["raw_end_s"] + TOL
        turn = dict(st)
        for k in ("start_s", "end_s", "speech_start_s", "speech_end_s"):
            turn[k] = _clamp_t(st[k] + d, dur)
        cues["turns"].append(turn)
        for w in src["words"]:
            if w["turn"] == st["i"]:
                cues["words"].append(
                    {**w, "t0": _clamp_t(w["t0"] + d, dur), "t1": _clamp_t(w["t1"] + d, dur)}
                )
        for v in src["visemes"]:
            if v["actor"] == st["actor"] and lo_r <= (v["t0"] + v["t1"]) / 2 <= hi_r:
                cues["visemes"].append(
                    {**v, "t0": _clamp_t(v["t0"] + d, dur), "t1": _clamp_t(v["t1"] + d, dur)}
                )
        chunk = senv.get(st["actor"], [])[
            round(ht["raw_start_s"] * DEFAULT_RATE) : round(ht["raw_end_s"] * DEFAULT_RATE)
        ]
        at = round(ht["scene_start_s"] * DEFAULT_RATE)
        out = cues["envelope"][st["actor"]]
        for j, val in enumerate(chunk):
            if 0 <= at + j < n:
                out[at + j] = float(val)


def import_scene(
    manifest: dict,
    scene_id: str,
    *,
    cues_source: dict | None = None,
    repo_root: Path | None = None,
    glass_dir: Path | None = None,
    allow_placeholder_glass: bool = False,
    view_screen_set: str | None = None,
    view_screen_all_cameras: bool = False,
    view_screen_listeners: bool = False,
) -> SceneArtifacts:
    scene = build_scene_model(
        manifest, scene_id, repo_root=repo_root, glass_dir=glass_dir,
        allow_placeholder_glass=allow_placeholder_glass, view_screen_set=view_screen_set,
        view_screen_all_cameras=view_screen_all_cameras,
        view_screen_listeners=view_screen_listeners,
    )  # fmt: skip
    cues = build_cues(manifest, scene_id, scene, cues_source)
    errs = validate_cues(cues)
    if errs:
        _fail(f"cues.json invalid: {errs[:3]}")
    perf = build_performance(cues, scene_emotions_from_scene(scene_dict(scene)))
    return SceneArtifacts(scene=scene, cues=cues, performance=perf)


def scene_dict(scene: Scene) -> dict:
    return scene.model_dump(mode="json", exclude_none=True)


def _dump_json(obj: dict) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Import one scene of a long-manifest/v1")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--scene-id", required=True)
    ap.add_argument("--out-scene", type=Path, required=True)
    ap.add_argument("--out-cues", type=Path, required=True)
    ap.add_argument("--out-perf", type=Path)
    ap.add_argument("--cues-source", type=Path)
    ap.add_argument("--repo-root", type=Path)
    ap.add_argument("--glass-dir", type=Path)
    ap.add_argument("--allow-placeholder-glass", action="store_true")
    ap.add_argument(
        "--view-screen-set", default=None, metavar="SET_REF",
        help="route cog_feed windows with a glass_spec to a procedural mechanicus screen set",
    )  # fmt: skip
    ap.add_argument(
        "--view-screen-all-cameras", action="store_true",
        help="with --view-screen-set: route every window (wide/close/gap too), no flat TV bezel",
    )  # fmt: skip
    ap.add_argument(
        "--view-screen-listeners", action="store_true",
        help="with --view-screen-set: cog_feed guest windows go to the host-capable 3D screen "
        "set with both listeners (Ferrum + Nine above him) instead of a hostless screen",
    )  # fmt: skip
    a = ap.parse_args(argv)
    try:
        manifest = json.loads(a.manifest.read_text(encoding="utf-8"))
        src = json.loads(a.cues_source.read_text(encoding="utf-8")) if a.cues_source else None
        art = import_scene(
            manifest, a.scene_id, cues_source=src, repo_root=a.repo_root, glass_dir=a.glass_dir,
            allow_placeholder_glass=a.allow_placeholder_glass,
            view_screen_set=a.view_screen_set,
            view_screen_all_cameras=a.view_screen_all_cameras,
            view_screen_listeners=a.view_screen_listeners,
        )  # fmt: skip
        out_perf = a.out_perf or a.out_cues.parent / "performance.json"
        for p in (a.out_scene, a.out_cues, out_perf):
            p.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(a.out_cues, _dump_json(art.cues))
        atomic_write_text(out_perf, _dump_json(art.performance))
        atomic_write_text(
            a.out_scene, yaml.safe_dump(scene_dict(art.scene), sort_keys=False, width=100)
        )
        from slate_stage.validate import load_scene, validate_semantics

        scene, errors = load_scene(a.out_scene)
        errors = errors or (validate_semantics(scene, a.out_scene) if scene else ["load failed"])
        if errors:
            _fail(f"scene.yaml fails validation: {errors[:3]}")
    except ImportErr as e:
        print(f"import_long_manifest: {e}", file=sys.stderr)
        return 2
    except (
        OSError, KeyError, IndexError, TypeError, ValueError, AttributeError, json.JSONDecodeError
    ) as e:  # fmt: skip
        print(f"import_long_manifest: {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

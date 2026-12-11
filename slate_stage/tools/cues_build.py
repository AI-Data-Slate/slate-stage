"""Build cues.json v1 for a youtube-pilot scene, dispatching Rhubarb to skavenblight.

Usage:
    uv run python -m slate_stage.tools.cues_build \
        --ep ep09 --scene scene_02 --out scenes/ep09_s02/cues.json
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import wave
from pathlib import Path

from slate_stage.cues import (
    absolute_turns,
    build_cues,
    load_timings,
    load_words,
    measure_lead,
    merge_rhubarb,
    validate_cues,
)
from slate_stage.cues.builder import sha256_file

DEFAULT_PILOT = Path("~/lab/youtube-pilot")
DEFAULT_MEDIA_RUN = Path("~/lab/bin/media-run")
DEFAULT_RHUBARB_HOST = "skavenblight"
OUTSIDE_AUDIBLE_THRESHOLD = 0.05
LEAD_WARN_TOLERANCE_S = 0.02


def stage_inputs(
    pilot_dir: Path,
    ep: str,
    scene: str,
    work_dir: Path,
) -> dict[str, Path | None]:
    """Copy read-only youtube-pilot inputs into work_dir and verify wav_sha256."""
    audio_dir = pilot_dir / "audio" / ep
    renders_dir = pilot_dir / "renders" / ep

    src_wav = audio_dir / f"{scene}.wav"
    src_timings = audio_dir / f"{scene}.timings.json"
    src_words = audio_dir / f"{scene}.words.json"
    for req in (src_wav, src_timings, src_words):
        if not req.is_file():
            raise FileNotFoundError(f"Missing required input: {req}")

    work_dir.mkdir(parents=True, exist_ok=True)
    staged_wav = work_dir / f"{scene}.wav"
    staged_timings = work_dir / f"{scene}.timings.json"
    staged_words = work_dir / f"{scene}.words.json"

    shutil.copy2(src_wav, staged_wav)
    shutil.copy2(src_timings, staged_timings)
    shutil.copy2(src_words, staged_words)

    words_data = load_words(staged_words)
    expected_sha = words_data.get("wav_sha256")
    actual_sha = sha256_file(staged_wav)
    if not expected_sha or expected_sha != actual_sha:
        raise ValueError(
            f"wav_sha256 mismatch for {src_wav.name}: "
            f"words.json has {expected_sha!r}, actual WAV is {actual_sha!r}. "
            "Re-transcription is out of scope; refresh words.json first."
        )

    staged_mix: Path | None = None
    src_mix = renders_dir / f"{scene}_mix.wav"
    if src_mix.is_file():
        staged_mix = work_dir / f"{scene}_mix.wav"
        shutil.copy2(src_mix, staged_mix)

    staged_timeline: Path | None = None
    src_timeline = renders_dir / f"{scene}_timeline.json"
    if src_timeline.is_file():
        staged_timeline = work_dir / f"{scene}_timeline.json"
        shutil.copy2(src_timeline, staged_timeline)

    return {
        "wav": staged_wav,
        "timings": staged_timings,
        "words": staged_words,
        "mix_wav": staged_mix,
        "timeline": staged_timeline,
    }


def slice_turns(wav_path: Path, turns: list[dict], work_dir: Path) -> list[str]:
    """Slice each turn's audible span [speech_start_s, speech_end_s] to turn_NN.wav + .txt."""
    work_dir.mkdir(parents=True, exist_ok=True)
    stems: list[str] = []
    with wave.open(str(wav_path), "rb") as src:
        nch = src.getnchannels()
        sampwidth = src.getsampwidth()
        framerate = src.getframerate()
        nframes = src.getnframes()

        for turn in turns:
            stem = f"turn_{turn['i']:02d}"
            start_frame = max(0, int(round(turn["speech_start_s"] * framerate)))
            end_frame = min(nframes, int(round(turn["speech_end_s"] * framerate)))
            if end_frame <= start_frame:
                raise ValueError(
                    f"Turn {turn['i']} has empty audible slice "
                    f"[{turn['speech_start_s']}, {turn['speech_end_s']}] "
                    f"(frames {start_frame}..{end_frame})"
                )
            src.setpos(start_frame)
            frames = src.readframes(end_frame - start_frame)

            out_wav = work_dir / f"{stem}.wav"
            with wave.open(str(out_wav), "wb") as dst:
                dst.setnchannels(nch)
                dst.setsampwidth(sampwidth)
                dst.setframerate(framerate)
                dst.writeframes(frames)

            out_txt = work_dir / f"{stem}.txt"
            out_txt.write_text(turn["text"].strip() + "\n", encoding="utf-8")
            stems.append(stem)

    return stems


def build_rhubarb_cmd(
    media_run: Path | str,
    host: str,
    repo_root: Path | str,
    work_rel: Path | str,
    *,
    recognizer: str = "pocketSphinx",
    turn_stems: list[str] | None = None,
) -> list[str]:
    """Build the media-run argv to execute tools/rhubarb_turns.sh on the Rhubarb host."""
    work_rel_str = Path(work_rel).as_posix()
    remote_argv = ["sh", "tools/rhubarb_turns.sh", work_rel_str]
    if recognizer != "pocketSphinx" or turn_stems:
        remote_argv.append(recognizer)
        if turn_stems:
            remote_argv.extend(turn_stems)

    return [
        str(media_run),
        "run",
        "--target",
        host,
        "--dir",
        str(repo_root),
        "--sync",
        "tools/rhubarb_turns.sh",
        "--sync",
        work_rel_str,
        "--pull",
        f"{work_rel_str}/rhubarb",
        "--force-pull",
        "--",
        *remote_argv,
    ]


def outside_audible_ratio(
    visemes: list[dict],
    speech_start_s: float,
    speech_end_s: float,
    tol_s: float = 1e-3,
) -> float:
    """Fraction of non-X visemes falling outside [speech_start_s, speech_end_s]."""
    non_x = [v for v in visemes if v["shape"] != "X"]
    if not non_x:
        return 0.0
    outside = sum(
        1
        for v in non_x
        if v["t0"] < speech_start_s - tol_s or v["t1"] > speech_end_s + tol_s
    )
    return outside / len(non_x)


def _load_rhubarb_turn(rhubarb_dir: Path, turn_i: int) -> dict | None:
    path = rhubarb_dir / f"turn_{turn_i:02d}.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _check_timeline_lead(lead_s: float, timeline_path: Path) -> str | None:
    """Return a warning message if measured lead_s differs from timeline segs[0].t0 by > 0.02s."""
    timeline = json.loads(timeline_path.read_text(encoding="utf-8"))
    segs = timeline.get("segs")
    if not isinstance(segs, list) or not segs or "t0" not in segs[0]:
        return None
    seg0_t0 = float(segs[0]["t0"])
    if abs(lead_s - seg0_t0) <= LEAD_WARN_TOLERANCE_S:
        return None
    said = timeline.get("said")
    said_note = ""
    if isinstance(said, list) and said and len(said[0]) >= 2:
        said_note = f" (timeline said[0].t0={float(said[0][1]):.4f}s)"
    return (
        f"WARNING: measured lead_s={lead_s:.4f}s differs from timeline segs[0].t0="
        f"{seg0_t0:.4f}s by {abs(lead_s - seg0_t0):.4f}s (> {LEAD_WARN_TOLERANCE_S}s){said_note}"
    )


def run_build(
    *,
    ep: str,
    scene: str,
    out_path: Path,
    pilot_dir: Path,
    rhubarb_host: str = DEFAULT_RHUBARB_HOST,
    skip_rhubarb: bool = False,
    fps: int = 24,
    media_run: Path = DEFAULT_MEDIA_RUN,
    repo_root: Path | None = None,
    runner=subprocess.run,
) -> dict:
    """Stage inputs, slice turns, run Rhubarb on host, merge cues.json, and validate."""
    root = (repo_root or Path.cwd()).resolve()
    work_rel = Path("work") / f"{ep}_{scene}"
    work_dir = root / work_rel

    staged = stage_inputs(pilot_dir.expanduser().resolve(), ep, scene, work_dir)
    assert staged["wav"] is not None
    assert staged["timings"] is not None
    assert staged["words"] is not None

    timings = load_timings(staged["timings"])
    turns = absolute_turns(timings)
    slice_turns(staged["wav"], turns, work_dir)

    rhubarb_dir = work_dir / "rhubarb"
    recognizers: dict[int, str] = {}

    if not skip_rhubarb:
        cmd = build_rhubarb_cmd(
            media_run.expanduser(),
            rhubarb_host,
            root,
            work_rel,
            recognizer="pocketSphinx",
        )
        runner(cmd, check=True)

    rhubarb_by_turn: dict[int, dict] = {}
    fallback_stems: list[str] = []
    for turn in turns:
        data = _load_rhubarb_turn(rhubarb_dir, turn["i"])
        if data is None:
            if not skip_rhubarb:
                missing = rhubarb_dir / f"turn_{turn['i']:02d}.json"
                raise FileNotFoundError(f"Missing Rhubarb output after remote run: {missing}")
            continue
        visemes = merge_rhubarb(turn, data, turn["speech_start_s"])
        ratio = outside_audible_ratio(visemes, turn["speech_start_s"], turn["speech_end_s"])
        if ratio > OUTSIDE_AUDIBLE_THRESHOLD and not skip_rhubarb:
            fallback_stems.append(f"turn_{turn['i']:02d}")
            recognizers[turn["i"]] = "phonetic"
        else:
            recognizers[turn["i"]] = "pocketSphinx"
        rhubarb_by_turn[turn["i"]] = data

    if fallback_stems and not skip_rhubarb:
        cmd_fb = build_rhubarb_cmd(
            media_run.expanduser(),
            rhubarb_host,
            root,
            work_rel,
            recognizer="phonetic",
            turn_stems=fallback_stems,
        )
        runner(cmd_fb, check=True)
        for stem in fallback_stems:
            turn_i = int(stem.split("_")[1])
            data = _load_rhubarb_turn(rhubarb_dir, turn_i)
            if data is None:
                raise FileNotFoundError(
                    f"Missing phonetic fallback Rhubarb output: {rhubarb_dir}/{stem}.json"
                )
            rhubarb_by_turn[turn_i] = data

    lead_s = 0.0
    if staged["mix_wav"] is not None:
        lead_s = measure_lead(staged["wav"], staged["mix_wav"])
        if staged["timeline"] is not None:
            warning = _check_timeline_lead(lead_s, staged["timeline"])
            if warning:
                print(warning, file=sys.stderr)

    cues = build_cues(
        timings_path=staged["timings"],
        words_path=staged["words"],
        wav_path=staged["wav"],
        rhubarb_by_turn=rhubarb_by_turn,
        lead_s=lead_s,
        fps=fps,
        source_timings=f"audio/{ep}/{scene}.timings.json",
        source_words=f"audio/{ep}/{scene}.words.json",
    )
    for turn in cues["turns"]:
        if turn["i"] in recognizers:
            turn["recognizer"] = recognizers[turn["i"]]

    errors = validate_cues(cues)
    if errors:
        raise ValueError("Generated cues.json failed validation:\n  - " + "\n  - ".join(errors))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(cues, indent=2) + "\n", encoding="utf-8")

    # Summary report
    vis_counts: dict[int, int] = {t["i"]: 0 for t in cues["turns"]}
    for turn in cues["turns"]:
        data = rhubarb_by_turn.get(turn["i"])
        if data:
            vis_counts[turn["i"]] = len(data.get("mouthCues", []))

    print(
        f"Wrote {out_path} ({len(cues['turns'])} turns, {len(cues['words'])} words, "
        f"{len(cues['visemes'])} visemes, duration={cues['duration']:.3f}s, lead_s={lead_s:.4f}s)"
    )
    for turn in cues["turns"]:
        rec = turn.get("recognizer", "skipped")
        print(
            f"  turn_{turn['i']:02d} ({turn['speaker']}/{turn['actor']}): "
            f"{vis_counts[turn['i']]} visemes, recognizer={rec}, "
            f"span=[{turn['speech_start_s']:.3f}, {turn['speech_end_s']:.3f}]"
        )
    return cues


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build cues.json v1 for a youtube-pilot scene using Rhubarb on skavenblight."
    )
    parser.add_argument("--ep", required=True, help="Episode id (e.g. ep09)")
    parser.add_argument("--scene", required=True, help="Scene id (e.g. scene_02)")
    parser.add_argument("--out", required=True, type=Path, help="Output cues.json path")
    parser.add_argument(
        "--pilot",
        type=Path,
        default=DEFAULT_PILOT,
        help=f"Read-only youtube-pilot checkout (default: {DEFAULT_PILOT})",
    )
    parser.add_argument(
        "--rhubarb-host",
        default=DEFAULT_RHUBARB_HOST,
        help=f"media-run target host for Rhubarb (default: {DEFAULT_RHUBARB_HOST})",
    )
    parser.add_argument(
        "--skip-rhubarb",
        action="store_true",
        help="Skip remote Rhubarb dispatch (reuse existing work/.../rhubarb/*.json if present)",
    )
    parser.add_argument("--fps", type=int, default=24, help="Video fps (default: 24)")
    parser.add_argument(
        "--media-run",
        type=Path,
        default=DEFAULT_MEDIA_RUN,
        help=f"Path to media-run launcher (default: {DEFAULT_MEDIA_RUN})",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Repository root for media-run --dir (default: cwd)",
    )
    args = parser.parse_args(argv)

    run_build(
        ep=args.ep,
        scene=args.scene,
        out_path=args.out,
        pilot_dir=args.pilot,
        rhubarb_host=args.rhubarb_host,
        skip_rhubarb=args.skip_rhubarb,
        fps=args.fps,
        media_run=args.media_run,
        repo_root=args.repo_root,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

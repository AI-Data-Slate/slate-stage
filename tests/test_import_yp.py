"""slate_stage.tools.import_yp: slicing, projection and scene contract on synthetic data."""

from __future__ import annotations

import struct
import wave
from pathlib import Path

import pytest

from slate_stage.cues import validate_cues
from slate_stage.rigs.manifest import load_manifest
from slate_stage.rigs.paths import manifest_path
from slate_stage.schema import Scene
from slate_stage.sets import reliquary_math as rm
from slate_stage.tools import import_yp as iy

FULL_LEAD = 0.85


def _full_cues() -> dict:
    turns = []
    for i in range(9):
        s = 10.0 + 8.0 * i
        turns.append(
            {
                "i": i,
                "speaker": "DRONE" if i % 2 == 0 else "ADEPT",
                "actor": "nine" if i % 2 == 0 else "ferrum",
                "start_s": s,
                "end_s": s + 6.0,
                "speech_start_s": s + 0.1,
                "speech_end_s": s + 5.9,
                "text": f"t{i}",
                "recognizer": "pocketSphinx",
            }
        )
    words = [
        {"t0": t["start_s"] + 0.2, "t1": t["start_s"] + 0.5, "w": "x", "turn": t["i"]}
        for t in turns
    ]
    visemes = [
        {"actor": t["actor"], "t0": t["start_s"] + 0.2, "t1": t["start_s"] + 0.4, "shape": "C"}
        for t in turns
    ]
    visemes.append({"actor": "nine", "t0": 0.0, "t1": 0.02, "shape": "X"})  # before turn 1
    return {
        "version": 1,
        "fps": iy.FPS,
        "lead_s": FULL_LEAD,
        "duration": 90.0,
        "source": {"wav": "scene_02.wav", "wav_sha256": "0" * 64, "timings": "a", "words": "b"},
        "cast_map": {"DRONE": "nine", "ADEPT": "ferrum"},
        "turns": turns,
        "words": words,
        "visemes": visemes,
        "envelope": {
            "rate": 100,
            "nine": [float(i % 7) for i in range(9500)],
            "ferrum": [1.0] * 9500,
        },
    }


def test_frame_edges_match_1152_frame_boundaries():
    edges = iy.frame_edges()
    assert edges == [0.0, 1.333333, 12.1, 23.1, 25.166666, 38.4]
    assert iy.DUR == 38.4


def test_frame_edges_never_exceed_their_frame_time():
    """Rounding up would leave frame f's t=f/fps inside the previous beat."""
    edges = iy.frame_edges()
    for f, e in zip(iy.BEAT_FRAMES, edges, strict=True):
        assert e <= f / iy.FPS
        assert e > (f - 1) / iy.FPS or f == 0


def test_active_setup_flips_exactly_at_each_cut_frame():
    from slate_stage.camera_program import active_setup

    model = Scene.model_validate(iy.build_scene(_setups()))
    cuts = iy.BEAT_FRAMES
    for n, beat in enumerate(model.beats):
        sid = beat.setup_id
        assert active_setup(model, cuts[n] / iy.FPS).id == sid
        assert active_setup(model, (cuts[n + 1] - 1) / iy.FPS).id == sid


def test_custom_output_dirs_derive_cues_and_glass_refs():
    setups = iy.build_setups(SETUPS, RIGS, _manifests(), glass_dir=Path("cache/alt_glass"))
    refs = [s["glass_ref"] for s in setups if s["glass_ref"]]
    assert refs == ["cache/alt_glass/shot2_amber.png", "cache/alt_glass/shot5_green.png"]
    scene = iy.build_scene(setups, cues_ref="alt/cues.json")
    assert scene["audio"]["cues_ref"] == "alt/cues.json"
    assert iy.cues_ref_for(Path("scenes/alt.yaml"), Path("scenes/alt/cues.json")) == "alt/cues.json"


def test_perf_out_must_sit_beside_cues_out(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    rc = iy.main(["--cues-out", "a/cues.json", "--perf-out", "b/performance.json"])
    assert rc == 2
    assert "performance.json" in capsys.readouterr().err


def test_slice_cues_renumbers_rebases_and_validates():
    full = _full_cues()
    c = iy.slice_cues(full)
    assert [t["i"] for t in c["turns"]] == [0, 1, 2, 3, 4]
    assert c["lead_s"] == 0.0 and c["version"] == 1 and c["fps"] == 30
    assert c["duration"] == 38.4
    delta = FULL_LEAD - iy.T0
    assert c["turns"][0]["start_s"] == pytest.approx(max(0.0, 18.0 + delta), abs=1e-5)
    assert {w["turn"] for w in c["words"]} <= {0, 1, 2, 3, 4}
    # visemes before turn 1 (the t=0 X) are dropped; none past duration
    assert all(0.0 <= v["t0"] <= iy.DUR for v in c["visemes"])
    assert len(c["visemes"]) == 5
    assert c["cast_map"] == full["cast_map"]
    assert c["envelope"]["rate"] == 100
    assert len(c["envelope"]["nine"]) == round(iy.DUR * 100)
    assert c["envelope"]["nine"][0] == full["envelope"]["nine"][round((iy.T0 - FULL_LEAD) * 100)]
    assert validate_cues(c) == []


def test_trim_wav_length_and_rate(tmp_path):
    sr = 8000
    src = tmp_path / "in.wav"
    with wave.open(str(src), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(struct.pack("<h", 3) * (sr * 60))
    dst = tmp_path / "out" / "m.wav"
    n = iy.trim_wav(src, dst)
    assert n == round(iy.DUR * sr)
    with wave.open(str(dst)) as w:
        assert w.getnframes() == n and w.getframerate() == sr


def test_skip_rhubarb_missing_turn_files_exits_2(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert iy.main(["--pilot", str(tmp_path), "--skip-rhubarb"]) == 2
    assert "turn_01.json" in capsys.readouterr().err


def _manifests():
    return {r: load_manifest(manifest_path(r)) for r in ("skull_mk3", "adept_v3")}


SETUPS = {
    "cog_sermon": {
        "adept": {"rig": "assets/adept_v3/rig.json", "h": 2900, "hood": [1150, 560]},
        "skull": {"h": 380, "at": [1392, 272], "layer": "behind", "mk3": {"at": [1571, 262]}},
    },
    "cog_intercept": {
        "adept": {"rig": "assets/adept_v3/rig_nostaff.json", "h": 960, "hood": [1786, 716]},
        "skull": {"view": "side", "mk2": "L045", "at": [1480, 664], "h": 232},
    },
    "cog_skull_cam": {
        "adept": {"rig": "assets/adept_v3/rig.json", "h": 2000, "hood": [1590, 430]},
        "skull": {"view": "front", "h": 760, "at": [740, 500], "mk2": "000"},
    },
}
RIGS = {
    "staff": {"regions": {"head": {"c": [62.42, 23.64]}}},
    "nostaff": {"regions": {"head": {"c": [56.15, 10.66]}}},
    "nine_bone": [8.01, 49.92],
}


def _setups():
    return iy.build_setups(SETUPS, RIGS, _manifests())


def test_projected_actor_height_matches_aired_per_setup():
    """Every shot keeps the aired Nine/Ferrum size ratio (the 1.92x owner regression),
    except the ``HAND_FRAMED`` marks, which are the calibrated table's."""
    m = _manifests()
    fit = iy.SKULL_BONE_TARGET / (RIGS["nine_bone"][1] - RIGS["nine_bone"][0])
    for s in _setups():
        src = SETUPS[iy.SETUP_SOURCE[s["id"]]]
        cam = iy.CAMERA_FOR_SETUP[s["id"]]
        fy, ny = iy.depth_for(s["id"], src)
        marks = s["cast_marks"]
        nine_px = (
            marks["nine"]["scale"] * m["skull_mk3"].height_m / rm.frame_h_m_at(cam, ny) * rm.FRAME_H
        )
        fer_px = (
            marks["ferrum"]["scale"]
            * m["adept_v3"].height_m
            / rm.frame_h_m_at(cam, fy)
            * rm.FRAME_H
        )
        hand = iy.HAND_FRAMED.get(cam, ())
        for actor in hand:
            assert marks[actor] == rm.cast_marks_for(cam)[actor]
        if "ferrum" not in hand:
            assert fer_px == pytest.approx(src["adept"]["h"], rel=1e-3)
        if "nine" in hand:
            continue
        assert nine_px == pytest.approx(iy.resolve_skull(src)["h"] * fit, rel=1e-3)
        if "ferrum" in hand:
            continue
        aired = iy.resolve_skull(src)["h"] * fit / src["adept"]["h"]
        assert nine_px / fer_px == pytest.approx(aired, rel=1e-3)


def test_depth_planes_never_coplanar():
    for s in _setups():
        marks = s["cast_marks"]
        assert marks["nine"]["position"][1] != marks["ferrum"]["position"][1]
        assert all(m["scale"] > 0 for m in marks.values())
        assert marks["nine"]["rig_variant"] == "r045"
    by_id = {s["id"]: s for s in _setups()}
    assert by_id["cog_intercept_amber"]["cast_marks"]["nine"]["position"][1] == -0.02
    assert by_id["cog_skull_cam"]["cast_marks"]["ferrum"]["position"][1] == 0.08
    assert by_id["cog_sermon"]["cast_marks"]["nine"]["position"][1] == 0.08
    assert by_id["cog_intercept_amber"]["cast_marks"]["ferrum"]["rig_variant"] == "nostaff"
    assert by_id["cog_sermon"]["cast_marks"]["ferrum"]["rig_variant"] == "staff"


def test_scene_contract_validates_with_schema():
    scene = iy.build_scene(_setups())
    model = Scene.model_validate(scene)
    assert model.meta.fps == 30
    assert [b.id for b in model.beats] == [f"shot_0{i}" for i in range(1, 6)]
    assert model.beats[0].t_start == 0.0 and model.beats[-1].t_end == 38.4
    assert all(a.t_end == b.t_start for a, b in zip(model.beats, model.beats[1:], strict=False))
    assert [s.glass_ref for s in model.setups] == [
        None,
        "cache/slice_glass/shot2_amber.png",
        None,
        "cache/slice_glass/shot5_green.png",
    ]
    assert scene["audio"]["cues_ref"] == "ep09_s02_excerpt/cues.json"


def test_glass_specs_merge_over_intercept_base():
    base = {"box": [102, 90, 1334, 1024], "header": "PICT-DISPLAY"}
    shots = [
        {"turns": [2, 2], "over": {"glass": {"status": "AS SUPPLIED", "status_tone": "amber"}}},
        {"turns": [5, 5], "over": {"glass": {"status": "SOURCED", "status_tone": "green"}}},
    ]
    specs = iy.glass_specs(shots, {"cog_intercept": {"glass": base}})
    assert specs["shot2_amber"]["status"] == "AS SUPPLIED"
    assert specs["shot5_green"]["status_tone"] == "green"
    assert specs["shot2_amber"]["header"] == "PICT-DISPLAY"
    assert specs["shot2_amber"]["box"] == [0, 0, 1232, 934]
    assert base["box"] == [102, 90, 1334, 1024]


def _jaw_cues(env: list[float], visemes: list[tuple[float, str]]) -> dict:
    return {
        "fps": 30,
        "lead_s": 0.0,
        "turns": [
            {
                "i": 0,
                "actor": "nine",
                "start_s": 0.0,
                "end_s": 2.0,
                "speech_start_s": 0.0,
                "speech_end_s": 2.0,
            }
        ],
        "visemes": [{"actor": "nine", "t0": t, "t1": t + 0.1, "shape": s} for t, s in visemes],
        "envelope": {"rate": 100, "nine": env},
    }


def _sample(jaw: list[list], frame: int) -> float:
    value = 0.0
    for f, v in jaw:
        if f <= frame:
            value = v
    return value


def _loud_env(quiet: tuple[float, float] | None) -> list[float]:
    env = [1.0] * 200
    if quiet:
        for i in range(int(quiet[0] * 100), int(quiet[1] * 100)):
            env[i] = 0.0
    return env


def test_close_jaw_on_rests_closes_held_open_key_through_silence():
    cues = _jaw_cues(_loud_env((0.5, 1.0)), [(0.2, "C"), (1.0, "C")])
    jaw = [[0, 0.0], [6, 0.5], [30, 0.5], [60, 0.0]]
    out = iy.close_jaw_on_rests(jaw, cues)
    assert _sample(out, 14) == 0.5  # speech before the rest keeps its key
    assert _sample(out, 18) == 0.0  # rest (0.5-1.0 s) closes within the ease
    assert _sample(out, 28) == 0.0
    assert _sample(out, 29) == 0.25  # lead-in frame before the 0.5 onset
    assert _sample(out, 30) == 0.5  # onset at 1.0 s untouched
    assert out[0] == [0, 0.0]


def test_close_jaw_on_rests_keeps_onset_frames():
    cues = _jaw_cues(_loud_env((0.5, 1.5)), [(0.2, "C"), (1.0, "D")])
    jaw = [[0, 0.0], [6, 0.5], [29, 0.7], [30, 1.0], [60, 0.0]]
    out = iy.close_jaw_on_rests(jaw, cues)
    assert _sample(out, 30) == 1.0
    assert _sample(out, 29) == 0.7  # ease-in ramp key untouched
    assert _sample(out, 20) == 0.0


def test_close_jaw_on_rests_ignores_short_dips_and_loud_speech():
    cues = _jaw_cues(_loud_env((0.5, 0.56)), [(0.2, "C")])
    jaw = [[0, 0.0], [6, 0.5], [60, 0.0]]
    assert iy.close_jaw_on_rests(jaw, cues) == jaw


def test_close_jaw_on_rests_eases_not_steps():
    cues = _jaw_cues(_loud_env((0.5, 1.0)), [(0.2, "C")])
    jaw = [[0, 0.0], [6, 0.5], [60, 0.0]]
    out = iy.close_jaw_on_rests(jaw, cues)
    assert _sample(out, 15) == 0.25  # half-open for one frame, then shut
    assert _sample(out, 16) == 0.0


def test_close_jaw_on_rests_ramps_into_large_onset_after_rest():
    cues = _jaw_cues(_loud_env((0.5, 1.0)), [(0.2, "C"), (1.0, "D")])
    jaw = [[0, 0.0], [6, 0.5], [30, 0.9], [60, 0.0]]
    out = iy.close_jaw_on_rests(jaw, cues)
    assert _sample(out, 30) == 0.9  # onset frame untouched
    assert _sample(out, 29) == 0.45  # one half-open lead-in frame
    assert _sample(out, 28) == 0.0


def test_close_jaw_on_rests_drops_redundant_closing_ramp_before_silent_onset():
    # The jaw is already shut by the rest; a 0 -> 0.125 -> 0 pop before the
    # silent X onset at 1.0 s would re-open it for one frame.
    cues = _jaw_cues(_loud_env((0.5, 1.5)), [(0.2, "C"), (1.0, "X")])
    jaw = [[0, 0.0], [6, 0.5], [29, 0.125], [30, 0.0], [60, 0.0]]
    out = iy.close_jaw_on_rests(jaw, cues)
    assert max(_sample(out, f) for f in range(16, 61)) == 0.0


def test_close_jaw_on_rests_closes_short_tail_between_onset_and_silent_close():
    # B onset (f15) and its closing ramp (f19) split one sustained silence, so
    # the unprotected 16-18 tail is < min_frames; it must still shut.
    cues = _jaw_cues(_loud_env((0.5, 1.0)), [(0.5, "B"), (20 / 30, "X")])
    jaw = [[0, 0.0], [14, 0.125], [15, 0.25], [19, 0.125], [20, 0.0], [60, 0.0]]
    out = iy.close_jaw_on_rests(jaw, cues)
    assert _sample(out, 15) == 0.25  # onset untouched
    assert _sample(out, 16) == 0.125  # eased
    assert all(_sample(out, f) == 0.0 for f in range(17, 61))


def test_close_jaw_on_rests_keeps_short_gap_before_nonzero_onset():
    cues = _jaw_cues(_loud_env((0.5, 1.0)), [(0.5, "B"), (19 / 30, "G")])
    jaw = [[0, 0.0], [14, 0.125], [15, 0.25], [18, 0.4], [19, 0.5], [60, 0.0]]
    out = iy.close_jaw_on_rests(jaw, cues)
    assert _sample(out, 16) == 0.25
    assert _sample(out, 17) == 0.25
    assert _sample(out, 18) == 0.4
    assert _sample(out, 19) == 0.5

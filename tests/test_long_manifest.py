"""long-manifest/v1 importer: strictly synthetic fixture, no private content."""

from __future__ import annotations

import copy
import json
import math
import subprocess
from pathlib import Path

import pytest
import yaml

from slate_stage.cues.validate import validate_cues
from slate_stage.rigs.poses import validate_scene_poses
from slate_stage.tools import import_long_manifest as imp
from slate_stage.validate import load_scene, validate_semantics

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/long_manifest/synthetic_ep_manifest.json"
SCENE = "scene_01"


@pytest.fixture
def manifest() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def resealed(m: dict) -> dict:
    """Recompute spec + manifest digests after a mutation."""
    for w in m["windows"]:
        if w["glass_spec"]:
            w["glass_spec"]["spec_sha256"] = imp.spec_digest(w["glass_spec"])
    m["manifest_sha256"] = imp.manifest_digest(m)
    return m


def build(m, **kw):
    kw.setdefault("allow_placeholder_glass", True)
    return imp.build_scene_model(m, SCENE, **kw)


def spec_ids(m):
    return {w["camera"]: w["glass_spec"] for w in m["windows"] if w["glass_spec"]}


def test_fixture_is_valid_and_synthetic(manifest):
    imp.validate_manifest(manifest)
    text = FIXTURE.read_text()
    assert "youtube-pilot" not in text and "/home/" not in text


def test_json_schema_accepts_fixture_and_rejects_extras(manifest):
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads((ROOT / "schema/long_manifest.schema.json").read_text())
    jsonschema.validate(manifest, schema)
    bad = copy.deepcopy(manifest)
    bad["surprise"] = 1
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(bad, schema)


def test_setup_ids_beats_and_cast(manifest):
    scene = build(manifest)
    specs = spec_ids(manifest)
    a8 = specs["cog_wide"]["spec_sha256"][:8]
    b8 = specs["cog_feed"]["spec_sha256"][:8]
    assert [s.id for s in scene.setups] == [f"cog_wide_{a8}", f"cog_feed_{b8}", "cog_close_blank"]
    assert all(s.set_ref == "reliquary_v1" and s.glass_ref is None for s in scene.setups)
    assert {c.id: (c.rig_ref, c.facing) for c in scene.cast} == {
        "nine": ("skull_mk3", "right"),
        "ferrum": ("adept_v3", "left"),
    }
    assert all(c.setup_id == scene.setups[0].id for c in scene.cast)
    assert set(scene.setups[0].cast_marks) == {"nine", "ferrum"}
    assert scene.setups[0].camera_rotation == (90.0, 0.0, 0.0)
    assert [(b.frame_start, b.frame_end) for b in scene.beats] == [
        (60, 120), (120, 180), (180, 240), (240, 300), (300, 360),
    ]  # fmt: skip
    assert scene.meta.fps == 30 and tuple(scene.meta.resolution) == (1920, 1080)


def test_gap_aware_transitions(manifest):
    t = [(b.transition.cut_type, b.transition.flush_rig_history, b.transition.expect_lighting_shift)
         for b in build(manifest).beats]  # fmt: skip
    assert t == [
        ("hard_cut", True, False),  # leading gap (exhibit), reset
        ("hard_cut", False, True),  # wide -> feed
        ("hard_cut", False, True),  # feed -> wide
        ("hold", False, False),  # same setup continues
        ("hard_cut", False, True),  # wide -> close/blank
    ]


def test_post_gap_return_to_first_setup_flushes_rig_history(manifest):
    # Interior retained gap (180-240); the next window returns to setups[0], which is also what
    # camera_program.active_setup falls back to inside the gap, so no real cut is emitted.
    w = manifest["windows"][3]
    w["route"], w["camera"], w["display"] = "retained_compositor", None, "clip"
    w["glass_spec"], w["setup"], w["renderer"] = None, "exhibit", "scripts/episode.py"
    scene = build(resealed(manifest))
    assert [b.frame_start for b in scene.beats] == [60, 120, 240, 300]
    after = next(b for b in scene.beats if b.frame_start == 240)
    assert after.setup_id == scene.setups[0].id
    assert after.transition.cut_type == "hold" and after.transition.flush_rig_history is True


def test_scene_loads_validates_and_poses(manifest, tmp_path):
    art = imp.import_scene(manifest, SCENE, allow_placeholder_glass=True)
    path = tmp_path / "scene.yaml"
    path.write_text(yaml.safe_dump(imp.scene_dict(art.scene), sort_keys=False))
    (tmp_path / "cues.json").write_text(json.dumps(art.cues))
    scene, errors = load_scene(path)
    assert not errors and scene is not None
    assert validate_semantics(scene, path) == []
    assert validate_scene_poses(scene) == []
    assert all(b.actions.pose == "rest" for b in scene.beats)


def test_adjacent_same_speaker_beats_have_no_overlap_errors(manifest, tmp_path):
    scene = build(manifest)
    speakers = [b.actor_id for b in scene.beats]
    assert speakers[2] == speakers[3] == "ferrum"
    path = tmp_path / "scene.yaml"
    (tmp_path / "cues.json").write_text(
        json.dumps(imp.import_scene(manifest, SCENE, allow_placeholder_glass=True).cues)
    )
    assert validate_semantics(scene, path) == []


def test_equal_overlap_tie_resolves_to_earliest_turn(manifest):
    turns = [t for t in manifest["speech_turns"]][:2]  # nine 75-135, ferrum 135-195
    assert imp._dominant_actor(turns, 105, 165) == "nine"
    assert imp._dominant_actor([], 0, 10) == "ferrum"


def test_synthetic_cues_and_performance(manifest):
    art = imp.import_scene(manifest, SCENE, allow_placeholder_glass=True)
    cues = art.cues
    assert validate_cues(cues) == []
    assert cues["lead_s"] == 0.0 and cues["duration"] == 12.0
    n = math.ceil(12.0 * 100)
    env = cues["envelope"]
    assert env["rate"] == 100 and len(env["nine"]) == len(env["ferrum"]) == n
    assert env["nine"][250] == 0.6 and env["nine"][249] == 0.0 and env["nine"][449] == 0.6
    assert env["nine"][450] == 0.0 and env["ferrum"][450] == 0.6 and env["ferrum"][900] == 0.0
    assert set(art.performance["actors"]) == {"nine", "ferrum"}
    assert art.scene.audio.cues_ref == "cues.json"


@pytest.mark.parametrize("hosts", ["both", "nine", "ferrum", "neither"])
def test_performance_for_either_neither_host_turns(manifest, hosts):
    keep = {"both": {"nine", "ferrum"}, "nine": {"nine"}, "ferrum": {"ferrum"}, "neither": set()}[
        hosts
    ]
    manifest["speech_turns"] = [t for t in manifest["speech_turns"] if t["actor_id"] in keep]
    art = imp.import_scene(resealed(manifest), SCENE, allow_placeholder_glass=True)
    assert validate_cues(art.cues) == []
    assert set(art.performance.get("actors", {})) == keep


def source_cues(manifest, lead_s=0.85):
    """Raw-WAV-coordinate cues as ``cues_build`` would emit them (0-based, lead_s external)."""
    stem = manifest["speech_turns"][0]
    env = {"rate": 100, "nine": [0.0] * 700, "ferrum": [0.0] * 700}
    for t in manifest["speech_turns"]:
        for k in range(round(t["raw_start_s"] * 100), round(t["raw_end_s"] * 100)):
            env[t["actor_id"]][k] = 0.25 + (k % 7) / 100
    turns = [
        {"i": t["turn_index"], "speaker": t["speaker"], "actor": t["actor_id"],
         "start_s": t["raw_start_s"], "end_s": t["raw_end_s"], "speech_start_s": t["raw_start_s"],
         "speech_end_s": t["raw_end_s"], "text": "x"}
        for t in manifest["speech_turns"]
    ]  # fmt: skip
    mid = lambda t: (t["raw_start_s"] + t["raw_end_s"]) / 2  # noqa: E731
    visemes = [
        {"actor": t["actor_id"], "t0": mid(t), "t1": mid(t) + 0.1, "shape": "B"}
        for t in manifest["speech_turns"]
    ] + [{"actor": "nine", "t0": 6.95, "t1": 7.0, "shape": "C"}]  # stray, outside every turn
    words = [
        {"t0": t["raw_start_s"], "t1": t["raw_start_s"] + 0.2, "w": "w", "turn": t["turn_index"]}
        for t in manifest["speech_turns"]
    ]
    return {
        "version": 1, "fps": 30, "lead_s": lead_s, "duration": 7.0,
        "source": {"wav": stem["stem_rel_path"], "wav_sha256": stem["stem_sha256"],
                   "timings": "t.json", "words": "w.json"},
        "cast_map": {"DRONE": "nine", "ADEPT": "ferrum"}, "turns": turns, "words": words,
        "visemes": visemes, "envelope": env,
    }  # fmt: skip


def test_cues_source_rebases_in_raw_coordinates_without_lead(manifest):
    src = source_cues(manifest, lead_s=0.85)
    art = imp.import_scene(manifest, SCENE, cues_source=src, allow_placeholder_glass=True)
    cues = art.cues
    assert validate_cues(cues) == []
    assert cues["lead_s"] == 0.0 and cues["duration"] == 12.0
    t = cues["turns"]
    assert [x["start_s"] for x in t] == pytest.approx([2.5, 4.5, 6.5])  # lead_s never applied
    assert [x["end_s"] for x in t] == pytest.approx([4.5, 6.5, 9.0])
    assert cues["words"][1]["t0"] == pytest.approx(2.2 + 2.3)
    assert len(cues["visemes"]) == 3  # stray viseme outside every host turn dropped
    assert cues["visemes"][0]["t0"] == pytest.approx(1.0 + 2.5)
    env = cues["envelope"]
    assert len(env["nine"]) == 1200
    assert env["nine"][250] == pytest.approx(src["envelope"]["nine"][0])  # no lead shift
    assert env["ferrum"][450] == pytest.approx(src["envelope"]["ferrum"][220])
    assert env["nine"][100] == 0.0


def test_cues_source_lead_value_is_irrelevant(manifest):
    a = imp.import_scene(
        manifest, SCENE, cues_source=source_cues(manifest, 0.0), allow_placeholder_glass=True
    )
    b = imp.import_scene(
        manifest, SCENE, cues_source=source_cues(manifest, 0.85), allow_placeholder_glass=True
    )
    assert a.cues == b.cues


def test_cues_source_wrong_stem_hash_or_turn_count_fails(manifest):
    src = source_cues(manifest)
    src["source"]["wav_sha256"] = "0" * 64
    with pytest.raises(imp.ImportErr, match="wav_sha256"):
        imp.import_scene(manifest, SCENE, cues_source=src, allow_placeholder_glass=True)
    src = source_cues(manifest)
    src["turns"].pop()
    with pytest.raises(imp.ImportErr, match="host turns"):
        imp.import_scene(manifest, SCENE, cues_source=src, allow_placeholder_glass=True)


def test_digest_and_path_violations_fail_closed(manifest):
    bad = copy.deepcopy(manifest)
    bad["episode"] = "tampered"
    with pytest.raises(imp.ImportErr, match="manifest_sha256"):
        imp.validate_manifest(bad)
    bad = copy.deepcopy(manifest)
    bad["windows"][1]["glass_spec"]["lines"] = ["changed"]
    bad["manifest_sha256"] = imp.manifest_digest(bad)
    with pytest.raises(imp.ImportErr, match="spec_sha256"):
        imp.validate_manifest(bad)
    for path in ("/abs/x.wav", "a/../b.wav"):
        bad = copy.deepcopy(manifest)
        bad["speech_turns"][0]["stem_rel_path"] = path
        with pytest.raises(imp.ImportErr, match="relative POSIX"):
            imp.validate_manifest(resealed(bad))


def _feed(m):
    return next(w for w in m["windows"] if w["camera"] == "cog_feed")


@pytest.mark.parametrize("where", ["visible_actors", "binding", "performance"])
def test_cog_feed_visible_hosts_fail_closed_on_empty_cast_marks(manifest, where):
    """EP16: standalone mechanicus_screen_v1 silently gave cast_marks={} and deleted both hosts."""
    w = _feed(manifest)
    hosts = ["ferrum", "nine"]
    if where == "visible_actors":
        w["visible_actors"] = hosts
    else:
        w[where] = {"visible_actors": hosts}
    # default reliquary: both host marks populated -> imports
    assert set(build(resealed(copy.deepcopy(manifest))).setups[1].cast_marks) == {"nine", "ferrum"}
    # per-window standalone screen set -> cast_marks={} -> refuse
    bad = copy.deepcopy(manifest)
    _feed(bad)["set_ref"] = "mechanicus_screen_v1"
    with pytest.raises(imp.ImportErr, match=r"visible_actors.*no cast_marks.*'ferrum', 'nine'"):
        build(resealed(bad))
    # --view-screen-set without listeners routes the feed to the standalone set -> refuse
    with pytest.raises(imp.ImportErr, match="no cast_marks"):
        build(resealed(copy.deepcopy(manifest)), view_screen_set="mechanicus_screen_v1")
    # with listeners the feed lands on the host-capable screen set -> both marks populated
    ok = build(resealed(copy.deepcopy(manifest)), view_screen_set="mechanicus_screen_v1",
               view_screen_listeners=True)  # fmt: skip
    feed = next(s for s in ok.setups if s.id.startswith("cog_feed"))
    assert feed.set_ref == "reliquary_mechanicus_v1" and set(feed.cast_marks) == {"nine", "ferrum"}


def test_standalone_screen_without_declared_hosts_still_allowed(manifest):
    bad = copy.deepcopy(manifest)
    _feed(bad)["set_ref"] = "mechanicus_screen_v1"
    _feed(bad)["visible_actors"] = ["scum"]  # guest only: no host mark required
    feed = next(s for s in build(resealed(bad)).setups if s.id.startswith("cog_feed"))
    assert feed.cast_marks == {}


def test_visible_actors_fields_accepted_by_json_schema(manifest):
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads((ROOT / "schema/long_manifest.schema.json").read_text(encoding="utf-8"))
    m = copy.deepcopy(manifest)
    _feed(m)["visible_actors"] = ["ferrum", "nine"]
    _feed(m)["binding"] = {"visible_actors": ["nine"]}
    jsonschema.validate(m, schema)


def test_structural_violations_fail_closed(manifest):
    bad = copy.deepcopy(manifest)
    bad["windows"][2]["start_frame"] += 1
    with pytest.raises(imp.ImportErr, match="contiguous"):
        imp.validate_manifest(resealed(bad))
    bad = copy.deepcopy(manifest)
    bad["fps_den"] = 7
    with pytest.raises(imp.ImportErr, match="divisible"):
        imp.validate_manifest(resealed(bad))
    with pytest.raises(imp.ImportErr, match="no candidate_stage"):
        imp.build_scene_model(manifest, "scene_02", allow_placeholder_glass=True)
    with pytest.raises(imp.ImportErr, match="no windows"):
        imp.build_scene_model(manifest, "nope", allow_placeholder_glass=True)


def test_glass_binding_confined_to_repo_and_hashes_bytes(manifest, tmp_path):
    specs = spec_ids(manifest)
    gdir = tmp_path / "work" / "glass"
    gdir.mkdir(parents=True)
    names = [f"glass_{specs[c]['spec_sha256'][:12]}.png" for c in ("cog_wide", "cog_feed")]
    for n in [*names, "glass_blank.png"]:
        (gdir / n).write_bytes(b"png:" + n.encode())
    scene = build(manifest, allow_placeholder_glass=False, repo_root=tmp_path, glass_dir=gdir)
    assert [s.glass_ref for s in scene.setups] == [
        f"work/glass/{n}" for n in (*names, "glass_blank.png")
    ]
    import hashlib

    assert scene.setups[2].glass_sha256 == hashlib.sha256(b"png:glass_blank.png").hexdigest()
    (gdir / "glass_blank.png").unlink()
    with pytest.raises(imp.ImportErr, match="missing"):
        build(manifest, allow_placeholder_glass=False, repo_root=tmp_path, glass_dir=gdir)
    with pytest.raises(imp.ImportErr, match="escapes"):
        build(manifest, allow_placeholder_glass=False, repo_root=gdir, glass_dir=tmp_path)
    with pytest.raises(imp.ImportErr, match="glass-dir"):
        build(manifest, allow_placeholder_glass=False)


def test_cli_exit_codes_and_outputs(manifest, tmp_path):
    out = tmp_path / "o"

    def run(manifest_path=FIXTURE, scene_id=SCENE):
        return imp.main(
            ["--manifest", str(manifest_path), "--scene-id", scene_id,
             "--out-scene", str(out / "scene.yaml"), "--out-cues", str(out / "cues.json"),
             "--allow-placeholder-glass"]
        )  # fmt: skip

    assert run() == 0
    assert (out / "performance.json").is_file()  # default beside cues.json
    scene, errors = load_scene(out / "scene.yaml")
    assert not errors and validate_semantics(scene, out / "scene.yaml") == []
    assert run(scene_id="scene_02") == 2  # no candidate_stage windows
    broken = tmp_path / "broken.json"
    broken.write_text(json.dumps({**manifest, "episode": "x"}))
    assert run(broken) == 2
    assert run(tmp_path / "missing.json") == 2


def test_no_subprocess_used(manifest, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("subprocess used")

    monkeypatch.setattr(subprocess, "run", boom)
    monkeypatch.setattr(subprocess, "Popen", boom)
    imp.import_scene(manifest, SCENE, allow_placeholder_glass=True)


def test_rebased_cues_keep_time_ordering(manifest):
    cues = imp.import_scene(
        manifest, SCENE, cues_source=source_cues(manifest), allow_placeholder_glass=True
    ).cues
    for key, f0 in (("turns", "start_s"), ("words", "t0")):
        starts = [x[f0] for x in cues[key]]
        assert starts == sorted(starts)
    for a, b in zip(cues["turns"], cues["turns"][1:], strict=False):
        assert a["end_s"] <= b["start_s"] + 1e-6
    assert all(v["t0"] <= v["t1"] for v in cues["visemes"])


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_numbers_fail_closed(manifest, bad):
    for path in (("speech_turns", 0, "raw_end_s"), ("speech_turns", 0, "scene_start_s")):
        m = copy.deepcopy(manifest)
        m[path[0]][path[1]][path[2]] = bad
        with pytest.raises(imp.ImportErr, match="non-finite"):
            imp.validate_manifest(m)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda m: m.update(windows=["x"]),
        lambda m: m.update(speech_turns=[1]),
        lambda m: m.update(audio_master="x"),
        lambda m: m.update(windows=[{}]),
    ],
)
def test_cli_malformed_shapes_exit_2(manifest, tmp_path, mutate):
    mutate(manifest)
    src = tmp_path / "m.json"
    src.write_text(json.dumps(manifest))
    rc = imp.main(
        ["--manifest", str(src), "--scene-id", SCENE, "--out-scene", str(tmp_path / "s.yaml"),
         "--out-cues", str(tmp_path / "c.json"), "--allow-placeholder-glass"]
    )  # fmt: skip
    assert rc == 2


def test_cli_non_json_and_non_object_exit_2(tmp_path):
    for body in ("{not json", "[1, 2]", "NaN"):
        src = tmp_path / "m.json"
        src.write_text(body)
        rc = imp.main(
            ["--manifest", str(src), "--scene-id", SCENE, "--out-scene", str(tmp_path / "s.yaml"),
             "--out-cues", str(tmp_path / "c.json"), "--allow-placeholder-glass"]
        )  # fmt: skip
        assert rc == 2


def _with_guest(manifest: dict, speaker: str, actor: str) -> dict:
    """Turn the middle ferrum turn into a guest turn so it dominates a candidate_stage window."""
    m = copy.deepcopy(manifest)
    t = m["speech_turns"][1]
    t["speaker"], t["actor_id"] = speaker, actor
    return resealed(m)


GUESTS = [("INQUISITOR", "inquisitor"), ("SCUM", "scum")]


@pytest.mark.parametrize(("speaker", "actor"), GUESTS)
def test_dominant_actor_ignores_guest_turns(manifest, speaker, actor):
    turns = copy.deepcopy(manifest["speech_turns"][:2])
    turns[1]["speaker"], turns[1]["actor_id"] = speaker, actor  # guest 135-195 dominates 120-180
    assert imp._dominant_actor(turns, 120, 180) == "nine"
    assert imp._dominant_actor(turns[1:], 150, 190) == "ferrum"  # guest only -> silent default
    assert frozenset({"nine", "ferrum"}) == imp.STAGE_CAST_IDS


@pytest.mark.parametrize(("speaker", "actor"), GUESTS)
def test_guest_overlap_keeps_beats_on_stage_cast(manifest, tmp_path, speaker, actor):
    m = _with_guest(manifest, speaker, actor)
    art = imp.import_scene(m, SCENE, allow_placeholder_glass=True)
    assert {b.actor_id for b in art.scene.beats} <= {"nine", "ferrum"}
    assert {c.id for c in art.scene.cast} == {"nine", "ferrum"}
    assert any(t["actor"] == actor for t in art.cues["turns"])
    assert art.cues["cast_map"][speaker] == actor and actor in art.cues["envelope"]
    assert validate_cues(art.cues) == []
    path = tmp_path / "scene.yaml"
    path.write_text(yaml.safe_dump(imp.scene_dict(art.scene), sort_keys=False))
    (tmp_path / "cues.json").write_text(json.dumps(art.cues))
    scene, errors = load_scene(path)
    assert not errors and scene is not None
    assert validate_semantics(scene, path) == []


@pytest.mark.parametrize(("speaker", "actor"), GUESTS)
def test_guest_overlap_via_cli(manifest, tmp_path, speaker, actor):
    src = tmp_path / "m.json"
    src.write_text(json.dumps(_with_guest(manifest, speaker, actor)))
    out = tmp_path / "o"
    rc = imp.main(
        ["--manifest", str(src), "--scene-id", SCENE, "--out-scene", str(out / "scene.yaml"),
         "--out-cues", str(out / "cues.json"), "--allow-placeholder-glass"]
    )  # fmt: skip
    assert rc == 0
    scene, errors = load_scene(out / "scene.yaml")
    assert not errors and validate_semantics(scene, out / "scene.yaml") == []
    assert {b.actor_id for b in scene.beats} <= {"nine", "ferrum"}
    cues = json.loads((out / "cues.json").read_text())
    assert any(t["actor"] == actor for t in cues["turns"])
    perf = json.loads((out / "performance.json").read_text())
    assert set(perf["actors"]) <= {"nine", "ferrum"}

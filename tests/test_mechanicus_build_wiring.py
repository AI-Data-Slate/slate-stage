"""Mechanicus screen sets wired through stage_build, the manifest importer and the director."""

from __future__ import annotations

import copy
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from slate_stage.tools import import_long_manifest as imp
from slate_stage.tools import stage_build as sb
from slate_stage.validate import load_scene, validate_semantics

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "blender"))
from sets import registry  # noqa: E402

FIXTURE = ROOT / "tests/fixtures/long_manifest/synthetic_ep_manifest.json"
SCENE = "scene_01"
PROC = ("mechanicus_screen_v1", "mechanicus_screen_compact_v1")
RASTER = ("reliquary_v1", "primus_math_v1")  # portrait has no manifest of its own
RES = (320, 180)


# --- stage_build ---------------------------------------------------------------------------


def _png(p: Path, tag: str = "x") -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"\x89PNG\r\n\x1a\nsynthetic:" + tag.encode())
    return p


def _repo(tmp_path: Path, set_ref: str, *, glass: bool = True):
    repo = tmp_path / "repo"
    for rel in [
        *sb.RENDERER_FILES,
        "assets/rigs/skull_mk3/manifest.yaml",
        "assets/rigs/adept_v3/manifest.yaml",
        *([f"assets/sets/{set_ref}/manifest.yaml"] if set_ref not in PROC else []),
    ]:
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / rel, repo / rel)
    _png(repo / "work/glass.png")
    sample = yaml.safe_load((ROOT / "scenes/sample.yaml").read_text())
    for s in sample["setups"]:
        s["set_ref"] = set_ref
        if glass:
            s["glass_ref"] = "work/glass.png"
    scenes = repo / "scenes"
    (scenes / "audio").mkdir(parents=True)
    (scenes / "audio/cues.json").write_text((ROOT / "scenes/audio/cues.json").read_text())
    (scenes / "audio/performance.json").write_text("{}")
    sf = scenes / "s.yaml"
    sf.write_text(yaml.safe_dump(sample, sort_keys=False))
    scene, errors = load_scene(sf)
    assert scene is not None and not errors, errors
    return repo, sf, scene


def _digest(repo, sf, scene, *, strict=True):
    shot = sb.plan_shots(scene, "work/out", "run")[0]
    return sb.shot_digest(repo, sf, scene, shot, "show", RES, strict_assets=strict)


def test_renderer_files_track_the_mechanicus_builder_and_math():
    for rel in ("blender/sets/mechanicus_screen.py", "slate_stage/sets/mechanicus_screen_math.py"):
        assert rel in sb.RENDERER_FILES and (ROOT / rel).is_file()


@pytest.mark.parametrize("set_ref", PROC)
def test_strict_digest_succeeds_for_procedural_sets_without_a_manifest(tmp_path, set_ref):
    repo, sf, scene = _repo(tmp_path, set_ref)
    assert not (repo / "assets/sets" / set_ref / "manifest.yaml").exists()
    assert len(_digest(repo, sf, scene)) == 64


@pytest.mark.parametrize("set_ref", RASTER)
def test_raster_sets_still_hash_their_manifest(tmp_path, set_ref):
    repo, sf, scene = _repo(tmp_path, set_ref)
    a = _digest(repo, sf, scene)
    man = repo / "assets/sets" / set_ref / "manifest.yaml"
    man.write_text(man.read_text() + "\n# edit\n")
    assert _digest(repo, sf, scene) != a
    man.unlink()
    with pytest.raises(sb.BuildError, match="missing"):
        _digest(repo, sf, scene)


@pytest.mark.parametrize(
    "rel", ["blender/sets/mechanicus_screen.py", "slate_stage/sets/mechanicus_screen_math.py"]
)
def test_editing_the_builder_or_math_changes_the_digest(tmp_path, rel):
    repo, sf, scene = _repo(tmp_path, "mechanicus_screen_v1")
    a = _digest(repo, sf, scene)
    p = repo / rel
    p.write_text(p.read_text() + "\n# edit\n")
    assert _digest(repo, sf, scene) != a


@pytest.mark.parametrize("set_ref", PROC)
def test_missing_glass_ref_is_a_procedural_marker_unless_strict(tmp_path, set_ref):
    repo, sf, scene = _repo(tmp_path, set_ref, glass=False)
    setup = scene.setups[0]
    entry = sb._glass_entry(repo, setup, False)
    assert entry == ["glass-fallback", "procedural-standby", set_ref]
    assert "reliquary_v1" not in json.dumps(entry)
    assert len(_digest(repo, sf, scene, strict=False)) == 64
    with pytest.raises(sb.BuildError, match="glass_ref"):
        _digest(repo, sf, scene, strict=True)


def test_raster_glass_fallback_is_unchanged(tmp_path):
    setup = SimpleNamespace(id="s", glass_ref=None, glass_sha256=None, set_ref="reliquary_v1")
    entry = sb._glass_entry(tmp_path, setup, False)
    assert entry[:2] == ["glass-fallback", "assets/sets/reliquary_v1/glass/pict-display.png"]


# --- import_long_manifest ------------------------------------------------------------------


@pytest.fixture
def manifest() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def _reseal(m: dict) -> dict:
    for w in m["windows"]:
        if w["glass_spec"]:
            w["glass_spec"]["spec_sha256"] = imp.spec_digest(w["glass_spec"])
    m["manifest_sha256"] = imp.manifest_digest(m)
    return m


def _build(m, **kw):
    return imp.build_scene_model(m, SCENE, allow_placeholder_glass=True, **kw)


def test_default_import_is_unchanged(manifest):
    base = _build(manifest)
    assert _build(manifest, view_screen_set=None).model_dump() == base.model_dump()
    assert {s.set_ref for s in base.setups} == {"reliquary_v1"}
    assert all(set(s.cast_marks) == {"nine", "ferrum"} for s in base.setups)


@pytest.mark.parametrize("set_ref", PROC)
def test_view_screen_set_routes_cog_feed_with_glass(manifest, set_ref):
    scene = _build(manifest, view_screen_set=set_ref)
    by_cam = {s.id.split("_")[0] + "_" + s.id.split("_")[1]: s for s in scene.setups}
    feed = by_cam["cog_feed"]
    assert feed.set_ref == set_ref and feed.cast_marks == {}
    cam = imp.msm.camera_for("feed")
    assert feed.camera_pos == cam["position"] and feed.camera_rotation == cam["rotation"]
    assert feed.camera_lens_mm == cam["lens_mm"] and feed.camera_shift == (0.0, 0.0)
    assert feed.camera_rotation == (90.0, 0.0, 0.0)
    assert by_cam["cog_wide"].set_ref == "reliquary_v1" and by_cam["cog_wide"].cast_marks
    assert by_cam["cog_close"].set_ref == "reliquary_v1"


def test_host_screen_set_routes_cog_feed_with_listeners(manifest):
    scene = _build(manifest, view_screen_set=PROC[0], view_screen_listeners=True)
    feeds = [s for s in scene.setups if s.id.startswith("cog_feed")]
    assert feeds
    for feed in feeds:
        assert feed.set_ref == imp.HOST_SCREEN_SET_REF
        assert set(feed.cast_marks) == {"nine", "ferrum"}
        assert feed.cast_marks["nine"].rig_variant == "watch"
        assert registry.should_hide_cast(feed) is False


def test_distinct_set_and_preset_get_distinct_deterministic_ids(manifest):
    ids = {sr: [s.id for s in _build(manifest, view_screen_set=sr).setups] for sr in (None, *PROC)}
    assert ids[None] != ids[PROC[0]] != ids[PROC[1]]
    assert len({i for v in ids.values() for i in v if i.startswith("cog_feed")}) == 3
    assert ids[PROC[0]] == [s.id for s in _build(manifest, view_screen_set=PROC[0]).setups]


def test_per_window_set_ref_and_preset(manifest):
    feed = next(w for w in manifest["windows"] if w["camera"] == "cog_feed")
    feed["set_ref"], feed["screen_preset"] = PROC[1], "dialogue"
    _reseal(manifest)
    scene = _build(manifest)
    s = next(s for s in scene.setups if s.set_ref == PROC[1])
    assert s.camera_lens_mm == imp.msm.camera_for("dialogue")["lens_mm"]
    # a different preset on another window makes a distinct setup
    other = copy.deepcopy(manifest)
    next(w for w in other["windows"] if w["camera"] == "cog_feed")["screen_preset"] = "dual"
    assert {x.id for x in _build(_reseal(other)).setups} != {x.id for x in scene.setups}


@pytest.mark.parametrize(
    ("key", "value"),
    [("set_ref", "nope_v1"), ("screen_preset", "selfie"), ("set_ref", 3)],
)
def test_unknown_window_set_or_preset_fails_closed(manifest, key, value):
    feed = next(w for w in manifest["windows"] if w["camera"] == "cog_feed")
    feed["set_ref"] = PROC[0]
    feed[key] = value
    with pytest.raises(imp.ImportErr):
        _build(_reseal(manifest))


def test_preset_without_a_mechanicus_set_fails_closed(manifest):
    feed = next(w for w in manifest["windows"] if w["camera"] == "cog_feed")
    feed["screen_preset"] = "front"
    with pytest.raises(imp.ImportErr, match="screen_preset"):
        _build(_reseal(manifest))


def test_procedural_set_names_agree_between_build_and_registry():
    assert set(registry.PROCEDURAL_SETS) == set(sb.PROCEDURAL_SETS)


def test_explicit_set_ref_on_feed_without_glass_spec(manifest):
    feed = next(w for w in manifest["windows"] if w["camera"] == "cog_feed")
    feed["glass_spec"], feed["set_ref"] = None, PROC[0]
    scene = _build(_reseal(manifest))
    s = next(s for s in scene.setups if s.set_ref == PROC[0])
    assert s.id.startswith("cog_feed_blank_") and s.cast_marks == {}


def test_view_screen_set_leaves_blank_feed_on_reliquary(manifest):
    next(w for w in manifest["windows"] if w["camera"] == "cog_feed")["glass_spec"] = None
    scene = _build(_reseal(manifest), view_screen_set=PROC[0])
    assert all(s.set_ref == "reliquary_v1" for s in scene.setups)


def test_null_screen_preset_means_default(manifest):
    feed = next(w for w in manifest["windows"] if w["camera"] == "cog_feed")
    feed["set_ref"], feed["screen_preset"] = PROC[0], None
    s = next(s for s in _build(_reseal(manifest)).setups if s.set_ref == PROC[0])
    assert s.camera_rotation == imp.msm.camera_for("feed")["rotation"]


@pytest.mark.parametrize("cam", ["cog_wide", "cog_close"])
def test_mechanicus_set_ref_on_non_feed_window_uses_camera_preset(manifest, cam):
    w = next(w for w in manifest["windows"] if w["camera"] == cam)
    w["set_ref"] = PROC[0]
    scene = _build(_reseal(manifest))
    s = next(s for s in scene.setups if s.set_ref == PROC[0])
    assert s.id.startswith(cam)
    assert s.camera_lens_mm == imp.msm.camera_for(imp.msm.CAMERA_PRESET_FOR_CAM[cam])["lens_mm"]


HOST = "reliquary_mechanicus_v1"


def _cam(s) -> str:
    return "_".join(s.id.split("_")[:2])


@pytest.mark.parametrize("set_ref", PROC)
def test_all_cameras_never_leaves_a_flat_reliquary_setup(manifest, set_ref):
    next(w for w in manifest["windows"] if w["camera"] == "cog_feed")["glass_spec"] = None
    scene = _build(_reseal(manifest), view_screen_set=set_ref, view_screen_all_cameras=True)
    assert "reliquary_v1" not in {s.set_ref for s in scene.setups}
    cams = {_cam(s) for s in scene.setups}
    assert {"cog_wide", "cog_feed", "cog_close"} <= cams
    for s in scene.setups:
        want = imp.msm.camera_for(imp.msm.CAMERA_PRESET_FOR_CAM[_cam(s)])
        if _cam(s) == "cog_feed":
            assert s.set_ref == set_ref and s.cast_marks == {}
            assert (s.camera_pos, s.camera_lens_mm) == (want["position"], want["lens_mm"])


@pytest.mark.parametrize("set_ref", PROC)
def test_all_cameras_keeps_hosts_on_the_host_capable_set(manifest, set_ref):
    """P0 (EP16 stage-run-r03): host cameras once got ``cast = {}`` and lost Nine and Ferrum."""
    scene = _build(_reseal(manifest), view_screen_set=set_ref, view_screen_all_cameras=True)
    host = [s for s in scene.setups if _cam(s) in imp.HOST_CAMERAS]
    assert {_cam(s) for s in host} >= {"cog_wide", "cog_close"}
    for s in host:
        assert s.set_ref == HOST
        assert set(s.cast_marks) == {"nine", "ferrum"}
        assert not registry.should_hide_cast(s)
        cam = _cam(s)
        want = imp.reliquary_math.cast_marks_for(cam)
        got = {a: m.model_dump(mode="json", exclude_none=True) for a, m in s.cast_marks.items()}
        assert got == json.loads(json.dumps(want))
        assert s.camera_shift == tuple(imp.reliquary_math.camera_for(cam)["shift"])


@pytest.mark.parametrize("set_ref", PROC)
def test_all_cameras_cog_feed_stays_standalone_with_sequence_support(manifest, set_ref):
    scene = _build(_reseal(manifest), view_screen_set=set_ref, view_screen_all_cameras=True)
    feeds = [s for s in scene.setups if _cam(s) == "cog_feed"]
    assert feeds
    for s in feeds:
        assert s.set_ref == set_ref and s.cast_marks == {} and registry.should_hide_cast(s)
        assert (s.camera_pos, s.camera_lens_mm) == (
            imp.msm.camera_for("feed")["position"],
            imp.msm.camera_for("feed")["lens_mm"],
        )
    assert imp.msm.sequence_settings("grey_0001.png", 48, 24, 2.0) == {
        "frame_duration": 48, "frame_start": 1, "frame_offset": 48, "use_auto_refresh": True,
    }  # fmt: skip


def test_host_set_is_registered_without_hiding_cast():
    assert registry.BUILDER_BY_SET[HOST] == "sets.reliquary_mechanicus"
    assert HOST not in registry.PROCEDURAL_SETS and HOST not in sb.PROCEDURAL_SETS
    assert registry.ART_REF_BY_SET[HOST] == "reliquary_v1"
    assert registry.SKIPPED_HOOKS_BY_SET[HOST] == ("crt_glass",)  # no flat painted-glass plane
    assert not registry.should_hide_cast(_setup(HOST, {"nine": object(), "ferrum": object()}))


def test_explicit_host_set_ref_on_window_keeps_reliquary_cameras(manifest):
    w = next(w for w in manifest["windows"] if w["camera"] == "cog_wide")
    w["set_ref"] = HOST
    s = next(s for s in _build(_reseal(manifest)).setups if s.set_ref == HOST)
    assert _cam(s) == "cog_wide" and set(s.cast_marks) == {"nine", "ferrum"}
    assert s.camera_pos == tuple(imp.reliquary_math.camera_for("cog_wide")["position"])


def test_host_set_placement_covers_the_painted_glass_rect_in_front_of_the_housing_card():
    from slate_stage.sets import mechanicus_screen_math as msm
    from slate_stage.sets import reliquary_math as rm

    p = rm.host_screen_placement()
    cx, cy, cz = p["center"]
    # projected from the station, the CRT rim covers exactly the painted glass rect (GLASS_BOX)
    k = (rm.FRAME_W / rm.SCALE) / (cy + 8.0)  # wide-frame px per metre at the screen depth
    scale = p["screen_w"] / msm.REFERENCE_SCREEN_W
    half_w = (p["screen_w"] + msm.CRT_OVERSIZE * scale) / 2
    rim_k = (rm.FRAME_W / rm.SCALE) / (cy + msm.CRT_RIM_Y * scale + 8.0)
    gx0, gy0, gx1, gy1 = rm.GLASS_BOX
    assert (gx1 - gx0) == pytest.approx(p["screen_w"] * k)
    assert (gy1 - gy0) == pytest.approx(p["screen_h"] * k)
    assert rm.FRAME_W / 2 + cx * k == pytest.approx((gx0 + gx1) / 2)
    assert rm.FRAME_H / 2 - (cz - rm.STATION_Z) * k == pytest.approx((gy0 + gy1) / 2)
    assert half_w * 2 * rim_k < (gx1 - gx0) * 1.02  # rim stays within 2 % of the painted rect


def test_host_screen_is_entirely_in_front_of_the_painted_housing_card():
    """Regression: the dome rim/funnel/gasket behind the opaque painted card clipped the glass
    PNG to the oval where the dome bulges through ``housing`` (cog_wide, EP16 r04)."""
    from slate_stage.sets import mechanicus_screen_math as msm
    from slate_stage.sets import reliquary_math as rm

    p = rm.host_screen_placement()
    scale = p["screen_w"] / msm.REFERENCE_SCREEN_W
    deepest = 0.054 * scale  # funnel / gasket rim: the furthest visible part behind the origin
    assert p["center"][1] + deepest < rm.LAYERS["housing"] - 0.01
    assert p["center"][1] + msm.CRT_RIM_Y * scale < rm.LAYERS["housing"] - 0.02
    assert p["center"][1] > rm.LAYERS["candles"]  # still behind the candle layer


def test_feed_preset_is_phone_readable():
    """The CRT glass spans 70-85 % of the frame width and stays fully inside the frame."""
    cam = imp.msm.camera_for("feed")
    assert imp.msm.CAMERA_PRESET_FOR_CAM["cog_feed"] == "feed"
    dist = cam["target"][1] - cam["position"][1]
    frame_w = dist * cam["sensor_mm"] / cam["lens_mm"]
    frame_h = frame_w * 9 / 16
    glass_w, glass_h = imp.msm.DEFAULT_SCREEN_SIZES["reliquary"]
    assert 0.70 <= glass_w / frame_w <= 0.85
    assert glass_h < frame_h


def test_host_cameras_are_never_routed_with_empty_cast(manifest):
    scene = _build(_reseal(manifest), view_screen_set=PROC[0], view_screen_all_cameras=True)
    assert all(s.cast_marks for s in scene.setups if _cam(s) in imp.HOST_CAMERAS)


def test_all_cameras_flag_needs_a_view_screen_set(manifest):
    assert (
        _build(manifest, view_screen_all_cameras=True).model_dump() == _build(manifest).model_dump()
    )


def test_all_cameras_honours_explicit_window_preset(manifest):
    w = next(w for w in manifest["windows"] if w["camera"] == "cog_wide")
    w["set_ref"], w["screen_preset"] = PROC[1], "three_quarter"
    scene = _build(_reseal(manifest), view_screen_set=PROC[0], view_screen_all_cameras=True)
    wide = next(s for s in scene.setups if s.id.startswith("cog_wide"))
    assert wide.set_ref == PROC[1]
    assert wide.camera_pos == imp.msm.camera_for("three_quarter")["position"]


def test_cli_all_cameras_flag(manifest, tmp_path):
    m = tmp_path / "m.json"
    m.write_text(json.dumps(manifest))
    out = tmp_path / "o"
    rc = imp.main([
        "--manifest", str(m), "--scene-id", SCENE, "--out-scene", str(out / "s.yaml"),
        "--out-cues", str(out / "c.json"), "--allow-placeholder-glass",
        "--view-screen-set", PROC[0], "--view-screen-all-cameras",
    ])  # fmt: skip
    assert rc == 0
    scene_yaml = yaml.safe_load((out / "s.yaml").read_text())
    refs = {s["set_ref"] for s in scene_yaml["setups"]}
    assert "reliquary_v1" not in refs and "reliquary_mechanicus_v1" in refs
    assert all(s["cast_marks"] for s in scene_yaml["setups"] if s["id"].startswith("cog_wide"))


def test_view_screen_set_never_routes_non_feed_windows(manifest):
    scene = _build(manifest, view_screen_set=PROC[0])
    assert [s.set_ref for s in scene.setups if s.id.startswith(("cog_wide", "cog_close"))] == [
        "reliquary_v1"
    ] * sum(1 for s in scene.setups if s.id.startswith(("cog_wide", "cog_close")))


@pytest.mark.parametrize(
    ("name", "count", "start", "force", "want"),
    [
        ("grey_0001.png", 1, 0.0, False, None),
        ("still.png", 48, 0.0, False, None),
        ("grey_0001.png", 48, 2.0, False, (48, 48)),
        ("grey_0001.png", 24, 0.0, False, (24, 0)),
        ("still.png", 24, 0.5, True, (24, 12)),
    ],
)
def test_sequence_settings(name, count, start, force, want):
    got = imp.msm.sequence_settings(name, count, 24, start, force)
    if want is None:
        assert got is None
    else:
        assert got == {
            "frame_duration": want[0], "frame_start": 1, "frame_offset": want[1],
            "use_auto_refresh": True,
        }  # fmt: skip


def test_sequence_pattern_matches_crt_glass():
    src = (ROOT / "blender/sets/crt_glass.py").read_text()
    assert f'_SEQ_RE = re.compile(r"{imp.msm._SEQ_RE.pattern}", re.IGNORECASE)' in src


def test_blender_builder_wires_sequence_playback():
    """Blender-free guard on the bpy wiring (the CI scene only exercises a still)."""
    src = (ROOT / "blender/sets/mechanicus_screen.py").read_text()
    for needle in (
        'img.source = "SEQUENCE"',
        'tex.image_user.frame_duration = sequence["frame_duration"]',
        'tex.image_user.frame_start = sequence["frame_start"]',
        'tex.image_user.frame_offset = sequence["frame_offset"]',
        'tex.image_user.use_auto_refresh = sequence["use_auto_refresh"]',
        'float(ctx.get("start_s", 0.0))',
        "sequence_settings(",
    ):
        assert needle in src, needle


def test_smoke_scene_matches_front_preset_and_hides_cast():
    scene, errors = load_scene(ROOT / "scenes/set_mechanicus_screen.yaml")
    assert scene is not None and not errors
    s = scene.setups[0]
    cam = imp.msm.camera_for("front")
    assert s.set_ref in PROC and registry.should_hide_cast(s)
    assert (s.camera_pos, s.camera_rotation, s.camera_lens_mm) == (
        cam["position"], cam["rotation"], cam["lens_mm"],
    )  # fmt: skip
    assert s.glass_ref is not None and (ROOT / s.glass_ref).is_file()


def test_unknown_view_screen_set_fails_closed(manifest):
    with pytest.raises(imp.ImportErr, match="view_screen_set"):
        _build(manifest, view_screen_set="reliquary_v1")


def test_schema_accepts_window_set_ref(manifest):
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads((ROOT / "schema/long_manifest.schema.json").read_text())
    next(w for w in manifest["windows"] if w["camera"] == "cog_feed").update(
        set_ref=PROC[0], screen_preset="front"
    )
    jsonschema.validate(manifest, schema)


@pytest.mark.parametrize(
    ("cam", "preset"), [("cog_wide", "wide"), ("cog_close", "close"), ("cog_gap", "gap")]
)
def test_schema_accepts_new_camera_presets(manifest, cam, preset):
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads((ROOT / "schema/long_manifest.schema.json").read_text())
    w = next((w for w in manifest["windows"] if w["camera"] == cam), None)
    if w is None:
        w = next(w for w in manifest["windows"] if w["camera"] == "cog_feed")
        w["camera"] = cam
    w.update(set_ref=PROC[0], screen_preset=preset)
    jsonschema.validate(manifest, schema)


def test_cli_flag_writes_a_valid_scene(manifest, tmp_path):
    m = tmp_path / "m.json"
    m.write_text(json.dumps(manifest))
    out = tmp_path / "o"
    argv = [
        "--manifest",
        str(m),
        "--scene-id",
        SCENE,
        "--out-scene",
        str(out / "scene.yaml"),
        "--out-cues",
        str(out / "cues.json"),
        "--allow-placeholder-glass",
    ]
    assert imp.main([*argv, "--view-screen-set", PROC[0]]) == 0
    scene, errors = load_scene(out / "scene.yaml")
    assert scene is not None and not errors
    assert not validate_semantics(scene, out / "scene.yaml")
    assert any(s.set_ref == PROC[0] for s in scene.setups)
    assert imp.main([*argv, "--view-screen-set", "bogus"]) == 2


# --- director helper -----------------------------------------------------------------------


def _setup(set_ref, marks):
    return SimpleNamespace(set_ref=set_ref, cast_marks=marks)


def test_should_hide_cast():
    assert registry.should_hide_cast(_setup(PROC[0], {}))
    assert registry.should_hide_cast(_setup(PROC[1], {}))
    assert not registry.should_hide_cast(_setup(PROC[0], {"nine": object()}))
    assert not registry.should_hide_cast(_setup("reliquary_v1", {}))
    assert not registry.should_hide_cast(None)


def test_director_hides_cast_via_the_helper_within_budget():
    text = (ROOT / "blender/director.py").read_text()
    assert "args.hide_cast or should_hide_cast(setup0)" in text
    assert len(text.splitlines()) <= 400

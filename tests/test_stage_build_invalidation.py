"""Per-shot selective invalidation: a change re-renders exactly the shots it can affect."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import yaml
from png_util import make_png

from slate_stage.tools import import_long_manifest as imp
from slate_stage.tools import stage_build as sb
from slate_stage.validate import load_scene

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/long_manifest/synthetic_ep_manifest.json"
RES = (320, 180)


def _png(p: Path, tag: str) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(make_png(seed=sum(tag.encode()) % 256))
    return p


def _job(frames: int = 1, t_start: float = 0.0) -> sb.StageJob:
    return {
        "shot": 1, "beat_id": "b1", "setup_id": "s", "frames": frames,
        "t_start": t_start, "rel_dir": "r", "final_rel": "f",
    }  # fmt: skip


@pytest.fixture
def world(tmp_path):
    """A self-contained strict repo: every renderer/rig/set file, Glass PNGs, cues, performance."""
    repo = tmp_path / "repo"
    for rel in [
        *sb.RENDERER_FILES,
        "assets/rigs/skull_mk3/manifest.yaml",
        "assets/rigs/adept_v3/manifest.yaml",
        "assets/sets/reliquary_v1/manifest.yaml",
    ]:
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / rel, repo / rel)
    manifest = json.loads(FIXTURE.read_text())
    glass = repo / "work" / "glass"
    for w in manifest["windows"]:
        spec = w["glass_spec"]
        if spec:
            _png(glass / f"glass_{spec['spec_sha256'][:12]}.png", spec["spec_sha256"])
    _png(glass / "glass_blank.png", "blank")
    art = imp.import_scene(manifest, "scene_01", repo_root=repo, glass_dir=glass)
    out = repo / "work" / "scene"
    out.mkdir(parents=True)
    (out / "scene.yaml").write_text(yaml.safe_dump(imp.scene_dict(art.scene), sort_keys=False))
    (out / "cues.json").write_text(json.dumps(art.cues))
    (out / "performance.json").write_text(json.dumps(art.performance))
    return repo, out / "scene.yaml"


def digests(repo: Path, scene_file: Path, *, strict: bool = True, **kw) -> dict[int, str]:
    scene, errors = load_scene(scene_file)
    assert not errors and scene is not None
    return {
        s["shot"]: sb.shot_digest(
            repo, scene_file, scene, s, "show", RES, strict_assets=strict, **kw
        )
        for s in sb.plan_shots(scene, "work/out", "run")
    }


def changed(a: dict[int, str], b: dict[int, str]) -> set[int]:
    assert a.keys() == b.keys()
    return {k for k in a if a[k] != b[k]}


def edit_scene(sf: Path, fn) -> None:
    data = yaml.safe_load(sf.read_text())
    fn(data)
    sf.write_text(yaml.safe_dump(data, sort_keys=False))


def test_plan_excludes_the_retained_gap_and_binds_scene_frames(world):
    _, sf = world
    scene, _ = load_scene(sf)
    shots = sb.plan_shots(scene, "work/out", "run")
    assert [(s["start_frame"], s["end_frame"], s["frames"]) for s in shots] == [
        (60, 120, 60), (120, 180, 60), (180, 300, 120), (300, 360, 60),
    ]  # fmt: skip
    assert shots[2]["beat_ids"] == ["b003", "b004"]  # same-setup beats share one shot
    assert (
        sum(s["frames"] for s in shots) == 300
    )  # 360 scene frames minus the 60-frame retained gap is not planned
    assert all(sb.dispatch.start_of(s) == repr(s["start_frame"] / 30) for s in shots)


def test_digest_is_stable_and_blender_version_is_recorded(world):
    repo, sf = world
    a = digests(repo, sf)
    assert a == digests(repo, sf)
    assert len(set(a.values())) == len(a)
    assert changed(a, digests(repo, sf, blender_version="5.4")) == set(a)
    assert sb.BLENDER_VERSION_PIN == "5.3" and len(sb.RENDERER_FILES) == 40


def test_one_glass_change_rerenders_only_that_shot(world):
    repo, sf = world
    scene, _ = load_scene(sf)
    before = digests(repo, sf)
    feed = next(s for s in scene.setups if s.id.startswith("cog_feed"))
    (repo / feed.glass_ref).write_bytes(make_png(seed=201))  # glass_sha256 now stale
    with pytest.raises(sb.BuildError, match="glass_sha256"):
        digests(repo, sf)

    def rebind(d):
        for s in d["setups"]:
            if s["id"] == feed.id:
                s["glass_sha256"] = sb._sha_file(repo / feed.glass_ref)

    edit_scene(sf, rebind)
    assert changed(before, digests(repo, sf)) == {2}


def test_beat_pose_edit_only_touches_its_shot(world):
    repo, sf = world
    before = digests(repo, sf)
    edit_scene(sf, lambda d: d["beats"][4]["actions"].update(emotion="angry"))  # b005 -> shot 4
    assert changed(before, digests(repo, sf)) == {4}


def test_cues_and_performance_changes_invalidate_every_shot(world):
    repo, sf = world
    before = digests(repo, sf)
    perf = sf.parent / "performance.json"
    perf.write_text(perf.read_text() + " ")
    assert changed(before, digests(repo, sf)) == set(before)


def test_renderer_file_change_invalidates_every_shot(world):
    repo, sf = world
    before = digests(repo, sf)
    (repo / "blender/director.py").write_text("# touched\n")
    assert changed(before, digests(repo, sf)) == set(before)


def test_strict_assets_raises_and_lax_tags_absent(world):
    repo, sf = world
    gone = repo / "slate_stage/sets/look_math.py"
    lax_before = digests(repo, sf, strict=False)
    gone.unlink()
    with pytest.raises(sb.BuildError) as exc:
        digests(repo, sf, strict=True)
    assert exc.value.code == 2
    lax_after = digests(repo, sf, strict=False)  # never raises; tags <absent>
    assert changed(lax_before, lax_after) == set(lax_before)
    gone.write_text("# back\n")
    assert changed(lax_after, digests(repo, sf, strict=False)) == set(lax_after)


def test_missing_performance_strict_vs_lax(world):
    repo, sf = world
    (sf.parent / "performance.json").unlink()
    with pytest.raises(sb.BuildError):
        digests(repo, sf, strict=True)
    assert digests(repo, sf, strict=False)


def test_confine_rejects_escapes_in_both_modes(world, tmp_path):
    repo, sf = world
    for strict in (True, False):
        with pytest.raises(sb.BuildError):
            sb._tracked(repo, "../outside.py", strict, "render input")
    outside = tmp_path / "outside.png"
    outside.write_bytes(b"x")
    edit_scene(sf, lambda d: d["setups"][0].update(glass_ref=str(outside), glass_sha256=None))
    with pytest.raises(sb.BuildError):
        digests(repo, sf, strict=False)


def test_missing_glass_ref_strict_raises_lax_hashes_the_fallback_path(world):
    repo, sf = world

    def drop(d):
        for s in d["setups"]:
            s.pop("glass_ref", None)
            s.pop("glass_sha256", None)

    edit_scene(sf, drop)
    with pytest.raises(sb.BuildError):
        digests(repo, sf, strict=True)
    assert digests(repo, sf, strict=False)  # fallback still ("rel", "<absent>"), no BuildError
    src = Path(sb.__file__).read_text()
    assert "reliquary_table" not in src  # never aliased to the legacy still


def test_receipt_roundtrip_detects_digest_and_frame_tamper(tmp_path):
    job = _job(2, 2.0)
    stage, final = tmp_path / "stage", tmp_path / "final"
    for i in (1, 2):
        (stage / f"preview{i:04d}.png").parent.mkdir(parents=True, exist_ok=True)
        (stage / f"preview{i:04d}.png").write_bytes(make_png(seed=i))
    sb.promote(stage, final, job, "digest-a", host="mbp")
    rec = json.loads((final / sb.RECEIPT).read_text())
    assert rec["shot_digest"] == "digest-a"
    assert set(rec["frame_hashes"]) == {"preview0001.png", "preview0002.png"}
    assert sb.receipt_ok(final, job, "digest-a")
    assert not sb.receipt_ok(final, job, "digest-b")
    (final / "preview0002.png").write_bytes(make_png(seed=99))  # valid PNG, hash mismatch
    assert not sb.receipt_ok(final, job, "digest-a")


def test_receipt_ok_rejects_refreshed_corrupt_and_wrong_size_frames(tmp_path):
    job = _job(2, 2.0)
    stage, final = tmp_path / "stage", tmp_path / "final"
    stage.mkdir()
    for i in (1, 2):
        (stage / f"preview{i:04d}.png").write_bytes(make_png(4, 4, seed=i))
    sb.promote(stage, final, job, "d", size=(4, 4))
    assert sb.receipt_ok(final, job, "d", (4, 4)) and sb.receipt_ok(final, job, "d")
    frame = final / "preview0002.png"
    good = frame.read_bytes()
    for bad in (make_png(8, 8, seed=2), good[:-6], good[:30] + bytes([good[30] ^ 1]) + good[31:]):
        frame.write_bytes(bad)
        rec = json.loads((final / sb.RECEIPT).read_text())
        rec["frame_hashes"]["preview0002.png"] = sb._sha_file(frame)  # attacker refreshes hashes
        (final / sb.RECEIPT).write_text(json.dumps(rec))
        assert not sb.receipt_ok(final, job, "d", (4, 4))
        assert not sb.receipt_ok(final, job, "d")  # recorded qa_png dims pin it without size


def test_legacy_receipt_without_shot_digest_is_rebuilt(tmp_path):
    job = _job()
    final = tmp_path / "final"
    (final).mkdir(parents=True, exist_ok=True)
    (final / "preview0001.png").write_bytes(make_png(seed=1))
    (final / sb.RECEIPT).write_text(
        json.dumps({"frames": 1, "start": sb.dispatch.start_of(job), "digest": "d"})
    )
    assert not sb.receipt_ok(final, job, "d")

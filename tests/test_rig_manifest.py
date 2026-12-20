"""TDD RED: tests for rig manifest load/verify and the stage/verify CLI.

Uses tiny synthetic PNG fixtures committed under tests/fixtures/rig_manifest;
no real youtube-pilot art is needed or present here.
"""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

WORKTREE = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "rig_manifest"
SOURCE = FIXTURES / "source"
MANIFEST = FIXTURES / "manifest.yaml"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_load_manifest_reads_facing_height_variants_and_emitters():
    from slate_stage.rigs.manifest import load_manifest

    manifest = load_manifest(MANIFEST)
    assert manifest.rig_ref == "_test_card"
    assert manifest.native_facing == "left"
    assert manifest.height_m == pytest.approx(2.0)
    assert manifest.variants["staff"].png == "tiny.png"
    assert manifest.variants["staff"].rig_json == "rig.json"
    assert manifest.emitters[0].name == "grille"
    assert [list(point) for point in manifest.emitters[0].polygon] == [
        [40.0, 20.0],
        [60.0, 20.0],
        [60.0, 30.0],
    ]


def test_verify_accepts_matching_source_files():
    from slate_stage.rigs.manifest import load_manifest, verify

    manifest = load_manifest(MANIFEST)
    assert verify(manifest, SOURCE) == []


def test_verify_reports_hash_mismatch_and_missing_file(tmp_path: Path):
    from slate_stage.rigs.manifest import load_manifest, verify

    manifest = load_manifest(MANIFEST)
    broken = tmp_path / "broken"
    broken.mkdir()
    shutil.copy(SOURCE / "rig.json", broken / "rig.json")
    (broken / "tiny.png").write_bytes(b"not the fixture png")
    errors = verify(manifest, broken)
    assert any("sha256" in err and "tiny.png" in err for err in errors)
    (broken / "tiny.png").unlink()
    errors = verify(manifest, broken)
    assert any("missing" in err for err in errors)


def test_stage_cli_copies_files_and_verify_only_does_not_write(tmp_path: Path):
    run = [
        sys.executable,
        "-m",
        "slate_stage.tools.rig_assets",
        "stage",
        "--manifest",
        str(MANIFEST),
        "--source",
        str(SOURCE),
        "--dest",
        str(tmp_path / "staged"),
    ]
    staged = subprocess.run(run, cwd=WORKTREE, capture_output=True, text=True)
    assert staged.returncode == 0, staged.stderr
    assert (tmp_path / "staged" / "_test_card" / "tiny.png").is_file()
    assert (tmp_path / "staged" / "_test_card" / "rig.json").is_file()
    # verify subcommand checks only and writes nothing.
    probe = tmp_path / "probe"
    probe.mkdir()
    verified = subprocess.run(
        [
            sys.executable,
            "-m",
            "slate_stage.tools.rig_assets",
            "verify",
            "--manifest",
            str(MANIFEST),
            "--source",
            str(SOURCE),
            "--dest",
            str(probe),
        ],
        cwd=WORKTREE,
        capture_output=True,
        text=True,
    )
    assert verified.returncode == 0, verified.stderr
    assert list(probe.iterdir()) == []


def test_stage_cli_exits_one_on_hash_mismatch(tmp_path: Path):
    broken = tmp_path / "broken_for_cli"
    shutil.copytree(SOURCE, broken)
    # Change exactly one file (rig.json) so this test specifically exercises
    # non-image hash verification, not the PNG fallback path.
    (broken / "rig.json").write_text("{}", encoding="utf-8")
    dest = tmp_path / "dest"
    dest.mkdir()
    (dest / "sentinel").write_text("keep")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "slate_stage.tools.rig_assets",
            "stage",
            "--manifest",
            str(MANIFEST),
            "--source",
            str(broken),
            "--dest",
            str(dest),
        ],
        cwd=WORKTREE,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1
    assert "sha256" in result.stderr
    assert (dest / "sentinel").is_file()
    assert not (dest / "_test_card").exists()


def test_committed_test_fixture_manifest_is_loadable():
    from slate_stage.rigs.manifest import load_manifest, verify

    root = WORKTREE / "assets" / "rigs" / "_test_card"
    manifest = load_manifest(root / "manifest.yaml")
    assert manifest.rig_ref == "_test_card"
    assert verify(manifest, root) == []


def test_yaml_fixture_shape_is_plain_mapping():
    """Guard the test fixture itself against accidental binary/JSON drift."""
    raw = yaml.safe_load(MANIFEST.read_text(encoding="utf-8"))
    assert raw["rig_ref"] == "_test_card"


def test_manifest_rejects_duplicate_staged_basenames():
    """Staging flattens to basename: collisions would overwrite verified art."""
    from pydantic import ValidationError

    from slate_stage.rigs.manifest import RigManifest

    raw = yaml.safe_load(MANIFEST.read_text(encoding="utf-8"))
    raw["files"].append(
        {
            "path": "nested/tiny.png",
            "sha256": raw["files"][0]["sha256"],
            "width": 2,
            "height": 4,
        }
    )
    with pytest.raises(ValidationError, match="basename"):
        RigManifest.model_validate(raw)


def test_manifest_rejects_unsafe_rig_ref():
    from pydantic import ValidationError

    from slate_stage.rigs.manifest import RigManifest

    raw = yaml.safe_load(MANIFEST.read_text(encoding="utf-8"))
    raw["rig_ref"] = "../escape"
    with pytest.raises(ValidationError):
        RigManifest.model_validate(raw)


def test_variant_origin_pct_defaults_to_feet_centre_and_loads_overrides(tmp_path):
    from slate_stage.rigs.manifest import Variant, load_manifest

    assert Variant(png="a.png", rig_json="a.json").origin_pct == (50.0, 100.0)
    raw = yaml.safe_load(MANIFEST.read_text(encoding="utf-8"))
    raw["variants"]["staff"]["origin_pct"] = [46.0, 28.97]
    path = tmp_path / "manifest.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    assert load_manifest(path).variants["staff"].origin_pct == (46.0, 28.97)


def test_committed_manifests_pin_each_rigs_origin():
    from slate_stage.rigs.manifest import load_manifest

    rigs = WORKTREE / "assets" / "rigs"
    nine = load_manifest(rigs / "skull_mk3" / "manifest.yaml")
    ferrum = load_manifest(rigs / "adept_v3" / "manifest.yaml")
    assert nine.variants["r045"].origin_pct == (46.0, 28.97)
    assert ferrum.variants["staff"].origin_pct == (50.0, 101.03)
    assert ferrum.variants["nostaff"].origin_pct == (50.0, 100.0)


def _kit_manifest(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Manifest whose ``rig.json`` lives in an explicit kit root, not under ``--source``."""
    source, kit = tmp_path / "source", tmp_path / "kit" / "nested"
    source.mkdir()
    kit.mkdir(parents=True)
    shutil.copy2(SOURCE / "tiny.png", source / "tiny.png")
    shutil.copy2(SOURCE / "rig.json", kit / "rig.json")
    raw = yaml.safe_load(MANIFEST.read_text(encoding="utf-8"))
    raw["files"][1]["root"] = "watch_kit"
    path = tmp_path / "manifest.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path, source, kit


def _rig_assets(cmd: str, manifest: Path, *extra: str):
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "slate_stage.tools.rig_assets",
            cmd,
            "--manifest",
            str(manifest),
            *extra,
        ],
        cwd=WORKTREE,
        capture_output=True,
        text=True,
    )


def test_clean_root_stages_only_with_the_explicit_watch_kit(tmp_path: Path):
    manifest, source, kit = _kit_manifest(tmp_path)
    dest = tmp_path / "staged"
    # clean checkout, kit missing / pointing at an empty dir: fails closed, names the flag
    for kit_arg in (tmp_path / "does-not-exist", tmp_path):
        bad = _rig_assets(
            "stage",
            manifest,
            "--source",
            str(source),
            "--watch-kit",
            str(kit_arg),
            "--dest",
            str(dest),
        )
        assert bad.returncode == 1 and "rig.json" in bad.stderr
        assert not dest.exists()  # nothing staged on a failed verify
    # the same --source with the one explicit kit flag stages everything, flattened
    ok = _rig_assets(
        "stage", manifest, "--source", str(source), "--watch-kit", str(kit), "--dest", str(dest)
    )
    assert ok.returncode == 0, ok.stderr
    assert (dest / "_test_card" / "rig.json").is_file() and (
        dest / "_test_card" / "tiny.png"
    ).is_file()


def test_a_root_that_is_never_supplied_is_an_error_not_a_skip():
    from slate_stage.rigs.manifest import load_manifest, verify

    raw = yaml.safe_load(MANIFEST.read_text(encoding="utf-8"))
    raw["files"][1]["root"] = "watch_kit"
    from slate_stage.rigs.manifest import RigManifest

    errors = verify(RigManifest.model_validate(raw), SOURCE)  # no roots mapping at all
    assert any("rig.json" in e and "--watch-kit" in e for e in errors)
    assert verify(load_manifest(MANIFEST), SOURCE) == []  # root-less manifests are unchanged


def test_manifest_source_paths_are_portable_no_dotdot():
    from pydantic import ValidationError

    from slate_stage.rigs.manifest import SourceFile, load_manifest

    with pytest.raises(ValidationError, match="no '..'"):
        SourceFile(path="../artifacts/x.png", sha256="a" * 64)
    with pytest.raises(ValidationError):
        SourceFile(path="/abs/x.png", sha256="a" * 64)
    for manifest_path in sorted((WORKTREE / "assets" / "rigs").glob("*/manifest.yaml")):
        manifest = load_manifest(manifest_path)  # the validator rejects any '..' path
        assert all(f.root in (None, "watch_kit") for f in manifest.files)


def test_committed_skull_manifest_needs_the_watch_kit_flag(tmp_path: Path):
    from slate_stage.rigs.manifest import load_manifest

    manifest = load_manifest(WORKTREE / "assets" / "rigs" / "skull_mk3" / "manifest.yaml")
    kit = {f.path for f in manifest.files if f.root == "watch_kit"}
    assert kit == {
        "station.json",
        "watch/angles.json",
        "watch/head.png",
        "watch/far_claw.png",
        "watch/near_claw.png",
        "watch/paper.png",
        "watch/body.png",
    }
    empty = tmp_path / "empty"
    empty.mkdir()
    result = _rig_assets(
        "verify",
        WORKTREE / "assets" / "rigs" / "skull_mk3" / "manifest.yaml",
        "--source",
        str(empty),
        "--watch-kit",
        str(empty),
    )
    assert result.returncode == 1
    assert result.stderr.count("missing source file") >= len(kit)  # each v7 file reported missing

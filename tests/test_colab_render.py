"""tools/colab_render.py own logic: argv, .bsite install, tar layout, checksum (no network)."""

from __future__ import annotations

import hashlib
import importlib.util
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "ss_colab_render", ROOT / "tools" / "colab_render.py"
)
cr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cr)

BLENDER = Path("/content/blender-5.3.1-linux-x64/blender")
REPO = Path("/content/slate-stage")


def test_no_inline_patching_or_pinned_commit_left():
    src = (ROOT / "tools" / "colab_render.py").read_text()
    assert "REPO_COMMIT" not in src and ".replace(" not in src and "write_text(src" not in src


def test_defaults():
    a = cr.build_parser().parse_args(["--scene", "scenes/x.yaml"])
    assert (a.profile, a.frames, a.ref) == ("show", 48, "main")
    assert a.resolution is None and a.start is None and a.performance is None


def test_shot_argv_full():
    argv = cr.shot_argv(
        BLENDER,
        REPO,
        "scenes/x.yaml",
        Path("/o"),
        "show",
        48,
        resolution="1920x1080",
        start=2.5,
        performance="scenes/x.perf.json",
    )
    assert argv[:5] == ["xvfb-run", "-a", "-s", "-screen 0 1920x1080x24", str(BLENDER)]
    tail = argv[argv.index("--") + 1 :]
    assert tail[:2] == [str(REPO / "scenes/x.yaml"), "/o"]
    assert tail[tail.index("--profile") + 1] == "show"
    assert tail[tail.index("--frames") + 1] == "48"
    assert tail[tail.index("--start") + 1] == "2.5"
    assert tail[tail.index("--performance") + 1] == str(REPO / "scenes/x.perf.json")
    assert tail[tail.index("--resolution") + 1] == "1920x1080"
    assert argv[argv.index("-P") + 1] == str(REPO / "blender" / "director.py")


def test_shot_argv_omits_unset_options():
    argv = cr.shot_argv(BLENDER, REPO, "s.yaml", Path("/o"), "preview", 3)
    for flag in ("--start", "--performance", "--resolution"):
        assert flag not in argv


def test_shot_env_points_at_bsite_and_nvidia_glx():
    env = cr.shot_env(REPO)
    assert env["SLATE_SITE_PACKAGES"] == str(REPO / ".bsite")
    assert env["__GLX_VENDOR_LIBRARY_NAME"] == "nvidia"


def test_bsite_install_command():
    cmd = cr.bsite_install_cmd(Path("/b/5.3/python/bin/python3.13"), REPO)
    assert cmd == [
        "/b/5.3/python/bin/python3.13",
        "-m",
        "pip",
        "install",
        "--target",
        str(REPO / ".bsite"),
        "PyYAML",
        "pydantic",
        "Pillow",
    ]


def test_tar_out_layout_root_pngs_no_dir_entries(tmp_path):
    out = tmp_path / "out"
    (out / "sub").mkdir(parents=True)
    for n in ("preview0002.png", "preview0001.png", "other.png"):
        (out / n).write_bytes(b"x")
    (out / "sub" / "preview0099.png").write_bytes(b"x")
    tar = tmp_path / "t" / "p.tar"
    assert cr.write_tar_out(out, tar) == ["preview0001.png", "preview0002.png"]
    with tarfile.open(tar) as tf:
        members = tf.getmembers()
    assert [m.name for m in members] == ["preview0001.png", "preview0002.png"]
    assert all(m.isfile() for m in members)


def test_tar_out_requires_frames(tmp_path):
    with pytest.raises(RuntimeError, match="no preview"):
        cr.write_tar_out(tmp_path, tmp_path / "x.tar")


def test_verify_sha256(tmp_path):
    f = tmp_path / cr.BLENDER_TAR
    f.write_bytes(b"blender")
    good = hashlib.sha256(b"blender").hexdigest()
    cr.verify_sha256(f, f"{good}  {cr.BLENDER_TAR}\n")
    with pytest.raises(RuntimeError, match="mismatch"):
        cr.verify_sha256(f, f"{'0' * 64}  {cr.BLENDER_TAR}\n")
    with pytest.raises(RuntimeError, match="No linux"):
        cr.verify_sha256(f, "abc  other.tar\n")


# --- round-2 review: modes, commit verification, gzip archive, frame freshness -------------


def test_synced_tree_is_used_only_with_scene(tmp_path):
    (tmp_path / "blender").mkdir()
    (tmp_path / "blender" / "director.py").write_text("")
    assert cr.synced_repo(tmp_path, "scenes/x.yaml") == tmp_path
    assert cr.synced_repo(tmp_path, None) is None  # benchmark mode clones
    assert cr.synced_repo(tmp_path / "empty", "scenes/x.yaml") is None


def test_commit_wins_over_ref_and_is_verified():
    args = cr.build_parser().parse_args(["--ref", "dev", "--commit", "abc1234"])
    assert cr.checkout_target(args) == "abc1234"
    assert cr.checkout_target(cr.build_parser().parse_args([])) == "main"
    cr.verify_commit("abc1234def", "abc1234")
    with pytest.raises(RuntimeError, match="expected commit"):
        cr.verify_commit("ffff000", "abc1234")
    with pytest.raises(RuntimeError, match="hex SHA"):
        cr.verify_commit("abc1234", "main; rm -rf")


def test_bench_argv_has_no_site_or_cache():
    argv = cr.bench_argv(Path("/b/blender"), Path("/r"), "eevee_fast", Path("/o"), 48)
    joined = " ".join(argv)
    assert "run_bench.py" in joined and "--frames" in argv and ".bsite" not in joined


def _frames(d, n, start=1):
    d.mkdir(parents=True, exist_ok=True)
    for i in range(start, n + 1):
        (d / f"preview{i:04d}.png").write_bytes(b"x")


def test_validate_frames_requires_complete_fresh_regular_sequence(tmp_path):
    import time

    since = time.time() - 5
    _frames(tmp_path, 3)
    assert len(cr.validate_frames(tmp_path, 3, since)) == 3
    with pytest.raises(RuntimeError, match="missing"):
        cr.validate_frames(tmp_path, 4, since)
    with pytest.raises(RuntimeError, match="extra"):
        cr.validate_frames(tmp_path, 2, since)
    with pytest.raises(RuntimeError, match="stale"):
        cr.validate_frames(tmp_path, 3, time.time() + 100)
    with pytest.raises(RuntimeError, match="positive"):
        cr.validate_frames(tmp_path, 0, since)
    (tmp_path / "preview0002.png").unlink()
    (tmp_path / "preview0002.png").symlink_to(tmp_path / "preview0001.png")
    with pytest.raises(RuntimeError, match="non-regular"):
        cr.validate_frames(tmp_path, 3, since)


def test_tar_out_is_gzip_flat_regular_frames(tmp_path):
    import tarfile

    _frames(tmp_path, 2)
    out = tmp_path / "o" / "frames.tar.gz"
    assert cr.write_tar_out(tmp_path, out) == ["preview0001.png", "preview0002.png"]
    with tarfile.open(out, "r:gz") as tf:
        assert tf.getnames() == ["preview0001.png", "preview0002.png"]
    empty = tmp_path / "e"
    empty.mkdir()
    with pytest.raises(RuntimeError, match="no preview"):
        cr.write_tar_out(empty, tmp_path / "x.tar.gz")


def test_clean_stale_frames(tmp_path):
    _frames(tmp_path, 2)
    cr.clean_stale_frames(tmp_path)
    assert not list(tmp_path.glob("preview*.png"))

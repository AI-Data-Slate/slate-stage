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
    for n in ("preview_02.png", "preview_01.png", "other.png"):
        (out / n).write_bytes(b"x")
    (out / "sub" / "preview_99.png").write_bytes(b"x")
    tar = tmp_path / "t" / "p.tar"
    assert cr.write_tar_out(out, tar) == ["preview_01.png", "preview_02.png"]
    with tarfile.open(tar) as tf:
        members = tf.getmembers()
    assert [m.name for m in members] == ["preview_01.png", "preview_02.png"]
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

"""blender/post_check.py: scene/out are made absolute (Blender cwd differs on gaming)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("ss_post_check", ROOT / "blender" / "post_check.py")
pc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pc)


def test_resolve_args_makes_paths_absolute(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    scene, out = pc.resolve_args(["scenes/x.yaml", "out/pc"])
    assert scene == tmp_path / "scenes" / "x.yaml" and scene.is_absolute()
    assert out == tmp_path / "out" / "pc" and out.is_absolute()


def test_resolve_args_wrong_arity():
    assert pc.resolve_args([]) is None
    assert pc.resolve_args(["a"]) is None
    assert pc.resolve_args(["a", "b", "c"]) is None


def test_director_argv_is_show_one_frame(tmp_path):
    argv = pc.director_argv(tmp_path / "s.yaml", tmp_path / "o")
    assert argv[:2] == ["blender", "--"]
    assert argv[2:4] == [str(tmp_path / "s.yaml"), str(tmp_path / "o")]
    assert argv[argv.index("--profile") + 1] == "show"
    assert argv[argv.index("--frames") + 1] == "1"
    assert "--hide-cast" in argv and "960x540" in argv

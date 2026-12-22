"""A rigged actor whose bake raises must fail the render, never become ``Proxy_*`` slabs."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender"))

REPO = Path(__file__).resolve().parents[1]


class Broken:
    @staticmethod
    def bake(*args, **kwargs):
        raise RuntimeError("rig bake exploded")


@pytest.fixture
def proxies(monkeypatch: pytest.MonkeyPatch) -> list:
    global ops_perform, poses
    ops_perform = importlib.import_module("ops_perform")
    poses = importlib.import_module("rigs.poses")
    monkeypatch.setitem(sys.modules, "ops_perform", ops_perform)
    made: list = []
    monkeypatch.setattr(ops_perform, "HAS_BPY", True)
    monkeypatch.setattr(ops_perform, "load_rig_module", lambda rig_ref: Broken)
    monkeypatch.setattr(
        ops_perform, "create_proxies", lambda obj, actor_id, ch: made.append(actor_id) or {}
    )
    monkeypatch.setattr(ops_perform, "bake_actor_action", lambda *args: None)
    return made


def _perf():
    return ops_perform.Performance(fps=24, actors={"nine": {"push": [(0, 1.0), (1, 1.02)]}})


def _bake_performance(tmp_path: Path, **kwargs):
    return ops_perform.bake_performance(
        {"nine": {"slate_rig": "skull_mk3"}}, tmp_path / "p.json", 0, 2, perf=_perf(), **kwargs
    )


def _director(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **kwargs):
    """``director_bake_and_export`` up to the pose layer: the path a real render takes."""

    class Exported(Exception):
        pass

    def stop(repo_root):
        raise Exported

    monkeypatch.setattr(poses, "bake_pose_actions", stop)
    plan = {("nine", "push"): [(0, 1.0), (1, 1.02)]}
    monkeypatch.setattr(ops_perform, "build_bake_plan", lambda *args: plan)
    monkeypatch.setattr(poses, "layered_performance_plan", lambda full, *a, **k: full)
    monkeypatch.setattr(poses, "history_flush_frames", lambda *a, **k: set())
    with pytest.raises(Exported):
        poses.director_bake_and_export(
            tmp_path, None, {"nine": {"slate_rig": "skull_mk3"}}, 24, 0, 2, 0.0,
            None, tmp_path / "p.json", _perf(), 1, REPO, **kwargs,
        )  # fmt: skip


def test_bake_performance_raises_instead_of_building_proxies(proxies, tmp_path: Path):
    with pytest.raises(RuntimeError, match="skull_mk3.*rig bake exploded"):
        _bake_performance(tmp_path)
    assert proxies == []


def test_director_bake_raises_instead_of_building_proxies(
    proxies, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    with pytest.raises(RuntimeError, match="skull_mk3.*rig bake exploded"):
        _director(tmp_path, monkeypatch)
    assert proxies == []


@pytest.mark.parametrize("module", [None, object()])
def test_rigged_actor_without_a_bake_also_fails(
    proxies, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, module
):
    monkeypatch.setattr(ops_perform, "load_rig_module", lambda rig_ref: module)
    with pytest.raises(RuntimeError, match="bake"):
        _bake_performance(tmp_path)
    assert proxies == []


def test_draft_opt_in_keeps_proxies(proxies, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    assert _bake_performance(tmp_path, allow_placeholder_rigs=True) == 1
    _director(tmp_path, monkeypatch, allow_placeholder_rigs=True)
    assert proxies == ["nine", "nine"]

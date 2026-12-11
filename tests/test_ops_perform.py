"""Blender-free tests for the performance bake module.

bpy is mocked/absent in pytest; only the pure resolution, loading, channel
sampling and plan-building helpers are tested here. The actual keyframe
insertion is exercised by CI's blender-smoke job and the mbp preview.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

REPO = Path(__file__).parent.parent


@pytest.fixture(scope="module")
def ops():
    path = REPO / "blender" / "ops_perform.py"
    spec = importlib.util.spec_from_file_location("ops_perform", path)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[spec.name] = module  # dataclass needs the module registered
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


def test_ops_perform_imports_without_bpy(ops):
    assert ops.HAS_BPY is False


def test_resolve_performance_next_to_cues(tmp_path, ops):
    cues = tmp_path / "cues.json"
    cues.write_text("{}", encoding="utf-8")
    perf = tmp_path / "performance.json"
    perf.write_text("{}", encoding="utf-8")
    assert ops.resolve_performance_path(None, cues) == perf
    assert ops.resolve_performance_path(None, None) is None


def test_resolve_performance_explicit(tmp_path, ops):
    explicit = tmp_path / "custom.json"
    resolved = ops.resolve_performance_path(explicit, tmp_path / "cues.json")
    assert resolved == explicit


def test_load_performance_rejects_bad_version(tmp_path, ops):
    bad = tmp_path / "performance.json"
    bad.write_text('{"version": 9, "fps": 24, "actors": {}}', encoding="utf-8")
    with pytest.raises(ValueError, match="version"):
        ops.load_performance(bad)


def test_load_performance_normalises_curves(tmp_path, ops):
    data = {
        "version": 1,
        "fps": 24,
        "actors": {"nine": {"jaw": [[3, 0.5], [7, 1.0]]}},
    }
    path = tmp_path / "performance.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    perf = ops.load_performance(path)
    assert perf.fps == 24
    assert perf.actors["nine"]["jaw"] == [(3, 0.5), (7, 1.0)]


def test_channel_value_at_and_held_between_keys(ops):
    keys = [(3, 0.0), (7, 1.0), (11, 0.0)]
    assert ops.channel_value_at(keys, 1) == 0.0  # before first key
    assert ops.channel_value_at(keys, 5) == 0.5  # linear between keys
    assert ops.channel_value_at(keys, 7) == 1.0
    assert ops.channel_value_at(keys, 20) == 0.0  # after last key


def test_bake_plan_filters_frame_window(ops, monkeypatch):
    perf = ops.Performance(
        fps=24,
        actors={
            "nine": {"jaw": [(20, 1.0), (30, 0.0), (900, 1.0)]},
            "ferrum": {"grille": [(25, 0.5)]},
        },
    )
    plan = ops.build_bake_plan(perf, start_frame=20, frame_count=36)
    nine = {c: v for (a, c), v in plan.items() if a == "nine"}
    assert nine["jaw"][0] == (1, 1.0)  # frame 20 -> render frame 1
    assert dict(nine["jaw"])[11] == 0.0  # frame 30 -> render frame 11
    assert len(nine["jaw"]) == 36  # one baked key per rendered frame
    assert all(f <= 36 for f, _ in nine["jaw"])
    ferrum = {c: v for (a, c), v in plan.items() if a == "ferrum"}
    assert dict(ferrum["grille"])[6] == 0.5  # frame 25 -> render frame 6
    assert ferrum["grille"][0] == (1, 0.0)  # held before the first key
    assert ferrum["grille"][-1] == (36, 0.5)  # held after the last key


def test_proxy_plan_for_known_actors(ops):
    proxies = ops.proxy_plan({"nine", "ferrum", "unknown"})
    assert proxies["nine"] == ["jaw", "push"]
    assert proxies["ferrum"] == ["grille", "head_lift"]
    assert "unknown" not in proxies

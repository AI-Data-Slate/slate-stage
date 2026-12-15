"""bench/run_bench.py --frames plumbing, with a stubbed bpy."""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path

import pytest

BENCH = Path(__file__).resolve().parents[1] / "bench"


@pytest.fixture
def rb(monkeypatch, tmp_path):
    state = {"frames_dir": None, "n": 0}

    def render(animation=True):
        for i in range(state["n"]):
            (state["frames_dir"] / f"frame{i + 1:04d}.png").write_bytes(b"x")

    bpy = types.ModuleType("bpy")
    bpy.context = types.SimpleNamespace(scene=types.SimpleNamespace(render=types.SimpleNamespace()))
    bpy.ops = types.SimpleNamespace(render=types.SimpleNamespace(render=render))
    monkeypatch.setitem(sys.modules, "bpy", bpy)
    monkeypatch.syspath_prepend(str(BENCH))
    sys.modules.pop("run_bench", None)
    sys.modules.pop("bench_scene", None)
    mod = importlib.import_module("run_bench")
    monkeypatch.setattr(
        mod.bench_scene, "build", lambda p, n=6: {"backend": "T", "device": "d", "blender": "5.3.1"}
    )

    def go(count):
        state["n"] = count
        out = tmp_path / f"run{count}-{len(list(tmp_path.iterdir()))}"
        state["frames_dir"] = out / "out" / "h" / "p"
        state["frames_dir"].mkdir(parents=True, exist_ok=True)
        ticks = iter([0.0, 96.0])
        monkeypatch.setattr(mod.time, "perf_counter", lambda: next(ticks))
        return mod.measure("h", "p", out)

    mod.go = go
    yield mod
    sys.modules.pop("run_bench", None)
    sys.modules.pop("bench_scene", None)


def test_default_is_48(rb, monkeypatch):
    monkeypatch.delenv("SLATE_BENCH_FRAMES", raising=False)
    assert rb.FRAMES == 48 and rb.expected_frames() == 48
    rec = rb.go(48)
    assert rec["frames"] == 48
    assert rec["sec_per_frame"] == 2.0  # 96 s / 48 frames


def test_env_changes_expected_count_and_spf(rb, monkeypatch):
    monkeypatch.setenv("SLATE_BENCH_FRAMES", "8")
    rec = rb.go(8)
    assert rec["frames"] == 8 and rec["sec_per_frame"] == 12.0  # 96 s / 8 frames
    with pytest.raises(RuntimeError, match="expected frame0001..frame0008"):
        rb.go(4)


def test_main_frames_flag_sets_env(rb, monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(
        rb,
        "measure",
        lambda host, profile, out, lights=None: seen.update(
            env=__import__("os").environ.get("SLATE_BENCH_FRAMES")
        ),
    )
    monkeypatch.delenv("SLATE_BENCH_FRAMES", raising=False)
    monkeypatch.setattr(
        sys,
        "argv",
        ["x", "--", "--host", "h", "--profile", "p", "--out", str(tmp_path), "--frames", "8"],
    )
    rb.main()
    assert seen["env"] == "8"
    monkeypatch.setattr(
        sys, "argv", ["x", "--", "--host", "h", "--profile", "p", "--out", str(tmp_path)]
    )
    rb.main()
    assert seen["env"] == "48"

"""TDD RED: bake_performance skips proxies for rigged actors and maps frames."""

from __future__ import annotations

import sys
from pathlib import Path

WORKTREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKTREE / "blender"))


def test_bake_performance_skips_proxies_when_rig_dispatches(monkeypatch, tmp_path: Path):
    """Rigged actors get rig bake only; perf_<channel> keys still happen."""
    import ops_perform

    proxy_calls: list = []
    bake_calls: list = []
    rig_calls: list = []

    monkeypatch.setattr(ops_perform, "HAS_BPY", True)
    monkeypatch.setattr(
        ops_perform,
        "create_proxies",
        lambda obj, actor_id, channels: proxy_calls.append((actor_id, channels)) or {},
    )
    monkeypatch.setattr(
        ops_perform,
        "bake_actor_action",
        lambda obj, actor_id, plan, proxies, start: bake_calls.append(
            (actor_id, plan, proxies, start)
        ),
    )
    monkeypatch.setattr(
        ops_perform,
        "dispatch_rig_bake",
        lambda obj, rig_ref, plan, start, draft: rig_calls.append((rig_ref, plan, start)) or True,
    )
    perf_path = tmp_path / "performance.json"
    perf_path.write_text("{}")
    perf = ops_perform.Performance(fps=24, actors={"ferrum": {"grille": [(10, 0.25), (11, 0.75)]}})
    actor = {"slate_rig": "adept_v3"}

    assert (
        ops_perform.bake_performance(
            {"ferrum": actor}, perf_path, start_frame=10, frame_count=2, perf=perf
        )
        == 1
    )
    assert len(rig_calls) == 1
    assert rig_calls[0][2] == 10
    assert proxy_calls == []
    assert bake_calls[0][2] == {}
    # perf_<channel> props are keyed for every actor, rigged or not.
    assert bake_calls[0][1]["grille"] == [(10, 0.25), (11, 0.75)]


def test_rig_bake_keys_video_frames_inside_rendered_range(monkeypatch):
    """The fixture rig must map video frame 10 at start=10 to render frame 1."""
    from rigs import _test_card

    class FakeObj:
        def __init__(self):
            self.location = type("Loc", (), {"z": 0.0})()
            self.keys: list = []

        def keyframe_insert(self, data_path, frame):
            self.keys.append((data_path, frame))

    obj = FakeObj()
    _test_card.bake(obj, {"grille": [(10, 0.25), (12, 0.75)]}, start_frame=10)
    assert obj.keys == [("location", 1), ("location", 3)]
    assert obj.location.z == 0.75

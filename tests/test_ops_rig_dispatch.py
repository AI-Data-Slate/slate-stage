"""TDD RED: ops_perform rig dispatch and the rig bake frame mapping."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

WORKTREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKTREE / "blender"))


def test_dispatch_to_rig_bake_when_actor_carries_slate_rig(monkeypatch: pytest.MonkeyPatch):
    import ops_perform
    from rigs import _test_card

    calls: list[tuple] = []
    monkeypatch.setattr(_test_card, "bake", lambda *args: calls.append(args))
    monkeypatch.setattr(ops_perform, "load_rig_module", lambda rig_ref: _test_card)

    class FakeObj(dict):
        pass

    actor = FakeObj(slate_rig="_test_card")
    plan = {"grille": [(10, 0.25)]}
    assert ops_perform.dispatch_rig_bake(actor, "_test_card", plan, start_frame=10) is True
    assert calls == [(actor, plan, 10)]


def test_dispatch_returns_false_without_slate_rig():
    import ops_perform

    class FakeObj(dict):
        pass

    assert ops_perform.dispatch_rig_bake(FakeObj(), "adept_v3", {}, 0) is False


def test_dispatch_raises_on_broken_rig_module(monkeypatch: pytest.MonkeyPatch):
    import ops_perform

    class FakeObj(dict):
        pass

    class Broken:
        @staticmethod
        def bake(*args, **kwargs):
            raise RuntimeError("rig bake exploded")

    monkeypatch.setattr(ops_perform, "load_rig_module", lambda rig_ref: Broken)
    with pytest.raises(RuntimeError, match="rig bake exploded"):
        ops_perform.dispatch_rig_bake(FakeObj(slate_rig="broken"), "broken", {}, 0)

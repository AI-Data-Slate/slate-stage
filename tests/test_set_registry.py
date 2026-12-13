"""Set registry: resolution, fallback, hook order and --hide-cast, without importing bpy."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

WORKTREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKTREE / "blender"))

from sets import registry  # noqa: E402

LAYERS = ("wall", "housing", "candles", "foreground")


class Setup:
    def __init__(self, set_ref: str | None):
        self.set_ref = set_ref


def _stage(art_root: Path) -> Path:
    base = art_root / "reliquary_v1"
    (base / "layers").mkdir(parents=True)
    (base / "plate.png").write_bytes(b"x")
    for name in LAYERS:
        (base / "layers" / f"{name}.png").write_bytes(b"x")
    return art_root


def _module(monkeypatch: pytest.MonkeyPatch, name: str, build) -> None:
    mod = types.ModuleType(name)
    mod.build = build
    monkeypatch.setitem(sys.modules, name, mod)


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch):
    log: list[tuple[str, dict]] = []
    root = object()

    def builder(ctx):
        assert "root" not in ctx  # the registry creates ctx without root
        log.append(("reliquary", dict(ctx)))
        return root

    _module(monkeypatch, "sets.reliquary", builder)
    for hook in ("atmosphere", "crt_glass", "post"):
        _module(monkeypatch, f"sets.{hook}", lambda ctx, hook=hook: log.append((hook, ctx)))
    log.append(("root", {"root": root}))
    return log


def test_hooks_are_the_contracted_lazy_names():
    assert registry.HOOKS == ("atmosphere", "crt_glass", "post")


def test_unknown_set_ref_or_no_setup_builds_nothing(calls, tmp_path: Path):
    opts = {"art_root": _stage(tmp_path)}
    assert registry.build_set(None, Setup("reliquary_table_left"), WORKTREE, None, opts) is None
    assert registry.build_set(None, None, WORKTREE, None, opts) is None
    assert [name for name, _ in calls] == ["root"]


def test_missing_staged_art_logs_one_line_and_builds_nothing(calls, tmp_path: Path, capsys):
    opts = {"art_root": tmp_path / "empty"}
    assert registry.build_set(None, Setup("reliquary_v1"), WORKTREE, None, opts) is None
    out = capsys.readouterr().out.strip().splitlines()
    assert len(out) == 1 and "no set built" in out[0]
    assert [name for name, _ in calls] == ["root"]


def test_builds_the_root_then_hooks_in_order_with_the_contract_ctx(calls, tmp_path: Path):
    art = _stage(tmp_path)
    opts = {"frame_count": 5, "fps": 24, "start_s": 1.5, "art_root": art}
    setup = Setup("reliquary_v1")
    root = registry.build_set("SCENE", setup, WORKTREE, "show", opts)
    assert root is calls[0][1]["root"]
    names = [name for name, _ in calls[1:]]
    assert names == ["reliquary", "atmosphere", "crt_glass", "post"]
    ctx = calls[-1][1]
    assert ctx["root"] is root
    assert ctx["scene"] == "SCENE" and ctx["setup"] is setup
    assert ctx["repo_root"] == WORKTREE and ctx["art_root"] == art and ctx["profile"] == "show"
    assert (ctx["frame_count"], ctx["fps"], ctx["start_s"]) == (5, 24, 1.5)
    assert ctx["opts"]["lights"] == 12


def test_opts_lights_is_not_overridden(calls, tmp_path: Path):
    opts = {"art_root": _stage(tmp_path), "lights": 4}
    registry.build_set(None, Setup("reliquary_v1"), WORKTREE, "show", opts)
    assert calls[-1][1]["opts"]["lights"] == 4


@pytest.mark.parametrize("profile", [None, "preview"])
def test_post_runs_only_for_show_and_hero(calls, tmp_path: Path, profile):
    opts = {"art_root": _stage(tmp_path)}
    registry.build_set(None, Setup("reliquary_v1"), WORKTREE, profile, opts)
    assert "post" not in [name for name, _ in calls]
    assert "crt_glass" in [name for name, _ in calls]


def test_a_hook_module_that_does_not_exist_is_skipped(
    calls, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(registry, "HOOKS", ("atmosphere", "no_such_hook", "post"))
    root = registry.build_set(
        None, Setup("reliquary_v1"), WORKTREE, "hero", {"art_root": _stage(tmp_path)}
    )
    assert root is not None
    assert [name for name, _ in calls[1:]] == ["reliquary", "atmosphere", "post"]


def test_a_builder_without_a_root_builds_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _module(monkeypatch, "sets.reliquary", lambda ctx: None)
    opts = {"art_root": _stage(tmp_path)}
    assert registry.build_set(None, Setup("reliquary_v1"), WORKTREE, None, opts) is None


class Obj:
    def __init__(self, children=()):
        self.hide_render = False
        self.children_recursive = list(children)


def test_hide_cast_hides_roots_children_and_placeholder_labels():
    child, grandchild = Obj(), Obj()
    rig = Obj([child, grandchild])
    placeholder = Obj()
    label = Obj()
    bystander = Obj()
    actors = {"nine": rig, "ferrum": placeholder}
    registry.hide_cast(actors, {"Actor_ferrum_label": label, "Other": bystander})
    assert all(o.hide_render for o in (rig, child, grandchild, placeholder, label))
    assert bystander.hide_render is False


def _names(calls):
    return [name for name, _ in calls[1:]]


def test_hooks_off_runs_the_builder_only_and_logs(
    calls, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
):
    monkeypatch.setenv("SLATE_SET_HOOKS", "off")
    opts = {"art_root": _stage(tmp_path)}
    root = registry.build_set(None, Setup("reliquary_v1"), WORKTREE, "show", opts)
    assert root is calls[0][1]["root"]
    assert _names(calls) == ["reliquary"]
    assert "[sets] hooks off (SLATE_SET_HOOKS=off)" in capsys.readouterr().out.splitlines()


@pytest.mark.parametrize("value", [None, ""])
def test_hooks_unset_or_empty_run_in_order(
    calls, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value
):
    if value is None:
        monkeypatch.delenv("SLATE_SET_HOOKS", raising=False)
    else:
        monkeypatch.setenv("SLATE_SET_HOOKS", value)
    opts = {"art_root": _stage(tmp_path)}
    registry.build_set(None, Setup("reliquary_v1"), WORKTREE, "show", opts)
    assert _names(calls) == ["reliquary", "atmosphere", "crt_glass", "post"]


def test_hooks_bad_value_raises_before_the_builder(
    calls, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("SLATE_SET_HOOKS", "banana")
    opts = {"art_root": _stage(tmp_path)}
    with pytest.raises(ValueError, match="banana"):
        registry.build_set(None, Setup("reliquary_v1"), WORKTREE, "show", opts)
    assert _names(calls) == []


@pytest.mark.parametrize("value", ["off", "banana", ""])
def test_no_set_is_not_affected_by_the_variable(
    calls, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value, capsys
):
    monkeypatch.setenv("SLATE_SET_HOOKS", value)
    opts = {"art_root": _stage(tmp_path)}
    assert registry.build_set(None, Setup("reliquary_table_left"), WORKTREE, None, opts) is None
    assert registry.build_set(None, None, WORKTREE, None, opts) is None
    assert "hooks off" not in capsys.readouterr().out

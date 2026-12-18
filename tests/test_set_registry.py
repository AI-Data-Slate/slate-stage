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


# --- crt_glass.resolve_glass_png + glass_ref forwarding (SS-SLICE.1a) ---------------------


def _crt_glass():
    from sets import crt_glass

    return crt_glass


def _png(root: Path, rel: Path) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"png")
    return path


def test_resolve_glass_png_defaults_to_the_committed_still(tmp_path: Path):
    glass = _crt_glass()
    still = _png(tmp_path, glass.STILL)
    assert glass.resolve_glass_png({"repo_root": tmp_path, "opts": {}}) == still


def test_resolve_glass_png_without_a_still_logs_and_returns_none(tmp_path: Path, capsys):
    glass = _crt_glass()
    assert glass.resolve_glass_png({"repo_root": tmp_path}) is None
    assert "no glass built" in capsys.readouterr().out


def test_resolve_glass_png_uses_an_explicit_relative_opts_ref(tmp_path: Path):
    glass = _crt_glass()
    shot = _png(tmp_path, Path("cache/slice_glass/shot2_amber.png"))
    ctx = {"repo_root": tmp_path, "opts": {"glass_ref": "cache/slice_glass/shot2_amber.png"}}
    assert glass.resolve_glass_png(ctx) == shot


def test_resolve_glass_png_uses_the_setup_glass_ref_and_absolute_paths(tmp_path: Path):
    glass = _crt_glass()
    shot = _png(tmp_path, Path("elsewhere/shot.png"))
    setup = types.SimpleNamespace(glass_ref=str(shot))
    assert glass.resolve_glass_png({"repo_root": tmp_path / "other", "setup": setup}) == shot


def test_resolve_glass_png_opts_ref_wins_over_the_setup_ref(tmp_path: Path):
    glass = _crt_glass()
    a = _png(tmp_path, Path("a.png"))
    _png(tmp_path, Path("b.png"))
    ctx = {
        "repo_root": tmp_path,
        "opts": {"glass_ref": "a.png"},
        "setup": types.SimpleNamespace(glass_ref="b.png"),
    }
    assert glass.resolve_glass_png(ctx) == a


def test_resolve_glass_png_missing_explicit_ref_does_not_fall_back_to_the_still(
    tmp_path: Path, capsys
):
    glass = _crt_glass()
    _png(tmp_path, glass.STILL)  # the default still exists but must not mask the broken ref
    ctx = {"repo_root": tmp_path, "opts": {"glass_ref": "cache/missing.png"}}
    assert glass.resolve_glass_png(ctx) is None
    out = capsys.readouterr().out
    assert "no glass built" in out and "missing.png" in out


def test_build_set_forwards_the_setup_glass_ref_to_the_hooks(calls, tmp_path: Path):
    art = _stage(tmp_path / "art")
    setup = Setup("reliquary_v1")
    setup.glass_ref = "cache/slice_glass/shot5_green.png"
    registry.build_set(None, setup, tmp_path, "preview", {"art_root": art})
    ctx = dict(calls)["crt_glass"]
    assert ctx["setup"].glass_ref == "cache/slice_glass/shot5_green.png"


def test_build_set_forwards_an_opts_glass_ref(calls, tmp_path: Path):
    art = _stage(tmp_path / "art")
    registry.build_set(
        None, Setup("reliquary_v1"), tmp_path, "preview", {"art_root": art, "glass_ref": "g.png"}
    )
    assert dict(calls)["crt_glass"]["opts"]["glass_ref"] == "g.png"


# --- procedural Mechanicus screen sets ----------------------------------------------------

PROCEDURAL = ("mechanicus_screen_v1", "mechanicus_screen_compact_v1")


@pytest.fixture
def procedural_calls(monkeypatch: pytest.MonkeyPatch):
    log: list[tuple[str, dict]] = []
    root = object()

    def builder(ctx):
        log.append(("mechanicus_screen", dict(ctx)))
        return root

    _module(monkeypatch, "sets.mechanicus_screen", builder)
    for hook in ("atmosphere", "crt_glass", "post"):
        _module(monkeypatch, f"sets.{hook}", lambda ctx, hook=hook: log.append((hook, ctx)))
    return log, root


def test_procedural_sets_are_registered_and_flagged():
    assert frozenset(PROCEDURAL) == registry.PROCEDURAL_SETS
    for set_ref in PROCEDURAL:
        assert registry.BUILDER_BY_SET[set_ref] == "sets.mechanicus_screen"
    for set_ref in ("reliquary_v1", "reliquary_portrait_v1", "primus_math_v1"):
        assert set_ref not in registry.PROCEDURAL_SETS


@pytest.mark.parametrize("set_ref", PROCEDURAL)
def test_procedural_set_builds_without_any_staged_art(procedural_calls, tmp_path: Path, set_ref):
    log, root = procedural_calls
    opts = {"art_root": tmp_path / "no_art_here"}
    assert registry.build_set(None, Setup(set_ref), WORKTREE, "preview", opts) is root
    assert [name for name, _ in log] == ["mechanicus_screen"]
    ctx = log[0][1]
    assert ctx["set_ref"] == set_ref and ctx["profile"] == "preview"


@pytest.mark.parametrize("set_ref", PROCEDURAL)
def test_procedural_set_never_reads_a_manifest(
    procedural_calls, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, set_ref
):
    def boom(*args, **kwargs):
        raise AssertionError("procedural sets must not touch the staged-art manifest")

    monkeypatch.setattr(registry, "load_manifest", boom)
    monkeypatch.setattr(registry, "_staged_art", boom)
    assert registry.build_set(None, Setup(set_ref), WORKTREE, None, {}) is not None


@pytest.mark.parametrize("set_ref", PROCEDURAL)
@pytest.mark.parametrize(
    ("profile", "expected"),
    [
        (None, ["mechanicus_screen"]),
        ("preview", ["mechanicus_screen"]),
        ("show", ["mechanicus_screen", "post"]),
        ("hero", ["mechanicus_screen", "post"]),
    ],
)
def test_procedural_set_skips_raster_hooks_but_keeps_post(
    procedural_calls, tmp_path: Path, set_ref, profile, expected
):
    log, _ = procedural_calls
    registry.build_set(None, Setup(set_ref), WORKTREE, profile, {"art_root": tmp_path})
    assert [name for name, _ in log] == expected


def test_procedural_set_with_hooks_off_runs_only_the_builder(
    procedural_calls, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("SLATE_SET_HOOKS", "off")
    log, root = procedural_calls
    assert registry.build_set(None, Setup(PROCEDURAL[0]), WORKTREE, "show", {}) is root
    assert [name for name, _ in log] == ["mechanicus_screen"]


def test_procedural_builder_without_a_root_builds_nothing(monkeypatch: pytest.MonkeyPatch):
    _module(monkeypatch, "sets.mechanicus_screen", lambda ctx: None)
    assert registry.build_set(None, Setup(PROCEDURAL[0]), WORKTREE, None, {}) is None


def test_raster_sets_still_require_staged_art_and_keep_their_hooks(calls, tmp_path: Path):
    for set_ref in ("reliquary_v1",):
        assert (
            registry.build_set(None, Setup(set_ref), WORKTREE, "show", {"art_root": tmp_path})
            is None
        )
    registry.build_set(
        None, Setup("reliquary_v1"), WORKTREE, "show", {"art_root": _stage(tmp_path / "a")}
    )
    assert [name for name, _ in calls[1:]] == ["reliquary", "atmosphere", "crt_glass", "post"]

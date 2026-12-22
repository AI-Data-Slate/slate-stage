"""Set registry: ``build_set`` is the director's single entry point.

Importing this module does not import bpy. ``build_set`` returns the set root
object, or ``None`` (today's behaviour) for an unknown ``set_ref``, a missing
setup or staged art that is not there; the missing-art case logs one line.
Hooks are separate modules added by later tickets: they are imported lazily
and skipped when the module does not exist.
"""

from __future__ import annotations

import importlib
import os
from pathlib import Path

from slate_stage.sets.manifest import DEFAULT_ART_ROOT, load_manifest, manifest_path, staged_missing

BUILDER_BY_SET: dict[str, str] = {
    "reliquary_v1": "sets.reliquary",
    "reliquary_portrait_v1": "sets.reliquary_portrait",
    "primus_math_v1": "sets.primus",
    "primus_math_v2": "sets.primus",
    "mechanicus_screen_v1": "sets.mechanicus_screen",
    "mechanicus_screen_compact_v1": "sets.mechanicus_screen",
    "reliquary_mechanicus_v1": "sets.reliquary_mechanicus",
}
# Sets built from code alone: no staged raster plates, and no raster-only hooks.
PROCEDURAL_SETS: frozenset[str] = frozenset(
    {"mechanicus_screen_v1", "mechanicus_screen_compact_v1"}
)
PROCEDURAL_SKIPPED_HOOKS = ("atmosphere", "crt_glass")
# Sets that reuse another set's staged art (manifest, layers, flames) instead of their own.
ART_REF_BY_SET: dict[str, str] = {
    "reliquary_portrait_v1": "reliquary_v1",
    "reliquary_mechanicus_v1": "reliquary_v1",
}
# Hooks a set skips on top of the procedural ones: ``reliquary_mechanicus_v1`` draws its own 3D
# CRT, so the flat painted-bezel glass plane must not be added.
SKIPPED_HOOKS_BY_SET: dict[str, tuple[str, ...]] = {"reliquary_mechanicus_v1": ("crt_glass",)}
HOOKS = ("atmosphere", "crt_glass", "post")
POST_PROFILES = ("show", "hero")
DEFAULT_LIGHTS = 12


def _log(message: str) -> None:
    print(f"[sets] no set built: {message}")


def _staged_art(set_ref: str, repo_root: Path, art_root: Path) -> bool:
    try:
        manifest = load_manifest(manifest_path(set_ref))
    except (OSError, ValueError) as exc:
        _log(f"manifest for {set_ref!r} unreadable ({exc})")
        return False
    missing = staged_missing(art_root, manifest)
    if missing:
        _log(f"staged art for {set_ref!r} missing under {art_root} ({', '.join(missing)})")
        return False
    return True


def _load_hook(name: str):
    module_name = f"sets.{name}"
    try:
        return importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name == module_name:
            return None
        raise


def _hooks_enabled() -> bool:
    """Read ``SLATE_SET_HOOKS`` now: unset/empty runs the hooks, ``off`` skips them."""
    value = os.environ.get("SLATE_SET_HOOKS", "")
    if value in ("", "off"):
        return value == ""
    raise ValueError(f"SLATE_SET_HOOKS={value!r}: expected 'off' or unset")


def build_set(scene_model, setup, repo_root, profile, opts):
    """Build the set of ``setup`` and run its hooks; None means no set."""
    if setup is None or setup.set_ref not in BUILDER_BY_SET:
        return None
    hooks_on = _hooks_enabled()
    repo_root = Path(repo_root)
    opts = dict(opts or {})
    art_root = Path(opts.get("art_root") or DEFAULT_ART_ROOT)
    art_ref = ART_REF_BY_SET.get(setup.set_ref, setup.set_ref)
    procedural = setup.set_ref in PROCEDURAL_SETS
    if not procedural and not _staged_art(art_ref, repo_root, art_root):
        return None
    opts.setdefault("lights", DEFAULT_LIGHTS)
    ctx = {
        "scene": scene_model,
        "setup": setup,
        "repo_root": repo_root,
        "art_root": art_root,
        "art_ref": art_ref,
        "set_ref": setup.set_ref,
        "profile": profile,
        "opts": opts,
        "frame_count": opts.get("frame_count", 1),
        "fps": opts.get("fps", 24),
        "start_s": opts.get("start_s", 0.0),
    }
    root = importlib.import_module(BUILDER_BY_SET[setup.set_ref]).build(ctx)
    if root is None:
        _log(f"builder for {setup.set_ref!r} returned no root")
        return None
    ctx["root"] = root
    if not hooks_on:
        print("[sets] hooks off (SLATE_SET_HOOKS=off)")
        return root
    for name in HOOKS:
        if name == "post" and profile not in POST_PROFILES:
            continue
        if procedural and name in PROCEDURAL_SKIPPED_HOOKS:
            continue
        if name in SKIPPED_HOOKS_BY_SET.get(setup.set_ref, ()):
            continue
        hook = _load_hook(name)
        if hook is not None:
            hook.build(ctx)
    return root


def should_hide_cast(setup) -> bool:
    """A standalone procedural view-screen setup (no cast marks) never shows the host cards."""
    return setup is not None and setup.set_ref in PROCEDURAL_SETS and not setup.cast_marks


def hide_cast(actor_objects, objects_by_name) -> None:
    """Set ``hide_render`` on every actor root, its children and its placeholder label."""
    for actor_id, root in actor_objects.items():
        targets = [root, *getattr(root, "children_recursive", [])]
        targets.append(objects_by_name.get(f"Actor_{actor_id}_label"))
        for obj in targets:
            if obj is not None:
                obj.hide_render = True

"""Post gate (runs inside Blender): one ``show`` frame with and without the compositor.

blender -b --factory-startup --python-exit-code 1 -P blender/post_check.py -- \\
    scenes/set_reliquary_cog_feed.yaml out/post_check

Drives ``blender/director.py`` (profile show, 1 frame, cast hidden, 960x540), copies
``<out>/preview0001.png`` to ``<out>/on.png``, then turns compositing off and renders
frame 1 again to ``<out>/off.png``. Check the pair with ``slate_stage.qa.post_delta``.
"""

from __future__ import annotations

import importlib.util
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load_director():
    spec = importlib.util.spec_from_file_location("director", HERE / "director.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["director"] = module
    spec.loader.exec_module(module)
    return module


def resolve_args(argv: list[str]) -> tuple[Path, Path] | None:
    """``(scene, out)`` as absolute paths, or ``None`` on a usage error.

    Blender resolves relative paths against its own cwd (``C:\\`` on gaming), so both are
    made absolute here, like ``tools/render_scene.py`` does.
    """
    if len(argv) != 2:
        return None
    return Path(argv[0]).resolve(), Path(argv[1]).resolve()


def fresh_file(path: Path, since: float) -> bool:
    """A non-empty regular file (not a symlink) written at or after ``since``."""
    if path.is_symlink() or not path.is_file():
        return False
    st = path.stat()
    return st.st_size > 0 and st.st_mtime >= since - 1


def director_argv(scene: Path, out: Path) -> list[str]:
    return [
        "blender",
        "--",
        str(scene),
        str(out),
        "--profile",
        "show",
        "--frames",
        "1",
        "--hide-cast",
        "--resolution",
        "960x540",
    ]


def main() -> int:
    import bpy

    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    paths = resolve_args(argv)
    if paths is None:
        print("usage: blender ... -P post_check.py -- <scene.yaml> <out_dir>", file=sys.stderr)
        return 2
    scene_path, out = paths
    director = _load_director()
    out.mkdir(parents=True, exist_ok=True)
    for stale in ("preview0001.png", "on.png", "off.png"):  # only this run's frames may pass
        (out / stale).unlink(missing_ok=True)
    started = time.time()
    sys.argv = director_argv(scene_path, out)
    try:
        director.main()
    except SystemExit as exc:
        if exc.code not in (0, None):
            return int(exc.code) if isinstance(exc.code, int) else 1
    frame = out / "preview0001.png"
    if not fresh_file(frame, started):
        print(f"post_check: director wrote no fresh {frame}", file=sys.stderr)
        return 1
    shutil.copyfile(frame, out / "on.png")
    scene = bpy.context.scene
    if scene.compositing_node_group is None:
        print("post_check: no compositor graph on the scene (set not built?)", file=sys.stderr)
        return 1
    scene.render.use_compositing = False
    scene.frame_set(1)
    scene.render.filepath = str(out / "off.png")
    status = bpy.ops.render.render(write_still=True)
    if status is not None and "FINISHED" not in status:
        print(f"post_check: render did not finish ({sorted(status)})", file=sys.stderr)
        return 1
    if not fresh_file(out / "off.png", started):
        print("post_check: off.png was not written", file=sys.stderr)
        return 1
    print(f"post_check: wrote {out / 'on.png'} and {out / 'off.png'}")
    return 0


if __name__ == "__main__":
    code = main()
    if code:
        sys.exit(code)

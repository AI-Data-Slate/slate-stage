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
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load_director():
    spec = importlib.util.spec_from_file_location("director", HERE / "director.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["director"] = module
    spec.loader.exec_module(module)
    return module


def main() -> int:
    import bpy

    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    if len(argv) != 2:
        print("usage: blender ... -P post_check.py -- <scene.yaml> <out_dir>", file=sys.stderr)
        return 2
    scene_path, out = argv[0], Path(argv[1])
    director = _load_director()
    sys.argv = [
        "blender", "--", scene_path, str(out), "--profile", "show", "--frames", "1",
        "--hide-cast", "--resolution", "960x540",
    ]
    try:
        director.main()
    except SystemExit as exc:
        if exc.code not in (0, None):
            return int(exc.code) if isinstance(exc.code, int) else 1
    frame = out / "preview0001.png"
    if not frame.is_file():
        print(f"post_check: director wrote no {frame}", file=sys.stderr)
        return 1
    shutil.copyfile(frame, out / "on.png")
    scene = bpy.context.scene
    if scene.compositing_node_group is None:
        print("post_check: no compositor graph on the scene (set not built?)", file=sys.stderr)
        return 1
    scene.render.use_compositing = False
    scene.frame_set(1)
    scene.render.filepath = str(out / "off.png")
    bpy.ops.render.render(write_still=True)
    if not (out / "off.png").is_file():
        print("post_check: off.png was not written", file=sys.stderr)
        return 1
    print(f"post_check: wrote {out / 'on.png'} and {out / 'off.png'}")
    return 0


if __name__ == "__main__":
    code = main()
    if code:
        sys.exit(code)

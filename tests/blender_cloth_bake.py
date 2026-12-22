"""Headless Blender check of Nine's watch-view paper bake and the fail-closed rig dispatch.

    blender -b --factory-startup --python-exit-code 1 -P tests/blender_cloth_bake.py -- out_dir

Run by the CI ``blender-smoke`` job (not collected by pytest). Geometry is synthetic: the private
watch art is not needed to run the real ``_make_cloth`` -> ``nine_watch.bake`` -> glTF path.
"""

from __future__ import annotations

import json
import os
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import bpy

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "blender")]
if os.environ.get("SLATE_SITE_PACKAGES"):
    sys.path.append(os.environ["SLATE_SITE_PACKAGES"])

import ops_perform  # noqa: E402
from rigs import nine_watch  # noqa: E402

from slate_stage.rigs import nine_scroll as ns  # noqa: E402

FRAMES = 12


def gltf_json(path: Path) -> dict:
    data = path.read_bytes()
    length = struct.unpack_from("<I", data, 12)[0]
    return json.loads(data[20 : 20 + length])


def main() -> None:
    out = Path(sys.argv[sys.argv.index("--") + 1])
    out.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = 24
    scene.frame_start, scene.frame_end = 1, FRAMES

    root = bpy.data.objects.new("nine_root", None)
    scene.collection.objects.link(root)
    bpy.ops.mesh.primitive_plane_add()
    paper = bpy.context.active_object
    paper.name = "nine_paper"
    paper.data.materials.append(bpy.data.materials.new("paper"))
    paper.parent = root
    nine_watch._make_cloth(paper, SimpleNamespace(depth_m=0.012))
    root["slate_rig"] = "skull_mk3"
    root["nine_variant"] = "watch"
    root["nine_parts"] = {"paper": paper.name}

    # Skull motion through the production dispatch: it must run, not fall back.
    plan = {
        "tilt": [(f, 0.0 if f < 3 else 6.0) for f in range(FRAMES)],
        "hover": [(f, 0.0 if f < 3 else 1.0) for f in range(FRAMES)],
    }
    assert ops_perform.dispatch_rig_bake(root, "skull_mk3", plan, 0) is True

    keys = paper.data.shape_keys.key_blocks
    assert [k.name for k in keys] == ["Basis", *(f"f{f}" for f in range(1, FRAMES + 1))]
    assert all(k.relative_key == keys["Basis"] for k in keys[1:])
    assert len(paper.data.vertices) == ns.ROWS * ns.COLS
    first = [v.co.copy() for v in keys["f1"].data]
    moved = max((v.co - co).length for v, co in zip(keys[f"f{FRAMES}"].data, first, strict=True))
    assert moved > 0.005, f"paper does not move: {moved}"
    for f in range(1, FRAMES + 1):
        scene.frame_set(f)
        assert [k.name for k in keys[1:] if k.value > 0.5] == [f"f{f}"], f"frame {f}"

    glb = out / "cloth.glb"
    bpy.ops.export_scene.gltf(filepath=str(glb), export_format="GLB", export_animations=True)
    doc = gltf_json(glb)
    mesh = next(m for m in doc["meshes"] if m["name"].startswith("nine_paper_cloth"))
    targets = mesh["primitives"][0]["targets"]
    assert len(targets) == FRAMES, f"{len(targets)} morph targets in the GLB"
    paths = [c["target"]["path"] for a in doc["animations"] for c in a["channels"]]
    assert "weights" in paths, f"no morph animation in the GLB: {paths}"
    assert not [n["name"] for n in doc["nodes"] if n.get("name", "").startswith("Proxy_")]

    # A rig bake that raises must propagate, leaving no proxy slab behind.
    def explode(*args):
        raise RuntimeError("boom")

    nine_watch.bake = explode
    perf = ops_perform.Performance(fps=24, actors={"nine": {"push": [(0, 1.0), (1, 1.02)]}})
    try:
        ops_perform.bake_performance({"nine": root}, out / "performance.json", 0, 2, perf=perf)
    except RuntimeError as exc:
        assert "boom" in str(exc), exc
    else:
        raise AssertionError("a raising rig bake did not fail the bake")
    assert not [o.name for o in bpy.data.objects if o.name.startswith("Proxy_")]
    print(f"OK: {len(targets)} paper morphs, max travel {moved:.4f} m, no proxies")


if __name__ == "__main__":
    main()

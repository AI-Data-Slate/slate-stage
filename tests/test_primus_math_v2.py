"""primus_math_v2: geometry, layer cutting and registry (no Blender)."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from slate_stage.sets import primus_math as pm
from slate_stage.sets.manifest import (
    cut_layers,
    layer_checks,
    load_manifest,
    load_masks,
    manifest_path,
    masks_path,
)


def test_v2_layers_punch_the_glass_and_pass_checks():
    manifest = load_manifest(manifest_path("primus_math_v2"))
    plate = Image.new("RGB", (1360, 765), (90, 70, 40))
    layers = cut_layers(plate, manifest, load_masks(masks_path("primus_math_v2")))
    assert list(layers) == manifest.layers
    assert layer_checks(layers, set_ref="primus_math_v2") == []
    assert layers["wall"].getpixel((680, 350))[0] < 20  # darkened behind the glass


def test_v2_glass_overscans_the_hole_from_every_station():
    for cam in pm.V2_CAMERAS.values():
        sx, sy, sz = cam["position"]
        for corner in ((0, 1), (2, 1), (0, 3), (2, 3)):
            hole = pm.px_to_world(pm.V2_CRT_HOLE[corner[0]], pm.V2_CRT_HOLE[corner[1]], 0.0,
                                  (pm.V2_PLATE_W, pm.V2_PLATE_H))
            t = (pm.CRT_Y_PHOSPHOR - sy) / (0.0 - sy)
            seen = (sx + (hole[0] - sx) * t, sz + (hole[2] - sz) * t)
            box = pm.px_to_world(pm.V2_CRT_BOX[corner[0]], pm.V2_CRT_BOX[corner[1]],
                                 pm.CRT_Y_PHOSPHOR, (pm.V2_PLATE_W, pm.V2_PLATE_H))
            assert abs(box[0]) >= abs(seen[0])
            assert abs(box[2] - 0.062) >= abs(seen[1] - 0.062) - 0.002


def test_v1_geometry_is_unchanged():
    assert pm.card_dims_at(0.0)[1] == pm.card_dims_at(0.0)[0] * (1536 / 2752)
    assert (Path(manifest_path("primus_math_v1"))).is_file()

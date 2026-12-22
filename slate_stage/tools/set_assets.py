"""Stage hash-verified set art (plate + cut layers) into gitignored ``cache/set_art``.

    python -m slate_stage.tools.set_assets stage \\
        [--source ~/lab/youtube-pilot] [--dest cache/set_art]
    python -m slate_stage.tools.set_assets verify [--dest cache/set_art]
    python -m slate_stage.tools.set_assets sheet \\
        [--dest cache/set_art] [--out out/set_layers_sheet.png]

``stage`` verifies the source plate's sha256, copies it to ``<dest>/<set_ref>/plate.png`` and
cuts ``layers/<name>.png`` (RGBA) with Pillow, so Blender never needs PIL, and writes
``flames.json`` (flame anchors in wide-frame px, from ``atmosphere_math.find_flames``).
``verify`` checks the staged plate hash and the layer coverage / alpha probes. ``sheet`` writes
the masked layers side by side on magenta for a vision check. Exit 1 on any failure.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path

from PIL import Image

from slate_stage.qa.plate_parity import plate_crop
from slate_stage.sets.atmosphere_math import candles_frame_mask, find_flames
from slate_stage.sets.manifest import (
    DEFAULT_ART_ROOT,
    OPAQUE_LAYER,
    cut_layers,
    layer_checks,
    load_manifest,
    load_masks,
    manifest_path,
    masks_path,
    sha256_file,
    staged_paths,
    verify_plate,
)
from slate_stage.sets.reliquary_math import BOXES, FRAME_H, FRAME_W

DEFAULT_SOURCE = Path.home() / "lab" / "youtube-pilot"
DEFAULT_SET_REF = "reliquary_v1"
FLAMES_FILE = "flames.json"  # wide-frame px flame anchors, written by ``stage``
SHEET_CELL_W = 480
MAGENTA = (255, 0, 255, 255)


def stage(manifest, masks, source: Path, dest: Path) -> list[str]:
    errors = verify_plate(manifest, Path(source) / manifest.plate.path)
    if errors:
        return errors
    # Check every overlay before writing anything: a failed stage must not look staged.
    plate_dir = Path(source) / Path(manifest.plate.path).parent
    overlays = {name: plate_dir / f"layer_{name}.png" for name in manifest.overlays}
    errors = [
        f"{src}: missing or sha256 mismatch"
        for name, src in overlays.items()
        if not src.is_file() or sha256_file(src) != manifest.overlays[name]
    ]
    if errors:
        return errors
    paths = staged_paths(dest, manifest.set_ref, [*manifest.layers, *overlays])
    paths["plate"].parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(Path(source) / manifest.plate.path, paths["plate"])
    with Image.open(paths["plate"]) as plate:
        layers = cut_layers(plate, manifest, masks)
        flames = (
            find_flames(
                plate_crop(plate, BOXES["cog_wide"], size=(FRAME_W, FRAME_H)),
                mask=candles_frame_mask(layers["candles"]),
            )
            if not manifest.set_ref.startswith("primus_math_")
            else []
        )
    (paths["plate"].parent / "layers").mkdir(exist_ok=True)
    for name, layer in layers.items():
        layer.save(paths[name], format="PNG")
        print(f"  staged {paths[name]}")
    for name, src in overlays.items():
        shutil.copy2(src, paths[name])
        print(f"  staged {paths[name]}")
    if not manifest.set_ref.startswith("primus_math_"):
        flames_file = paths["plate"].parent / FLAMES_FILE
        flames_file.write_text(
            json.dumps({"size": [FRAME_W, FRAME_H], "flames": [list(p) for p in flames]}) + "\n",
            encoding="utf-8",
        )
        print(f"  staged {flames_file} ({len(flames)} flames)")
    return []


def load_staged_layers(manifest, dest: Path) -> dict[str, Image.Image]:
    paths = staged_paths(dest, manifest.set_ref, manifest.layers)
    layers = {}
    for name in manifest.layers:
        with Image.open(paths[name]) as image:
            layers[name] = image.convert("RGBA")
    return layers


def verify(manifest, dest: Path) -> list[str]:
    paths = staged_paths(dest, manifest.set_ref, [*manifest.layers, *manifest.overlays])
    errors = verify_plate(manifest, paths["plate"])
    missing = [n for n in manifest.layers if not paths[n].is_file()]
    errors += [f"{paths[n]}: missing staged layer" for n in missing]
    errors += [
        f"{paths[n]}: missing or sha256 mismatch"
        for n, sha in manifest.overlays.items()
        if not paths[n].is_file() or sha256_file(paths[n]) != sha
    ]
    if errors:
        return errors
    layers = load_staged_layers(manifest, dest)
    errors = layer_checks(layers, set_ref=manifest.set_ref)
    flames_path = paths["plate"].parent / FLAMES_FILE
    if flames_path.is_file() and "candles" in layers:
        errors += flame_anchor_checks(flames_path, layers["candles"])
    return errors


def flame_anchor_checks(flames_path: Path, candles_layer: Image.Image) -> list[str]:
    """Errors for every ``flames.json`` anchor that is not on the ``candles`` layer alpha.

    Maps each wide-frame anchor into the layer the way ``plate_crop`` scales the plate
    (uniform ``k = w / 1920``): rows below the plate are black padding and fail too.
    """
    try:
        data = json.loads(Path(flames_path).read_text(encoding="utf-8"))
        anchors = [(float(x), float(y)) for x, y in data["flames"]]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return [f"{flames_path}: unreadable flame anchors ({exc})"]
    w, h = candles_layer.size
    k = w / FRAME_W
    errors = []
    for fx, fy in anchors:
        px = min(w - 1, max(0, round(fx * k)))
        py = round(fy * k)
        if py < 0 or py >= h or candles_layer.getpixel((px, py))[3] == 0:
            errors.append(
                f"{flames_path}: flame anchor ({fx:g}, {fy:g}) is off the candles layer "
                f"(layer px ({px}, {py}))"
            )
    return errors


def sheet(manifest, dest: Path, out: Path) -> Path:
    """The masked layers (everything but the opaque wall) side by side on magenta."""
    layers = load_staged_layers(manifest, dest)
    names = [n for n in manifest.layers if n != OPAQUE_LAYER]
    first = layers[names[0]]
    cell_h = round(SHEET_CELL_W * first.height / first.width)
    canvas = Image.new("RGBA", (SHEET_CELL_W * len(names), cell_h), MAGENTA)
    for i, name in enumerate(names):
        cell = Image.new("RGBA", (SHEET_CELL_W, cell_h), MAGENTA)
        small = layers[name].resize((SHEET_CELL_W, cell_h), Image.Resampling.LANCZOS)
        cell.alpha_composite(small)
        canvas.paste(cell, (i * SHEET_CELL_W, 0))
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(out)
    return out


def run(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage hash-verified set art")
    parser.add_argument("command", choices=("stage", "verify", "sheet"))
    parser.add_argument("--set", dest="set_ref", default=DEFAULT_SET_REF)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--masks", type=Path, default=None)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--dest", type=Path, default=DEFAULT_ART_ROOT)
    parser.add_argument("--out", type=Path, default=Path("out/set_layers_sheet.png"))
    args = parser.parse_args(argv)

    try:
        manifest = load_manifest(args.manifest or manifest_path(args.set_ref))
        if args.command == "stage":
            masks = load_masks(args.masks or masks_path(args.set_ref))
            errors = stage(manifest, masks, args.source, args.dest)
        elif args.command == "verify":
            errors = verify(manifest, args.dest)
        else:
            out = sheet(manifest, args.dest, args.out)
            print(f"wrote {out}")
            errors = []
    except (OSError, ValueError) as exc:
        errors = [str(exc)]
    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        return 1
    print(f"OK {manifest.set_ref}: {args.command}")
    return 0


def main() -> None:
    sys.exit(run())


if __name__ == "__main__":
    main()

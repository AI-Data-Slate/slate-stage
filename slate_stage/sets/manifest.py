"""Set asset manifests, masks and layer cutting (stdlib + Pillow + pydantic, no bpy).

``assets/sets/<set_ref>/manifest.yaml`` names the read-only plate (path relative to
the youtube-pilot checkout, sha256, size); ``masks.json`` holds the layer polygons
in plate fractions (x from the left, y from the top). Staging cuts the plate into
RGBA layer PNGs with Pillow so Blender never needs PIL.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import yaml
from pydantic import BaseModel, Field, model_validator

if TYPE_CHECKING:  # Pillow is imported lazily: the registry runs in Blender without it
    from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
SETS_ROOT = REPO_ROOT / "assets" / "sets"
DEFAULT_ART_ROOT = REPO_ROOT / "cache" / "set_art"
OPAQUE_LAYER = "wall"


class PlateSource(BaseModel):
    path: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    width: int = Field(ge=1)
    height: int = Field(ge=1)


class SetManifest(BaseModel):
    set_ref: str = Field(min_length=1, pattern=r"^[a-z0-9_]+$")
    description: str = ""
    plate: PlateSource
    layers: list[str] = Field(min_length=1)
    # Required passes copied (not cut) from ``layer_<name>.png`` next to the plate: name -> sha256.
    overlays: dict[str, Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]] = Field(
        default_factory=dict
    )

    @model_validator(mode="after")
    def _wall_first(self) -> SetManifest:
        if self.layers[0] != OPAQUE_LAYER:
            raise ValueError(f"first layer must be the opaque {OPAQUE_LAYER!r}")
        if len(set(self.layers)) != len(self.layers):
            raise ValueError("duplicate layer name")
        if set(self.overlays) & set(self.layers):
            raise ValueError("overlay name repeats a layer name")
        return self


class MaskPolygon(BaseModel):
    """One polygon of a layer; points are plate fractions 0-1."""

    name: str = Field(min_length=1)
    points: list[tuple[float, float]] = Field(min_length=3)
    feather_px: float = Field(default=3.0, ge=0)

    @model_validator(mode="after")
    def _fractions(self) -> MaskPolygon:
        for x, y in self.points:
            if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                raise ValueError(f"{self.name}: point ({x}, {y}) is not a plate fraction 0-1")
        return self


class Masks(BaseModel):
    layers: list[MaskPolygon]

    def polygons(self, name: str) -> list[MaskPolygon]:
        return [p for p in self.layers if p.name == name]


def manifest_path(set_ref: str) -> Path:
    return SETS_ROOT / set_ref / "manifest.yaml"


def masks_path(set_ref: str) -> Path:
    return SETS_ROOT / set_ref / "masks.json"


def load_manifest(path: Path) -> SetManifest:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: manifest must be a mapping")
    return SetManifest.model_validate(raw)


def load_masks(path: Path) -> Masks:
    return Masks.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_plate(manifest: SetManifest, plate: Path) -> list[str]:
    """Errors for a plate file that is missing, corrupt or the wrong size."""
    from PIL import Image

    plate = Path(plate)
    if not plate.is_file():
        return [f"{plate}: missing plate"]
    digest = sha256_file(plate)
    if digest != manifest.plate.sha256:
        return [f"{plate}: sha256 mismatch (expected {manifest.plate.sha256}, got {digest})"]
    try:
        with Image.open(plate) as image:
            size = image.size
    except OSError as exc:
        return [f"{plate}: cannot read image: {exc}"]
    if size != (manifest.plate.width, manifest.plate.height):
        return [f"{plate}: size {size} does not match manifest"]
    return []


def layer_mask(size: tuple[int, int], polygons: list[MaskPolygon]) -> Image.Image:
    """Union of the polygons as an "L" mask, each feathered by its own ``feather_px``."""
    from PIL import Image, ImageChops, ImageDraw, ImageFilter

    width, height = size
    mask = Image.new("L", size, 0)
    for poly in polygons:
        one = Image.new("L", size, 0)
        pixels = [(x * width, y * height) for x, y in poly.points]
        ImageDraw.Draw(one).polygon(pixels, fill=255)
        if poly.feather_px > 0:
            one = one.filter(ImageFilter.GaussianBlur(poly.feather_px / 2))
        mask = ImageChops.lighter(mask, one)
    return mask


def cut_layers(plate: Image.Image, manifest: SetManifest, masks: Masks) -> dict[str, Image.Image]:
    """RGBA layers in manifest order: ``wall`` opaque, the rest masked by their polygons."""
    if manifest.set_ref == "primus_math_v1":
        from slate_stage.sets.primus_math import cut_primus_layers

        return cut_primus_layers(plate, manifest, masks)
    if manifest.set_ref == "primus_math_v2":
        from slate_stage.sets.primus_math import cut_primus_v2_layers

        return cut_primus_v2_layers(plate, manifest, masks)
    rgb = plate.convert("RGB")
    layers: dict[str, Image.Image] = {}
    for name in manifest.layers:
        layer = rgb.convert("RGBA")
        if name != OPAQUE_LAYER:
            polygons = masks.polygons(name)
            if not polygons:
                raise ValueError(f"masks.json has no polygon for layer {name!r}")
            layer.putalpha(layer_mask(rgb.size, polygons))
        layers[name] = layer
    return layers


# --- layer checks (bounds are *tune* values from the epic's Build parameters) -------------
COVERAGE_BOUNDS: dict[str, tuple[float, float]] = {
    "housing": (0.33, 0.50),
    "candles": (0.03, 0.16),
    "foreground": (0.004, 0.05),
}
# (layer, rect [x0, y0, x1, y1] in plate fractions, expectation)
OPAQUE_PROBES: dict[str, list[tuple[float, float, float, float]]] = {
    "housing": [(0.17, 0.20, 0.56, 0.73), (0.26, 0.80, 0.48, 0.90)],
}
EMPTY_PROBES: dict[str, list[tuple[float, float, float, float]]] = {
    "housing": [(0.76, 0.16, 0.94, 0.86)],
    "candles": [(0.21, 0.0, 0.48, 1.0), (0.72, 0.0, 1.0, 1.0), (0.0, 0.0, 1.0, 0.58)],
    "foreground": [(0.0, 0.0, 1.0, 0.88)],
}
PROBE_GRID = 9
OPAQUE_ALPHA = 250


def coverage(layer: Image.Image) -> float:
    """Mean alpha of a layer as a fraction of the plate."""
    from PIL import ImageStat

    return ImageStat.Stat(layer.getchannel("A")).mean[0] / 255.0


def _grid(rect: tuple[float, float, float, float]):
    x0, y0, x1, y1 = rect
    for i in range(PROBE_GRID):
        for j in range(PROBE_GRID):
            yield x0 + (x1 - x0) * i / (PROBE_GRID - 1), y0 + (y1 - y0) * j / (PROBE_GRID - 1)


PRIMUS_COVERAGE_BOUNDS: dict[str, tuple[float, float]] = {
    "housing": (0.20, 0.45),
    "vox": (0.04, 0.14),
    "candles": (0.04, 0.22),
}
PRIMUS_OPAQUE_PROBES: dict[str, list[tuple[float, float, float, float]]] = {
    "housing": [(0.16, 0.28, 0.28, 0.62), (0.72, 0.28, 0.84, 0.62)],
    "vox": [(0.42, 0.80, 0.58, 0.90)],
}
PRIMUS_EMPTY_PROBES: dict[str, list[tuple[float, float, float, float]]] = {
    "housing": [(0.36, 0.28, 0.64, 0.64)],  # punched-out CRT hole
    "vox": [(0.0, 0.0, 1.0, 0.60)],
    "candles": [(0.25, 0.0, 0.75, 1.0)],
}


PRIMUS_V2_COVERAGE_BOUNDS: dict[str, tuple[float, float]] = {
    "housing": (0.20, 0.55),
    "vox": (0.008, 0.06),
}
PRIMUS_V2_OPAQUE_PROBES: dict[str, list[tuple[float, float, float, float]]] = {
    "housing": [(0.11, 0.25, 0.19, 0.62), (0.81, 0.25, 0.89, 0.62)],
}
PRIMUS_V2_EMPTY_PROBES: dict[str, list[tuple[float, float, float, float]]] = {
    "housing": [(0.24, 0.17, 0.76, 0.74)],  # punched-out CRT hole
    "vox": [(0.0, 0.0, 1.0, 0.75)],
}


def layer_checks(layers: dict[str, Image.Image], set_ref: str = "reliquary_v1") -> list[str]:
    """Errors from alpha coverage bounds and alpha probes of the staged layers."""
    bounds = PRIMUS_COVERAGE_BOUNDS if set_ref == "primus_math_v1" else COVERAGE_BOUNDS
    opaque = PRIMUS_OPAQUE_PROBES if set_ref == "primus_math_v1" else OPAQUE_PROBES
    empty = PRIMUS_EMPTY_PROBES if set_ref == "primus_math_v1" else EMPTY_PROBES
    if set_ref == "primus_math_v2":
        bounds, opaque, empty = (
            PRIMUS_V2_COVERAGE_BOUNDS, PRIMUS_V2_OPAQUE_PROBES, PRIMUS_V2_EMPTY_PROBES
        )
    errors: list[str] = []
    for name, (lo, hi) in bounds.items():
        layer = layers.get(name)
        if layer is None:
            errors.append(f"{name}: layer missing")
            continue
        cov = coverage(layer)
        if not lo <= cov <= hi:
            errors.append(f"{name}: alpha coverage {cov:.4f} outside {lo}..{hi}")
    for probes, want_opaque in ((opaque, True), (empty, False)):
        for name, rects in probes.items():
            layer = layers.get(name)
            if layer is None:
                continue
            alpha = layer.getchannel("A")
            w, h = alpha.size
            for rect in rects:
                bad = 0
                for fx, fy in _grid(rect):
                    value = alpha.getpixel((min(int(fx * w), w - 1), min(int(fy * h), h - 1)))
                    if (value < OPAQUE_ALPHA) if want_opaque else (value != 0):
                        bad += 1
                if bad:
                    kind = f"alpha >= {OPAQUE_ALPHA}" if want_opaque else "alpha 0"
                    errors.append(f"{name}: {bad} probe(s) in {list(rect)} are not {kind}")
    return errors


def staged_paths(art_root: Path, set_ref: str, layers: list[str]) -> dict[str, Path]:
    base = Path(art_root) / set_ref
    paths = {"plate": base / "plate.png"}
    paths.update({name: base / "layers" / f"{name}.png" for name in layers})
    return paths


def staged_missing(art_root: Path, manifest: SetManifest) -> list[str]:
    """Names of staged files that do not exist (a cheap check; no hashing)."""
    paths = staged_paths(art_root, manifest.set_ref, [*manifest.layers, *manifest.overlays])
    return [name for name, path in paths.items() if not path.is_file()]

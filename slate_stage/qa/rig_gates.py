"""Rig fidelity gates: silhouette IoU, fragment/hole and mirror checks.

CLI: python -m slate_stage.qa.rig_gates out/rigs
Exit 0 = pass, 1 = gate failure, 2 = input error. Pure Python + Pillow only;
gate maths is tested with synthetic masks (never real art) in pytest.

Input contract (written by ``blender/rigs/pose_sheet.py``)::

    {
      "renders": [
        {"rig": "nine", "label": "rest", "alpha": "rest.png",
         "scales_x": {"nine_skull": 1.0, ...}},
        {"rig": "nine", "label": "jaw_min", "channel": "jaw", "value": 0.0,
         "alpha": "jaw_min.png", "scales_x": {...}},
        ...
      ],
      "rigs": {"nine": {"width": 887, "height": 1909, "source": "R045.png",
                        "native_facing": "right"}, ...},
      "approved": {"nine": "/abs/path/to/R045.png"}   # optional explicit source
    }

Checks per rig:
  1. rest-pose silhouette IoU vs the approved PNG alpha >= 0.98;
  2. at every channel limit (posed frame mapped back into the rest frame):
     detached fragments / enclosed holes that overlap none at rest ("new") total
     <= MAX_FRAGMENT_FRACTION / MAX_HOLE_FRACTION of the rest silhouette, and
     bbox-aligned coverage delta <= DEFAULT_COVERAGE_TOLERANCE
     (``--coverage-tolerance``);
  3. every object's scale.x > 0 (never mirrored, including a zero scale);
  4. completeness: every declared rig rendered rest, every library pose and every
     channel min/max (``slate_stage.rigs.pose_specs``); the rest render has the
     approved art's pixel size.

Source art is located through the committed manifest plus ``cache/rig_art/``
when ``approved`` is absent; ``out/rigs`` renders stay gitignored.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from array import array
from collections import deque
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from PIL import Image

REST_IOU_MIN = 0.98
ALPHA_THRESHOLD = 0.5
# Coverage tolerance: after mapping the posed frame back into the rest frame
# and translating the bbox onto the rest bbox (a channel may move the whole
# figure: hover, push), the symmetric difference may be at most this fraction
# of the rest area. Whole-figure rotations (Nine tilt) and limb swings move
# real area: the worst measured delta on the approved rigs is 0.34 (nine
# tilt_min), so 0.40 leaves a small margin while still failing a silhouette
# that has largely vanished or been replaced. Tunable with
# --coverage-tolerance.
DEFAULT_COVERAGE_TOLERANCE = 0.40
# New detached-fragment area and new enclosed-hole area (summed, beyond what
# the rest pose already has) must stay below these fractions of the rest
# silhouette. Thin cables and antialiased seams can separate slightly when a
# card rotates; larger separations fail.
MAX_FRAGMENT_FRACTION = 0.02
MAX_HOLE_FRACTION = 0.05
Mask = frozenset[tuple[int, int]]


@dataclass
class GateResult:
    """Accumulated check outcome, following qa.gates' simple exit-code style."""

    passed: bool = True
    reasons: list[str] = field(default_factory=list)

    def fail(self, reason: str) -> None:
        self.passed = False
        self.reasons.append(reason)

    def merge(self, other: GateResult) -> None:
        self.passed = self.passed and other.passed
        self.reasons.extend(other.reasons)


def alpha_mask(image: Image.Image, threshold: float = ALPHA_THRESHOLD) -> Mask:
    """Pixels whose alpha ratio is strictly above ``threshold``."""
    cut = int(threshold * 255)
    alpha = image.convert("RGBA").getchannel("A")
    width, height = alpha.size
    pixels = alpha.load()
    return frozenset((x, y) for y in range(height) for x in range(width) if pixels[x, y] > cut)


@lru_cache(maxsize=128)
def load_mask(path: Path, threshold: float = ALPHA_THRESHOLD) -> Mask:
    with Image.open(path) as image:
        return alpha_mask(image, threshold)


def iou(a: Mask, b: Mask) -> float:
    """Intersection over union of two masks (1.0 for two empty masks)."""
    union = len(a | b)
    return len(a & b) / union if union else 1.0


def _regions(mask: Mask, size: tuple[int, int], foreground: bool) -> list[bool]:
    """Flood-fill regions; returns ``True`` for each region touching a border."""
    width, height = size
    total = width * height
    occupied = bytearray(total)
    pixels = (
        mask
        if foreground
        else {(x, y) for y in range(height) for x in range(width) if (x, y) not in mask}
    )
    for x, y in pixels:
        if 0 <= x < width and 0 <= y < height:
            occupied[y * width + x] = 1
    border: list[bool] = []
    for start in range(total):
        if not occupied[start]:
            continue
        occupied[start] = 0
        queue = deque([start])
        touches = start % width in (0, width - 1) or start // width in (0, height - 1)
        while queue:
            idx = queue.popleft()
            x, y = idx % width, idx // width
            if x == 0 or x == width - 1 or y == 0 or y == height - 1:
                touches = True
            if x > 0 and occupied[idx - 1]:
                occupied[idx - 1] = 0
                queue.append(idx - 1)
            if x < width - 1 and occupied[idx + 1]:
                occupied[idx + 1] = 0
                queue.append(idx + 1)
            if y > 0 and occupied[idx - width]:
                occupied[idx - width] = 0
                queue.append(idx - width)
            if y < height - 1 and occupied[idx + width]:
                occupied[idx + width] = 0
                queue.append(idx + width)
        border.append(touches)
    return border


def connected_components(mask: Mask, size: tuple[int, int] | None = None) -> list[Mask]:
    """4-connected foreground components, deterministic order.

    ``size`` is optional; when given, a bytearray flood fill is used (much
    faster for full-resolution renders). Tests pass tiny masks without it.
    """
    if size is None:
        remaining = set(mask)
        components: list[Mask] = []
        while remaining:
            start = min(remaining)
            queue = deque([start])
            remaining.remove(start)
            found = {start}
            while queue:
                x, y = queue.popleft()
                for neighbor in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                    if neighbor in remaining:
                        remaining.remove(neighbor)
                        found.add(neighbor)
                        queue.append(neighbor)
            components.append(frozenset(found))
        return components
    count = len(_regions(mask, size, foreground=True))
    return [frozenset()] * count  # callers use len(); no pixels needed


def count_holes(mask: Mask, size: tuple[int, int]) -> int:
    """Background regions fully enclosed by foreground (4-connectivity)."""
    return sum(not touches for touches in _regions(mask, size, foreground=False))


def _region_areas(mask: Mask, size: tuple[int, int], foreground: bool) -> list[tuple[int, bool]]:
    """(area, touches_border) for each 4-connected region."""
    width, height = size
    occupied = bytearray(width * height)
    pixels = (
        mask
        if foreground
        else {(x, y) for y in range(height) for x in range(width) if (x, y) not in mask}
    )
    for x, y in pixels:
        if 0 <= x < width and 0 <= y < height:
            occupied[y * width + x] = 1
    areas: list[tuple[int, bool]] = []
    for start in range(width * height):
        if not occupied[start]:
            continue
        occupied[start] = 0
        queue = deque([start])
        area = 0
        border = False
        while queue:
            idx = queue.popleft()
            area += 1
            x, y = idx % width, idx // width
            if x == 0 or x == width - 1 or y == 0 or y == height - 1:
                border = True
            for j in (
                (idx - 1 if x else -1),
                (idx + 1 if x < width - 1 else -1),
                idx - width,
                idx + width,
            ):
                if 0 <= j < width * height and occupied[j]:
                    occupied[j] = 0
                    queue.append(j)
        areas.append((area, border))
    return areas


def _label_regions(
    mask: Mask, size: tuple[int, int], foreground: bool
) -> tuple[array, list[tuple[int, bool]]]:
    """Label 4-connected regions: (per-pixel label array, [(area, border)]).

    Label ``k`` is ``info[k - 1]``; 0 means not part of any region.
    """
    width, height = size
    total = width * height
    occupied = bytearray(total)
    if foreground:
        for x, y in mask:
            if 0 <= x < width and 0 <= y < height:
                occupied[y * width + x] = 1
    else:
        occupied[:] = b"\x01" * total
        for x, y in mask:
            if 0 <= x < width and 0 <= y < height:
                occupied[y * width + x] = 0
    labels = array("i", bytes(4 * total))
    info: list[tuple[int, bool]] = []
    for start in range(total):
        if not occupied[start]:
            continue
        occupied[start] = 0
        label = len(info) + 1
        labels[start] = label
        queue = deque([start])
        area = 0
        border = False
        while queue:
            idx = queue.popleft()
            area += 1
            x, y = idx % width, idx // width
            if x == 0 or x == width - 1 or y == 0 or y == height - 1:
                border = True
            for j in (
                (idx - 1 if x else -1),
                (idx + 1 if x < width - 1 else -1),
                idx - width,
                idx + width,
            ):
                if 0 <= j < total and occupied[j]:
                    occupied[j] = 0
                    labels[j] = label
                    queue.append(j)
        info.append((area, border))
    return labels, info


def unmatched_region_area(
    cand_labels: array,
    cand_info: list[tuple[int, bool]],
    cand_keep: set[int],
    ref_labels: array,
    ref_keep: set[int],
) -> int:
    """Area of the ``cand_keep`` regions that share no pixel with any ``ref_keep``
    region (labels are 1-based; both arrays share one canvas).

    Matching by overlap, not by net area, stops a region closed at rest from
    cancelling new regions opened elsewhere.
    """
    hit: set[int] = set()
    for idx, label in enumerate(cand_labels):
        if label in cand_keep and ref_labels[idx] in ref_keep:
            hit.add(label)
    return sum(cand_info[k - 1][0] for k in cand_keep if k not in hit)


def _bbox(mask: Mask) -> tuple[int, int, int, int] | None:
    if not mask:
        return None
    xs = [x for x, _ in mask]
    ys = [y for _, y in mask]
    return min(xs), min(ys), max(xs), max(ys)


def aligned_coverage_delta(reference: Mask, candidate: Mask) -> float:
    """Symmetric-difference fraction after translating candidate's bbox onto
    the reference's. Extreme poses may move the whole figure; only shape loss
    is a defect."""
    rb, cb = _bbox(reference), _bbox(candidate)
    if rb is None or cb is None:
        return 1.0 if bool(reference) != bool(candidate) else 0.0
    dx, dy = rb[0] - cb[0], rb[1] - cb[1]
    moved = frozenset((x + dx, y + dy) for x, y in candidate)
    return len(reference ^ moved) / len(reference) if reference else 0.0


def to_rest_frame(
    mask: Mask,
    size: tuple[int, int],
    frame: list[float] | tuple[float, ...],
    rest_frame: list[float] | tuple[float, ...],
) -> Mask:
    """Map a mask rendered with ortho ``frame`` into ``rest_frame`` pixels.

    ``frame`` is ``(ortho_scale, cx, cz)``: ortho_scale is the vertical extent
    in world units (portrait renders), cx/cz the world point at the centre.
    A posed render may use a wider frame so a hover/push stays in view; this
    undoes that so silhouettes are compared at the same scale and offset.
    """
    width, height = size
    s_p, cx_p, cz_p = (float(v) for v in frame)
    s_r, cx_r, cz_r = (float(v) for v in rest_frame)
    if min(s_p, s_r) <= 0 or not width or not height:
        return mask
    ppu_p, ppu_r = height / s_p, height / s_r
    k = ppu_r / ppu_p  # rest pixels per posed pixel

    def to_x(px: float) -> float:
        return ((px - width / 2) / ppu_p + cx_p - cx_r) * ppu_r + width / 2

    def to_y(py: float) -> float:
        return (cz_r - (cz_p - (py - height / 2) / ppu_p)) * ppu_r + height / 2

    out = set()
    for x, y in mask:
        x0, x1 = math.floor(to_x(x)), math.floor(to_x(x + 1))
        y0, y1 = math.floor(to_y(y)), math.floor(to_y(y + 1))
        # An upscaled pixel covers a k x k footprint; a downscaled one lands
        # on a single pixel (many-to-one, so no gaps appear).
        for nx in range(x0, max(x1, x0 + 1) if k > 1 else x0 + 1):
            for ny in range(y0, max(y1, y0 + 1) if k > 1 else y0 + 1):
                # Deliberately not clipped: a hover/push can land outside the
                # rest canvas and must not be mistaken for silhouette loss.
                out.add((nx, ny))
    return frozenset(out)


def _tight(mask: Mask) -> tuple[Mask, tuple[int, int]]:
    """Shift a mask into a 1px-margin canvas (region maths is shift-invariant)."""
    box = _bbox(mask)
    if box is None:
        return mask, (1, 1)
    x0, y0, x1, y1 = box
    shifted = frozenset((x - x0 + 1, y - y0 + 1) for x, y in mask)
    return shifted, (x1 - x0 + 3, y1 - y0 + 3)


def coverage_delta(reference: Mask, candidate: Mask) -> float:
    """Symmetric-difference area as a fraction of the reference area."""
    if not reference:
        return 0.0 if not candidate else 1.0
    return len(reference ^ candidate) / len(reference)


def check_limits_record(
    record: dict,
    out_dir: Path,
    size: tuple[int, int],
    tolerance: float = DEFAULT_COVERAGE_TOLERANCE,
    rest_mask: Mask | None = None,
) -> GateResult:
    """Check one extreme-pose render against its rig's rest silhouette.

    ``rest_mask`` is optional when the caller has already loaded the rest;
    otherwise it is loaded from ``rest.png`` in the same render directory.
    """
    result = GateResult()
    label = str(record.get("label", "render"))
    rig = str(record.get("rig", "?"))
    name = f"{rig}/{label}"
    path = out_dir / str(record.get("alpha", ""))
    if not path.is_file():
        result.fail(f"{name}: missing alpha image {path}")
        return result
    if rest_mask is None:
        rest_path = out_dir / str(record.get("rest_alpha", "rest.png"))
        if not rest_path.is_file():
            result.fail(f"{name}: missing rest alpha {rest_path}")
            return result
        rest_mask = load_mask(rest_path)
    mask = load_mask(path)
    frame, rest_frame = record.get("frame"), record.get("rest_frame")
    if frame and rest_frame and list(frame) != list(rest_frame):
        mask = to_rest_frame(mask, size, frame, rest_frame)
    delta = aligned_coverage_delta(rest_mask, mask)
    # Region analysis runs on tight canvases so a mapped mask that left the
    # rest canvas is still analysed in full.
    mask, size = _tight(mask)
    rest_mask, rest_size = _tight(rest_mask)
    # Both silhouettes are analysed on one shared canvas (each shifted so its
    # bbox sits at the same origin) so regions can be matched by overlap.
    canvas = (max(size[0], rest_size[0]), max(size[1], rest_size[1]))
    pose_fg = _label_regions(mask, canvas, foreground=True)
    rest_fg = _label_regions(rest_mask, canvas, foreground=True)
    largest_rest = max((a for a, _ in rest_fg[1]), default=0)

    def detached(info: list[tuple[int, bool]]) -> set[int]:
        if not info:
            return set()
        main = max(range(len(info)), key=lambda i: info[i][0])
        return {i + 1 for i in range(len(info)) if i != main}

    # Detached pieces that overlap no detached piece at rest (a staff or cable
    # that is already separate at rest is not a new defect, but it cannot hide
    # a new fragment elsewhere either).
    extra_fragment = unmatched_region_area(
        pose_fg[0], pose_fg[1], detached(pose_fg[1]), rest_fg[0], detached(rest_fg[1])
    )
    if extra_fragment > largest_rest * MAX_FRAGMENT_FRACTION:
        result.fail(
            f"{name}: new detached fragments {extra_fragment} px exceed "
            f"{MAX_FRAGMENT_FRACTION:.0%} of rest silhouette"
        )
    pose_bg = _label_regions(mask, canvas, foreground=False)
    rest_bg = _label_regions(rest_mask, canvas, foreground=False)

    def enclosed(info: list[tuple[int, bool]]) -> set[int]:
        return {i + 1 for i, (_, border) in enumerate(info) if not border}

    # Enclosed holes overlapping no rest hole. Matching by overlap (not by net
    # area) keeps a hole closed at rest from cancelling new ones elsewhere.
    new_holes = unmatched_region_area(
        pose_bg[0], pose_bg[1], enclosed(pose_bg[1]), rest_bg[0], enclosed(rest_bg[1])
    )
    if new_holes > largest_rest * MAX_HOLE_FRACTION:
        result.fail(
            f"{name}: new holes {new_holes} px exceed {MAX_HOLE_FRACTION:.0%} of rest silhouette"
        )
    if delta > tolerance:
        result.fail(f"{name}: aligned alpha coverage delta {delta:.4f} > tolerance {tolerance:.4f}")
    return result


def check_limits(data: dict) -> GateResult:
    """Mirror check across every render record (usable without any image)."""
    result = GateResult()
    for record in data.get("renders", []):
        name = f"{record.get('rig', '?')}/{record.get('label', 'render')}"
        for obj, scale in sorted((record.get("scales_x") or {}).items()):
            try:
                value = float(scale)
            except (TypeError, ValueError):
                result.fail(f"{name}: {obj} scale.x is not numeric: {scale!r}")
                continue
            if value <= 0:
                result.fail(f"{name}: {obj} scale.x={value:g} is not positive (mirrored)")
    return result


def _approved_paths(data: dict, out_dir: Path) -> dict[str, Path]:
    """Resolve approved source alpha: explicit map, then manifest + cache."""
    explicit = data.get("approved") or {}
    paths: dict[str, Path] = {}
    for rig, value in explicit.items():
        raw = Path(str(value))
        if raw.is_absolute():
            paths[str(rig)] = raw
            continue
        for base in (out_dir.parent.parent, out_dir):
            candidate = base / raw
            if candidate.is_file():
                paths[str(rig)] = candidate
                break
        else:
            paths[str(rig)] = out_dir.parent.parent / raw
    needed = {
        str(record.get("rig"))
        for record in data.get("renders", [])
        if record.get("label") in (None, "rest") and str(record.get("rig")) not in paths
    }
    if not needed:
        return paths
    from slate_stage.rigs.manifest import load_manifest
    from slate_stage.rigs.paths import manifest_path

    cache_root = out_dir.parent / "cache" / "rig_art"
    for rig in sorted(needed):
        path = manifest_path(rig)
        if not path.is_file():
            continue
        manifest = load_manifest(path)
        variant = next(iter(manifest.variants.values()), None)
        if variant is None:
            continue
        candidate = cache_root / rig / Path(variant.png).name
        if candidate.is_file():
            paths[rig] = candidate
    return paths


def required_labels(rig: str) -> list[str]:
    """Labels a complete render of ``rig`` must contain (rest alone if unknown)."""
    from slate_stage.rigs.pose_specs import RIGS, expected_labels

    return expected_labels(rig) if rig in RIGS else ["rest"]


def completeness_check(data: dict) -> GateResult:
    """Every declared rig must have rendered rest, every pose and every limit.

    Without this an empty or rest-only limits.json would report PASS.
    """
    result = GateResult()
    renders = data.get("renders") or []
    rigs = {str(r) for r in (data.get("rigs") or {})} | {str(rec.get("rig")) for rec in renders}
    if not renders or not rigs:
        result.fail("limits.json has no renders")
        return result
    for rig in sorted(rigs):
        have = {str(rec.get("label")) for rec in renders if str(rec.get("rig")) == rig}
        missing = [label for label in required_labels(rig) if label not in have]
        if missing:
            result.fail(
                f"{rig}: missing {len(missing)} expected render(s): "
                + ", ".join(missing[:6])
                + (" ..." if len(missing) > 6 else "")
            )
    return result


def render_checks(
    renders: list[dict],
    out_dir: Path,
    sizes: dict[str, tuple[int, int]],
    approved: dict[str, Path],
    tolerance: float = DEFAULT_COVERAGE_TOLERANCE,
) -> GateResult:
    """Run all gates over the generated render records."""
    result = check_limits({"renders": renders})
    result.merge(completeness_check({"renders": renders, "rigs": {r: {} for r in sizes}}))
    rests: dict[str, tuple[Mask, tuple[int, int], object]] = {}
    for record in renders:
        if record.get("label") != "rest":
            continue
        rig = str(record.get("rig"))
        row, rest_mask = rest_iou_check(record, out_dir, sizes.get(rig), approved.get(rig))
        result.merge(row)
        if rest_mask is not None:
            rests[rig] = (rest_mask, sizes.get(rig, (0, 0)), record.get("frame"))

    for record in renders:
        if record.get("label") == "rest":
            continue
        rig = str(record.get("rig"))
        if rig not in rests:
            result.fail(f"{rig}/{record.get('label')}: no valid rest render to compare")
            continue
        rest_mask, size, rest_frame = rests[rig]
        result.merge(
            check_limits_record(
                {**record, "rest_frame": rest_frame},
                out_dir,
                size,
                tolerance,
                rest_mask=rest_mask,
            )
        )
    return result


def rest_iou_check(
    record: dict,
    out_dir: Path,
    size: tuple[int, int] | None,
    source: Path | None,
) -> tuple[GateResult, Mask | None]:
    """Rest render vs approved source alpha: size match and IoU >= REST_IOU_MIN."""
    result = GateResult()
    rig = str(record.get("rig"))
    path = out_dir / str(record.get("alpha", ""))
    if source is None or not source.is_file():
        result.fail(f"{rig}: approved source art unavailable for rest IoU")
        return result, None
    if not path.is_file():
        result.fail(f"{rig}/rest: missing alpha image {path}")
        return result, None
    with Image.open(source) as image:
        if image.size != size:
            result.fail(f"{rig}: source size {image.size} != render size {size}")
        source_mask = alpha_mask(image)
    with Image.open(path) as rendered:
        if rendered.size != size:
            result.fail(f"{rig}/rest: render size {rendered.size} != approved size {size}")
    rest_mask = load_mask(path)
    score = iou(source_mask, rest_mask)
    if score < REST_IOU_MIN:
        result.fail(f"{rig}/rest: silhouette IoU {score:.4f} < {REST_IOU_MIN:.2f} vs approved art")
    return result, rest_mask


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Rig fidelity gates (pose sheets)")
    parser.add_argument("render_dir", type=Path, help="out/rigs directory")
    parser.add_argument(
        "--coverage-tolerance",
        type=float,
        default=DEFAULT_COVERAGE_TOLERANCE,
        help="Max alpha coverage delta vs rest (default: %(default)s)",
    )
    args = parser.parse_args(argv)
    path = args.render_dir / "limits.json"
    if not path.is_file():
        print(f"input error: {path} not found", file=sys.stderr)
        return 2
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        renders = data["renders"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"input error: {path}: {exc}", file=sys.stderr)
        return 2
    header = f"{'check':<28} {'result':<6} detail"
    print(header)
    print("-" * len(header))
    checks = check_limits(data)
    print(
        f"{'mirror (scale.x > 0)':<28} {'PASS' if checks.passed else 'FAIL':<6} "
        f"{'; '.join(checks.reasons[:2])}"
    )
    completeness = completeness_check(data)
    print(
        f"{'completeness (all renders)':<28} "
        f"{'PASS' if completeness.passed else 'FAIL':<6} "
        f"{'; '.join(completeness.reasons[:2])}"
    )
    sizes = {
        str(rig): (int(info.get("width", 0)), int(info.get("height", 0)))
        for rig, info in (data.get("rigs") or {}).items()
    }
    approved = _approved_paths(data, args.render_dir)
    # Per-render rows: rest IoU, then every channel limit's fragment/hole/coverage.
    rest_masks: dict[str, Mask] = {}
    rest_frames: dict[str, object] = {}
    gates = GateResult()
    for record in renders:
        name = f"{record.get('rig', '?')}/{record.get('label', 'render')}"
        row = GateResult()
        rig = str(record.get("rig"))
        if record.get("label") == "rest":
            iou_row, rest_mask = rest_iou_check(
                record, args.render_dir, sizes.get(rig), approved.get(rig)
            )
            row.merge(iou_row)
            if rest_mask is not None:
                rest_masks[rig] = rest_mask
                rest_frames[rig] = record.get("frame")
        elif rig not in rest_masks:
            row.fail("no valid rest render to compare")
        else:
            row.merge(
                check_limits_record(
                    {**record, "rest_frame": rest_frames.get(rig)},
                    args.render_dir,
                    sizes.get(rig, (0, 0)),
                    args.coverage_tolerance,
                    rest_mask=rest_masks[rig],
                )
            )
        gates.merge(row)
        print(f"{name[:28]:<28} {'PASS' if row.passed else 'FAIL':<6} {'; '.join(row.reasons[:2])}")
    print(
        f"{'silhouette / fragments':<28} {'PASS' if gates.passed else 'FAIL':<6} "
        f"{'; '.join(gates.reasons[:2])}"
    )
    result = GateResult()
    result.merge(checks)
    result.merge(completeness)
    result.merge(gates)
    if result.passed:
        print("VERDICT: PASS")
        return 0
    print("VERDICT: FAIL")
    for reason in result.reasons:
        print(f"  - {reason}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

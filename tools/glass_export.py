"""Dev script: export a reliquary CRT glass still from youtube-pilot's cogitator.

Run once with youtube-pilot's own interpreter (``cogitator.py`` needs numpy)::

    ~/lab/youtube-pilot/.venv/bin/python tools/glass_export.py \\
        --source ~/lab/youtube-pilot --out assets/sets/reliquary_v1/glass

The default run validates the spec with ``check_glass_fit``, draws a 770x584 glass
as ``cogitator.demo()`` does (0.03 grey frame, ``Glass.draw(f, 1.3, 0.8)``), bakes
scanlines (every 5th row times 0.60) and writes ``pict-display.png`` plus
``spec.json`` (the spec and the PNG's sha256).

Per-shot glass for a slice uses ``--spec-file <json> --out-dir <dir> --name <stem>
[--width W --height H]`` and writes ``<stem>.png`` + ``<stem>.spec.json``.
``--engine public`` (the default without ``--source``) renders 1280x960 with
``slate_stage.glass_layout`` and needs no cogitator; ``--camera`` picks the font floors.
Config parsing is pure stdlib; ``numpy``/``cogitator`` load only inside ``export_glass``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path

SIZE = (770, 584)
SCANLINE_EVERY = 5
SCANLINE_GAIN = 0.60
SPEC = {
    "status": "STANDBY",
    "status_tone": "amber",
    "kicker": "RELIQUARY",
    "emblem": True,
    "title": ["RELIQUARY", "·", "SET V1"],
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=None, type=Path, help="youtube-pilot checkout")
    parser.add_argument("--engine", choices=("cogitator", "public"), default=None)
    parser.add_argument("--camera", choices=("cog_feed", "cog_wide"), default="cog_feed")
    parser.add_argument("--font-dir", default=None, type=Path)
    parser.add_argument("--asset-root", default=None, type=Path)
    parser.add_argument("--out", default=None, type=Path, help="output directory")
    parser.add_argument("--out-dir", default=None, type=Path, help="output directory (alias)")
    parser.add_argument("--spec-file", default=None, type=Path, help="glass spec JSON")
    parser.add_argument("--name", default=None, type=str, help="output file stem")
    parser.add_argument("--width", default=None, type=int)
    parser.add_argument("--height", default=None, type=int)
    return parser


def resolve_export_config(
    args: argparse.Namespace, parser: argparse.ArgumentParser
) -> tuple[Path | None, Path, dict, str | None, tuple[int, int]]:
    out_dir = args.out_dir or args.out
    if out_dir is None:
        parser.error("one of --out or --out-dir is required")
    name = args.name
    if name is not None and (
        name in {"", ".", ".."} or any(c in name for c in "/\\") or Path(name).name != name
    ):
        parser.error(f"--name must be a plain filename stem, got {name!r}")
    if args.spec_file is not None:
        spec = json.loads(args.spec_file.read_text(encoding="utf-8"))
    else:
        spec = dict(SPEC)
    engine = args.engine or ("cogitator" if args.source is not None else "public")
    if engine == "cogitator" and args.source is None:
        parser.error("--engine cogitator requires --source")
    default = SIZE if engine == "cogitator" else (1280, 960)
    size = (args.width or default[0], args.height or default[1])
    source = args.source.expanduser() if args.source is not None else None
    return source, out_dir.expanduser(), spec, args.name, size


def export_glass(
    source: Path, spec: dict, out_dir: Path, name: str | None, size: tuple[int, int]
) -> Path:
    sys.path.insert(0, str(source / "scripts"))
    import numpy as np
    from cogitator import Glass, check_glass_fit
    from PIL import Image

    boxed = {**spec, "box": [0, 0, size[0], size[1]]}
    check_glass_fit(boxed)
    glass = Glass(boxed)
    frame = np.full((size[1], size[0], 3), 0.03, np.float32)
    glass.draw(frame, 1.3, 0.8)
    frame[::SCANLINE_EVERY] *= SCANLINE_GAIN
    pixels = (np.clip(frame, 0, 1) * 255).astype(np.uint8)

    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / (f"{name}.png" if name else "pict-display.png")
    Image.fromarray(pixels).save(png)
    digest = hashlib.sha256(png.read_bytes()).hexdigest()
    record = {
        "spec": spec,
        "size": list(size),
        "scanlines": {"every": SCANLINE_EVERY, "gain": SCANLINE_GAIN},
        "png": png.name,
        "sha256": digest,
    }
    spec_path = out_dir / (f"{name}.spec.json" if name else "spec.json")
    spec_path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {png} sha256={digest}")
    return png


def export_glass_public(
    spec: dict,
    out_dir: Path,
    name: str | None,
    size: tuple[int, int],
    camera: str = "cog_feed",
    font_dir: Path | None = None,
    asset_root: Path | None = None,
) -> Path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from slate_stage.glass_layout import render_card

    img, report = render_card(
        spec, camera=camera, size=size, font_dir=font_dir, asset_root=asset_root
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / (f"{name}.png" if name else "pict-display.png")
    img.save(png)
    digest = hashlib.sha256(png.read_bytes()).hexdigest()
    record = {"spec": spec, "size": list(size), "png": png.name, "sha256": digest}
    record["layout"] = {**asdict(report), "safe_box": list(report.safe_box)}
    spec_path = out_dir / (f"{name}.spec.json" if name else "spec.json")
    spec_path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {png} sha256={digest}")
    return png


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    source, out_dir, spec, name, size = resolve_export_config(args, parser)
    engine = args.engine or ("cogitator" if source is not None else "public")
    if engine == "cogitator":
        try:
            export_glass(source, spec, out_dir, name, size)
        except Exception as exc:  # cogitator raises assorted types; one exit-2 contract
            print(f"glass_export: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 2
        return 0
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from slate_stage.glass_layout import GlassLayoutError

    try:
        export_glass_public(spec, out_dir, name, size, args.camera, args.font_dir, args.asset_root)
    except GlassLayoutError as exc:
        print(f"glass_export: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

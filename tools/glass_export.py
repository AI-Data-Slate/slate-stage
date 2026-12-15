"""Dev script: export a reliquary CRT glass still from youtube-pilot's cogitator.

Run once with youtube-pilot's own interpreter (``cogitator.py`` needs numpy)::

    ~/lab/youtube-pilot/.venv/bin/python tools/glass_export.py \\
        --source ~/lab/youtube-pilot --out assets/sets/reliquary_v1/glass

The default run validates the spec with ``check_glass_fit``, draws a 770x584 glass
as ``cogitator.demo()`` does (0.03 grey frame, ``Glass.draw(f, 1.3, 0.8)``), bakes
scanlines (every 5th row times 0.60) and writes ``pict-display.png`` plus
``spec.json`` (the spec and the PNG's sha256).

Per-shot glass for a slice uses ``--spec-file <json> --out-dir <dir> --name <stem>
[--width W --height H]`` and writes ``<stem>.png`` + ``<stem>.spec.json``. Config
parsing is pure stdlib; ``numpy``/``cogitator`` load only inside ``export_glass``.
Nothing in ``slate_stage/``, ``blender/`` or the tests imports this file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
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
    parser.add_argument("--source", required=True, type=Path, help="youtube-pilot checkout")
    parser.add_argument("--out", default=None, type=Path, help="output directory")
    parser.add_argument("--out-dir", default=None, type=Path, help="output directory (alias)")
    parser.add_argument("--spec-file", default=None, type=Path, help="glass spec JSON")
    parser.add_argument("--name", default=None, type=str, help="output file stem")
    parser.add_argument("--width", default=SIZE[0], type=int)
    parser.add_argument("--height", default=SIZE[1], type=int)
    return parser


def resolve_export_config(
    args: argparse.Namespace, parser: argparse.ArgumentParser
) -> tuple[Path, Path, dict, str | None, tuple[int, int]]:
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
    return (
        args.source.expanduser(),
        out_dir.expanduser(),
        spec,
        args.name,
        (args.width, args.height),
    )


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


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    source, out_dir, spec, name, size = resolve_export_config(args, parser)
    export_glass(source, spec, out_dir, name, size)
    return 0


if __name__ == "__main__":
    sys.exit(main())

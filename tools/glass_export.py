"""Dev script: export the reliquary CRT glass still from youtube-pilot's cogitator.

Run once with youtube-pilot's own interpreter (``cogitator.py`` needs numpy)::

    ~/lab/youtube-pilot/.venv/bin/python tools/glass_export.py \\
        --source ~/lab/youtube-pilot --out assets/sets/reliquary_v1/glass

It validates the spec with ``check_glass_fit``, draws a 770x584 glass as
``cogitator.demo()`` does (0.03 grey frame, ``Glass.draw(f, 1.3, 0.8)``), bakes
scanlines (every 5th row times 0.60) and writes ``pict-display.png`` plus
``spec.json`` (the spec and the PNG's sha256). Nothing in ``slate_stage/``,
``blender/`` or the tests imports this file; the tests read only the committed PNG.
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="youtube-pilot checkout")
    parser.add_argument("--out", required=True, type=Path, help="output directory")
    args = parser.parse_args(argv)

    sys.path.insert(0, str(args.source.expanduser() / "scripts"))
    import numpy as np
    from cogitator import Glass, check_glass_fit
    from PIL import Image

    boxed = {**SPEC, "box": [0, 0, *SIZE]}
    check_glass_fit(boxed)
    glass = Glass(boxed)
    frame = np.full((SIZE[1], SIZE[0], 3), 0.03, np.float32)
    glass.draw(frame, 1.3, 0.8)
    frame[::SCANLINE_EVERY] *= SCANLINE_GAIN
    pixels = (np.clip(frame, 0, 1) * 255).astype(np.uint8)

    out = args.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    png = out / "pict-display.png"
    Image.fromarray(pixels).save(png)
    digest = hashlib.sha256(png.read_bytes()).hexdigest()
    spec = {
        "spec": SPEC,
        "size": list(SIZE),
        "scanlines": {"every": SCANLINE_EVERY, "gain": SCANLINE_GAIN},
        "png": png.name,
        "sha256": digest,
    }
    (out / "spec.json").write_text(json.dumps(spec, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {png} sha256={digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

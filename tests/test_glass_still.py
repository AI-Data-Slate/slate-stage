"""The committed glass still matches its spec.json."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from PIL import Image, ImageStat

GLASS = Path(__file__).resolve().parent.parent / "assets" / "sets" / "reliquary_v1" / "glass"


def test_png_size_is_770x584():
    with Image.open(GLASS / "pict-display.png") as image:
        assert image.size == (770, 584)


def test_png_sha256_matches_spec_json():
    spec = json.loads((GLASS / "spec.json").read_text())
    digest = hashlib.sha256((GLASS / "pict-display.png").read_bytes()).hexdigest()
    assert digest == spec["sha256"]
    assert spec["size"] == [770, 584]


def test_spec_is_the_reliquary_standby_spec():
    spec = json.loads((GLASS / "spec.json").read_text())["spec"]
    assert spec["status"] == "STANDBY"
    assert spec["title"] == ["RELIQUARY", "·", "SET V1"]


def test_still_is_green_dominant():
    with Image.open(GLASS / "pict-display.png") as image:
        r, g, b = ImageStat.Stat(image.convert("RGB")).sum
    assert g > r and g > b

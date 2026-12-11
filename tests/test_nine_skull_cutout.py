"""RED tests: skull layer excludes jaw pixels so jaw rotation is visible."""

from __future__ import annotations

import json
from pathlib import Path

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def _rig():
    return json.loads((FIXTURES / "rig_R045.json").read_text(encoding="utf-8"))


def test_skull_layer_tiles_full_frame_without_jaw_region():
    from slate_stage.rigs.nine_layout import layout_for_rig

    rig = _rig()
    layout = layout_for_rig(rig)
    pieces = layout.skull_cards
    assert len(pieces) >= 4
    jaw = layout.jaw_card.uv_crop
    x0, y0, x1, y1 = jaw
    # No skull piece may cover the jaw card's interior, or the static pixels
    # would show through when the jaw rotates and the movement would vanish.
    for piece in pieces:
        px0, py0, px1, py1 = piece.uv_crop
        overlap_x = min(px1, x1) - max(px0, x0)
        overlap_y = min(py1, y1) - max(py0, y0)
        assert overlap_x <= 1.01 or overlap_y <= 1.01, piece

"""Regression: the static skull card spans the frame; jaw/scroll split clips."""
from __future__ import annotations

import json
from pathlib import Path

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def _rig():
    return json.loads((FIXTURES / "rig_R045.json").read_text(encoding="utf-8"))


def test_skull_card_spans_full_frame_and_jaw_scroll_clips_do_not_overlap():
    from slate_stage.rigs.nine_layout import layout_for_rig

    layout = layout_for_rig(_rig())
    skull = layout.skull_card.uv_crop
    assert skull[0] == 0.0 and skull[1] == 0.0
    assert skull[2] == 100.0
    jaw = layout.jaw_card.uv_crop
    scroll = layout.scroll_card.uv_crop
    assert jaw[3] <= scroll[1], "jaw pixels must stop at the scroll clip line"

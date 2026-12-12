"""Nine must clear the floor across the whole valid hover range."""

from __future__ import annotations

from blender.rigs.nine import NINE_FLOAT_CLEARANCE_M
from slate_stage.perform.channels import CHANNEL_SPECS


def test_scroll_clears_floor_at_hover_min():
    hover_min = CHANNEL_SPECS["nine"]["hover"]["min"]
    assert NINE_FLOAT_CLEARANCE_M + hover_min > 0

"""Keep the two Blender entry modules under their line budget."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUDGET = 400


def _lines(rel: str) -> int:
    return len((ROOT / rel).read_text().splitlines())


def test_director_within_budget():
    assert _lines("blender/director.py") <= BUDGET


def test_ops_perform_within_budget():
    assert _lines("blender/ops_perform.py") <= BUDGET

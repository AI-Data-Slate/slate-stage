"""QA projection and the Blender camera rig must aim a stub camera identically."""

from __future__ import annotations

import math

from slate_stage.camera_program import STUB_LOOKAT, STUB_Y
from slate_stage.qa.geometry import camera_basis, project


def test_zero_rotation_camera_looks_at_shared_target():
    pos = (0.0, STUB_Y, 1.5)
    basis = camera_basis(pos, (0.0, 0.0, 0.0))
    # The shared look-at point projects to the exact frame centre.
    x, y = project(STUB_LOOKAT, pos, basis, 320, 180)
    assert math.isclose(x, 160, abs_tol=1e-6)
    assert math.isclose(y, 90, abs_tol=1e-6)


def test_stub_lookat_matches_camera_rig_source():
    import re
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "blender" / "camera_rig.py").read_text()
    assert "STUB_LOOKAT" in src
    assert not re.search(r"Vector\(\(0\.0, 0\.0, [0-9.]+\)\)", src)

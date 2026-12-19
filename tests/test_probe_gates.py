"""Scene health probe gate (``slate_stage.qa.probe_gates``) and pure probe helpers."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

from slate_stage.qa import probe_gates as pg
from slate_stage.tools import stage_build as sb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "blender"))
import probe_scene  # noqa: E402

GOOD = {
    "schema": 1,
    "color_management": {"view_transform": "Standard", "look": "None"},
    "units": {"system": "METRIC", "scale_length": 1.0, "length_unit": "METERS"},
    "bounds": {"min": [-1.0, -2.0, 0.0], "max": [1.0, 2.0, 3.0]},
    "missing_images": [],
    "unresolved_sequences": [],
    "missing_libraries": [],
    "device": {"type": "NONE", "strict": False},
}


def run(tmp_path: Path, probe, *extra: str) -> tuple[int, dict | None]:
    path = tmp_path / "probe.json"
    path.write_text(probe if isinstance(probe, str) else json.dumps(probe))
    code = pg.main([str(path), *extra])
    out = tmp_path / "qa_probe.json"
    return code, (json.loads(out.read_text()) if out.exists() else None)


def mutated(**changes) -> dict:
    probe = copy.deepcopy(GOOD)
    for key, value in changes.items():
        probe[key] = value
    return probe


def test_pass(tmp_path):
    code, receipt = run(tmp_path, GOOD)
    assert code == 0
    assert receipt["passed"] is True and receipt["reasons"] == []
    assert receipt["probe_path"].endswith("probe.json")
    assert all(c["passed"] for c in receipt["checks"].values())


@pytest.mark.parametrize("key", ["missing_images", "missing_libraries", "unresolved_sequences"])
def test_missing_assets_fail_and_waive(tmp_path, key):
    probe = mutated(**{key: ["thing"]})
    code, receipt = run(tmp_path, probe)
    assert code == 1 and not receipt["checks"][key]["passed"]
    code, receipt = run(tmp_path, probe, "--allow-missing-assets")
    assert code == 0 and receipt["checks"][key]["waived"] is True


def test_unit_scale_fail(tmp_path):
    code, receipt = run(tmp_path, mutated(units={"scale_length": 0.01}))
    assert code == 1 and not receipt["checks"]["unit_scale"]["passed"]


@pytest.mark.parametrize(
    "cm",
    [
        {"view_transform": "AgX", "look": "None"},
        {"view_transform": "Standard", "look": "AgX - High Contrast"},
    ],
)
def test_color_management_fail(tmp_path, cm):
    code, receipt = run(tmp_path, mutated(color_management=cm))
    assert code == 1 and not receipt["checks"]["color_management"]["passed"]


@pytest.mark.parametrize(
    "bounds",
    [
        None,
        {"min": [0, 0, None], "max": [1, 1, 1]},
        {"min": [0, 0, 0], "max": [1, 1]},
        {"min": [2, 0, 0], "max": [1, 1, 1]},
    ],
)
def test_bad_bounds_fail(tmp_path, bounds):
    code, receipt = run(tmp_path, mutated(bounds=bounds))
    assert code == 1 and not receipt["checks"]["bounds"]["passed"]


def test_nan_bounds_fail(tmp_path):
    text = json.dumps(GOOD).replace("-1.0", "NaN")
    code, receipt = run(tmp_path, text)
    assert code == 1 and not receipt["checks"]["bounds"]["passed"]


def test_strict_device(tmp_path):
    code, _ = run(tmp_path, mutated(device={"type": "CPU", "strict": True}))
    assert code == 1
    code, _ = run(tmp_path, mutated(device={"type": "METAL", "strict": True}))
    assert code == 0


@pytest.mark.parametrize("text", ["{not json", "[]", "null", json.dumps({"units": {}})])
def test_malformed_exit_2(tmp_path, text):
    code, receipt = run(tmp_path, text)
    assert code == 2 and receipt is None


def test_missing_file_exit_2(tmp_path):
    assert pg.main([str(tmp_path / "nope.json")]) == 2


def test_wrong_list_type_exit_2(tmp_path):
    code, _ = run(tmp_path, mutated(missing_images="x"))
    assert code == 2


def test_merge_qa_accepts_receipt(tmp_path):
    (tmp_path / "render_metrics.json").write_text(
        json.dumps({"success": True, "verified_frames": 3, "planned_frames": 3})
    )
    run(tmp_path, GOOD)
    code, verdict = sb.merge_qa(tmp_path)
    assert code == 0 and verdict["checks"]["qa_probe"]["passed"] is True
    run(tmp_path, mutated(missing_images=["a"]))
    code, verdict = sb.merge_qa(tmp_path)
    assert code == 1 and verdict["checks"]["qa_probe"]["passed"] is False


def test_probe_helpers(tmp_path):
    assert probe_scene.HAS_BPY is False
    assert probe_scene.nonuniform_scale((1, 1, 2)) and not probe_scene.nonuniform_scale((2, 2, 2))
    assert probe_scene.world_bounds([]) is None
    assert probe_scene.world_bounds([(0, 1, 2), (3, 0, 5)]) == {
        "min": [0, 0, 2],
        "max": [3, 1, 5],
    }
    (tmp_path / "f_0001.png").write_bytes(b"")
    assert probe_scene.sequence_resolved(str(tmp_path / "f_0042.png"))
    assert not probe_scene.sequence_resolved(str(tmp_path / "g_0001.png"))


def test_director_stays_within_loc_budget():
    lines = (ROOT / "blender" / "director.py").read_text().splitlines()
    assert len(lines) <= 400
    assert (ROOT / "blender" / "probe_scene.py").read_text().count("\n") <= 400

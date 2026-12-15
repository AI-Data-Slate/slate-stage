"""Round-3 review regressions: baseline tags, inclusive tolerance, OptiX naming."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from bench import check_results as cr
from blender import profiles


def test_split_tag():
    assert cr.split_tag("eevee_show-l12") == ("eevee_show", 12)
    assert cr.split_tag("cycles_64") == ("cycles_64", None)


def test_every_recorded_baseline_compares_with_itself():
    for path in sorted(cr.RESULTS.glob("*.json")):
        host, _, profile = path.stem.partition("-")
        doc = json.loads(path.read_text())
        if doc.get("frames") != cr.BASELINE_FRAMES:
            continue
        out = cr.compare(host, profile, path)
        assert out["passed"] and out["delta_pct"] == 0.0, path.name


@pytest.mark.parametrize(("old", "new"), [(12.9502, 11.65518), (1.2448, 1.36928)])
def test_exact_ten_percent_boundary_is_inclusive(tmp_path, old, new):
    doc = json.loads((cr.RESULTS / "gaming-cycles_64.json").read_text())
    base = tmp_path / "gaming-cycles_64.json"
    base.write_text(json.dumps({**doc, "sec_per_frame": old}))
    run = tmp_path / "new.json"
    run.write_text(json.dumps({**doc, "sec_per_frame": new}))
    assert cr.compare("gaming", "cycles_64", run, results=tmp_path)["passed"]


def test_optix_device_without_nvidia_in_name_is_usable():
    dev = SimpleNamespace(type="OPTIX", name="Tesla T4")
    assert profiles._usable_gpu(dev, "OPTIX")
    assert not profiles._usable_gpu(SimpleNamespace(type="CPU", name="Tesla"), "OPTIX")

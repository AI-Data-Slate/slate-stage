"""bench/check_results.py: baseline comparison within the 10 % band (bpy-free)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from bench import check_results as cr


def _write(path: Path, **kw) -> Path:
    doc = {"host": "gaming", "profile": "cycles_64", "frames": 48, "sec_per_frame": 10.0}
    doc.update(kw)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc))
    return path


@pytest.fixture
def results(tmp_path):
    return _write(tmp_path / "results" / "gaming-cycles_64.json").parent


def test_real_recorded_baseline_loads():
    doc = json.loads((cr.RESULTS / "gaming-cycles_64.json").read_text())
    assert doc["sec_per_frame"] > 0 and doc["host"] == "gaming"


def test_within_band_passes(tmp_path, results):
    new = _write(tmp_path / "new.json", sec_per_frame=10.9)
    out = cr.compare("gaming", "cycles_64", new, results)
    assert out["passed"] is True and out["delta_pct"] == 9.0


def test_exactly_ten_percent_passes(tmp_path, results):
    new = _write(tmp_path / "new.json", sec_per_frame=11.0)
    assert cr.compare("gaming", "cycles_64", new, results)["passed"] is True


def test_faster_run_outside_band_also_fails(tmp_path, results):
    new = _write(tmp_path / "new.json", sec_per_frame=8.0)
    out = cr.compare("gaming", "cycles_64", new, results)
    assert out["passed"] is False and out["delta_pct"] == 20.0


def test_cli_exit_codes(tmp_path, results, capsys):
    ok = _write(tmp_path / "ok.json", sec_per_frame=10.5)
    bad = _write(tmp_path / "bad.json", sec_per_frame=12.0)
    base = ["--host", "gaming", "--profile", "cycles_64", "--results", str(results), "--check"]
    assert cr.main(base + ["--new", str(ok)]) == 0
    assert cr.main(base + ["--new", str(bad)]) == 1
    capsys.readouterr()
    # without --check a breach is reported but not an error
    assert cr.main(base[:-1] + ["--new", str(bad)]) == 0


@pytest.mark.parametrize("bad", [0, -1, "x", None, float("nan")])
def test_unusable_timing_is_usage_error(tmp_path, results, bad):
    new = _write(tmp_path / "new.json", sec_per_frame=bad)
    with pytest.raises(cr.CheckError):
        cr.compare("gaming", "cycles_64", new, results)


def test_frame_count_mismatch_refused(tmp_path, results):
    new = _write(tmp_path / "new.json", frames=12)
    with pytest.raises(cr.CheckError, match="frame count"):
        cr.compare("gaming", "cycles_64", new, results)


def test_host_mismatch_refused(tmp_path, results):
    new = _write(tmp_path / "new.json", host="mbp")
    with pytest.raises(cr.CheckError, match="host"):
        cr.compare("gaming", "cycles_64", new, results)


def test_missing_files_exit_2(tmp_path, results):
    argv = ["--host", "gaming", "--profile", "cycles_64", "--results", str(results)]
    assert cr.main(argv + ["--new", str(tmp_path / "nope.json")]) == 2
    new = _write(tmp_path / "n.json")
    assert (
        cr.main(
            [
                "--host",
                "gaming",
                "--profile",
                "eevee_fast",
                "--results",
                str(results),
                "--new",
                str(new),
            ]
        )
        == 2
    )


@pytest.mark.parametrize("drop", ["host", "profile"])
def test_missing_identity_refused(tmp_path, results, drop):
    new = _write(tmp_path / "new.json")
    doc = json.loads(new.read_text())
    del doc[drop]
    new.write_text(json.dumps(doc))
    with pytest.raises(cr.CheckError, match=drop):
        cr.compare("gaming", "cycles_64", new, results)


def test_matching_short_runs_refused(tmp_path):
    base = _write(tmp_path / "r" / "gaming-cycles_64.json", frames=12).parent
    new = _write(tmp_path / "new.json", frames=12)
    with pytest.raises(cr.CheckError, match="frame count"):
        cr.compare("gaming", "cycles_64", new, base)


@pytest.mark.parametrize("key", ["width", "height", "lights", "backend"])
def test_setting_mismatch_refused(tmp_path, key):
    base = _write(tmp_path / "r" / "gaming-cycles_64.json", **{key: 1}).parent
    new = _write(tmp_path / "new.json", **{key: 2})
    with pytest.raises(cr.CheckError, match=key):
        cr.compare("gaming", "cycles_64", new, base)

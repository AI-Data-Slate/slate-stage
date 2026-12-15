"""slate_stage.tools.qa_suite: device proof, gate aggregation, exit codes."""

from __future__ import annotations

import json

import pytest

from slate_stage.qa.ssim import UsageError
from slate_stage.tools import qa_suite as qs

GOOD = {"backend": "OPTIX", "device": "NVIDIA L4", "blender": "5.3.1"}


def _json(path, doc):
    path.write_text(json.dumps(doc))
    return path


def test_device_missing_telemetry_fails(tmp_path):
    assert qs.check_device(None)["passed"] is False


def test_device_good_linux(tmp_path):
    assert qs.check_device(_json(tmp_path / "d.json", GOOD), "linux")["passed"] is True


@pytest.mark.parametrize("name", ["llvmpipe (LLVM 15)", "Software Rasterizer", "SWRAST"])
def test_device_software_renderer_fails(tmp_path, name):
    res = qs.check_device(_json(tmp_path / "d.json", {**GOOD, "device": name}), "linux")
    assert res["passed"] is False and "software" in res["reason"]


def test_device_non_nvidia_linux_fails_but_ok_on_darwin(tmp_path):
    doc = {"backend": "METAL", "device": "Apple M4 Max", "blender": "5.3.1"}
    p = _json(tmp_path / "d.json", doc)
    assert qs.check_device(p, "linux")["passed"] is False
    assert qs.check_device(p, "darwin")["passed"] is True


@pytest.mark.parametrize("drop", ["backend", "device", "blender"])
def test_device_missing_key_fails(tmp_path, drop):
    doc = {k: v for k, v in GOOD.items() if k != drop}
    res = qs.check_device(_json(tmp_path / "d.json", doc), "linux")
    assert res["passed"] is False and drop in res["reason"]


def test_device_unreadable_is_usage_error(tmp_path):
    with pytest.raises(UsageError):
        qs.check_device(tmp_path / "nope.json")
    bad = tmp_path / "bad.json"
    bad.write_text("[1]")
    with pytest.raises(UsageError):
        qs.check_device(bad)


def test_recorded_baseline_counts_as_device_proof():
    from bench.check_results import RESULTS

    assert qs.check_device(RESULTS / "gaming-cycles_64.json", "win32")["passed"] is True


def _stub_gates(monkeypatch, passed=True, reasons=()):
    monkeypatch.setattr(
        qs.set_gates,
        "analyze",
        lambda *a, **k: {"passed": passed, "reasons": list(reasons), "checks": {}},
    )


def test_suite_passes_when_everything_passes(tmp_path, monkeypatch):
    _stub_gates(monkeypatch)
    dev = _json(tmp_path / "d.json", GOOD)
    res = qs.run_suite(tmp_path, tmp_path / "s.yaml", dev, "linux", colab_ledger=tmp_path / "c")
    assert res["passed"] and res["reasons"] == []
    assert res["checks"]["post_delta"]["skipped"] is True
    assert res["checks"]["budget"]["colab_cu_month_cap"] == 300.0


def test_suite_fails_without_device_even_if_gates_pass(tmp_path, monkeypatch):
    _stub_gates(monkeypatch)
    res = qs.run_suite(tmp_path, tmp_path / "s.yaml", None, "linux", colab_ledger=tmp_path / "c")
    assert res["passed"] is False and res["reasons"][0].startswith("device:")


def test_suite_propagates_gate_reasons(tmp_path, monkeypatch):
    _stub_gates(monkeypatch, False, ["black_frame: 1 of 3 frames fail (preview0002.png)"])
    dev = _json(tmp_path / "d.json", GOOD)
    res = qs.run_suite(tmp_path, tmp_path / "s.yaml", dev, "linux", colab_ledger=tmp_path / "c")
    assert res["passed"] is False and "black_frame" in res["reasons"][0]


def test_suite_post_pair_must_be_complete(tmp_path, monkeypatch):
    _stub_gates(monkeypatch)
    dev = _json(tmp_path / "d.json", GOOD)
    with pytest.raises(UsageError, match="together"):
        qs.run_suite(tmp_path, tmp_path / "s.yaml", dev, "linux", post_on=tmp_path / "a.png")


def test_suite_runs_post_delta(tmp_path, monkeypatch):
    _stub_gates(monkeypatch)
    monkeypatch.setattr(
        qs.post_delta,
        "compare",
        lambda a, b: {"passed": False, "ratio_drop": 0.0, "mean_abs_luma_diff": 0.0},
    )
    from PIL import Image

    for n in ("on.png", "off.png"):
        Image.new("RGB", (8, 8)).save(tmp_path / n)
    dev = _json(tmp_path / "d.json", GOOD)
    res = qs.run_suite(
        tmp_path, tmp_path / "s.yaml", dev, "linux",
        post_on=tmp_path / "on.png", post_off=tmp_path / "off.png", colab_ledger=tmp_path / "c",
    )  # fmt: skip
    assert res["passed"] is False and any(r.startswith("post_delta") for r in res["reasons"])


def test_cli_exit_codes(tmp_path, monkeypatch, capsys):
    _stub_gates(monkeypatch)
    dev = _json(tmp_path / "d.json", GOOD)
    base = [str(tmp_path), "--scene", str(tmp_path / "s.yaml"), "--expect-platform", "linux",
            "--colab-ledger", str(tmp_path / "c")]  # fmt: skip
    assert qs.main(base + ["--device-json", str(dev), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["passed"] is True
    assert qs.main(base) == 1
    assert qs.main(base + ["--device-json", str(tmp_path / "missing.json")]) == 2
    assert qs.main([]) == 2

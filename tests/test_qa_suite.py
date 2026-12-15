"""slate_stage.tools.qa_suite: host orchestration, mandatory gates, device proof, exit codes."""

from __future__ import annotations

import json

import pytest
from PIL import Image

from slate_stage.qa.ssim import UsageError
from slate_stage.tools import qa_suite as qs

GOOD = {"backend": "OPTIX", "device": "NVIDIA L4", "blender": "5.3.1"}


def _json(path, doc):
    path.write_text(json.dumps(doc))
    return path


def test_device_missing_telemetry_fails():
    assert qs.check_device(None)["passed"] is False


def test_device_good_linux(tmp_path):
    assert qs.check_device(_json(tmp_path / "d.json", GOOD), "linux")["passed"] is True


@pytest.mark.parametrize("name", ["llvmpipe (LLVM 15)", "Software Rasterizer", "SWRAST"])
def test_device_software_renderer_fails(tmp_path, name):
    res = qs.check_device(_json(tmp_path / "d.json", {**GOOD, "device": name}), "linux")
    assert res["passed"] is False and "software" in res["reason"]


def test_device_non_nvidia_linux_fails_but_ok_on_darwin(tmp_path):
    p = _json(tmp_path / "d.json", {"backend": "METAL", "device": "Apple M4 Max", "blender": "5"})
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


# --- plan / dry-run ----------------------------------------------------------------------


def _plan(host, tmp_path, **kw):
    return qs.plan(
        host, qs.REPO_ROOT, qs.REPO_ROOT / "out" / "qa_suite", kw.get("cues"), kw.get("perf")
    )


def test_plan_gaming_frees_gpu_everywhere_and_force_pulls():
    spec = _plan("gaming", None)
    cmds = [spec["preflight"], *[j["cmd"] for j in spec["jobs"] if j["cmd"]]]
    assert all("--free-gpu" in c for c in cmds)
    for job in spec["jobs"]:
        if job["pull"]:
            assert "--force-pull" in job["cmd"]
    assert any("--site-only" in c for c in cmds)
    assert sum("--site-only" in c for c in cmds) == 1


def test_plan_mbp_has_no_free_gpu_and_sync_is_optional():
    spec = _plan("mbp", None)
    assert all("--free-gpu" not in j["cmd"] for j in spec["jobs"])
    names = [j["name"] for j in spec["jobs"]]
    assert "sync" not in names
    with_sync = _plan("mbp", None, cues="c.json", perf="p.json")
    assert [j["name"] for j in with_sync["jobs"]][-1] == "sync"


def test_plan_show_run_is_48_frames_and_bare_plate_is_bare():
    spec = {j["name"]: j for j in _plan("mbp", None)["jobs"]}
    show = spec["set_gates"]["cmd"]
    assert show[show.index("--frames") + 1] == "48" and "--bare-set" not in show
    bare = spec["bare_plate_parity"]["cmd"]
    assert "--bare-set" in bare and bare[bare.index("--frames") + 1] == "1"


def test_cli_dry_run_prints_plan_and_writes_nothing(tmp_path, capsys):
    out = tmp_path / "r.json"
    assert qs.main(["--host", "mbp", "--out", str(out), "--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out)["host"] == "mbp" and not out.exists()


def test_cli_usage_errors(tmp_path):
    assert qs.main([]) == 2
    assert qs.main(["--host", "skavenblight", "--out", str(tmp_path / "r.json")]) == 2
    assert qs.main(["--host", "mbp", "--out", "r", "--cues", "c.json"]) == 2


# --- live run with a fake media-run ------------------------------------------------------


def _png(path, color=(128, 128, 128), size=(64, 36)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)


class FakeRunner:
    """Pretends to be media-run: records argv and 'pulls' files per scenario."""

    def __init__(self, root, rc=0, write_show=True, write_post=True, write_bare=True):
        self.root, self.rc = root, rc
        self.write_show, self.write_post, self.write_bare = write_show, write_post, write_bare
        self.calls: list[list[str]] = []

    def _dir(self, cmd):  # outputs are run-specific: taken from the command's --pull path
        return self.root / cmd[cmd.index("--pull") + 1]

    def __call__(self, cmd):
        self.calls.append(cmd)
        if "--site-only" in cmd or self.rc:
            return self.rc
        if "blender/post_check.py" in cmd and self.write_post:
            _png(self._dir(cmd) / "on.png")
            _png(self._dir(cmd) / "off.png", (10, 10, 10))
        if "--bare-set" in cmd:
            if self.write_bare:
                _png(self._dir(cmd) / "preview0001.png")
        elif "show" in cmd and self.write_show:
            for i in range(1, 49):
                _png(self._dir(cmd) / f"preview{i:04d}.png")
        return 0


def _suite(tmp_path, monkeypatch, runner, **kw):
    monkeypatch.setattr(qs.plate_parity, "DEFAULT_PLATE", tmp_path / "plate.png")
    monkeypatch.setattr(
        qs.set_gates, "analyze", lambda *a, **k: {"passed": True, "reasons": [], "checks": {}}
    )
    return qs.run_suite("mbp", tmp_path, tmp_path / "work", runner, **kw)


def _by_name(report):
    return {c["name"]: c for c in report["checks"]}


def test_missing_plate_fails_instead_of_skipping(tmp_path, monkeypatch):
    runner = FakeRunner(tmp_path)
    report = _suite(tmp_path, monkeypatch, runner)
    c = _by_name(report)["bare_plate_parity"]
    assert c["passed"] is False and "not staged" in c["details"] and report["passed"] is False


def test_short_show_sequence_fails(tmp_path, monkeypatch):
    runner = FakeRunner(tmp_path, write_show=False)
    report = _suite(tmp_path, monkeypatch, runner)
    assert _by_name(report)["set_gates"]["passed"] is False


def test_missing_post_images_fail_post_delta(tmp_path, monkeypatch):
    runner = FakeRunner(tmp_path, write_post=False)
    report = _suite(tmp_path, monkeypatch, runner)
    assert _by_name(report)["post_delta"]["passed"] is False


def test_failed_site_preflight_fails_everything(tmp_path, monkeypatch):
    runner = FakeRunner(tmp_path, rc=7)
    report = _suite(tmp_path, monkeypatch, runner)
    assert report["passed"] is False and _by_name(report)["optics_check"]["rc"] == 7


def test_full_pass_with_plate_and_device(tmp_path, monkeypatch):
    runner = FakeRunner(tmp_path)
    _png(tmp_path / "plate.png", size=(1920, 1080))
    monkeypatch.setattr(
        qs.plate_parity,
        "compare",
        lambda *a, **k: {"passed": True, "ssim": 0.9, "mean_luma_ratio": 1.0},
    )
    monkeypatch.setattr(
        qs.post_delta,
        "compare",
        lambda a, b: {"passed": True, "ratio_drop": 0.5, "mean_abs_luma_diff": 9.0},
    )
    dev = _json(tmp_path / "d.json", GOOD)
    report = _suite(tmp_path, monkeypatch, runner, device_json=dev, platform="linux")
    assert report["passed"] is True, report
    assert {c["name"] for c in report["checks"]} == {
        "optics_check", "post_check", "post_delta", "bare_plate_parity", "set_gates",
    }  # fmt: skip
    # pull targets are cleaned before dispatch
    assert not any("--site-only" in c for c in runner.calls[1:])


def test_cli_writes_report_and_exit_code(tmp_path, monkeypatch):
    monkeypatch.setattr(qs, "REPO_ROOT", tmp_path)
    runner = FakeRunner(tmp_path, rc=1)
    out = tmp_path / "report.json"
    assert qs.main(["--host", "gaming", "--out", str(out)], runner=runner) == 1
    doc = json.loads(out.read_text())
    assert doc["host"] == "gaming" and doc["passed"] is False


def test_stale_remote_frames_cannot_satisfy_a_new_run(tmp_path, monkeypatch):
    """Frames left in an old run's directory are ignored: outputs are per-run."""
    old = tmp_path / "work" / "20200101T000000-deadbeef" / "show_wide"
    for i in range(1, 49):
        _png(old / f"preview{i:04d}.png")
    report = _suite(tmp_path, monkeypatch, FakeRunner(tmp_path, write_show=False))
    assert _by_name(report)["set_gates"]["passed"] is False


def test_skipped_mandatory_flicker_gate_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(qs.plate_parity, "DEFAULT_PLATE", tmp_path / "plate.png")
    skipped = {"flicker": {"skipped": True, "passed": True, "reason": "no flame"}}
    monkeypatch.setattr(
        qs.set_gates,
        "analyze",
        lambda *a, **k: {"passed": True, "reasons": [], "checks": skipped},
    )
    report = qs.run_suite("mbp", tmp_path, tmp_path / "work", FakeRunner(tmp_path))
    gate = _by_name(report)["set_gates"]
    assert gate["passed"] is False and "flicker skipped" in gate["details"]


@pytest.mark.parametrize(
    ("backend", "device", "platform"),
    [("CPU", "Intel Xeon", "win32"), ("CPU", "Apple M4", "darwin"), ("NONE", "x", "win32")],
)
def test_cpu_telemetry_fails_on_every_platform(tmp_path, backend, device, platform):
    p = _json(tmp_path / "d.json", {"backend": backend, "device": device, "blender": "5"})
    assert qs.check_device(p, platform)["passed"] is False


def test_optix_tesla_t4_passes_on_linux(tmp_path):
    p = _json(tmp_path / "d.json", {"backend": "OPTIX", "device": "Tesla T4", "blender": "5"})
    assert qs.check_device(p, "linux")["passed"] is True

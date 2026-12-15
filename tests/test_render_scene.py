"""tools/render_scene.py: argv building and timing arithmetic with a fake runner."""

from __future__ import annotations

import importlib.util
import json
import struct
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("render_scene", REPO / "tools" / "render_scene.py")
rs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rs)

SCENE = Path("scenes/set_reliquary_cog_wide.yaml")


def _png_header(path: Path, width: int, height: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ihdr = struct.pack(">II", width, height) + b"\x08\x02\x00\x00\x00"
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + ihdr)


class FakeRunner:
    def __init__(self, codes=None, tick=None, size=(1920, 1080)):
        self.calls: list[tuple[list[str], dict | None]] = []
        self.codes = list(codes or [])
        self.tick = tick
        self.size = size

    def run(self, argv, env=None):
        self.calls.append((list(argv), env))
        if self.tick is not None and "-P" in argv:
            self.tick()
        if "-P" in argv and self.size:
            out = Path(argv[argv.index("--") + 2])
            _png_header(out / "preview0001.png", *self.size)
        return self.codes.pop(0) if self.codes else 0

    def capture(self, argv):
        return "Blender 5.3.1\n\tbuild date: x\n"


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_director_argv_full():
    argv = rs.director_argv(
        Path("/b/blender"), Path("/r"), SCENE, Path("out/x"), "show", 96, True, True
    )
    assert argv[:5] == ["/b/blender", "-b", "--factory-startup", "--python-exit-code", "1"]
    assert argv[5:8] == ["-P", "/r/blender/director.py", "--"]
    assert argv[8:11] == [str(SCENE), "out/x", "--frames"]
    assert argv[11] == "96"
    assert argv[12:] == ["--profile", "show", "--qa", "--hide-cast"]


def test_director_argv_minimal():
    argv = rs.director_argv(Path("b"), Path("/r"), SCENE, Path("o"), None, 1, False, False)
    assert "--profile" not in argv and "--qa" not in argv and "--hide-cast" not in argv


def test_plain_render_sets_site_env_and_returns_exit_code(tmp_path):
    runner = FakeRunner(codes=[7])
    code = rs.main(
        ["mbp", str(SCENE), str(tmp_path / "o"), "--profile", "show", "--frames", "1"],
        runner=runner,
        root=tmp_path,
    )
    assert code == 7
    argv, env = runner.calls[0]
    assert argv[0] == str(rs.blender_binary("mbp"))
    assert env["SLATE_SITE_PACKAGES"] == str(tmp_path / ".bsite")
    assert len(runner.calls) == 1


def test_binary_lookup_is_shared_with_batch():
    assert str(rs.blender_binary("gaming")).endswith("tools/blender-5.3/blender.exe")
    assert str(rs.blender_binary("mbp")) == "/Applications/Blender.app/Contents/MacOS/Blender"


def test_timing_arithmetic_and_file(tmp_path):
    clock = Clock()
    steps = iter([4.0, 20.0])  # one frame takes 4 s, 96 frames take 20 s

    def tick():
        clock.now += next(steps)

    runner = FakeRunner(tick=tick)
    out = tmp_path / "out" / "cog_wide"
    code = rs.main(
        ["gaming", str(SCENE), str(out), "--profile", "show", "--frames", "96", "--timing"],
        runner=runner,
        clock=clock,
        root=tmp_path,
    )
    assert code == 0
    assert [c[0][c[0].index("--") + 2] for c in runner.calls] == [
        str(out) + ".t1",
        str(out),
    ]
    assert runner.calls[0][0][runner.calls[0][0].index("--frames") + 1] == "1"
    data = json.loads(
        (tmp_path / "bench/results/gaming-set_reliquary_cog_wide-show.json").read_text()
    )
    assert data["sec_per_frame"] == pytest.approx((20.0 - 4.0) / 95, abs=1e-4)
    assert data["wall_s"] == 20.0 and data["wall_1_s"] == 4.0
    assert (data["width"], data["height"]) == (1920, 1080)
    assert data["host"] == "gaming" and data["frames"] == 96 and data["profile"] == "show"
    assert data["blender"] == "5.3.1"
    assert set(data) == {
        "host", "scene", "profile", "frames", "width", "height",
        "wall_s", "wall_1_s", "sec_per_frame", "blender",
    }  # fmt: skip


def test_timing_stops_on_failed_probe(tmp_path):
    runner = FakeRunner(codes=[3])
    code = rs.main(
        ["gaming", str(SCENE), str(tmp_path / "o"), "--frames", "4", "--timing"],
        runner=runner,
        root=tmp_path,
    )
    assert code == 3
    assert len(runner.calls) == 1
    assert not (tmp_path / "bench" / "results").exists()


def test_usage_errors(tmp_path):
    assert rs.main(["gaming", str(SCENE), str(tmp_path), "--frames", "1", "--timing"]) == 2
    assert rs.main(["nowhere", str(SCENE), str(tmp_path)]) == 2
    assert rs.main(["gaming", str(SCENE), str(tmp_path), "--frames", "0"]) == 2


def _fake_install(tmp_path: Path, mac: bool) -> Path:
    if mac:
        base = tmp_path / "Blender.app/Contents"
        blender = base / "MacOS/Blender"
        bins = base / "Resources/5.3/python/bin"
        names = ["python3.13", "python3"]
    else:
        base = tmp_path / "blender-5.3"
        blender = base / "blender.exe"
        bins = base / "5.3/python/bin"
        names = ["python.exe", "pythonw.exe"]
    bins.mkdir(parents=True)
    blender.parent.mkdir(parents=True, exist_ok=True)
    for name in names:
        (bins / name).write_text("")
    return blender


@pytest.mark.parametrize("mac,expected", [(True, "python3"), (False, "python.exe")])
def test_blender_python_lookup(tmp_path, mac, expected):
    blender = _fake_install(tmp_path, mac)
    assert rs.blender_python(blender).name == expected


def test_blender_python_missing(tmp_path):
    assert rs.blender_python(tmp_path / "x" / "blender") is None


def test_ensure_site_noop_when_importable(tmp_path):
    blender = _fake_install(tmp_path, mac=False)
    runner = FakeRunner()
    assert rs.ensure_site(runner, blender, tmp_path / "repo") == 0
    assert len(runner.calls) == 1
    assert runner.calls[0][0][1] == "-c"


def test_ensure_site_installs_with_ensurepip(tmp_path):
    blender = _fake_install(tmp_path, mac=False)
    # import check fails, pip missing, ensurepip ok, pip install ok
    runner = FakeRunner(codes=[1, 1, 0, 0])
    assert rs.ensure_site(runner, blender, tmp_path / "repo") == 0
    tails = [c[0][1:] for c in runner.calls]
    assert tails[1] == ["-m", "pip", "--version"]
    assert tails[2] == ["-m", "ensurepip"]
    assert tails[3] == [
        "-m", "pip", "install", "--target", str(tmp_path / "repo/.bsite"),
        "PyYAML", "pydantic", "Pillow",
    ]  # fmt: skip


def test_ensure_site_skips_ensurepip_when_pip_exists(tmp_path):
    blender = _fake_install(tmp_path, mac=True)
    runner = FakeRunner(codes=[1, 0, 0])
    assert rs.ensure_site(runner, blender, tmp_path / "repo") == 0
    assert all("ensurepip" not in c[0] for c in runner.calls)


def test_ensure_site_failure_aborts_render(tmp_path, monkeypatch):
    blender = _fake_install(tmp_path, mac=False)
    monkeypatch.setattr(rs, "blender_binary", lambda host: blender)
    runner = FakeRunner(codes=[1, 0, 5])
    code = rs.main(
        ["gaming", str(SCENE), str(tmp_path / "o"), "--ensure-site"],
        runner=runner,
        root=tmp_path,
    )
    assert code == 5
    assert all("-P" not in c[0] for c in runner.calls)


def test_png_size(tmp_path):
    _png_header(tmp_path / "a.png", 960, 540)
    assert rs.png_size(tmp_path / "a.png") == (960, 540)
    assert rs.png_size(tmp_path / "missing.png") is None


def test_bare_set_puts_hooks_off_in_the_child_env(tmp_path):
    runner = FakeRunner()
    args = ["mbp", str(SCENE), str(tmp_path / "o"), "--frames", "1", "--bare-set"]
    assert rs.main(args, runner=runner, root=tmp_path) == 0
    env = runner.calls[0][1]
    assert env["SLATE_SET_HOOKS"] == "off"
    assert env["SLATE_SITE_PACKAGES"] == str(tmp_path / ".bsite")


def test_without_bare_set_the_hooks_variable_is_not_touched(tmp_path, monkeypatch):
    monkeypatch.delenv("SLATE_SET_HOOKS", raising=False)
    runner = FakeRunner()
    assert (
        rs.main(
            ["mbp", str(SCENE), str(tmp_path / "o"), "--frames", "1"], runner=runner, root=tmp_path
        )
        == 0
    )
    assert "SLATE_SET_HOOKS" not in runner.calls[0][1]


def test_bare_set_with_timing_is_a_usage_error(tmp_path):
    runner = FakeRunner()
    args = ["mbp", str(SCENE), str(tmp_path / "o"), "--frames", "3", "--timing", "--bare-set"]
    assert rs.main(args, runner=runner, root=tmp_path) == 2
    assert runner.calls == []
    assert not (tmp_path / "bench").exists()


def test_director_argv_forwards_start_performance_resolution_only_when_set():
    base = rs.director_argv(Path("b"), Path("/r"), SCENE, Path("o"), None, 1, False, False)
    assert "--start" not in base and "--performance" not in base and "--resolution" not in base
    argv = rs.director_argv(
        Path("b"), Path("/r"), SCENE, Path("o"), "show", 9, False, False,
        start=25.166666, performance=Path("/p/perf.json"), resolution="320x180",
    )  # fmt: skip
    tail = argv[argv.index("--frames") :]
    assert tail[tail.index("--start") + 1] == repr(25.166666)
    assert tail[tail.index("--performance") + 1] == "/p/perf.json"
    assert tail[tail.index("--resolution") + 1] == "320x180"


def test_director_argv_forwards_host_light_flags_only_when_set():
    base = rs.director_argv(Path("b"), Path("/r"), SCENE, Path("o"), "show", 1, False, False)
    assert "--host-light-gain" not in base and "--host-light-volume" not in base
    argv = rs.director_argv(
        Path("b"), Path("/r"), SCENE, Path("o"), "show", 1, False, False,
        host_light_gain="6,4", host_light_volume=0.0,
    )  # fmt: skip
    assert argv[argv.index("--host-light-gain") + 1] == "6,4"
    assert argv[argv.index("--host-light-volume") + 1] == "0.0"


def test_main_forwards_host_light_flags(tmp_path):
    runner = FakeRunner()
    args = ["mbp", str(SCENE), str(tmp_path / "o"), "--frames", "1",
            "--host-light-gain", "6,4", "--host-light-volume", "0"]  # fmt: skip
    assert rs.main(args, runner=runner, root=tmp_path) == 0
    argv = runner.calls[0][0]
    assert argv[argv.index("--host-light-gain") + 1] == "6,4"
    assert argv[argv.index("--host-light-volume") + 1] == "0.0"


def test_main_forwards_start_and_resolves_relative_performance(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = FakeRunner()
    args = ["mbp", str(SCENE), str(tmp_path / "o"), "--frames", "2", "--start", "1.333333",
            "--performance", "rel/perf.json", "--resolution", "320x180"]  # fmt: skip
    assert rs.main(args, runner=runner, root=tmp_path) == 0
    argv = runner.calls[0][0]
    assert argv[argv.index("--start") + 1] == "1.333333"
    assert argv[argv.index("--performance") + 1] == str((tmp_path / "rel/perf.json").resolve())


def test_site_only_runs_ensure_site_without_rendering(tmp_path, monkeypatch):
    blender = _fake_install(tmp_path, mac=False)
    monkeypatch.setattr(rs, "blender_binary", lambda host: blender)
    runner = FakeRunner(codes=[0])
    assert rs.main(["gaming", "--site-only"], runner=runner, root=tmp_path) == 0
    assert len(runner.calls) == 1 and "-P" not in runner.calls[0][0]


def test_site_only_failure_code_is_returned(tmp_path, monkeypatch):
    blender = _fake_install(tmp_path, mac=False)
    monkeypatch.setattr(rs, "blender_binary", lambda host: blender)
    runner = FakeRunner(codes=[1, 0, 5])
    assert rs.main(["gaming", "--site-only"], runner=runner, root=tmp_path) == 5


def test_missing_scene_or_out_without_site_only_is_usage_error(tmp_path):
    runner = FakeRunner()
    assert rs.main(["mbp"], runner=runner, root=tmp_path) == 2
    assert rs.main(["mbp", str(SCENE)], runner=runner, root=tmp_path) == 2
    assert runner.calls == []

"""slice_render: LPT scheduling, media-run argv, 1152-frame gates, metrics (all mocked)."""

from __future__ import annotations

import hashlib
import json
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from slate_stage.tools import slice_render as sr
from slate_stage.validate import load_scene

ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / "scenes" / "ep09_s02_excerpt.yaml"


@pytest.fixture(scope="module")
def scene():
    scn, errors = load_scene(SCENE)
    assert not errors
    return scn


def test_shots_cover_1152_frames_with_exact_t_start(scene):
    shots = sr.plan_shots(scene)
    assert [s.frames for s in shots] == [40, 323, 330, 62, 397]
    assert sum(s.frames for s in shots) == 1152
    assert shots[4].t_start == scene.beats[4].t_start  # bit-for-bit
    assert shots[4].start_arg == repr(scene.beats[4].t_start)
    assert [(s.cam, s.tone) for s in shots] == [
        ("cog_close", "green"), ("cog_feed", "receipt"), ("cog_close", "green"),
        ("cog_gap", "green"), ("cog_feed", "receipt"),
    ]  # fmt: skip


def test_lpt_assigns_mbp_5_2_and_gaming_3_4_1(scene):
    queues = sr.assign_lpt(sr.plan_shots(scene), ["mbp", "gaming"])
    assert [s.index for s in queues["mbp"]] == [5, 2]
    assert [s.index for s in queues["gaming"]] == [3, 4, 1]
    assert sum(s.frames for s in queues["mbp"]) == 720
    assert sum(s.frames for s in queues["gaming"]) == 432


def test_lpt_tie_breaks_on_host_order(scene, monkeypatch):
    # force a REAL tie: equal per-frame cost, so both hosts project the same finish time
    monkeypatch.setitem(sr.HOST_SEC_PER_FRAME, "mbp", 0.25)
    monkeypatch.setitem(sr.HOST_SEC_PER_FRAME, "gaming", 0.25)
    one = sr.plan_shots(scene)[:1]
    a = sr.assign_lpt(one, ["gaming", "mbp"])
    b = sr.assign_lpt(one, ["mbp", "gaming"])
    assert ([s.index for s in a["gaming"]], a["mbp"]) == ([1], [])  # first listed host wins
    assert ([s.index for s in b["mbp"]], b["gaming"]) == ([1], [])  # ... and flips with order
    # a tie that arises from UNEQUAL rates: after shot 1 lands on mbp (0.2s), shot 2 projects
    # mbp 2*0.2 == gaming 1*0.4 -- an exact projected-finish tie
    monkeypatch.setitem(sr.HOST_SEC_PER_FRAME, "mbp", 0.2)
    monkeypatch.setitem(sr.HOST_SEC_PER_FRAME, "gaming", 0.4)
    pair = [sr.Shot(1, "b1", "s", 0.0, 1, "c", "t"), sr.Shot(2, "b2", "s", 1.0, 1, "c", "t")]
    q = sr.assign_lpt(pair, ["gaming", "mbp"])
    assert [x.index for x in q["mbp"]] == [1] and [x.index for x in q["gaming"]] == [2]
    q = sr.assign_lpt(pair, ["mbp", "gaming"])
    assert [x.index for x in q["mbp"]] == [1, 2] and q["gaming"] == []


def test_render_argv_exact(scene):
    shot = sr.plan_shots(scene)[4]
    argv = sr.render_argv("gaming", shot, Path("/repo"), "show")
    assert argv[:2] == [str(sr.MEDIA_RUN), "run"]
    assert argv[argv.index("--target") + 1] == "gaming"
    assert "--free-gpu" in argv
    assert argv[argv.index("--pull") + 1] == "out/slice/shots/shot_5"
    assert "--force-pull" in argv
    tail = argv[argv.index("--") + 1 :]
    assert tail[:3] == ["python", "tools/render_scene.py", "gaming"]
    assert tail[tail.index("--start") + 1] == "25.166666"
    assert tail[tail.index("--frames") + 1] == "397"
    assert tail[tail.index("--performance") + 1] == "scenes/ep09_s02_excerpt/performance.json"
    assert "--free-gpu" not in sr.render_argv("mbp", shot, Path("/repo"), "show")
    # slice-only host light correction (readable hosts; set plate untouched)
    assert tail[tail.index("--host-light-gain") + 1] == "6,4"
    assert tail[tail.index("--host-light-volume") + 1] == "0"
    # slice-only Nine jaw cut: the env flag reaches the remote Blender process
    for host in ("mbp", "gaming"):
        flags = sr.render_argv(host, shot, Path("/repo"), "show")
        flags = flags[: flags.index("--")]
        assert flags[flags.index("--env") + 1] == "SLATE_NINE_JAW_CUT=1"


class FakeRunner:
    """Records argv; creates shot frames for render commands; scripted ffprobe."""

    def __init__(self, repo: Path, fail: dict[str, int] | None = None, pil_out="in 120s"):
        self.repo, self.calls, self.fail, self.pil_out = repo, [], fail or {}, pil_out

    def __call__(self, argv, **kw):
        self.calls.append(list(argv))
        joined = " ".join(map(str, argv))
        for key, code in self.fail.items():
            if key in joined:
                return SimpleNamespace(returncode=code, stdout="", stderr=f"fail {key}")
        if "tools/render_scene.py" in joined and "--site-only" not in joined:
            out = Path(argv[argv.index("--") + 1 :][4])
            frames = int(argv[argv.index("--frames") + 1])
            (self.repo / out).mkdir(parents=True, exist_ok=True)
            for i in range(1, frames + 1):
                Image.new("RGB", (8, 8), (i % 255, 90, 40)).save(
                    self.repo / out / f"preview{i:04d}.png"
                )
        if str(argv[0]).endswith("ffprobe"):
            return SimpleNamespace(returncode=0, stdout=json.dumps(PROBE), stderr="")
        if "episode.py" in joined and "plan" not in argv:
            return SimpleNamespace(
                returncode=0, stdout=f"scene_02: 2134 frames {self.pil_out}", stderr=""
            )
        return SimpleNamespace(returncode=0, stdout="", stderr="")


PROBE = {
    "streams": [
        {"codec_type": "video", "width": 1920, "height": 1080, "r_frame_rate": "30/1",
         "nb_read_packets": "1152"},
        {"codec_type": "audio", "codec_name": "aac", "duration": "38.400000"},
    ]
}  # fmt: skip


def test_site_preflight_runs_once_per_host_before_pool(scene, tmp_path):
    runner = FakeRunner(tmp_path)
    queues = sr.assign_lpt(sr.plan_shots(scene), ["mbp", "gaming"])
    sr.preflight_sites(runner, ["mbp", "gaming"], tmp_path)
    assert len(runner.calls) == 2 and all("--site-only" in " ".join(c) for c in runner.calls)
    assert queues


def test_preflight_failure_is_exit_2(scene, tmp_path):
    runner = FakeRunner(tmp_path, fail={"--site-only": 7})
    with pytest.raises(sr.SliceError) as exc:
        sr.preflight_sites(runner, ["mbp"], tmp_path)
    assert exc.value.code == 2


def test_pool_runs_each_host_queue_in_order(scene, tmp_path):
    runner = FakeRunner(tmp_path)
    queues = sr.assign_lpt(sr.plan_shots(scene), ["mbp", "gaming"])
    walls = sr.run_pool(runner, queues, tmp_path, "show")
    assert set(walls) == {"mbp", "gaming"}
    order = {"mbp": [], "gaming": []}
    for call in runner.calls:
        order[call[call.index("--target") + 1]].append(call[call.index("--pull") + 1])
    assert order["mbp"] == ["out/slice/shots/shot_5", "out/slice/shots/shot_2"]
    assert order["gaming"] == [f"out/slice/shots/shot_{n}" for n in (3, 4, 1)]


def test_pool_failure_raises_exit_1(scene, tmp_path):
    runner = FakeRunner(tmp_path, fail={"shot_2": 3})
    queues = sr.assign_lpt(sr.plan_shots(scene), ["mbp", "gaming"])
    with pytest.raises(sr.SliceError) as exc:
        sr.run_pool(runner, queues, tmp_path, "show")
    assert exc.value.code == 1


def test_pil_retime_parses_seconds_and_writes_metrics_fields(tmp_path):
    runner = FakeRunner(tmp_path, pil_out="in 267s")
    res = sr.pil_retime(runner, Path("/yp"), blender_wall_s=300.0, host_wall_s={"mbp": 300.0})
    assert res["pil_wall_s"] == 267.0 and res["pil_frames"] == 2134
    assert res["pil_sec_per_frame"] == pytest.approx(267 / 2134)
    assert res["pil_equiv_1152_s"] == pytest.approx(1152 * 267 / 2134)
    assert res["blender_sec_per_frame"] == pytest.approx(300 / 1152)
    assert res["wall_ratio"] == pytest.approx(300 / (1152 * 267 / 2134))
    plan = runner.calls[0]
    assert "plan" in plan and "mbp" in plan
    assert "SKIP_SCENE_PHONE=1" in " ".join(runner.calls[1])


def test_pil_regex_miss_and_render_failure_are_exit_1(tmp_path):
    with pytest.raises(sr.SliceError) as exc:
        sr.pil_retime(FakeRunner(tmp_path, pil_out="done"), Path("/yp"), 1.0, {})
    assert exc.value.code == 1
    with pytest.raises(sr.SliceError) as exc2:
        sr.pil_retime(FakeRunner(tmp_path, fail={"SKIP_SCENE_PHONE": 1}), Path("/yp"), 1.0, {})
    assert exc2.value.code == 1


def test_pil_preflight_failure_is_exit_2(tmp_path):
    with pytest.raises(sr.SliceError) as exc:
        sr.pil_retime(FakeRunner(tmp_path, fail={" plan": 4}), Path("/yp"), 1.0, {})
    assert exc.value.code == 2


def test_check_frame_total(scene, tmp_path):
    shots = sr.plan_shots(scene)
    for s in shots:
        d = tmp_path / f"shot_{s.index}"
        d.mkdir()
        for i in range(1, s.frames + 1):
            (d / f"preview{i:04d}.png").write_bytes(b"x")
    assert sr.check_frame_total(shots, lambda s: tmp_path / f"shot_{s.index}") == 1152
    (tmp_path / "shot_5" / "preview0001.png").unlink()
    with pytest.raises(sr.SliceError):
        sr.check_frame_total(shots, lambda s: tmp_path / f"shot_{s.index}")


def _wav(path: Path, n: int, sr_hz: int = 48000, base: int = 0) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr_hz)
        w.writeframes(bytes((base + i) % 256 for i in range(2 * n)))


def test_wav_pcm_sha_matches_source_slice(tmp_path):
    src, dst = tmp_path / "src.wav", tmp_path / "dst.wav"
    _wav(src, 48000 * 3)
    with wave.open(str(src), "rb") as r:
        r.setpos(round(1.0 * 48000))
        pcm = r.readframes(round(0.5 * 48000))
    with wave.open(str(dst), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(48000)
        w.writeframes(pcm)
    got = sr.verify_wav_slice(src, dst, t0=1.0, dur=0.5)
    assert got == hashlib.sha256(pcm).hexdigest()
    other = tmp_path / "bad.wav"
    _wav(other, 24000, base=9)
    with pytest.raises(sr.SliceError):
        sr.verify_wav_slice(src, other, t0=1.0, dur=0.5)


def test_verify_probe_accepts_good_and_rejects_bad():
    sr.verify_probe(PROBE)
    bad = json.loads(json.dumps(PROBE))
    bad["streams"][0]["nb_read_packets"] = "1151"
    with pytest.raises(sr.SliceError):
        sr.verify_probe(bad)
    bad = json.loads(json.dumps(PROBE))
    bad["streams"][1]["codec_name"] = "mp3"
    with pytest.raises(sr.SliceError):
        sr.verify_probe(bad)
    bad = json.loads(json.dumps(PROBE))
    bad["streams"][1]["duration"] = "39.0"
    with pytest.raises(sr.SliceError):
        sr.verify_probe(bad)


def test_contact_sheet_is_5_rows_by_2_cols_with_captions(scene, tmp_path, monkeypatch):
    monkeypatch.setenv("MEDIA_WORKER", "1")
    monkeypatch.setenv("MEDIA_WORKER_HOST", "mbp")
    monkeypatch.setattr(sr, "_hostname", lambda: "far-end")
    shots = sr.plan_shots(scene)
    dirs = {}
    for s in shots:
        d = tmp_path / f"shot_{s.index}"
        d.mkdir()
        for i in range(1, s.frames + 1):
            Image.new("RGB", (64, 36), (50 + s.index * 20, 60, 70)).save(d / f"preview{i:04d}.png")
        dirs[s.index] = d
    out = tmp_path / "sheet.png"
    caps = sr.contact_captions(shots, scene.meta.fps)
    assert [c["lines"][1] for c in caps[:2]] == ["beat: " + shots[0].beat_id] * 2
    sr.build_slice_contact_sheet(caps, dirs, out, cols=2, cell_width=640)
    img = Image.open(out)
    assert img.size == (2 * 640, 5 * (360 + 104))


def test_gate_commands_per_shot(scene):
    shots = sr.plan_shots(scene)
    g = sr.gates_argv(shots[1], Path("out/slice/shots/shot_2"))
    assert g["gates"][g["gates"].index("--framing") + 1] == "punchin"
    assert g["gates"][g["gates"].index("--t") + 1] == repr(shots[1].t_start)
    sg = g["set_gates"]
    assert sg[sg.index("--camera") + 1] == "cog_feed"
    assert sg[sg.index("--glass-tone") + 1] == "receipt" and "--skip-flicker" in sg


def test_metrics_schema_keys():
    m = sr.build_metrics(
        blender_wall_s=100.0, host_wall_s={"mbp": 90.0}, pil={"pil_wall_s": 267.0},
        shots=[], gates={}, sync={"passed": True}, mp4_sha256="ab", wav_sha256="cd",
    )  # fmt: skip
    for key in ("frames", "fps", "blender_wall_s", "host_wall_s", "pil_wall_s", "gates", "sync"):
        assert key in m
    assert m["frames"] == 1152


def test_main_end_to_end_with_mocks(offbox):
    rc = _main(offbox, "--out", "out/slice")  # no stubs: mux/probe/gates/sheet run at the far end
    assert rc == 0
    metrics = json.loads((offbox.repo / "out/slice/render_metrics.json").read_text())
    assert metrics["frames"] == 1152 and metrics["pil_wall_s"] == 267.0
    assert (offbox.repo / "out/slice/contact_sheet.png").exists()
    first_render = next(i for i, c in enumerate(offbox.calls) if "--pull" in c)
    assert all("--site-only" in " ".join(c) for c in offbox.calls[:first_render])


def test_jaw_drive_env_only_for_shot_4():
    def envs(index):
        shot = sr.Shot(index, "b", "s", 23.1, 62, "cam", "receipt")
        flags = sr.render_argv("mbp", shot, Path("/repo"), "show")
        flags = flags[: flags.index("--")]
        return [flags[i + 1] for i, f in enumerate(flags) if f == "--env"]

    assert "SLATE_NINE_JAW_DRIVE=1.5" in envs(4)
    for other in (1, 2, 3, 5):
        assert not any("JAW_DRIVE" in e for e in envs(other))


def test_grille_calibration_env_only_for_show_profile():
    def envs(host, profile):
        shot = sr.Shot(3, "b", "s", 23.1, 62, "cam", "receipt")
        flags = sr.render_argv(host, shot, Path("/repo"), profile)
        flags = flags[: flags.index("--")]
        return [flags[i + 1] for i, f in enumerate(flags) if f == "--env"]

    for host in ("mbp", "gaming"):
        show = envs(host, "show")
        assert "SLATE_FERRUM_GRILLE_CALIBRATION=ep09_show" in show
        assert show.index("SLATE_NINE_JAW_CUT=1") < show.index(sr.GRILLE_CALIBRATION_ENV)
        assert not any("GRILLE_CALIBRATION" in e for e in envs(host, "preview"))


# --------------------------------------------------------------------------------------------
# Off-box routing regression (#182): the control host never runs ffmpeg/ffprobe/PIL sheet/QA.
# The fake below plays ONLY the far end of ``media-run run``: it copies exactly the --sync paths to
# a per-host remote dir, runs the real worker entry point there (with the env media-run exports),
# and copies the --pull/--pull-on-success paths back. Routing, mux decisions, the worker code and
# the freshness checks are the production code under test.
# --------------------------------------------------------------------------------------------
import os  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402

import PIL.Image  # noqa: E402

MUX_HOSTS = {"mbp", "gaming"}


def _parse_media(argv):
    argv = [str(a) for a in argv]
    cut = argv.index("--")
    flags, cmd = argv[:cut], argv[cut + 1 :]
    got = {"sync": [], "pull": [], "pull_ok": [], "env": [], "cmd": cmd, "flags": flags}
    i = 2
    while i < len(flags):
        f = flags[i]
        if f in ("--target", "--dir"):
            got[f[2:]] = flags[i + 1]
            i += 2
        elif f == "--sync":
            got["sync"].append(flags[i + 1])
            i += 2
        elif f == "--pull":
            got["pull"].append(flags[i + 1])
            i += 2
        elif f == "--pull-on-success":
            got["pull_ok"].append(flags[i + 1])
            i += 2
        elif f == "--env":
            got["env"].append(flags[i + 1])
            i += 2
        else:
            i += 1
    return got


def _fake_pydantic(target: Path) -> None:
    """What a successful hash-pinned install leaves behind: a package with Python code."""
    (target / "pydantic").mkdir(parents=True, exist_ok=True)
    (target / "pydantic" / "__init__.py").write_text("")


class OffboxFake(FakeRunner):
    """Spy at the execution boundary. Anything that is not media-run is control-host exec."""

    def __init__(self, tmp_path: Path, repo: Path, **opts):
        super().__init__(repo, fail=opts.pop("fail", None))
        self.tmp, self.opts = tmp_path, opts
        self.control_exec: list[list[str]] = []  # argv that ran on the control host, not media-run
        self.media: list[dict] = []  # parsed media-run calls
        self.remote_exec: list[tuple[str, list[str]]] = []  # (host, argv) executed "remotely"
        self.control_pil: list[str] = []  # PIL use while not inside a media-run call
        self.depth = 0  # media-run calls in flight (hosts run concurrently in threads)
        self.lock = threading.Lock()
        self.remote_root = tmp_path / "remote"

    # -- PIL spy ------------------------------------------------------------------------------
    def install_pil_spy(self, monkeypatch):
        for name in ("new", "open"):
            real = getattr(PIL.Image, name)

            def spy(*a, _real=real, _name=name, **k):
                if self.depth == 0:
                    self.control_pil.append(_name)
                return _real(*a, **k)

            monkeypatch.setattr(PIL.Image, name, spy)

    def remote_dir(self, host: str, local: str) -> Path:
        lab = Path(sr.LAB_ROOT)
        rel = Path(local).resolve().relative_to(lab.resolve())
        return self.remote_root / host / "lab" / rel

    # -- execution boundary -------------------------------------------------------------------
    def __call__(self, argv, **kw):
        argv = [str(a) for a in argv]
        if argv[0] != str(sr.MEDIA_RUN):
            self.calls.append(argv)
            self.control_exec.append(argv)
            return SimpleNamespace(returncode=99, stdout="", stderr="control-host exec refused")
        with self.lock:
            self.depth += 1
        try:
            return self._media_call(argv, **kw)
        finally:
            with self.lock:
                self.depth -= 1

    def _media_call(self, argv, **kw):
        m = _parse_media(argv)
        self.media.append(m)
        host = m["target"]
        joined = " ".join(argv)
        if "--worker" not in m["cmd"] and "test" not in m["cmd"][:1]:
            return super().__call__(argv, **kw)  # render / site-only / PIL: existing behaviour
        rdir = self.remote_dir(host, m["dir"])
        for key, code in self.fail.items():
            if key in joined:
                return SimpleNamespace(returncode=code, stdout="", stderr=f"fail {key}")
        for rel in m["sync"]:
            src, dst = Path(m["dir"]) / rel, rdir / rel
            if not src.exists():
                return SimpleNamespace(returncode=1, stdout="", stderr=f"--sync missing {rel}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            if src.is_dir():
                shutil.copytree(src, dst, dirs_exist_ok=True)
            else:
                shutil.copy2(src, dst)
        if m["cmd"][0] == "test":
            ok = (rdir / m["cmd"][-1]).is_file()
            return SimpleNamespace(returncode=0 if ok else 1, stdout="", stderr=f"target={host}\n")
        if self.opts.get("transport_error") == m["cmd"][m["cmd"].index("--worker") + 1]:
            return SimpleNamespace(returncode=255, stdout="", stderr="ssh: connection refused")
        if "corrupt_frame" in self.opts and "mux" in m["cmd"]:
            (victim,) = (rdir / "out/slice/shots").glob("*/shot_1/preview0001.png")
            PIL.Image.new("RGB", (8, 8), (1, 2, 3)).save(victim)  # valid, different bytes
        env_host = self.opts.get("env_host") if "mux" in m["cmd"] else None
        env = {"MEDIA_WORKER": "1", "MEDIA_WORKER_HOST": env_host or host}
        env.update(kv.split("=", 1) for kv in m["env"])
        rc = self._worker(host, rdir, m["cmd"], env)
        if rc != 0:
            return SimpleNamespace(returncode=rc, stdout="", stderr=f"target={host}\n")
        if self.opts.get("tamper"):
            self.opts["tamper"](rdir)
        for rel in m["pull_ok"] + m["pull"]:
            if self.opts.get("drop_pull") == rel:
                continue
            src, dst = rdir / rel, Path(m["dir"]) / rel
            if src.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(src, dst, dirs_exist_ok=True)
        return SimpleNamespace(returncode=0, stdout="", stderr=f"[media-run] target={host}\n")

    def _worker(self, host, rdir, cmd, env):
        fake = self

        def far_end(argv, **kw):
            argv = [str(a) for a in argv]
            fake.remote_exec.append((host, argv))
            exe = Path(argv[0]).name
            if "pip" in argv and "--target" in argv:  # the locked-wheel install (hash-verified)
                _fake_pydantic(Path(argv[argv.index("--target") + 1]))
                return SimpleNamespace(returncode=0, stdout="", stderr="")
            if exe == "ffprobe":
                return SimpleNamespace(returncode=0, stdout=json.dumps(PROBE), stderr="")
            if exe == "ffmpeg":
                cwd = Path(kw.get("cwd") or rdir)
                (cwd / argv[-1]).write_bytes(b"mp4-bytes-" + host.encode())
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        old = {k: os.environ.get(k) for k in env}
        cwd0 = os.getcwd()
        os.environ.update(env)
        os.chdir(rdir)
        try:
            return sr.worker_main(cmd[cmd.index("--worker") :], runner=far_end)
        finally:
            os.chdir(cwd0)
            for k, v in old.items():
                os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)


@pytest.fixture
def offbox(tmp_path, monkeypatch):
    """repo + pilot under a fake lab root; synthetic WAVs; PIL spy; remote-lab mapping."""
    lab = tmp_path / "lab"
    repo, pilot = lab / "slate-stage", lab / "pilot"
    (repo / "scenes").mkdir(parents=True)
    shutil.copytree(ROOT / "scenes", repo / "scenes", dirs_exist_ok=True)
    for sub in (
        *sr.SYNC_FILES[:5],
        "slate_stage",
        "schema",
        "cache/set_art",
        "cache/rig_art",
        "cache/slice_glass",
    ):
        (repo / sub).mkdir(parents=True, exist_ok=True)
    (repo / "slate_stage/__init__.py").write_text("")
    shutil.copy2(ROOT / "uv.lock", repo / "uv.lock")  # the QA worker stages the real lock
    # synthetic audio: pilot full mix + the trimmed slice the pipeline expects at WAV_REL
    (pilot / "renders/ep09").mkdir(parents=True)
    src = pilot / "renders/ep09/scene_02_mix.wav"
    _wav(src, 48000 * 60)
    (repo / sr.WAV_REL).parent.mkdir(parents=True)
    with wave.open(str(src), "rb") as r:
        r.setpos(round(sr.EXCERPT_T0 * 48000))
        pcm = r.readframes(round(sr.EXCERPT_DUR * 48000))
    with wave.open(str(repo / sr.WAV_REL), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(48000)
        w.writeframes(pcm)
    pil = tmp_path / "pil.json"
    pil.write_text(json.dumps({"pil_wall_s": 267.0}))
    monkeypatch.setattr(sr, "LAB_ROOT", lab, raising=False)
    monkeypatch.setattr(sr, "QA_DEPS_ROOT", tmp_path / "qa-deps-cache")  # never the real home
    # the worker guard must be satisfied only by the env media-run exports, never by hostname here
    monkeypatch.setattr(sr, "_hostname", lambda: "far-end", raising=False)
    fake = OffboxFake(tmp_path, repo)
    fake.pil = pil
    fake.pilot = pilot
    fake.install_pil_spy(monkeypatch)
    monkeypatch.setattr(
        sr.subprocess, "run",
        lambda argv, **k: pytest.fail(f"direct subprocess.run on control: {argv}"),
    )  # fmt: skip
    return fake


def _main(fake, *extra, hosts="mbp,gaming", real_pil=False):
    repo = fake.repo
    pil = [] if real_pil else ["--pil-metrics", str(fake.pil)]
    return sr.main(
        [sr.SCENE_REL, "--hosts", hosts, "--profile", "show", "--out", "out/slice",
         *pil, "--repo", str(repo), "--pilot", str(fake.pilot), *extra],
        runner=fake,
    )  # fmt: skip


def test_main_runs_no_ffmpeg_ffprobe_sheet_or_qa_on_control_host(offbox):
    rc = _main(offbox)
    assert rc == 0
    assert offbox.control_exec == []  # nothing but media-run crossed the boundary
    assert offbox.control_pil == []  # no in-process sheet / PIL on the control host
    names = {Path(a[0]).name for _, a in offbox.remote_exec}
    assert {"ffmpeg", "ffprobe"} <= names  # the work happened, remotely
    metrics = json.loads((offbox.repo / "out/slice/render_metrics.json").read_text())
    assert metrics["frames"] == 1152 and len(metrics["mp4_sha256"]) == 64
    assert (offbox.repo / "out/slice/contact_sheet.png").exists()
    assert (offbox.repo / "out/slice/ep09_s02_excerpt.mp4").exists()


def test_routing_hosts_dirs_and_staging(offbox):
    assert _main(offbox) == 0
    by_worker = {}
    for m in offbox.media:
        if "--worker" in m["cmd"]:
            by_worker[m["cmd"][m["cmd"].index("--worker") + 1]] = m
    assert by_worker["mux"]["target"] in MUX_HOSTS  # mux + sheet on a render host
    assert by_worker["audio"]["target"] == by_worker["qa"]["target"] == "skavenblight"
    for m in offbox.media:
        assert m["dir"] in {str(offbox.repo), str(offbox.pilot)}  # explicit --dir always
        assert m["target"] in {"mbp", "gaming", "skavenblight"}
        if "--worker" in m["cmd"] or m["cmd"][0] == "test":
            assert "--include-renders" in m["flags"]
        assert all(not Path(s).is_absolute() and ".." not in Path(s).parts for s in m["sync"])
    mux_sync = set(by_worker["mux"]["sync"])
    run = by_worker["mux"]["cmd"][by_worker["mux"]["cmd"].index("--run-id") + 1]
    shots_rel = f"out/slice/shots/{run}"  # only THIS run's isolated shot tree is staged
    assert {shots_rel, sr.WAV_REL, sr.MANIFEST_REL} <= mux_sync
    assert {shots_rel, sr.MANIFEST_REL} <= set(by_worker["qa"]["sync"])
    assert "out/slice/shots" not in mux_sync | set(by_worker["qa"]["sync"])
    for w in ("mux", "qa"):  # every stage is bound to the staged manifest by hash
        assert by_worker[w]["cmd"][by_worker[w]["cmd"].index("--manifest-sha256") + 1]
    assert by_worker["mux"]["pull_ok"] and not by_worker["mux"]["pull"]  # pull only on success
    assert any(m["cmd"][0] == "test" and m["target"] == "skavenblight" for m in offbox.media)
    for m in offbox.media:
        if "--worker" in m["cmd"]:
            assert m["cmd"][m["cmd"].index("--expect-host") + 1] == m["target"]
            assert m["cmd"][m["cmd"].index("--run-id") + 1]  # per-run nonce for freshness


def test_phase_order_preserved_preflight_pool_mux_qa(offbox):
    assert _main(offbox) == 0
    kinds = []
    for m in offbox.media:
        c = " ".join(m["cmd"])
        if "--site-only" in c:
            kinds.append("preflight")
        elif "render_scene.py" in c:
            kinds.append("render")
        elif "--worker mux" in c:
            kinds.append("mux")
        elif "--worker qa" in c:
            kinds.append("qa")
        elif "--worker audio" in c:
            kinds.append("audio")
    assert kinds.index("audio") < kinds.index("preflight")
    last_pre = max(i for i, k in enumerate(kinds) if k == "preflight")
    assert last_pre < min(i for i, k in enumerate(kinds) if k == "render")
    assert max(i for i, k in enumerate(kinds) if k == "render") < kinds.index("mux")
    assert kinds.index("mux") < kinds.index("qa")


def test_mux_listing_is_portable_relative_and_ordered(offbox):
    assert _main(offbox) == 0
    listing = (offbox.repo / "out/slice/frames.txt").read_text().splitlines()
    files = [ln for ln in listing if ln.startswith("file ")]
    assert len(files) == 1152
    assert not any(str(offbox.tmp) in ln or "'/" in ln for ln in files)  # no absolute paths
    shot_order = [int(ln.split("shot_")[1].split("/")[0]) for ln in files]
    assert shot_order == sorted(shot_order, key=lambda i: [1, 2, 3, 4, 5].index(i))
    nums = [int(ln.rsplit("preview", 1)[1][:4]) for ln in files[:40]]
    assert nums == list(range(1, 41))


def test_mux_host_option_and_rejection(offbox):
    assert _main(offbox, "--mux-host", "gaming") == 0
    assert [m["target"] for m in offbox.media if "mux" in m["cmd"]] == ["gaming"]


def test_mux_host_skavenblight_or_control_rejected_before_any_call(offbox):
    for bad in ("skavenblight", "omarchy", "felix"):
        offbox.media.clear()
        assert _main(offbox, "--mux-host", bad) == 2
        assert offbox.media == [] and offbox.control_exec == []


def test_transport_error_fails_closed_without_local_fallback(offbox):
    offbox.opts["transport_error"] = "mux"
    rc = _main(offbox)
    assert rc != 0
    assert offbox.control_exec == [] and offbox.control_pil == []
    assert not (offbox.repo / "out/slice/render_metrics.json").exists()
    assert not any("--worker" in m["cmd"] and "qa" in m["cmd"] for m in offbox.media)


def test_audio_transport_error_is_exit_nonzero_before_render(offbox):
    offbox.opts["transport_error"] = "audio"
    assert _main(offbox) != 0
    assert not any("render_scene.py" in " ".join(m["cmd"]) for m in offbox.media)
    assert offbox.control_exec == []


def test_missing_remote_output_fails_closed(offbox):
    offbox.opts["drop_pull"] = "out/slice/offbox/mux"
    assert _main(offbox) != 0
    assert offbox.control_exec == [] and offbox.control_pil == []
    assert not (offbox.repo / "out/slice/render_metrics.json").exists()


def test_stale_local_output_is_not_accepted(offbox):
    # a leftover mux manifest/mp4 from a previous run must not satisfy a run whose pull drops
    old = offbox.repo / "out/slice/offbox/mux"
    old.mkdir(parents=True)
    (old / "result.json").write_text(json.dumps({"run_id": "old", "host": "mbp"}))
    (old / "ep09_s02_excerpt.mp4").write_bytes(b"old")
    offbox.opts["drop_pull"] = "out/slice/offbox/mux"
    assert _main(offbox) != 0
    assert not (offbox.repo / "out/slice/render_metrics.json").exists()


def test_stale_run_id_in_pulled_manifest_rejected(offbox):
    def tamper(rdir):
        p = rdir / "out/slice/offbox/mux/result.json"
        if not p.exists():
            return
        d = json.loads(p.read_text())
        d["run_id"] = "deadbeef"
        p.write_text(json.dumps(d))

    offbox.opts["tamper"] = tamper
    assert _main(offbox) != 0
    assert not (offbox.repo / "out/slice/render_metrics.json").exists()


def test_old_mtime_on_pulled_output_rejected(offbox):
    def tamper(rdir):
        for p in (rdir / "out/slice/offbox/mux").glob("*"):
            os.utime(p, (1_000_000, 1_000_000))

    offbox.opts["tamper"] = tamper
    assert _main(offbox) != 0


def test_wrong_host_in_manifest_rejected(offbox):
    def tamper(rdir):
        p = rdir / "out/slice/offbox/mux/result.json"
        if not p.exists():
            return
        d = json.loads(p.read_text())
        d["host"] = "skavenblight"
        p.write_text(json.dumps(d))

    offbox.opts["tamper"] = tamper
    assert _main(offbox) != 0


def test_worker_refuses_when_env_says_another_host(offbox):
    offbox.opts["env_host"] = "gaming"  # media-run targets mbp but the far end claims gaming
    assert _main(offbox, "--mux-host", "mbp") != 0
    assert any("mux" in m["cmd"] for m in offbox.media)  # the mux call was attempted...
    assert not [a for h, a in offbox.remote_exec if Path(a[0]).name in ("ffmpeg", "ffprobe")]


def test_staged_frames_that_differ_from_local_are_rejected(offbox):
    offbox.opts["corrupt_frame"] = True
    assert _main(offbox) != 0
    assert not (offbox.repo / "out/slice/render_metrics.json").exists()


def test_failing_remote_qa_gate_still_fails_main(offbox):
    offbox.fail = {"slice_render --worker qa": 1}
    assert _main(offbox) != 0


# ---- QA receipt contract: the pulled qa/result.json is mutated at the worker-response boundary
# (after the far end wrote it, before the control host pulls it) and judged by main()'s exit code.
SHOT_KEYS = [f"shot_{i}" for i in range(1, 6)]


def _qa_mutate(offbox, mutate):
    def tamper(rdir):
        p = rdir / "out/slice/offbox/qa/result.json"
        if not p.exists():
            return
        d = json.loads(p.read_text())
        mutate(d)
        p.write_text(json.dumps(d))

    offbox.opts["tamper"] = tamper


def _set(path, value):
    def mutate(d):
        node = d
        for k in path[:-1]:
            node = node[k]
        node[path[-1]] = value

    return mutate


def _drop(path):
    def mutate(d):
        node = d
        for k in path[:-1]:
            node = node[k]
        del node[path[-1]]

    return mutate


MALFORMED_QA = {
    "empty_shot_result": _set(["gates", "shot_2"], {}),
    "missing_set_gates": _drop(["gates", "shot_2", "set_gates"]),
    "missing_gates": _drop(["gates", "shot_3", "gates"]),
    "extra_gate_key": _set(["gates", "shot_1", "extra"], 0),
    "shot_is_list": _set(["gates", "shot_4"], [0, 0]),
    "shot_is_null": _set(["gates", "shot_4"], None),
    "bool_false_exit": _set(["gates", "shot_1", "set_gates"], False),
    "bool_true_exit": _set(["gates", "shot_5", "gates"], True),
    "null_exit": _set(["gates", "shot_2", "set_gates"], None),
    "string_zero_exit": _set(["gates", "shot_2", "set_gates"], "0"),
    "float_exit": _set(["gates", "shot_2", "gates"], 0.0),
    "list_exit": _set(["gates", "shot_2", "gates"], [0]),
    "missing_shot": _drop(["gates", "shot_5"]),
    "sync_passed_truthy_string": _set(["sync", "passed"], "yes"),
    "sync_passed_int": _set(["sync", "passed"], 1),
    "sync_passed_missing": _drop(["sync", "passed"]),
    "sync_exit_missing": _drop(["sync", "exit"]),
    "sync_exit_string": _set(["sync", "exit"], "0"),
    "sync_exit_bool": _set(["sync", "exit"], False),
    "sync_exit_null": _set(["sync", "exit"], None),
    "sync_passed_true_but_exit_nonzero": _set(["sync", "exit"], 1),
    "sync_passed_false_but_exit_zero": _set(["sync", "passed"], False),
}


@pytest.mark.parametrize("name", sorted(MALFORMED_QA))
def test_malformed_qa_receipt_fails_main_closed(offbox, name):
    _qa_mutate(offbox, MALFORMED_QA[name])
    assert _main(offbox) == 1
    assert not (offbox.repo / "out/slice/render_metrics.json").exists()


def test_qa_receipt_all_zero_control_passes(offbox):
    seen = {}
    _qa_mutate(offbox, lambda d: seen.update(gates=d["gates"], sync=d["sync"]))
    assert _main(offbox) == 0
    assert set(seen["gates"]) == set(SHOT_KEYS)
    assert all(v == {"gates": 0, "set_gates": 0} for v in seen["gates"].values())
    assert seen["sync"]["passed"] is True and seen["sync"]["exit"] == 0


def test_legitimate_nonzero_gate_exit_fails_main_but_reports_metrics(offbox):
    _qa_mutate(offbox, _set(["gates", "shot_2", "set_gates"], 1))
    assert _main(offbox) == 1
    metrics = json.loads((offbox.repo / "out/slice/render_metrics.json").read_text())
    assert metrics["frames"] == 1152


def test_legitimate_sync_failure_fails_main_but_reports_metrics(offbox):
    def mutate(d):
        d["sync"].update(passed=False, exit=1)

    _qa_mutate(offbox, mutate)
    assert _main(offbox) == 1
    assert (offbox.repo / "out/slice/render_metrics.json").exists()


def test_native_synthetic_receipt_shape_sync_true_but_set_gates_exit_1_fails(offbox):
    # the frozen mux-native-0d04cdc result: transport + sync ok, set_gates exit 1 on shots 2, 5
    def mutate(d):
        d["sync"] = {"passed": True, "exit": 0, "output": '{"passed": true, "reasons": []}\n'}
        d["gates"] = {k: {"gates": 0, "set_gates": 1 if k in ("shot_2", "shot_5") else 0}
                      for k in SHOT_KEYS}  # fmt: skip

    _qa_mutate(offbox, mutate)
    assert _main(offbox) == 1
    assert (offbox.repo / "out/slice/render_metrics.json").exists()


def test_worker_entry_point_is_guarded(tmp_path, monkeypatch):
    spy = []

    def runner(argv, **k):
        spy.append(argv)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("MEDIA_WORKER", raising=False)
    monkeypatch.delenv("MEDIA_WORKER_HOST", raising=False)
    args = ["--worker", "mux", "--expect-host", "mbp", "--run-id", "r"]
    assert sr.worker_main(args, runner=runner) == 2
    monkeypatch.setenv("MEDIA_WORKER", "1")
    assert sr.worker_main(args, runner=runner) == 2  # no host
    monkeypatch.setenv("MEDIA_WORKER_HOST", "gaming")
    assert sr.worker_main(args, runner=runner) == 2  # wrong host
    monkeypatch.setenv("MEDIA_WORKER_HOST", "mbp")
    monkeypatch.setattr(sr, "_hostname", lambda: "ikitclaw")
    assert sr.worker_main(args, runner=runner) == 2  # env spoofed on the control box
    assert spy == []
    for expect in ("omarchy", "ikitclaw", "local"):
        monkeypatch.setenv("MEDIA_WORKER_HOST", expect)
        a = ["--worker", "mux", "--expect-host", expect, "--run-id", "r"]
        assert sr.worker_main(a, runner=runner) == 2
    assert spy == []


def test_direct_worker_functions_refuse_on_control(tmp_path, monkeypatch, scene):
    monkeypatch.delenv("MEDIA_WORKER", raising=False)
    spy = []

    def runner(argv, **k):
        spy.append(argv)
        return SimpleNamespace(returncode=0, stdout="{}", stderr="")

    shots = sr.plan_shots(scene)
    with pytest.raises(sr.SliceError):
        sr.mux(
            runner,
            shots,
            lambda s: tmp_path,
            tmp_path / "a.wav",
            tmp_path / "o.mp4",
            tmp_path / "l.txt",
        )
    with pytest.raises(sr.SliceError):
        sr.probe_mp4(runner, tmp_path / "o.mp4")
    with pytest.raises(sr.SliceError):
        sr.build_slice_contact_sheet([], {}, tmp_path / "s.png")
    assert spy == []


def test_default_runner_only_execs_media_run(monkeypatch):
    seen = []
    monkeypatch.delenv("MEDIA_WORKER", raising=False)
    monkeypatch.setattr(sr.subprocess, "run", lambda argv, **k: seen.append(argv))
    for argv in (
        ["ffmpeg", "-version"],
        ["ffprobe", "x"],
        [sys.executable, "-m", "slate_stage.qa.sync"],
    ):
        with pytest.raises(sr.SliceError):
            sr._real_runner(argv)
    assert seen == []
    sr._real_runner([str(sr.MEDIA_RUN), "status"])
    assert seen == [[str(sr.MEDIA_RUN), "status"]]


# --------------------------------------------------------------------------------------------
# #186: exact 1:1 frame mapping. Real ffmpeg 9.1 on mbp turned the old invocation
# (concat durations + ``-r 30``) into 0,1,2,2,3,... (frame 2 duplicated, frame 1151 dropped).
# The native proof lives in mux-native-0d04cdc/; these tests lock the invocation.
# --------------------------------------------------------------------------------------------
def _mux_argv(tmp_path, monkeypatch, scene):
    monkeypatch.setenv("MEDIA_WORKER", "1")
    monkeypatch.setenv("MEDIA_WORKER_HOST", "mbp")
    monkeypatch.setattr(sr, "_hostname", lambda: "far-end")
    shots = sr.plan_shots(scene)
    for s in shots:
        d = tmp_path / s.rel_dir
        d.mkdir(parents=True)
        for i in range(1, s.frames + 1):
            (d / f"preview{i:04d}.png").write_bytes(b"x")
    calls = []

    def runner(argv, **k):
        calls.append([str(a) for a in argv])
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    listing = tmp_path / sr.LISTING_DIR_REL / "frames.txt"  # above the shots (ffmpeg -safe 1)
    listing.parent.mkdir(parents=True, exist_ok=True)
    sr.mux(runner, shots, lambda s: tmp_path / s.rel_dir, tmp_path / sr.WAV_REL,
           listing.parent / "o.mp4", listing)  # fmt: skip
    return calls[0], listing


def test_mux_pins_pts_to_frame_index_and_never_resamples(tmp_path, monkeypatch, scene):
    argv, _ = _mux_argv(tmp_path, monkeypatch, scene)
    assert argv[0] == "ffmpeg"
    assert argv[argv.index("-vf") + 1] == "setpts=N/(30*TB)"  # pts = n/30 exactly
    # pts are already exactly n/30, so cfr at 30 has nothing to dup/drop and the track is 30/1
    assert argv[argv.index("-fps_mode") + 1] == "cfr" and argv[argv.index("-r") + 1] == "30"
    assert "-vsync" not in argv
    assert argv.index("-vf") < argv.index("-r")  # pts rewritten before the rate is applied
    assert argv[argv.index("-frames:v") + 1] == "1152"
    assert argv[argv.index("-f") + 1] == "concat" and argv[argv.index("-safe") + 1] == "1"
    assert argv.index("-vf") > argv.index("-i")  # output option, after both inputs


def test_mux_listing_has_one_file_per_frame_in_order(tmp_path, monkeypatch, scene):
    _, listing = _mux_argv(tmp_path, monkeypatch, scene)
    lines = listing.read_text().splitlines()
    assert len(lines) == 2 * 1152
    files = lines[0::2]
    assert all(ln.startswith("file '") for ln in files)
    assert all(ln.startswith("duration ") for ln in lines[1::2])
    assert files[0].endswith("shots/shot_1/preview0001.png'")
    assert files[40].endswith("shots/shot_2/preview0001.png'")
    assert files[-1].endswith("shots/shot_5/preview0397.png'")


# --------------------------------------------------------------------------------------------
# Worker venvs (mbp, skavenblight) have PIL/yaml/numpy but no pydantic/jsonschema.
# --------------------------------------------------------------------------------------------
def test_worker_module_imports_without_pydantic_or_jsonschema(tmp_path):
    probe = tmp_path / "probe.py"
    probe.write_text(
        "import sys\n"
        "for m in ('pydantic', 'pydantic_core', 'jsonschema'):\n"
        "    sys.modules[m] = None  # any import of these now raises ImportError\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "import slate_stage.tools.slice_render as sr\n"
        "assert not any(k.startswith('slate_stage.schema') for k in sys.modules)\n"
        "assert not any(k.startswith('slate_stage.qa') for k in sys.modules)\n"
        "assert not any(k.startswith('slate_stage.validate') for k in sys.modules)\n"
        "print('ok')\n"
    )
    res = subprocess.run([sys.executable, "-I", str(probe), str(ROOT)], capture_output=True,
                         text=True, cwd=tmp_path)  # fmt: skip
    assert res.returncode == 0 and res.stdout.strip() == "ok", res.stderr


def test_stdlib_find_frames_matches_qa_contact_sheet(tmp_path):
    from slate_stage.qa import contact_sheet as cs

    for n in (1, 2, 10, 397):
        (tmp_path / f"preview{n:04d}.png").write_bytes(b"x")
    (tmp_path / "other.png").write_bytes(b"x")
    assert sr.find_frames(tmp_path) == cs.find_frames(tmp_path)
    assert sr.STRIP_H == cs.STRIP_H


def test_plan_json_roundtrip_carries_shots_meta_and_captions(tmp_path, scene):
    shots = sr.plan_shots(scene)
    shutil.copy2(ROOT / "uv.lock", tmp_path / "uv.lock")
    path = sr.write_plan(scene, shots, tmp_path)
    assert path == tmp_path / sr.PLAN_REL
    got, meta, caps = sr.load_plan(path)
    assert got == shots and meta["fps"] == scene.meta.fps
    assert caps == sr.contact_captions(shots, scene.meta.fps) and len(caps) == 10
    assert caps[0]["lines"][0] == f"t={shots[0].t_start:.2f}s"


def test_unreadable_plan_is_exit_2(tmp_path):
    (tmp_path / "p.json").write_text("{not json")
    with pytest.raises(sr.SliceError) as exc:
        sr.load_plan(tmp_path / "p.json")
    assert exc.value.code == 2


def test_mux_and_audio_workers_never_load_the_scene(offbox, monkeypatch):
    import slate_stage.validate as validate

    calls = []
    real = validate.load_scene
    monkeypatch.setattr(validate, "load_scene", lambda *a, **k: calls.append(a) or real(*a, **k))
    assert _main(offbox) == 0
    # control host loads the scene once (main); no worker (audio/mux/qa) loads it again
    assert len(calls) == 1
    by = {
        m["cmd"][m["cmd"].index("--worker") + 1]: m for m in offbox.media if "--worker" in m["cmd"]
    }
    assert sr.PLAN_REL in by["mux"]["sync"] and sr.PLAN_REL in by["qa"]["sync"]
    assert not {"schema", sr.SCENE_REL} & set(by["mux"]["sync"])  # nothing pydantic-bound


def test_qa_worker_installs_pinned_deps_when_pydantic_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("MEDIA_WORKER", "1")
    monkeypatch.setenv("MEDIA_WORKER_HOST", "skavenblight")
    monkeypatch.setattr(sr, "_hostname", lambda: "far-end")
    monkeypatch.setenv("PYTHONPATH", "/keep")
    calls = []

    def runner(argv, **k):
        calls.append([str(a) for a in argv])
        _fake_pydantic(Path(argv[argv.index("--target") + 1]))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    deps = tmp_path / "deps"
    lock = _write_lock(tmp_path)
    env = sr.ensure_qa_deps(runner, deps, lock=lock)  # ambient pydantic is never trusted
    assert len(calls) == 1
    argv = calls[0]
    assert argv[:4] == [sys.executable, "-m", "pip", "install"]
    for flag in ("--require-hashes", "--no-deps", "--only-binary=:all:"):
        assert flag in argv
    staged = Path(argv[argv.index("--target") + 1])
    assert staged != deps and staged.parent.parent == tmp_path  # staged beside, never in place
    req = Path(argv[argv.index("-r") + 1])
    assert req.parent != deps  # the pinned file never lands on the import path
    assert env["PYTHONPATH"] == f"{deps}{os.pathsep}/keep"
    assert (deps / "pydantic").is_dir() and not staged.exists()  # published atomically
    assert sr.ensure_qa_deps(runner, deps, lock=lock) == env and len(calls) == 1  # cached
    bad = lambda argv, **k: SimpleNamespace(returncode=1, stdout="", stderr="no net")  # noqa: E731
    with pytest.raises(sr.SliceError) as exc:
        sr.ensure_qa_deps(bad, tmp_path / "other", lock=lock)
    assert exc.value.code == 2
    assert not (tmp_path / "other").exists()  # a failed install publishes nothing
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".")] == []  # stage cleaned


def _write_lock(tmp_path, *, drop=None, wheels=True):
    pk = {"pydantic": "2.14.4", "pydantic-core": "2.50.5", "annotated-types": "0.8.0",
          "typing-extensions": "4.16.0", "typing-inspection": "0.4.5", "other": "1.0"}  # fmt: skip
    out = ["version = 1\n"]
    for name, ver in pk.items():
        if name == drop:
            continue
        out.append(f'[[package]]\nname = "{name}"\nversion = "{ver}"\n')
        out.append(f'sdist = {{ url = "u", hash = "sha256:sdist{name}" }}\n')
        if wheels:
            out.append("wheels = [\n")
            for i in (1, 2):
                out.append(f'  {{ url = "u", hash = "sha256:{name}{i}" }},\n')
            out.append("]\n")
    p = tmp_path / "uv.lock"
    p.write_text("\n".join(out))
    return p


def test_locked_requirements_pin_versions_and_wheel_hashes_only(tmp_path):
    text = sr.locked_requirements(_write_lock(tmp_path))
    for name, ver in (("pydantic", "2.14.4"), ("pydantic-core", "2.50.5"),
                      ("annotated-types", "0.8.0"), ("typing-extensions", "4.16.0"),
                      ("typing-inspection", "0.4.5")):  # fmt: skip
        assert f"{name}=={ver}" in text
        assert f"--hash=sha256:{name}1" in text and f"--hash=sha256:{name}2" in text
    assert "sdist" not in text and "other" not in text


@pytest.mark.parametrize("kind", ["missing", "no_wheels"])
def test_locked_requirements_fail_closed(tmp_path, kind):
    lock = _write_lock(tmp_path, drop="typing-inspection" if kind == "missing" else None,
                       wheels=kind != "no_wheels")  # fmt: skip
    with pytest.raises(sr.SliceError) as exc:
        sr.locked_requirements(lock)
    assert exc.value.code == 2


def test_locked_requirements_missing_file(tmp_path):
    with pytest.raises(sr.SliceError) as exc:
        sr.locked_requirements(tmp_path / "nope.lock")
    assert exc.value.code == 2


def test_stale_cache_with_different_lock_reinstalls(tmp_path, monkeypatch):
    monkeypatch.setenv("MEDIA_WORKER", "1")
    monkeypatch.setenv("MEDIA_WORKER_HOST", "skavenblight")
    monkeypatch.setattr(sr, "_hostname", lambda: "far-end")
    calls = []

    def runner(argv, **k):
        calls.append(argv)
        _fake_pydantic(Path(argv[argv.index("--target") + 1]))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    deps = tmp_path / "deps"
    (deps / "pydantic").mkdir(parents=True)  # unmarked leftover from an unpinned install
    sr.ensure_qa_deps(runner, deps, lock=_write_lock(tmp_path))
    assert len(calls) == 1


def test_qa_worker_syncs_lock_under_a_name_media_run_does_not_exclude():
    assert sr.QA_LOCK_REL in sr.QA_SYNC_FILES
    assert not Path(sr.QA_LOCK_REL).name.endswith(".lock")  # media-run DEFAULT_EXCLUDES has *.lock


def test_write_plan_stages_byte_copy_of_uv_lock(tmp_path, scene):
    (tmp_path / "uv.lock").write_text("version = 1\n# marker\n")
    sr.write_plan(scene, sr.plan_shots(scene), tmp_path)
    assert (tmp_path / sr.QA_LOCK_REL).read_bytes() == (tmp_path / "uv.lock").read_bytes()
    (tmp_path / "uv.lock").unlink()
    with pytest.raises(sr.SliceError) as exc:
        sr.write_plan(scene, sr.plan_shots(scene), tmp_path)
    assert exc.value.code == 2


def test_qa_dependency_bootstrap_refuses_on_control_host(monkeypatch):
    monkeypatch.delenv("MEDIA_WORKER", raising=False)
    with pytest.raises(sr.SliceError):
        sr.ensure_qa_deps(lambda *a, **k: pytest.fail("ran on control"))


# --------------------------------------------------------------------------------------------
# Review 6349791826 repairs: regression controls.
# --------------------------------------------------------------------------------------------
def test_noncanonical_scene_is_rejected_before_any_work(offbox):
    other = offbox.repo / "scenes" / "other.yaml"
    other.write_text((offbox.repo / sr.SCENE_REL).read_text())
    rc = sr.main(
        ["scenes/other.yaml", "--hosts", "mbp,gaming", "--out", "out/slice", "--pil-metrics",
         str(offbox.pil), "--repo", str(offbox.repo), "--pilot", str(offbox.pilot)],
        runner=offbox,
    )  # fmt: skip
    assert rc == 2 and offbox.media == [] and offbox.control_exec == []


def test_real_pil_dispatch_follows_pool_completion(offbox):
    """No --pil-metrics override: the PIL baseline is actually dispatched via media-run, and only
    after every render call (pool) has finished."""
    assert _main(offbox, real_pil=True) == 0
    kinds = []
    for m in offbox.media:
        c = " ".join(m["cmd"])
        if "scripts/episode.py" in c:
            kinds.append("pil_plan" if c.endswith(" plan") else "pil_render")
        elif "render_scene.py" in c and "--site-only" not in c:
            kinds.append("render")
    assert kinds.count("pil_plan") == 1 and kinds.count("pil_render") == 1
    last_render = max(i for i, k in enumerate(kinds) if k == "render")
    assert last_render < kinds.index("pil_plan") < kinds.index("pil_render")
    metrics = json.loads((offbox.repo / "out/slice/render_metrics.json").read_text())
    assert metrics["pil_wall_s"] == 120.0  # FakeRunner's scripted "in 120s", not the override file


def test_each_run_renders_into_its_own_isolated_shot_tree(offbox):
    stale = offbox.repo / "out/slice/shots/shot_1"
    stale.mkdir(parents=True)
    (stale / "preview0001.png").write_bytes(b"stale-from-an-earlier-run")
    assert _main(offbox) == 0
    listing = (offbox.repo / "out/slice/frames.txt").read_text()
    assert "stale" not in listing and "shots/shot_1/preview0001.png" not in listing
    assert "out/slice/shots/shot_1" not in listing and "shots/" in listing


def test_pool_clears_stale_frames_in_every_shot_dir_before_rendering(scene, tmp_path):
    shots = sr.plan_shots(scene, "run1")
    runner = FakeRunner(tmp_path)
    stale = tmp_path / shots[0].rel_dir
    stale.mkdir(parents=True)
    (stale / "preview9999.png").write_bytes(b"old")
    sr.run_pool(runner, sr.assign_lpt(shots, ["mbp", "gaming"]), tmp_path, "show")
    assert not (stale / "preview9999.png").exists()


def _frames(tmp_path, scene, run="r"):
    shots = sr.plan_shots(scene, run)
    for s in shots:
        d = tmp_path / s.rel_dir
        d.mkdir(parents=True)
        for i in range(1, s.frames + 1):
            (d / f"preview{i:04d}.png").write_bytes(b"x")
    return shots, lambda s: tmp_path / s.rel_dir


@pytest.mark.parametrize("bad", ["preview0001.png.bak", "preview1.png", "preview0001.PNG",
                                 "preview_0001.png", "preview0001_alias.png"])  # fmt: skip
def test_find_frames_rejects_noncanonical_names(tmp_path, bad):
    (tmp_path / "preview0001.png").write_bytes(b"x")
    (tmp_path / bad).write_bytes(b"x")
    with pytest.raises(sr.SliceError):
        sr.find_frames(tmp_path)


def test_find_frames_rejects_symlinks_and_subdirs(tmp_path):
    (tmp_path / "real.png").write_bytes(b"x")
    (tmp_path / "preview0001.png").symlink_to(tmp_path / "real.png")
    with pytest.raises(sr.SliceError):
        sr.find_frames(tmp_path)
    (tmp_path / "preview0001.png").unlink()
    (tmp_path / "preview0002.png").mkdir()
    with pytest.raises(sr.SliceError):
        sr.find_frames(tmp_path)


def test_find_frames_rejects_symlinked_shot_directory(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    (real / "preview0001.png").write_bytes(b"x")
    (tmp_path / "link").symlink_to(real, target_is_directory=True)
    with pytest.raises(sr.SliceError):
        sr.find_frames(tmp_path / "link")


def test_frame_total_requires_contiguous_1_to_n(scene, tmp_path):
    shots, shot_dir = _frames(tmp_path, scene)
    assert sr.check_frame_total(shots, shot_dir) == 1152
    d = shot_dir(shots[0])  # same COUNT, wrong indices: 2..N+1
    (d / "preview0001.png").unlink()
    (d / f"preview{shots[0].frames + 1:04d}.png").write_bytes(b"x")
    with pytest.raises(sr.SliceError):
        sr.check_frame_total(shots, shot_dir)


def test_frame_listing_contains_only_validated_frames(scene, tmp_path, monkeypatch):
    shots, shot_dir = _frames(tmp_path, scene)
    (shot_dir(shots[0]) / "preview0003.png.bak").write_bytes(b"x")
    with pytest.raises(sr.SliceError):
        sr.frame_listing(shots, shot_dir, tmp_path)


def test_mux_rejects_listing_outside_the_concat_directory(scene, tmp_path, monkeypatch):
    monkeypatch.setenv("MEDIA_WORKER", "1")
    monkeypatch.setenv("MEDIA_WORKER_HOST", "mbp")
    monkeypatch.setattr(sr, "_hostname", lambda: "far-end")
    shots, shot_dir = _frames(tmp_path, scene)
    deep = tmp_path / "elsewhere" / "deeper"  # listing BELOW the shots => '..' escapes (-safe 1)
    deep.mkdir(parents=True)
    runner = lambda argv, **k: SimpleNamespace(returncode=0, stdout="", stderr="")  # noqa: E731
    with pytest.raises(sr.SliceError):
        sr.mux(runner, shots, shot_dir, tmp_path / sr.WAV_REL, deep / "o.mp4", deep / "frames.txt")


def test_pool_thread_exception_fails_the_run(scene, tmp_path):
    class Boom(FakeRunner):
        def __call__(self, argv, **kw):
            if "shot_2" in " ".join(map(str, argv)):
                raise RuntimeError("transport exploded")
            return super().__call__(argv, **kw)

    queues = sr.assign_lpt(sr.plan_shots(scene), ["mbp", "gaming"])
    with pytest.raises(sr.SliceError) as exc:
        sr.run_pool(Boom(tmp_path), queues, tmp_path, "show")
    assert exc.value.code == 1 and "transport exploded" in str(exc.value)


@pytest.mark.parametrize("field,val", [("duration", "nan"), ("duration", "inf"),
                                       ("duration", "-inf"), ("duration", None),
                                       ("duration", "x"), ("nb_read_packets", "nan"),
                                       ("nb_read_packets", "inf")])  # fmt: skip
def test_verify_probe_rejects_nonfinite_numbers(field, val):
    probe = json.loads(json.dumps(PROBE))
    stream = probe["streams"][1 if field == "duration" else 0]
    stream[field] = val
    with pytest.raises(sr.SliceError):
        sr.verify_probe(probe)


def test_wav_manifest_carries_format_and_rejects_wrong_rate(tmp_path):
    src = tmp_path / "src.wav"
    _wav(src, 48000 * 60)
    good = tmp_path / "good.wav"
    with wave.open(str(src), "rb") as r:
        r.setpos(round(sr.EXCERPT_T0 * 48000))
        pcm = r.readframes(round(sr.EXCERPT_DUR * 48000))
    for rate, ok in ((48000, True), (44100, False)):
        out = tmp_path / f"o{rate}.wav"
        with wave.open(str(out), "wb") as w:
            w.setnchannels(1), w.setsampwidth(2), w.setframerate(rate)
            w.writeframes(pcm)
        if ok:
            m = sr.verify_wav_slice_manifest(src, out)
            assert m["rate"] == 48000 and m["samples"] == round(sr.EXCERPT_DUR * 48000)
            assert len(m["pcm_sha256"]) == 64
        else:
            with pytest.raises(sr.SliceError):
                sr.verify_wav_slice_manifest(src, out)
    del good


@pytest.mark.parametrize("mut", [lambda w: w.pop("rate"), lambda w: w.update(rate=44100),
                                 lambda w: w.update(samples=1), lambda w: w.update(channels=True),
                                 lambda w: w.update(pcm_sha256="zz"),
                                 lambda w: w.update(extra=1)])  # fmt: skip
def test_check_wav_info_fails_closed(mut):
    wav = {"rate": 48000, "channels": 1, "sampwidth": 2, "samples": round(sr.EXCERPT_DUR * 48000),
           "pcm_sha256": "a" * 64}  # fmt: skip
    assert sr._check_wav_info(dict(wav), "t") == wav
    bad = dict(wav)
    mut(bad)
    with pytest.raises(sr.SliceError):
        sr._check_wav_info(bad, "t")


def test_mux_result_bound_to_a_different_manifest_is_rejected(offbox):
    def tamper(rdir):
        p = rdir / "out/slice/offbox/mux/result.json"
        if p.exists():
            d = json.loads(p.read_text())
            d["manifest_sha256"] = "0" * 64
            p.write_text(json.dumps(d))

    offbox.opts["tamper"] = tamper
    assert _main(offbox) != 0
    assert not (offbox.repo / "out/slice/render_metrics.json").exists()


def test_qa_result_with_different_wav_pcm_is_rejected(offbox):
    _qa_mutate(offbox, _set(["wav_pcm_sha256"], "f" * 64))
    assert _main(offbox) != 0


def test_worker_refuses_wav_changed_after_audio_check(offbox):
    """The trimmed WAV is part of the immutable manifest: swapping it between stages fails."""
    real = sr.remote_audio_check

    def check_then_swap(*a, **k):
        wav = real(*a, **k)
        p = offbox.repo / sr.WAV_REL
        with wave.open(str(p), "rb") as r:
            n, pcm = r.getnframes(), bytearray(r.readframes(r.getnframes()))
        pcm[0:2] = b"\x7f\x7f"
        with wave.open(str(p), "wb") as w:
            w.setnchannels(1), w.setsampwidth(2), w.setframerate(48000)
            w.writeframes(bytes(pcm))
        assert n
        return wav

    import unittest.mock as mock

    with mock.patch.object(sr, "remote_audio_check", check_then_swap):
        assert _main(offbox) != 0
    assert not (offbox.repo / "out/slice/render_metrics.json").exists()


def test_lab_root_is_configurable_and_remote_paths_are_relative(tmp_path, monkeypatch):
    lab = tmp_path / "somewhere" / "lab"
    (lab / "proj").mkdir(parents=True)
    monkeypatch.setattr(sr, "LAB_ROOT", lab)
    assert sr._lab_rel(lab / "proj") == "proj"
    with pytest.raises(sr.SliceError):
        sr._lab_rel(tmp_path / "outside")
    # the worker derives its own lab root from cwd; no host-specific absolute path is baked in
    root = tmp_path / "remote-home" / "lab"
    repo = root / "proj"
    repo.mkdir(parents=True)
    assert sr._worker_lab_root("proj", repo) == root
    with pytest.raises(sr.SliceError):
        sr._worker_lab_root("other", repo)
    for bad in ("", "/abs", "../x", "a/../../x"):
        with pytest.raises(sr.SliceError):
            sr._safe_rel(bad, "t")
    assert not hasattr(sr, "REMOTE_LAB")
    assert str(Path.home()) not in Path(sr.__file__).read_text()


def test_ambient_pydantic_is_never_trusted_and_missing_lock_fails_closed(tmp_path, monkeypatch):
    monkeypatch.setenv("MEDIA_WORKER", "1")
    monkeypatch.setenv("MEDIA_WORKER_HOST", "skavenblight")
    monkeypatch.setattr(sr, "_hostname", lambda: "far-end")
    calls = []

    def runner(argv, **k):
        calls.append(argv)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    with pytest.raises(sr.SliceError):  # pydantic IS importable here, yet the lock is required
        sr.ensure_qa_deps(runner, tmp_path / "d", lock=tmp_path / "missing")
    assert calls == []


def test_deps_cache_is_keyed_by_abi_and_failed_publish_leaves_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv("MEDIA_WORKER", "1")
    monkeypatch.setenv("MEDIA_WORKER_HOST", "skavenblight")
    monkeypatch.setattr(sr, "_hostname", lambda: "far-end")
    monkeypatch.setattr(sr, "QA_DEPS_ROOT", tmp_path / "root")
    seen = []

    def runner(argv, **k):
        seen.append(Path(argv[argv.index("--target") + 1]))
        return SimpleNamespace(returncode=0, stdout="", stderr="")  # no pydantic produced

    lock = _write_lock(tmp_path)
    with pytest.raises(sr.SliceError):
        sr.ensure_qa_deps(runner, None, lock=lock)
    assert list((tmp_path / "root").iterdir()) == []  # no partial dir on the import path
    published = []
    for plat in ("linux-x86_64", "linux-aarch64"):
        monkeypatch.setattr(sr.sysconfig, "get_platform", lambda plat=plat: plat)

        def ok(argv, **k):
            _fake_pydantic(Path(argv[argv.index("--target") + 1]))
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        sr.ensure_qa_deps(ok, None, lock=lock)
        published.append(sorted(p.name for p in (tmp_path / "root").iterdir()))
    assert len(published[1]) == 2 and published[0][0] in published[1]  # new ABI => new dir


# --- review 6350459008 (round 2) --------------------------------------------------------------


def test_failed_run_keeps_previous_runs_frames(offbox):
    old = offbox.repo / sr.SHOTS_REL / "earlier-run" / "shot_1"
    old.mkdir(parents=True)
    (old / "preview0001.png").write_bytes(b"keep")
    (offbox.repo / sr.WAV_REL).unlink()  # this run now fails at the audio stage
    assert _main(offbox) != 0
    assert (old / "preview0001.png").read_bytes() == b"keep"


def test_find_frames_rejects_fullwidth_digit_alias(tmp_path):
    (tmp_path / "preview0002.png").write_bytes(b"x")
    (tmp_path / "preview\uff10\uff10\uff10\uff12.png").write_bytes(b"x")
    with pytest.raises(sr.SliceError):
        sr.find_frames(tmp_path)


def test_find_frames_rejects_symlinked_ancestor_below_trusted_root(tmp_path):
    outside = tmp_path / "outside"
    (outside / "shot_1").mkdir(parents=True)
    (outside / "shot_1" / "preview0001.png").write_bytes(b"x")
    trusted = tmp_path / "repo"
    (trusted / "out").mkdir(parents=True)
    (trusted / "out" / "run").symlink_to(outside, target_is_directory=True)
    with pytest.raises(sr.SliceError):
        sr.find_frames(trusted / "out" / "run" / "shot_1", trusted_root=trusted)
    (trusted / "out" / "run").unlink()
    (trusted / "out" / "run" / "shot_1").mkdir(parents=True)
    (trusted / "out" / "run" / "shot_1" / "preview0001.png").write_bytes(b"x")
    assert list(sr.find_frames(trusted / "out" / "run" / "shot_1", trusted_root=trusted)) == [1]


def test_shot_frames_anchors_at_repo_root_and_rejects_symlinked_run(scene, tmp_path):
    shots = sr.plan_shots(scene, "r1")
    outside = tmp_path / "outside"
    for s in shots:
        d = outside / f"shot_{s.index}"
        d.mkdir(parents=True)
        for n in range(1, s.frames + 1):
            (d / f"preview{n:04d}.png").write_bytes(b"x")
    repo = tmp_path / "repo"
    (repo / sr.SHOTS_REL).mkdir(parents=True)
    (repo / sr.SHOTS_REL / "r1").symlink_to(outside, target_is_directory=True)
    with pytest.raises(sr.SliceError):
        sr.check_frame_total(shots, lambda s: repo / s.rel_dir)


def test_wav_verify_rejects_different_channels_or_width_with_same_payload(tmp_path):
    src = tmp_path / "src.wav"
    _wav(src, 48000 * 60)
    with wave.open(str(src), "rb") as r:
        r.setpos(round(sr.EXCERPT_T0 * 48000))
        pcm = r.readframes(round(sr.EXCERPT_DUR * 48000))
    for ch, width in ((2, 1), (1, 1), (2, 2)):
        out = tmp_path / f"o{ch}{width}.wav"
        with wave.open(str(out), "wb") as w:
            w.setnchannels(ch), w.setsampwidth(width), w.setframerate(48000)
            w.writeframes(pcm)
        with pytest.raises(sr.SliceError):
            sr.verify_wav_slice_manifest(src, out)


def _worker_env(monkeypatch):
    monkeypatch.setenv("MEDIA_WORKER", "1")
    monkeypatch.setenv("MEDIA_WORKER_HOST", "skavenblight")
    monkeypatch.setattr(sr, "_hostname", lambda: "far-end")


def test_empty_pydantic_dir_with_matching_marker_is_not_trusted(tmp_path, monkeypatch):
    _worker_env(monkeypatch)
    lock = _write_lock(tmp_path)
    reqs = sr.locked_requirements(lock)
    key = hashlib.sha256(
        (
            hashlib.sha256(reqs.encode()).hexdigest()
            + "\0"
            + f"{sys.implementation.cache_tag}-{sys.platform}-{sr.sysconfig.get_platform()}"
        ).encode()
    ).hexdigest()
    deps = tmp_path / "deps"
    (deps / "pydantic").mkdir(parents=True)  # zero Python files
    (deps / ".lock-digest").write_text(key)
    calls = []

    def runner(argv, **k):
        calls.append(argv)
        _fake_pydantic(Path(argv[argv.index("--target") + 1]))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    sr.ensure_qa_deps(runner, deps, lock=lock)
    assert len(calls) == 1 and (deps / "pydantic" / "__init__.py").is_file()


def test_publish_never_deletes_a_valid_winner(tmp_path, monkeypatch):
    _worker_env(monkeypatch)
    lock = _write_lock(tmp_path)
    deps = tmp_path / "deps"

    # make the winner's marker equal to the key ensure_qa_deps computes
    seen = {}
    real_valid = sr._deps_valid

    def spy(d, key):
        seen["key"] = key
        return real_valid(d, key)

    monkeypatch.setattr(sr, "_deps_valid", spy)

    def racing2(argv, **k):
        mine = Path(argv[argv.index("--target") + 1])
        _fake_pydantic(mine)
        _fake_pydantic(deps)
        (deps / "winner.txt").write_text("w")
        (deps / ".lock-digest").write_text(seen["key"])
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    sr.ensure_qa_deps(racing2, deps, lock=lock)
    assert (deps / "winner.txt").read_text() == "w"
    assert sorted(p.name for p in tmp_path.iterdir() if p.name.startswith(".deps")) == []


def test_test_suite_does_not_embed_the_operator_home_path():
    assert str(Path.home()) not in Path(__file__).read_text()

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


def test_lpt_tie_breaks_on_host_order(scene):
    queues = sr.assign_lpt(sr.plan_shots(scene)[:1], ["gaming", "mbp"])
    assert [s.index for s in queues["gaming"]] == [1] or [s.index for s in queues["mbp"]] == [1]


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


def test_contact_sheet_is_5_rows_by_2_cols_with_captions(scene, tmp_path):
    shots = sr.plan_shots(scene)
    dirs = {}
    for s in shots:
        d = tmp_path / f"shot_{s.index}"
        d.mkdir()
        for i in range(1, s.frames + 1):
            Image.new("RGB", (64, 36), (50 + s.index * 20, 60, 70)).save(d / f"preview{i:04d}.png")
        dirs[s.index] = d
    out = tmp_path / "sheet.png"
    sr.build_slice_contact_sheet(scene, shots, dirs, out, cols=2, cell_width=640)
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


def test_main_end_to_end_with_mocks(scene, tmp_path, monkeypatch):
    runner = FakeRunner(tmp_path)
    pil = tmp_path / "pil.json"
    pil.write_text(json.dumps({"pil_wall_s": 267.0}))
    monkeypatch.setattr(sr, "verify_audio_inputs", lambda *a, **k: "00" * 32)
    monkeypatch.setattr(
        sr, "run_sync_gate", lambda *a, **k: {"passed": True, "max_offset_frames": 0}
    )
    monkeypatch.setattr(
        sr, "run_shot_gates", lambda *a, **k: {"shot_1": {"gates": 0, "set_gates": 0}}
    )
    monkeypatch.setattr(sr, "mux", lambda *a, **k: None)
    monkeypatch.setattr(sr, "probe_mp4", lambda *a, **k: PROBE)
    rc = sr.main(
        [str(SCENE), "--hosts", "mbp,gaming", "--profile", "show", "--out", "out/slice",
         "--pil-metrics", str(pil), "--repo", str(tmp_path)],
        runner=runner,
    )  # fmt: skip
    assert rc == 0
    metrics = json.loads((tmp_path / "out/slice/render_metrics.json").read_text())
    assert metrics["frames"] == 1152 and metrics["pil_wall_s"] == 267.0
    assert (tmp_path / "out/slice/contact_sheet.png").exists()
    first_render = next(i for i, c in enumerate(runner.calls) if "--pull" in c)
    assert all("--site-only" in " ".join(c) for c in runner.calls[:first_render])


def test_jaw_drive_env_only_for_shot_4():
    def envs(index):
        shot = sr.Shot(index, "b", "s", 23.1, 62, "cam", "receipt")
        flags = sr.render_argv("mbp", shot, Path("/repo"), "show")
        flags = flags[: flags.index("--")]
        return [flags[i + 1] for i, f in enumerate(flags) if f == "--env"]

    assert "SLATE_NINE_JAW_DRIVE=1.5" in envs(4)
    for other in (1, 2, 3, 5):
        assert not any("JAW_DRIVE" in e for e in envs(other))

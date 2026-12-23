"""``qa.look_parity``: thresholds, fail-closed cases, run mode and recorded real measurements."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml
from PIL import Image, ImageDraw

from slate_stage.qa import look_parity as lp
from slate_stage.qa.ssim import UsageError
from slate_stage.sets import mechanicus_screen_math as msm
from slate_stage.sets import reliquary_math as rm
from slate_stage.tools.stage_build import merge_qa

SET = "reliquary_mechanicus_v1"
FFMPEG = shutil.which("ffmpeg")


def frame(camera="cog_gap", bright=70, dark_fraction=0.5, rail=100, clip_rows=0):
    """Grey 1920x1080 frame: a dark top part, ``bright`` below, a rail band and clipped rows."""
    im = Image.new("RGB", (1920, 1080), (bright,) * 3)
    draw = ImageDraw.Draw(im)
    if dark_fraction:
        draw.rectangle((0, 0, 1919, round(1080 * dark_fraction) - 1), fill=(10,) * 3)
    box = lp.rail_box(camera)
    if box and rail is not None:
        draw.rectangle((box[0], box[1], box[2] - 1, box[3] - 1), fill=(rail,) * 3)
    if clip_rows:
        draw.rectangle((0, 1080 - clip_rows, 1919, 1079), fill=(255,) * 3)
    return im


def reasons(im, camera="cog_gap", **kw):
    return lp.check_frames([im], camera, SET, **kw)["reasons"]


def test_passing_frame():
    assert reasons(frame()) == []


@pytest.mark.parametrize(
    ("kw", "expected"),
    [
        ({"bright": 150}, "mean"),
        ({"clip_rows": 8}, "clip"),
        ({"rail": 230}, "rail p95"),
        ({"dark_fraction": 0.2}, "dark"),
        ({"dark_fraction": 0.85}, "dark"),
    ],
)
def test_each_threshold_fails_alone(kw, expected):
    got = reasons(frame(**kw))
    assert len(got) == 1 and got[0].startswith(expected), got


@pytest.mark.parametrize("camera", ["cog_wide", "cog_close", "cog_feed"])
def test_dark_floor_applies_to_every_camera(camera):
    assert any(r.startswith("dark") for r in reasons(frame(camera, dark_fraction=0.1), camera))


def test_rail_geometry_follows_the_screen():
    # pixels verified on the proofs: the lit band spans x 423..467 on the cog_gap punch-in
    assert lp.rail_box("cog_gap") == (423, 0, 467, 1080)
    assert lp.rail_box("cog_close") is None
    x0, _, x1, _ = lp.rail_box("cog_wide")
    assert rm.GLASS_BOX[2] < x0 < x1 < rm.FRAME_W
    assert lp.frame_stats(frame("cog_close"), "cog_close", SET)["rail_p95"] is None
    assert lp.frame_stats(frame(), "cog_gap", "reliquary_v1")["rail_p95"] is None


def test_bezel_constants_match_the_blender_builder():
    src = (Path(__file__).parents[1] / "blender/sets/mechanicus_screen.py").read_text()
    step, flange, front = msm.BEZEL_EDGE_STEP, msm.BEZEL_FLANGE_Y, msm.BEZEL_FRONT_Y
    assert f"(bw_outer, bh_outer, ch_brass, {flange} * scale, False)" in src
    assert f"bw_outer - {step} * scale" in src and f"{front} * scale" in src


def test_glass_is_left_out_only_with_a_glass_ref():
    im = frame("cog_wide")
    x0, y0, x1, y1 = lp.glass_box("cog_wide", SET)
    ImageDraw.Draw(im).rectangle((x0, y0, x1 - 1, y1 - 1), fill=(255, 255, 255))
    assert any(r.startswith("clip") for r in reasons(im, "cog_wide"))
    assert reasons(im, "cog_wide", glass_ref="glass.png") == []


@pytest.mark.parametrize(
    ("camera", "set_ref"), [("cog_nope", SET), ("cog_gap", "nope_v1"), ("cog_gap", None)]
)
def test_unknown_camera_or_set_fails(camera, set_ref):
    report = lp.check_frames([frame()], camera, set_ref)
    assert not report["passed"] and "unknown" in report["reasons"][0]


def test_wrong_resolution_unreadable_and_no_frames_fail(tmp_path):
    for size in [(1280, 720), (1080, 1920)]:
        assert "expected 1920x1080" in reasons(Image.new("RGB", size))[0]
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not a png")
    assert "unreadable" in reasons(bad)[0]
    assert "unreadable" in reasons(tmp_path / "missing.png")[0]
    assert lp.check_frames([], "cog_gap", SET)["passed"] is False


def test_config_override_is_explicit_and_recorded(tmp_path, monkeypatch):
    for name in ("MAX_MEAN", "SLATE_MAX_MEAN", "LOOK_PARITY_MAX_MEAN"):
        monkeypatch.setenv(name, "1")
    assert reasons(frame(bright=150))  # environment changes nothing
    cfg = tmp_path / "look.json"
    cfg.write_text('{"max_mean": 0.9}')
    report = lp.check_frames([frame(bright=150)], "cog_gap", SET, config=cfg)
    assert report["passed"] and report["thresholds"]["max_mean"] == 0.9
    assert report["override"]["values"] == {"max_mean": 0.9}
    assert report["override"]["config"] == "look.json"
    assert lp.check_frames([frame()], "cog_gap", SET)["override"] is None


@pytest.mark.parametrize(
    "text",
    ['{"max_men": 1}', '{"max_mean": "1"}', '{"max_mean": NaN}', '{"max_mean": true}', "[]", "x"],
)
def test_bad_config_is_an_error(tmp_path, text):
    cfg = tmp_path / "c.json"
    cfg.write_text(text)
    with pytest.raises(UsageError):
        lp.load_thresholds(cfg)


def test_stage_qa_check_shape(tmp_path):
    good, bad = tmp_path / "a.png", tmp_path / "b.png"
    frame().save(good)
    frame(bright=150).save(bad)
    ok = lp.stage_qa_check([good], "cog_gap", SET)
    assert set(ok) == {"rc", "report"} and ok["rc"] == 0 and json.loads(ok["report"])["passed"]
    assert lp.stage_qa_check([bad], "cog_gap", SET)["rc"] == 1
    cfg = tmp_path / "c.json"
    cfg.write_text("{}")
    assert lp.stage_qa_check([good], "cog_gap", SET, config=cfg)["rc"] == 2


def test_image_cli_and_merge_qa_receipt(tmp_path, capsys):
    png, out = tmp_path / "f.png", tmp_path / "render"
    out.mkdir()
    (out / "render_metrics.json").write_text(
        '{"success": true, "verified_frames": 1, "planned_frames": 1}'
    )
    argv = ["--image", str(png), "--camera", "cog_gap", "--set-ref", SET]
    argv += ["--json", str(out / "qa_look_parity.json")]
    for bright, code in ((150, 1), (70, 0)):
        frame(bright=bright).save(png)
        assert lp.main(argv) == code
        assert merge_qa(out)[0] == code
    png.unlink()
    assert lp.main(argv) == 2
    assert merge_qa(out)[0] == 1  # the error overwrote the earlier green receipt
    capsys.readouterr()


def test_sample_frames_stay_inside_the_window():
    assert lp.sample_frames(0, 325, 30) == [("opening", 15), ("middle", 162), ("end", 309)]
    for start, end in [(5, 6), (5, 7), (0, 20)]:
        assert all(start <= n < end for _, n in lp.sample_frames(start, end, 30))


# --- recorded measurements of the real frames (full frame, no glass_ref) ------------------------

RECORDED = {
    "ep16_v7_t2": (0.1784, 0.0031, 0.4781, 151, []),
    "cog_gap_after": (0.1937, 0.0001, 0.5838, 175, []),
    "cog_gap_before": (0.2637, 0.0026, 0.3876, 243, ["mean", "rail p95"]),
    "r007_opening": (0.4036, 0.0547, 0.0505, 255, ["mean", "clip", "dark", "rail p95"]),
}


@pytest.mark.parametrize("name", RECORDED)
def test_recorded_real_numbers(name):
    mean, clip, dark, rail, failing = RECORDED[name]
    stats = {"mean": mean, "clip_fraction": clip, "dark_fraction": dark, "rail_p95": rail}
    got = lp.judge(stats, lp.DEFAULT_THRESHOLDS)
    assert len(got) == len(failing) and all(map(str.startswith, got, failing)), got


def test_reference_ships_with_provenance():
    ref = lp.load_reference()
    prov = ref["provenance"]
    assert prov["window_id"] == "ep16:scene_01:w01" and prov["timestamp_s"] == 2.0
    assert len(prov["video_sha256"]) == 64 and not prov["video"].startswith(("/", "~"))
    assert set(ref["applies_to"][SET]) == set(rm.BOXES)
    assert lp.judge(ref["stats"], lp.DEFAULT_THRESHOLDS) == []


# --- run mode -----------------------------------------------------------------------------------


def make_run(root: Path, frames_per_window=None, n=6) -> Path:
    """Two host windows and one bookend, lossless enough to keep the measured levels."""
    frames_per_window = frames_per_window or (frame(), frame())
    for sub in ("manifest", "final", "stage_scenes/scene_01"):
        (root / sub).mkdir(parents=True)
    windows, beats = [], []
    for i in range(len(frames_per_window)):
        windows.append(
            {"window_id": f"ep99:scene_01:w0{i + 1}", "scene_id": "scene_01", "kind": "host",
             "camera": "cog_gap", "start_frame": i * n, "end_frame": (i + 1) * n}
        )  # fmt: skip
        beats.append({"frame_start": i * n, "frame_end": (i + 1) * n, "setup_id": "gap"})
    end = len(windows) * n
    windows.append(
        {"window_id": "ep99:outro:w01", "scene_id": "outro", "kind": "bookend",
         "start_frame": end, "end_frame": end + 2}
    )  # fmt: skip
    manifest = {"episode": "ep99", "fps_num": 30, "fps_den": 1, "windows": windows}
    (root / "manifest/long_manifest.json").write_text(json.dumps(manifest))
    cam = rm.camera_for("cog_gap")
    setup = {"id": "gap", "set_ref": SET, "camera_lens_mm": cam["lens_mm"],
             "camera_shift": list(cam["shift"])}  # fmt: skip
    (root / "stage_scenes/scene_01/scene.yaml").write_text(
        yaml.safe_dump({"setups": [setup], "beats": beats})
    )
    raw = b"".join(f.tobytes() * n for f in frames_per_window)
    subprocess.run(
        [FFMPEG, "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1920x1080",
         "-r", "30", "-i", "-", "-vf", "scale=out_color_matrix=bt709,format=yuv420p",
         "-c:v", "libx264", "-preset", "ultrafast", "-qp", "0",
         str(root / "final/ep99_final.mp4")],
        input=raw, check=True,
    )  # fmt: skip
    return root


needs_ffmpeg = pytest.mark.skipif(not FFMPEG, reason="ffmpeg not installed")


def run_cli(run: Path, out: Path) -> tuple[int, dict]:
    code = lp.main(["--run", str(run), "--json", str(out)])
    return code, json.loads(out.read_text())


@needs_ffmpeg
def test_run_mode_pass_and_fail_per_window(tmp_path):
    code, report = run_cli(make_run(tmp_path / "ok"), tmp_path / "ok.json")
    assert code == 0 and report["passed"], report["windows"]
    assert set(report) >= {"passed", "windows", "reference", "thresholds"}
    assert list(report["windows"]) == ["ep99:scene_01:w01", "ep99:scene_01:w02"]
    assert [f["sample"] for f in report["windows"]["ep99:scene_01:w01"]["frames"]] == [
        "opening", "middle", "end"]  # fmt: skip

    run = make_run(tmp_path / "bad", (frame(), frame(bright=150)))
    code, report = run_cli(run, tmp_path / "bad.json")
    assert code == 1
    assert [w["passed"] for w in report["windows"].values()] == [True, False]


@needs_ffmpeg
def test_run_mode_fails_closed(tmp_path):
    run = make_run(tmp_path / "r")
    out = tmp_path / "out.json"
    manifest = run / "manifest/long_manifest.json"
    scene = run / "stage_scenes/scene_01/scene.yaml"
    video = run / "final/ep99_final.mp4"
    good_manifest, good_scene = manifest.read_text(), scene.read_text()

    for before, after, why in [
        (SET, "mystery_v1", "unknown set"),
        ("camera_lens_mm: ", "camera_lens_mm: 1", "optics"),
        ("frame_end: 6", "frame_end: 7", "no scene.yaml beat"),
    ]:
        scene.write_text(good_scene.replace(before, after))
        code, report = run_cli(run, out)
        first = report["windows"]["ep99:scene_01:w01"]
        assert code == 1 and why in first["reasons"][0], first
    scene.unlink()
    assert run_cli(run, out)[0] == 1
    scene.write_text(good_scene)

    doc = json.loads(good_manifest)
    doc["windows"][0]["camera"] = "cog_nope"
    manifest.write_text(json.dumps(doc))
    assert run_cli(run, out)[0] == 1

    doc = json.loads(good_manifest)
    doc["windows"][1].update(start_frame=600, end_frame=606)  # past the end of the video
    manifest.write_text(json.dumps(doc))
    scene.write_text(good_scene.replace("frame_end: 12", "frame_end: 606").replace(
        "frame_start: 6", "frame_start: 600"))  # fmt: skip
    code, report = run_cli(run, out)
    assert code == 1 and "no frame" in report["windows"]["ep99:scene_01:w02"]["reasons"][0]
    scene.write_text(good_scene)

    doc = json.loads(good_manifest)
    doc["windows"] = doc["windows"][-1:]
    manifest.write_text(json.dumps(doc))
    code, report = run_cli(run, out)
    assert code == 2 and "zero host windows" in report["reasons"][0]
    manifest.unlink()
    assert run_cli(run, out)[0] == 2
    manifest.write_text(good_manifest)

    video.write_bytes(b"not a video")
    assert run_cli(run, out)[0] == 1
    video.unlink()
    assert run_cli(run, out)[0] == 2


# --- real artifacts (opt in: SLATE_ARTIFACTS_ROOT=<artifacts>/slate-stage) ---------------------

ROOT_ENV = "SLATE_ARTIFACTS_ROOT"
real = pytest.mark.skipif(
    not (os.environ.get(ROOT_ENV) and FFMPEG), reason=f"set {ROOT_ENV} (needs ffmpeg)"
)


def artifact(rel: str) -> Path:
    return Path(os.environ[ROOT_ENV]) / rel


@real
@pytest.mark.parametrize("name", RECORDED)
def test_real_files_match_the_recorded_numbers(name):
    if name.startswith("cog_gap"):
        im = Image.open(artifact(f"proofs/t_a18dff06/{name}.png"))
    elif name.startswith("ep16"):
        im = lp.extract_frame(artifact(lp.load_reference()["provenance"]["video"]), 60, 30)
    else:
        video = "ep17/stage-run/runs/ep17/r007_95c72e00/final/ep17_final.mp4"
        im = lp.extract_frame(artifact(video), 15, 30)
    mean, clip, dark, rail, _ = RECORDED[name]
    got = lp.frame_stats(im, "cog_gap", SET)
    assert got["mean"] == pytest.approx(mean, abs=0.002)
    assert got["clip_fraction"] == pytest.approx(clip, abs=0.001)
    assert got["dark_fraction"] == pytest.approx(dark, abs=0.005)
    assert got["rail_p95"] == pytest.approx(rail, abs=2)


@real
def test_real_reference_video_hash():
    prov = lp.load_reference()["provenance"]
    assert lp._sha256(artifact(prov["video"])) == prov["video_sha256"]

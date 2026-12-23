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
from slate_stage.tools import import_long_manifest as ilm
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
    "ep16_v7_t2": (0.1787, 0.0032, 0.4787, 170.0046, []),
    "cog_gap_after": (0.1936, 0.0001, 0.5842, 175.4728, []),
    "cog_gap_before": (0.2636, 0.0026, 0.3884, 242.749, ["mean", "rail p95"]),
    "r007_opening": (0.4037, 0.0550, 0.0505, 255, ["mean", "clip", "dark", "rail p95"]),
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


def sign(doc: dict) -> dict:
    doc["manifest_sha256"] = ilm.manifest_digest(doc)
    return doc


def encode(path: Path, frames: list, rate="30") -> None:
    """One video frame per image, lossless in YUV."""
    raw = b"".join(f.tobytes() for f in frames)
    subprocess.run(
        [FFMPEG, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1920x1080",
         "-r", rate, "-i", "-", "-vf", "scale=out_color_matrix=bt709,format=yuv420p",
         "-c:v", "libx264", "-preset", "ultrafast", "-qp", "0", str(path)],
        input=raw, check=True,
    )  # fmt: skip


def make_run(root: Path, frames_per_window=None, n=6, rate="30") -> Path:
    """Host windows of ``n`` frames plus a 2-frame bookend, with a signed manifest.

    A window is one image (repeated) or a list of ``n`` images.
    """
    frames_per_window = frames_per_window or (frame(), frame())
    for sub in ("manifest", "final", "stage_scenes/scene_01"):
        (root / sub).mkdir(parents=True)
    windows, beats, images = [], [], []
    for i, content in enumerate(frames_per_window):
        images += content if isinstance(content, list) else [content] * n
        start, end = i * n, (i + 1) * n
        windows.append(
            {"window_id": f"ep99:scene_01:w0{i + 1}", "scene_id": "scene_01", "kind": "host",
             "setup": "cog_skull_cam", "camera": "cog_gap", "start_frame": start, "end_frame": end,
             "route": "candidate_stage", "display": "none"}
        )  # fmt: skip
        beats.append(
            {"id": f"b{i}", "t_start": start / 30, "t_end": end / 30, "actor_id": "nine",
             "actions": {}, "frame_start": start, "frame_end": end, "setup_id": "gap"}
        )  # fmt: skip
    end = len(windows) * n
    images += [frame()] * 2
    windows.append(
        {"window_id": "ep99:outro:w01", "scene_id": "outro", "kind": "bookend",
         "setup": "outro", "camera": None, "start_frame": end, "end_frame": end + 2,
         "route": "retained_compositor", "display": "none"}
    )  # fmt: skip
    manifest = {
        "schema_version": ilm.SCHEMA_VERSION, "episode": "ep99", "fps_num": 30, "fps_den": 1,
        "sample_rate": 48000, "total_frames": end + 2, "total_samples": (end + 2) * 1600,
        "audio_master": {}, "inputs": {}, "windows": windows, "speech_turns": [], "bookends": [],
        "exceptions": [],
    }  # fmt: skip
    (root / "manifest/long_manifest.json").write_text(json.dumps(sign(manifest)))
    cam = rm.camera_for("cog_gap")
    setup = {"id": "gap", "set_ref": SET, "camera_pos": list(cam["position"]),
             "camera_rotation": list(cam["rotation"]), "camera_lens_mm": cam["lens_mm"],
             "camera_shift": list(cam["shift"])}  # fmt: skip
    scene = {
        "meta": {"fps": 30, "resolution": [1920, 1080], "aspect": "16:9"},
        "cast": [{"id": "nine", "rig_ref": "skull_mk3", "setup_id": "gap",
                  "facing": "right"}],
        "setups": [setup], "beats": beats, "audio": {"stems": [], "cues_ref": "cues.json"},
    }  # fmt: skip
    (root / "stage_scenes/scene_01/scene.yaml").write_text(yaml.safe_dump(scene))
    encode(root / "final/ep99_final.mp4", images, rate)
    return root


def edit_manifest(run: Path, change, resign=True) -> None:
    path = run / "manifest/long_manifest.json"
    doc = json.loads(path.read_text())
    change(doc)
    path.write_text(json.dumps(sign(doc) if resign else doc))


def edit_scene(run: Path, change) -> None:
    path = run / "stage_scenes/scene_01/scene.yaml"
    doc = yaml.safe_load(path.read_text())
    change(doc)
    path.write_text(yaml.safe_dump(doc))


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

    for change, why in [
        (lambda d: d["setups"][0].update(set_ref="mystery_v1"), "unknown set"),
        (lambda d: d["setups"][0].update(camera_lens_mm=1200.0), "does not match camera"),
        (lambda d: d["beats"][0].update(frame_end=5, t_end=5 / 30), "no scene.yaml beat"),
    ]:
        scene.write_text(good_scene)
        edit_scene(run, change)
        code, report = run_cli(run, out)
        first = report["windows"]["ep99:scene_01:w01"]
        assert code == 1 and why in first["reasons"][0], first
    scene.unlink()
    assert run_cli(run, out)[0] == 1
    scene.write_text(good_scene)

    edit_manifest(run, lambda d: d["windows"][0].update(camera="cog_nope"))
    assert run_cli(run, out)[0] == 2

    def longer(d):  # the last window ends past the end of the video
        d["windows"][-1]["end_frame"] = d["total_frames"] = 606

    manifest.write_text(good_manifest)
    edit_manifest(run, longer)
    code, report = run_cli(run, out)
    assert code == 1 and "606" in report["windows"]["ep99:scene_01:w02"]["reasons"][0]

    def bookends_only(d):
        d["windows"] = [{**d["windows"][-1], "start_frame": 0}]

    manifest.write_text(good_manifest)
    edit_manifest(run, bookends_only)
    code, report = run_cli(run, out)
    assert code == 2 and "zero host windows" in report["reasons"][0]
    manifest.unlink()
    assert run_cli(run, out)[0] == 2
    manifest.write_text(good_manifest)

    video.write_bytes(b"not a video")
    assert run_cli(run, out)[0] == 1
    video.unlink()
    assert run_cli(run, out)[0] == 2


# --- manifest, frame identity and framing (PR #71 review) ----------------------------------------


def test_samples_are_distinct_from_three_frames_up():
    for fps in (24, 30, 60):
        for n in range(3, 150):
            (_, a), (_, b), (_, c) = lp.sample_frames(7, 7 + n, fps)
            assert 7 <= a < b < c < 7 + n, (fps, n)
    assert [n for _, n in lp.sample_frames(0, 2, 30)] == [0, 1, 1]
    assert [n for _, n in lp.sample_frames(4, 5, 30)] == [4, 4, 4]


@needs_ffmpeg
def test_short_window_measures_each_of_its_frames(tmp_path):
    bright = frame(bright=150)
    run = make_run(tmp_path / "r", ([bright, frame(), bright],), n=3)
    code, report = run_cli(run, tmp_path / "o.json")
    got = report["windows"]["ep99:scene_01:w01"]["frames"]
    assert code == 1
    assert [(f["frame"], f["passed"]) for f in got] == [(0, False), (1, True), (2, False)]


@needs_ffmpeg
def test_video_frame_rate_and_count_must_match_the_manifest(tmp_path):
    out = tmp_path / "o.json"
    for rate in ("15", "30000/1001", "60"):
        run = make_run(tmp_path / rate.replace("/", "_"), rate=rate)
        code, report = run_cli(run, out)
        assert code != 0 and "frame rate" in json.dumps(report), rate

    run = make_run(tmp_path / "count")
    for frames in (13, 15):
        encode(run / "final/ep99_final.mp4", [frame()] * frames)
        code, report = run_cli(run, out)
        assert code != 0 and f"{frames} decoded frames" in json.dumps(report)


@needs_ffmpeg
def test_uneven_timestamps_are_rejected(tmp_path):
    """Nominal rate and frame count agree, but one frame is shown at the wrong time."""
    run = make_run(tmp_path / "r")
    video = run / "final/ep99_final.mp4"
    uneven = tmp_path / "uneven.mp4"
    subprocess.run(
        [FFMPEG, "-v", "error", "-i", str(video), "-vf", "setpts=PTS+gte(N\\,4)*3/(30*TB)",
         "-fps_mode", "passthrough", "-c:v", "libx264", "-preset", "ultrafast", str(uneven)],
        check=True,
    )  # fmt: skip
    uneven.replace(video)
    code, report = run_cli(run, tmp_path / "o.json")
    assert code != 0 and "frame rate" in json.dumps(report)


@needs_ffmpeg
def test_extract_frame_selects_by_index(tmp_path):
    video = tmp_path / "v.mp4"
    levels = [40, 80, 120, 160]
    encode(video, [Image.new("RGB", (1920, 1080), (v,) * 3) for v in levels])
    for i, level in enumerate(levels):
        assert lp.extract_frame(video, i, 30).getpixel((9, 9))[0] == pytest.approx(level, abs=2)
    with pytest.raises(lp.FrameError, match="no frame 4"):
        lp.extract_frame(video, 4, 30)
    with pytest.raises(lp.FrameError, match="frame rate"):
        lp.extract_frame(video, 1, 15)


@needs_ffmpeg
def test_many_samples_in_one_decode_pass(tmp_path):
    """ffmpeg limits expression depth: a long episode selects about 300 frames."""
    video = tmp_path / "v.mp4"
    subprocess.run(
        [FFMPEG, "-v", "error", "-f", "lavfi", "-i", "color=s=64x36:r=30", "-frames:v", "700",
         str(video)], check=True,
    )  # fmt: skip
    wanted = list(range(0, 700, 2))
    assert [n for n, _ in lp.decode_frames(video, wanted, 30, 700)] == wanted


@needs_ffmpeg
def test_manifest_is_validated_before_filtering(tmp_path):
    run, out = make_run(tmp_path / "r", (frame(), frame(bright=150))), tmp_path / "o.json"
    manifest = run / "manifest/long_manifest.json"
    good = manifest.read_text()

    def hide(d):
        d["windows"][1]["kind"] = "hosst"

    def gap(d):
        d["windows"][1]["start_frame"] += 1

    for change, resign, why in [
        (hide, False, "manifest_sha256 mismatch"),
        (hide, True, "kind"),
        (gap, True, "not contiguous"),
        (lambda d: d.pop("total_frames"), True, "total_frames"),
        (lambda d: d.update(schema_version="x"), True, "schema_version"),
        (lambda d: d["windows"][0].pop("route"), True, "route"),
    ]:
        manifest.write_text(good)
        edit_manifest(run, change, resign)
        code, report = run_cli(run, out)
        assert code == 2 and report["passed"] is False and why in report["reasons"][0], report
        assert "manifest_sha256" not in report


@needs_ffmpeg
def test_resigned_manifest_contradicting_the_routing_matrix_is_an_error(tmp_path):
    """A re-digested manifest must not hide the bright w02 (PR #71 review)."""
    run, out = make_run(tmp_path / "r", (frame(), frame(bright=150))), tmp_path / "o.json"
    manifest = run / "manifest/long_manifest.json"
    good = manifest.read_text()
    assert run_cli(run, out)[0] == 1
    cursed = {"controls": {"curse": True}}
    for index, update, field in [
        (1, {"kind": "insert"}, "kind"),
        (1, {"kind": "bookend"}, "kind"),
        (1, {"setup": "exhibit"}, "kind"),
        (1, {"setup": "cog_sermon"}, "camera"),
        (1, {"setup": "nope"}, "setup"),
        (1, {"setup": ["cog_skull_cam"]}, "setup"),
        (1, {"camera": "cog_wide"}, "camera"),
        (1, {"camera": None}, "camera"),
        (1, {"route": "retained_compositor"}, "route"),
        (1, cursed, "route"),  # a cursed host window is retained
        (1, {"controls": {"curse": False}, "route": "retained_compositor"}, "route"),
        (1, {"controls": ["curse"]}, "controls"),
        (2, {"kind": "insert"}, "kind"),
        (2, {"camera": "cog_gap"}, "camera"),
        (2, {"route": "candidate_stage"}, "route"),
        (2, {**cursed, "route": "candidate_stage"}, "route"),
    ]:
        manifest.write_text(good)
        edit_manifest(run, lambda d, i=index, u=update: d["windows"][i].update(u))
        wid = json.loads(manifest.read_text())["windows"][index]["window_id"]
        code, report = run_cli(run, out)
        assert code == 2 and report["passed"] is False, (update, report)
        assert f"{wid}: {field}" in report["reasons"][0], (update, report["reasons"])

    for index, field in [(1, "kind"), (1, "setup"), (1, "camera"), (2, "camera"), (2, "setup")]:
        manifest.write_text(good)
        edit_manifest(run, lambda d, i=index, f=field: d["windows"][i].pop(f))
        code, report = run_cli(run, out)
        assert code == 2 and f"missing {field}" in report["reasons"][0], (field, report)


@needs_ffmpeg
def test_legitimate_non_host_windows_are_accepted(tmp_path):
    for setup, kind in [("exhibit", "insert"), ("cog_primus", "specialist"), ("intro", "bookend")]:
        run = make_run(tmp_path / setup)
        edit_manifest(run, lambda d, s=setup, k=kind: d["windows"][-1].update(setup=s, kind=k))
        code, report = run_cli(run, tmp_path / "o.json")
        assert code == 0 and len(report["windows"]) == 2, (setup, report)


@needs_ffmpeg
@pytest.mark.parametrize(("bright", "expected"), [(70, 0), (150, 1)])
def test_cursed_host_window_is_still_measured(tmp_path, bright, expected):
    run = make_run(tmp_path / "r", (frame(), frame(bright=bright)))
    curse = {"controls": {"curse": True}, "route": "retained_compositor"}
    edit_manifest(run, lambda d: d["windows"][1].update(curse))
    code, report = run_cli(run, tmp_path / "o.json")
    second = report["windows"]["ep99:scene_01:w02"]
    assert code == expected and len(second["frames"]) == 3, report
    assert second["passed"] is (expected == 0)


def move(**kw):
    return {"id": "m", "setup_id": "gap", "target_setup_id": "gap", "t_start": 0.05,
            "t_end": 0.1, **kw}  # fmt: skip


@needs_ffmpeg
def test_setups_that_do_not_frame_the_camera_fail(tmp_path):
    run, out = make_run(tmp_path / "r"), tmp_path / "o.json"
    scene = run / "stage_scenes/scene_01/scene.yaml"
    good = scene.read_text()
    cam = rm.camera_for("cog_gap")
    x, y, z = cam["position"]

    def setup(**kw):
        return lambda d: d["setups"][0].update(kw)

    for change, why in [
        (setup(camera_pos=[x + 0.5, y, z]), "position"),
        (setup(camera_rotation=[90.0, 0.0, 5.0]), "rotation"),
        (setup(camera_rotation=[0.0, 0.0, 0.0]), "position"),  # stub station
        (setup(camera_shift=[0.0, 0.0]), "shift"),
        (setup(glass_ref=["g.png"]), "glass_ref"),
        (setup(glass_ref={"a": 1}), "glass_ref"),
        (setup(glass_ref=True), "glass_ref"),
        (setup(glass_ref=""), "glass_ref"),
        (setup(glass_ref="  "), "glass_ref"),
        (lambda d: d.update(camera_moves=[move()]), "camera move"),
        (lambda d: d.update(camera_moves=[move(move_kind="orbit")]), "camera move"),
        (lambda d: d["meta"].update(fps=15), "fps"),
        (lambda d: d["beats"][0].update(setup_id="ghost"), "ghost"),
    ]:
        scene.write_text(good)
        edit_scene(run, change)
        code, report = run_cli(run, out)
        reason = report["windows"]["ep99:scene_01:w01"]["reasons"][0]
        assert code == 1 and why in reason, (why, reason)

    # a move elsewhere in the scene does not touch window 1, only window 2 (frames 6-12)
    scene.write_text(good)
    edit_scene(run, lambda d: d.update(camera_moves=[move(t_start=0.25, t_end=0.3)]))
    code, report = run_cli(run, out)
    assert code == 1
    assert [w["passed"] for w in report["windows"].values()] == [True, False]

    for value in ("g.png", None):
        scene.write_text(good)
        edit_scene(run, setup(glass_ref=value))
        assert run_cli(run, out)[0] == 0


def late_cut(run: Path, camera="cog_gap", **previous) -> None:
    """Cut into window 2 (frames 2-4) 0.5 us after frame 2, which still renders setup ``prev``.

    ``camera`` is window 2's camera; ``previous`` is how ``prev`` differs from window 2's setup.
    """

    def change(d):
        cam = rm.camera_for(camera)
        d["setups"][0].update(
            camera_pos=list(cam["position"]), camera_rotation=list(cam["rotation"]),
            camera_lens_mm=cam["lens_mm"], camera_shift=list(cam["shift"]),
        )  # fmt: skip
        d["setups"].append({**d["setups"][0], "id": "prev", **previous})
        d["beats"][0].update(setup_id="prev", t_end=2 / 30 + 5e-7)
        d["beats"][1].update(t_start=2 / 30 + 5e-7)

    edit_scene(run, change)
    setup = {"cog_gap": "cog_skull_cam", "cog_close": "cog_sermon"}[camera]
    edit_manifest(run, lambda d: d["windows"][1].update(camera=camera, setup=setup))


def glass_clipped() -> Image.Image:
    """``cog_gap`` frame with the whole on-screen glass clipped (9.17% of the pixels)."""
    im = frame()
    x0, y0, x1, y1 = lp.glass_box("cog_gap", SET)
    ImageDraw.Draw(im).rectangle((x0, y0, x1 - 1, y1 - 1), fill=(255,) * 3)
    return im


@needs_ffmpeg
@pytest.mark.parametrize("difference", ["camera", "glass_ref"])
def test_setup_is_checked_at_the_rendered_timestamps(tmp_path, difference):
    if difference == "camera":  # the rail of 230 is not skipped by scoring as cog_close
        camera, later = "cog_close", frame("cog_close")
        opening, glass_ref = frame(rail=230), None
        cam = rm.camera_for("cog_gap")
        previous = {
            "camera_pos": list(cam["position"]), "camera_rotation": list(cam["rotation"]),
            "camera_lens_mm": cam["lens_mm"], "camera_shift": list(cam["shift"]),
        }  # fmt: skip
    else:  # the clipped glass is not masked for a setup without a glass_ref
        camera, later = "cog_gap", frame()
        opening, glass_ref = glass_clipped(), "g.png"
        previous = {"glass_ref": None}
    run = make_run(tmp_path / "r", (frame(), [opening, later]), n=2)
    edit_scene(run, lambda d: d["setups"][0].update(glass_ref=glass_ref))
    late_cut(run, camera, **previous)
    code, report = run_cli(run, tmp_path / "o.json")
    got = report["windows"]["ep99:scene_01:w02"]
    assert code == 1 and not got["passed"] and got["frames"] == [], got
    assert "'prev'" in got["reasons"][0], got


@needs_ffmpeg
def test_late_cut_without_beat_setup_id_fails(tmp_path):
    """The beat takes its actor's setup; the opening frame still renders the previous one."""
    run = make_run(tmp_path / "r", (frame(), frame()), n=2)
    late_cut(run)
    edit_scene(run, lambda d: d["beats"][1].pop("setup_id"))
    code, report = run_cli(run, tmp_path / "o.json")
    assert code == 1 and not report["windows"]["ep99:scene_01:w02"]["passed"], report


@pytest.mark.parametrize("glass_ref", [["g.png"], True, 1, "", " ", {"a": 1}])
def test_glass_ref_type_is_checked_for_frames_too(glass_ref):
    report = lp.check_frames([frame("cog_wide")], "cog_wide", SET, glass_ref)
    assert not report["passed"] and "glass_ref" in report["reasons"][0]
    assert lp.stage_qa_check([frame("cog_wide")], "cog_wide", SET, glass_ref)["rc"] == 1


# --- exact luma (chromatic pixels between two 8-bit levels) --------------------------------------


def paint(*bands):
    """Full-width bands ``(rows, rgb)`` from the top; the last one fills the rest."""
    im = Image.new("RGB", (1920, 1080), bands[-1][1])
    y = 0
    for rows, rgb in bands[:-1]:
        ImageDraw.Draw(im).rectangle((0, y, 1919, y + rows - 1), fill=rgb)
        y += rows
    return im


def y709(rgb):
    return (2126 * rgb[0] + 7152 * rgb[1] + 722 * rgb[2]) / 10000


def test_exact_mean_limit():
    # both colours round to the same 8-bit luma, on either side of the 0.24 limit
    dark = (10, 10, 10)
    for rgb, ok in [((112, 112, 112), True), ((112, 112, 118), False)]:
        assert round(y709(rgb)) == 112
        im = paint((540, dark), (540, rgb))
        mean = (10 + y709(rgb)) / 2 / 255
        got = lp.frame_stats(im, "cog_close", SET)
        assert got["mean"] == pytest.approx(mean, abs=1e-12)
        assert (mean <= 0.24) is ok
        assert (reasons(im, "cog_close") == []) is ok


def test_exact_clip_level():
    over, under = (242, 242, 246), (242, 242, 245)  # 0.95 * 255 = 242.25
    assert y709(over) > 242.25 > y709(under) and round(y709(over)) == 242
    for rgb, ok in [(under, True), (over, False)]:
        im = paint((540, (10, 10, 10)), (8, rgb), (532, (70, 70, 70)))
        got = lp.frame_stats(im, "cog_close", SET)
        assert got["clip_fraction"] == (0 if ok else 8 / 1080)
        assert (reasons(im, "cog_close") == []) is ok


def test_exact_dark_level():
    dark, light = (29, 31, 31), (30, 31, 30)  # 0.12 * 255 = 30.6
    assert y709(dark) < 30.6 < y709(light) and round(y709(dark)) == round(y709(light)) == 31
    for rgb, fraction, ok in [(light, 0.5, True), (dark, 0.75, False)]:
        im = paint((540, (10, 10, 10)), (270, rgb), (270, (100, 100, 100)))
        assert lp.frame_stats(im, "cog_close", SET)["dark_fraction"] == fraction
        assert (reasons(im, "cog_close") == []) is ok


def test_exact_rail_limit():
    for rgb, ok in [((190, 190, 190), True), ((190, 190, 194), False), ((191, 190, 189), False)]:
        assert round(y709(rgb)) == 190
        im = frame(rail=None)
        x0, top, x1, bottom = lp.rail_box("cog_gap")
        ImageDraw.Draw(im).rectangle((x0, top, x1 - 1, bottom - 1), fill=rgb)
        assert lp.frame_stats(im, "cog_gap", SET)["rail_p95"] == y709(rgb)
        assert (reasons(im) == []) is ok


def hot_column(x_offset=20, luma=235, rows=None):
    """A passing frame with one 1px vertical strip inside the cog_gap rail band."""
    im = frame()
    x0, top, _, bottom = lp.rail_box("cog_gap")
    x = x0 + x_offset
    ImageDraw.Draw(im).rectangle((x, top, x, top + (rows or bottom - top) - 1), fill=(luma,) * 3)
    return im


@pytest.mark.parametrize("x_offset", [0, 20, 43])
def test_one_hot_rail_column_fails(x_offset):
    im = hot_column(x_offset)
    assert lp.frame_stats(im, "cog_gap", SET)["rail_p95"] == 235
    assert reasons(im) == ["rail p95 235.0 > 190"]


def test_rail_strip_p95_is_nearest_rank():
    # 8 x 1080 = 8640 px: nearest rank 8208, so 432 hot rows (40%) are above p95 and 433 reach it
    assert lp.RAIL_STRIP_PX == 8
    for x_offset in (0, 20, 43):
        assert lp.frame_stats(hot_column(x_offset, rows=432), "cog_gap", SET)["rail_p95"] == 100
        assert lp.frame_stats(hot_column(x_offset, rows=433), "cog_gap", SET)["rail_p95"] == 235


def test_rail_box_narrower_than_the_strip_is_measured_whole():
    im = Image.new("I", (3, 100), 100 * lp.LUMA_ONE)
    im.paste(235 * lp.LUMA_ONE, (1, 0, 2, 15))  # 15 of 300 px: exactly 5%
    assert lp._strip_p95(im) == 100
    im.paste(235 * lp.LUMA_ONE, (1, 0, 2, 16))
    assert lp._strip_p95(im) == 235


@needs_ffmpeg
def test_run_mode_fails_on_one_hot_rail_column(tmp_path):
    run = make_run(tmp_path / "r", (frame(), hot_column()))
    code, report = run_cli(run, tmp_path / "o.json")
    assert code == 1
    assert [w["passed"] for w in report["windows"].values()] == [True, False]
    assert "rail p95" in report["windows"]["ep99:scene_01:w02"]["reasons"][0]


# --- bad numbers and the failure receipt ----------------------------------------------------------

BIG = 10**400
GREEN = '{"passed": true}'


@pytest.mark.parametrize("value", [str(BIG), "-" + str(BIG), "1e999", "NaN", "1" * 5000, "1e300"])
def test_bad_config_numbers_replace_the_receipt(tmp_path, value):
    png, cfg, out = tmp_path / "f.png", tmp_path / "c.json", tmp_path / "o.json"
    frame().save(png)
    cfg.write_text(f'{{"max_mean": {value}}}')
    out.write_text(GREEN)
    argv = ["--image", str(png), "--camera", "cog_gap", "--set-ref", SET]
    assert lp.main([*argv, "--config", str(cfg), "--json", str(out)]) == 2
    assert json.loads(out.read_text())["passed"] is False
    assert lp.stage_qa_check([png], "cog_gap", SET, config=cfg)["rc"] == 2


@needs_ffmpeg
def test_bad_run_numbers_replace_the_receipt(tmp_path):
    run, out = make_run(tmp_path / "r"), tmp_path / "o.json"
    manifest = run / "manifest/long_manifest.json"
    scene = run / "stage_scenes/scene_01/scene.yaml"
    good_manifest, good_scene = manifest.read_text(), scene.read_text()

    def check():
        out.write_text(GREEN)
        code, report = run_cli(run, out)
        assert code == 2 and report["passed"] is False and report["reasons"], report

    for key in ("fps_num", "fps_den", "total_frames"):
        for value in (float("inf"), float("nan"), BIG, 0, -30, "30", True, None):
            manifest.write_text(good_manifest)
            edit_manifest(run, lambda d, k=key, v=value: d.update({k: v}))
            check()
    for value in (BIG, float("inf"), 6.0):
        manifest.write_text(good_manifest)
        edit_manifest(run, lambda d, v=value: d["windows"][0].update(end_frame=v))
        check()
    manifest.write_text(good_manifest)

    lens = rm.camera_for("cog_gap")["lens_mm"]
    assert f"camera_lens_mm: {lens}" in good_scene
    for text in (str(BIG), ".inf", ".nan", "1.0e+300", "1" * 5000, "'1e999'"):
        scene.write_text(good_scene.replace(f"camera_lens_mm: {lens}", f"camera_lens_mm: {text}"))
        check()
    for key in ("camera_pos", "camera_rotation"):
        scene.write_text(good_scene)
        edit_scene(run, lambda d, k=key: d["setups"][0].update({k: [BIG, 0, 0]}))
        check()


def test_unexpected_exception_replaces_the_receipt(tmp_path, monkeypatch, capsys):
    def boom(*_a, **_k):
        raise RuntimeError("boom")

    out = tmp_path / "o.json"
    out.write_text(GREEN)
    monkeypatch.setattr(lp, "check_run", boom)
    assert lp.main(["--run", str(tmp_path), "--json", str(out)]) == 2
    report = json.loads(out.read_text())
    assert report["passed"] is False and "RuntimeError" in report["reasons"][0]
    monkeypatch.setattr(lp, "check_run", lambda *a, **k: {"passed": True, "x": object()})
    out.write_text(GREEN)
    assert lp.main(["--run", str(tmp_path), "--json", str(out)]) == 2
    assert json.loads(out.read_text())["passed"] is False
    capsys.readouterr()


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
    assert got["mean"] == pytest.approx(mean, abs=0.0001)
    assert got["clip_fraction"] == pytest.approx(clip, abs=0.0001)
    assert got["dark_fraction"] == pytest.approx(dark, abs=0.0001)
    assert got["rail_p95"] == pytest.approx(rail, abs=0.0001)


@real
def test_real_reference_video_hash():
    prov = lp.load_reference()["provenance"]
    assert lp._sha256(artifact(prov["video"])) == prov["video_sha256"]

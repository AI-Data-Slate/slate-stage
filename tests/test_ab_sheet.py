"""Tests for the SS-SLICE.3 A/B parity packet generator (slate_stage.tools.ab_sheet).

No real video or ffmpeg: a fake runner stands in for ``subprocess.run`` and writes
deterministic synthetic PNGs / placeholder MP4s, and answers ffprobe from a table.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path

import pytest
from PIL import Image

from slate_stage.tools import ab_sheet

REPO = Path(__file__).parent.parent
CUES = REPO / "scenes" / "ep09_s02_excerpt" / "cues.json"
PERF = REPO / "scenes" / "ep09_s02_excerpt" / "performance.json"
AIRED_CUES = REPO / "scenes" / "ep09_s02" / "cues.json"  # 24 fps, not the excerpt
AIRED_PERF = REPO / "scenes" / "ep09_s02" / "performance.json"

STAGE_BYTES = b"stage-excerpt-bytes"
STAGE_SHA = hashlib.sha256(STAGE_BYTES).hexdigest()


def metrics_in(**over):
    doc = {
        "frames": 1152,
        "fps": 30,
        "duration_s": 38.4,
        "blender_wall_s": 456.9,
        "blender_sec_per_frame": 0.3966,
        "pil_sec_per_frame": 0.0548,
        "pil_equiv_1152_s": 63.16,
        "wall_ratio": 7.23,
        "shots": [
            {"index": 1, "beat": "shot_01", "frames": 40, "start": 0.0, "cam": "cog_close"},
            {"index": 2, "beat": "shot_02", "frames": 323, "start": 1.333333, "cam": "cog_feed"},
            {"index": 3, "beat": "shot_03", "frames": 330, "start": 12.1, "cam": "cog_close"},
            {"index": 4, "beat": "shot_04", "frames": 62, "start": 23.1, "cam": "cog_gap"},
            {"index": 5, "beat": "shot_05", "frames": 397, "start": 25.166666, "cam": "cog_feed"},
        ],
        "gates": {f"shot_{i}": {"gates": 0, "set_gates": 0} for i in range(1, 6)},
        "sync": {"passed": True, "exit": 0},
        "mp4_sha256": STAGE_SHA,
    }
    doc.update(over)
    return doc


def shade(idx: int) -> int:
    return (idx * 7) % 256


class FakeRunner:
    """Records argv; writes synthetic outputs; answers ffprobe from a table."""

    def __init__(
        self,
        ref_frames=2134,
        stage_frames=1152,
        audio="38.4",
        size=(1920, 1080),
        rate="30/1",
        fail_on=None,
        black_ref=False,
        sbs_frames=1152,
    ):
        self.calls: list[list[str]] = []
        self.ref_frames, self.stage_frames, self.audio = ref_frames, stage_frames, audio
        self.size, self.rate, self.fail_on = size, rate, fail_on
        self.black_ref, self.sbs_frames = black_ref, sbs_frames

    def _probe(self, argv):
        name = Path(argv[-1]).name
        width, height = self.size
        frames = self.ref_frames
        if name in ("stage_excerpt.mp4", "ab_stage.mp4"):
            frames = self.stage_frames
        elif name == "ab_side_by_side.mp4":
            frames, width = self.sbs_frames, width * 2
        doc = {
            "streams": [
                {
                    "codec_type": "video",
                    "width": width,
                    "height": height,
                    "r_frame_rate": self.rate,
                    "avg_frame_rate": self.rate,
                    "nb_read_frames": str(frames),
                },
                {"codec_type": "audio", "codec_name": "aac", "duration": self.audio},
            ]
        }
        return subprocess.CompletedProcess(argv, 0, json.dumps(doc), "")

    def __call__(self, argv, **kw):
        argv = [str(a) for a in argv]
        self.calls.append(argv)
        if Path(argv[0]).name == "ffprobe":
            return self._probe(argv)
        if self.fail_on and self.fail_on in " ".join(argv):
            return subprocess.CompletedProcess(argv, 1, "", "injected failure")
        out = Path(argv[-1])
        if out.suffix == ".png":
            idx = int(re.search(r"eq\(n\\,(\d+)\)", " ".join(argv)).group(1))
            src = Path(argv[argv.index("-i") + 1]).name
            if src in ("stage_excerpt.mp4", "ab_stage.mp4"):
                color = (30, 40, shade(idx))
            elif src == "scene_01.mp4":
                color = (shade(idx), 200, 20)
            else:
                color = (0, 0, 0) if self.black_ref else (shade(idx) or 1, 40, 90)
            Image.new("RGB", (1920, 1080), color).save(out)
        else:
            out.write_bytes(b"MP4:" + " ".join(argv).encode())
        return subprocess.CompletedProcess(argv, 0, "", "")


@pytest.fixture
def inputs(tmp_path):
    (tmp_path / "ref_scene02.mp4").write_bytes(b"ref")
    (tmp_path / "stage_excerpt.mp4").write_bytes(STAGE_BYTES)
    (tmp_path / "scene_01.mp4").write_bytes(b"wide")
    wide = tmp_path / "wide.png"
    Image.new("RGB", (1920, 1080), (30, 90, 40)).save(wide)
    metrics = tmp_path / "render_metrics.json"
    metrics.write_text(json.dumps(metrics_in()), encoding="utf-8")
    return tmp_path, wide, metrics


def _run(tmp_path, wide, metrics, runner=None, out=None, window="407,1559", cues=CUES, perf=PERF):
    runner = runner or FakeRunner()
    out = out or tmp_path / "gq"
    rc = ab_sheet.main(
        [
            "--ref",
            str(tmp_path / "ref_scene02.mp4"),
            "--ref-window",
            window,
            "--stage",
            str(tmp_path / "stage_excerpt.mp4"),
            "--cues",
            str(cues),
            "--perf",
            str(perf),
            "--wide-frame",
            str(wide),
            "--metrics",
            str(metrics),
            "--out",
            str(out),
        ],
        runner=runner,
    )
    return rc, runner, out


def _write_metrics(path, **over):
    path.write_text(json.dumps(metrics_in(**over)), encoding="utf-8")


def test_frame_indices():
    assert ab_sheet.ref_index(0.65, 407) == 407 + round(0.65 * 30)
    assert ab_sheet.stage_index(37.2) == round(37.2 * 30)
    assert ab_sheet.WIDE_REF_INDEX == 660
    assert len(ab_sheet.TIMES) == 9


def test_cam_for_time_uses_shot_starts():
    shots = metrics_in()["shots"]
    assert ab_sheet.cam_for_time(0.65, shots) == "cog_close"
    assert ab_sheet.cam_for_time(3.5, shots) == "cog_feed"
    assert ab_sheet.cam_for_time(24.1, shots) == "cog_gap"
    assert ab_sheet.cam_for_time(28.0, shots) == "cog_feed"


def test_extract_frame_uses_select_eq(tmp_path):
    runner = FakeRunner()
    dest = tmp_path / "f.png"
    ab_sheet.extract_frame(runner, tmp_path / "ref_scene02.mp4", 417, dest)
    argv = runner.calls[0]
    assert argv[0] == "ffmpeg"
    assert "select='eq(n\\,417)'" in argv
    assert dest.exists()


def test_all_six_files_written_with_layout_and_nothing_else(inputs):
    tmp_path, wide, metrics = inputs
    rc, _, out = _run(tmp_path, wide, metrics)
    assert rc == 0
    assert sorted(p.name for p in out.iterdir()) == sorted(ab_sheet.PACKET)
    assert Image.open(out / "ab_sheet.png").size == (1920, 5400)
    assert Image.open(out / "ab_phone.png").size == (720, 2030)


def _px(img, x, y):
    return img.getpixel((x, y))


@pytest.mark.parametrize(
    ("name", "cell"), [("ab_sheet.png", (960, 540)), ("ab_phone.png", (360, 203))]
)
def test_rows_come_from_the_right_source_and_order(inputs, name, cell):
    tmp_path, wide, metrics = inputs
    _, _, out = _run(tmp_path, wide, metrics)
    sheet = Image.open(out / name).convert("RGB")
    w, h = cell
    for n, t in enumerate(ab_sheet.TIMES):
        y = n * h + h * 3 // 4
        left, right = _px(sheet, w // 2, y), _px(sheet, w + w // 2, y)
        want_ref = shade(407 + round(t * 30)) or 1
        assert abs(left[0] - want_ref) <= 2 and left[2] in range(88, 93), (name, n, left)
        assert right[:2] == (30, 40) or abs(right[0] - 30) <= 2
        assert abs(right[2] - shade(round(t * 30))) <= 2, (name, n, right)
    y = 9 * h + h * 3 // 4
    ref10, stage10 = _px(sheet, w // 2, y), _px(sheet, w + w // 2, y)
    assert abs(ref10[0] - shade(660)) <= 2 and abs(ref10[1] - 200) <= 2  # scene_01 frame 660
    assert all(abs(a - b) <= 2 for a, b in zip(stage10, (30, 90, 40), strict=True))


def test_metrics_required_keys_and_row_ten_unscored(inputs):
    tmp_path, wide, metrics = inputs
    _, _, out = _run(tmp_path, wide, metrics)
    m = json.loads((out / "ab_metrics.json").read_text())
    for key in (
        "ref_window",
        "frames_ref",
        "frames_stage",
        "sync_max_offset_frames",
        "per_row_ssim",
        "mean_ssim",
        "blender_wall_s",
        "blender_sec_per_frame",
        "pil_sec_per_frame",
        "pil_equiv_1152_s",
        "wall_ratio",
    ):
        assert key in m, key
    assert m["ref_window"] == [407, 1559]
    assert m["frames_ref"] == 1152 and m["frames_stage"] == 1152
    assert m["sync_max_offset_frames"] == 0
    assert m["stage_mp4_sha256"] == STAGE_SHA
    assert [r["row"] for r in m["per_row_ssim"]] == list(range(1, 10))
    assert [r["t_s"] for r in m["per_row_ssim"]] == ab_sheet.TIMES
    assert [r["cam"] for r in m["per_row_ssim"]][:2] == ["cog_close", "cog_feed"]
    assert all({"row", "t_s", "cam", "ssim", "luma_ratio"} <= set(r) for r in m["per_row_ssim"])
    mean = sum(r["ssim"] for r in m["per_row_ssim"]) / 9
    assert m["mean_ssim"] == pytest.approx(mean)
    # expected values rebuilt independently from the known flat synthetic colours
    for r, t in zip(m["per_row_ssim"], ab_sheet.TIMES, strict=True):
        ref = Image.new("RGB", (1920, 1080), (shade(407 + round(t * 30)) or 1, 40, 90))
        stage = Image.new("RGB", (1920, 1080), (30, 40, shade(round(t * 30))))
        want_ssim, want_ratio = ab_sheet.score_pair(ref, stage)
        assert r["ssim"] == pytest.approx(want_ssim)
        assert r["luma_ratio"] == pytest.approx(want_ratio)
    assert m["blender_wall_s"] == 456.9


def test_score_pair_known_values():
    flat = Image.new("RGB", (64, 64), (100, 100, 100))
    half = Image.new("RGB", (64, 64), (50, 50, 50))
    ssim, ratio = ab_sheet.score_pair(flat, flat)
    assert ssim == pytest.approx(1.0) and ratio == pytest.approx(1.0)
    ssim, ratio = ab_sheet.score_pair(flat, half)
    assert ratio == pytest.approx(0.5, abs=0.01)
    assert ssim < 1.0


def test_metrics_json_is_strict(inputs):
    tmp_path, wide, metrics = inputs
    _, _, out = _run(tmp_path, wide, metrics)

    def reject(token):
        raise AssertionError(f"non-strict JSON constant {token}")

    json.loads((out / "ab_metrics.json").read_text(), parse_constant=reject)


def test_side_by_side_is_hstack_of_ref_window_with_stage_audio(inputs):
    tmp_path, wide, metrics = inputs
    _, runner, _ = _run(tmp_path, wide, metrics)
    sbs = next(c for c in runner.calls if "-filter_complex" in c)
    joined = " ".join(sbs)
    assert "trim=start_frame=407:end_frame=1559" in joined
    assert "hstack=inputs=2" in joined
    assert "-map 1:a" in joined
    assert Path(sbs[-1]).name == "ab_side_by_side.mp4"


def test_finished_packet_videos_are_probed(inputs):
    tmp_path, wide, metrics = inputs
    _, runner, _ = _run(tmp_path, wide, metrics)
    probed = [Path(c[-1]).name for c in runner.calls if c[0] == "ffprobe"]
    # the input is snapshotted once; every later read (including the probe) is the copy
    assert {"ab_stage.mp4", "ab_side_by_side.mp4"} <= set(probed)
    assert any("-count_frames" in c for c in runner.calls if c[0] == "ffprobe")


def test_extracts_expected_frames(inputs):
    tmp_path, wide, metrics = inputs
    _, runner, _ = _run(tmp_path, wide, metrics)
    text = "\n".join(" ".join(c) for c in runner.calls)
    for t in ab_sheet.TIMES:
        assert f"eq(n\\,{407 + round(t * 30)})" in text
        assert f"eq(n\\,{round(t * 30)})" in text
    assert "eq(n\\,660)" in text


def test_sync_failure_exits_1(inputs, monkeypatch):
    tmp_path, wide, metrics = inputs
    monkeypatch.setattr(
        ab_sheet.qa_sync,
        "analyze",
        lambda *a, **k: {"passed": True, "reasons": [], "max_offset_frames": 2},
    )
    rc, _, _ = _run(tmp_path, wide, metrics)
    assert rc == 1
    monkeypatch.setattr(
        ab_sheet.qa_sync,
        "analyze",
        lambda *a, **k: {"passed": False, "reasons": ["x"], "max_offset_frames": 0},
    )
    rc, _, _ = _run(tmp_path, wide, metrics, out=tmp_path / "gq2")
    assert rc == 1


def test_wrong_performance_is_rejected(inputs):
    """The 24 fps aired scene_02 cues are not the zero-lead 30 fps excerpt."""
    tmp_path, wide, metrics = inputs
    rc, _, out = _run(tmp_path, wide, metrics, cues=AIRED_CUES, perf=AIRED_PERF)
    assert rc == 2
    assert not out.exists() or not list(out.glob("*.png"))


def test_malformed_cues_json_is_controlled_error(inputs):
    tmp_path, wide, metrics = inputs
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    rc, _, _ = _run(tmp_path, wide, metrics, cues=bad)
    assert rc == 2


@pytest.mark.parametrize("window", ["408,1560", "406,1558", "0,1152", "407,1559,1", "a,b"])
def test_only_the_locked_window_is_accepted(inputs, window):
    tmp_path, wide, metrics = inputs
    rc, runner, _ = _run(tmp_path, wide, metrics, window=window)
    assert rc == 2
    assert runner.calls == []


def test_wrong_stage_frame_count_exits_1(inputs):
    tmp_path, wide, metrics = inputs
    rc, _, _ = _run(tmp_path, wide, metrics, runner=FakeRunner(stage_frames=1151))
    assert rc == 1


def test_short_reference_exits_1(inputs):
    tmp_path, wide, metrics = inputs
    rc, _, _ = _run(tmp_path, wide, metrics, runner=FakeRunner(ref_frames=1558))
    assert rc == 1
    rc, _, _ = _run(
        tmp_path, wide, metrics, runner=FakeRunner(ref_frames=1559), out=tmp_path / "gq_ok"
    )
    assert rc == 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"size": (1280, 720)},
        {"rate": "24/1"},
        {"rate": "0/0"},
        {"rate": "garbage"},
    ],
)
def test_wrong_dimensions_or_rate_exit_1(inputs, kwargs):
    tmp_path, wide, metrics = inputs
    rc, _, out = _run(tmp_path, wide, metrics, runner=FakeRunner(**kwargs))
    assert rc == 1
    assert not out.exists() or not list(out.iterdir())


def test_audio_duration_tolerance_boundaries(inputs):
    tmp_path, wide, metrics = inputs
    for i, (audio, rc_want) in enumerate(
        [
            ("38.4", 0),
            ("38.45", 0),
            ("38.35", 0),
            ("38.451", 1),
            ("38.349", 1),
        ]
    ):
        rc, _, _ = _run(
            tmp_path, wide, metrics, runner=FakeRunner(audio=audio), out=tmp_path / f"gq{i}"
        )
        assert rc == rc_want, audio


@pytest.mark.parametrize("audio", ["nan", "inf", "-inf", "N/A", "", "abc"])
def test_unusable_audio_duration_exits_1(inputs, audio):
    tmp_path, wide, metrics = inputs
    rc, _, _ = _run(tmp_path, wide, metrics, runner=FakeRunner(audio=audio))
    assert rc == 1


def test_probe_without_audio_stream_exits_1(inputs):
    tmp_path, wide, metrics = inputs

    class NoAudio(FakeRunner):
        def _probe(self, argv):
            res = super()._probe(argv)
            doc = json.loads(res.stdout)
            doc["streams"] = doc["streams"][:1]
            return subprocess.CompletedProcess(argv, 0, json.dumps(doc), "")

    rc, _, _ = _run(tmp_path, wide, metrics, runner=NoAudio())
    assert rc == 1


def test_side_by_side_must_have_1152_frames(inputs):
    tmp_path, wide, metrics = inputs
    rc, _, out = _run(tmp_path, wide, metrics, runner=FakeRunner(sbs_frames=1151))
    assert rc == 1
    assert not out.exists() or not list(out.glob("*.png"))


def test_black_reference_frame_is_a_gate_failure(inputs):
    tmp_path, wide, metrics = inputs
    rc, _, _ = _run(tmp_path, wide, metrics, runner=FakeRunner(black_ref=True))
    assert rc == 1


def test_unreadable_wide_frame_is_bad_input(inputs):
    tmp_path, wide, metrics = inputs
    wide.write_bytes(b"not a png")
    rc, _, _ = _run(tmp_path, wide, metrics)
    assert rc == 2


def test_stage_hash_must_match_render_receipt(inputs):
    tmp_path, wide, metrics = inputs
    _write_metrics(metrics, mp4_sha256="0" * 64)
    rc, runner, _ = _run(tmp_path, wide, metrics)
    assert rc == 2
    assert runner.calls == []


@pytest.mark.parametrize(
    "over",
    [
        {"mp4_sha256": None},
        {"frames": 1151},
        {"fps": 24},
        {"duration_s": 69.4},
        {"shots": []},
        {"shots": [{"cam": "x"}]},
        {"wall_ratio": float("nan")},
        {"pil_equiv_1152_s": float("inf")},
        {"blender_wall_s": "456"},
        {"blender_sec_per_frame": True},
        {"gates": {}},
        {
            "gates": {
                f"shot_{i}": {"gates": 0, "set_gates": 1 if i == 3 else 0} for i in range(1, 6)
            }
        },
        {"sync": {"passed": False}},
    ],
)
def test_bad_render_receipt_exits_2(inputs, over):
    tmp_path, wide, metrics = inputs
    _write_metrics(metrics, **over)
    rc, _, _ = _run(tmp_path, wide, metrics)
    assert rc == 2


_SHOTS = metrics_in()["shots"]


@pytest.mark.parametrize(
    "over",
    [
        # gate identities: shot_3 replaced by shot_6
        {"gates": {f"shot_{i}": {"gates": 0, "set_gates": 0} for i in (1, 2, 6, 4, 5)}},
        {
            "gates": {
                **{f"shot_{i}": {"gates": 0, "set_gates": 0} for i in range(1, 6)},
                "shot_6": {"gates": 0, "set_gates": 0},
            }
        },
        # boolean exit codes
        {"gates": {f"shot_{i}": {"gates": False, "set_gates": 0} for i in range(1, 6)}},
        {"gates": {f"shot_{i}": {"gates": 0, "set_gates": 0, "extra": 0} for i in range(1, 6)}},
        # passed contradicts exit
        {"sync": {"passed": True, "exit": 1}},
        {"sync": {"passed": False, "exit": 0}},
        {"sync": {"passed": True, "exit": True}},
        {"sync": {"passed": True}},
        # five identical starts mislabel every row
        {"shots": [{**s, "start": 0.0} for s in _SHOTS]},
        {"shots": [{**s, "index": 1} for s in _SHOTS]},
        {"shots": [{**s, "beat": "x"} for s in _SHOTS]},
        {"blender_wall_s": 10**400},
    ],
)
def test_receipt_identity_and_exit_contract(inputs, over):
    tmp_path, wide, metrics = inputs
    _write_metrics(metrics, **over)
    rc, _, _ = _run(tmp_path, wide, metrics)
    assert rc == 2


def test_truncated_excerpt_is_rejected(inputs):
    """Only the first Ferrum turn and no Nine visemes still 'passes' sync; it must not."""
    tmp_path, wide, metrics = inputs
    doc = json.loads(CUES.read_text(encoding="utf-8"))
    doc["turns"] = doc["turns"][:1]
    doc["visemes"] = [v for v in doc["visemes"] if v["actor"] == "ferrum"]
    cut = tmp_path / "cut_cues.json"
    cut.write_text(json.dumps(doc), encoding="utf-8")
    rc, _, out = _run(tmp_path, wide, metrics, cues=cut)
    assert rc == 2
    assert not out.exists() or not list(out.glob("*.png"))


def test_publish_refuses_directory_destination_and_keeps_it(tmp_path):
    out, stage = tmp_path / "out", tmp_path / "stage"
    out.mkdir()
    stage.mkdir()
    for name in ab_sheet.PACKET:
        (stage / name).write_text(f"new-{name}")
    (out / "GQ.md").mkdir()
    (out / "GQ.md" / "sentinel").write_text("keep")
    with pytest.raises(ab_sheet.AbError) as exc:
        ab_sheet.publish(stage, out)
    assert exc.value.code == 2
    assert (out / "GQ.md" / "sentinel").read_text() == "keep"
    assert not any((out / n).exists() for n in ab_sheet.PACKET if n != "GQ.md")


def test_publish_keeps_backup_when_restore_fails(tmp_path, monkeypatch):
    out, stage = tmp_path / "out", tmp_path / "stage"
    out.mkdir()
    stage.mkdir()
    for name in ab_sheet.PACKET:
        (out / name).write_text(f"old-{name}")
        (stage / name).write_text(f"new-{name}")
    real = ab_sheet.os.replace
    state = {"n": 0}

    def flaky(src, dst):
        if Path(src).parent == stage:
            state["n"] += 1
            if state["n"] == 3:
                raise OSError("disk full")
        elif Path(src).parent.name.startswith(".prev_"):
            raise OSError("restore denied")
        return real(src, dst)

    monkeypatch.setattr(ab_sheet.os, "replace", flaky)
    with pytest.raises(ab_sheet.AbError) as exc:
        ab_sheet.publish(stage, out)
    assert "preserved" in str(exc.value)
    kept = [p for p in out.glob(".prev_*") if p.is_dir()]
    assert kept
    assert any(
        (kept[0] / n).read_text() == f"old-{n}" for n in ab_sheet.PACKET if (kept[0] / n).exists()
    )


def test_stage_is_hashed_once_and_published_copy_matches(inputs):
    """The published ab_stage.mp4 is the very bytes whose sha256 matched the receipt."""
    tmp_path, wide, metrics = inputs
    _, _, out = _run(tmp_path, wide, metrics)
    got = hashlib.sha256((out / "ab_stage.mp4").read_bytes()).hexdigest()
    assert got == STAGE_SHA


def test_non_object_receipt_exits_2(inputs):
    tmp_path, wide, metrics = inputs
    metrics.write_text("[]", encoding="utf-8")
    assert _run(tmp_path, wide, metrics)[0] == 2
    metrics.write_text("{nope", encoding="utf-8")
    assert _run(tmp_path, wide, metrics, out=tmp_path / "g2")[0] == 2


def test_failed_rerun_keeps_previous_packet(inputs):
    tmp_path, wide, metrics = inputs
    rc, _, out = _run(tmp_path, wide, metrics)
    assert rc == 0
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir()}
    rc, _, _ = _run(tmp_path, wide, metrics, runner=FakeRunner(fail_on="hstack"))
    assert rc == 1
    after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir()}
    assert after == before
    md = (out / "GQ.md").read_text()
    assert hashlib.sha256((out / "ab_stage.mp4").read_bytes()).hexdigest() in md


def test_rerun_overwrites_cleanly_and_leaves_no_staging(inputs):
    tmp_path, wide, metrics = inputs
    _run(tmp_path, wide, metrics)
    rc, _, out = _run(tmp_path, wide, metrics)
    assert rc == 0
    assert sorted(p.name for p in out.iterdir()) == sorted(ab_sheet.PACKET)


def test_publish_failure_restores_previous_packet(tmp_path, monkeypatch):
    out, stage = tmp_path / "out", tmp_path / "stage"
    out.mkdir()
    stage.mkdir()
    for name in ab_sheet.PACKET:
        (out / name).write_text(f"old-{name}")
        (stage / name).write_text(f"new-{name}")
    real = ab_sheet.os.replace
    state = {"n": 0}

    def flaky(src, dst):
        if Path(src).parent == stage:
            state["n"] += 1
            if state["n"] == 3:
                raise OSError("disk full")
        return real(src, dst)

    monkeypatch.setattr(ab_sheet.os, "replace", flaky)
    with pytest.raises(ab_sheet.AbError):
        ab_sheet.publish(stage, out)
    assert {n: (out / n).read_text() for n in ab_sheet.PACKET} == {
        n: f"old-{n}" for n in ab_sheet.PACKET
    }


def test_gq_md_renders_template_and_hashes_match_files(inputs):
    tmp_path, wide, metrics = inputs
    _, _, out = _run(tmp_path, wide, metrics)
    md = (out / "GQ.md").read_text()
    assert "[407, 1559)" in md
    assert "SIGN | REWORK" in md
    assert "| row | t_s | cam | SSIM | luma ratio |" in md
    assert "UNSCORED" in md
    assert "wall_ratio" in md
    assert "frames_ref" in md and "1152" in md
    assert f"`{STAGE_SHA}`" in md
    for name in ab_sheet.PACKET:
        if name != "GQ.md":
            assert f"- {name}: `{hashlib.sha256((out / name).read_bytes()).hexdigest()}`" in md


def test_missing_input_exits_2(inputs):
    tmp_path, wide, metrics = inputs
    (tmp_path / "scene_01.mp4").unlink()
    rc, _, _ = _run(tmp_path, wide, metrics)
    assert rc == 2

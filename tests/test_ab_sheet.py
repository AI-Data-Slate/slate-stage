"""Tests for the SS-SLICE.3 A/B parity packet generator (slate_stage.tools.ab_sheet).

No real video or ffmpeg: a fake runner stands in for ``subprocess.run`` and writes
deterministic synthetic PNGs / placeholder MP4s.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pytest
from PIL import Image

from slate_stage.tools import ab_sheet

REPO = Path(__file__).parent.parent
CUES = REPO / "scenes" / "ep09_s02" / "cues.json"
PERF = REPO / "scenes" / "ep09_s02" / "performance.json"

METRICS_IN = {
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
}


class FakeRunner:
    """Records argv; writes synthetic outputs; answers ffprobe from a table."""

    def __init__(self, ref_frames=2134, stage_frames=1152, audio=38.4):
        self.calls: list[list[str]] = []
        self.ref_frames, self.stage_frames, self.audio = ref_frames, stage_frames, audio

    def __call__(self, argv, **kw):
        argv = [str(a) for a in argv]
        self.calls.append(argv)
        tool = Path(argv[0]).name
        if tool == "ffprobe":
            name = Path(argv[-1]).name
            frames = self.stage_frames if name.startswith("stage") else self.ref_frames
            doc = {
                "streams": [
                    {
                        "codec_type": "video",
                        "width": 1920,
                        "height": 1080,
                        "r_frame_rate": "30/1",
                        "nb_read_packets": str(frames),
                    },
                    {"codec_type": "audio", "codec_name": "aac", "duration": str(self.audio)},
                ]
            }
            return subprocess.CompletedProcess(argv, 0, json.dumps(doc), "")
        out = Path(argv[-1])
        if out.suffix == ".png":
            m = re.search(r"eq\(n\\,(\d+)\)", " ".join(argv))
            idx = int(m.group(1)) if m else 0
            shade = (idx * 7) % 256
            Image.new("RGB", (1920, 1080), (shade, 40, 90)).save(out)
        else:
            out.write_bytes(b"MP4:" + " ".join(argv).encode())
        return subprocess.CompletedProcess(argv, 0, "", "")


@pytest.fixture
def inputs(tmp_path):
    for name in ("ref_scene02.mp4", "stage_excerpt.mp4", "scene_01.mp4"):
        (tmp_path / name).write_bytes(b"x")
    wide = tmp_path / "wide.png"
    Image.new("RGB", (1920, 1080), (30, 90, 40)).save(wide)
    metrics = tmp_path / "render_metrics.json"
    metrics.write_text(json.dumps(METRICS_IN), encoding="utf-8")
    return tmp_path, wide, metrics


def _run(tmp_path, wide, metrics, runner=None, out=None):
    runner = runner or FakeRunner()
    out = out or tmp_path / "gq"
    rc = ab_sheet.main(
        [
            "--ref", str(tmp_path / "ref_scene02.mp4"),
            "--ref-window", "407,1559",
            "--stage", str(tmp_path / "stage_excerpt.mp4"),
            "--cues", str(CUES),
            "--perf", str(PERF),
            "--wide-frame", str(wide),
            "--metrics", str(metrics),
            "--out", str(out),
        ],
        runner=runner,
    )
    return rc, runner, out


def test_frame_indices():
    assert ab_sheet.ref_index(0.65, 407) == 407 + round(0.65 * 30)
    assert ab_sheet.stage_index(37.2) == round(37.2 * 30)
    assert ab_sheet.WIDE_REF_INDEX == 660
    assert len(ab_sheet.TIMES) == 9


def test_cam_for_time_uses_shot_starts():
    shots = METRICS_IN["shots"]
    assert ab_sheet.cam_for_time(0.65, shots) == "cog_close"
    assert ab_sheet.cam_for_time(3.5, shots) == "cog_feed"
    assert ab_sheet.cam_for_time(24.1, shots) == "cog_gap"
    assert ab_sheet.cam_for_time(28.0, shots) == "cog_feed"


def test_extract_frame_uses_select_eq(tmp_path):
    runner = FakeRunner()
    dest = tmp_path / "f.png"
    ab_sheet.extract_frame(runner, tmp_path / "a.mp4", 417, dest)
    argv = runner.calls[0]
    assert argv[0] == "ffmpeg"
    assert "select='eq(n\\,417)'" in argv
    assert dest.exists()


def test_all_six_files_written_with_layout(inputs):
    tmp_path, wide, metrics = inputs
    rc, _, out = _run(tmp_path, wide, metrics)
    assert rc == 0
    names = sorted(p.name for p in out.iterdir())
    assert names == sorted(
        ["ab_sheet.png", "ab_phone.png", "ab_stage.mp4", "ab_side_by_side.mp4",
         "ab_metrics.json", "GQ.md"]
    )
    assert Image.open(out / "ab_sheet.png").size == (1920, 5400)
    assert Image.open(out / "ab_phone.png").size == (720, 2030)


def test_metrics_required_keys_and_row_ten_unscored(inputs):
    tmp_path, wide, metrics = inputs
    _, _, out = _run(tmp_path, wide, metrics)
    m = json.loads((out / "ab_metrics.json").read_text())
    for key in (
        "ref_window", "frames_ref", "frames_stage", "sync_max_offset_frames",
        "per_row_ssim", "mean_ssim", "blender_wall_s", "blender_sec_per_frame",
        "pil_sec_per_frame", "pil_equiv_1152_s", "wall_ratio",
    ):
        assert key in m, key
    assert m["ref_window"] == [407, 1559]
    assert m["frames_ref"] == 1152 and m["frames_stage"] == 1152
    assert m["sync_max_offset_frames"] == 0
    assert len(m["per_row_ssim"]) == 9
    assert [r["row"] for r in m["per_row_ssim"]] == list(range(1, 10))
    assert all({"row", "t_s", "cam", "ssim", "luma_ratio"} <= set(r) for r in m["per_row_ssim"])
    mean = sum(r["ssim"] for r in m["per_row_ssim"]) / 9
    assert m["mean_ssim"] == pytest.approx(mean)
    assert m["blender_wall_s"] == METRICS_IN["blender_wall_s"]


def test_side_by_side_is_hstack_of_ref_window_with_stage_audio(inputs):
    tmp_path, wide, metrics = inputs
    _, runner, _ = _run(tmp_path, wide, metrics)
    sbs = next(c for c in runner.calls if "-filter_complex" in c)
    joined = " ".join(sbs)
    assert "trim=start_frame=407:end_frame=1559" in joined
    assert "hstack=inputs=2" in joined
    assert "-map 1:a" in joined
    assert sbs[-1].endswith("ab_side_by_side.mp4")


def test_extracts_expected_frames(inputs):
    tmp_path, wide, metrics = inputs
    _, runner, _ = _run(tmp_path, wide, metrics)
    text = "\n".join(" ".join(c) for c in runner.calls)
    for t in ab_sheet.TIMES:
        assert f"eq(n\\,{407 + round(t * 30)})" in text
        assert f"eq(n\\,{round(t * 30)})" in text
    assert "eq(n\\,660)" in text


def test_sync_failure_exits_1(inputs, tmp_path_factory, monkeypatch):
    tmp_path, wide, metrics = inputs
    monkeypatch.setattr(
        ab_sheet.qa_sync, "analyze",
        lambda *a, **k: {"passed": True, "reasons": [], "max_offset_frames": 2},
    )
    rc, _, _ = _run(tmp_path, wide, metrics)
    assert rc == 1
    monkeypatch.setattr(
        ab_sheet.qa_sync, "analyze",
        lambda *a, **k: {"passed": False, "reasons": ["x"], "max_offset_frames": 0},
    )
    rc, _, _ = _run(tmp_path, wide, metrics, out=tmp_path / "gq2")
    assert rc == 1


def test_wrong_stage_frame_count_exits_1(inputs):
    tmp_path, wide, metrics = inputs
    rc, _, _ = _run(tmp_path, wide, metrics, runner=FakeRunner(stage_frames=1151))
    assert rc == 1


def test_short_reference_exits_1(inputs):
    tmp_path, wide, metrics = inputs
    rc, _, _ = _run(tmp_path, wide, metrics, runner=FakeRunner(ref_frames=1500))
    assert rc == 1


def test_audio_duration_out_of_tolerance_exits_1(inputs):
    tmp_path, wide, metrics = inputs
    rc, _, _ = _run(tmp_path, wide, metrics, runner=FakeRunner(audio=38.5))
    assert rc == 1


def test_gq_md_renders_template(inputs):
    tmp_path, wide, metrics = inputs
    _, _, out = _run(tmp_path, wide, metrics)
    md = (out / "GQ.md").read_text()
    assert "[407, 1559)" in md
    assert "SIGN | REWORK" in md
    assert "| row | t_s | cam | SSIM | luma ratio |" in md
    assert "UNSCORED" in md
    assert "wall_ratio" in md
    assert "frames_ref" in md and "1152" in md
    assert md.count("| 1 |") >= 1


def test_phone_and_sheet_rows_do_not_alias(inputs):
    tmp_path, wide, metrics = inputs
    _, _, out = _run(tmp_path, wide, metrics)
    sheet = Image.open(out / "ab_sheet.png").convert("RGB")
    # Row 10 stage side shows the wide frame colour below its caption strip.
    px = sheet.getpixel((960 + 480, 9 * 540 + 300))
    assert px == (30, 90, 40)

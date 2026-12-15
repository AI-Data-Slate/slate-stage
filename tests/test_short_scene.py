"""short_scene: glass argv (mocked subprocess), beat-kind mapping, turns -> setup_id, safe boxes."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import yaml

from slate_stage.qa.gates import SHORTS_SAFE_MARGINS, Box, check_overlap, check_safe_zone
from slate_stage.schema import Scene
from slate_stage.tools import short_scene as ss

SPEC = {
    "beats": [
        {"id": "hook", "kind": "hook_slam", "turns": [0], "kicker": "K", "title": "T"},
        {"id": "mid", "kind": "scorecard", "turns": [1, 2], "title": "ALL PASSED"},
        {"id": "signoff", "kind": "signoff_seal", "turns": [3], "line1": "A", "line2": "B"},
    ]
}
TL = {
    "turns": [
        {"t0": 0.0, "t1": 2.0, "actor": "nine"},
        {"t0": 2.0, "t1": 4.0, "actor": "ferrum"},
        {"t0": 4.0, "t1": 5.5, "actor": "nine"},
        {"t0": 5.5, "t1": 7.0, "actor": "ferrum"},
    ]
}


def run(tmp_path, spec=SPEC, tl=TL, runner=None, extra=()):
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    (tmp_path / "tl.json").write_text(json.dumps(tl))
    calls = []

    def fake(argv):
        calls.append(argv)
        return SimpleNamespace(returncode=0)

    rc = ss.main(
        ["--spec", str(tmp_path / "spec.json"), "--timeline", str(tmp_path / "tl.json"),
         "--out", str(tmp_path / "o"), "--repo", str(tmp_path), "--pilot", "/pilot", *extra],
        runner=runner or fake,
    )  # fmt: skip
    return rc, calls


def test_glass_export_argv_per_beat(tmp_path):
    rc, calls = run(tmp_path)
    assert rc == 0 and len(calls) == 3
    a = calls[0]
    assert a[0] == "/pilot/.venv/bin/python" and a[1] == str(tmp_path / "tools/glass_export.py")
    assert a[a.index("--source") + 1] == "/pilot"
    assert a[a.index("--name") + 1] == "hook"
    assert a[a.index("--width") + 1] == "852" and a[a.index("--height") + 1] == "712"
    assert a[a.index("--spec-file") + 1].endswith("hook.glass_spec.json")
    assert a[a.index("--out-dir") + 1] == str(tmp_path / "o/glass")


def test_signoff_seal_carries_emblem_and_every_kind_maps():
    assert ss.glass_spec(SPEC["beats"][2])["emblem"] is True
    assert "emblem" not in ss.glass_spec(SPEC["beats"][0])
    for kind in ss.KINDS:
        assert ss.glass_spec({"id": "x", "kind": kind})["title"] == ["X"]
    with pytest.raises(ss.ShortError):
        ss.glass_spec({"id": "x", "kind": "mystery"})


def test_turns_become_scene_beats_with_their_setup(tmp_path):
    assert run(tmp_path)[0] == 0
    scene = yaml.safe_load((tmp_path / "o/scene.yaml").read_text())
    Scene.model_validate(scene)
    assert scene["meta"]["aspect"] == "9:16" and scene["meta"]["resolution"] == [1080, 1920]
    assert scene["fx"] == []
    got = [(b["id"], b["setup_id"], b["actor_id"], b["t_start"]) for b in scene["beats"]]
    assert got == [
        ("hook_t0", "short_hook", "nine", 0.0), ("mid_t1", "short_mid", "ferrum", 2.0),
        ("mid_t2", "short_mid", "nine", 4.0), ("signoff_t3", "short_signoff", "ferrum", 5.5),
    ]  # fmt: skip
    for s in scene["setups"]:
        assert s["set_ref"] == "reliquary_portrait_v1" and set(s["cast_marks"]) == {
            "nine",
            "ferrum",
        }
        assert s["glass_ref"].endswith(".png")
    assert {c["id"] for c in scene["cast"]} == {"nine", "ferrum"}


def test_outputs_and_safe_boxes_pass_the_9x16_gates(tmp_path):
    assert run(tmp_path)[0] == 0
    assert (tmp_path / "o/performance.json").is_file()
    sb = json.loads((tmp_path / "o/safe_boxes.json").read_text())
    assert set(sb) == {"glass", "actor_boxes"}
    boxes = [
        Box(d["x0"], d["y0"], d["x1"], d["y1"], d["label"]) for d in sb["glass"] + sb["actor_boxes"]
    ]
    assert check_safe_zone(boxes, 1080, 1920, margins=SHORTS_SAFE_MARGINS).passed
    assert check_overlap(boxes, []).passed  # glass and cast never overlap


def test_bad_input_exits_2(tmp_path):
    bad_tl = {"turns": TL["turns"][:2]}
    assert run(tmp_path, tl=bad_tl)[0] == 2  # turn 2 missing
    assert run(tmp_path, spec={"beats": []})[0] == 2
    assert run(tmp_path, spec={"beats": [{"id": "a", "kind": "nope", "turns": [0]}]})[0] == 2
    assert (
        run(
            tmp_path,
            tl={"turns": [{"t0": 3, "t1": 1, "actor": "nine"}]},
            spec={"beats": [SPEC["beats"][0]]},
        )[0]
        == 2
    )
    assert (
        run(
            tmp_path,
            tl={"turns": [{"t0": 0, "t1": 1, "actor": "zed"}]},
            spec={"beats": [SPEC["beats"][0]]},
        )[0]
        == 2
    )


def test_glass_export_failure_is_exit_2(tmp_path):
    rc, _ = run(tmp_path, runner=lambda argv: SimpleNamespace(returncode=5))
    assert rc == 2 and not (tmp_path / "o/scene.yaml").exists()


def test_dry_run_runs_nothing_and_writes_nothing(tmp_path, capsys):
    rc, calls = run(tmp_path, extra=["--dry-run"])
    assert rc == 0 and calls == [] and not (tmp_path / "o").exists()
    assert "aspect: '9:16'" in capsys.readouterr().out

"""Tests for scene schema validation."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from slate_stage.schema import Aspect, Scene


def test_sample_scene_parses(sample_yaml):
    scene = Scene.model_validate(sample_yaml)
    assert scene.meta.fps == 24
    assert scene.meta.aspect == Aspect.LANDSCAPE_16_9
    assert len(scene.cast) == 2
    assert len(scene.beats) == 3


def test_invalid_aspect(sample_yaml):
    sample_yaml["meta"]["aspect"] = "4:3"
    with pytest.raises(ValidationError, match="aspect"):
        Scene.model_validate(sample_yaml)


def test_mirrored_asymmetric_rig_fails(sample_yaml):
    sample_yaml["cast"][0]["mirror"] = True
    with pytest.raises(ValidationError, match="Cannot mirror"):
        Scene.model_validate(sample_yaml)


def test_mirrored_symmetric_rig_ok(sample_yaml):
    sample_yaml["cast"][0]["rig_ref"] = "symmetric_placeholder"
    sample_yaml["cast"][0]["mirror"] = True
    scene = Scene.model_validate(sample_yaml)
    assert scene.cast[0].mirror is True


def test_beat_with_no_duration_fails(sample_yaml):
    sample_yaml["beats"][0]["t_end"] = sample_yaml["beats"][0]["t_start"]
    with pytest.raises(ValidationError, match="t_end must be"):
        Scene.model_validate(sample_yaml)


def test_duplicate_cast_ids_fail(sample_yaml):
    sample_yaml["cast"][1]["id"] = sample_yaml["cast"][0]["id"]
    with pytest.raises(ValidationError, match="unique ids"):
        Scene.model_validate(sample_yaml)


# --- cast_marks / glass_ref / Beat.setup_id (SS-SLICE.1a) ---------------------------------


def test_new_fields_default_to_empty_and_none(sample_yaml):
    scene = Scene.model_validate(sample_yaml)
    assert all(s.cast_marks == {} and s.glass_ref is None for s in scene.setups)
    assert all(b.setup_id is None for b in scene.beats)


def test_cast_marks_glass_ref_and_beat_setup_id_parse(sample_yaml):
    sample_yaml["setups"][0]["cast_marks"] = {
        "nine": {"position": [-1.0, 0.08, 0.2], "scale": 0.8, "rig_variant": "r045"},
        "ferrum": {"position": [1.0, 0.0, 0.0]},
    }
    sample_yaml["setups"][0]["glass_ref"] = "cache/slice_glass/shot2_amber.png"
    sample_yaml["beats"][0]["setup_id"] = "right_station"
    scene = Scene.model_validate(sample_yaml)
    marks = scene.setups[0].cast_marks
    assert marks["nine"].position == (-1.0, 0.08, 0.2)
    assert marks["nine"].scale == pytest.approx(0.8)
    assert marks["nine"].rig_variant == "r045"
    assert marks["ferrum"].scale == pytest.approx(1.0) and marks["ferrum"].rig_variant is None
    assert scene.setups[0].glass_ref == "cache/slice_glass/shot2_amber.png"
    assert scene.beats[0].setup_id == "right_station"


@pytest.mark.parametrize("scale", [0, -1.0])
def test_cast_mark_scale_must_be_positive(sample_yaml, scale):
    sample_yaml["setups"][0]["cast_marks"] = {"nine": {"position": [0, 0, 0], "scale": scale}}
    with pytest.raises(ValidationError, match="scale"):
        Scene.model_validate(sample_yaml)


def test_json_schema_file_documents_the_new_fields():
    import json
    from pathlib import Path

    schema = json.loads(
        (Path(__file__).resolve().parents[1] / "schema" / "scene.schema.json").read_text("utf-8")
    )
    setup = schema["properties"]["setups"]["items"]["properties"]
    assert "glass_ref" in setup
    marks = setup["cast_marks"]
    assert marks["type"] == "object"
    placement = marks["additionalProperties"]
    assert placement["required"] == ["position"]
    assert set(placement["properties"]) == {"position", "scale", "rig_variant"}
    assert placement["properties"]["scale"]["exclusiveMinimum"] == 0
    assert "setup_id" in schema["properties"]["beats"]["items"]["properties"]


def _framed(sample_yaml, framed: bool):
    fps = sample_yaml["meta"]["fps"]
    for b in sample_yaml["beats"]:
        if framed:
            b["frame_start"] = round(b["t_start"] * fps)
            b["frame_end"] = round(b["t_end"] * fps)
    return sample_yaml


def test_extra_keys_rejected_on_every_model(sample_yaml):
    import pytest
    from pydantic import ValidationError

    from slate_stage.schema import Scene

    d = copy_deepcopy(sample_yaml)
    d["setups"][0]["cast_marks"] = {"nine": {"position": [0.0, 0.0, 0.0]}}
    d["beats"][0]["transition"] = {"cut_type": "hold"}
    paths = [
        [],
        ["meta"],
        ["cast", 0],
        ["setups", 0],
        ["setups", 0, "cast_marks", "nine"],
        ["beats", 0],
        ["beats", 0, "actions"],
        ["beats", 0, "transition"],
        ["camera_moves", 0],
        ["fx", 0],
        ["audio"],
    ]
    assert len(paths) == 11
    for path in paths:
        dd = copy_deepcopy(d)
        node = dd
        for k in path:
            node = node[k]
        node["bogus_key"] = 1
        with pytest.raises(ValidationError):
            Scene.model_validate(dd)


def test_all_committed_scenes_load_under_extra_forbid():
    from pathlib import Path

    from slate_stage.validate import load_scene

    paths = sorted((Path(__file__).resolve().parents[1] / "scenes").glob("*.yaml"))
    assert len(paths) == 11
    for path in paths:
        scene, errors = load_scene(path)
        assert not errors and scene is not None, (path.name, errors)


def test_uniform_modes_pass_validate_semantics(sample_yaml, sample_scene_path):
    from slate_stage.schema import Scene
    from slate_stage.validate import validate_semantics

    for framed in (False, True):
        scene = Scene.model_validate(_framed(copy_deepcopy(sample_yaml), framed))
        assert validate_semantics(scene, sample_scene_path) == []


def copy_deepcopy(x):
    import copy

    return copy.deepcopy(x)


def test_beat_frame_span_must_be_at_least_two(sample_yaml):
    import pytest
    from pydantic import ValidationError

    from slate_stage.schema import Beat

    b = dict(sample_yaml["beats"][0], frame_start=10, frame_end=11)
    with pytest.raises(ValidationError):
        Beat.model_validate(b)


def test_scene_accepts_uniformly_framed_beats(sample_yaml):
    from slate_stage.schema import Scene

    Scene.model_validate(_framed(copy_deepcopy(sample_yaml), True))


def test_scene_rejects_mixed_framed_and_unframed_beats(sample_yaml):
    import pytest
    from pydantic import ValidationError

    from slate_stage.schema import Scene

    d = _framed(copy_deepcopy(sample_yaml), True)
    del d["beats"][0]["frame_start"], d["beats"][0]["frame_end"]
    with pytest.raises(ValidationError):
        Scene.model_validate(d)


def test_scene_rejects_frames_disagreeing_with_time(sample_yaml):
    import pytest
    from pydantic import ValidationError

    from slate_stage.schema import Scene

    d = _framed(copy_deepcopy(sample_yaml), True)
    d["beats"][0]["frame_end"] += 1
    with pytest.raises(ValidationError):
        Scene.model_validate(d)


def test_setup_rejects_malformed_glass_sha256(sample_yaml):
    sample_yaml["setups"][0]["glass_sha256"] = "notahash"
    with pytest.raises(ValidationError):
        Scene.model_validate(sample_yaml)
    sample_yaml["setups"][0]["glass_sha256"] = "a" * 64
    Scene.model_validate(sample_yaml)

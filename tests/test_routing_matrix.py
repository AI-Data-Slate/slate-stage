"""routing-matrix/v1: closed vocabulary, fail-closed routing, exit 2 on violations."""

from __future__ import annotations

import json

import pytest

from slate_stage import routing
from slate_stage.routing import RoutingError, route_shot


def test_matrix_file_is_versioned_and_covers_every_setup():
    m = routing.load_matrix()
    assert m["schema_version"] == "slate-stage/routing-matrix/v1"
    assert set(m["setups"]) == {
        "cog_writ", "cog_intercept", "cog_sermon", "cog_skull_cam", "exhibit", "section",
        "outro", "intro", "intrusion", "cog_intrusion", "cog_primus", "cog_understudy", "cog_drz",
        "cog_inquisitor",
    }  # fmt: skip


@pytest.mark.parametrize(
    "setup,camera",
    [
        ("cog_writ", "cog_wide"),
        ("cog_intercept", "cog_feed"),
        ("cog_sermon", "cog_close"),
        ("cog_skull_cam", "cog_gap"),
    ],
)
def test_host_setups_route_to_candidate_stage(setup, camera):
    d = route_shot(setup, "none", {"hold_after_s": 0.5, "hard_cut_out": True, "until": 3})
    assert (d.route, d.camera, d.renderer) == ("candidate_stage", camera, None)


@pytest.mark.parametrize("setup", ["cog_writ", "cog_intercept", "cog_sermon", "cog_skull_cam"])
def test_curse_routes_host_to_episode_renderer(setup):
    d = route_shot(setup, "none", {"curse": True})
    assert (d.route, d.renderer) == ("retained_compositor", "scripts/episode.py")


@pytest.mark.parametrize(
    "setup,renderer",
    [
        ("exhibit", "scripts/episode.py"),
        ("section", "scripts/bookends.py"),
        ("outro", "scripts/bookends.py"),
        ("intrusion", "scripts/episode.py"),
        ("cog_intrusion", "scripts/episode.py"),
        ("cog_primus", "scripts/primus_stage.py"),
        ("cog_understudy", "scripts/understudy_stage.py"),
        ("cog_drz", "scripts/drz_stage.py"),
    ],
)
def test_retained_renderers(setup, renderer):
    display = "clip" if setup == "exhibit" else None
    d = route_shot(setup, display, {})
    assert (d.route, d.renderer) == ("retained_compositor", renderer)


def test_glass_display_derivation():
    g = {"title": "t", "lines": ["a"]}
    assert route_shot("cog_writ", None, {"over": {"glass": g}}).display == "copy"
    assert (
        route_shot("cog_writ", None, {"over": {"glass": {**g, "ask": "?"}}}).display == "copy+ask"
    )
    assert route_shot("cog_writ", None, {}).display == "none"
    r = {"receipt": {"tag": "x", "quote": "q", "hot": [0, 99], "metrics": [["a", "1", "ok"]]}}
    assert route_shot("cog_intercept", "receipt", {"over": {"glass": r}}).display == "receipt"
    assert route_shot("cog_understudy", None, {"over": {"glass": {"feed": 1}}}).display == "feed"


def test_display_must_match_glass_content():
    with pytest.raises(RoutingError):
        route_shot("cog_writ", "copy", {})
    with pytest.raises(RoutingError):
        route_shot("cog_writ", "receipt", {"over": {"glass": {"title": "t"}}})


@pytest.mark.parametrize("tone", ["amber", "green", "red", "bone"])
def test_status_tone_enum_accepts(tone):
    route_shot("cog_writ", "copy", {"over": {"glass": {"title": "t", "status_tone": tone}}})


@pytest.mark.parametrize(
    "setup,display,controls",
    [
        ("nope", None, {}),
        ("cog_writ", "none", {"surprise": 1}),
        ("cog_writ", "none", {"over": {"surprise": 1}}),
        ("cog_writ", "copy", {"over": {"glass": {"title": "t", "status_tone": "pink"}}}),
        ("cog_writ", "copy", {"over": {"glass": {"title": "t", "image": "x.png"}}}),
        ("cog_writ", "none", {"hold_after_s": -1}),
        ("cog_writ", "none", {"hold_after_s": True}),
        ("cog_writ", "none", {"hard_cut_out": "yes"}),
        ("cog_sermon", "copy", {"over": {"glass": {"title": "t"}}}),
        ("cog_skull_cam", "none", {"over": {"glass": {}}}),
        ("cog_writ", "clip", {}),
        ("section", "none", {"hold_after_s": 1}),
        ("cog_intercept", "receipt", {"over": {"glass": {"receipt": {"bogus": 1}}}}),
        ("cog_intercept", "receipt", {"over": {"glass": {"receipt": {"hot": [True]}}}}),
        ("cog_intercept", "receipt", {"over": {"glass": {"receipt": {"hot": ["0"]}}}}),
        ("cog_intercept", "receipt", {"over": {"glass": {"receipt": {"metrics": [["a", "1"]]}}}}),
        (
            "cog_intercept",
            "receipt",
            {"over": {"glass": {"receipt": {"metrics": [["a", "1", "meh"]]}}}},
        ),
        ("intrusion", "none", {"over": {"scum_variant": "mouse"}}),
        ("intrusion", "none", {"over": {"scum_hype": 1.5}}),
        ("cog_primus", "none", {"over": {"mood": "angry"}}),
        ("cog_primus", "none", {"over": {"glass": {}}}),
        ("cog_understudy", "none", {"over": {"mask_state": "nope"}}),
        ("cog_understudy", "none", {"over": {"mask_charges": -1}}),
        ("cog_understudy", "none", {"over": {"mask_charges": True}}),
        ("cog_drz", "none", {"over": {"d20_mood": "furious"}}),
        ("cog_drz", "none", {"over": {"drz_pose": "dance"}}),
    ],
)
def test_unknown_values_fail_closed(setup, display, controls):
    with pytest.raises(RoutingError):
        route_shot(setup, display, controls)


def test_specialist_vocab_accepts_documented_values():
    route_shot(
        "intrusion",
        None,
        {"over": {"scum_variant": "point", "scum_hype": 0.5, "credit": "c", "caption": "x"}},
    )
    route_shot("cog_primus", None, {"over": {"mood": "idle", "panel": "p", "wake": True}})
    route_shot(
        "cog_understudy",
        None,
        {"over": {"mask_state": "cardboard_email", "mask_charges": 2, "mask_shatter_at": 1.5}},
    )
    route_shot("cog_drz", None, {"over": {"d20_mood": "calm_idle", "drz_pose": "tinker"}})


def test_cli_exit_codes(tmp_path, capsys):
    good = tmp_path / "good.json"
    good.write_text(json.dumps([{"setup": "cog_writ", "controls": {}}]))
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps([{"setup": "cog_writ", "controls": {"bogus": 1}}]))
    assert routing.main(["--shots", str(good)]) == 0
    assert json.loads(capsys.readouterr().out)[0]["route"] == "candidate_stage"
    assert routing.main(["--shots", str(bad)]) == 2
    assert routing.main(["--shots", str(tmp_path / "missing.json")]) == 2


@pytest.mark.parametrize(
    "body",
    [
        [{"setup": "cog_writ", "controls": ["x"]}],
        [{"setup": "cog_writ", "controls": "x"}],
        [{"setup": "cog_writ", "controls": {"over": "x"}}],
        [{"setup": ["cog_writ"]}],
        ["cog_writ"],
        {"setup": "cog_writ"},
        [{"setup": "cog_writ", "controls": {"hold_after_s": float("nan")}}],
    ],
)
def test_cli_malformed_shapes_exit_2(tmp_path, body):
    f = tmp_path / "shots.json"
    f.write_text(json.dumps(body))
    assert routing.main(["--shots", str(f)]) == 2

import pytest

from slate_stage.routing import RoutingError, route_shot


def test_amber_receipt_metric():
    glass = {"receipt": {"metrics": [["load", "80%", "amber"]]}}
    assert route_shot("cog_intercept", None, {"over": {"glass": glass}}).display == "receipt"


@pytest.mark.parametrize("display", ["none", "copy", "receipt", "copy+ask", "feed"])
def test_inquisitor_routes_to_retained_compositor(display):
    decision = route_shot("cog_inquisitor", display)
    assert decision.kind == "specialist"
    assert decision.camera is None
    assert decision.route == "retained_compositor"
    assert decision.renderer == "scripts/episode.py"


def test_inquisitor_allows_glass_but_not_caption():
    controls = {"over": {"glass": {"feed": 1}}}
    assert route_shot("cog_inquisitor", None, controls).display == "feed"
    with pytest.raises(RoutingError, match="caption"):
        route_shot("cog_inquisitor", None, {"over": {"caption": "text"}})


@pytest.mark.parametrize("text", ["single", ["single"], ["first", "second"]])
def test_receipt_quote_and_intrusion_caption_accept_text_lines(text):
    glass = {"receipt": {"quote": text}}
    assert route_shot("cog_intercept", None, {"over": {"glass": glass}}).display == "receipt"
    assert route_shot("cog_intrusion", None, {"over": {"caption": text}}).display == "none"


@pytest.mark.parametrize("text", [[], ["first", 1], [False], True, 1, None, ("line",)])
def test_invalid_text_lines_fail_closed(text):
    with pytest.raises(RoutingError, match="quote"):
        route_shot("cog_intercept", None, {"over": {"glass": {"receipt": {"quote": text}}}})
    with pytest.raises(RoutingError, match="caption"):
        route_shot("cog_intrusion", None, {"over": {"caption": text}})

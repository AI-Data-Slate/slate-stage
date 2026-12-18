"""RED: opt-in EP09 show calibration of Ferrum's speech grille (Trial B experiment).

Default semantics (0..1 fill, gain 8, EMISSION_COLOR) must not change. The
``ep09_show`` calibration uses a darker linear emission colour and a registered
band fill of ``min(1, 1.95 * value)`` without altering performance values.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

WORKTREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKTREE / "blender"))
sys.path.insert(0, str(WORKTREE / "tests"))

from test_ferrum_grille_glow import _overlay  # noqa: E402
from test_ferrum_review_fixes import FakeOverlay, FakeRoot  # noqa: E402

VARIANTS = ["staff", "nostaff"]


class Band(FakeOverlay):
    def __init__(self, name, band):
        super().__init__(name, "grille")
        self.band = band

    def get(self, key, default=None):
        if key == "ferrum_grille_band":
            return self.band
        return super().get(key, default)


def _band_root(monkeypatch, ferrum, variant="staff"):
    bands = {f"g{k}": Band(f"g{k}", k) for k in range(ferrum.GRILLE_BANDS)}
    root = FakeRoot({})
    root["ferrum_variant"] = variant
    root["ferrum_overlay_names"] = list(bands)
    monkeypatch.setattr(ferrum, "_bpy_objects", lambda: bands)
    return root, bands


def _shown(bands):
    return [k for k, b in enumerate(bands.values()) if b.scale == (1.0, 1.0, 1.0)]


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("SLATE_FERRUM_GRILLE_CALIBRATION", raising=False)


def test_env_opt_in_and_precedence(monkeypatch):
    from rigs import ferrum

    cal = ferrum.GRILLE_CALIBRATIONS["ep09_show"]
    monkeypatch.setenv("SLATE_FERRUM_GRILLE_CALIBRATION", "ep09_show")
    assert ferrum.resolve_grille_calibration(None, {}) is cal
    assert ferrum.resolve_grille_calibration("", {}) is None  # explicit opt-out wins


def test_opt_out_restores_default_emission_colour(monkeypatch):
    from rigs import ferrum

    ov, sock = _overlay("grille", "grille")
    colour = type(sock)()
    ov.data.materials[0].principled.inputs["Emission Color"] = colour
    root = FakeRoot({})
    root["ferrum_overlay_names"] = ["grille"]
    monkeypatch.setattr(ferrum, "_bpy_objects", lambda: {"grille": ov})
    cal = ferrum.GRILLE_CALIBRATIONS["ep09_show"]
    ferrum._key_emission(root, "grille", [(1, 0.46)], calibration=cal)
    assert colour.default_value == cal["emission_color"]
    ferrum._key_emission(root, "grille", [(1, 0.46)], calibration=None)
    assert colour.default_value == ferrum.EMISSION_COLOR
    assert dict(sock.keyed)[1] == pytest.approx(0.46 * ferrum.GRILLE_EMISSION_GAIN)


def test_calibration_is_opt_in_registry_entry():
    from rigs import ferrum

    cal = ferrum.GRILLE_CALIBRATIONS["ep09_show"]
    assert cal["emission_color"] == (0.335, 0.093, 0.009, 1.0)
    assert cal["fill_gain"] == 1.95
    assert cal["emission_gain"] == 8.0
    assert ferrum.resolve_grille_calibration(None, {}) is None
    assert ferrum.resolve_grille_calibration("ep09_show", {}) is cal
    with pytest.raises(ValueError):
        ferrum.resolve_grille_calibration("nope", {})


def test_root_property_opts_in_and_kwarg_wins():
    from rigs import ferrum

    assert ferrum.resolve_grille_calibration(None, {"ferrum_grille_calibration": "ep09_show"})
    assert ferrum.resolve_grille_calibration("", {"ferrum_grille_calibration": "ep09_show"}) is None


def test_independent_wells_override_legacy_fill_per_band(monkeypatch):
    from rigs import ferrum

    root, bands = _band_root(monkeypatch, ferrum)
    sockets = []
    for band in bands.values():
        overlay, socket = _overlay(band.name, "grille")
        band.data = overlay.data
        sockets.append(socket)
    drive = [0, 0.6, 1, 0.1]
    plan = {f"grille_b{i}": [(12, value)] for i, value in enumerate(drive)}
    assert plan.keys() <= set(ferrum.CHANNELS)
    ferrum.bake(root, {"grille": [(12, 1)], **plan}, 12)
    assert _shown(bands) == [1, 2, 3]
    assert [s.keyed for s in sockets] == [[(1, v * ferrum.GRILLE_EMISSION_GAIN)] for v in drive]
    ferrum.bake(root, {"grille": [(12, 0.46)]}, 12)
    assert _shown(bands) == [0, 1]
    assert all(s.keyed[-1] == (1, 0.46 * ferrum.GRILLE_EMISSION_GAIN) for s in sockets)


def test_wells_have_separate_depth_and_only_camera_visibility():
    from types import SimpleNamespace

    from rigs import ferrum

    wells = [SimpleNamespace(location=SimpleNamespace(y=0)) for _ in range(4)]
    for i, well in enumerate(wells):
        ferrum._configure_well(well, i)
        assert well.visible_camera
        assert not any(
            (
                well.visible_diffuse,
                well.visible_glossy,
                well.visible_transmission,
                well.visible_volume_scatter,
                well.visible_shadow,
            )
        )
    assert [well.location.y for well in wells] == pytest.approx(
        [ferrum._CARD_DEPTH_Y["grille"] - 0.0004 * i for i in range(4)]
    )


def test_band_fill_default_unchanged():
    from rigs import ferrum

    assert ferrum._band_scale(1, 0.46) == 1.0
    assert ferrum._band_scale(2, 0.46) == 1e-4
    assert ferrum._calibrated_fill(0.46, None) == 0.46


def test_band_fill_calibrated_quiet_partial_peak_unkeyed():
    from rigs import ferrum

    cal = ferrum.GRILLE_CALIBRATIONS["ep09_show"]
    assert ferrum._calibrated_fill(0.0, cal) == 0.0  # quiet: no leak
    assert ferrum._calibrated_fill(0.054, cal) == pytest.approx(0.054, rel=0.01)  # weak: default
    partial = ferrum._calibrated_fill(0.1, cal)
    assert 0.1 < partial < 0.195  # eased gain, not full
    assert ferrum._calibrated_fill(0.2, cal) == pytest.approx(0.39)  # ramp end: full gain
    assert ferrum._calibrated_fill(0.46, cal) == pytest.approx(0.897)  # peak
    assert ferrum._calibrated_fill(0.9, cal) == 1.0  # clamped
    series = [ferrum._calibrated_fill(v / 100.0, cal) for v in range(0, 60)]
    assert series == sorted(series)  # monotone: no flicker from the ramp


@pytest.mark.parametrize("variant", VARIANTS)
def test_calibrated_bake_fills_more_bands_default_unchanged(monkeypatch, variant):
    from rigs import ferrum

    root, bands = _band_root(monkeypatch, ferrum, variant)
    ferrum._key_overlay_scale(root, "grille", [(1, 0.46)])
    assert _shown(bands) == [0, 1]  # default semantics
    ferrum._key_overlay_scale(
        root, "grille", [(2, 0.46)], calibration=ferrum.GRILLE_CALIBRATIONS["ep09_show"]
    )
    assert _shown(bands) == [0, 1, 2, 3]
    ferrum._key_overlay_scale(
        root, "grille", [(3, 0.0)], calibration=ferrum.GRILLE_CALIBRATIONS["ep09_show"]
    )
    assert _shown(bands) == []  # quiet stays dark


def test_calibrated_emission_color_only_when_opted_in(monkeypatch):
    from rigs import ferrum

    ov, sock = _overlay("grille", "grille")
    colour = type(sock)()
    ov.data.materials[0].principled.inputs["Emission Color"] = colour
    root = FakeRoot({})
    root["ferrum_overlay_names"] = ["grille"]
    monkeypatch.setattr(ferrum, "_bpy_objects", lambda: {"grille": ov})
    ferrum._key_emission(root, "grille", [(1, 0.46)])
    assert colour.default_value == ferrum.EMISSION_COLOR  # default colour, no tint
    ferrum._key_emission(
        root, "grille", [(1, 0.0), (2, 0.46)], calibration=ferrum.GRILLE_CALIBRATIONS["ep09_show"]
    )
    assert colour.default_value == (0.335, 0.093, 0.009, 1.0)
    assert dict(sock.keyed)[1] == 0.0
    assert dict(sock.keyed)[2] == pytest.approx(0.46 * 8.0)


def test_calibration_does_not_touch_monocle_channels(monkeypatch):
    from rigs import ferrum

    cal = ferrum.GRILLE_CALIBRATIONS["ep09_show"]
    ov, sock = _overlay("iris", "monocle_iris")
    root = FakeRoot({})
    root["ferrum_overlay_names"] = ["iris"]
    monkeypatch.setattr(ferrum, "_bpy_objects", lambda: {"iris": ov})
    ferrum._key_emission(root, "monocle_iris", [(1, 0.7)], calibration=cal)
    assert dict(sock.keyed)[1] == pytest.approx(0.7)
    ferrum._key_overlay_scale(root, "monocle_iris", [(1, 0.7)], calibration=cal)
    assert ov.scale == pytest.approx((0.85, 1.0, 0.85))

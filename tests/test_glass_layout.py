"""Public CRT text-layout engine: fonts, floors, overset, assets, spec hash, CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from slate_stage import glass_layout as gl

FIX = json.loads(
    (Path(__file__).parent / "fixtures" / "glass_layout" / "synthetic_cards.json").read_text()
)


@pytest.mark.parametrize("camera", ["cog_feed", "cog_wide"])
@pytest.mark.parametrize("name", ["ordinary_copy", "attributed_quote", "emblem"])
def test_cards_render_at_or_above_floor(camera, name):
    img, rep = gl.render_card(FIX[name], camera=camera)
    assert img.size == (1280, 960)
    floor = gl.FLOORS[camera]
    expect = {"ordinary_copy": ("title", "body"), "attributed_quote": ("quote", "attr")}
    for role in expect.get(name, ()):
        key = role if role in rep.font_sizes_px else role
        assert rep.font_sizes_px[key] >= floor[role]
    assert rep.camera == camera and rep.min_cap_height_1080_px > 0


def test_render_is_deterministic():
    a = gl.render_card(FIX["ordinary_copy"], camera="cog_feed")[1].sha256
    b = gl.render_card(FIX["ordinary_copy"], camera="cog_feed")[1].sha256
    assert a == b


def test_wide_uses_larger_text_than_feed():
    feed = gl.render_card(FIX["ordinary_copy"], camera="cog_feed")[1].font_sizes_px
    wide = gl.render_card(FIX["ordinary_copy"], camera="cog_wide")[1].font_sizes_px
    assert wide["body"] > feed["body"] and wide["title"] > feed["title"]


def test_overset_hard_fails_on_wide_but_fits_feed():
    spec = FIX["ordinary_copy_dense"]
    gl.render_card(spec, camera="cog_feed")
    with pytest.raises(gl.GlassOversetError):
        gl.render_card(spec, camera="cog_wide")


def test_line_limit_enforced():
    spec = {"title": "T", "lines": [f"line {i}" for i in range(9)]}
    with pytest.raises(gl.GlassOversetError):
        gl.render_card(spec, camera="cog_feed")


def test_missing_font_hard_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(gl, "REPO_FONT_DIR", tmp_path)
    monkeypatch.delenv(gl.FONT_ENV, raising=False)
    with pytest.raises(gl.FontNotFoundError):
        gl.render_card(FIX["ordinary_copy"], camera="cog_feed")


def test_font_dir_resolution_order_and_gothic_subdir(tmp_path, monkeypatch):
    real = Path(gl.REPO_FONT_DIR)
    (tmp_path / "gothic").mkdir()
    for f in gl.FONT_FILES.values():
        (tmp_path / "gothic" / f).write_bytes((real / f).read_bytes())
    monkeypatch.setenv(gl.FONT_ENV, str(tmp_path))
    assert gl._font_path("body", None).parent == tmp_path / "gothic"
    assert gl._font_path("body", real).parent == real  # --font-dir wins over env


def test_hot_ignores_out_of_range_indices():
    assert gl._hot([0, 1, 9, -1], 2) == {0, 1}


def test_bad_tone_and_kind_rejected():
    with pytest.raises(gl.GlassSpecError):
        gl.render_card({"title": "x", "status_tone": "magenta"}, camera="cog_feed")
    with pytest.raises(gl.GlassSpecError):
        gl.render_card({"layout_kind": "poster"}, camera="cog_feed")


def test_image_confined_to_asset_root(tmp_path):
    root = tmp_path / "assets"
    root.mkdir()
    Image.new("RGB", (64, 48), (120, 200, 120)).save(root / "ok.png")
    Image.new("RGB", (8, 8)).save(tmp_path / "outside.png")
    img, rep = gl.render_card({"image": "ok.png"}, camera="cog_wide", asset_root=root)
    assert rep.card_kind == "image" and img.size == (1280, 960)
    for bad in ("../outside.png", "/etc/passwd", "missing.png"):
        with pytest.raises(gl.GlassAssetError):
            gl.render_card({"image": bad}, camera="cog_wide", asset_root=root)
    with pytest.raises(gl.GlassAssetError):
        gl.render_card({"image": "ok.png"}, camera="cog_wide")


def test_image_card_has_no_grid_but_keeps_frame():
    bg = gl.background("image")
    assert bg.getpixel((640, 480)) in {gl.BASE, tuple(3 * c // 5 for c in gl.BASE)}
    assert bg.getpixel((100, 100)) in {gl.BASE, tuple(3 * c // 5 for c in gl.BASE)}


def test_spec_sha_verification():
    spec = dict(FIX["ordinary_copy"])
    spec["spec_sha256"] = gl.spec_digest(spec)
    assert gl.verify_spec_sha(spec) == spec["spec_sha256"]
    spec["title"] = "changed"
    with pytest.raises(gl.GlassSpecError):
        gl.verify_spec_sha(spec)


def _manifest(spec, camera="cog_feed"):
    return {
        "windows": [
            {"scene_id": "s1", "route": "candidate_stage", "camera": camera, "glass_spec": spec}
        ]
    }


def test_manifest_writes_content_addressed_pngs(tmp_path):
    spec = dict(FIX["ordinary_copy"])
    spec["spec_sha256"] = gl.spec_digest(spec)
    written = gl.render_manifest(_manifest(spec), "s1", tmp_path)
    names = {p.name for p in written}
    assert f"glass_{spec['spec_sha256'][:12]}.png" in names and "glass_blank.png" in names


def test_cli_exit_codes(tmp_path):
    spec = dict(FIX["ordinary_copy"])
    spec["spec_sha256"] = gl.spec_digest(spec)
    m = tmp_path / "m.json"
    m.write_text(json.dumps(_manifest(spec)))
    assert (
        gl.main(["--manifest", str(m), "--scene-id", "s1", "--out-dir", str(tmp_path / "o")]) == 0
    )
    spec["spec_sha256"] = "0" * 64
    m.write_text(json.dumps(_manifest(spec)))
    assert (
        gl.main(["--manifest", str(m), "--scene-id", "s1", "--out-dir", str(tmp_path / "o2")]) == 2
    )


def test_degenerate_size_rejected():
    for bad in [(100, 75), (0, 0), (2560, 1920)]:
        with pytest.raises(gl.GlassSpecError):
            gl.render_card(FIX["ordinary_copy"], camera="cog_feed", size=bad)


def test_downscaled_size_supported():
    img, _ = gl.render_card(FIX["ordinary_copy"], camera="cog_feed", size=(1000, 750))
    assert img.size == (1000, 750)


@pytest.mark.parametrize("camera", ["cog_feed", "cog_wide"])
def test_manifest_same_spec_two_cameras_is_rejected(tmp_path, camera):
    spec = dict(FIX["ordinary_copy"])
    spec["spec_sha256"] = gl.spec_digest(spec)
    m = _manifest(spec, "cog_feed")
    m["windows"].append({**m["windows"][0], "camera": "cog_wide"})
    with pytest.raises(gl.GlassSpecError):
        gl.render_manifest(m, "s1", tmp_path)


# --------------------------------------------------------------- sparse feed ordinary copy
# Synthetic public card shaped like a real sparse feed plate: short kicker, two short
# uppercase title lines, one ~25-char body line and a short amber status.

SPARSE = {
    "kicker": "SAMPLE LABEL",
    "layout_kind": "ordinary_copy",
    "lines": ["A short synthetic line."],
    "status": "AMBER NOTE",
    "status_tone": "amber",
    "title": ["PUBLIC TEST", "SYNTH HEADING"],
}
FULL = (1920, 1080)
SPECK = (230, 140, 50)  # warm ember colour, well above the QA ink threshold


SPECK_SIZES = [(6, 6), (6, 6), (5, 5), (6, 4), (5, 5)]  # real ember (w, h), 4-6 px


def _frame(card: Image.Image, camera: str) -> Image.Image:
    from slate_stage.sets.reliquary_math import glass_rect_in_camera

    frame = Image.new("RGB", FULL, (10, 10, 10))
    x0, y0, x1, y1 = glass_rect_in_camera(camera)
    frame.paste(card.resize((x1 - x0, y1 - y0), Image.Resampling.LANCZOS), (x0, y0))
    return frame


def _speck_stress(frame: Image.Image, camera: str, n: int = 5) -> Image.Image:
    """Drop ``n`` 5x5 warm specks into the emptiest ink-free row gaps of the text card.

    Mirrors real frames: embers 4-6 px across, each tall enough to count as its own
    (non-text) line band in the QA median. Positions derive from the card itself so the
    stress is adversarial for any layout, not tuned to one.
    """
    from slate_stage.qa import text_readability as tr
    from slate_stage.sets.reliquary_math import text_card_rect_in_camera

    out = frame.copy()
    tx0, ty0, tx1, ty1 = text_card_rect_in_camera(camera, FULL)
    glass, _ = tr._lum(out, (tx0, ty0, tx1, ty1))
    thr = tr._pct([v for r in glass for v in r], 25) + tr.INK_DELTA
    busy = [sum(v >= thr for v in r) > 0 for r in glass]
    gaps, start = [], None
    for i, b in enumerate([*busy, True]):
        if not b and start is None:
            start = i
        elif b and start is not None:
            gaps.append((i - start, start))
            start = None
    gaps = [g for g in gaps if g[0] >= 16]
    gaps.sort(reverse=True)
    assert gaps, "no empty gap for speck stress"
    for k in range(n):
        length, g0 = gaps[k % len(gaps)]
        y = ty0 + g0 + length // 2 - 2 + (k // len(gaps)) * 14 - 7 * (k // len(gaps) > 0)
        x = tx0 + 120 + k * 211
        w, h = SPECK_SIZES[k % len(SPECK_SIZES)]
        out.paste(SPECK, (x, y, x + w, y + h))
    return out


def _qa(card: Image.Image, camera: str = "cog_feed", specks: int = 5) -> dict:
    from slate_stage.qa import text_readability as tr

    frame = _frame(card, camera)
    if specks:
        frame = _speck_stress(frame, camera, specks)
    return tr.check(frame, camera, "copy", "ordinary_copy")


def test_sparse_feed_card_passes_production_qa_under_speck_stress():
    img, _ = gl.render_card(SPARSE, camera="cog_feed")
    res = _qa(img)
    s1080, s390 = res["sizes"]["1080"], res["sizes"]["390"]
    assert res["passed"], res
    assert s1080["occupancy"] >= 0.06 and s390["occupancy"] >= 0.06  # margin over 0.05
    assert s1080["line_band_height_px"] >= 26  # margin over 24: (speck + label band) / 2
    assert s1080["ring_passed"] and s1080["contrast"] >= 4.5 and s390["contrast"] >= 4.5


def test_sparse_feed_card_projected_mono_cap_height_above_44():
    img, rep = gl.render_card(SPARSE, camera="cog_feed")
    assert rep.font_sizes_px["mono"] == rep.font_sizes_px["status"]
    assert rep.min_cap_height_1080_px > 44
    assert rep.font_sizes_px["title"] > rep.font_sizes_px["mono"] >= 34  # hierarchy kept
    assert rep.font_sizes_px["body"] >= rep.font_sizes_px["mono"]
    assert rep.line_count <= gl.FLOORS["cog_feed"]["lines"]
    assert gl.render_card(SPARSE, camera="cog_feed")[1].sha256 == rep.sha256  # deterministic
    assert img.tobytes() == gl.render_card(SPARSE, camera="cog_feed")[0].tobytes()


def test_sparse_feed_card_grows_without_leaving_the_safe_box():
    img, rep = gl.render_card(SPARSE, camera="cog_feed")
    x0, y0, x1, y1 = gl.CRT_SAFE_BOX
    inner = img.convert("L").crop((x0 + 2, y0 + 2, x1 - 2, y1 - 2))  # skip the bezel line
    ink = inner.point(lambda v: 255 if v > 140 else 0).getbbox()
    assert ink is not None
    assert ink[0] + x0 + 2 >= x0 + gl.PAD - 4 and ink[2] + x0 + 2 <= x1 - gl.PAD + 4
    assert ink[1] + y0 + 2 >= y0 + gl.PAD - 8 and ink[3] + y0 + 2 <= y1 - gl.PAD + 8


# Pre-change digests (main 87ef45de): every card that is not a sparse cog_feed ordinary_copy
# must keep rendering byte-for-byte, so unrelated plates are never invalidated.
UNCHANGED = {
    (
        "cog_feed",
        "ordinary_copy",
    ): "b26bc936ea0c8e791da8fe92ffee12681a9a5fe2e74ea1be43dc378b56e020c2",  # noqa: E501
    (
        "cog_feed",
        "ordinary_copy_dense",
    ): "a2cc00b7b96634a21709f695df34794ea961ea992858b2d889e6ade615ff46b7",  # noqa: E501
    (
        "cog_feed",
        "attributed_quote",
    ): "493efd81ed02d8eafbfc07d205cf65193e9a625780388b8cb1c9c22ab20fcdc5",  # noqa: E501
    ("cog_feed", "emblem"): "9887df9b1c7d3848a8d3649ef22f0b15b3cd053c785c2a1cfedb33cd007f0e0f",  # noqa: E501
    (
        "cog_wide",
        "ordinary_copy",
    ): "c248c17ec44702a9fd9393e87911cdbc3c03050c0826ece9b1ab10c8bf86f92d",  # noqa: E501
    (
        "cog_wide",
        "attributed_quote",
    ): "ed9ffebb9dc86b24d6ac9be9d75df29550a10037ecf609431184ed30c3a31a1c",  # noqa: E501
    ("cog_wide", "emblem"): "8273753f2a770c4e303912d7bb11d3d93e7e7be90147ce8bc331dff4b3790f49",  # noqa: E501
}


@pytest.mark.parametrize(("camera", "name"), sorted(UNCHANGED))
def test_non_sparse_cards_render_unchanged(camera, name):
    assert gl.render_card(FIX[name], camera=camera)[1].sha256 == UNCHANGED[(camera, name)]


def test_cog_wide_sparse_card_is_untouched():
    _, rep = gl.render_card(SPARSE, camera="cog_wide")
    assert rep.font_sizes_px == {"status": 52, "mono": 52, "title": 98, "body": 88}
    assert rep.sha256 == "0e3afa4d397f8020f2ee8c19779d0e568141e80803c65fccfda7ff917881ba1c"


def test_crowded_feed_card_falls_back_to_exact_floors():
    crowded = {**SPARSE, "lines": FIX["ordinary_copy_dense"]["lines"]}
    _, rep = gl.render_card(crowded, camera="cog_feed")
    assert rep.font_sizes_px["mono"] == rep.font_sizes_px["status"] == gl.FLOORS["cog_feed"]["mono"]
    assert rep.min_cap_height_1080_px < 30


def test_overset_still_fails_for_sparse_shape_with_oversized_status():
    spec = {**SPARSE, "status": "X" * 200}
    with pytest.raises(gl.GlassOversetError):
        gl.render_card(spec, camera="cog_feed")


def test_broken_and_tiny_cards_are_still_rejected_by_production_qa():
    tiny, _ = gl.render_card({"layout_kind": "ordinary_copy", "title": "X"}, camera="cog_feed")
    assert not _qa(tiny)["passed"]
    washed = Image.blend(gl.render_card(SPARSE, camera="cog_feed")[0], gl.background("x"), 0.88)
    assert not _qa(washed, specks=0)["passed"]
    assert not _qa(gl.background("ordinary_copy"), specks=0)["passed"]


def test_speck_stress_is_a_real_control_on_the_old_layout(monkeypatch):
    """The stress must bite: at the old fixed floors the same card fails the band median."""
    monkeypatch.setattr(gl, "SPARSE_FILL", 0.0)  # disable the sparse growth path
    img, rep = gl.render_card(SPARSE, camera="cog_feed")
    assert rep.font_sizes_px["mono"] == 34
    res = _qa(img)
    assert not res["passed"] and res["sizes"]["1080"]["line_band_height_px"] < 24


# --------------------------------------------------------------- short-tail feed quote
# Synthetic public card shaped like a short-tail attributed feed quote: four short body
# lines (24, 26, 24 and 3 chars; the last is a stranded numeral plus closing punctuation),
# a 32-char uppercase mono tag, a 33-char source and a 7-char green status.

SHORT_TAIL = {
    "layout_kind": "attributed_quote",
    "receipt": {
        "tag": "SYNTHETIC SAMPLE TAG LINE ABCDEF",
        "quote": [
            "Sample words fill a line",
            "and then a second brief on",
            "and a third short sample",
            "9.\u201d",
        ],
        "source": "Synthetic Public Source Name Here",
    },
    "status": "NOMINAL",
    "status_tone": "green",
}


def _qa_quote(card: Image.Image, specks: int) -> dict:
    from slate_stage.qa import text_readability as tr

    frame = _frame(card, "cog_feed")
    if specks:
        frame = _speck_stress(frame, "cog_feed", specks)
    return tr.check(frame, "cog_feed", "receipt", "attributed_quote")


def test_short_tail_shape_matches_profile():
    rc = SHORT_TAIL["receipt"]
    assert [len(x) for x in rc["quote"]] == [24, 26, 24, 3]
    assert len(rc["tag"]) == 32 and len(rc["source"]) == 33 and len(SHORT_TAIL["status"]) == 7


@pytest.mark.parametrize("specks", [0, 5, 7])
def test_short_tail_feed_quote_passes_qa_with_headroom(specks):
    img, rep = gl.render_card(SHORT_TAIL, camera="cog_feed")
    res = _qa_quote(img, specks)
    s1080, s390 = res["sizes"]["1080"], res["sizes"]["390"]
    assert res["passed"], res
    assert s1080["line_band_height_px"] >= 26  # headroom over the 22 minimum
    assert s1080["ring_passed"] and s1080["contrast"] >= 4.5 and s390["contrast"] >= 4.5
    assert rep.min_cap_height_1080_px > 30 and rep.min_cap_height_390_px > 6


def test_short_tail_feed_quote_keeps_content_hierarchy_and_determinism():
    img, rep = gl.render_card(SHORT_TAIL, camera="cog_feed")
    fs = rep.font_sizes_px
    assert rep.line_count == 4  # deliberate lines kept, none merged or dropped
    assert fs["quote"] > fs["mono"] >= 34 and fs["attr"] >= 34 and fs["status"] >= 34
    assert fs["quote"] >= gl.FLOORS["cog_feed"]["quote"]
    assert img.tobytes() == gl.render_card(SHORT_TAIL, camera="cog_feed")[0].tobytes()


def test_short_tail_growth_stays_in_safe_box():
    img, _ = gl.render_card(SHORT_TAIL, camera="cog_feed")
    x0, y0, x1, y1 = gl.CRT_SAFE_BOX
    inner = img.convert("L").crop((x0 + 2, y0 + 2, x1 - 2, y1 - 2))
    ink = inner.point(lambda v: 255 if v > 140 else 0).getbbox()
    assert ink[0] + x0 + 2 >= x0 + gl.PAD - 4 and ink[2] + x0 + 2 <= x1 - gl.PAD + 4
    assert ink[1] + y0 + 2 >= y0 + gl.PAD - 8 and ink[3] + y0 + 2 <= y1 - gl.PAD + 8


def test_short_tail_growth_disabled_fails_native_occupancy_not_band_median(monkeypatch):
    """Without the fitting the same card fails native occupancy (1080 and 390); the 1080 band median
    is only a margin there (24 vs 22 minimum), not the failing metric."""
    monkeypatch.setattr(gl, "SHORT_TAIL_MAX_LINES", 0)
    img, rep = gl.render_card(SHORT_TAIL, camera="cog_feed")
    assert rep.font_sizes_px["mono"] == 34 and rep.font_sizes_px["attr"] == 34
    res = _qa_quote(img, 7)
    s1080, s390 = res["sizes"]["1080"], res["sizes"]["390"]
    assert not res["passed"]
    assert s1080["occupancy"] < 0.05 and s390["line_band_height_px"] is None  # native failures


@pytest.mark.parametrize(
    "quote",
    [
        [
            "Sample words fill a line",
            "and then a second brief on",
            "and a third short sample",
        ],  # balanced
        [  # short but not stranded: 12-char tail after full lines
            "Sample words fill a line",
            "and then a second brief on",
            "and a third short sample",
            "version 9.1.",
        ],
        ["Alpha beta gamma", "delta epsilon"],
        ["A single short synthetic line."],
    ],
)
def test_balanced_and_non_orphan_short_quotes_render_byte_identically(quote, monkeypatch):
    spec = {**SHORT_TAIL, "receipt": {**SHORT_TAIL["receipt"], "quote": quote}}
    on = gl.render_card(spec, camera="cog_feed")
    monkeypatch.setattr(gl, "SHORT_TAIL_MAX_LINES", 0)
    off = gl.render_card(spec, camera="cog_feed")
    assert on[1].sha256 == off[1].sha256 and on[1].font_sizes_px["mono"] == 34


def test_stranded_tail_rule_is_relative_advance_not_literal_content():
    fonts = {r: str(gl._font_path(r, None)) for r in gl.FONT_FILES}
    floor = gl.FLOORS["cog_feed"]

    def stranded(quote):
        return gl._stranded_tail({"receipt": {"quote": quote}}, fonts, floor)

    assert stranded(SHORT_TAIL["receipt"]["quote"])
    assert stranded(["Different words are used here", "and in this second one too", "ok"])
    assert not stranded(["Sample words fill a line", "and then a second brief on", "a third line."])
    assert not stranded(["only one line"]) and not stranded([])


def test_short_tail_overflow_still_fails_closed():
    spec = {**SHORT_TAIL, "status": "X" * 200}
    with pytest.raises(gl.GlassOversetError):
        gl.render_card(spec, camera="cog_feed")


def test_short_tail_fitting_leaves_other_kinds_and_wide_alone():
    wide_a = gl.render_card(SHORT_TAIL, camera="cog_wide")[1].font_sizes_px
    assert wide_a["mono"] == 52 and wide_a["attr"] == 52
    long_q = {
        **SHORT_TAIL,
        "receipt": {**SHORT_TAIL["receipt"], "quote": FIX["attributed_quote"]["receipt"]["quote"]},
    }
    assert gl.render_card(long_q, camera="cog_feed")[1].font_sizes_px["mono"] == 34


# ---- QA follow-up: pin the short-tail plan, first-fit order and the stranded-tail boundary ----


def _short_tail_plan(mono: int, bump: int):
    """(fits, used) for one explicit (shared mono/attr/status size, quote bump) candidate."""
    fonts = {r: str(gl._font_path(r, None)) for r in gl.FONT_FILES}
    floor = gl.FLOORS["cog_feed"]
    fl = gl._Flow(fonts)
    try:
        n = gl._plan("attributed_quote", SHORT_TAIL, fl, floor, bump, mono, mono)
    except gl.GlassOversetError:
        return False, None
    return n == 4, gl._used(fl)


def test_short_tail_exact_plan_and_mono_first_order_are_pinned():
    fs = gl.render_card(SHORT_TAIL, camera="cog_feed")[1].font_sizes_px
    # shared tag/source/status size is one value, quote is the chosen bump above the quote floor
    assert (fs["mono"], fs["attr"], fs["status"], fs["quote"]) == (56, 56, 56, 78)

    quote_floor = gl.FLOORS["cog_feed"]["quote"]
    fits, used = _short_tail_plan(56, 78 - quote_floor)
    assert fits and used <= gl.SPARSE_MAX_FILL  # the chosen plan really fits

    # Mono-first, not quote-first: a smaller shared size with a larger quote also fits, but the
    # documented order (largest shared size first, then largest quote bump) must not pick it.
    alt_fits, alt_used = _short_tail_plan(42, 90 - quote_floor)
    assert alt_fits and alt_used <= gl.SPARSE_MAX_FILL
    assert fs["quote"] < 90 and fs["mono"] > 42

    # First-fit: no larger shared size admits any quote bump that fits, so none was skipped.
    for mono in range(fs["mono"] + 2, gl.MONO_SPARSE_MAX + 1, 2):
        for bump in range(gl.HEADROOM + gl.SPARSE_EXTRA, gl.HEADROOM - 1, -2):
            if mono >= quote_floor + bump:
                continue
            ok, u = _short_tail_plan(mono, bump)
            assert not (ok and u <= gl.SPARSE_MAX_FILL), (mono, bump, u)
    # Within the chosen shared size, no larger quote bump fits.
    for bump in range(gl.HEADROOM + gl.SPARSE_EXTRA, 78 - quote_floor, -2):
        if quote_floor + bump <= 56:
            continue
        ok, u = _short_tail_plan(56, bump)
        assert not (ok and u <= gl.SPARSE_MAX_FILL), (bump, u)


class _FixedAdvanceFont:
    """Platform-independent stand-in: every character advances exactly ADV px."""

    ADV = 10

    def __init__(self, size):
        self.size = size

    def getlength(self, text):
        return len(text) * self.ADV


@pytest.fixture
def fixed_advance(monkeypatch):
    monkeypatch.setattr(gl, "_load", lambda path, size: _FixedAdvanceFont(size))
    fonts = {r: "unused" for r in gl.FONT_FILES}
    return fonts, gl.FLOORS["cog_feed"]


def _first_line(n=100):
    """A 100-char line (1000 px) built of words so that it is the greedy wrap of its words."""
    words = ["a" * 9] * 9 + ["b" * 10]
    line = " ".join(words)
    assert len(line) == n
    return line


@pytest.mark.parametrize(
    ("tail_chars", "expected"),
    [(24, True), (25, True), (26, False)],  # 0.24 / exactly 0.25 / 0.26 of the 1000 px line
)
def test_stranded_tail_boundary_at_exact_documented_ratio(fixed_advance, tail_chars, expected):
    fonts, floor = fixed_advance
    assert gl.STRANDED_TAIL_RATIO == 0.25
    tail = "c" * tail_chars
    got = gl._stranded_tail({"receipt": {"quote": [_first_line(), tail]}}, fonts, floor)
    assert got is expected


@pytest.mark.parametrize("tail_chars", [8, 25, 26, 60])
def test_explicit_break_and_wrapped_short_tail_are_equivalent(fixed_advance, tail_chars):
    fonts, floor = fixed_advance
    first, tail = _first_line(), "c" * tail_chars
    explicit, wrapped = [first, tail], [f"{first} {tail}"]
    fl = gl._Flow(fonts)
    f = gl._load("unused", floor["quote"])

    def lines(quote):
        return [ln for t in quote for ln in fl.wrap(t, f)]

    assert lines(wrapped) == lines(explicit) == [first, tail]  # same lines and content
    pred = [gl._stranded_tail({"receipt": {"quote": q}}, fonts, floor) for q in (explicit, wrapped)]
    assert pred[0] == pred[1] == (tail_chars <= 25)


def test_stranded_tail_negative_controls(fixed_advance):
    fonts, floor = fixed_advance
    first = _first_line()
    for quote in (
        [first, "c" * 40],  # long tail
        [first, first],  # balanced lines
        [first],  # single line
        [],  # empty
    ):
        assert not gl._stranded_tail({"receipt": {"quote": quote}}, fonts, floor)
    # a stranded tail needs >= 2 lines; also true when the quote sits at spec['quote']
    assert gl._stranded_tail({"quote": [first, "c" * 8]}, fonts, floor)

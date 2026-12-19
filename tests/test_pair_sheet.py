"""Tests for the generic pair sheet (slate_stage.qa.pair_sheet)."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from slate_stage.qa import pair_sheet


def solid(path: Path, color, size=(64, 36)) -> Path:
    Image.new("RGB", size, color).save(path)
    return path


def noisy(path: Path, seed: int, size=(64, 36)) -> Path:
    img = Image.new("RGB", size)
    img.putdata(
        [((x * seed) % 256, (x * 7 + seed) % 256, (x * 3) % 256) for x in range(size[0] * size[1])]
    )
    img.save(path)
    return path


def run(*argv) -> int:
    return pair_sheet.main([str(a) for a in argv])


def test_single_row_dimensions(tmp_path):
    a, b = solid(tmp_path / "a.png", (200, 0, 0)), solid(tmp_path / "b.png", (0, 200, 0))
    out = tmp_path / "s.png"
    assert run("--left", a, "--right", b, "--out", out, "--cell", "100x50") == 0
    with Image.open(out) as img:
        strip = max(24, 50 // 10)
        assert img.size == (200, 50 + strip)
        assert img.getpixel((50, strip + 25)) == (200, 0, 0)
        assert img.getpixel((150, strip + 25)) == (0, 200, 0)


def test_multi_row_stack(tmp_path):
    ls = [solid(tmp_path / f"l{i}.png", (i * 40, 0, 0)) for i in range(3)]
    rs = [solid(tmp_path / f"r{i}.png", (0, i * 40, 0)) for i in range(3)]
    out = tmp_path / "s.png"
    assert run("--left", *ls, "--right", *rs, "--out", out, "--cell", "80x40") == 0
    with Image.open(out) as img:
        assert img.size == (160, 3 * (40 + 24))


def test_caption_strip_has_ink_and_labels_accepted(tmp_path):
    a, b = solid(tmp_path / "a.png", (10, 10, 10)), solid(tmp_path / "b.png", (10, 10, 10))
    out = tmp_path / "s.png"
    assert run("--left", a, "--right", b, "--labels", "target|render", "--out", out) == 0
    with Image.open(out) as img:
        strip = img.crop((0, 0, img.width, 24))
        assert max(strip.convert("L").tobytes()) > 200


def test_aspect_is_preserved_with_letterbox(tmp_path):
    wide = solid(tmp_path / "w.png", (255, 255, 255), size=(200, 50))
    out = tmp_path / "s.png"
    assert run("--left", wide, "--right", wide, "--out", out, "--cell", "100x100") == 0
    with Image.open(out) as img:
        strip = max(24, 10)
        assert img.getpixel((50, strip + 2)) == (0, 0, 0)  # letterbox above the 100x25 picture
        assert img.getpixel((50, strip + 50)) == (255, 255, 255)


def test_dimension_checks_exit_2(tmp_path):
    a = solid(tmp_path / "a.png", (1, 1, 1))
    out = tmp_path / "s.png"
    for bad in ("0x10", "10", "axb", "5000x100", "8x8"):
        assert run("--left", a, "--right", a, "--out", out, "--cell", bad) == 2
    assert not out.exists()


def test_mismatched_counts_exit_2(tmp_path):
    a, b = solid(tmp_path / "a.png", (1, 1, 1)), solid(tmp_path / "b.png", (2, 2, 2))
    out = tmp_path / "s.png"
    assert run("--left", a, b, "--right", a, "--out", out) == 2
    assert run("--left", a, "--right", a, "--labels", "x", "y", "--out", out) == 2
    assert not out.exists()


def test_missing_and_unreadable_exit_2(tmp_path):
    a = solid(tmp_path / "a.png", (1, 1, 1))
    junk = tmp_path / "junk.png"
    junk.write_bytes(b"not a png")
    out = tmp_path / "s.png"
    assert run("--left", a, "--right", tmp_path / "nope.png", "--out", out) == 2
    assert run("--left", a, "--right", junk, "--out", out) == 2
    assert not out.exists()


def test_bad_out_suffix_and_missing_args_exit_2(tmp_path):
    a = solid(tmp_path / "a.png", (1, 1, 1))
    assert run("--left", a, "--right", a, "--out", tmp_path / "s.bmp") == 2
    assert run("--left", a, "--out", tmp_path / "s.png") == 2
    assert run("--out", tmp_path / "s.png") == 2


def test_directory_matching_by_sorted_name(tmp_path):
    ld, rd = tmp_path / "L", tmp_path / "R"
    ld.mkdir()
    rd.mkdir()
    solid(ld / "02.png", (0, 0, 200))
    solid(ld / "01.png", (200, 0, 0))
    solid(rd / "b.png", (0, 0, 100))
    solid(rd / "a.png", (100, 0, 0))
    (ld / "notes.txt").write_text("ignored")
    out = tmp_path / "s.png"
    assert run("--left-dir", ld, "--right-dir", rd, "--out", out, "--cell", "100x50") == 0
    with Image.open(out) as img:
        strip = 24
        assert img.getpixel((50, strip + 25)) == (200, 0, 0)  # 01 | a on row 0
        assert img.getpixel((150, strip + 25)) == (100, 0, 0)
        assert img.getpixel((50, 2 * strip + 50 + 25)) == (0, 0, 200)  # 02 | b on row 1


def test_directory_errors_exit_2(tmp_path):
    empty = tmp_path / "E"
    empty.mkdir()
    a = solid(tmp_path / "a.png", (1, 1, 1))
    out = tmp_path / "s.png"
    assert run("--left-dir", empty, "--right", a, "--out", out) == 2
    assert run("--left-dir", tmp_path / "missing", "--right", a, "--out", out) == 2
    assert run("--left-dir", tmp_path, "--left", a, "--right", a, "--out", out) == 2


def test_score_identical_and_different(tmp_path):
    a = noisy(tmp_path / "a.png", 5, size=(64, 64))
    b = noisy(tmp_path / "b.png", 91, size=(64, 64))
    la, lb = pair_sheet.open_rgb(a), pair_sheet.open_rgb(b)
    same, ratio = pair_sheet.score_pair(la, la)
    assert same == pytest.approx(1.0)
    assert ratio == pytest.approx(1.0)
    diff, _ = pair_sheet.score_pair(la, lb)
    assert diff < 0.9


def test_score_black_left_ratio_none(tmp_path):
    black = pair_sheet.open_rgb(solid(tmp_path / "k.png", (0, 0, 0)))
    white = pair_sheet.open_rgb(solid(tmp_path / "w.png", (255, 255, 255)))
    _, ratio = pair_sheet.score_pair(black, white)
    assert ratio is None


def test_score_flag_annotates_and_changes_output(tmp_path):
    a, b = noisy(tmp_path / "a.png", 5), noisy(tmp_path / "b.png", 91)
    plain, scored = tmp_path / "p.png", tmp_path / "q.png"
    assert run("--left", a, "--right", b, "--out", plain) == 0
    assert run("--left", a, "--right", b, "--out", scored, "--score") == 0
    assert plain.read_bytes() != scored.read_bytes()


def test_atomic_write_replaces_and_leaves_no_temp(tmp_path):
    a = solid(tmp_path / "a.png", (9, 9, 9))
    out = tmp_path / "s.png"
    out.write_bytes(b"old")
    assert run("--left", a, "--right", a, "--out", out) == 0
    assert out.read_bytes()[:4] == b"\x89PNG"
    assert [p.name for p in tmp_path.iterdir() if p.name.endswith(".tmp")] == []


def test_failed_save_keeps_old_file_and_cleans_temp(tmp_path, monkeypatch):
    out = tmp_path / "s.png"
    out.write_bytes(b"old")

    def boom(self, fh, format=None, **kw):
        fh.write(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(Image.Image, "save", boom)
    with pytest.raises(OSError):
        pair_sheet.write_atomic(Image.new("RGB", (4, 4)), out)
    assert out.read_bytes() == b"old"
    assert [p.name for p in tmp_path.iterdir()] == ["s.png"]


def test_jpeg_output(tmp_path):
    a = solid(tmp_path / "a.png", (9, 9, 9))
    out = tmp_path / "s.jpg"
    assert run("--left", a, "--right", a, "--out", out) == 0
    assert out.read_bytes()[:2] == b"\xff\xd8"


def test_module_has_no_bpy():
    text = Path(pair_sheet.__file__).read_text()
    assert "import bpy" not in text
    assert "from bpy" not in text

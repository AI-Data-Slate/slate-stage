"""Pure-stdlib PNG integrity gate: per-file, sequence, CLI, and the stage_build wiring."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from png_util import chunk, make_png
from test_stage_build import Pool, job, refresh_receipt, write_final, write_frames

from slate_stage.qa import png_integrity as pi
from slate_stage.tools import stage_build as sb


def _write(tmp_path: Path, data: bytes, name: str = "preview0001.png") -> Path:
    p = tmp_path / name
    p.write_bytes(data)
    return p


def _idat_offset(data: bytes) -> int:
    return data.index(b"IDAT") + 4


def test_valid_png_passes_and_reports_size(tmp_path):
    r = pi.verify_png(_write(tmp_path, make_png(7, 5)), (7, 5))
    assert r.ok and (r.width, r.height) == (7, 5) and r.error == ""


def test_bad_signature(tmp_path):
    data = b"\x88" + make_png()[1:]
    r = pi.verify_png(_write(tmp_path, data))
    assert not r.ok and "signature" in r.error


def test_truncated_files_never_pass(tmp_path):
    data = make_png(8, 8)
    for cut in (0, 4, 8, 12, 20, 33, len(data) // 2, len(data) - 13, len(data) - 1):
        r = pi.verify_png(_write(tmp_path, data[:cut]))
        assert not r.ok, cut
        assert r.error


def test_flipped_idat_byte_fails_crc(tmp_path):
    data = bytearray(make_png(8, 8))
    data[_idat_offset(bytes(data)) + 2] ^= 0x01
    r = pi.verify_png(_write(tmp_path, bytes(data)))
    assert not r.ok and "CRC mismatch in IDAT" in r.error


def test_flipped_ihdr_byte_fails_crc(tmp_path):
    data = bytearray(make_png())
    data[16] ^= 0x01  # width field
    assert "CRC mismatch in IHDR" in pi.verify_png(_write(tmp_path, bytes(data))).error


def test_missing_iend(tmp_path):
    data = make_png()[:-12]
    r = pi.verify_png(_write(tmp_path, data))
    assert not r.ok and "IEND" in r.error


def test_trailing_garbage_after_iend(tmp_path):
    r = pi.verify_png(_write(tmp_path, make_png() + b"junk"))
    assert not r.ok and "trailing" in r.error


def test_wrong_dimensions(tmp_path):
    r = pi.verify_png(_write(tmp_path, make_png(4, 4)), (8, 4))
    assert not r.ok and "4x4" in r.error and "8x4" in r.error


def test_missing_idat_and_ihdr_not_first(tmp_path):
    import struct

    sig = b"\x89PNG\r\n\x1a\n"
    ihdr = chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 2, 8, 0, 0, 0, 0))
    no_idat = sig + ihdr + chunk(b"IEND", b"")
    assert "IDAT" in pi.verify_png(_write(tmp_path, no_idat)).error
    late = sig + chunk(b"tEXt", b"a\x00b") + ihdr + chunk(b"IDAT", b"x") + chunk(b"IEND", b"")
    assert "first" in pi.verify_png(_write(tmp_path, late)).error
    zero = sig + chunk(b"IHDR", struct.pack(">IIBBBBB", 0, 2, 8, 0, 0, 0, 0))
    assert "dimensions" in pi.verify_png(_write(tmp_path, zero + chunk(b"IEND", b""))).error


def test_iend_with_data_and_missing_file(tmp_path):
    data = make_png()[:-12] + chunk(b"IEND", b"x")
    assert "IEND" in pi.verify_png(_write(tmp_path, data)).error
    assert not pi.verify_png(tmp_path / "nope.png").ok


def test_sequence_ok_and_failures(tmp_path):
    write_frames(tmp_path, 3, (6, 4))
    ok = pi.verify_png_sequence(tmp_path, 3, (6, 4))
    assert ok.ok and ok.frames == 3 and (ok.width, ok.height) == (6, 4)
    assert pi.verify_png_sequence(tmp_path).ok  # count inferred

    (tmp_path / "preview0002.png").unlink()
    miss = pi.verify_png_sequence(tmp_path, 3)
    assert not miss.ok and miss.errors[0] == {"frame": "preview0002.png", "reason": "missing frame"}

    write_frames(tmp_path, 3, (6, 4))
    (tmp_path / "preview0003.png").write_bytes(make_png(5, 4))
    mixed = pi.verify_png_sequence(tmp_path, 3)
    assert not mixed.ok and mixed.errors[0]["frame"] == "preview0003.png"
    assert not pi.verify_png_sequence(tmp_path, 3, (6, 5)).ok

    write_frames(tmp_path, 3, (6, 4))
    assert not pi.verify_png_sequence(tmp_path, 2).ok  # extra frame beyond plan
    assert not pi.verify_png_sequence(tmp_path / "gone", 1).ok


def test_cli_exit_codes(tmp_path, capsys):
    write_frames(tmp_path, 2, (4, 4))
    base = [str(tmp_path), "--width", "4", "--height", "4", "--expected-frames", "2"]
    assert pi.main([*base, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True
    assert pi.main([str(tmp_path), "--width", "5", "--height", "4"]) == 1
    assert "dimensions" in capsys.readouterr().err
    (tmp_path / "preview0001.png").write_bytes(make_png(4, 4)[:-5])
    assert pi.main([*base, "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["errors"]
    assert pi.main([str(tmp_path / "gone")]) == 2
    assert pi.main([str(tmp_path), "--width", "4"]) == 2
    assert pi.main([str(tmp_path), "--bogus"]) == 2
    assert pi.main([str(tmp_path), "--expected-frames", "0"]) == 2


def test_module_is_stdlib_only():
    src = Path(pi.__file__).read_text()
    for banned in ("PIL", "bpy", "numpy", "cv2"):
        assert f"import {banned}" not in src and f"from {banned}" not in src


# --- stage_build wiring ----------------------------------------------------------------------


def test_promote_rejects_corrupt_staged_shot_and_keeps_prior_good(tmp_path):
    j = job(1, 3)
    final = tmp_path / j["final_rel"]
    write_final(final, j)
    before = {p.name: p.read_bytes() for p in final.iterdir()}

    errs = sb.run_pool(
        Pool(tmp_path, corrupt={1}), {"mbp": [j]}, tmp_path, "s.yaml", "show", (2, 2), tmp_path
    )[2]
    assert len(errs) == 1 and "PNG integrity" in errs[0] and "preview0003.png" in errs[0]
    assert "CRC mismatch" in errs[0]
    assert {p.name: p.read_bytes() for p in final.iterdir()} == before  # prior shot untouched
    assert not (tmp_path / j["rel_dir"]).exists()


def test_promote_rejects_wrong_resolution(tmp_path):
    j = job(1, 2)
    stage = tmp_path / j["rel_dir"]
    write_frames(stage, 2, (4, 4))
    with pytest.raises(sb.BuildError, match="expected 8x8"):
        sb.promote(stage, tmp_path / j["final_rel"], j, size=(8, 8))
    assert not (tmp_path / j["final_rel"]).exists()


def test_promote_records_qa_png_in_receipt(tmp_path):
    j = job(1, 2)
    stage = tmp_path / "stage"
    write_frames(stage, 2, (4, 4))
    sb.promote(stage, tmp_path / "final", j, "d", size=(4, 4))
    rec = json.loads((tmp_path / "final" / sb.RECEIPT).read_text())
    assert rec["qa_png"] == {"ok": True, "frames": 2, "width": 4, "height": 4}


def test_resume_fails_closed_on_corrupted_png_on_disk(tmp_path):
    j = job(1, 3)
    final = tmp_path / j["final_rel"]
    write_final(final, j, "d")
    assert sb.receipt_ok(final, j, "d", (2, 2))
    assert not sb.receipt_ok(final, j, "d", (3, 3))  # wrong resolution
    # corrupt a frame AND refresh the receipt hashes: the hash check alone would pass
    p = final / "preview0002.png"
    p.write_bytes(p.read_bytes()[:-3])
    refresh_receipt(final, j, "d")
    assert not sb.receipt_ok(final, j, "d", (2, 2))

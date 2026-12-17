"""tools/glass_export.py: custom-spec export config and end-to-end main with fakes."""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("glass_export", REPO / "tools" / "glass_export.py")
ge = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ge)


def test_resolve_requires_out_or_out_dir():
    parser = ge.build_parser()
    args = parser.parse_args(["--source", "/tmp/src"])
    with pytest.raises(SystemExit) as exc:
        ge.resolve_export_config(args, parser)
    assert exc.value.code == 2


def test_resolve_legacy_defaults():
    parser = ge.build_parser()
    args = parser.parse_args(["--source", "/tmp/src", "--out", "/tmp/out"])
    source, out_dir, spec, name, size = ge.resolve_export_config(args, parser)
    assert source == Path("/tmp/src")
    assert out_dir == Path("/tmp/out")
    assert spec == ge.SPEC
    assert spec is not ge.SPEC
    assert name is None
    assert size == (770, 584)


def test_resolve_custom_spec_file(tmp_path):
    spec_file = tmp_path / "s.json"
    spec_file.write_text(json.dumps({"status": "AS SUPPLIED", "status_tone": "amber"}))
    parser = ge.build_parser()
    args = parser.parse_args(
        [
            "--source",
            "/tmp/src",
            "--out-dir",
            str(tmp_path / "o"),
            "--spec-file",
            str(spec_file),
            "--name",
            "shot2_amber",
            "--width",
            "1232",
            "--height",
            "934",
        ]
    )
    _, out_dir, spec, name, size = ge.resolve_export_config(args, parser)
    assert out_dir == tmp_path / "o"
    assert spec == {"status": "AS SUPPLIED", "status_tone": "amber"}
    assert name == "shot2_amber"
    assert size == (1232, 934)


def _install_fakes(monkeypatch, tmp_path):
    from PIL import Image

    class FakeArray:
        pass

    seen = {}

    fake_np = types.ModuleType("numpy")

    class _Arr:
        def __init__(self, h, w):
            self.h, self.w = h, w

        def __getitem__(self, _key):
            return self

        def __setitem__(self, _key, _value):
            pass

        def __imul__(self, _v):
            return self

    fake_np.float32 = "float32"
    fake_np.uint8 = "uint8"
    fake_np.full = lambda shape, v, dt: _Arr(shape[0], shape[1])
    fake_np.clip = lambda a, lo, hi: a

    class _Px(_Arr):
        def astype(self, _dt):
            return self

        def __mul__(self, _v):
            return self

    fake_np.clip = lambda a, lo, hi: _Px(a.h, a.w)

    fake_cog = types.ModuleType("cogitator")
    fake_cog.check_glass_fit = lambda spec: seen.setdefault("fit", spec)

    class Glass:
        def __init__(self, spec):
            seen["glass"] = spec

        def draw(self, frame, a, b):
            seen["draw"] = (a, b)

    fake_cog.Glass = Glass
    monkeypatch.setitem(sys.modules, "numpy", fake_np)
    monkeypatch.setitem(sys.modules, "cogitator", fake_cog)
    monkeypatch.setattr(
        Image, "fromarray", lambda px: Image.new("RGB", (px.w, px.h), (3, 3, 3)), raising=True
    )
    return seen


def test_main_custom_spec_writes_named_png_and_spec(monkeypatch, tmp_path, capsys):
    seen = _install_fakes(monkeypatch, tmp_path)
    spec_file = tmp_path / "s.json"
    spec_file.write_text(json.dumps({"status": "SOURCED", "status_tone": "green"}))
    out = tmp_path / "glass"
    rc = ge.main(
        [
            "--source",
            str(tmp_path),
            "--out-dir",
            str(out),
            "--spec-file",
            str(spec_file),
            "--name",
            "shot5_green",
            "--width",
            "40",
            "--height",
            "30",
        ]
    )
    assert rc == 0
    assert (out / "shot5_green.png").is_file()
    assert (out / "shot5_green.spec.json").is_file()
    assert seen["glass"]["box"] == [0, 0, 40, 30]
    assert seen["glass"]["status"] == "SOURCED"
    assert "sha256=" in capsys.readouterr().out
    from PIL import Image

    with Image.open(out / "shot5_green.png") as im:
        assert im.size == (40, 30)


def test_main_legacy_defaults_keep_filenames(monkeypatch, tmp_path):
    seen = _install_fakes(monkeypatch, tmp_path)
    out = tmp_path / "glass"
    assert ge.main(["--source", str(tmp_path), "--out", str(out)]) == 0
    assert (out / "pict-display.png").is_file()
    assert (out / "spec.json").is_file()
    assert seen["glass"]["box"] == [0, 0, 770, 584]


@pytest.mark.parametrize("bad", ["/abs/evil", "../escape", "sub/dir", "a\\b", "..", "."])
def test_name_must_be_a_filename_stem(bad):
    parser = ge.build_parser()
    args = parser.parse_args(["--source", "/tmp/src", "--out-dir", "/tmp/out", "--name", bad])
    with pytest.raises(SystemExit) as exc:
        ge.resolve_export_config(args, parser)
    assert exc.value.code == 2


def test_plain_name_is_accepted():
    parser = ge.build_parser()
    args = parser.parse_args(
        ["--source", "/tmp/src", "--out-dir", "/tmp/out", "--name", "shot2_amber"]
    )
    assert ge.resolve_export_config(args, parser)[3] == "shot2_amber"


def test_engine_defaults(tmp_path):
    parser = ge.build_parser()
    args = parser.parse_args(["--out-dir", str(tmp_path)])
    source, _, _, _, size = ge.resolve_export_config(args, parser)
    assert source is None and size == (1280, 960)
    args = parser.parse_args(["--source", str(tmp_path), "--out", str(tmp_path / "x.png")])
    assert ge.resolve_export_config(args, parser)[4] == (770, 584)


def test_engine_cogitator_requires_source(tmp_path):
    parser = ge.build_parser()
    args = parser.parse_args(["--engine", "cogitator", "--out-dir", str(tmp_path)])
    with pytest.raises(SystemExit):
        ge.resolve_export_config(args, parser)


def test_public_engine_writes_png_and_spec(tmp_path):
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"title": "T", "lines": ["a b c"], "status": "S"}))
    out = tmp_path / "out"
    rc = ge.main(["--out-dir", str(out), "--spec-file", str(spec), "--name", "card"])
    assert rc == 0 and (out / "card.png").is_file() and (out / "card.spec.json").is_file()
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"title": "T", "lines": [f"l{i}" for i in range(9)]}))
    assert ge.main(["--out-dir", str(out), "--spec-file", str(bad), "--camera", "cog_feed"]) == 2

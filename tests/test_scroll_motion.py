"""``scroll_motion``: the real scene carrier is read as baked and a stale bake fails closed."""

from __future__ import annotations

import io
import json
import math
import struct
import zipfile
from array import array

import pytest

from slate_stage.rigs import nine_scroll as ns
from slate_stage.rigs import nine_watch_layout as wl
from slate_stage.rigs import scroll_motion as sm

META = {
    "parchment": {
        "socket": list(wl.PAPER_SOCKET_HEAD),
        "driver": "nine_skull",
        "mount": wl.PAPER_MOUNT,
    }
}
SIG = "ab" * 32


def _npy(descr: str, shape: tuple, payload: bytes) -> bytes:
    header = f"{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape}, }}"
    header = header.ljust(((len(header) + 11) // 64 + 1) * 64 - 11 - 1) + "\n"
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header.encode() + payload


def _floats(values, code):
    return array(code, values).tobytes()


def _bake(path, frames=6, *, socket=None, fps=30, params=None, sig=SIG, move_pin=0.0):
    drive = [(0.01 * math.sin(f), 0.185 + 0.002 * f, -0.08, 0.02 * f) for f in range(frames)]
    surface = ns.solve(drive)
    flat = [v for pts in surface for p in pts for v in p]
    if move_pin:
        flat[4 * 3] += move_pin  # frame 0, bridge-row centre cell
    members = {
        "root": _npy("<f8", (frames, 4), _floats([v for d in drive for v in d], "d")),
        "points": _npy("<f4", (frames, ns.ROWS, ns.COLS, 3), _floats(flat, "f")),
        "socket": _npy("<f8", (3,), _floats(socket or wl.PAPER_SOCKET_HEAD, "d")),
        "fps": _npy("<i8", (), _floats([fps], "q")),
        "parameters": _npy(
            "<U60", (), json.dumps(params or ns.PARAMS).ljust(60).encode("utf-32-le")
        ),
        "rig": _npy("<U64", (), sig.ljust(64, "\0").encode("utf-32-le")),
    }
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in members.items():
            zf.writestr(f"{name}.npy", data)
    path.write_bytes(buf.getvalue())
    return drive


def test_load_returns_the_baked_carrier_unreconstructed(tmp_path):
    bake = tmp_path / "scroll_motion.npz"
    drive = _bake(bake)
    motion = sm.load(bake, META)
    assert motion.frames == 6 and motion.signature == SIG and motion.fps == 30
    assert motion.drive == [pytest.approx(d) for d in drive]


def test_skull_channels_invert_the_carrier_with_lateral_and_no_clamp():
    sy = wl.PAPER_SOCKET_HEAD[1]
    roll = [0.0, math.radians(9.0)]  # beyond the old +-5 degree clamp
    drive = [
        (0.0 - sy * math.sin(r) + 0.05 * i, 0.185 + sy * (math.cos(r) - 1.0), -0.08, r)
        for i, r in enumerate(roll)
    ]
    tilt, hover, lateral = sm.skull_channels(drive)
    assert tilt == pytest.approx([0.0, 9.0])
    assert lateral[1] == pytest.approx(50.0)  # real lateral x, never dropped
    assert hover == pytest.approx([0.0, 0.0], abs=1e-9)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"socket": (0.08, 0.185, -0.08)}, "Rebake"),
        ({"fps": 24}, "Rebake"),
        ({"params": {**ns.PARAMS, "drag": 9.0}}, "Rebake"),
        ({"sig": "stale"}, "signature"),
        ({"move_pin": 0.01}, "not pinned"),
    ],
)
def test_stale_or_mismatched_bake_fails_closed(tmp_path, kwargs, match):
    bake = tmp_path / "scroll_motion.npz"
    _bake(bake, **kwargs)
    with pytest.raises(ValueError, match=match):
        sm.load(bake, META)


def test_v6_binding_without_parchment_is_rejected(tmp_path):
    bake = tmp_path / "scroll_motion.npz"
    _bake(bake)
    with pytest.raises(ValueError, match="v7 parchment binding"):
        sm.load(bake, {"layers": {"paper": {"hinge": [440.0, 862.0]}}})

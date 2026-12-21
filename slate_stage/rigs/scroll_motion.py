"""Reader and fail-closed validator for a scroll-v7 ``scroll_motion.npz`` scene bake.

The bake is private (never copied into the repo) and holds the *scene* skull carrier and the cloth
solved from it::

    root        (frames, 4)       x, y, z, roll of the cranial socket (1 unit = 1,000 paint px)
    points      (frames, 33, 9, 3) the solved 9 x 33 sheet, room frame
    socket      (3,)              cranial socket the bake was solved for
    fps         ()                30
    parameters  ()                JSON of the cloth parameters (draft / drag / bend / gravity)
    rig         ()                sha256 of the scene's ``hosts.frames[:, 14, :6]`` skull matrices

``load`` mirrors the checks of ``parchment.Parchment.__init__``: it refuses a bake solved for
another socket, fps or cloth parameters ("Rebake for this physical setup"), a sheet that is not
finite, the wrong shape or not pinned to the carrier ("Invalid sheet"), and a missing or malformed
rig signature. Only the standard library is used (no numpy); ``read_npy`` understands the handful
of dtypes the bake uses.
"""

from __future__ import annotations

import ast
import json
import math
import re
import struct
import zipfile
from array import array
from dataclasses import dataclass
from pathlib import Path

from . import nine_scroll as ns
from . import nine_watch_layout as wl

FPS = 30
PIN_TOLERANCE = 1e-6  # |root[:, :3] - points[:, 0, 4]| (Parchment: "Invalid sheet")
SIGNATURE = re.compile(r"^[0-9a-f]{64}$")


def read_npy(npz_path: Path, member: str):
    """``(shape, values)`` of one ``.npz`` member: float32/float64/int64 arrays or a unicode str."""
    with zipfile.ZipFile(npz_path) as zf, zf.open(f"{member}.npy") as fh:
        if fh.read(6) != b"\x93NUMPY":
            raise ValueError(f"{member}: not an npy member")
        major, _minor = fh.read(2)
        (hlen,) = struct.unpack("<H" if major == 1 else "<I", fh.read(2 if major == 1 else 4))
        header = ast.literal_eval(fh.read(hlen).decode("latin1"))
        if header["fortran_order"]:
            raise ValueError(f"{member}: expected C order")
        shape = tuple(header["shape"])
        count = math.prod(shape)
        descr = header["descr"]
        raw = fh.read()
    if descr.startswith("<U"):
        width = int(descr[2:])
        if len(raw) != 4 * width * count:
            raise ValueError(f"{member}: truncated unicode array")
        text = raw.decode("utf-32-le")
        return shape, text.rstrip("\x00") if count == 1 else [
            text[i * width : (i + 1) * width].rstrip("\x00") for i in range(count)
        ]
    typecode = {"<f8": "d", "|f8": "d", "<f4": "f", "<i8": "q"}.get(descr)
    if typecode is None:
        raise ValueError(f"{member}: unsupported dtype {descr}")
    data = array(typecode)
    if len(raw) != data.itemsize * count:
        raise ValueError(f"{member}: truncated array")
    data.frombytes(raw)
    return shape, list(data)


@dataclass(frozen=True)
class Motion:
    """A validated scene bake: the real carrier and the sheet solved from it."""

    drive: list[tuple[float, float, float, float]]  # root rows: x, y, z, roll (rad)
    surface: list[list[tuple[float, float, float]]]  # points rows: ROWS * COLS (x, y, z)
    signature: str
    socket: tuple[float, float, float]
    fps: int
    parameters: dict

    @property
    def frames(self) -> int:
        return len(self.drive)

    def limit(self, frames: int) -> Motion:
        return Motion(
            self.drive[:frames],
            self.surface[:frames],
            self.signature,
            self.socket,
            self.fps,
            self.parameters,
        )


def load(path: Path, meta: dict) -> Motion:
    """Read ``scroll_motion.npz`` and fail closed unless it matches this rig's parchment binding."""
    bind = meta.get("parchment")
    if not isinstance(bind, dict):
        raise ValueError("angles.json has no v7 parchment binding (stage the v7 watch binding)")
    if tuple(bind.get("socket", ())) != wl.PAPER_SOCKET_HEAD or bind.get("driver") != "nine_skull":
        raise ValueError("Cranial mount required")
    path = Path(path)
    shape, root = read_npy(path, "root")
    pshape, points = read_npy(path, "points")
    sshape, socket = read_npy(path, "socket")
    _, fps = read_npy(path, "fps")
    _, parameters = read_npy(path, "parameters")
    _, signature = read_npy(path, "rig")
    if (
        sshape != (3,)
        or tuple(socket) != wl.PAPER_SOCKET_HEAD
        or fps != [FPS]
        or json.loads(parameters) != ns.PARAMS
    ):
        raise ValueError("Rebake for this physical setup")
    if not isinstance(signature, str) or not SIGNATURE.match(signature):
        raise ValueError("Missing or malformed rig signature (scroll_motion.npz 'rig')")
    if len(shape) != 2 or shape[1] != 4 or shape[0] < 1:
        raise ValueError(f"Invalid carrier shape {shape}")
    frames = shape[0]
    if pshape != (frames, ns.ROWS, ns.COLS, 3):
        raise ValueError(f"Invalid sheet shape {pshape} for {frames} frames")
    if not all(math.isfinite(v) for v in root) or not all(math.isfinite(v) for v in points):
        raise ValueError("Invalid sheet (non-finite)")
    drive = [tuple(root[i * 4 : i * 4 + 4]) for i in range(frames)]
    row = ns.ROWS * ns.COLS * 3
    surface = []
    for f in range(frames):
        block = points[f * row : (f + 1) * row]
        surface.append([tuple(block[i : i + 3]) for i in range(0, row, 3)])
    for f, d in enumerate(drive):  # the bridge row's centre cell rides the carrier exactly
        pin = surface[f][4]
        if max(abs(d[k] - pin[k]) for k in range(3)) > PIN_TOLERANCE:
            raise ValueError(f"Invalid sheet (frame {f} is not pinned to the carrier)")
    return Motion(drive, surface, signature, wl.PAPER_SOCKET_HEAD, FPS, ns.PARAMS)


def skull_channels(drive, socket_y: float | None = None):
    """Skull channels from a scroll-v7 *scene* bake (``scroll_sim.carrier`` convention).

    ``scroll_sim.carrier`` stores the skull-root roll about the anchor ``ORIGIN`` as the pure
    Blender roll (centred near 0 deg, **no** view roll in it) and the socket at
    ``x = cx - sy sin(roll)``, ``y = cy + sy cos(roll)`` (1,000 paint px per unit, +y down), where
    ``(cx, cy)`` is the anchor's displacement from frame 0. So ``tilt`` (deg, image sense) is the
    baked roll as is: the clearance rig adds ``VIEW_DEGREES`` itself (``Rig.view``); subtracting it
    here would shift every roll by +10.5 deg. ``hover`` (px, + up) and ``lateral`` (px, + right)
    are the anchor's displacement from frame 0. Nothing is clamped.

    Not for ``nine_scroll.carrier`` output (roll = VIEW_DEGREES + tilt, socket rotated about the
    paint-frame anchor): use ``skull_channels_engine`` for that.

    ``socket_y`` overrides the socket's y (default ``PAPER_SOCKET_HEAD[1]``).
    """
    sy = wl.PAPER_SOCKET_HEAD[1] if socket_y is None else socket_y
    centre = [(x + sy * math.sin(r), y - sy * math.cos(r)) for x, y, _z, r in drive]
    c0 = centre[0]
    tilt = [math.degrees(d[3]) for d in drive]
    hover = [-1000.0 * (c[1] - c0[1]) for c in centre]
    lateral = [1000.0 * (c[0] - c0[0]) for c in centre]
    return tilt, hover, lateral


def skull_channels_engine(drive):
    """Invert ``nine_scroll.carrier`` (``roll = radians(VIEW_DEGREES + tilt)``).

    Separate from ``skull_channels`` on purpose: the engine carrier is view-shifted, the scene
    bake is not. ``tilt`` is the roll minus the view roll; ``hover`` / ``lateral`` are whatever the
    rigid roll does not explain (frame 0 is the reference pose).
    """
    tilt = [math.degrees(d[3]) - wl.VIEW_DEGREES for d in drive]
    rigid = [ns.socket_px(t, 0.0) for t in tilt]
    x0, y0 = drive[0][0], drive[0][1]
    hover, lateral = [], []
    for d, (rx, ry) in zip(drive, rigid, strict=True):
        lateral.append(rigid[0][0] + 1000.0 * (d[0] - x0) - rx)
        hover.append(-(rigid[0][1] + 1000.0 * (d[1] - y0) - ry))
    return tilt, hover, lateral

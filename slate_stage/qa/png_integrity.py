"""Pure-stdlib PNG integrity gate: signature, chunk lengths, every CRC, IHDR/IDAT/IEND framing.

Frames pulled back from render workers can be truncated or bit-flipped in transit; this walks the
file structure (no decoding, no Pillow, no bpy) and fails closed with a structured reason. It
checks framing and CRCs only: IDAT payloads are not inflated and IHDR depth/colour type are not
vetted, so a pass means "structurally intact", not "decodable".

    python -m slate_stage.qa.png_integrity DIR [--width W --height H --expected-frames N] [--json]

Exit codes: 0 pass, 1 corrupt / missing / mismatch, 2 usage or bad input.
"""

from __future__ import annotations

import argparse
import json
import re
import struct
import sys
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path

SIGNATURE = b"\x89PNG\r\n\x1a\n"
FRAME_RE = re.compile(r"preview(\d{4})\.png", re.ASCII)
_CHUNK = 1 << 20
_MAX_LEN = 0x7FFFFFFF  # PNG spec: chunk length is a 31-bit unsigned integer


@dataclass(frozen=True)
class PngResult:
    ok: bool
    width: int = 0
    height: int = 0
    error: str = ""


@dataclass
class SequenceResult:
    ok: bool
    frames: int = 0
    width: int = 0
    height: int = 0
    errors: list[dict[str, str]] = field(default_factory=list)

    def first_error(self) -> str:
        e = self.errors[0] if self.errors else None
        return f"{e['frame']}: {e['reason']}" if e else ""


def _fail(reason: str) -> PngResult:
    return PngResult(False, error=reason)


def verify_png(path: Path | str, expected: tuple[int, int] | None = None) -> PngResult:
    """Verify one PNG's framing and CRCs (not pixel data). Returns the failure reason."""
    p = Path(path)
    try:
        if p.is_symlink() or not p.is_file():
            return _fail("not a regular file")
        with p.open("rb") as f:
            return _walk(f, p.stat().st_size, expected)
    except OSError as exc:
        return _fail(f"unreadable: {exc.strerror or type(exc).__name__}")


def _walk(f, size: int, expected: tuple[int, int] | None) -> PngResult:
    if f.read(8) != SIGNATURE:
        return _fail("bad PNG signature")
    pos, index = 8, 0
    width = height = 0
    saw_idat = False
    while True:
        head = f.read(8)
        if len(head) < 8:
            return _fail(
                "truncated: missing IEND" if not head else f"truncated chunk header at {pos}"
            )
        length, ctype = struct.unpack(">I4s", head)
        label = ctype.decode("latin-1")
        if length > _MAX_LEN or pos + 12 + length > size:
            return _fail(f"truncated: chunk {label} at {pos} runs past end of file")
        if index == 0 and ctype != b"IHDR":
            return _fail("IHDR is not the first chunk")
        crc = zlib.crc32(ctype)
        left, first = length, b""
        while left:
            buf = f.read(min(left, _CHUNK))
            if not buf:
                return _fail(f"truncated: chunk {label} at {pos}")
            if not first:
                first = buf
            crc = zlib.crc32(buf, crc)
            left -= len(buf)
        tail = f.read(4)
        if len(tail) < 4:
            return _fail(f"truncated: chunk {label} at {pos} has no CRC")
        if struct.unpack(">I", tail)[0] != crc & 0xFFFFFFFF:
            return _fail(f"CRC mismatch in {label} chunk at offset {pos}")
        if ctype == b"IHDR":
            if index != 0 or length != 13:
                return _fail("malformed IHDR")
            width, height = struct.unpack(">II", first[:8])
            if width <= 0 or height <= 0:
                return _fail(f"invalid dimensions {width}x{height}")
            if expected is not None and (width, height) != tuple(expected):
                return _fail(f"dimensions {width}x{height}, expected {expected[0]}x{expected[1]}")
        elif ctype == b"IDAT":
            saw_idat = True
        elif ctype == b"IEND":
            if length != 0:
                return _fail("IEND chunk has data")
            if f.read(1):
                return _fail("trailing bytes after IEND")
            if not saw_idat:
                return _fail("no IDAT chunk")
            return PngResult(True, width, height)
        pos += 12 + length
        index += 1


def verify_png_sequence(
    d: Path | str,
    expected_frames: int | None = None,
    size: tuple[int, int] | None = None,
) -> SequenceResult:
    """Verify every ``previewNNNN.png`` in ``d``: contiguous 1..N, one size, all CRCs valid."""
    root = Path(d)
    res = SequenceResult(False)
    if root.is_symlink() or not root.is_dir():
        res.errors.append({"frame": str(root.name), "reason": "not a directory"})
        return res
    found: dict[int, Path] = {}
    for p in sorted(root.iterdir()):
        if not p.name.startswith("preview"):
            continue
        m = FRAME_RE.fullmatch(p.name)
        if not m:
            res.errors.append({"frame": p.name, "reason": "non-canonical frame name"})
            continue
        found[int(m.group(1))] = p
    n = expected_frames if expected_frames is not None else len(found)
    if n < 1:
        res.errors.append({"frame": "-", "reason": "no frames"})
    for i in range(1, n + 1):
        if i not in found:
            res.errors.append({"frame": f"preview{i:04d}.png", "reason": "missing frame"})
    for i in sorted(set(found) - set(range(1, n + 1))):
        res.errors.append({"frame": found[i].name, "reason": f"unexpected frame beyond {n}"})
    dims: tuple[int, int] | None = tuple(size) if size else None
    for i in range(1, n + 1):
        p = found.get(i)
        if p is None:
            continue
        r = verify_png(p, dims)
        if not r.ok:
            res.errors.append({"frame": p.name, "reason": r.error})
            continue
        dims = dims or (r.width, r.height)  # first good frame fixes the size for the rest
        res.frames += 1
    if dims:
        res.width, res.height = dims
    res.ok = not res.errors
    return res


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="slate_stage.qa.png_integrity", description=__doc__)
    ap.add_argument("dir", type=Path)
    ap.add_argument("--width", type=int)
    ap.add_argument("--height", type=int)
    ap.add_argument("--expected-frames", type=int)
    ap.add_argument("--json", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> int:
    try:
        args = _parser().parse_args(argv)
    except SystemExit as exc:
        return 2 if exc.code else 0
    if (args.width is None) != (args.height is None):
        print("png_integrity: --width and --height go together", file=sys.stderr)
        return 2
    if (args.width is not None and (args.width < 1 or args.height < 1)) or (
        args.expected_frames is not None and args.expected_frames < 1
    ):
        print("png_integrity: sizes and frame counts must be positive", file=sys.stderr)
        return 2
    if not args.dir.is_dir():
        print(f"png_integrity: {args.dir} is not a directory", file=sys.stderr)
        return 2
    size = (args.width, args.height) if args.width is not None else None
    res = verify_png_sequence(args.dir, args.expected_frames, size)
    if args.json:
        print(json.dumps(asdict(res)))
    elif res.ok:
        print(f"ok: {res.frames} frames {res.width}x{res.height}")
    else:
        for e in res.errors:
            print(f"{e['frame']}: {e['reason']}", file=sys.stderr)
    return 0 if res.ok else 1


if __name__ == "__main__":
    sys.exit(main())

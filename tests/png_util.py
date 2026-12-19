"""Synthetic, structurally valid PNG bytes (stdlib only) for tests."""

from __future__ import annotations

import struct
import zlib


def chunk(ctype: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", zlib.crc32(ctype + data))


def make_png(width: int = 4, height: int = 4, seed: int = 0) -> bytes:
    """Valid 8-bit grayscale PNG; ``seed`` varies the pixels so frames hash differently."""
    raw = b"".join(
        b"\x00" + bytes([(seed + x + y) % 256 for x in range(width)]) for y in range(height)
    )
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )

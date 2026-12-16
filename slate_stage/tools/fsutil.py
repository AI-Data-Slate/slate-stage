"""Small filesystem helpers shared by the build tools."""

from __future__ import annotations

import contextlib
import os
import uuid
from pathlib import Path


def atomic_write_text(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` without ever following a symlink at the leaf.

    The data goes to a fresh sibling (``O_EXCL``) and is moved over ``path`` with ``os.replace``,
    which swaps the directory entry itself: a symlink squatting on ``path`` is replaced, its
    target is untouched. A directory at ``path`` is refused.
    """
    path = Path(path)
    if path.is_dir() and not path.is_symlink():
        raise IsADirectoryError(f"{path} is a directory")
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise

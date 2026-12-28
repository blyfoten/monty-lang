"""Append-only hot log: one checksummed frame per committed transaction.

A frame is ``magic, len(ops), len(blob), crc32`` followed by the JSON operations and raw bytes
(vectors, traces). A frame cut short by a crash was never acknowledged and is ignored on replay.
"""

from __future__ import annotations

import json
import mmap
import os
import struct
import zlib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from monty_lang.storage.metadata import StorageCorruptionError

_HEADER = struct.Struct("<4sIII")
_MAGIC = b"MHOT"
Op = list[Any]


class HotLog:
    """The open tail of the log. ``sync`` makes every commit durable before it returns."""

    def __init__(self, path: Path, *, sync: bool) -> None:
        self.path, self.sync = path, sync
        self._fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_APPEND, 0o644)
        self.size = os.fstat(self._fd).st_size

    def append(self, ops: list[Op], blob: bytes) -> int:
        """Commit one frame and return where its blob starts in the file."""
        text = json.dumps(ops, separators=(",", ":"), ensure_ascii=False).encode()
        crc = zlib.crc32(blob, zlib.crc32(text))
        frame = b"".join((_HEADER.pack(_MAGIC, len(text), len(blob), crc), text, blob))
        try:
            written = 0
            while written < len(frame):
                written += os.write(self._fd, memoryview(frame)[written:])
            if self.sync:
                os.fdatasync(self._fd)
        except BaseException:
            os.ftruncate(self._fd, self.size)  # never leave a partial frame before a later one
            raise
        start = self.size + _HEADER.size + len(text)
        self.size += len(frame)
        return start

    def truncate(self, size: int) -> None:
        os.ftruncate(self._fd, size)
        self.size = size

    def close(self) -> None:
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1


def read_frames(path: Path) -> Iterator[tuple[list[Op], int, mmap.mmap | bytes, int]]:
    """Yield ``(ops, file offset of the blob, file bytes, end of frame)`` for each whole frame."""
    with path.open("rb") as f:
        total = os.fstat(f.fileno()).st_size
        data = mmap.mmap(f.fileno(), total, access=mmap.ACCESS_READ) if total else b""
    at = 0
    while at + _HEADER.size <= total:
        magic, n_ops, n_blob, crc = _HEADER.unpack_from(data, at)
        start = at + _HEADER.size
        end = start + n_ops + n_blob
        whole = magic == _MAGIC and end <= total
        if not whole or zlib.crc32(memoryview(data)[start:end]) != crc:
            torn = (magic == _MAGIC and end >= total) or not any(data[at:])
            if torn:
                return
            raise StorageCorruptionError(f"Damaged frame at byte {at} of '{path}'.")
        yield json.loads(data[start : start + n_ops]), start + n_ops, data, end
        at = end

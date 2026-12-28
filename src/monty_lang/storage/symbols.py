"""Flat memory-mapped symbol tables: ``int32 id <-> UTF-8 label``.

Three files per table: a UTF-8 blob, ``uint32`` offsets, and the IDs in label order. The order gives
exact and prefix lookup by binary search, so opening a table reads nothing. IDs are dense, a label
never changes, and new labels are appended; a deleted label is only dropped from the order.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt

from monty_lang.storage.metadata import StorageError
from monty_lang.storage.quantized_memmap import open_readonly_array

_U32 = np.dtype("<u4")
_I32 = np.dtype("<i4")
_U8 = np.dtype("u1")


class SymbolTable:
    """Read-only view of one table."""

    def __init__(
        self, blob: npt.NDArray[np.uint8], offsets: npt.NDArray[np.uint32], order: npt.NDArray[np.int32]
    ) -> None:
        self.blob, self.offsets, self.order = blob, offsets, order
        # Scalar access through a memoryview is several times faster than through NumPy.
        self._blob, self._off, self._ord = memoryview(blob), memoryview(offsets), memoryview(order)

    @classmethod
    def empty(cls) -> SymbolTable:
        return cls(np.empty(0, _U8), np.zeros(1, _U32), np.empty(0, _I32))

    @classmethod
    def open(cls, directory: Path, stem: str, count: int, live: int) -> SymbolTable:
        offsets = open_readonly_array(directory / f"{stem}_offsets.u32.mmap", _U32, (count + 1,))
        return cls(
            open_readonly_array(directory / f"{stem}.utf8.mmap", _U8, (int(offsets[-1]),)),
            offsets,
            open_readonly_array(directory / f"{stem}_order.i32.mmap", _I32, (live,)),
        )

    def __len__(self) -> int:
        return len(self._off) - 1

    def raw(self, index: int) -> bytes:
        return bytes(self._blob[self._off[index] : self._off[index + 1]])

    def text(self, index: int) -> str:
        return self.raw(index).decode()

    def _at(self, position: int) -> bytes:
        return self.raw(self._ord[position])

    def find(self, label: bytes) -> list[int]:
        """IDs whose label is exactly ``label`` (several only in alias tables)."""
        places = range(len(self._ord))
        pos = bisect_left(places, label, key=self._at)
        out = []
        while pos < len(places) and self._at(pos) == label:
            out.append(self._ord[pos])
            pos += 1
        return out

    def with_prefix(self, prefix: bytes, limit: int) -> list[int]:
        places = range(len(self._ord))
        pos = bisect_left(places, prefix, key=self._at)
        out = []
        while pos < len(places) and len(out) < limit and self._at(pos).startswith(prefix):
            out.append(self._ord[pos])
            pos += 1
        return out

    def containing(self, needle: bytes, limit: int) -> list[int]:
        """IDs whose label contains ``needle``, by scanning the blob."""
        data, out, start = self.blob.tobytes() if needle else b"", [], 0
        while len(out) < limit and (at := data.find(needle, start)) >= 0:
            index = bisect_right(self._off, at) - 1
            end = self._off[index + 1]
            if at + len(needle) <= end:
                out.append(index)
                start = end
            else:  # the match ran across two neighboring labels
                start = at + 1
            if not needle:
                break
        return out

    def write_merged(
        self, directory: Path, stem: str, new: Sequence[bytes], dropped: npt.NDArray[np.int64]
    ) -> tuple[int, int]:
        """Write this table plus appended ``new`` labels; returns ``(count, live)``."""
        base = len(self)
        lengths = np.fromiter((len(b) for b in new), dtype=np.int64, count=len(new))
        ends = int(self.offsets[-1]) + np.cumsum(lengths)
        if ends.size and ends[-1] >= 1 << 32:
            raise StorageError(f"Symbol table '{stem}' would exceed 4 GB of text.")
        with (directory / f"{stem}.utf8.mmap").open("wb") as f:
            f.write(self._blob)
            f.write(b"".join(new))
        with (directory / f"{stem}_offsets.u32.mmap").open("wb") as f:
            f.write(self._off)
            f.write(ends.astype(_U32).tobytes())

        fresh = sorted(range(len(new)), key=new.__getitem__)
        if len(new) * 8 < self.order.size:
            places = range(self.order.size)
            spots = [bisect_right(places, new[i], key=self._at) for i in fresh]
            order = np.insert(
                np.asarray(self.order), np.array(spots, dtype=np.int64), np.array(fresh, _I32) + base
            )
        elif self.order.size:
            labels = [self.raw(i) for i in range(base)] + list(new)
            every = np.concatenate([self.order, np.arange(base, base + len(new))]).tolist()
            order = np.array(sorted(every, key=labels.__getitem__), dtype=_I32)
        else:
            order = np.array(fresh, dtype=_I32) + base
        if dropped.size:
            order = order[~np.isin(order, dropped)]
        (directory / f"{stem}_order.i32.mmap").write_bytes(order.astype(_I32).tobytes())
        return base + len(new), int(order.size)

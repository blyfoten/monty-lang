"""Verbatim traces: small byte strings keyed by ``(concept, role)`` in one flat mapped blob.

Cognition never reads them. They hold the exact words a teacher used, so that Broca can quote them,
and the few tactile corrections of concepts that needed one. Bulk ingestion writes none by default.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import numpy.typing as npt

from monty_lang.storage.quantized_memmap import open_readonly_array

_I64 = np.dtype("<i8")


class TraceTable:
    """Read-only sorted keys, offsets, and bytes."""

    def __init__(
        self, keys: npt.NDArray[np.int64], offsets: npt.NDArray[np.int64], blob: npt.NDArray[np.uint8]
    ) -> None:
        self.keys, self.offsets, self.blob = keys, offsets, blob

    @classmethod
    def empty(cls) -> TraceTable:
        return cls(np.empty(0, _I64), np.zeros(1, _I64), np.empty(0, np.uint8))

    @classmethod
    def open(cls, directory: Path, count: int) -> TraceTable:
        offsets = open_readonly_array(directory / "trace_offsets.i64.mmap", _I64, (count + 1,))
        return cls(
            open_readonly_array(directory / "trace_keys.i64.mmap", _I64, (count,)),
            offsets,
            open_readonly_array(directory / "trace.bytes.mmap", np.dtype("u1"), (int(offsets[-1]),)),
        )

    def between(self, low: int, high: int) -> dict[int, bytes]:
        """Traces with ``low <= key < high``."""
        lo, hi = np.searchsorted(self.keys, [low, high])
        return {
            int(self.keys[i]): self.blob[self.offsets[i] : self.offsets[i + 1]].tobytes()
            for i in range(lo, hi)
        }

    def write_merged(self, directory: Path, changes: Mapping[int, bytes | None]) -> int:
        """Write this table with ``changes`` applied (``None`` deletes); returns the row count."""
        keys, lengths = [], []
        with (directory / "trace.bytes.mmap").open("wb") as f:

            def copy(lo: int, hi: int) -> None:
                if lo < hi:
                    f.write(self.blob[self.offsets[lo] : self.offsets[hi]].data)
                    keys.append(np.asarray(self.keys[lo:hi]))
                    lengths.append(np.diff(self.offsets[lo : hi + 1]))

            done = 0
            for key in sorted(changes):
                at = int(np.searchsorted(self.keys, key))
                copy(done, at)
                done = at + int(at < self.keys.size and self.keys[at] == key)
                value = changes[key]
                if value is not None:
                    f.write(value)
                    keys.append(np.array([key]))
                    lengths.append(np.array([len(value)]))
            copy(done, self.keys.size)
        every = np.concatenate([np.empty(0, _I64), *keys]).astype(_I64)
        offsets = np.zeros(every.size + 1, dtype=_I64)
        np.cumsum(np.concatenate([np.empty(0, _I64), *lengths]), out=offsets[1:])
        every.tofile(directory / "trace_keys.i64.mmap")
        offsets.tofile(directory / "trace_offsets.i64.mmap")
        return int(every.size)

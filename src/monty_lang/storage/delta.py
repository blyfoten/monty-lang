"""In-memory delta buffer: the newest vectors, searched exactly alongside the base segment.

Not thread-safe on its own; ``CorticalStore`` guards mutation and snapshots with a lock. Slots are
append-only, so a snapshot's array views stay valid while later writes land after them. Rolled-back
slots are voided rather than reused for the same reason.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import numpy.typing as npt

_VOID = -1  # key of a rolled-back slot


class DeltaView(NamedTuple):
    """Consistent view of the live delta rows at one moment."""

    keys: npt.NDArray[np.int64]
    units: npt.NDArray[np.float32]
    norms: npt.NDArray[np.float32]
    live: npt.NDArray[np.bool_]


class DeltaBuffer:
    """Append-only slots; rewriting or deleting a key retires its previous slot."""

    def __init__(self, dim: int, capacity: int = 256) -> None:
        self.count = 0
        self._keys = np.empty(capacity, dtype=np.int64)
        self._units = np.zeros((capacity, dim), dtype=np.float32)
        self._norms = np.zeros(capacity, dtype=np.float32)
        self._live = np.zeros(capacity, dtype=np.bool_)
        self._slot_of: dict[int, int] = {}
        # (key, slot, previous live slot) for each change in the open transaction
        self._undo: list[tuple[int, int, int | None]] = []

    @classmethod
    def from_rows(
        cls,
        keys: npt.NDArray[np.int64],
        units: npt.NDArray[np.float32],
        norms: npt.NDArray[np.float32],
        live: npt.NDArray[np.bool_],
    ) -> DeltaBuffer:
        """Build a buffer from distinct keys in one go (used on open)."""
        out = cls(units.shape[1], max(256, keys.size))
        n = keys.size
        out._keys[:n], out._units[:n], out._norms[:n], out._live[:n] = keys, units, norms, live
        out._slot_of = {k: i for i, k in enumerate(keys.tolist()) if live[i]}
        out.count = n
        return out

    def slot(self, key: int) -> int | None:
        """Slot of the live row for ``key``."""
        return self._slot_of.get(key)

    def put(self, key: int, unit: npt.NDArray[np.float32], norm: float) -> None:
        slot = self._new_slot(key)
        self._units[slot] = unit
        self._norms[slot] = norm
        self._live[slot] = True
        self._slot_of[key] = slot

    def delete(self, key: int) -> None:
        """Record a tombstone, so compaction knows the key changed after its cut."""
        self._new_slot(key)
        self._slot_of.pop(key, None)

    def _new_slot(self, key: int) -> int:
        if self.count == self._keys.size:
            self._grow()
        old = self._slot_of.get(key)
        if old is not None:
            self._live[old] = False
        slot = self.count
        self._undo.append((key, slot, old))
        self._keys[slot] = key
        self._live[slot] = False
        self.count += 1
        return slot

    def commit(self) -> None:
        """Make every change so far permanent."""
        self._undo.clear()

    def rollback(self) -> None:
        """Undo every change since the last commit."""
        for key, slot, old in reversed(self._undo):
            self._keys[slot] = _VOID
            self._live[slot] = False
            if old is None:
                self._slot_of.pop(key, None)
            else:
                self._slot_of[key] = old
                self._live[old] = True
        self._undo.clear()

    def _grow(self) -> None:
        # Older snapshots keep the old arrays alive, so copy instead of resizing in place.
        n = self.count
        self._keys = np.concatenate([self._keys, np.empty(n, dtype=np.int64)])
        self._units = np.concatenate([self._units, np.zeros_like(self._units)])
        self._norms = np.concatenate([self._norms, np.zeros(n, dtype=np.float32)])
        self._live = np.concatenate([self._live, np.zeros(n, dtype=np.bool_)])

    def view(self) -> DeltaView:
        n = self.count
        return DeltaView(self._keys[:n], self._units[:n], self._norms[:n], self._live[:n].copy())

    def touched_since(self, slot: int) -> npt.NDArray[np.int64]:
        """Every key written or deleted at or after ``slot``."""
        keys = np.unique(self._keys[slot : self.count])
        return keys[keys != _VOID]

    def tail(self, slot: int) -> DeltaBuffer:
        """New buffer holding only what happened at or after ``slot``."""
        out = DeltaBuffer(self._units.shape[1], max(256, self.count - slot))
        for i in range(slot, self.count):
            key = int(self._keys[i])
            if key == _VOID:
                continue
            if self._live[i]:
                out.put(key, self._units[i], float(self._norms[i]))
            else:
                out.delete(key)
        out.commit()
        return out

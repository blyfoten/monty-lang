"""Native signed cortical synapses: memory-mapped CSR matrices with a small hot overlay.

``W`` is stored twice, by source (``out``, for forward prediction ``W @ s``) and by target (``in``,
for top-down apical activation ``W.T @ s``). Each synapse has a target, a weight (how often it was
reinforced), and a polarity. ``W_pos`` and ``W_neg`` are the two polarity classes of one matrix, and
activation travels in two matching channels:

    pos' = W_pos @ pos + W_neg @ neg        neg' = W_neg @ pos + W_pos @ neg

so a double inhibition arrives as excitation, and both channels being active at one column is a
real conflict between causes.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from monty_lang.storage.quantized_memmap import open_readonly_array

Ints = npt.NDArray[np.int64]
Floats = npt.NDArray[np.float64]

_FIELDS: tuple[tuple[str, np.dtype[Any]], ...] = (
    ("indices.i32", np.dtype("<i4")),
    ("weights.f32", np.dtype("<f4")),
    ("polarity.i8", np.dtype("i1")),
    ("relation.i32", np.dtype("<i4")),
    ("context.i32", np.dtype("<i4")),
)
_INDPTR = np.dtype("<i8")


class Synapse(NamedTuple):
    """One stored synapse. ``relation`` and ``context`` are IDs in the tag symbol table."""

    polarity: int
    weight: float
    relation: int
    context: int


class _Side(NamedTuple):
    """One CSR orientation."""

    indptr: npt.NDArray[np.int64]
    indices: npt.NDArray[np.int32]
    weights: npt.NDArray[np.float32]
    polarity: npt.NDArray[np.int8]
    relation: npt.NDArray[np.int32]
    context: npt.NDArray[np.int32]

    def bounds(self, row: int) -> tuple[int, int]:
        if row + 1 >= self.indptr.size:
            return 0, 0
        return int(self.indptr[row]), int(self.indptr[row + 1])

    def synapse(self, slot: int) -> Synapse:
        return Synapse(
            int(self.polarity[slot]), float(self.weights[slot]),
            int(self.relation[slot]), int(self.context[slot]),
        )


class SynapseBase(NamedTuple):
    """The immutable matrix of one segment, in both orientations."""

    out: _Side
    into: _Side

    @classmethod
    def empty(cls) -> SynapseBase:
        side = _Side(np.zeros(1, _INDPTR), *(np.empty(0, d) for _, d in _FIELDS))
        return cls(side, side)

    @classmethod
    def open(cls, directory: Path, stem: str, nodes: int, count: int) -> SynapseBase:
        return cls(*(
            _Side(
                open_readonly_array(directory / f"{stem}_{side}_indptr.i64.mmap", _INDPTR, (nodes + 1,)),
                *(
                    open_readonly_array(directory / f"{stem}_{side}_{name}.mmap", dtype, (count,))
                    for name, dtype in _FIELDS
                ),
            )
            for side in ("out", "in")
        ))


class SynapseOverlay:
    """Changes since the last compaction. ``None`` marks a removed synapse."""

    def __init__(self) -> None:
        self.edges: dict[tuple[int, int], Synapse | None] = {}
        self.out: dict[int, dict[int, bool]] = {}
        self.into: dict[int, dict[int, bool]] = {}


class Synapses:
    """Base matrix plus overlay, read as one signed sparse matrix."""

    def __init__(self, base: SynapseBase, overlay: SynapseOverlay) -> None:
        self.base, self.overlay = base, overlay

    # -- single synapses -----------------------------------------------------------------------

    def get(self, source: int, target: int) -> Synapse | None:
        if (source, target) in self.overlay.edges:
            return self.overlay.edges[source, target]
        lo, hi = self.base.out.bounds(source)
        at = lo + int(np.searchsorted(self.base.out.indices[lo:hi], target))
        if at < hi and self.base.out.indices[at] == target:
            return self.base.out.synapse(at)
        return None

    def neighbors(self, node: int, *, backward: bool = False) -> list[tuple[int, Synapse]]:
        """Targets of ``node`` (or its sources) with their synapses."""
        side = self.base.into if backward else self.base.out
        hot = (self.overlay.into if backward else self.overlay.out).get(node) or {}
        lo, hi = side.bounds(node)
        found = [(int(side.indices[i]), side.synapse(i)) for i in range(lo, hi)]
        found = [(other, syn) for other, syn in found if other not in hot]
        for other in list(hot):
            syn = self.overlay.edges.get((other, node) if backward else (node, other))
            if syn is not None:
                found.append((other, syn))
        return found

    def __iter__(self) -> Iterator[tuple[int, int, Synapse]]:
        sources, targets, *_ = self.triplets(self.base.out)
        changed = dict(self.overlay.edges)
        for slot, pair in enumerate(zip(sources.tolist(), targets.tolist(), strict=True)):
            if pair not in changed:
                yield (*pair, self.base.out.synapse(slot))
        for (source, target), syn in changed.items():
            if syn is not None:
                yield source, target, syn

    def pairs(self, relation: int) -> tuple[Ints, Ints]:
        """Sources and targets of every synapse whose relation tag is ``relation``."""
        side = self.base.out
        rows, targets, *_ = self.triplets(side)
        chosen = np.flatnonzero(np.asarray(side.relation) == relation)
        rows, targets = rows[chosen], targets[chosen]
        changed = list(self.overlay.edges.items())
        if not changed:
            return rows, targets
        stale = np.array([s << 32 | t for (s, t), _ in changed], dtype=np.int64)
        keep = ~np.isin(rows << 32 | targets, stale)
        fresh = [pair for pair, syn in changed if syn is not None and syn.relation == relation]
        extra = np.array(fresh, dtype=np.int64).reshape(-1, 2)
        return (
            np.concatenate([rows[keep], extra[:, 0]]), np.concatenate([targets[keep], extra[:, 1]])
        )

    @staticmethod
    def triplets(side: _Side) -> tuple[Ints, Ints, npt.NDArray[np.int8], npt.NDArray[np.float32]]:
        rows = np.repeat(np.arange(side.indptr.size - 1), np.diff(side.indptr))
        return rows, side.indices.astype(np.int64), side.polarity, side.weights

    # -- spreading activation ------------------------------------------------------------------

    def gather(
        self,
        nodes: Ints,
        *,
        backward: bool = False,
        exclude_relations: frozenset[int] | None = None,
    ) -> tuple[Ints, Ints, npt.NDArray[np.int8], npt.NDArray[np.float32]]:
        """Synapses leaving ``nodes``: ``(position in nodes, other end, polarity, weight)``."""
        side = self.base.into if backward else self.base.out
        rows = side.indptr.size - 1
        inside = np.flatnonzero(nodes < rows)
        starts = side.indptr[nodes[inside]]
        counts = side.indptr[nodes[inside] + 1] - starts
        owners = np.repeat(inside, counts)
        slots = np.repeat(starts - (np.cumsum(counts) - counts), counts) + np.arange(owners.size)
        others = side.indices[slots].astype(np.int64)
        polarity, weights = side.polarity[slots], side.weights[slots]
        if exclude_relations:
            rels = side.relation[slots]
            keep_r = ~np.isin(rels, list(exclude_relations))
            owners, others, polarity, weights = owners[keep_r], others[keep_r], polarity[keep_r], weights[keep_r]
        hot = self.overlay.into if backward else self.overlay.out
        if not hot:
            return owners, others, polarity, weights
        stale, extra = [], []
        for position, node in enumerate(nodes.tolist()):
            for other in list(hot.get(node) or ()):
                stale.append(position << 32 | other)
                syn = self.overlay.edges.get((other, node) if backward else (node, other))
                if syn is not None and (not exclude_relations or syn.relation not in exclude_relations):
                    extra.append((position, other, syn.polarity, syn.weight))
        if stale:
            keep = ~np.isin(owners << 32 | others, stale)
            owners, others, polarity, weights = owners[keep], others[keep], polarity[keep], weights[keep]
        if extra:
            cols = list(zip(*extra, strict=True))
            owners = np.concatenate([owners, np.array(cols[0], dtype=np.int64)])
            others = np.concatenate([others, np.array(cols[1], dtype=np.int64)])
            polarity = np.concatenate([polarity, np.array(cols[2], dtype=np.int8)])
            weights = np.concatenate([weights, np.array(cols[3], dtype=np.float32)])
        return owners, others, polarity, weights

    def propagate(
        self,
        nodes: Ints,
        pos: Floats,
        neg: Floats,
        *,
        backward: bool = False,
        exclude_relations: frozenset[int] | None = None,
    ) -> tuple[Ints, Floats, Floats]:
        """One step of ``W @ s`` (``W.T @ s`` if ``backward``) on a sparse two-channel state."""
        return self.step(
            nodes, pos, neg, backward=backward, exclude_relations=exclude_relations
        )[:3]

    def step(
        self,
        nodes: Ints,
        pos: Floats,
        neg: Floats,
        *,
        backward: bool = False,
        exclude_relations: frozenset[int] | None = None,
    ) -> tuple[Ints, Floats, Floats, Ints]:
        """Like :meth:`propagate`, plus which of ``nodes`` drove each reached node the most."""
        owners, others, polarity, weights = self.gather(
            nodes, backward=backward, exclude_relations=exclude_relations
        )
        # Reinforcement saturates, so activation always shrinks with distance.
        gain = weights / (weights + 1.0)
        same = polarity > 0
        carry_pos = np.where(same, pos[owners], neg[owners]) * gain
        carry_neg = np.where(same, neg[owners], pos[owners]) * gain
        reached, slot = np.unique(others, return_inverse=True)
        out_pos = np.bincount(slot, carry_pos, reached.size)
        out_neg = np.bincount(slot, carry_neg, reached.size)
        winning = np.where((out_pos >= out_neg)[slot], carry_pos, carry_neg)
        order = np.lexsort((-winning, slot))
        firsts = order[np.searchsorted(slot[order], np.arange(reached.size))]
        return reached, out_pos, out_neg, owners[firsts]

    def matrices(self, nodes: int) -> tuple[Any, Any]:
        """``(W_pos, W_neg)`` as SciPy CSR matrices (row = source), copied into RAM."""
        from scipy import sparse

        rows = [(s, t, syn.polarity, syn.weight) for s, t, syn in self]
        cols = list(zip(*rows, strict=True)) if rows else [(), (), (), ()]
        src, dst = np.array(cols[0], dtype=np.int64), np.array(cols[1], dtype=np.int64)
        sign, weight = np.array(cols[2], dtype=np.int64), np.array(cols[3], dtype=np.float64)
        pos, neg = (
            sparse.csr_matrix((weight[keep], (src[keep], dst[keep])), shape=(nodes, nodes))
            for keep in (sign > 0, sign < 0)
        )
        return pos, neg

    # -- compaction ----------------------------------------------------------------------------

    def write_merged(self, directory: Path, stem: str, nodes: int) -> int:
        """Write base and overlay as one new matrix; returns the number of synapses."""
        side = self.base.out
        sources, targets, polarity, weights = self.triplets(side)
        columns: list[npt.NDArray[Any]] = [
            sources, targets, weights, polarity, side.relation, side.context,
        ]
        changed = self.overlay.edges
        if changed:
            stale = np.array([s << 32 | t for s, t in changed], dtype=np.int64)
            keep = ~np.isin(sources << 32 | targets, stale)
            fresh = [(s, t, v.weight, v.polarity, v.relation, v.context)
                     for (s, t), v in changed.items() if v is not None]
            extra = list(zip(*fresh, strict=True)) if fresh else [()] * 6
            columns = [
                np.concatenate([np.asarray(old)[keep], np.array(new, dtype=old.dtype)])
                for old, new in zip(columns, extra, strict=True)
            ]
        for name, rows, others in (("out", 0, 1), ("in", 1, 0)):
            order = np.lexsort((columns[others], columns[rows]))
            indptr = np.zeros(nodes + 1, dtype=_INDPTR)
            np.cumsum(np.bincount(columns[rows], minlength=nodes), out=indptr[1:])
            indptr.tofile(directory / f"{stem}_{name}_indptr.i64.mmap")
            data = [columns[others], *columns[2:]]
            for (field, dtype), column in zip(_FIELDS, data, strict=True):
                column[order].astype(dtype).tofile(directory / f"{stem}_{name}_{field}.mmap")
        return int(columns[0].size)

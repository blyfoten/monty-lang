"""Memory-mapped relation-grouped typed sparse adjacency (Stage 2).

Follows Astra Sections 3.3 & 9.3: instead of allocating R dense CSR row-pointer arrays, each
node owns a contiguous span of (relation, flags, start, count) groups sorted by ascending
relation ID, and each group slices a contiguous span of (dst, weight, support) edges sorted
by (descending weight, descending support, ascending dst).

Both forward (out) and inverse (in) indexes are stored in immutable segments, giving
O(log R_u + k) typed movement in either direction with sub-10 ms cold mmap open and zero SQL.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Callable, Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any, Literal, NamedTuple

import numpy as np
import numpy.typing as npt

from monty_lang.storage.quantized_memmap import open_readonly_array

GROUP_DTYPE = np.dtype([
    ("relation", "<u2"),
    ("flags", "<u2"),
    ("start", "<u4"),
    ("count", "<u4"),
])

EDGE_DTYPE = np.dtype([
    ("dst", "<u4"),
    ("weight", "<i2"),
    ("support", "<u2"),
])

_OFFSET_DTYPE = np.dtype("<u8")
_FLAGS_DTYPE = np.dtype("<u2")
_WEIGHT_SCALE = 32767.0
_MAX_SUPPORT = 65535
MAX_RELATION_ID = 65535


# Trust in many typed edges, ``(source, relation, target) -> [0, 1]``; NaN where nothing is known.
ConfidenceLookup = Callable[
    [npt.ArrayLike, npt.ArrayLike, npt.ArrayLike], npt.NDArray[np.float32]
]


def check_relation_id(relation: Any) -> int:
    """Return ``relation`` as an int, or raise unless it fits the persisted uint16 field."""
    value = operator.index(relation)
    if isinstance(relation, bool) or not 0 <= value <= MAX_RELATION_ID:
        raise ValueError(f"Typed relation ID {relation!r} is outside [0, {MAX_RELATION_ID}].")
    return value


def encode_weight(weight: float) -> int:
    clamped = max(-1.0, min(1.0, float(weight)))
    return round(clamped * _WEIGHT_SCALE)


def decode_weight(raw: int) -> float:
    return float(raw) / _WEIGHT_SCALE


class TypedNeighbor(NamedTuple):
    """One typed neighbor returned by move or move_inv."""

    dst: int
    relation: int
    weight: float
    support: int
    flags: int = 0


class TypedEdge(NamedTuple):
    """Hot overlay payload for one (src, relation, dst) typed synapse."""

    weight: float
    support: int = 1
    flags: int = 0


def _limit(count: int, top_k: int | None) -> int:
    """How many of ``count`` edges to return; never negative, which would slice other groups."""
    return count if top_k is None else max(0, min(count, top_k))


class TypedAdjacency(NamedTuple):
    """One direction (out or in) of a relation-grouped mmap adjacency table."""

    node_offsets: npt.NDArray[np.uint64]
    groups: npt.NDArray[Any]
    edges: npt.NDArray[Any]
    # Present only when some group mixes flags; otherwise a group's flags hold for all its edges.
    edge_flags: npt.NDArray[np.uint16] | None = None

    @classmethod
    def empty(cls) -> TypedAdjacency:
        return cls(
            np.zeros(1, dtype=_OFFSET_DTYPE),
            np.empty(0, dtype=GROUP_DTYPE),
            np.empty(0, dtype=EDGE_DTYPE),
        )

    @classmethod
    def open(
        cls,
        directory: Path,
        stem: str,
        nodes: int,
        num_groups: int,
        num_edges: int,
    ) -> TypedAdjacency:
        flags = directory / f"{stem}_edge_flags.u16.mmap"
        return cls(
            open_readonly_array(
                directory / f"{stem}_node_offsets.u64.mmap", _OFFSET_DTYPE, (nodes + 1,)
            ),
            open_readonly_array(directory / f"{stem}_groups.mmap", GROUP_DTYPE, (num_groups,)),
            open_readonly_array(directory / f"{stem}_edges.mmap", EDGE_DTYPE, (num_edges,)),
            open_readonly_array(flags, _FLAGS_DTYPE, (num_edges,)) if flags.exists() else None,
        )

    @property
    def num_nodes(self) -> int:
        return max(0, int(self.node_offsets.size) - 1)

    def _flags_at(self, slot: int, group_flags: int) -> int:
        return group_flags if self.edge_flags is None else int(self.edge_flags[slot])

    def _find_group(self, node: int, relation: int) -> tuple[int, int, int] | None:
        if not 0 <= node < self.num_nodes:
            return None
        lo = int(self.node_offsets[node])
        hi = int(self.node_offsets[node + 1])
        if lo >= hi:
            return None
        rels = self.groups["relation"][lo:hi]
        pos = int(np.searchsorted(rels, relation))
        if pos >= hi - lo or int(rels[pos]) != relation:
            return None
        grp = self.groups[lo + pos]
        return int(grp["start"]), int(grp["count"]), int(grp["flags"])

    def move_arrays(
        self, node: int, relation: int, *, top_k: int | None = None
    ) -> tuple[npt.NDArray[np.uint32], npt.NDArray[np.float32], npt.NDArray[np.uint16]]:
        """Fast NumPy slice for (dst, weight, support) of (node, relation)."""
        found = self._find_group(node, relation)
        if found is None:
            return (
                np.empty(0, dtype=np.uint32),
                np.empty(0, dtype=np.float32),
                np.empty(0, dtype=np.uint16),
            )
        start, count, _ = found
        take = _limit(count, top_k)
        sl = self.edges[start : start + take]
        return (
            np.asarray(sl["dst"], dtype=np.uint32),
            np.asarray(sl["weight"], dtype=np.float32) * np.float32(1.0 / _WEIGHT_SCALE),
            np.asarray(sl["support"], dtype=np.uint16),
        )

    def move(
        self,
        node: int,
        relation: int,
        *,
        top_k: int | None = 32,
        min_weight: float = 0.0,
    ) -> list[TypedNeighbor]:
        found = self._find_group(node, relation)
        if found is None:
            return []
        start, count, flags = found
        take = _limit(count, top_k)
        sl = self.edges[start : start + take]
        out: list[TypedNeighbor] = []
        for slot, row in enumerate(sl, start):
            w = decode_weight(int(row["weight"]))
            if w < min_weight:
                continue
            out.append(TypedNeighbor(
                int(row["dst"]), relation, w, int(row["support"]), self._flags_at(slot, flags)
            ))
        return out

    def get(self, node: int, relation: int, target: int) -> TypedNeighbor | None:
        found = self._find_group(node, relation)
        if found is None:
            return None
        start, count, flags = found
        sl = self.edges[start : start + count]
        matches = np.flatnonzero(sl["dst"] == target)
        if matches.size == 0:
            return None
        at = int(matches[0])
        row = sl[at]
        return TypedNeighbor(
            target, relation, decode_weight(int(row["weight"])), int(row["support"]),
            self._flags_at(start + at, flags),
        )

    def relations_of(self, node: int) -> list[tuple[int, int]]:
        """Return [(relation_id, edge_count), ...] for node."""
        if not 0 <= node < self.num_nodes:
            return []
        lo = int(self.node_offsets[node])
        hi = int(self.node_offsets[node + 1])
        if lo >= hi:
            return []
        sl = self.groups[lo:hi]
        return [(int(g["relation"]), int(g["count"])) for g in sl]

    def degree(self, node: int, relation: int) -> int:
        found = self._find_group(node, relation)
        return 0 if found is None else found[1]

    def iter_all(self) -> Iterator[tuple[int, int, int, int, int, int]]:
        """Yield (src, relation, dst, raw_weight, support, flags) for every edge."""
        for node in range(self.num_nodes):
            lo = int(self.node_offsets[node])
            hi = int(self.node_offsets[node + 1])
            for g_idx in range(lo, hi):
                grp = self.groups[g_idx]
                rel = int(grp["relation"])
                flags = int(grp["flags"])
                start = int(grp["start"])
                count = int(grp["count"])
                sl = self.edges[start : start + count]
                for slot, row in enumerate(sl, start):
                    yield (
                        node,
                        rel,
                        int(row["dst"]),
                        int(row["weight"]),
                        int(row["support"]),
                        self._flags_at(slot, flags),
                    )

    def to_arrays(
        self,
    ) -> tuple[
        npt.NDArray[np.uint32],
        npt.NDArray[np.uint16],
        npt.NDArray[np.uint32],
        npt.NDArray[np.int16],
        npt.NDArray[np.uint16],
        npt.NDArray[np.uint16],
    ]:
        """Vectorized expansion of all edges into parallel NumPy arrays."""
        n_edges = int(self.edges.size)
        if n_edges == 0 or self.groups.size == 0:
            return (
                np.empty(0, dtype=np.uint32),
                np.empty(0, dtype=np.uint16),
                np.empty(0, dtype=np.uint32),
                np.empty(0, dtype=np.int16),
                np.empty(0, dtype=np.uint16),
                np.empty(0, dtype=np.uint16),
            )
        group_counts = np.diff(self.node_offsets).astype(np.int64)
        group_nodes = np.repeat(np.arange(self.num_nodes, dtype=np.uint32), group_counts)
        edge_counts = self.groups["count"].astype(np.int64)
        src = np.repeat(group_nodes, edge_counts)
        rel = np.repeat(self.groups["relation"], edge_counts)
        flags = (
            np.repeat(self.groups["flags"], edge_counts)
            if self.edge_flags is None
            else np.asarray(self.edge_flags, dtype=np.uint16)
        )
        dst = np.asarray(self.edges["dst"], dtype=np.uint32)
        weight = np.asarray(self.edges["weight"], dtype=np.int16)
        support = np.asarray(self.edges["support"], dtype=np.uint16)
        return src, rel, dst, weight, support, flags


class TypedSynapseBase(NamedTuple):
    """Immutable forward and inverse relation-grouped typed adjacency."""

    out: TypedAdjacency
    into: TypedAdjacency

    @classmethod
    def empty(cls) -> TypedSynapseBase:
        return cls(TypedAdjacency.empty(), TypedAdjacency.empty())

    @classmethod
    def open(
        cls,
        directory: Path,
        stem: str,
        nodes: int,
        groups_out: int,
        groups_in: int,
        num_edges: int,
    ) -> TypedSynapseBase:
        return cls(
            TypedAdjacency.open(directory, f"{stem}_out", nodes, groups_out, num_edges),
            TypedAdjacency.open(directory, f"{stem}_in", nodes, groups_in, num_edges),
        )

    @property
    def num_edges(self) -> int:
        return int(self.out.edges.size)


class TypedSynapseOverlay:
    """Uncompacted typed synapse changes keyed by (src, relation, dst)."""

    def __init__(self) -> None:
        self.edges: dict[tuple[int, int, int], TypedEdge | None] = {}
        self.out_idx: dict[tuple[int, int], dict[int, bool]] = {}
        self.in_idx: dict[tuple[int, int], dict[int, bool]] = {}
        self.out_rels: dict[int, dict[int, bool]] = {}
        self.in_rels: dict[int, dict[int, bool]] = {}


def _write_direction(
    directory: Path,
    stem: str,
    nodes: int,
    src: npt.NDArray[np.uint32],
    rel: npt.NDArray[np.uint16],
    dst: npt.NDArray[np.uint32],
    weight: npt.NDArray[np.int16],
    support: npt.NDArray[np.uint16],
    flags: npt.NDArray[np.uint16],
) -> int:
    """Sort and write one direction relation-grouped mmap files; returns group count."""
    n_edges = int(src.size)
    if n_edges == 0:
        np.zeros(nodes + 1, dtype=_OFFSET_DTYPE).tofile(
            directory / f"{stem}_node_offsets.u64.mmap"
        )
        np.empty(0, dtype=GROUP_DTYPE).tofile(directory / f"{stem}_groups.mmap")
        np.empty(0, dtype=EDGE_DTYPE).tofile(directory / f"{stem}_edges.mmap")
        return 0

    # Sort by (src ASC, rel ASC, weight DESC, support DESC, dst ASC)
    order = np.lexsort((
        dst.astype(np.int64),
        -support.astype(np.int64),
        -weight.astype(np.int64),
        rel.astype(np.int64),
        src.astype(np.int64),
    ))
    s_src = src[order]
    s_rel = rel[order]
    s_dst = dst[order]
    s_weight = weight[order]
    s_support = support[order]
    s_flags = flags[order]

    changed = np.empty(n_edges, dtype=np.bool_)
    changed[0] = True
    changed[1:] = (s_src[1:] != s_src[:-1]) | (s_rel[1:] != s_rel[:-1])
    group_starts = np.flatnonzero(changed)
    n_groups = int(group_starts.size)
    group_ends = np.empty(n_groups, dtype=np.int64)
    group_ends[:-1] = group_starts[1:]
    group_ends[-1] = n_edges
    group_counts = group_ends - group_starts
    group_nodes = s_src[group_starts]

    node_offsets = np.zeros(nodes + 1, dtype=_OFFSET_DTYPE)
    np.cumsum(
        np.bincount(group_nodes.astype(np.int64), minlength=nodes).astype(_OFFSET_DTYPE),
        out=node_offsets[1:],
    )

    groups_arr = np.empty(n_groups, dtype=GROUP_DTYPE)
    groups_arr["relation"] = s_rel[group_starts]
    group_flags = np.bitwise_or.reduceat(s_flags, group_starts)
    groups_arr["flags"] = group_flags
    if np.any(np.repeat(group_flags, group_counts) != s_flags):
        s_flags.astype(_FLAGS_DTYPE).tofile(directory / f"{stem}_edge_flags.u16.mmap")
    groups_arr["start"] = group_starts.astype(np.uint32)
    groups_arr["count"] = group_counts.astype(np.uint32)

    edges_arr = np.empty(n_edges, dtype=EDGE_DTYPE)
    edges_arr["dst"] = s_dst
    edges_arr["weight"] = s_weight
    edges_arr["support"] = s_support

    node_offsets.tofile(directory / f"{stem}_node_offsets.u64.mmap")
    groups_arr.tofile(directory / f"{stem}_groups.mmap")
    edges_arr.tofile(directory / f"{stem}_edges.mmap")
    return n_groups


class TypedSynapses:
    """Unified read/traverse/compact view over immutable mmap base + hot overlay."""

    def __init__(self, base: TypedSynapseBase, overlay: TypedSynapseOverlay) -> None:
        self.base = base
        self.overlay = overlay

    def get(self, src: int, relation: int, dst: int) -> TypedNeighbor | None:
        key = (src, relation, dst)
        if key in self.overlay.edges:
            hot = self.overlay.edges[key]
            if hot is None:
                return None
            return TypedNeighbor(dst, relation, hot.weight, hot.support, hot.flags)
        return self.base.out.get(src, relation, dst)

    def _move_dir(
        self,
        node: int,
        relation: int,
        *,
        direction: Literal["out", "in"],
        top_k: int | None = 32,
        min_weight: float = 0.0,
        confidence: ConfidenceLookup | None = None,
        min_confidence: float = 0.0,
    ) -> list[TypedNeighbor]:
        """Neighbors of one group, best first.

        With ``confidence``, an edge that has evidence weighs what the evidence supports instead of
        its stored weight. ``min_confidence`` applies to that weight, and to the stored weight of
        edges without evidence.
        """
        if confidence is not None or min_confidence > 0.0:
            found = self._move_dir(
                node, relation, direction=direction, top_k=None, min_weight=-2.0
            )
            if confidence is not None and found:
                others = np.fromiter((n.dst for n in found), dtype=np.int64, count=len(found))
                ends = (node, others) if direction == "out" else (others, node)
                known = confidence(ends[0], relation, ends[1]).tolist()
                found = [
                    n if math.isnan(c) else n._replace(weight=c)
                    for n, c in zip(found, known, strict=True)
                ]
                found.sort(key=lambda n: (-n.weight, -n.support, n.dst))
            floor = max(min_weight, min_confidence) if min_confidence > 0.0 else min_weight
            found = [n for n in found if n.weight >= floor]
            return found[: _limit(len(found), top_k)]
        side = self.base.out if direction == "out" else self.base.into
        idx = self.overlay.out_idx if direction == "out" else self.overlay.in_idx
        hot_targets = idx.get((node, relation))
        if not hot_targets:
            return side.move(node, relation, top_k=top_k, min_weight=min_weight)

        merged: dict[int, TypedNeighbor] = {
            n.dst: n for n in side.move(node, relation, top_k=None, min_weight=-2.0)
        }
        for other in hot_targets:
            key = (node, relation, other) if direction == "out" else (other, relation, node)
            hot = self.overlay.edges.get(key)
            if hot is None:
                merged.pop(other, None)
            else:
                merged[other] = TypedNeighbor(other, relation, hot.weight, hot.support, hot.flags)
        items = [n for n in merged.values() if n.weight >= min_weight]
        items.sort(key=lambda n: (-n.weight, -n.support, n.dst))
        return items[: _limit(len(items), top_k)]

    def move(
        self,
        node: int,
        relation: int,
        *,
        top_k: int | None = 32,
        min_weight: float = 0.0,
        confidence: ConfidenceLookup | None = None,
        min_confidence: float = 0.0,
    ) -> list[TypedNeighbor]:
        """Forward typed movement: node --relation--> ?."""
        return self._move_dir(
            node, relation, direction="out", top_k=top_k, min_weight=min_weight,
            confidence=confidence, min_confidence=min_confidence,
        )

    def move_inv(
        self,
        node: int,
        relation: int,
        *,
        top_k: int | None = 32,
        min_weight: float = 0.0,
        confidence: ConfidenceLookup | None = None,
        min_confidence: float = 0.0,
    ) -> list[TypedNeighbor]:
        """Inverse typed movement: ? --relation--> node."""
        return self._move_dir(
            node, relation, direction="in", top_k=top_k, min_weight=min_weight,
            confidence=confidence, min_confidence=min_confidence,
        )

    def relations_of(
        self, node: int, *, direction: Literal["out", "in"] = "out"
    ) -> list[tuple[int, int]]:
        side = self.base.out if direction == "out" else self.base.into
        hot_rels = (
            self.overlay.out_rels if direction == "out" else self.overlay.in_rels
        ).get(node)
        if not hot_rels:
            return side.relations_of(node)
        counts = dict(side.relations_of(node))
        for rel in hot_rels:
            n = len(self._move_dir(node, rel, direction=direction, top_k=None, min_weight=-2.0))
            if n > 0:
                counts[rel] = n
            else:
                counts.pop(rel, None)
        return sorted(counts.items())

    def in_degree(self, node: int, relation: int) -> int:
        if (node, relation) in self.overlay.in_idx:
            return len(self.move_inv(node, relation, top_k=None, min_weight=-2.0))
        return self.base.into.degree(node, relation)

    def out_degree(self, node: int, relation: int) -> int:
        if (node, relation) in self.overlay.out_idx:
            return len(self.move(node, relation, top_k=None, min_weight=-2.0))
        return self.base.out.degree(node, relation)

    def beam_traverse(
        self,
        start_node: int,
        relations: Sequence[int],
        *,
        directions: Sequence[Literal["out", "in"]] | None = None,
        beam_width: int = 16,
        top_k_per_node: int = 32,
        min_weight: float = 0.0,
        confidence: ConfidenceLookup | None = None,
        min_confidence: float = 0.0,
    ) -> list[tuple[int, float, tuple[int, ...]]]:
        """Multi-hop typed beam traversal returning [(node, score, path), ...]."""
        if not relations:
            return [(start_node, 1.0, (start_node,))]
        dirs: Sequence[Literal["out", "in"]] = (
            directions if directions is not None else ["out"] * len(relations)
        )
        if len(dirs) != len(relations):
            raise ValueError("directions length must match relations length.")

        use_fast = not self.overlay.edges and confidence is None and min_confidence <= 0.0
        beam: list[tuple[int, float, tuple[int, ...]]] = [(start_node, 1.0, (start_node,))]

        for rel, direction in zip(relations, dirs, strict=True):
            next_best: dict[int, tuple[float, tuple[int, ...]]] = {}
            side = self.base.out if direction == "out" else self.base.into
            for cur_node, cur_score, path in beam:
                if use_fast:
                    dsts, weights, _ = side.move_arrays(cur_node, rel, top_k=top_k_per_node)
                    for i in range(dsts.size):
                        w = float(weights[i])
                        if w < min_weight:
                            continue
                        nxt = int(dsts[i])
                        if nxt in path:
                            continue
                        score = cur_score * max(w, 1e-4)
                        prev = next_best.get(nxt)
                        if prev is None or score > prev[0]:
                            next_best[nxt] = (score, (*path, nxt))
                else:
                    neighbors = self._move_dir(
                        cur_node,
                        rel,
                        direction=direction,
                        top_k=top_k_per_node,
                        min_weight=min_weight,
                        confidence=confidence,
                        min_confidence=min_confidence,
                    )
                    for n in neighbors:
                        if n.dst in path:
                            continue
                        score = cur_score * max(n.weight, 1e-4)
                        prev = next_best.get(n.dst)
                        if prev is None or score > prev[0]:
                            next_best[n.dst] = (score, (*path, n.dst))
            if not next_best:
                return []
            ranked = sorted(next_best.items(), key=lambda kv: (-kv[1][0], kv[0]))
            ranked = ranked[: _limit(len(ranked), beam_width)]
            beam = [(node, sc, p) for node, (sc, p) in ranked]
        return beam

    def score_candidates(
        self,
        source: int,
        relation: int,
        candidates: Iterable[int],
        *,
        direction: Literal["out", "in"] = "out",
        prior_weight: float = 0.05,
        confidence: ConfidenceLookup | None = None,
        min_confidence: float = 0.0,
    ) -> list[tuple[int, float]]:
        """Relation-conditioned score for each candidate: direct edge + small target-type prior.

        An edge below ``min_confidence`` counts as absent; its candidate keeps the prior.
        """
        cand_list = list(candidates)
        if not cand_list:
            return []
        direct: dict[int, float] = {}
        if not self.overlay.edges and confidence is None and min_confidence <= 0.0:
            side = self.base.out if direction == "out" else self.base.into
            dsts, weights, _ = side.move_arrays(source, relation, top_k=None)
            for i in range(dsts.size):
                direct[int(dsts[i])] = float(weights[i])
        else:
            for n in self._move_dir(
                source, relation, direction=direction, top_k=None, min_weight=-2.0,
                confidence=confidence, min_confidence=min_confidence,
            ):
                direct[n.dst] = n.weight

        scored: list[tuple[int, float]] = []
        for cid in cand_list:
            d = direct.get(cid, 0.0)
            deg = (
                self.in_degree(cid, relation)
                if direction == "out"
                else self.out_degree(cid, relation)
            )
            prior = math.log1p(deg) / 10.0 if deg > 0 else 0.0
            scored.append((cid, d + prior_weight * prior))
        scored.sort(key=lambda kv: (-kv[1], kv[0]))
        return scored

    def write_merged(self, directory: Path, stem: str, nodes: int) -> tuple[int, int, int]:
        """Merge base and overlay into new mmap files; returns (edges, groups_out, groups_in)."""
        src, rel, dst, weight, support, flags = self.base.out.to_arrays()
        changed = self.overlay.edges
        if changed:
            if src.size > 0:
                stale_set = set(changed.keys())
                keep = np.fromiter(
                    (
                        (int(s), int(r), int(d)) not in stale_set
                        for s, r, d in zip(src.tolist(), rel.tolist(), dst.tolist(), strict=True)
                    ),
                    dtype=np.bool_,
                    count=src.size,
                )
                src = src[keep]
                rel = rel[keep]
                dst = dst[keep]
                weight = weight[keep]
                support = support[keep]
                flags = flags[keep]
            fresh = [
                (
                    s,
                    check_relation_id(r),
                    d,
                    encode_weight(e.weight),
                    min(max(1, int(e.support)), _MAX_SUPPORT),
                    int(e.flags) & 0xFFFF,
                )
                for (s, r, d), e in changed.items()
                if e is not None and 0 <= s < nodes and 0 <= d < nodes
            ]
            if fresh:
                f_src, f_rel, f_dst, f_w, f_sup, f_flg = zip(*fresh, strict=True)
                src = np.concatenate([src, np.array(f_src, dtype=np.uint32)])
                rel = np.concatenate([rel, np.array(f_rel, dtype=np.uint16)])
                dst = np.concatenate([dst, np.array(f_dst, dtype=np.uint32)])
                weight = np.concatenate([weight, np.array(f_w, dtype=np.int16)])
                support = np.concatenate([support, np.array(f_sup, dtype=np.uint16)])
                flags = np.concatenate([flags, np.array(f_flg, dtype=np.uint16)])

        groups_out = _write_direction(
            directory, f"{stem}_out", nodes, src, rel, dst, weight, support, flags
        )
        groups_in = _write_direction(
            directory, f"{stem}_in", nodes, dst, rel, src, weight, support, flags
        )
        return int(src.size), groups_out, groups_in

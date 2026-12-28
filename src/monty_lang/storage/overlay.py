"""Hot state of a brain: every change since the last compaction, held in small dictionaries.

All dictionary changes go through :meth:`Overlay.put`, which remembers the previous value, so a
failed transaction is undone by replaying that journal backwards. Replaying the hot log on open
runs exactly the same :meth:`Overlay.apply` as a live write does.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from monty_lang.storage.hot_log import Op
from monty_lang.storage.segment import ROLE_BITS, Cortex
from monty_lang.storage.synapses import Synapse, SynapseOverlay, Synapses
from monty_lang.storage.typed_synapses import (
    TypedEdge,
    TypedSynapseOverlay,
    TypedSynapses,
)

NOVEL, LEVEL2, DEAD = 1, 2, 4
_ABSENT = object()


class Node(NamedTuple):
    """Per-concept scalars; ``family`` and ``kind`` are tag IDs."""

    family: int
    kind: int
    flags: int


class Overlay:
    """Mapped base tables of one segment plus the changes on top of them."""

    def __init__(self, base: Cortex) -> None:
        self.base = base
        self.labels: dict[int, str] = {}
        self.ids: dict[str, int] = {}
        self.tags: dict[int, str] = {}
        self.tag_ids: dict[str, int] = {}
        self.aliases: dict[str, dict[int, bool]] = {}
        self.nodes: dict[int, Node] = {}
        self.traces: dict[int, bytes | None] = {}
        # Where the newest vector of a key lies: (log number, file offset), None if deleted.
        self.vectors: dict[int, tuple[int, int] | None] = {}
        self.staged: dict[int, bool] = {}
        self._matrices = (SynapseOverlay(), SynapseOverlay())
        self.synapses = Synapses(base.synapses, self._matrices[0])
        self.hierarchy = Synapses(base.hierarchy, self._matrices[1])
        self._typed_overlay = TypedSynapseOverlay()
        self.typed_synapses = TypedSynapses(base.typed_synapses, self._typed_overlay)
        state = base.state
        self.typed_relations: dict[str, dict[str, Any]] = {
            str(k): dict(v) for k, v in state.get("typed_relations", {}).items()
        }
        self.typed_relation_ids: dict[str, int] = {
            str(v["label"]): int(k)
            for k, v in self.typed_relations.items()
            if "label" in v
        }
        self.roles: dict[str, int] = dict(state.get("roles", {}))
        self.trace_roles: dict[str, int] = dict(state.get("trace_roles", {}))
        self.meta: dict[str, Any] = dict(state.get("meta", {}))
        self.objects: dict[str, dict[str, Any]] = {
            kind: dict(entries) for kind, entries in state.get("objects", {}).items()
        }
        self.pending: dict[str, list[Any]] = dict(state.get("pending", {}))
        self.counts: dict[str, int] = {
            "concepts": 0,
            "novel": 0,
            "synapses": 0,
            "hierarchy": 0,
            "typed_synapses": 0,
            **state.get("counts", {}),
        }
        self.next_id = len(base.labels)
        self.next_tag = len(base.tags)
        self.changes = 0
        self._journal: list[tuple[dict[Any, Any], Any, Any]] = []
        self._mark = (self.next_id, self.next_tag, self.changes)

    # -- journal -------------------------------------------------------------------------------

    def put(self, target: dict[Any, Any], key: Any, value: Any) -> None:
        self._journal.append((target, key, target.get(key, _ABSENT)))
        target[key] = value

    def drop(self, target: dict[Any, Any], key: Any) -> None:
        if key in target:
            self._journal.append((target, key, target.pop(key)))

    def commit(self) -> None:
        self._journal.clear()
        self._mark = (self.next_id, self.next_tag, self.changes)

    def rollback(self) -> None:
        for target, key, old in reversed(self._journal):
            if old is _ABSENT:
                target.pop(key, None)
            else:
                target[key] = old
        self._journal.clear()
        self.next_id, self.next_tag, self.changes = self._mark

    def frozen(self) -> Overlay:
        """A copy whose dictionaries later writes will not touch, for a background merge."""
        out = Overlay(self.base)
        for name in ("labels", "tags", "nodes", "traces", "vectors", "roles", "trace_roles",
                     "meta", "pending", "counts"):
            setattr(out, name, dict(getattr(self, name)))
        out.aliases = {k: dict(v) for k, v in self.aliases.items()}
        out.objects = {k: dict(v) for k, v in self.objects.items()}
        for mine, theirs in zip(out._matrices, self._matrices, strict=True):
            mine.edges.update(theirs.edges)
        out._typed_overlay.edges.update(self._typed_overlay.edges)
        out.typed_relations = {k: dict(v) for k, v in self.typed_relations.items()}
        out.typed_relation_ids = dict(self.typed_relation_ids)
        out.next_id, out.next_tag = self.next_id, self.next_tag
        return out

    # -- lookups -------------------------------------------------------------------------------

    def node(self, concept: int) -> Node | None:
        """Scalars of a live concept."""
        node = self.nodes.get(concept)
        if node is None:
            columns = self.base.nodes
            if not 0 <= concept < columns.flags.size:
                return None
            node = Node(
                int(columns.family[concept]), int(columns.kind[concept]), int(columns.flags[concept])
            )
        return None if node.flags & DEAD else node

    def id_of(self, label: str) -> int | None:
        found = self.ids.get(label)
        if found is None:
            base = self.base.labels.find(label.encode())
            found = base[0] if base else None
        return None if found is None or self.node(found) is None else found

    def label_of(self, concept: int) -> str | None:
        if self.node(concept) is None:
            return None
        return self.labels.get(concept) or self.base.labels.text(concept)

    def tag(self, index: int) -> str:
        return self.tags[index] if index >= len(self.base.tags) else self.base.tags.text(index)

    def tag_id(self, text: str) -> int | None:
        found = self.tag_ids.get(text)
        if found is None:
            base = self.base.tags.find(text.encode())
            found = base[0] if base else None
        return found

    def alias_owners(self, alias: str) -> list[int]:
        owners = dict.fromkeys(self.aliases.get(alias, ()))
        for entry in self.base.aliases.find(alias.encode()):
            owners[int(self.base.alias_owner[entry])] = None
        return [i for i in owners if self.node(i) is not None]

    def flags(self) -> npt.NDArray[np.uint8]:
        """Flags of every concept ID, with ``DEAD`` where nothing lives."""
        out = np.concatenate(
            [self.base.nodes.flags, np.full(self.next_id - len(self.base.labels), DEAD, np.uint8)]
        )
        for concept, node in list(self.nodes.items()):
            if concept < out.size:
                out[concept] = node.flags
        return out

    def traces_of(self, concept: int) -> dict[int, bytes]:
        """``{trace role code: bytes}``."""
        low = concept << ROLE_BITS
        found: dict[int, bytes | None] = dict(self.base.traces.between(low, low + (1 << ROLE_BITS)))
        if self.traces:
            for code in list(self.trace_roles.values()):
                if low | code in self.traces:
                    found[low | code] = self.traces[low | code]
        return {key - low: value for key, value in found.items() if value is not None}

    def vector_keys(self, segment_keys: npt.NDArray[np.int64], concept: int) -> set[int]:
        """Every live vector key of one concept."""
        low = concept << ROLE_BITS
        lo, hi = np.searchsorted(segment_keys, [low, low + (1 << ROLE_BITS)])
        keys = set(segment_keys[lo:hi].tolist())
        for code in list(self.roles.values()):
            if low | code in self.vectors:
                keys.discard(low | code)
                if self.vectors[low | code] is not None:
                    keys.add(low | code)
        return keys

    # -- operations ----------------------------------------------------------------------------

    def apply(self, op: Op, blob: Any, log: int, offset: int) -> None:
        """Apply one logged operation. ``blob`` is the frame's bytes, at ``offset`` in the log."""
        self.changes += 1
        getattr(self, f"_op_{op[0]}")(op, blob, log, offset)

    def _op_new(self, op: Op, *_: Any) -> None:
        _, concept, label, family, kind, flags = op
        self.put(self.labels, concept, label)
        self.put(self.ids, label, concept)
        self.next_id = max(self.next_id, concept + 1)
        self._set_node(concept, None, Node(family, kind, flags))

    def _op_node(self, op: Op, *_: Any) -> None:
        self._set_node(op[1], self.node(op[1]), Node(*op[2:]))

    def _set_node(self, concept: int, old: Node | None, new: Node) -> None:
        for node, step in ((old, -1), (new, 1)):
            if node is not None and not node.flags & (DEAD | LEVEL2):
                self.put(self.counts, "concepts", self.counts["concepts"] + step)
                if node.flags & NOVEL:
                    self.put(self.counts, "novel", self.counts["novel"] + step)
        self.put(self.nodes, concept, new)

    def _op_tag(self, op: Op, *_: Any) -> None:
        self.put(self.tags, op[1], op[2])
        self.put(self.tag_ids, op[2], op[1])
        self.next_tag = max(self.next_tag, op[1] + 1)

    def _op_role(self, op: Op, *_: Any) -> None:
        self.put(self.roles if op[1] == "vector" else self.trace_roles, op[3], op[2])

    def _op_alias(self, op: Op, *_: Any) -> None:
        if op[1] not in self.aliases:
            self.put(self.aliases, op[1], {})
        self.put(self.aliases[op[1]], op[2], True)

    def _op_trace(self, op: Op, blob: Any, log: int, offset: int) -> None:
        _, key, start, length = op
        value = None if start is None else bytes(blob[start : start + length])
        self.put(self.traces, key, value)

    def _op_vec(self, op: Op, blob: Any, log: int, offset: int) -> None:
        """``[vec, staged, keys, start, row bytes]``; a start of ``None`` deletes the keys."""
        _, staged, keys, start, width = op
        for i, key in enumerate(keys):
            self.put(self.vectors, key, None if start is None else (log, offset + start + i * width))
            if staged:
                self.put(self.staged, key, True)
            else:
                self.drop(self.staged, key)

    def locate(self, op: Op, log: int, offset: int) -> None:
        """Point a just-committed ``vec`` operation at its final place in the log."""
        _, _, keys, start, width = op
        for i, key in enumerate(keys):
            self.vectors[key] = None if start is None else (log, offset + start + i * width)

    def _op_syn(self, op: Op, *_: Any) -> None:
        """``[syn, matrix, source, target, polarity, weight, relation, context]``."""
        self._set_synapse(op[1], op[2], op[3], Synapse(*op[4:]))

    def _op_unsyn(self, op: Op, *_: Any) -> None:
        self._set_synapse(op[1], op[2], op[3], None)

    def _set_synapse(self, matrix: int, source: int, target: int, new: Synapse | None) -> None:
        view = (self.synapses, self.hierarchy)[matrix]
        hot = self._matrices[matrix]
        name = ("synapses", "hierarchy")[matrix]
        change = int(new is not None) - int(view.get(source, target) is not None)
        if change:
            self.put(self.counts, name, self.counts[name] + change)
        self.put(hot.edges, (source, target), new)
        for side, node, other in ((hot.out, source, target), (hot.into, target, source)):
            if node not in side:
                self.put(side, node, {})
            self.put(side[node], other, True)

    def _op_tsyn(self, op: Op, *_: Any) -> None:
        """[tsyn, source, relation, target, weight, support, flags]."""
        self._set_typed_synapse(op[1], op[2], op[3], TypedEdge(op[4], op[5], op[6]))

    def _op_untsyn(self, op: Op, *_: Any) -> None:
        self._set_typed_synapse(op[1], op[2], op[3], None)

    def _set_typed_synapse(
        self, source: int, relation: int, target: int, new: TypedEdge | None
    ) -> None:
        hot = self._typed_overlay
        change = int(new is not None) - int(
            self.typed_synapses.get(source, relation, target) is not None
        )
        if change:
            self.put(self.counts, "typed_synapses", self.counts["typed_synapses"] + change)
        self.put(hot.edges, (source, relation, target), new)
        out_key = (source, relation)
        if out_key not in hot.out_idx:
            self.put(hot.out_idx, out_key, {})
        self.put(hot.out_idx[out_key], target, True)
        if source not in hot.out_rels:
            self.put(hot.out_rels, source, {})
        self.put(hot.out_rels[source], relation, True)
        in_key = (target, relation)
        if in_key not in hot.in_idx:
            self.put(hot.in_idx, in_key, {})
        self.put(hot.in_idx[in_key], source, True)
        if target not in hot.in_rels:
            self.put(hot.in_rels, target, {})
        self.put(hot.in_rels[target], relation, True)

    def _op_trel(self, op: Op, *_: Any) -> None:
        """[trel, rel_id, info_dict]."""
        _, rel_id, info = op
        self.put(self.typed_relations, str(rel_id), dict(info))
        if "label" in info:
            self.put(self.typed_relation_ids, str(info["label"]), int(rel_id))

    def _op_obj(self, op: Op, *_: Any) -> None:
        _, kind, key, payload = op
        if kind not in self.objects:
            self.put(self.objects, kind, {})
        if payload is None:
            self.drop(self.objects[kind], key)
        else:
            self.put(self.objects[kind], key, payload)

    def _op_meta(self, op: Op, *_: Any) -> None:
        self.put(self.meta, op[1], op[2])

    def _op_pend(self, op: Op, *_: Any) -> None:
        for row in op[1]:
            self.put(self.pending, "\t".join(row[:3]), row)

    def _op_unpend(self, *_: Any) -> None:
        for key in list(self.pending):
            self.drop(self.pending, key)

    def new_labels(self) -> Iterator[bytes]:
        for concept in range(len(self.base.labels), self.next_id):
            yield self.labels.get(concept, "").encode()

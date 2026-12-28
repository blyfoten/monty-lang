"""Dictionary-like views of a :class:`CorticalStore`. Reads decode, assignments write through."""

from __future__ import annotations

from collections.abc import Collection, Iterator, MutableMapping
from dataclasses import asdict, dataclass, field
from typing import Any

from monty_lang.storage import ConceptRecord, CorticalStore, EdgeRecord


@dataclass
class CausalEdge:
    """One signed causal synapse, decoded into labels."""

    source: str
    target: str
    relation: str
    polarity: int  # +1 (increases/triggers) or -1 (decreases/inhibits)
    evidence_text: str
    doc_id: str
    support_count: int = 1
    episodes: list[str] = field(default_factory=list)
    source_models: list[str] = field(default_factory=list)


@dataclass
class ContradictionEvent:
    """A claim that opposed a stored synapse and was quarantined instead of learned."""

    doc_id: str
    source: str
    target: str
    existing_relation: str
    existing_polarity: int
    incoming_relation: str
    incoming_polarity: int
    incoming_text: str


def to_edge(record: EdgeRecord) -> CausalEdge:
    return CausalEdge(**asdict(record))


class ConceptIds(Collection[str]):
    """Live, lazy collection of every concept label."""

    def __init__(self, store: CorticalStore) -> None:
        self._store = store

    def __len__(self) -> int:
        return len(self._store)

    def __contains__(self, cid: object) -> bool:
        return cid in self._store

    def __iter__(self) -> Iterator[str]:
        return self._store.iter_labels()

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Collection) and list(self) == list(other)

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        return f"<{len(self)} concepts in {self._store.path}>"


class LiveFacts(dict[str, str]):
    """A memory's facts. Copies (``asdict``, ``deepcopy``, pickling) are detached plain dicts."""

    def __init__(self, facts: Any = (), store: CorticalStore | None = None, cid: str = "") -> None:
        super().__init__(facts)
        self._store, self._cid = store, cid

    def __reduce__(self) -> tuple[Any, ...]:
        return dict, (dict(self),)

    def __setitem__(self, role: str, text: str) -> None:
        if self._store is not None:
            self._store.upsert(self._cid, facts={role: text})
        super().__setitem__(role, text)

    def setdefault(self, role: str, default: str = "") -> str:
        if role not in self:
            self[role] = default
        return self[role]

    def update(self, *args: Any, **kwargs: str) -> None:
        for role, text in dict(*args, **kwargs).items():
            self[role] = text


class LiveMemory(dict[str, Any]):
    """One concept as ``{"family", "is_novel", "facts", ...}``. Copies are detached."""

    def __init__(self, memory: Any = (), owner: Memories | None = None, cid: str = "") -> None:
        super().__init__(memory)
        self._owner, self._cid = owner, cid
        if owner is not None:
            super().__setitem__("facts", LiveFacts(self["facts"], owner.store, cid))

    def __reduce__(self) -> tuple[Any, ...]:
        return dict, (dict(self),)

    def __setitem__(self, key: str, value: Any) -> None:
        super().__setitem__(key, value)
        if self._owner is not None:
            self._owner[self._cid] = self
            if key == "facts":
                super().__setitem__("facts", LiveFacts(value, self._owner.store, self._cid))

    def setdefault(self, key: str, default: Any = None) -> Any:
        if key not in self:
            self[key] = default
        return self[key]

    def update(self, *args: Any, **kwargs: Any) -> None:
        for key, value in dict(*args, **kwargs).items():
            self[key] = value


class Memories(MutableMapping[str, dict[str, Any]]):
    """Every concept with its optional verbatim traces."""

    def __init__(self, store: CorticalStore) -> None:
        self.store = store

    def __getitem__(self, cid: str) -> dict[str, Any]:
        record = self.store.get(cid)
        if record is None:
            raise KeyError(cid)
        return LiveMemory(record.to_memory(), self, cid)

    def __setitem__(self, cid: str, memory: dict[str, Any]) -> None:
        extra = {k: v for k, v in memory.items() if k not in ("family", "is_novel", "facts")}
        self.store.upsert(
            cid, family=str(memory.get("family", "custom")), is_novel=bool(memory.get("is_novel", False)),
            facts=dict(memory.get("facts") or {}), replace_facts=True, extra=extra,
        )

    def __delitem__(self, cid: str) -> None:
        if not self.store.delete(cid):
            raise KeyError(cid)

    def __contains__(self, cid: object) -> bool:
        return cid in self.store

    def __len__(self) -> int:
        return len(self.store)

    def __iter__(self) -> Iterator[str]:
        return self.store.iter_labels()

    def setdefault(self, cid: str, default: dict[str, Any] | None = None) -> dict[str, Any]:
        if cid not in self:
            self[cid] = default or {}
        return self[cid]  # live, so that later edits are saved


class TextColumn(MutableMapping[str, str]):
    """One text attribute of every concept, viewed as ``{concept: text}``."""

    def __init__(self, store: CorticalStore, column: str) -> None:
        self._store, self._column = store, column

    def _read(self, record: ConceptRecord) -> str:
        return str(getattr(record, self._column))

    def __getitem__(self, cid: str) -> str:
        record = self._store.get(cid)
        if record is None:
            raise KeyError(cid)
        return self._read(record)

    def __setitem__(self, cid: str, text: str) -> None:
        self._store.upsert(cid, **{self._column: text})  # type: ignore[arg-type]

    def __delitem__(self, cid: str) -> None:
        raise TypeError("Delete the concept through CorticalStore.delete() instead.")

    def __contains__(self, cid: object) -> bool:
        return cid in self._store

    def __len__(self) -> int:
        return len(self._store)

    def __iter__(self) -> Iterator[str]:
        return self._store.iter_labels()

    def items(self) -> Any:
        return ((r.concept_id, self._read(r)) for r in self._store.iter_concepts())


class SynapseView(MutableMapping[tuple[str, str], CausalEdge]):
    """``W`` as ``{(source, target): edge}``. Reassign an edge after changing it to save it."""

    def __init__(self, store: CorticalStore) -> None:
        self._store = store

    def __getitem__(self, pair: tuple[str, str]) -> CausalEdge:
        record = self._store.get_edge(*pair)
        if record is None:
            raise KeyError(pair)
        return to_edge(record)

    def __setitem__(self, pair: tuple[str, str], edge: CausalEdge) -> None:
        if pair != (edge.source, edge.target):
            raise ValueError(f"Edge key {pair} does not match {(edge.source, edge.target)}.")
        self._store.put_edge(EdgeRecord(**asdict(edge)))

    def __delitem__(self, pair: tuple[str, str]) -> None:
        if not self._store.delete_edge(*pair):
            raise KeyError(pair)

    def __len__(self) -> int:
        return self._store.count("synapses")

    def __iter__(self) -> Iterator[tuple[str, str]]:
        return ((e.source, e.target) for e in self._store.iter_edges())

    def values(self) -> Any:
        return map(to_edge, self._store.iter_edges())

    def items(self) -> Any:
        return (((e.source, e.target), to_edge(e)) for e in self._store.iter_edges())


class ContradictionLog(list[ContradictionEvent]):
    """Quarantined claims; appending also saves the event."""

    def __init__(self, store: CorticalStore) -> None:
        self._store = store
        super().__init__(ContradictionEvent(**p) for _, p in store.objects("contradiction"))

    def append(self, event: ContradictionEvent) -> None:
        key = f"{event.doc_id}:{event.source}:{event.target}:{event.incoming_polarity:+d}"
        self._store.put_object("contradiction", key, asdict(event))
        super().append(event)

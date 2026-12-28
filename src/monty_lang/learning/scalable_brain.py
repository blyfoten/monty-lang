"""Large Monty brains on top of :class:`~monty_lang.storage.CorticalStore`.

The cortical columns stay exactly as they are in ``SparseSDRMontyAgent``, but they only hold a
small working set. Each clue retrieves its closest concepts from the store and pages their
vectors into the columns, which then score, vote, and accumulate evidence as usual. The knowledge
graph reads and writes SQLite through dictionary-like views, so nothing loads the whole brain.
"""

from __future__ import annotations

import io
import itertools
import json
import re
from collections.abc import Callable, Collection, Container, Iterator, MutableMapping
from contextlib import AbstractContextManager, nullcontext
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from monty_lang.envs.curriculum_500 import _slugify
from monty_lang.learning.cognitive_roles import (
    UNIVERSAL_TO_LEGACY,
    resolve_role_for_ltm,
)
from monty_lang.learning.knowledge_graph_lm import (
    CausalEdge,
    ConnectedMontyBrain,
    ContradictionEvent,
    ReadParagraphOutcome,
)
from monty_lang.learning.language_agent import HypothesisSnapshot
from monty_lang.learning.schema_induction import (
    Level2Schema,
    SchemaInductionEngine,
    SchemaInstance,
)
from monty_lang.learning.sparse_sdr_lm import SparseSDRMontyAgent
from monty_lang.llm_bridge.client import LLMBridge
from monty_lang.llm_bridge.config import LLMBridgeConfig
from monty_lang.storage import (
    DEFAULT_ROLE,
    ConceptRecord,
    CorticalStore,
    EdgeRecord,
    EncoderMetadata,
)
from monty_lang.storage.concept_db import token_key

_WORKING_SET = 64
_MAX_MENTION_WORDS = 10
_REM_EDGE_LIMIT = 5_000
_GRAPH_SUMMARY_LIMIT = 200
_DEFAULT_COLUMNS = {"num_lms": 3, "subspace_dim": 128, "sdr_size": 2048, "sdr_k": 24, "seed": 42}


def canonical_role(role: str) -> str:
    """One stored name per cognitive coordinate, so "identity" and "define" share vectors."""
    clean = role.strip().lower()
    return UNIVERSAL_TO_LEGACY.get(clean, clean)


def open_store_for(cfg: LLMBridgeConfig, path: str | Path, **kwargs: Any) -> CorticalStore:
    """Open a store for ``cfg``'s encoder, refusing vectors from any other space."""
    return CorticalStore.open(path, encoder=EncoderMetadata.from_bridge_config(cfg), **kwargs)


def save_column_state(
    store: CorticalStore,
    columns: dict[str, int],
    biases: list[dict[str, npt.NDArray[np.float32]]] | None = None,
) -> None:
    """Persist the column geometry (and NREM biases) that this brain's agents must use."""
    buf = io.BytesIO()
    arrays = {f"{i}|{role}": v for i, m in enumerate(biases or []) for role, v in m.items()}
    np.savez(buf, allow_pickle=False, **arrays)
    with store.transaction():
        store.db.set_meta("columns", json.dumps(columns))
        store.db.set_blob("column_biases", buf.getvalue())


class ConceptIds(Collection[str]):
    """Live, lazy view of every concept ID in a store."""

    def __init__(self, store: CorticalStore) -> None:
        self._store = store

    def __len__(self) -> int:
        return len(self._store)

    def __bool__(self) -> bool:
        return not self._store.db.is_empty()

    def __contains__(self, cid: object) -> bool:
        return cid in self._store

    def __iter__(self) -> Iterator[str]:
        return self._store.db.iter_cids()

    def __repr__(self) -> str:
        return f"<{len(self)} concepts in {self._store.path}>"


class ConceptAliases(Container[str]):
    """Unambiguous alternative names of stored concepts."""

    def __init__(self, store: CorticalStore) -> None:
        self._store = store

    def __contains__(self, alias: object) -> bool:
        return isinstance(alias, str) and self.resolve(alias) is not None

    def resolve(self, alias: str | None) -> str | None:
        return self._store.db.resolve_alias(alias) if alias else None


# ---------------------------------------------------------------------------
# Dictionary-like views used by the chat, the Playground, and the knowledge graph
# ---------------------------------------------------------------------------
class _LiveFacts(dict[str, str]):
    """A card's facts; assignments are written through to the store.

    Copies (``asdict``, ``deepcopy``, pickling) are detached: changing them saves nothing.
    """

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


class _LiveCard(dict[str, Any]):
    """One concept card; assignments are written through to the store. Copies are detached."""

    def __init__(self, card: Any = (), cards: StoreCards | None = None, cid: str = "") -> None:
        super().__init__(card)
        self._cards, self._cid = cards, cid
        if cards is not None:
            super().__setitem__("facts", _LiveFacts(self["facts"], cards.store, cid))

    def __reduce__(self) -> tuple[Any, ...]:
        return dict, (dict(self),)

    def __setitem__(self, key: str, value: Any) -> None:
        super().__setitem__(key, value)
        if self._cards is not None:
            self._cards[self._cid] = self
            if key == "facts":
                super().__setitem__("facts", _LiveFacts(value, self._cards.store, self._cid))

    def setdefault(self, key: str, default: Any = None) -> Any:
        if key not in self:
            self[key] = default
        return self[key]

    def update(self, *args: Any, **kwargs: Any) -> None:
        for key, value in dict(*args, **kwargs).items():
            self[key] = value


class StoreCards(MutableMapping[str, dict[str, Any]]):
    """``concept_cards`` backed by SQLite."""

    def __init__(self, store: CorticalStore) -> None:
        self.store = store

    def __getitem__(self, cid: str) -> dict[str, Any]:
        record = self.store.get(cid)
        if record is None:
            raise KeyError(cid)
        return _LiveCard(record.to_card(), self, cid)

    def __setitem__(self, cid: str, card: dict[str, Any]) -> None:
        extra = {k: v for k, v in card.items() if k not in ("family", "is_novel", "facts")}
        self.store.upsert(
            cid,
            family=str(card.get("family", "custom")),
            is_novel=bool(card.get("is_novel", False)),
            facts=dict(card.get("facts") or {}),
            replace_facts=True,
            extra=extra,
        )

    def __delitem__(self, cid: str) -> None:
        if not self.store.delete(cid):
            raise KeyError(cid)

    def __contains__(self, cid: object) -> bool:
        return cid in self.store

    def __len__(self) -> int:
        return len(self.store)

    def __iter__(self) -> Iterator[str]:
        return self.store.db.iter_cids()

    def setdefault(self, cid: str, default: dict[str, Any] | None = None) -> dict[str, Any]:
        if cid not in self:
            self[cid] = default or {}
        return self[cid]  # a live card, so that later edits are saved


class _StoreColumn(MutableMapping[str, str]):
    """One text column of the concepts table, viewed as ``{concept_id: text}``."""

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

    def __bool__(self) -> bool:
        return not self._store.db.is_empty()

    def __iter__(self) -> Iterator[str]:
        return self._store.db.iter_cids()

    def items(self) -> Any:
        return ((r.concept_id, self._read(r)) for r in self._store.db.iter_concepts())


def _to_edge(record: EdgeRecord) -> CausalEdge:
    return CausalEdge(**asdict(record))


class StoreEdges(MutableMapping[tuple[str, str], CausalEdge]):
    """Causal edges backed by SQLite. Reassign an edge after changing it to save the change."""

    def __init__(self, store: CorticalStore) -> None:
        self._db = store.db

    def __getitem__(self, pair: tuple[str, str]) -> CausalEdge:
        record = self._db.get_edge(*pair)
        if record is None:
            raise KeyError(pair)
        return _to_edge(record)

    def __setitem__(self, pair: tuple[str, str], edge: CausalEdge) -> None:
        if pair != (edge.source, edge.target):
            raise ValueError(f"Edge key {pair} does not match {(edge.source, edge.target)}.")
        self._db.put_edge(EdgeRecord(**asdict(edge)))

    def __delitem__(self, pair: tuple[str, str]) -> None:
        if not self._db.delete_edge(*pair):
            raise KeyError(pair)

    def __len__(self) -> int:
        return self._db.count("edges")

    def __iter__(self) -> Iterator[tuple[str, str]]:
        return ((e.source, e.target) for e in self._db.iter_edges())

    def values(self) -> Any:
        return map(_to_edge, self._db.iter_edges())

    def items(self) -> Any:
        return (((e.source, e.target), _to_edge(e)) for e in self._db.iter_edges())


class _ContradictionLog(list[ContradictionEvent]):
    """Quarantined claims; appending also saves the event."""

    def __init__(self, store: CorticalStore) -> None:
        self._db = store.db
        super().__init__(ContradictionEvent(**p) for _, p in self._db.objects("contradiction"))

    def append(self, event: ContradictionEvent) -> None:
        key = f"{event.doc_id}:{event.source}:{event.target}:{event.incoming_polarity:+d}"
        self._db.put_object("contradiction", key, asdict(event))
        super().append(event)


# ---------------------------------------------------------------------------
# Cortical columns with a paged working set
# ---------------------------------------------------------------------------
class ScalableMontyAgent(SparseSDRMontyAgent):
    """``SparseSDRMontyAgent`` whose long-term memory lives in a :class:`CorticalStore`.

    Every retrieval depends only on the store and the current episode: starting an episode empties
    the working set. NREM sibling planes are not built at this scale; sleep compacts the store.
    """

    def __init__(
        self, store: CorticalStore, bridge: LLMBridge, *, blend_updates: bool = False
    ) -> None:
        store.encoder.require_same_space(EncoderMetadata.from_bridge_config(bridge.config))
        columns = {**_DEFAULT_COLUMNS, **json.loads(store.db.get_meta("columns", "{}") or "{}")}
        # The working set is always scored in full; the store has already shortlisted it.
        super().__init__(bridge, candidate_k=1_000_000, **columns)
        self.store = store
        self.aliases = ConceptAliases(store)
        self.blend_updates = blend_updates
        self._mode = "eval"
        self._target: str | None = None
        self._episode_vecs: dict[str, npt.NDArray[np.float32]] = {}
        blob = store.db.get_blob("column_biases")
        if blob:
            with np.load(io.BytesIO(blob), allow_pickle=False) as arrays:
                for key in arrays.files:
                    index, role = key.split("|", 1)
                    self.lms[int(index)].role_mean_bias[role] = arrays[key]

    # -- identity ------------------------------------------------------------------------------

    @property
    def num_concepts(self) -> int:
        return len(self.store)

    @property
    def known_concepts(self) -> Collection[str]:  # type: ignore[override]
        return ConceptIds(self.store)

    # -- working set ---------------------------------------------------------------------------

    def _clear_working_set(self) -> None:
        for lm in self.lms:
            lm.id_to_name, lm.name_to_id = [], {}
            lm._roles, lm._edges = {}, {}
            lm.tactile_planes, lm.boundary_vecs = {}, {}

    def page_in(self, concept_ids: Collection[str]) -> None:
        """Load concepts from the store into the cortical columns."""
        lm0 = self.lms[0]
        wanted = [c for c in dict.fromkeys(concept_ids) if c not in lm0.name_to_id]
        stored = self.store.vectors_of(wanted)
        by_roles: dict[tuple[str, ...], list[str]] = {}
        for cid in wanted:
            if stored.get(cid):
                by_roles.setdefault(tuple(sorted(stored[cid])), []).append(cid)
        for roles, names in by_roles.items():
            mats = {r: np.stack([stored[c][r] for c in names]) for r in roles}
            super().ingest_batch(names, mats)
        d = self.subspace_dim
        for cid, index, role, kind, data in self.store.db.tactile_of(wanted):
            lm = self.lms[index]
            if cid not in lm.name_to_id:
                continue
            vec = np.frombuffer(data, dtype=np.float32)
            memory = lm.tactile_planes if kind == "plane" else lm.boundary_vecs
            item: Any = (vec[:d], vec[d:]) if kind == "plane" else vec
            memory.setdefault(lm.name_to_id[cid], {}).setdefault(role, []).append(item)

    def _save_tactile(self, cid: str) -> None:
        rows: list[tuple[int, str, str, bytes]] = []
        for index, lm in enumerate(self.lms):
            row = lm.name_to_id[cid]
            for role, planes in lm.tactile_planes.get(row, {}).items():
                rows += [
                    (index, role, "plane", np.concatenate(p).astype(np.float32).tobytes())
                    for p in planes
                ]
            for role, walls in lm.boundary_vecs.get(row, {}).items():
                rows += [(index, role, "wall", w.astype(np.float32).tobytes()) for w in walls]
        self.store.db.replace_tactile(cid, rows)

    # -- learning ------------------------------------------------------------------------------

    def _embed(self, text: str) -> npt.NDArray[np.float64]:
        assert self.bridge is not None
        return self.bridge.embed([text])[0]

    def ingest_batch(
        self,
        concept_names: list[str],
        role_embeddings: dict[str, npt.NDArray[np.float32]],
        *,
        edge_pairs: list[tuple[str, str]] | None = None,
    ) -> None:
        """Store concepts durably in one commit. Displacement edges are derived when paged in."""
        with self.store.transaction():
            for i, name in enumerate(concept_names):
                self.store.upsert(
                    name,
                    vectors={canonical_role(r): m[i] for r, m in role_embeddings.items()},
                )
        self._clear_working_set()

    def start_episode(self, *, mode: str = "eval", target_name: str | None = None) -> None:
        self._target = target_name
        self._episode_vecs = {}
        if mode == "eval":
            self._clear_working_set()
        super().start_episode(mode=mode, target_name=target_name)

    def end_episode(self) -> None:
        if self._mode != "train" or not self._target or not self._episode_vecs:
            return
        vectors = self._episode_vecs
        if self.blend_updates:
            old = self.store.vectors_of([self._target]).get(self._target, {})
            vectors = {r: v + old[r] if r in old else v for r, v in vectors.items()}
        self.store.upsert(self._target, vectors=vectors)
        self._episode_vecs = {}
        if self._target in self.lms[0].name_to_id:
            super().ingest_batch([self._target], {r: v[None, :] for r, v in vectors.items()})

    def step_text(
        self,
        role: str,
        text: str,
        *,
        embedding: npt.NDArray[np.float64] | npt.NDArray[np.float32] | None = None,
        use_sparse_index: bool = True,
    ) -> HypothesisSnapshot:
        vec = embedding if embedding is not None else self._embed(text)
        if self._mode == "train":
            self._episode_vecs[canonical_role(role)] = np.asarray(vec, dtype=np.float32)
            return self.inspect_hypotheses()
        return self.step_embedding(role, vec, use_sparse_index=use_sparse_index)

    def step_embedding(
        self,
        role: str,
        embedding: npt.NDArray[np.float64] | npt.NDArray[np.float32],
        *,
        use_sparse_index: bool = True,
    ) -> HypothesisSnapshot:
        stored = set(self.store.roles)
        slot = resolve_role_for_ltm(role, stored)
        if slot not in stored:
            slot = DEFAULT_ROLE  # nothing is stored for this facet; compare with definitions
        hits = self.store.search(embedding, top_k=_WORKING_SET, role=slot, trust_top=2)
        self.page_in([h.concept_id for h in hits])
        return super().step_embedding(slot, embedding, use_sparse_index=use_sparse_index)

    # -- claims and corrections ----------------------------------------------------------------

    def prediction_error(
        self,
        concept_id: str,
        role: str,
        text: str,
        *,
        embedding: npt.NDArray[np.float64] | npt.NDArray[np.float32] | None = None,
    ) -> float:
        self.page_in([concept_id])
        return super().prediction_error(concept_id, role, text, embedding=embedding)

    def score_claim(
        self,
        concept_id: str,
        role: str,
        claim_text: str,
        *,
        embedding: npt.NDArray[np.float64] | npt.NDArray[np.float32] | None = None,
    ) -> float:
        self.page_in([concept_id])
        return super().score_claim(concept_id, canonical_role(role), claim_text, embedding=embedding)

    def refine_from_feedback(
        self,
        concept_id: str,
        role: str,
        correction_text: str,
        *,
        accepted: bool,
        rejected_text: str | None = None,
    ) -> float:
        slot = canonical_role(role)
        correction = self._embed(correction_text)
        self.page_in([concept_id])
        # Columns learn through SparseSDRRelationalLM directly; only the raw vector is stored.
        err = super().refine_from_feedback(
            concept_id, slot, correction_text, accepted=accepted, rejected_text=rejected_text
        )
        with self.store.transaction():
            self.store.upsert(concept_id, vectors={slot: correction})
            self._save_tactile(concept_id)
        return err

    def record_tactile_wall(
        self,
        concept_id: str,
        role: str,
        wall_text: str,
        *,
        embedding: npt.NDArray[np.float64] | npt.NDArray[np.float32] | None = None,
    ) -> None:
        self.page_in([concept_id])
        if concept_id not in self.lms[0].name_to_id:
            return
        super().record_tactile_wall(
            concept_id, canonical_role(role), wall_text, embedding=embedding
        )
        self._save_tactile(concept_id)

    # -- telemetry, sleep, persistence ---------------------------------------------------------

    def get_cortical_xray(self) -> dict[str, Any]:
        xray = super().get_cortical_xray()
        total = len(self.store)
        for col in xray["columns"]:
            col["total_concepts"] = total
            checked = int(col.get("candidates_checked", 0))
            col["pruned_pct"] = round(100.0 * (1.0 - checked / max(total, 1)), 2)
        return xray

    def run_sparse_nrem(self, **_: Any) -> tuple[int, int, float]:
        """Consolidate recent memories into the base segment."""
        report = self.store.compact()
        return 0, 0, report.seconds if report else 0.0

    def save(self, path: str | Path) -> Path:
        """Writes are already durable; this makes an independent copy."""
        return self.store.snapshot_to(path)

    def load(self, path: str | Path) -> None:
        raise TypeError("Open a CorticalStore and build a new ScalableMontyAgent instead.")

    def clone_fork(self, *, bridge: LLMBridge | None = None) -> SparseSDRMontyAgent:
        raise TypeError("Store-backed brains cannot be forked in memory; use snapshot_to().")

    def merge_from(
        self, other: SparseSDRMontyAgent, *, run_nrem: bool = False
    ) -> dict[str, int | float]:
        raise TypeError("Migrate the other brain and ingest it instead of merging columns.")


# ---------------------------------------------------------------------------
# Knowledge graph
# ---------------------------------------------------------------------------
@dataclass
class _GraphSample:
    """Bounded in-memory slice of a large graph, in the shape schema mining expects."""

    concept_descs: dict[str, str]
    concept_types: dict[str, str]
    edges: dict[tuple[str, str], CausalEdge]
    schemas: dict[str, Level2Schema] = field(default_factory=dict)


def _schema_from_dict(data: dict[str, Any]) -> Level2Schema:
    return Level2Schema(
        **{
            **data,
            "invariant_anchors": {int(k): v for k, v in data["invariant_anchors"].items()},
            "instances": [SchemaInstance(**i) for i in data["instances"]],
        }
    )


class ScalableMontyBrain(ConnectedMontyBrain):
    """``ConnectedMontyBrain`` with an indexed, durable graph instead of in-memory dicts."""

    def __init__(self, store: CorticalStore, bridge: LLMBridge) -> None:
        self.store = store
        self.bridge = bridge
        self.agent = ScalableMontyAgent(  # type: ignore[assignment]
            store, bridge, blend_updates=True
        )
        self.num_lms = self.agent.num_lms
        self.seed = self.agent.seed
        self.subspace_dim = self.agent.subspace_dim
        self.concept_descs = _StoreColumn(store, "description")  # type: ignore[assignment]
        self.concept_types = _StoreColumn(store, "concept_type")  # type: ignore[assignment]
        self.edges = StoreEdges(store)  # type: ignore[assignment]
        self.schemas = {k: _schema_from_dict(p) for k, p in store.db.objects("schema")}
        self.quarantined_contradictions = _ContradictionLog(store)
        self.read_docs_log = []

    # -- indexed graph access ------------------------------------------------------------------

    def _outgoing(self) -> Callable[[str], list[CausalEdge]]:
        return self.edges_from

    def _incoming(self) -> Callable[[str], list[CausalEdge]]:
        return self.edges_to

    def edges_from(self, node: str) -> list[CausalEdge]:
        return [_to_edge(e) for e in self.store.db.edges_from(node)]

    def edges_to(self, node: str) -> list[CausalEdge]:
        return [_to_edge(e) for e in self.store.db.edges_to(node)]

    def opposing_edge(self, node: str) -> CausalEdge | None:
        record = self.store.db.opposing_edge(node)
        return _to_edge(record) if record else None

    @staticmethod
    def _phrases(text: str) -> set[str]:
        """Every run of up to ten words in ``text`` as a slug, with and without a plural "s"."""
        words = re.findall(r"[a-z0-9]+", text.lower())[:200]
        found = {
            "_".join(words[i:j])
            for i in range(len(words))
            for j in range(i + 1, min(i + _MAX_MENTION_WORDS, len(words)) + 1)
        }
        return found | {p[:-1] for p in found if len(p) > 3 and p.endswith("s")}

    def candidate_concepts(self, text: str) -> Collection[str]:
        """Concepts named in ``text``, contiguously or by all of their content words."""
        found = dict.fromkeys(self.store.db.ids_of(self._phrases(text)))
        words = token_key(text).split()
        if 2 <= len(words) <= 12:  # longer texts have too many combinations to be a noun phrase
            subsets = itertools.chain.from_iterable(
                itertools.combinations(words, n) for n in (2, 3, 4)
            )
            found.update(
                dict.fromkeys(self.store.db.cids_by_tokens(" ".join(s) for s in subsets))
            )
        return found.keys()

    def candidate_nodes(self, text: str) -> Collection[str]:
        """Discourse entities: multi-word concepts, and any concept with causal edges.

        A large corpus also defines everyday words ("change", "speed"); those are not topics.
        """
        phrases = self._phrases(text)
        named = {c for c in self.store.db.ids_of(phrases) if "_" in c}
        return named | self.store.db.edge_nodes(phrases)

    def _fusion_candidates(self, other: ConnectedMontyBrain) -> list[str]:
        found: dict[str, None] = {}
        for cid, desc in other.concept_descs.items():
            phrase = cid.replace("_", " ")
            found.update(dict.fromkeys(self.candidate_concepts(phrase)))
            vec = self.bridge.embed([f"{phrase}: {desc[:140]}"])[0]
            found.update((h.concept_id, None) for h in self.store.search(vec, top_k=8))
        return list(found)

    def _canonicalize_entity(self, raw_name: str, desc: str) -> str:
        """Same policy as the in-memory brain, using indexes instead of a scan."""
        slug = _slugify(raw_name)
        if slug in self.store:
            return slug
        alias = self.store.db.resolve_alias(slug)
        if alias is not None:
            return alias
        words = set(slug.split("_"))
        if len(words) >= 2:
            for cid in self.store.db.cids_by_tokens([token_key(slug)]):
                if set(cid.split("_")) == words:
                    return cid
        if self.store.db.is_empty():
            return slug
        vec = self.bridge.embed([f"{raw_name}: {desc}"])[0]
        for hit in self.store.search(vec, top_k=8, trust_top=1):
            cid = hit.concept_id
            contained = len(slug) >= 5 and len(cid) >= 5 and (slug in cid or cid in slug)
            if contained and self.agent.prediction_error(cid, "define", "", embedding=vec) < 0.28:
                return cid
        return slug

    def ground_concept(self, clue_text: str) -> tuple[str | None, float]:
        alias = self.store.db.resolve_alias(_slugify(clue_text))
        if alias is not None and _slugify(clue_text) not in self.store:
            return alias, 99.0
        return super().ground_concept(clue_text)

    # -- reading and sleeping ------------------------------------------------------------------

    def read_paragraph(
        self,
        text: str,
        *,
        doc_id: str = "doc",
        hint_triples: list[dict[str, Any]] | None = None,
        trust_hints: bool = False,
    ) -> ReadParagraphOutcome:
        # One commit per paragraph, unless reading waits on a remote model: that must not hold
        # the write lock.
        scope: AbstractContextManager[None] = (
            self.store.transaction() if self.bridge.config.is_offline else nullcontext()
        )
        with scope:
            return super().read_paragraph(
                text, doc_id=doc_id, hint_triples=hint_triples, trust_hints=trust_hints
            )

    def run_nrem_sleep(self) -> tuple[int, int]:
        self.agent.run_sparse_nrem()
        return 0, 0

    def run_rem_schema_mining(self) -> list[dict[str, Any]]:
        """Mine schemas from the best-supported edges, so REM cost does not grow with the graph."""
        edges = [_to_edge(e) for e in self.store.db.strongest_edges(_REM_EDGE_LIMIT)]
        nodes = list(dict.fromkeys(n for e in edges for n in (e.source, e.target)))
        records = self.store.db.concepts(nodes)
        sample = _GraphSample(
            {n: records[n].description if n in records else "" for n in nodes},
            {n: r.concept_type for n, r in records.items() if r.concept_type},
            {(e.source, e.target): e for e in edges},
            dict(self.schemas),
        )
        mined = SchemaInductionEngine(self.bridge).mine_schemas(sample)  # type: ignore[arg-type]
        self.schemas = sample.schemas
        with self.store.transaction():
            self.store.db.delete_objects("schema")
            for schema_id, schema in self.schemas.items():
                self.store.db.put_object("schema", schema_id, asdict(schema))
        return [s.to_summary_dict() for s in mined]

    def imprint_missing_concepts(self) -> int:
        missing = self.store.concepts_without_vectors()
        for cid in missing:
            self._imprint_identity(cid, self.concept_descs[cid])
        return len(missing)

    # -- reporting and persistence -------------------------------------------------------------

    def graph_summary(self) -> dict[str, Any]:
        """Totals plus the strongest part of the graph; a full dump would not fit in a page."""
        edges = self.store.db.strongest_edges(_GRAPH_SUMMARY_LIMIT)
        nodes = sorted({n for e in edges for n in (e.source, e.target)})
        if not nodes:
            nodes = list(itertools.islice(self.store.db.iter_cids(), _GRAPH_SUMMARY_LIMIT))
        records = self.store.db.concepts(nodes)
        total_nodes, total_edges = len(self.store), len(self.edges)
        return {
            "nodes": [
                {
                    "id": cid,
                    "type": records[cid].concept_type if cid in records else "",
                    "description": records[cid].description if cid in records else "",
                }
                for cid in nodes
            ],
            "edges": [asdict(e) for e in edges],
            "schemas": [s.to_summary_dict() for s in self.schemas.values()],
            "quarantined_contradictions": [
                asdict(c) for c in self.quarantined_contradictions[-_GRAPH_SUMMARY_LIMIT:]
            ],
            "total_nodes": total_nodes,
            "total_edges": total_edges,
            "truncated": len(nodes) < total_nodes or len(edges) < total_edges,
        }

    def save(self, path: str | Path) -> Path:
        """Writes are already durable; this makes an independent copy."""
        return self.store.snapshot_to(path)

    def load(self, path: str | Path) -> None:
        raise TypeError("Open a CorticalStore and build a new ScalableMontyBrain instead.")

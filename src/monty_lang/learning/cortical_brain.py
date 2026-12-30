"""The single Monty engine: voting cortical columns and signed synapses over one mapped store.

All long-term memory lives in a :class:`~monty_lang.storage.CorticalStore`. The columns in RAM are
only a working set. A small brain is resident in them completely; a large one pages in the few
concepts nearest to each clue, which then score, vote, and accumulate evidence as usual.

Recognition and learning are here, causal reasoning on ``W`` / ``W.T`` is in ``synaptic_reasoning``,
and Level-2 schemas are in ``schema_columns``.
"""

from __future__ import annotations

import itertools
import shutil
import time
import uuid
from collections.abc import Collection, Iterable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

from monty_lang.envs.sympy_verifier import PERTURBATION_UP_ROLE
from monty_lang.learning.active_inference import (
    ActiveEnvironment,
    ActiveInferenceConfig,
    ActiveInferenceEngine,
    PolicyName,
    RecognitionResult,
)
from monty_lang.learning.cognitive_roles import (
    UNIVERSAL_TO_LEGACY,
    resolve_role_for_ltm,
)
from monty_lang.learning.column_voting import (
    CalibratedColumnVoter,
    MultiModalObservation,
    VotingResult,
)
from monty_lang.learning.cortical_intent import (
    Finder,
    Mention,
    Token,
    WorkingMemory,
    intent_column,
    tokenize,
)
from monty_lang.learning.cortical_views import (
    CausalEdge,
    ConceptIds,
    ContradictionEvent,
    ContradictionLog,
    Memories,
    SynapseView,
    TextColumn,
    to_edge,
)
from monty_lang.learning.event_alignment import (
    EventAlignmentConsolidator,
    SurfaceMention,
)
from monty_lang.learning.language_agent import HypothesisSnapshot
from monty_lang.learning.object_frame_inducer import ObjectExemplar, ObjectFrameInducer
from monty_lang.learning.schema_columns import read_schemas, write_schemas
from monty_lang.learning.schema_induction import (
    Level2Schema,
    SchemaHypothesis,
    SchemaInductionEngine,
    _singularize_word,
    canonicalize_type_label,
)
from monty_lang.learning.sparse_sdr_lm import ColumnStack
from monty_lang.learning.synaptic_reasoning import SynapticReasoning
from monty_lang.llm_bridge.client import LLMBridge
from monty_lang.llm_bridge.config import LLMBridgeConfig
from monty_lang.naming import slugify as _slugify
from monty_lang.storage import DEFAULT_ROLE, CorticalStore, EncoderMetadata
from monty_lang.storage.action_models import ActionModelStore
from monty_lang.storage.event_frames import (
    ClaimVerification,
    EventFrameStore,
    InstanceComparison,
    RoleQueryResult,
)
from monty_lang.storage.evidence import EvidenceMention, FactEvidenceSummary
from monty_lang.storage.object_frames import (
    EmissionPrediction,
    HypothesisScore,
    ObjectFrameStore,
    PoseRecord,
    TransitionPrediction,
)
from monty_lang.storage.role_binding import RolePermutationTable

Vector = npt.NDArray[np.float64] | npt.NDArray[np.float32]

RESIDENT_CONCEPTS = 512  # brains up to this size stay in the columns completely
_PAGED = 64  # concepts paged in per clue otherwise
_BULK_ROWS = 2_000  # larger batches are staged on disk and compacted
_BIAS_SAMPLE = 4_096
_MAX_MENTION_WORDS = 8
_REM_EDGES = 5_000
_SUMMARY_LIMIT = 200
_GEOMETRY = ("num_lms", "subspace_dim", "sdr_size", "sdr_k", "seed")


@dataclass
class ReadParagraphOutcome:
    """What reading one paragraph changed."""

    doc_id: str
    extracted_count: int
    edges_committed: list[dict[str, Any]]
    edges_reinforced: list[dict[str, Any]]
    contradictions_quarantined: list[dict[str, Any]]


@dataclass
class _GraphSample:
    """Bounded slice of the graph in the shape schema mining expects."""

    concept_descs: dict[str, str]
    concept_types: dict[str, str]
    edges: dict[tuple[str, str], CausalEdge]
    schemas: dict[str, Level2Schema] = field(default_factory=dict)


def canonical_role(role: str) -> str:
    """One stored name per cognitive coordinate, so "identity" and "define" share vectors."""
    clean = role.strip().lower()
    return UNIVERSAL_TO_LEGACY.get(clean, clean)


def open_store_for(cfg: LLMBridgeConfig, path: str | Path, **kwargs: Any) -> CorticalStore:
    """Open a store for ``cfg``'s encoder, refusing vectors from any other space."""
    return CorticalStore.open(path, encoder=EncoderMetadata.from_bridge_config(cfg), **kwargs)


class CorticalBrain(SynapticReasoning, ColumnStack):
    """One brain. Without ``path`` or ``store`` it is a scratch brain that vanishes with the object."""

    def __init__(
        self,
        bridge: LLMBridge | None = None,
        *,
        store: CorticalStore | None = None,
        path: str | Path | None = None,
        input_dim: int = 256,
        num_lms: int = 3,
        subspace_dim: int | None = None,
        sdr_size: int = 2048,
        sdr_k: int = 24,
        candidate_k: int = 256,
        seed: int = 42,
    ) -> None:
        if bridge is not None:
            encoder = EncoderMetadata.from_bridge_config(bridge.config)
        else:
            encoder = EncoderMetadata(backend="raw", embedding_model="vectors", embedding_dim=input_dim)
        dim = encoder.embedding_dim
        self._geometry = {
            "num_lms": num_lms, "subspace_dim": min(subspace_dim or 128, dim), "sdr_size": sdr_size,
            "sdr_k": sdr_k, "seed": seed,
        }
        self.candidate_k = candidate_k
        self.bridge = bridge
        if store is None and path is not None:
            store = (
                CorticalStore.open(path, encoder=encoder) if CorticalStore.is_store(path)
                else CorticalStore.create(path, encoder)
            )
        self._attach(store if store is not None else CorticalStore.ephemeral(encoder))

    def _attach(self, store: CorticalStore) -> None:
        """Use ``store`` as long-term memory, with the column geometry it was built with."""
        bridge = self.bridge
        if bridge is not None:
            store.encoder.require_same_space(EncoderMetadata.from_bridge_config(bridge.config))
        self.store = store
        stored = store.get_meta("columns")
        if stored is None and not store.read_only:
            store.set_meta("columns", self._geometry)
        geometry = {**self._geometry, **(stored or {})}
        # The store has already shortlisted the working set, so columns score all of it.
        ColumnStack.__init__(
            self, bridge, input_dim=store.encoder.embedding_dim, candidate_k=1_000_000, **geometry
        )
        self.memories = Memories(store)
        self.concept_descs = TextColumn(store, "description")
        self.concept_types = TextColumn(store, "concept_type")
        self.edges = SynapseView(store)
        self.quarantined_contradictions = ContradictionLog(store)
        self.read_docs_log: list[dict[str, Any]] = []
        self._schemas: tuple[int, dict[str, Level2Schema]] | None = None
        self._grid_memory: Any | None = None
        self._active_grid_anchors: list[str] = []
        self._resident_at: int | None = None  # vector revision the columns mirror completely
        self._mode, self._target = "eval", None
        self._episode: dict[str, npt.NDArray[np.float32]] = {}
        self._load_biases()

    @property
    def agent(self) -> CorticalBrain:
        """The same brain; kept for callers that used to hold two."""
        return self

    @property
    def num_concepts(self) -> int:
        return len(self.store)

    @property
    def known_concepts(self) -> Collection[str]:  # type: ignore[override]
        return ConceptIds(self.store)

    def close(self) -> None:
        self.store.close()

    # -- working set ---------------------------------------------------------------------------

    def _load_biases(self) -> None:
        for lm in self.lms:
            lm.role_mean_bias = {}
        for role in self.store.roles:
            bias = self.store.get_array(f"bias:{role}")
            if bias is not None:
                for lm, row in zip(self.lms, bias, strict=True):
                    lm.role_mean_bias[role] = row

    def _clear_columns(self) -> None:
        self._resident_at = None
        for lm in self.lms:
            lm.id_to_name, lm.name_to_id = [], {}
            lm._roles, lm._edges = {}, {}
            lm.tactile_planes, lm.boundary_vecs = {}, {}

    def _sync(self) -> bool:
        """Bring the columns up to date; ``True`` if they hold the whole brain."""
        if len(self.store) > RESIDENT_CONCEPTS:
            if self._resident_at is not None:
                self._clear_columns()
            return False
        if self._resident_at != self.store.revisions["vec"]:
            revision = self.store.revisions["vec"]
            self._clear_columns()
            self.page_in(self.store.iter_labels())
            self._resident_at = revision
        return True

    def page_in(self, concept_ids: Iterable[str]) -> None:
        """Load concepts from the store into the cortical columns."""
        lm0 = self.lms[0]
        wanted = [c for c in dict.fromkeys(concept_ids) if c not in lm0.name_to_id]
        stored = self.store.vectors_of(wanted)
        groups: dict[tuple[str, ...], list[str]] = {}
        for cid in wanted:
            if stored.get(cid):
                groups.setdefault(tuple(sorted(stored[cid])), []).append(cid)
        for roles, names in groups.items():
            self._learn_columns(names, {r: np.stack([stored[c][r] for c in names]) for r in roles})
        for cid in itertools.chain.from_iterable(groups.values()):
            self._load_tactile(cid)
        if groups and self.lms[0].role_mean_bias:  # this brain has slept
            for lm in self.lms:
                lm.build_sibling_planes()

    def _learn_columns(self, names: list[str], mats: dict[str, npt.NDArray[np.float32]]) -> None:
        # Displacements between every ordered pair of roles, so clues can come in any order.
        pairs = list(itertools.permutations(mats, 2))
        for lm in self.lms:
            lm.ingest_batch(names, mats, edge_pairs=pairs)

    def _load_tactile(self, cid: str) -> None:
        data = np.frombuffer(self.store.tactile_of(cid), dtype="<f4")
        width, names = 3 + 2 * self.subspace_dim, {i: r for i, r in enumerate(self._tactile_roles())}
        for row in data.reshape(-1, width):
            lm, role = self.lms[int(row[0])], names[int(row[1])]
            node, a, b = lm.name_to_id[cid], *np.split(row[3:], 2)
            if row[2]:
                lm.tactile_planes.setdefault(node, {}).setdefault(role, []).append((a, b))
            else:
                lm.boundary_vecs.setdefault(node, {}).setdefault(role, []).append(a)

    def _tactile_roles(self) -> list[str]:
        return list(self.store.get_meta("tactile_roles", []))

    def _save_tactile(self, cid: str) -> None:
        rows, roles = [], self._tactile_roles()
        for index, lm in enumerate(self.lms):
            node = lm.name_to_id[cid]
            kinds = ((1, lm.tactile_planes.get(node, {})), (0, lm.boundary_vecs.get(node, {})))
            for kind, by_role in kinds:
                for role, items in by_role.items():
                    if role not in roles:
                        roles.append(role)
                    for item in items:
                        pair = item if kind else (item, np.zeros_like(item))
                        rows.append(np.concatenate([[index, roles.index(role), kind], *pair]))
        with self.store.transaction():
            self.store.set_meta("tactile_roles", roles)
            self.store.set_tactile(cid, np.array(rows, dtype="<f4").tobytes())

    # -- learning ------------------------------------------------------------------------------

    def _embed(self, text: str) -> npt.NDArray[np.float64]:
        if self.bridge is None:
            raise RuntimeError("A brain without a bridge cannot embed text.")
        return self.bridge.embed([text])[0]

    def _store_vectors(self, cid: str, vectors: dict[str, Vector]) -> None:
        resident = self._resident_at == self.store.revisions["vec"]
        self.store.upsert(cid, vectors=vectors)
        if resident or cid in self.lms[0].name_to_id:
            self._learn_columns([cid], {r: np.asarray(v, np.float32)[None] for r, v in vectors.items()})
        if resident:
            self._resident_at = self.store.revisions["vec"]

    def ingest_batch(
        self,
        concept_names: list[str],
        role_embeddings: dict[str, npt.NDArray[np.float32]],
        *,
        edge_pairs: list[tuple[str, str]] | None = None,
    ) -> None:
        """Store many concepts in one commit, replacing vectors they already have."""
        mats = {canonical_role(r): np.asarray(m) for r, m in role_embeddings.items()}
        bulk = len(concept_names) * len(mats) > _BULK_ROWS
        with self.store.transaction():
            for i, name in enumerate(concept_names):
                self.store.upsert(name, vectors=None if bulk else {r: m[i] for r, m in mats.items()})
            if bulk:
                for role, mat in mats.items():
                    self.store.stage_vectors(concept_names, mat, role=role)
        if bulk:
            self.store.compact()
            self.store.revisions["vec"] += 1

    def start_episode(self, *, mode: str = "eval", target_name: str | None = None) -> None:
        self._target, self._episode = target_name, {}
        self._active_grid_anchors = []
        if mode == "eval" and not self._sync():
            self._clear_columns()
        super().start_episode(mode=mode, target_name=target_name)

    def grid_memory(self) -> Any:
        """Lazily load the store's :class:`CorticalGridMemory` (0 LLM, 0 SymPy)."""
        if self._grid_memory is None:
            from monty_lang.learning.cortical_grid import CorticalGridMemory

            self._grid_memory = CorticalGridMemory.from_store(self.store)
        return self._grid_memory

    def reload_grid_memory(self) -> Any:
        """Refresh cached :class:`CorticalGridMemory` after REM mining or teaching."""
        from monty_lang.learning.cortical_grid import CorticalGridMemory

        self._grid_memory = CorticalGridMemory.from_store(self.store)
        return self._grid_memory

    def set_grid_context(self, *anchors: str) -> None:
        """Anchor active sensory episodes to one or more concepts' Grid-Cell Reference Frames."""
        gmem = self.grid_memory()
        for anc in anchors:
            if anc and gmem.frames_of(anc) and anc not in self._active_grid_anchors:
                self._active_grid_anchors.append(anc)
        self._active_grid_anchors = self._active_grid_anchors[-4:]

    def grid_locations_of(self, concept_id: str) -> list[dict[str, Any]]:
        """Return every Grid-Cell Reference Frame anchoring ``concept_id``."""
        gmem = self.grid_memory()
        out: list[dict[str, Any]] = []
        for fr in gmem.frames_of(concept_id):
            out.append(
                {
                    "frame_name": fr.name,
                    "locations": len(fr.label_to_state),
                    "cyclic_period": fr.axis_periods[0] if fr.axis_periods else None,
                    "operators": list(fr.operators.keys()),
                }
            )
        return out

    def end_episode(self) -> None:
        """Imprint what was studied; repeated study moves a prototype instead of replacing it."""
        if self._mode != "train" or not self._target or not self._episode:
            return
        old = self.store.vectors_of([self._target]).get(self._target, {})
        vectors: dict[str, Vector] = {
            role: vec / max(float(np.linalg.norm(vec)), 1e-12) + old[role] if role in old else vec
            for role, vec in self._episode.items()
        }
        self._store_vectors(self._target, vectors)
        self._episode = {}

    def step_text(
        self, role: str, text: str, *, embedding: Vector | None = None, use_sparse_index: bool = True
    ) -> HypothesisSnapshot:
        vec = embedding if embedding is not None else self._embed(text)
        if self._mode == "train":
            self._episode[canonical_role(role)] = np.asarray(vec, dtype=np.float32)
            return self.inspect_hypotheses()
        return self.step_embedding(role, vec, use_sparse_index=use_sparse_index)

    def step_embedding(
        self, role: str, embedding: Vector, *, use_sparse_index: bool = True
    ) -> HypothesisSnapshot:
        stored = set(self.store.roles)
        slot = resolve_role_for_ltm(role, stored)
        if slot not in stored:
            slot = DEFAULT_ROLE  # nothing is stored for this facet; compare with definitions
        if self._resident_at is None:
            mode = "auto" if use_sparse_index else "exact"
            hits = self.store.search(embedding, top_k=_PAGED, role=slot, trust_top=2, mode=mode)
            self.page_in([h.concept_id for h in hits])
        snap = super().step_embedding(slot, embedding, use_sparse_index=use_sparse_index)

        # TBP Grid-Cell <-> Sensory LM Lateral Voting: concepts on the same Grid-Cell Reference
        # Frame as an active episode anchor receive a smooth reference-frame neighborhood vote!
        active_lms = self._active_lms()
        if (
            self._active_grid_anchors
            and active_lms
            and getattr(active_lms[0], "enable_lateral_voting", True)
        ):
            gmem = self.grid_memory()
            if gmem.frames:
                cand_names = list(active_lms[0].name_to_id.keys())
                g_votes = gmem.lateral_grid_votes(self._active_grid_anchors, cand_names)
                if g_votes:
                    for lm in active_lms:
                        vote_ids = {
                            lm.name_to_id[nm]: score
                            for nm, score in g_votes.items()
                            if nm in lm.name_to_id
                        }
                        if vote_ids:
                            lm.receive_votes([vote_ids])
                    snap = self.inspect_hypotheses()

        if snap.top_concept:
            gmem = self.grid_memory()
            if (
                gmem.frames
                and gmem.frames_of(snap.top_concept)
                and snap.top_concept not in self._active_grid_anchors
            ):
                self._active_grid_anchors.append(snap.top_concept)
                self._active_grid_anchors = self._active_grid_anchors[-4:]
        return snap

    # -- claims and corrections ----------------------------------------------------------------

    def _load(self, cid: str) -> None:
        if not self._sync():
            self.page_in([cid])

    def prediction_error(
        self, concept_id: str, role: str, text: str, *, embedding: Vector | None = None
    ) -> float:
        self._load(concept_id)
        return super().prediction_error(concept_id, role, text, embedding=embedding)

    def score_claim(
        self, concept_id: str, role: str, claim_text: str, *, embedding: Vector | None = None
    ) -> float:
        self._load(concept_id)
        return super().score_claim(concept_id, canonical_role(role), claim_text, embedding=embedding)

    def refine_from_feedback(
        self, concept_id: str, role: str, correction_text: str, *, accepted: bool,
        rejected_text: str | None = None,
    ) -> float:
        slot, resident = canonical_role(role), self._sync()
        self._load(concept_id)
        err = super().refine_from_feedback(
            concept_id, slot, correction_text, accepted=accepted, rejected_text=rejected_text
        )
        with self.store.transaction():
            self.store.upsert(concept_id, vectors={slot: self._embed(correction_text)})
            self._save_tactile(concept_id)
        if resident:
            self._resident_at = self.store.revisions["vec"]
        return err

    def record_tactile_wall(
        self, concept_id: str, role: str, wall_text: str, *, embedding: Vector | None = None
    ) -> None:
        self._load(concept_id)
        if concept_id in self.lms[0].name_to_id:
            super().record_tactile_wall(concept_id, canonical_role(role), wall_text, embedding=embedding)
            self._save_tactile(concept_id)

    def check_claim(self, concept_id: str, role: str, claim: str) -> dict[str, Any]:
        """Feel a claim against a stored concept: on the verified side of its tactile planes or not."""
        if concept_id not in self.store:
            raise ValueError(f"Concept '{concept_id}' is not in Monty's Long-Term Memory.")
        self._load(concept_id)
        available = self.lms[0].concept_roles(concept_id)
        slot = canonical_role(role)
        if slot in ("", "auto"):
            preferred = [r for r in (PERTURBATION_UP_ROLE, DEFAULT_ROLE) if r in available]
            slot = (preferred + available + [""])[0]
        if slot not in available:
            raise ValueError(
                f"Concept '{concept_id}' has no stored memory in slot '{slot}'. Available slots: {available}"
            )
        vec = self._embed(claim)
        score = self.score_claim(concept_id, slot, claim, embedding=vec)
        surprise = self.prediction_error(concept_id, slot, claim, embedding=vec)
        sides = [
            float(np.dot(lm._encode_one(vec, slot)[1] - middle, normal))
            for lm in self.lms
            for middle, normal in lm.tactile_planes.get(lm.name_to_id[concept_id], {}).get(slot, [])
        ]
        margin = round(float(np.mean(sides)), 4) if sides else None
        if margin is not None:
            verdict = "CONFIRMED" if margin > 0.0 else "TACTILE_WALL_REJECTED"
            side = "on verified side" if margin > 0.0 else "crossed into rejected misconception wall"
            explanation = f"Signed tactile plane projection = {margin:+.4f} ({side})."
        elif surprise <= 0.38 and score >= 2.2:
            verdict = "CONFIRMED"
            explanation = f"Low prediction error ({surprise:.3f}) and strong LTM alignment (score={score:+.2f})."
        elif surprise >= 0.55 or score < 1.2:
            verdict = "TACTILE_WALL_REJECTED"
            explanation = (
                f"High surprise / prediction error ({surprise:.3f}) against stored '{slot}' prototype "
                f"(score={score:+.2f})."
            )
        else:
            verdict = "UNCERTAIN"
            explanation = (
                f"Ambiguous alignment (prediction error={surprise:.3f}, score={score:+.2f}). "
                "Use 'Teach Correction Wall' below to lock in a sharp directional boundary!"
            )
        record = self.store.get(concept_id)
        return {
            "concept_id": concept_id, "role": slot, "claim": claim, "score": round(score, 3),
            "prediction_error": round(surprise, 4), "has_tactile_planes": bool(sides),
            "tactile_plane_margin": margin, "verdict": verdict, "explanation": explanation,
            "stored_fact": record.facts.get(slot, "") if record else "",
        }

    # -- symbols -------------------------------------------------------------------------------

    def lookup(self, words: list[str]) -> str | None:
        """The concept these words name: exactly, by alias, or up to number and word order."""
        for order in itertools.islice(itertools.permutations(words), 24) if 2 <= len(words) <= 4 else (words,):
            singular = _singularize_word(order[-1])
            for last in dict.fromkeys((order[-1], singular, singular + "s")):
                slug = "_".join([*order[:-1], last])
                if slug in self.store:
                    return slug
                alias = self.store.resolve_alias(slug)
                if alias is not None:
                    return alias
        return None

    def mentions(self, tokens: list[Token]) -> list[Mention]:
        """Known concepts named in an utterance, longest first, left to right.

        A large corpus also defines everyday words such as "change". A single word therefore
        counts only if it takes part in causal knowledge or was written as an identifier.
        """
        found, i = [], 0
        while i < len(tokens):
            for j in range(min(len(tokens), i + _MAX_MENTION_WORDS), i, -1):
                words = [t.text for t in tokens[i:j]]
                if not all(w[0].isalnum() for w in words):
                    continue
                cid = self.lookup(words)
                if cid is not None and (len(words) > 1 or "_" in words[0] or self.is_causal(cid)):
                    found.append(Mention(i, j - 1, cid, " ".join(words)))
                    i = j - 1
                    break
            i += 1
        return found

    def is_causal(self, cid: str) -> bool:
        """Whether any synapse starts or ends at this concept."""
        node, synapses = self.store.id_of(cid), self.store.synapses
        return node is not None and bool(synapses.neighbors(node) or synapses.neighbors(node, backward=True))

    def named_concept(self, text: str) -> str | None:
        """The concept a phrase names, allowing for a few ordinary words around the name."""
        tokens = [t for t in tokenize(text) if t.text[0].isalnum()]
        if not tokens or not len(self.store):
            return None
        exact = self.lookup([t.text for t in tokens]) or self.lookup([_slugify(text)])
        if exact is not None:
            return exact
        column = intent_column()
        for mention in self.mentions(tokens):
            inside = range(mention.first, mention.last + 1)
            rest = [t.text for i, t in enumerate(tokens) if i not in inside]
            if "_" in tokens[mention.first].text or all(map(column.knows, rest)) or len(rest) <= len(inside):
                return mention.concept
        return None

    def ground_concept(self, clue_text: str) -> tuple[str | None, float]:
        """Map a name or a paraphrased description onto the closest concept, however far it is."""
        named = self.named_concept(clue_text)
        if named is not None:
            return named, 99.0
        if not clue_text.strip() or not len(self.store):
            return None, 0.0
        self.start_episode(mode="eval")
        snap = self.step_text(DEFAULT_ROLE, clue_text)
        return snap.top_concept, round(float(snap.margin), 3)

    def recognize(self, clue_text: str) -> str | None:
        """Like :meth:`ground_concept`, but ``None`` unless the match is close and unrivaled."""
        cid, margin = self.ground_concept(clue_text)
        if cid is None or margin >= 99.0:
            return cid
        assert self.bridge is not None
        config = self.bridge.config
        if config.is_offline and not config.is_local:
            return None  # the mock encoder has no semantics, so its neighbors mean nothing
        similarity, lead = (0.45, 0.30) if config.is_local else (0.52, 0.25)
        close = 1.0 - self.prediction_error(cid, DEFAULT_ROLE, clue_text) >= similarity
        return cid if close and margin >= lead else None

    def _canonicalize_entity(self, raw_name: str, desc: str) -> str:
        """Bind a varied name to an existing concept, if name and meaning both agree."""
        slug = _slugify(raw_name)
        found = self.lookup(slug.split("_"))
        if found is not None or not len(self.store):
            return found or slug
        vec = self._embed(f"{raw_name}: {desc}")
        for hit in self.store.search(vec, top_k=8, trust_top=1):
            cid = hit.concept_id
            contained = min(len(slug), len(cid)) >= 5 and (slug in cid or cid in slug)
            if contained and self.prediction_error(cid, DEFAULT_ROLE, "", embedding=vec) < 0.28:
                return cid
        return slug

    # -- reading -------------------------------------------------------------------------------

    def extract_relations(self, text: str, *, find: Finder | None = None) -> list[dict[str, Any]]:
        """Signed links stated in plain sentences, read by the intent column (0 LLM calls)."""
        found = []
        for sentence in text.replace("!", ".").replace(";", ".").split(". "):
            percept = intent_column().read(sentence, find or self.mentions, WorkingMemory())
            for source, relation, target, polarity in percept.relations:
                found.append({
                    "source": _slugify(source), "source_desc": sentence.strip(), "relation": relation,
                    "target": _slugify(target), "target_desc": sentence.strip(), "polarity": polarity,
                    "evidence": sentence.strip()[:220],
                })
        return found

    def _extract_triples(self, text: str, hints: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
        from monty_lang.learning.knowledge_graph_lm import llm_extract_triples

        assert self.bridge is not None
        if self.bridge.config.is_offline:
            return hints if hints is not None else self.extract_relations(text)
        known = list(itertools.islice(self.store.iter_labels(), 30))
        return llm_extract_triples(self.bridge, text, known) or self.extract_relations(text)

    def read_paragraph(
        self, text: str, *, doc_id: str = "doc", hint_triples: list[dict[str, Any]] | None = None,
        trust_hints: bool = False,
    ) -> ReadParagraphOutcome:
        """Read prose, wire its signed links into ``W``, and quarantine contradictions.

        ``trust_hints=True`` uses ``hint_triples`` as they are on every backend (0 LLM calls).
        """
        trusted = trust_hints and hint_triples is not None
        triples = (hint_triples or []) if trusted else self._extract_triples(text, hint_triples)
        out = ReadParagraphOutcome(doc_id, len(triples), [], [], [])
        # One commit per paragraph, unless embedding waits on a remote model: that must not hold
        # the write lock.
        offline = self.bridge is None or self.bridge.config.is_offline
        with self.store.transaction() if offline else nullcontext():
            for item in triples:
                self._learn_triple(item, text, out)
        self.read_docs_log.append({
            "doc_id": doc_id, "committed": len(out.edges_committed),
            "reinforced": len(out.edges_reinforced), "quarantined": len(out.contradictions_quarantined),
        })
        return out

    def _learn_triple(self, item: dict[str, Any], text: str, out: ReadParagraphOutcome) -> None:
        names = [str(item.get(end, "")).strip() for end in ("source", "target")]
        if not all(names):
            return
        descs = [str(item.get(f"{end}_desc") or n).strip() for end, n in zip(("source", "target"), names, strict=True)]
        source, target = (self._canonicalize_entity(n, d) for n, d in zip(names, descs, strict=True))
        if source == target:
            return
        relation = _slugify(str(item.get("relation") or "affects"))
        polarity = -1 if int(item.get("polarity", 1)) < 0 else 1
        evidence = str(item.get("evidence") or text.strip()[:220]).strip()
        old = self.edges.get((source, target))
        if old is not None and old.polarity != polarity:
            event = ContradictionEvent(
                out.doc_id, source, target, old.relation, old.polarity, relation, polarity, evidence
            )
            self.quarantined_contradictions.append(event)
            self.record_tactile_wall(source, "as_source", evidence)
            out.contradictions_quarantined.append(asdict(event))
            return
        if old is not None:
            old.support_count += 1
            if out.doc_id not in old.episodes:
                old.episodes.append(out.doc_id)
            self.edges[source, target] = old
            out.edges_reinforced.append(asdict(old))
            return
        arrows = (("as_source", source, descs[0], "->", descs[1]), ("as_target", target, descs[1], "<-", descs[0]))
        for role, cid, desc, arrow, other in arrows:
            record = self.store.get(cid)
            if record is None or len(desc) > len(record.description):
                self.store.upsert(cid, description=desc)
            self.start_episode(mode="train", target_name=cid)
            self.step_text("define", f"{cid.replace('_', ' ')}: {desc}")
            self.step_text(role, f"{desc} {arrow} {relation} ({polarity:+d}) {arrow} {other}")
            self.end_episode()
        edge = CausalEdge(source, target, relation, polarity, evidence, out.doc_id)
        self.edges[source, target] = edge
        out.edges_committed.append(asdict(edge))

    def register_concept_type(self, concept_id: str, raw_type: str = "") -> str:
        """Assign a canonical IS-A category to a concept."""
        kind = canonicalize_type_label(raw_type, concept_id=concept_id)
        self.store.upsert(concept_id, concept_type=kind)
        return kind

    def imprint_missing_concepts(self) -> int:
        """Give prototypes to concepts that so far exist only as symbols and synapses."""
        missing = self.store.concepts_without_vectors()
        if missing:
            assert self.bridge is not None
            texts = [f"{cid.replace('_', ' ')}: {self._description(cid)}" for cid in missing]
            self.ingest_batch(missing, {DEFAULT_ROLE: self.bridge.embed(texts).astype(np.float32)})
        return len(missing)

    def edges_from(self, node: str) -> list[CausalEdge]:
        return [to_edge(e) for e in self.store.edges_from(node)]

    def edges_to(self, node: str) -> list[CausalEdge]:
        return [to_edge(e) for e in self.store.edges_to(node)]

    # -- sleep ---------------------------------------------------------------------------------

    def run_sparse_nrem(
        self, *, top_k_siblings: int = 1, neighbor_pool: int = 512, min_collision_sim: float = 0.35
    ) -> tuple[int, int, float]:
        """NREM: compact the hot delta, center each role, and separate look-alike siblings.

        Returns ``(roles centered, sibling planes built, seconds)``. Planes exist only for concepts
        in the columns; a large brain builds them whenever it pages look-alikes in together.
        """
        t0 = time.perf_counter()
        for lm in self.lms:
            lm.role_mean_bias = {}
        labels = self._bias_sample()
        stored = self.store.vectors_of(labels)
        centered = 0
        for role in self.store.roles:
            vectors = [v[role] for v in stored.values() if role in v]
            if len(vectors) < 4:
                continue
            mat, rows = np.stack(vectors), []
            for lm in self.lms:
                bound = mat @ lm._proj @ lm._get_role_mat(role).T
                mean = np.mean(bound / np.maximum(np.linalg.norm(bound, axis=1, keepdims=True), 1e-7), axis=0)
                rows.append(mean / max(float(np.linalg.norm(mean)), 1e-7))
                centered += 1
            self.store.set_array(f"bias:{role}", np.stack(rows))
        self._load_biases()
        self._clear_columns()
        self.store.compact()
        planes = 0
        if self._sync():
            planes = sum(
                lm.build_sibling_planes(
                    top_k_siblings=top_k_siblings, neighbor_pool=neighbor_pool,
                    min_collision_sim=min_collision_sim,
                ) for lm in self.lms
            )
        return centered, planes, round(time.perf_counter() - t0, 3)

    def _bias_sample(self) -> list[str]:
        ids = self.store.live_ids()
        chosen = ids[:: max(1, ids.size // _BIAS_SAMPLE)]
        return [label for i in chosen.tolist() if (label := self.store.label_of(i))]

    def run_nrem_sleep(self) -> tuple[int, int]:
        return self.run_sparse_nrem(top_k_siblings=2, min_collision_sim=0.20)[:2]

    @property
    def schemas(self) -> dict[str, Level2Schema]:
        """Level-2 columns, decoded from the hierarchy matrix. Assign a dict to replace them."""
        revision = self.store.revisions["hier"]
        if self._schemas is None or self._schemas[0] != revision:
            self._schemas = (revision, read_schemas(self.store))
        return self._schemas[1]

    @schemas.setter
    def schemas(self, schemas: dict[str, Level2Schema]) -> None:
        write_schemas(self.store, schemas)

    def run_rem_schema_mining(self) -> list[dict[str, Any]]:
        """REM: lift motifs that recur among the most reinforced causal synapses into Level-2 columns."""
        assert self.bridge is not None
        non_causal = {"wikilink", "category", "see_also", "redirect", "is_a", "related"}
        edges = [
            to_edge(e)
            for e in self.store.strongest_edges(_REM_EDGES)
            if (e.relation or "").strip().lower() not in non_causal
        ]
        if not edges:
            return [s.to_summary_dict() for s in self.schemas.values()]
        nodes = list(dict.fromkeys(n for e in edges for n in (e.source, e.target)))
        records = {n: r for n in nodes if (r := self.store.get(n)) is not None}
        sample = _GraphSample(
            {n: r.description for n, r in records.items()},
            {n: r.concept_type for n, r in records.items() if r.concept_type},
            {(e.source, e.target): e for e in edges}, dict(self.schemas),
        )
        mined = SchemaInductionEngine(self.bridge).mine_schemas(sample)  # type: ignore[arg-type]
        with self.store.transaction():
            for node, kind in sample.concept_types.items():
                if records[node].concept_type != kind:
                    self.store.upsert(node, concept_type=kind)
            self.schemas = sample.schemas
        return [s.to_summary_dict() for s in mined]

    def propose_schema_hypothesis(self, topic: str) -> SchemaHypothesis | None:
        """Predict the causal skeleton of an unseen topic from the closest Level-2 column."""
        assert self.bridge is not None
        return SchemaInductionEngine(self.bridge).propose_hypothesis(topic, self)

    # -- hive mind -----------------------------------------------------------------------------

    def clone_fork(self, *, bridge: LLMBridge | None = None) -> CorticalBrain:
        """An independent copy-on-write fork; mapped base files are shared, not copied."""
        return CorticalBrain(bridge or self.bridge, store=self.store.scratch_fork(), candidate_k=self.candidate_k)

    def _fusion_map(
        self, other: CorticalBrain, concepts: Collection[str], semantic: bool
    ) -> tuple[dict[str, str], list[dict[str, Any]]]:
        """Map the other brain's concepts onto equivalent ones here."""
        remap, fused = {}, []
        for cid in concepts:
            remap[cid] = cid
            if cid in self.store or not semantic or not len(self.store):
                continue
            match = self._equivalent(cid, other._description(cid))
            if match is not None:
                remap[cid] = match[0]
                fused.append({"incoming": cid, "canonical": match[0], "similarity": round(match[1], 4)})
        return remap, fused

    def _equivalent(self, cid: str, desc: str) -> tuple[str, float] | None:
        """Same head noun, and one name's words contain the other's (or a very close meaning)."""
        def words(slug: str) -> list[str]:
            return [_singularize_word(w) for w in slug.split("_") if w]

        mine, neural = words(cid), self.bridge is not None and not self.bridge.config.is_offline
        cosines: dict[str, float] = {}
        if len(self.store) <= RESIDENT_CONCEPTS and not neural:
            candidates: Iterable[str] = self.store.iter_labels()
        else:
            vec = self._embed(f"{cid.replace('_', ' ')}: {desc[:140]}")
            cosines = {h.concept_id: h.score for h in self.store.search(vec, top_k=16)}
            candidates = dict.fromkeys([*cosines, *self.store.find_labels(cid, limit=16)])
        best: tuple[str, float] | None = None
        for label in candidates:
            theirs = words(label)
            same_head = mine[-1:] == theirs[-1:]
            shared = len(set(mine) & set(theirs)) / max(len(set(mine) | set(theirs)), 1)
            if neural:
                cosine = cosines.get(label, 0.0)
                close = cosine >= 0.90 or (same_head and cosine >= 0.78) or (shared >= 0.5 and cosine >= 0.80)
                score = cosine + 0.05 * same_head
            else:
                nested = set(mine) <= set(theirs) or set(theirs) <= set(mine)
                close = same_head and min(len(mine), len(theirs)) >= 2 and nested
                score = 0.85 + 0.1 * shared
            if close and (best is None or score > best[1]):
                best = (label, score)
        return best

    def merge_from(
        self, other: CorticalBrain, *, semantic_fusion: bool = True, imprint_cortex: bool = True,
        run_nrem: bool = False, concepts: Collection[str] | None = None,
    ) -> dict[str, Any]:
        """Merge another brain: prototypes, traces, tactile corrections, and signed synapses.

        ``imprint_cortex=False`` merges symbols, synapses, and schemas only, so it works across
        embedding spaces; :meth:`imprint_missing_concepts` adds the prototypes later. ``concepts``
        limits the merge to what the other brain is known to have changed.
        """
        same_space = asdict(self.store.encoder) == asdict(other.store.encoder)
        # Prototypes do not depend on the columns, but tactile planes live in column coordinates.
        same_columns = all(getattr(self, k) == getattr(other, k) for k in _GEOMETRY)
        if imprint_cortex and other._tactile_roles() and not same_columns:
            raise ValueError("Cannot merge brains with incompatible column geometry or projection seed.")
        chosen = other.known_concepts if concepts is None else concepts
        remap, fused = self._fusion_map(other, chosen, semantic_fusion)
        stats: dict[str, Any] = {
            "new_concepts": 0, "new_role_rows": 0, "merged_overlaps": 0, "tactile_planes_added": 0,
            "fused_entities": fused, "edges_added": 0, "consensus_reinforced": 0,
            "cross_model_consensus": [], "cross_model_conflicts": [],
        }
        with self.store.transaction():
            for label, cid in remap.items():
                self._merge_concept(other, label, cid, imprint_cortex and same_space, stats)
            edges = (
                other.store.iter_edges() if concepts is None
                else itertools.chain.from_iterable(map(other.store.edges_from, concepts))
            )
            for edge in edges:
                if edge.target in remap or edge.target in self.store:
                    self._merge_edge(to_edge(edge), remap, stats)
        if imprint_cortex:
            self.imprint_missing_concepts()
            self.run_rem_schema_mining()
        else:
            # Those prototypes belong to the other embedding space; the next REM pass makes new ones.
            known = self.schemas
            fresh = {
                k: replace(s, prototype_vec=None, topic_prototype_vec=None)
                for k, s in other.schemas.items() if k not in known
            }
            if fresh:
                self.schemas = {**known, **fresh}
        stats.update(
            new_nodes=stats["new_concepts"], total_concepts_after=len(self.store),
            schemas_after_merge=len(self.schemas),
        )
        if run_nrem:
            centered, planes, seconds = self.run_sparse_nrem()
            stats.update(nrem_roles_centered=centered, nrem_planes_built=planes, nrem_seconds=seconds)
        return stats

    def _merge_concept(
        self, other: CorticalBrain, label: str, cid: str, imprint: bool, stats: dict[str, Any]
    ) -> None:
        theirs, mine = other.store.get(label), self.store.get(cid)
        assert theirs is not None
        stats["new_concepts"] += mine is None
        vectors = {}
        if imprint:
            old = self.store.vectors_of([cid]).get(cid, {})
            for role, vec in other.store.vectors_of([label])[label].items():
                if role not in old:
                    vectors[role] = vec
                    stats["new_role_rows"] += 1
                elif float(np.dot(old[role], vec)) < 0.9998:  # else inherited unchanged from one base
                    vectors[role] = old[role] + vec
                    stats["merged_overlaps"] += 1
        if mine is None:
            self.store.upsert(
                cid, vectors=vectors, description=theirs.description, name=theirs.name, family=theirs.family,
                concept_type=theirs.concept_type, is_novel=theirs.is_novel, facts=theirs.facts,
                extra=theirs.extra, aliases=other.store.aliases_of(label),
            )
        else:
            longer = len(theirs.description) > len(mine.description)
            self.store.upsert(
                cid, vectors=vectors, description=theirs.description if longer else None,
                concept_type=None if mine.concept_type else theirs.concept_type,
                facts={r: t for r, t in theirs.facts.items() if r not in mine.facts},
            )
        if label != cid:
            self.store.add_alias(label, cid)
        planes = other.store.tactile_of(label) if imprint else b""
        have = self.store.tactile_of(cid)
        if planes and planes != have:
            stats["tactile_planes_added"] += self._merge_tactile(other, cid, have, planes)

    def _merge_tactile(self, other: CorticalBrain, cid: str, have: bytes, new: bytes) -> int:
        width, roles = 3 + 2 * self.subspace_dim, self._tactile_roles()
        rows = {r.tobytes(): r for r in np.frombuffer(have, "<f4").reshape(-1, width)}
        before, names = len(rows), other._tactile_roles()
        for raw in np.frombuffer(new, "<f4").reshape(-1, width):
            row, role = raw.copy(), names[int(raw[1])]
            if role not in roles:
                roles.append(role)
            row[1] = roles.index(role)
            rows[row.tobytes()] = row
        self.store.set_meta("tactile_roles", roles)
        self.store.set_tactile(cid, b"".join(rows))
        self.store.revisions["vec"] += 1
        return len(rows) - before

    def _merge_edge(self, edge: CausalEdge, remap: dict[str, str], stats: dict[str, Any]) -> None:
        source, target = remap.get(edge.source, edge.source), remap.get(edge.target, edge.target)
        if source == target:
            return
        old = self.edges.get((source, target))
        if old is None:
            self.edges[source, target] = replace(edge, source=source, target=target)
            stats["edges_added"] += 1
        elif old.polarity != edge.polarity:
            event = ContradictionEvent(
                f"hive_conflict:{edge.doc_id}", source, target, old.relation, old.polarity,
                edge.relation, edge.polarity,
                f"[models={edge.source_models} vs {old.source_models}] {edge.evidence_text}",
            )
            self.quarantined_contradictions.append(event)
            stats["cross_model_conflicts"].append(asdict(event))
        elif asdict(old) != asdict(replace(edge, source=source, target=target)):
            old.support_count += edge.support_count
            old.episodes = list(dict.fromkeys([*old.episodes, *edge.episodes]))
            old.source_models = list(dict.fromkeys([*old.source_models, *edge.source_models]))
            self.edges[source, target] = old
            stats["consensus_reinforced"] += 1
            if len(old.source_models) >= 2:
                stats["cross_model_consensus"].append({
                    "source": source, "target": target, "relation": old.relation,
                    "polarity": old.polarity, "source_models": list(old.source_models),
                    "support_count": old.support_count,
                })

    # -- reporting and persistence -------------------------------------------------------------

    def get_cortical_xray(self) -> dict[str, Any]:
        xray, total = super().get_cortical_xray(), len(self.store)
        for col in xray["columns"]:
            col["total_concepts"] = total
            col["pruned_pct"] = round(100.0 * (1.0 - int(col.get("candidates_checked", 0)) / max(total, 1)), 2)
        return xray

    def memory_mb(self) -> float:
        """RAM held by the columns. Mapped files belong to the page cache and are not counted."""
        return super().memory_mb()

    # -- Stage 2 typed relational traversal ----------------------------------------------------

    def _ground_for_typed(self, concept: str) -> str | None:
        if concept in self.store:
            return concept
        resolved = self.store.resolve_alias(concept)
        if resolved is not None:
            return resolved
        cid, _ = self.ground_concept(concept)
        return cid

    def step_typed(
        self,
        concept: str,
        relation: str | int,
        *,
        direction: Literal["out", "in"] = "out",
        top_k: int = 16,
        min_weight: float = 0.0,
        min_confidence: float = 0.0,
    ) -> list[tuple[str, float, int]]:
        """Direct single-hop typed movement on the underlying store."""
        return self.store.step_typed(
            concept, relation, direction=direction, top_k=top_k, min_weight=min_weight,
            min_confidence=min_confidence,
        )

    def step_typed_inv(
        self,
        concept: str,
        relation: str | int,
        *,
        top_k: int = 16,
        min_weight: float = 0.0,
        min_confidence: float = 0.0,
    ) -> list[tuple[str, float, int]]:
        """Inverse single-hop typed movement: ? --relation--> concept."""
        return self.step_typed(
            concept, relation, direction="in", top_k=top_k, min_weight=min_weight,
            min_confidence=min_confidence,
        )

    def evidence_of(
        self, src: str, rel: str | int, dst: str, *, limit: int | None = None
    ) -> tuple[FactEvidenceSummary, list[EvidenceMention]] | None:
        """Confidence and source mentions of one typed fact, or ``None`` without evidence."""
        return self.store.evidence_of(src, rel, dst, limit=limit)

    def fact_confidence(self, src: str, rel: str | int, dst: str) -> float | None:
        """Calibrated confidence of one typed fact, or ``None`` without evidence."""
        return self.store.fact_confidence(src, rel, dst)

    def query_typed(
        self,
        concept: str,
        relation: str | int,
        *,
        direction: Literal["out", "in"] = "out",
        top_k: int = 16,
        min_weight: float = 0.0,
        min_confidence: float = 0.0,
    ) -> list[tuple[str, float, int]]:
        """Ground concept (exact, alias, or SDR) then execute one typed movement."""
        cid = self._ground_for_typed(concept)
        if cid is None:
            return []
        return self.store.step_typed(
            cid, relation, direction=direction, top_k=top_k, min_weight=min_weight,
            min_confidence=min_confidence,
        )

    def traverse_typed(
        self,
        concept: str,
        relations: Sequence[str | int],
        *,
        directions: Sequence[Literal["out", "in"]] | None = None,
        beam_width: int = 16,
        min_confidence: float = 0.0,
    ) -> list[tuple[str, float, list[str]]]:
        """Multi-hop typed beam traversal from a grounded concept."""
        cid = self._ground_for_typed(concept)
        if cid is None:
            return []
        return self.store.beam_traverse_typed(
            cid, relations, directions=directions, beam_width=beam_width,
            min_confidence=min_confidence,
        )

    def score_typed_candidates(
        self,
        concept: str,
        relation: str | int,
        candidates: Iterable[str],
        *,
        direction: Literal["out", "in"] = "out",
        min_confidence: float = 0.0,
    ) -> list[tuple[str, float]]:
        """Relation-conditioned candidate scoring on the Stage 2 typed graph."""
        cid = self._ground_for_typed(concept)
        if cid is None:
            return [(c, 0.0) for c in candidates]
        return self.store.score_typed_candidates(
            cid, relation, candidates, direction=direction, min_confidence=min_confidence
        )

    def typed_relations_of(
        self, concept: str, *, direction: Literal["out", "in"] = "out"
    ) -> list[tuple[str, int]]:
        cid = self._ground_for_typed(concept)
        if cid is None:
            return []
        return self.store.typed_relations_of(cid, direction=direction)

    # -- Stage 3: role binding & event frames --------------------------------------------------

    @property
    def role_binding(self) -> RolePermutationTable:
        return self.store.role_binding

    @property
    def event_frames(self) -> EventFrameStore:
        return self.store.event_frames

    def consolidate_event_frames(
        self,
        mentions: Iterable[SurfaceMention],
        *,
        min_pair_support: int = 2,
        min_purity: float = 0.70,
        min_aligned_slots: int = 2,
        persist: bool = True,
    ) -> EventFrameStore:
        """Induce Stage 3 event frames and participant slot alignments from mentions (0 LLMs).

        Events instantiated earlier are kept, under the same IDs, and re-aligned to the new frames.
        """
        consolidator = EventAlignmentConsolidator()
        consolidator.observe_corpus(mentions)
        ef_store = consolidator.consolidate(
            min_pair_support=min_pair_support,
            min_purity=min_purity,
            min_aligned_slots=min_aligned_slots,
        )
        self.store.reconsolidate_event_frames(ef_store, persist=persist)
        return self.store.event_frames

    def instantiate_event(
        self,
        pattern: str,
        slot_entities: Mapping[int, str] | Sequence[str],
        *,
        evidence_id: str = "",
        time_id: str = "",
        place_id: str = "",
    ) -> int:
        return self.store.instantiate_event(
            pattern,
            slot_entities,
            evidence_id=evidence_id,
            time_id=time_id,
            place_id=place_id,
        )

    def query_event_role(
        self,
        instance_id: int,
        query_pattern: str,
        query_surface_slot: int,
        known_slot_entities: Mapping[int, str] | None = None,
    ) -> RoleQueryResult:
        return self.store.query_event_role(
            instance_id, query_pattern, query_surface_slot, known_slot_entities
        )

    def verify_event_claim(
        self,
        instance_id: int,
        claim_pattern: str,
        claim_slot_entities: Mapping[int, str] | Sequence[str],
    ) -> ClaimVerification:
        return self.store.verify_event_claim(
            instance_id, claim_pattern, claim_slot_entities
        )

    def compare_event_instances(
        self, instance_a: int, instance_b: int
    ) -> InstanceComparison:
        return self.store.compare_event_instances(instance_a, instance_b)


    @property
    def object_frames(self) -> ObjectFrameStore:
        return self.store.object_frames

    def consolidate_object_frames(
        self,
        exemplars: Iterable[ObjectExemplar],
        *,
        min_frame_support: int = 1,
        min_pose_support: int = 2,
        merge_emission_threshold: float = 0.80,
        merge_transition_threshold: float = 0.80,
        max_merge_cooccurrence: float = 0.25,
        persist: bool = True,
    ) -> ObjectFrameStore:
        """Induce Stage 4 object-centric reference frames from exemplars (0 LLMs)."""
        inducer = ObjectFrameInducer()
        inducer.observe_corpus(exemplars)
        of_store = inducer.consolidate(
            min_frame_support=min_frame_support,
            min_pose_support=min_pose_support,
            merge_emission_threshold=merge_emission_threshold,
            merge_transition_threshold=merge_transition_threshold,
            max_merge_cooccurrence=max_merge_cooccurrence,
        )
        self.store.set_object_frames(of_store, persist=persist)
        return self.store.object_frames

    def lookup_object_pose(self, frame_id: int, pose_id: int) -> PoseRecord | None:
        return self.store.lookup_object_pose(frame_id, pose_id)

    def move_object_pose(self, pose_id: int, action_id: int) -> tuple[TransitionPrediction, ...]:
        return self.store.move_object_pose(pose_id, action_id)

    def predict_object_emissions(
        self,
        pose_id: int,
        observed_pose_features: Mapping[int, int] | Sequence[tuple[int, int]] | None = None,
        *,
        use_dependencies: bool = True,
    ) -> tuple[EmissionPrediction, ...]:
        return self.store.predict_object_emissions(
            pose_id,
            observed_pose_features,
            use_dependencies=use_dependencies,
        )

    def score_object_hypotheses(
        self,
        hypotheses: Sequence[tuple[int, int]],
        observations: int | Sequence[int] | Mapping[int, int],
        *,
        context_pose_features: Mapping[int, int] | None = None,
        use_dependencies: bool = True,
    ) -> list[HypothesisScore]:
        return self.store.score_object_hypotheses(
            hypotheses,
            observations,
            context_pose_features=context_pose_features,
            use_dependencies=use_dependencies,
        )

    def compile_action_models(
        self,
        *,
        action_costs: Mapping[str, float] | None = None,
        default_cost: float = 1.0,
        default_reliability: float = 0.95,
        persist: bool = True,
    ) -> ActionModelStore:
        """Compile Stage 5 mmap ActionModelStore from Stage 4 object frames (0 LLMs)."""
        object_frames = self.store.object_frames
        am_store = ActionModelStore.from_object_frames(
            object_frames,
            action_costs=action_costs,
            default_cost=default_cost,
            default_reliability=default_reliability,
        )
        self.store.set_action_models(am_store, persist=persist, compiled_from=object_frames)
        return self.store.action_models

    def recognize_active(
        self,
        env: ActiveEnvironment,
        *,
        initial_pose: str | None = "root",
        policy: PolicyName = "eig",
        max_steps: int = 10,
        config: ActiveInferenceConfig | None = None,
        record_trace: bool = False,
    ) -> RecognitionResult:
        """Run Stage 5 closed-loop active hypothesis testing over compiled action models."""
        engine = ActiveInferenceEngine(
            self.store.action_models,
            object_frames=self.store.object_frames if self.store.object_frames.num_frames > 0 else None,
            config=config,
        )
        return engine.recognize(
            env,
            initial_pose=initial_pose,
            policy=policy,
            max_steps=max_steps,
            record_trace=record_trace,
        )

    def vote_columns(
        self,
        observation: MultiModalObservation,
        candidates: Sequence[str],
        *,
        voter: CalibratedColumnVoter,
        rounds: int | None = None,
    ) -> VotingResult:
        """Run Stage 5 3-column calibrated probabilistic voting."""
        return voter.vote(observation, candidates, rounds=rounds)

    def graph_summary(self) -> dict[str, Any]:
        """The whole graph, or the most reinforced part of a large one."""
        edges = [to_edge(e) for e in self.store.strongest_edges(_SUMMARY_LIMIT)]
        nodes = {n for e in edges for n in (e.source, e.target)}
        nodes |= set(itertools.islice(self.store.iter_labels(), max(0, _SUMMARY_LIMIT - len(nodes))))
        records = [r for n in sorted(nodes) if (r := self.store.get(n)) is not None]
        return {
            "nodes": [{"id": r.concept_id, "type": r.concept_type, "description": r.description} for r in records],
            "edges": [asdict(e) for e in edges],
            "schemas": [s.to_summary_dict() for s in self.schemas.values()],
            "quarantined_contradictions": [
                asdict(c) for c in self.quarantined_contradictions[-_SUMMARY_LIMIT:]
            ],
            "total_nodes": len(self.store), "total_edges": len(self.edges),
            "truncated": len(records) < len(self.store) or len(edges) < len(self.edges),
        }

    def save(self, path: str | Path) -> Path:
        """Write an independent copy as a brain directory, replacing an older brain there."""
        out = Path(path)
        if out.exists() and out.samefile(self.store.path):
            self.store.flush()  # the log is already durable; live sidecar state is not
            return out
        if out.exists() and not CorticalStore.is_store(out):
            raise FileExistsError(f"'{out}' exists and is not a brain directory.")
        out.parent.mkdir(parents=True, exist_ok=True)
        fresh = out.with_name(f".{out.name}.{uuid.uuid4().hex[:8]}")
        self.store.fork(fresh)
        if out.exists():
            shutil.rmtree(out)
        fresh.rename(out)
        return out

    def load(self, path: str | Path) -> None:
        """Continue from a copy-on-write fork of a saved brain; the saved brain never changes."""
        with CorticalStore.open(path, read_only=True) as saved:
            if self.bridge is not None:
                saved.encoder.require_same_space(EncoderMetadata.from_bridge_config(self.bridge.config))
            forked = saved.scratch_fork()
        self.store.close()
        self._attach(forked)



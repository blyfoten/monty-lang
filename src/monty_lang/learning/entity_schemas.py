"""WordNet IS-A Backbone & Unsupervised REM Level-2 Entity Schema Consolidation (0 LLM).

Implements the higher-level abstraction layer of Monty's cortical memory:
1. **WordNet Taxonomic Backbone (``is_a`` / ``part_of``):**
   Streams Open English WordNet XML (``english-wordnet-2024.xml.gz``) to extract structured
   ``hypernym`` / ``instance_hypernym`` edges into native mmap typed synapses (``is_a``),
   giving concepts compositional class inheritance (e.g. ``october -> month -> time_unit``,
   ``paris -> city -> municipality``).
2. **Unsupervised REM Level-2 Entity Schema Mining:**
   Clusters concepts in :class:`CorticalStore` purely by their **sparse outgoing typed-relation
   signatures** (zero hardcoded class names or rule tables!) using vectorized sparse spherical
   k-means. Concepts sharing the same structural slots naturally crystallize into abstract
   Level-2 Entity Schemas (e.g. *Country*: ``{capital, languages, currency, government_type}``,
   *Person*: ``{birth_date, birth_place, occupation, nationality}``, *City/Place*, *Landmark*,
   *Species*, *Film/Album*, etc.).
3. **Zero-Shot Schema Inference, Missing-Slot Curiosity & Category-Mismatch Detection:**
   - Brand-new taught concepts (``"Zorblaxia is a country."``) immediately inherit their
     Level-2 Schema and predict missing expected slots (``capital``, ``languages``, ``currency``)
     for Active Inference and Tab 7 Curious Explorer.
   - Detects category/common-sense mismatches (e.g. ``Mars.president`` or ``October`` as agent
     of ``invent``) purely from empirical cross-schema slot prevalence.
"""

from __future__ import annotations

import gzip
import json
import time
import xml.etree.ElementTree as ET
import zlib
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse

from monty_lang.learning.cortical_reader import _simple_stem
from monty_lang.naming import slugify as _slugify

ENTITY_SCHEMAS_META_KEY = "entity_schemas_v1"
_SCHEMA_SDR_BITS = 16_384

# Generic copular lead stop words skipped when summarizing emergent cluster type nouns
_LEAD_SKIP = frozenset(
    {
        "the", "a", "an", "is", "was", "were", "are", "be", "been", "being", "of", "in", "on", "at",
        "to", "for", "from", "by", "with", "as", "that", "which", "who", "it", "he", "she", "they",
        "one", "two", "three", "first", "second", "third", "fourth", "fifth", "sixth", "seventh",
        "eighth", "ninth", "tenth", "also", "most", "very", "known", "called",
        "located", "found", "used", "made", "born", "died", "former", "american", "british", "english",
        "french", "german", "italian", "spanish", "japanese", "chinese", "russian", "indian", "swedish",
        "canadian", "australian", "small", "large", "major", "common", "type", "kind", "part", "name",
        "term", "word", "number", "list",
    }
)


# ---------------------------------------------------------------------------
# 1. WordNet IS-A / Hypernym Extraction (0 LLM)
# ---------------------------------------------------------------------------


def extract_wordnet_hypernyms(wordnet_path: Path) -> list[tuple[str, str, str]]:
    """Extract ``(child_slug, 'is_a', parent_slug)`` edges directly from WordNet XML (.xml.gz)."""
    if not wordnet_path.exists():
        return []

    synset_primary_lemma: dict[str, str] = {}
    synset_all_lemmas: dict[str, list[str]] = defaultdict(list)
    raw_relations: list[tuple[str, str, str]] = []  # (src_synset, rel_type, dst_synset)

    opener = gzip.open if wordnet_path.suffix == ".gz" else open
    with opener(wordnet_path, "rb") as fh:
        cur_lemma = ""
        cur_pos = ""
        cur_synset_id = ""
        for event, elem in ET.iterparse(fh, events=("start", "end")):
            tag = elem.tag.rsplit("}", 1)[-1]
            if event == "start":
                if tag == "Lemma":
                    cur_lemma = elem.attrib.get("writtenForm", "")
                    cur_pos = elem.attrib.get("partOfSpeech", "")
                elif tag == "Sense" and cur_lemma and cur_pos == "n":
                    sid = elem.attrib.get("synset", "")
                    slug = _slugify(cur_lemma)
                    if slug and sid:
                        if sid not in synset_primary_lemma:
                            synset_primary_lemma[sid] = slug
                        if len(synset_all_lemmas[sid]) < 4 and slug not in synset_all_lemmas[sid]:
                            synset_all_lemmas[sid].append(slug)
                elif tag == "Synset":
                    cur_synset_id = elem.attrib.get("id", "")
                elif tag == "SynsetRelation" and cur_synset_id:
                    rtype = elem.attrib.get("relType", "")
                    target = elem.attrib.get("target", "")
                    if rtype in {"hypernym", "instance_hypernym"} and target:
                        raw_relations.append((cur_synset_id, "is_a", target))
            else:
                if tag in ("Synset", "LexicalEntry"):
                    cur_lemma = ""
                    cur_pos = ""
                    cur_synset_id = ""
                    elem.clear()

    seen: set[tuple[str, str]] = set()
    edges: list[tuple[str, str, str]] = []
    for src_sid, rel, dst_sid in raw_relations:
        parent = synset_primary_lemma.get(dst_sid)
        if not parent:
            continue
        for child in synset_all_lemmas.get(src_sid, ()):
            if not child or child == parent:
                continue
            pair = (child, parent)
            if pair not in seen:
                seen.add(pair)
                edges.append((child, rel, parent))
    return edges


def ingest_wordnet_taxonomy(
    store: Any,
    wordnet_path: str | Path,
    *,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Ingest WordNet ``is_a`` hypernym edges for concepts present in ``store`` (0 LLM)."""
    t0 = time.perf_counter()
    p = Path(wordnet_path)
    if not p.exists():
        return {"wordnet_path": str(p), "hypernyms_extracted": 0, "is_a_edges_added": 0, "elapsed_seconds": 0.0}

    if log:
        log(f"Extracting WordNet IS-A hypernyms from {p}...")
    all_edges = extract_wordnet_hypernyms(p)
    known = set(store.iter_labels())
    matched = [(src, rel, dst, 0.96, 1) for src, rel, dst in all_edges if src in known and dst in known]
    if matched:
        store.add_typed_synapses(matched)
    elapsed = round(time.perf_counter() - t0, 2)
    if log:
        log(f"Committed {len(matched):,} WordNet is_a hypernym synapses in {elapsed:.2f}s")
    return {
        "wordnet_path": str(p),
        "hypernyms_extracted": len(all_edges),
        "is_a_edges_added": len(matched),
        "elapsed_seconds": elapsed,
    }


# ---------------------------------------------------------------------------
# 2. Level-2 Entity Schema Data Structures & Sparse SDR Prototypes
# ---------------------------------------------------------------------------


def _encode_schema_sdr(tokens: list[str], *, sdr_bits: int = _SCHEMA_SDR_BITS) -> list[int]:
    bits: set[int] = set()
    for tok in tokens:
        h1 = zlib.crc32(tok.encode("utf-8")) % sdr_bits
        h2 = zlib.crc32(f"{tok}|2".encode()) % sdr_bits
        bits.add(h1)
        bits.add(h2)
    return sorted(bits)


def _extract_lead_type_nouns(desc: str) -> list[str]:
    """Extract candidate taxonomic head nouns from a concept's lead definition (0 LLM)."""
    if not desc:
        return []
    head_txt = desc[:240].lower()
    # Look right after the first copula (" is a ", " was a ", " is an ", " was an ", " is the ")
    after = head_txt
    for cop in (" is a ", " is an ", " was a ", " was an ", " is the ", " was the ", " are "):
        if cop in head_txt:
            after = head_txt.split(cop, 1)[1]
            break
    # Trim at sentence-ending period (ignoring honorific abbreviations before the copula)
    after = after.split(". ", 1)[0]
    # Keep first ~8 words before prepositions/clauses
    words: list[str] = []
    for raw in after.split()[:8]:
        w = raw.strip(".,;:!?\"'()[]{}")
        if w in {"in", "of", "on", "at", "from", "with", "that", "which", "who", "where", "for"}:
            if words:
                break
            continue
        if w in {"and", "or"}:
            continue
        if len(w) >= 3 and w.isalpha() and w not in _LEAD_SKIP:
            words.append(w)
    return words[:3]


@dataclass
class EntitySchema:
    """One unsupervised Level-2 Entity Schema mined from shared role/relation signatures."""

    schema_id: str
    name: str  # Emergent data-driven label from cluster's own type nouns & top relations
    member_count: int
    expected_relations: list[tuple[str, float]]  # (relation_name, prevalence 0..1)
    expected_actions: list[tuple[str, float]] = field(default_factory=list)  # from Stage 3 EventFrames
    type_keywords: list[str] = field(default_factory=list)  # emergent IS-A / lead type nouns
    exemplars: list[str] = field(default_factory=list)
    coherence: float = 0.0
    prototype_sdr: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> EntitySchema:
        return cls(
            schema_id=str(d["schema_id"]),
            name=str(d["name"]),
            member_count=int(d.get("member_count", 0)),
            expected_relations=[(str(r), float(p)) for r, p in d.get("expected_relations", [])],
            expected_actions=[(str(a), float(p)) for a, p in d.get("expected_actions", [])],
            type_keywords=[str(w) for w in d.get("type_keywords", [])],
            exemplars=[str(e) for e in d.get("exemplars", [])],
            coherence=float(d.get("coherence", 0.0)),
            prototype_sdr=[int(b) for b in d.get("prototype_sdr", [])],
        )


# ---------------------------------------------------------------------------
# 3. Unsupervised REM Level-2 Entity Schema Miner (Pure Sparse Vectorized)
# ---------------------------------------------------------------------------


def mine_entity_schemas(
    store: Any,
    *,
    num_schemas: int = 32,
    min_rels_per_concept: int = 2,
    min_cluster_size: int = 12,
    max_concepts: int = 150_000,
    seed: int = 42,
    log: Callable[[str], None] | None = None,
) -> EntitySchemaIndex:
    """Unsupervised REM consolidation pass mining Level-2 Entity Schemas from ``store`` (0 LLM).

    Uses pure sparse TF-IDF spherical clustering over outgoing non-induced typed relations
    (zero hardcoded class names!). Enriches each discovered schema with member Stage 3
    EventFrame action profiles and WordNet/Wikipedia ``is_a`` type keywords.
    """
    t0 = time.perf_counter()
    rel_info = store.typed_relations()
    valid_rels = [
        info["label"]
        for info in rel_info.values()
        if not info["label"].startswith("induced:") and info["label"] != "is_a"
    ]
    if not valid_rels:
        return EntitySchemaIndex(schemas=[], concept_to_schema={})

    rel_to_col = {r: idx for idx, r in enumerate(sorted(valid_rels))}
    n_cols = len(rel_to_col)

    if log:
        log(f"REM Schema Mining: scanning concepts across {n_cols} typed relation dimensions...")

    # Collect concepts with >= min_rels_per_concept distinct non-induced typed relations
    concept_ids: list[str] = []
    rows_cols: list[list[int]] = []
    for cid in store.iter_labels():
        out_rels = store.typed_relations_of(cid, direction="out")
        cols = [rel_to_col[r] for r, _ in out_rels if r in rel_to_col]
        if len(cols) >= min_rels_per_concept:
            concept_ids.append(cid)
            rows_cols.append(cols)
            if len(concept_ids) >= max_concepts:
                break

    n_rows = len(concept_ids)
    if n_rows < max(4, min_cluster_size):
        # Small test brains: relax threshold cleanly so small brains still mine real schemas
        if n_rows == 0:
            return EntitySchemaIndex(schemas=[], concept_to_schema={})
        min_cluster_size = max(2, min(min_cluster_size, n_rows // 2))

    # Build sparse binary matrix X (n_rows x n_cols) with IDF weighting + L2 normalization
    indptr = np.empty(n_rows + 1, dtype=np.int64)
    indptr[0] = 0
    total_nnz = 0
    for i, cols in enumerate(rows_cols):
        total_nnz += len(cols)
        indptr[i + 1] = total_nnz
    indices = np.empty(total_nnz, dtype=np.int32)
    pos = 0
    for cols in rows_cols:
        ln = len(cols)
        indices[pos : pos + ln] = cols
        pos += ln
    x_bin = sparse.csr_matrix(
        (np.ones(total_nnz, dtype=np.float32), indices, indptr),
        shape=(n_rows, n_cols),
        dtype=np.float32,
    )
    df = np.asarray(x_bin.sum(axis=0)).ravel().astype(np.float32)
    idf = np.log((n_rows + 1.0) / (df + 1.0)) + 1.0
    x_w = x_bin.multiply(idf).tocsr()
    row_norms = np.sqrt(np.asarray(x_w.multiply(x_w).sum(axis=1)).ravel())
    row_norms = np.maximum(row_norms, 1e-8)
    x_norm = sparse.diags(1.0 / row_norms).dot(x_w).tocsr()

    k = min(num_schemas, max(2, n_rows // max(2, min_cluster_size)))
    _ = seed  # deterministic farthest-first traversal (zero random variance)

    # Deterministic degree-weighted farthest-first initialization so distinct high-relation
    # archetypes (e.g. Countries, Languages, Books, Movies, Writers, Cities) never get missed by random draws.
    core_mask = np.array([len(c) >= 3 for c in rows_cols], dtype=bool)
    use_core = int(core_mask.sum()) >= k * 20
    x_fit = x_norm[core_mask] if use_core else x_norm
    fit_deg = np.array([len(c) for i, c in enumerate(rows_cols) if (not use_core or core_mask[i])], dtype=np.float32)
    deg_w = np.log1p(fit_deg)
    n_fit = x_fit.shape[0]
    first_idx = int(np.argmax(deg_w))
    centroids = np.zeros((k, n_cols), dtype=np.float32)
    centroids[0] = x_fit[first_idx].toarray().ravel()
    max_sim = np.asarray(x_fit @ centroids[0], dtype=np.float32).ravel()
    for c_idx in range(1, k):
        pick = int(np.argmax(np.maximum(1.0 - max_sim, 0.0) * deg_w))
        centroids[c_idx] = x_fit[pick].toarray().ravel()
        new_sim = np.asarray(x_fit @ centroids[c_idx], dtype=np.float32).ravel()
        max_sim = np.maximum(max_sim, new_sim)

    fit_labels = np.zeros(n_fit, dtype=np.int32)
    for _ in range(12):
        f_sims = x_fit @ centroids.T
        new_fl = np.argmax(f_sims, axis=1).astype(np.int32)
        if np.array_equal(new_fl, fit_labels):
            break
        fit_labels = new_fl
        for c_idx in range(k):
            mask = np.where(fit_labels == c_idx)[0]
            if mask.size == 0:
                continue
            mean_v = np.asarray(x_fit[mask].mean(axis=0)).ravel().astype(np.float32)
            nrm = float(np.linalg.norm(mean_v))
            if nrm > 1e-8:
                centroids[c_idx] = mean_v / nrm

    # Assign all concepts to their best matching centroid (reject low-similarity outliers < 0.28)
    sims = x_norm @ centroids.T
    labels = np.argmax(sims, axis=1).astype(np.int32)
    best_sims = sims[np.arange(n_rows), labels]
    labels = np.where(best_sims >= 0.28, labels, -1)

    col_to_rel = {idx: r for r, idx in rel_to_col.items()}
    ef_store = store.event_frames
    schemas: list[EntitySchema] = []
    concept_to_schema: dict[str, str] = {}

    # Summarize each discovered cluster cleanly from its members (0 hardcoded labels!)
    cluster_order = sorted(range(k), key=lambda ci: -int(np.sum(labels == ci)))
    s_num = 0
    for c_idx in cluster_order:
        member_idx = np.where(labels == c_idx)[0]
        m_count = int(member_idx.size)
        if m_count < min_cluster_size:
            continue
        s_num += 1
        sid = f"schema_{s_num:02d}"

        # Relation prevalence across all cluster members
        rel_sums = np.asarray(x_bin[member_idx].sum(axis=0)).ravel()
        rel_prev = [
            (col_to_rel[j], round(float(rel_sums[j] / m_count), 3))
            for j in np.argsort(-rel_sums)[:12]
            if rel_sums[j] / m_count >= 0.15
        ]
        if not rel_prev:
            continue

        coherence = round(float(np.mean(best_sims[member_idx])), 4)

        # Rank exemplars by similarity to centroid * relation richness
        scored_m = sorted(
            member_idx.tolist(),
            key=lambda ri: -(float(best_sims[ri]) + 0.04 * len(rows_cols[ri])),
        )
        exemplars = [concept_ids[ri] for ri in scored_m[:8]]

        # Sample up to 120 members to extract emergent IS-A type keywords & Stage 3 action profile
        sample_m = scored_m[:120]
        type_counter: Counter[str] = Counter()
        action_counter: Counter[str] = Counter()
        for ri in sample_m:
            cid = concept_ids[ri]
            # 1. WordNet is_a parents
            for dst, _, _ in store.step_typed(cid, "is_a", top_k=3):
                type_counter[dst.replace("_", " ")] += 2
            # 2. Lead definition copular nouns
            rec = store.get(cid)
            if rec and rec.description:
                for tn in _extract_lead_type_nouns(rec.description):
                    type_counter[tn] += 1
            # 3. Stage 3 EventFrame actions on this member
            if ef_store is not None:
                for eid in ef_store.instances_by_entity(cid)[:6]:
                    inst = ef_store.get_instance(eid)
                    f_rec = ef_store.frame_record(inst.frame_id)
                    if f_rec is not None and f_rec.label and f_rec.label not in {"be", "have"}:
                        action_counter[f_rec.label] += 1

        top_types = [w for w, cnt in type_counter.most_common(10) if cnt >= 2]
        top_actions = [
            (act, round(float(cnt / max(1, len(sample_m))), 3))
            for act, cnt in action_counter.most_common(8)
            if cnt >= 2
        ]

        # Emergent human-readable name from top type noun + top defining relation
        head_type = top_types[0].replace("_", " ").title() if top_types else rel_prev[0][0].replace("_", " ").title()
        top_r_str = "/".join(r.replace("_", " ") for r, _ in rel_prev[:2])
        name = f"{head_type} ({top_r_str})"

        sdr_tokens = (
            [f"rel:{r}" for r, _ in rel_prev]
            + [f"type:{_simple_stem(w)}" for w in top_types[:6]]
            + [f"act:{a}" for a, _ in top_actions[:5]]
        )
        schema = EntitySchema(
            schema_id=sid,
            name=name,
            member_count=m_count,
            expected_relations=rel_prev,
            expected_actions=top_actions,
            type_keywords=top_types,
            exemplars=exemplars,
            coherence=coherence,
            prototype_sdr=_encode_schema_sdr(sdr_tokens),
        )
        schemas.append(schema)
        for ri in member_idx.tolist():
            concept_to_schema[concept_ids[ri]] = sid

    elapsed = round(time.perf_counter() - t0, 2)
    if log:
        log(
            f"REM Schema Mining complete in {elapsed:.2f}s: crystallized {len(schemas)} Level-2 Entity Schemas "
            f"covering {len(concept_to_schema):,} concepts"
        )
    idx_obj = EntitySchemaIndex(
        schemas=schemas,
        concept_to_schema=concept_to_schema,
        metadata={
            "concepts_clustered": n_rows,
            "num_relations": n_cols,
            "num_schemas": len(schemas),
            "mean_coherence": round(float(np.mean([s.coherence for s in schemas])) if schemas else 0.0, 4),
            "elapsed_seconds": elapsed,
        },
    )
    return idx_obj


# ---------------------------------------------------------------------------
# 4. EntitySchemaIndex: Persistence, Zero-Shot Inference & Sanity Checks
# ---------------------------------------------------------------------------


@dataclass
class SuperSchema:
    """Level-3+ Recursive Super-Schema grouping related Level-2 Entity Schemas (0 LLM)."""

    super_id: str
    level: int
    name: str
    child_schema_ids: list[str]
    shared_relations: list[tuple[str, float]]
    shared_type_keywords: list[str]
    total_members: int
    coherence: float
    prototype_sdr: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "super_id": self.super_id,
            "level": self.level,
            "name": self.name,
            "child_schema_ids": list(self.child_schema_ids),
            "shared_relations": [[r, p] for r, p in self.shared_relations],
            "shared_type_keywords": list(self.shared_type_keywords),
            "total_members": self.total_members,
            "coherence": self.coherence,
            "prototype_sdr": list(self.prototype_sdr),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> SuperSchema:
        return cls(
            super_id=str(d["super_id"]),
            level=int(d.get("level", 3)),
            name=str(d["name"]),
            child_schema_ids=[str(x) for x in d.get("child_schema_ids", [])],
            shared_relations=[(str(r), float(p)) for r, p in d.get("shared_relations", [])],
            shared_type_keywords=[str(w) for w in d.get("shared_type_keywords", [])],
            total_members=int(d.get("total_members", 0)),
            coherence=float(d.get("coherence", 0.0)),
            prototype_sdr=[int(b) for b in d.get("prototype_sdr", [])],
        )


class EntitySchemaIndex:
    """In-memory index over REM-mined Level-2 & Level-3+ Entity Schemas, persisted in ``CorticalStore`` meta."""

    def __init__(
        self,
        schemas: list[EntitySchema],
        concept_to_schema: dict[str, str],
        *,
        super_schemas: list[SuperSchema] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.schemas: list[EntitySchema] = list(schemas)
        self.by_id: dict[str, EntitySchema] = {s.schema_id: s for s in self.schemas}
        self.concept_to_schema: dict[str, str] = dict(concept_to_schema)
        self.super_schemas: list[SuperSchema] = list(super_schemas or [])
        self.schema_to_super: dict[str, str] = {
            cid: sup.super_id
            for sup in self.super_schemas
            for cid in sup.child_schema_ids
        }
        self.metadata: dict[str, Any] = dict(metadata or {})

        # Precompute global relation -> schema prevalence map for category-mismatch sanity checks
        self._rel_to_schemas: dict[str, dict[str, float]] = defaultdict(dict)
        self._act_to_schemas: dict[str, dict[str, float]] = defaultdict(dict)
        for s in self.schemas:
            for rel, prev in s.expected_relations:
                self._rel_to_schemas[rel][s.schema_id] = prev
                for part in rel.split("_"):
                    if len(part) >= 3:
                        self._rel_to_schemas[_simple_stem(part)][s.schema_id] = max(
                            self._rel_to_schemas[_simple_stem(part)].get(s.schema_id, 0.0), prev
                        )
            for act, prev in s.expected_actions:
                self._act_to_schemas[_simple_stem(act)][s.schema_id] = max(
                    self._act_to_schemas[_simple_stem(act)].get(s.schema_id, 0.0), prev
                )

    def save_to_store(self, store: Any) -> None:
        if getattr(store, "read_only", False):
            return
        payload = {
            "schemas": [s.to_dict() for s in self.schemas],
            "super_schemas": [sup.to_dict() for sup in self.super_schemas],
            "concept_to_schema": self.concept_to_schema,
            "metadata": self.metadata,
        }
        store.set_meta(ENTITY_SCHEMAS_META_KEY, json.dumps(payload))

    @classmethod
    def from_store(cls, store: Any) -> EntitySchemaIndex | None:
        raw = store.get_meta(ENTITY_SCHEMAS_META_KEY)
        if not raw:
            return None
        try:
            data = json.loads(raw) if isinstance(raw, str) else raw
            schemas = [EntitySchema.from_dict(x) for x in data.get("schemas", [])]
            if not schemas:
                return None
            supers = [SuperSchema.from_dict(x) for x in data.get("super_schemas", [])]
            return cls(
                schemas=schemas,
                concept_to_schema=dict(data.get("concept_to_schema", {})),
                super_schemas=supers,
                metadata=dict(data.get("metadata", {})),
            )
        except (ValueError, TypeError, KeyError):
            return None

    def mine_schema_hierarchy(
        self,
        *,
        num_super_schemas: int = 8,
        max_iters: int = 15,
    ) -> list[SuperSchema]:
        """Unlock 2: Recursively cluster Level-2 Entity Schemas into Level-3 Super-Schemas (0 LLM).

        Represents each Level-2 schema as a unit vector over its shared typed-relation stems,
        type keywords, and expected actions (zero hardcoded class names!) and runs deterministic
        farthest-first spherical k-means to crystallize higher-level abstract super-categories.
        """
        n_s = len(self.schemas)
        if n_s < 2:
            self.super_schemas = []
            self.schema_to_super = {}
            return []

        k = max(2, min(int(num_super_schemas), max(2, n_s // 2)))
        # Build feature vocabulary over relations, relation stems, type keywords, and actions
        vocab: dict[str, int] = {}
        schema_feats: list[dict[str, float]] = []
        for s in self.schemas:
            f: dict[str, float] = {}
            for rel, prev in s.expected_relations:
                f[f"rel:{rel}"] = f.get(f"rel:{rel}", 0.0) + prev * 1.4
                for pt in rel.split("_"):
                    if len(pt) >= 3:
                        st = _simple_stem(pt)
                        f[f"rstem:{st}"] = max(f.get(f"rstem:{st}", 0.0), prev * 0.9)
            for idx_t, kw in enumerate(s.type_keywords[:8]):
                st = _simple_stem(kw)
                if len(st) >= 3:
                    w = 1.1 / (1.0 + 0.25 * idx_t)
                    f[f"type:{st}"] = max(f.get(f"type:{st}", 0.0), w)
            for act, prev in s.expected_actions[:6]:
                f[f"act:{_simple_stem(act)}"] = prev * 0.8
            for feat_key in f:
                if feat_key not in vocab:
                    vocab[feat_key] = len(vocab)
            schema_feats.append(f)

        dim = len(vocab)
        if dim == 0:
            return []

        mat = np.zeros((n_s, dim), dtype=np.float32)
        for i, f in enumerate(schema_feats):
            for feat_key, w in f.items():
                mat[i, vocab[feat_key]] = float(w)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms > 1e-8, norms, 1.0)
        mat = mat / norms

        # Deterministic member-weighted farthest-first initialization
        member_w = np.log1p(np.array([s.member_count for s in self.schemas], dtype=np.float32))
        chosen = [int(np.argmax(member_w))]
        while len(chosen) < k:
            sims = mat @ mat[chosen].T
            max_sim = sims.max(axis=1)
            scores = (1.0 - max_sim) * member_w
            for c in chosen:
                scores[c] = -1.0
            nxt = int(np.argmax(scores))
            if scores[nxt] <= 0.0:
                break
            chosen.append(nxt)

        centers = mat[chosen].copy()
        labels = np.zeros(n_s, dtype=np.int32)
        for _ in range(max_iters):
            sims = mat @ centers.T
            new_labels = np.argmax(sims, axis=1).astype(np.int32)
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels
            for ci in range(centers.shape[0]):
                idx_m = np.flatnonzero(labels == ci)
                if idx_m.size > 0:
                    cvec = mat[idx_m].mean(axis=0)
                    cn = float(np.linalg.norm(cvec))
                    if cn > 1e-8:
                        centers[ci] = cvec / cn

        supers: list[SuperSchema] = []
        for ci in range(centers.shape[0]):
            idx_m = np.flatnonzero(labels == ci)
            if idx_m.size == 0:
                continue
            children = [self.schemas[i] for i in idx_m.tolist()]
            children.sort(key=lambda s: -s.member_count)
            total_m = sum(s.member_count for s in children)
            rel_agg: Counter[str] = Counter()
            kw_agg: Counter[str] = Counter()
            for ch in children:
                for r, p in ch.expected_relations[:6]:
                    rel_agg[r] += p
                for kw in ch.type_keywords[:4]:
                    kw_agg[kw] += 1
            n_ch = max(1, len(children))
            shared_rels = [(r, round(val / n_ch, 3)) for r, val in rel_agg.most_common(6)]
            shared_kws = [w for w, _ in kw_agg.most_common(6)]
            coh = float((mat[idx_m] @ centers[ci]).mean())
            head_lbl = " / ".join(w.replace("_", " ").title() for w in shared_kws[:3])
            if not head_lbl:
                head_lbl = " / ".join(ch.name.split("(")[0].strip() for ch in children[:2])
            sid = f"super_l3_{ci:02d}"
            sdr_toks = [f"rel:{r}" for r, _ in shared_rels] + [f"type:{_simple_stem(w)}" for w in shared_kws]
            supers.append(
                SuperSchema(
                    super_id=sid,
                    level=3,
                    name=f"L3: {head_lbl}",
                    child_schema_ids=[ch.schema_id for ch in children],
                    shared_relations=shared_rels,
                    shared_type_keywords=shared_kws,
                    total_members=total_m,
                    coherence=round(coh, 4),
                    prototype_sdr=_encode_schema_sdr(sdr_toks),
                )
            )

        supers.sort(key=lambda sup: -sup.total_members)
        self.super_schemas = supers
        self.schema_to_super = {
            cid: sup.super_id for sup in supers for cid in sup.child_schema_ids
        }
        self.metadata["num_super_schemas_l3"] = len(supers)
        return supers

    def super_schema_of(self, schema_id: str) -> SuperSchema | None:
        sup_id = self.schema_to_super.get(schema_id)
        if not sup_id:
            return None
        for sup in self.super_schemas:
            if sup.super_id == sup_id:
                return sup
        return None

    def concept_hierarchy(self, store: Any, cid: str) -> dict[str, Any]:
        """Return the full 3-level cortical abstraction path (L1 Concept -> L2 Schema -> L3 Super-Schema)."""
        inferred = self.infer_schema(store, cid)
        if inferred is None:
            return {"concept": cid, "level2_schema": None, "level3_super_schema": None}
        l2, conf, method = inferred
        l3 = self.super_schema_of(l2.schema_id)
        return {
            "concept": cid,
            "level2_schema": l2.name,
            "level2_id": l2.schema_id,
            "level2_confidence": conf,
            "level2_method": method,
            "level3_super_schema": l3.name if l3 else None,
            "level3_id": l3.super_id if l3 else None,
            "sibling_l2_schemas": (
                [self.by_id[sid].name for sid in l3.child_schema_ids if sid in self.by_id][:6]
                if l3
                else []
            ),
        }

    def infer_schema(self, store: Any, cid: str) -> tuple[EntitySchema, float, str] | None:
        """Infer the best Level-2 Entity Schema for known OR brand-new novel concept ``cid`` (0 LLM)."""
        if not self.schemas:
            return None

        # 1. Direct REM cluster membership
        direct_sid = self.concept_to_schema.get(cid)
        if direct_sid and direct_sid in self.by_id:
            s = self.by_id[direct_sid]
            return s, max(0.75, s.coherence), "cluster_member"

        # 2. Gather zero-shot signals: outgoing typed relations + WordNet is_a + lead definition nouns
        out_rels = {
            r for r, _ in store.typed_relations_of(cid, direction="out")
            if not r.startswith("induced:") and r != "is_a"
        }
        isa_targets = {dst.replace("_", " ") for dst, _, _ in store.step_typed(cid, "is_a", top_k=6)}
        rec = store.get(cid)
        desc = (rec.description or "") if rec else ""
        if not desc and rec and rec.facts:
            desc = str(rec.facts.get("define", ""))
        lead_nouns = set(_extract_lead_type_nouns(desc))
        all_type_stems = {_simple_stem(w) for w in (isa_targets | lead_nouns) if len(w) >= 3}

        if not out_rels and not all_type_stems:
            return None

        best: tuple[float, EntitySchema, str] | None = None
        for s in self.schemas:
            rel_score = sum(prev for r, prev in s.expected_relations if r in out_rels)
            s_type_stems = {_simple_stem(w) for w in s.type_keywords if len(w) >= 3}
            type_hits = len(all_type_stems & s_type_stems)
            # Strong bonus if the schema's #1 primary type keyword matches directly (e.g. "country" -> Country)
            primary_hit = (
                1.0
                if s.type_keywords and _simple_stem(s.type_keywords[0]) in all_type_stems
                else 0.0
            )
            score = 0.85 * rel_score + 0.55 * type_hits + 0.65 * primary_hit
            if score >= 0.65:
                method = "typed_relations" if rel_score >= type_hits else "zero_shot_type"
                if best is None or score > best[0]:
                    best = (score, s, method)

        if best is None:
            return None
        conf = round(min(0.99, best[0] / (best[0] + 0.7)), 3)
        return best[1], conf, best[2]

    def missing_expected_slots(
        self, store: Any, cid: str, *, top_k: int = 6, min_prevalence: float = 0.15
    ) -> tuple[EntitySchema | None, list[tuple[str, float]]]:
        """Return ``(schema, [(missing_relation, prevalence), ...])`` for ``cid`` (0 LLM)."""
        inferred = self.infer_schema(store, cid)
        if inferred is None:
            return None, []
        schema, _, _ = inferred
        present = {
            r for r, _ in store.typed_relations_of(cid, direction="out")
            if not r.startswith("induced:")
        }
        missing = [
            (r, p) for r, p in schema.expected_relations
            if p >= min_prevalence and r not in present
        ]
        return schema, missing[:top_k]

    def check_slot_compatibility(
        self, store: Any, cid: str, queried_attr: str
    ) -> dict[str, Any]:
        """Check whether ``queried_attr`` is structurally compatible with ``cid``'s Level-2 Schema."""
        inferred = self.infer_schema(store, cid)
        if inferred is None:
            return {"status": "UNKNOWN", "schema": None, "reason": "no_schema_for_concept"}
        schema, conf, method = inferred
        q_stem = _simple_stem(queried_attr)
        q_slug = _slugify(queried_attr)

        # Does this concept's own schema expect this relation or action?
        own_rel_prev = max(
            (
                p
                for r, p in schema.expected_relations
                if r == q_slug or q_stem in {_simple_stem(pt) for pt in r.split("_")}
            ),
            default=0.0,
        )
        own_act_prev = max(
            (p for a, p in schema.expected_actions if _simple_stem(a) == q_stem),
            default=0.0,
        )
        if own_rel_prev >= 0.15 or own_act_prev >= 0.08:
            return {
                "status": "COMPATIBLE",
                "schema_id": schema.schema_id,
                "schema_name": schema.name,
                "confidence": conf,
                "method": method,
                "own_prevalence": round(max(own_rel_prev, own_act_prev), 3),
            }

        # Check if OTHER schemas strongly own this relation/action while cid's schema does NOT
        other_rels = self._rel_to_schemas.get(q_slug) or self._rel_to_schemas.get(q_stem) or {}
        other_acts = self._act_to_schemas.get(q_stem) or {}
        strongest_other_sid = ""
        strongest_other_prev = 0.0
        for sid, prev in (*other_rels.items(), *other_acts.items()):
            if sid != schema.schema_id and prev > strongest_other_prev:
                strongest_other_prev = prev
                strongest_other_sid = sid

        if strongest_other_sid and strongest_other_prev >= 0.25:
            other_s = self.by_id[strongest_other_sid]
            return {
                "status": "SCHEMA_MISMATCH",
                "schema_id": schema.schema_id,
                "schema_name": schema.name,
                "expected_by_schema": other_s.name,
                "expected_by_prevalence": round(strongest_other_prev, 3),
                "confidence": conf,
            }

        return {
            "status": "UNEXPECTED_SLOT",
            "schema_id": schema.schema_id,
            "schema_name": schema.name,
            "confidence": conf,
        }

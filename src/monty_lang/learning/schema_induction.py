"""Level-2 Hierarchical Schema Induction & Analogical Transfer for Monty.

Implements three biological capabilities missing from flat knowledge graphs:
  1. **Semantic Type Abstraction (IS-A roles):** Maps concrete concepts (e.g.,
     ``recurrent_laryngeal_nerve``, ``ulnar_nerve``, ``sciatic_nerve``) to
     canonical abstract functional categories (``motor_nerve`` / ``nerve``),
     using both extracted functional types and embedding-based type unification.
  2. **REM Sleep Schema Mining (0-LLM):** Scans Monty's verified causal graph for
     recurring multi-hop structural motifs across distinct episodes/domains and
     lifts them into reusable ``Level2Schema`` templates — automatically
     identifying **invariant hubs** (e.g. ``motor_cortex``) vs **variable slots**
     (e.g. ``[neural_tract]``, ``[motor_nerve]``, ``[muscle]``).
  3. **Hypothesis-First Analogical Transfer (0-LLM):** When Monty encounters an
     unseen topic (e.g. ``brain control of feet``), it retrieves the matching
     Level-2 schema *before* querying the LLM, instantiates a top-down
     ``SchemaHypothesis`` with invariant anchors already filled and variable
     slots explicitly marked as ``?[type]``, and enables 2-4 surgical slot-filling
     questions instead of learning from scratch in 10 turns!
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from monty_lang.naming import slugify as _slugify

if TYPE_CHECKING:
    from monty_lang.learning.cortical_brain import CorticalBrain
    from monty_lang.llm_bridge.client import LLMBridge


# A schema must match a topic this many standard deviations better than chance.
_CHANCE_SIGMAS = 3.3

# Generic English meta-nouns that carry little category meaning on their own
# (purely linguistic, zero domain-specific words!).
_GENERIC_TAIL_WORDS = {
    "system",
    "mechanism",
    "process",
    "activity",
    "level",
    "rate",
    "output",
    "input",
    "value",
    "state",
    "change",
    "action",
    "response",
    "control",
    "function",
    "factor",
    "effect",
    "property",
    "ratio",
}


def _singularize_word(word: str) -> str:
    """Purely grammatical English singularization (zero domain-specific word lists)."""
    w = word.lower().strip()
    if len(w) <= 3:
        return w
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith(("ches", "shes", "xes", "zes", "sses")) and len(w) > 5:
        return w[:-2]
    if w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


def _clean_episode_topic(scope: str) -> str:
    """Turn an episode scope like 'explore:redis_application_cache' into clean English."""
    s = scope.strip().removeprefix("explore:")
    if ":t" in s:
        s = s.rsplit(":t", 1)[0]
    return s.replace("_", " ").strip()


def _unit_vec(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / n) if n > 1e-8 else v


def canonicalize_type_label(raw_type: str, concept_id: str = "") -> str:
    """Domain-agnostic functional category normalizer using pure morphology only."""
    cand = _slugify(raw_type) if raw_type else ""
    if cand:
        toks = [t for t in cand.split("_") if t]
        if toks:
            toks[-1] = _singularize_word(toks[-1])
            if len(toks) <= 2 and toks[-1] not in _GENERIC_TAIL_WORDS:
                return "_".join(toks)
            tail = toks[-1]
            if tail not in _GENERIC_TAIL_WORDS and len(tail) >= 4:
                return tail
            return "_".join(toks[-2:])

    # Fallback: infer head noun from concept_id purely morphologically
    cid = _slugify(concept_id)
    if not cid:
        return "entity"
    toks = [t for t in cid.split("_") if t]
    if not toks:
        return "entity"
    toks[-1] = _singularize_word(toks[-1])
    tail = toks[-1]
    if tail not in _GENERIC_TAIL_WORDS and len(tail) >= 4:
        return tail
    return "_".join(toks[-2:]) if len(toks) >= 2 else tail


@dataclass
class SchemaInstance:
    """One concrete grounded causal path that supports a Level-2 Schema."""

    nodes: list[str]
    relations: list[str]
    polarities: list[int]
    doc_ids: list[str] = field(default_factory=list)
    episode_scopes: list[str] = field(default_factory=list)


@dataclass
class Level2Schema:
    """An abstract Level-2 causal template induced from >=2 concrete Monty episodes."""

    schema_id: str
    name: str
    slot_types: list[str]
    invariant_anchors: dict[int, str]  # slot_index -> concrete hub node shared across instances
    edge_polarities: list[int]
    edge_relations: list[str]
    instances: list[SchemaInstance] = field(default_factory=list)
    confidence: float = 0.0
    prototype_vec: list[float] | None = None
    topic_prototype_vec: list[float] | None = None
    episode_topics: list[str] = field(default_factory=list)
    abstraction_level: str = "fine"  # "fine" or "coarse"

    @property
    def num_hops(self) -> int:
        return len(self.edge_polarities)

    @property
    def support(self) -> int:
        return len(self.instances)

    def format_template(self) -> str:
        parts: list[str] = []
        for i, stype in enumerate(self.slot_types):
            if i in self.invariant_anchors:
                parts.append(self.invariant_anchors[i])
            else:
                parts.append(f"[{stype}]")
            if i < len(self.edge_polarities):
                sign = "+1" if self.edge_polarities[i] > 0 else "-1"
                rel = self.edge_relations[i] if i < len(self.edge_relations) else "affects"
                parts.append(f"--[{rel}, {sign}]-->")
        return " ".join(parts)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "schema_id": self.schema_id,
            "name": self.name,
            "template": self.format_template(),
            "slot_types": list(self.slot_types),
            "invariant_anchors": {str(k): v for k, v in self.invariant_anchors.items()},
            "edge_polarities": list(self.edge_polarities),
            "edge_relations": list(self.edge_relations),
            "support": self.support,
            "confidence": round(self.confidence, 3),
            "abstraction_level": self.abstraction_level,
            "episode_topics": list(self.episode_topics),
            "instances": [
                {
                    "nodes": inst.nodes,
                    "relations": inst.relations,
                    "polarities": inst.polarities,
                }
                for inst in self.instances[:6]
            ],
        }


@dataclass
class SchemaHypothesis:
    """Top-down 0-LLM structural prediction generated BEFORE querying the LLM."""

    matched: bool
    schema_id: str
    schema_name: str
    template: str
    match_score: float
    predicted_slots: list[dict[str, Any]]  # {index, slot_type, status: 'invariant'|'missing', value, analogies}
    edge_polarities: list[int]
    edge_relations: list[str]
    source_instances: list[list[str]]
    llm_chat_calls: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SchemaInductionEngine:
    """Mines Level-2 abstract schemas from Monty's causal graph and generates 0-LLM hypotheses."""

    def __init__(self, bridge: LLMBridge) -> None:
        self.bridge = bridge

    def unify_types_semantically(self, kg_brain: CorticalBrain) -> dict[str, str]:
        """Ensure every node in kg_brain has a clean canonical Level-2 type label."""
        raw_types: dict[str, str] = {}
        for cid in list(kg_brain.concept_descs.keys()):
            raw = kg_brain.concept_types.get(cid, "")
            raw_types[cid] = canonicalize_type_label(raw, concept_id=cid)

        # Also include any edge endpoints not yet in concept_descs
        for src, tgt in kg_brain.edges:
            for cid in (src, tgt):
                if cid not in raw_types:
                    raw = kg_brain.concept_types.get(cid, "")
                    raw_types[cid] = canonicalize_type_label(raw, concept_id=cid)

        # On live embeddings, merge tight synonym type labels (cosine >= 0.89)
        # purely via embedding geometry — ZERO hand-coded domain dictionaries!
        unique_types = sorted(set(raw_types.values()))
        remap: dict[str, str] = {t: t for t in unique_types}
        if not self.bridge.config.is_offline and 2 <= len(unique_types) <= 80:
            vecs = self.bridge.embed([t.replace("_", " ") for t in unique_types])
            order = sorted(range(len(unique_types)), key=lambda i: (len(unique_types[i]), unique_types[i]))
            canon_indices: list[int] = []
            for idx in order:
                t_name = unique_types[idx]
                v = _unit_vec(vecs[idx])
                merged = False
                for c_idx in canon_indices:
                    c_vec = _unit_vec(vecs[c_idx])
                    if float(np.dot(v, c_vec)) >= 0.89:
                        remap[t_name] = unique_types[c_idx]
                        merged = True
                        break
                if not merged:
                    canon_indices.append(idx)

        for cid, t_lbl in raw_types.items():
            kg_brain.concept_types[cid] = remap.get(t_lbl, t_lbl)
        return kg_brain.concept_types

    def _cluster_nodes_unsupervised(
        self,
        kg_brain: CorticalBrain,
        node_ids: list[str],
    ) -> dict[str, str]:
        """100% domain-agnostic Tier-2 coarse abstraction via mean-centered REM clustering.

        Discovers coarse functional superclasses purely from embedding geometry of
        nodes + descriptions (average-linkage agglomerative clustering) — zero
        hardcoded biology, physics, or domain keyword lists!
        """
        if len(node_ids) < 3:
            return {
                nid: kg_brain.concept_types.get(nid, canonicalize_type_label("", nid))
                for nid in node_ids
            }

        texts = [
            f"{nid.replace('_', ' ')} ({kg_brain.concept_types.get(nid, '')}): "
            f"{kg_brain.concept_descs.get(nid, '')[:120]}"
            for nid in node_ids
        ]
        vecs = self.bridge.embed(texts)
        # Mean-center (just like NREM!) to strip out the anisotropic global cone!
        centered = vecs - np.mean(vecs, axis=0, keepdims=True)
        norms = np.linalg.norm(centered, axis=1, keepdims=True)
        norms = np.where(norms > 1e-8, norms, 1.0)
        unit = centered / norms
        sim_mat = unit @ unit.T

        merge_thresh = 0.24 if self.bridge.config.is_offline else 0.42
        max_cluster_size = max(4, len(node_ids) // 3)
        clusters: list[list[int]] = [[i] for i in range(len(node_ids))]

        while len(clusters) > 2:
            best_pair: tuple[int, int] | None = None
            best_sim = merge_thresh
            for i in range(len(clusters)):
                ci = clusters[i]
                for j in range(i + 1, len(clusters)):
                    cj = clusters[j]
                    if len(ci) + len(cj) > max_cluster_size:
                        continue
                    sub = sim_mat[np.ix_(ci, cj)]
                    avg_s = float(np.mean(sub))
                    if avg_s > best_sim:
                        best_sim = avg_s
                        best_pair = (i, j)
            if best_pair is None:
                break
            a, b = best_pair
            clusters[a] = clusters[a] + clusters[b]
            clusters.pop(b)

        coarse_map: dict[str, str] = {}
        for members in clusters:
            if len(members) == 1:
                nid = node_ids[members[0]]
                coarse_map[nid] = kg_brain.concept_types.get(
                    nid, canonicalize_type_label("", nid)
                )
            else:
                # Name cluster from its geometric medoid's fine type (0 domain hardcoding!)
                sub = sim_mat[np.ix_(members, members)]
                medoid_local = int(np.argmax(np.mean(sub, axis=1)))
                medoid_nid = node_ids[members[medoid_local]]
                base_lbl = kg_brain.concept_types.get(
                    medoid_nid, canonicalize_type_label("", medoid_nid)
                )
                lbl = f"cluster_{base_lbl}"
                for idx in members:
                    coarse_map[node_ids[idx]] = lbl
        return coarse_map

    def mine_schemas(
        self,
        kg_brain: CorticalBrain,
        *,
        min_hops: int = 1,
        max_hops: int = 4,
        min_support: int = 2,
    ) -> list[Level2Schema]:
        """0-LLM REM Sleep Schema Mining: extract recurring causal motifs from Monty's graph."""
        if len(kg_brain.edges) < min_hops:
            return list(kg_brain.schemas.values())

        self.unify_types_semantically(kg_brain)

        def _episode_scope(doc_id: str) -> str:
            if ":t" in doc_id:
                return doc_id.rsplit(":t", 1)[0]
            return doc_id

        # Build adjacency list carrying the set of episodes that confirmed each edge
        adj: dict[str, list[tuple[str, str, int, str, set[str]]]] = defaultdict(list)
        for (src, tgt), edge in kg_brain.edges.items():
            e_scopes = set(getattr(edge, "episodes", None) or [])
            e_scopes.add(_episode_scope(edge.doc_id))
            adj[src].append((tgt, edge.relation, int(edge.polarity), edge.doc_id, e_scopes))

        # Enumerate episode-coherent simple directed paths of length min_hops..max_hops:
        # require non-empty intersection of episode scopes along the path so shared hub edges
        # (like motor_cortex -> corticospinal_tract observed in both hands and feet) bridge
        # cleanly, while single-episode edges still never bleed across unrelated organs!
        paths: list[SchemaInstance] = []
        max_paths_cap = 2000

        def _dfs(
            nodes: list[str],
            rels: list[str],
            pols: list[int],
            docs: list[str],
            common_scopes: set[str] | None,
        ) -> None:
            if len(paths) >= max_paths_cap:
                return
            hops = len(pols)
            if hops >= min_hops:
                paths.append(
                    SchemaInstance(
                        nodes=list(nodes),
                        relations=list(rels),
                        polarities=list(pols),
                        doc_ids=list(docs),
                        episode_scopes=sorted(common_scopes or ()),
                    )
                )
            if hops >= max_hops:
                return
            cur = nodes[-1]
            for nxt, rel, pol, doc_id, e_scopes in adj.get(cur, ()):
                if nxt in nodes:
                    continue
                next_scopes = e_scopes if common_scopes is None else (common_scopes & e_scopes)
                if not next_scopes:
                    continue
                nodes.append(nxt)
                rels.append(rel)
                pols.append(pol)
                docs.append(doc_id)
                _dfs(nodes, rels, pols, docs, next_scopes)
                nodes.pop()
                rels.pop()
                pols.pop()
                docs.pop()

        for start_node in sorted(adj.keys()):
            _dfs([start_node], [], [], [], None)
            if len(paths) >= max_paths_cap:
                break

        def _are_near_duplicate_nodes(a: str, b: str) -> bool:
            if a == b:
                return True
            return (a in b or b in a) and min(len(a), len(b)) >= 5

        active_nodes = sorted({n for inst in paths for n in inst.nodes})
        coarse_types = self._cluster_nodes_unsupervised(kg_brain, active_nodes)

        def _extract_candidates(
            tier_level: str,
        ) -> list[Level2Schema]:
            grouped: dict[tuple[tuple[str, ...], tuple[int, ...]], list[SchemaInstance]] = defaultdict(list)
            for inst in paths:
                if tier_level == "fine":
                    stypes = tuple(
                        kg_brain.concept_types.get(n, canonicalize_type_label("", n))
                        for n in inst.nodes
                    )
                else:
                    stypes = tuple(
                        coarse_types.get(
                            n, kg_brain.concept_types.get(n, canonicalize_type_label("", n))
                        )
                        for n in inst.nodes
                    )
                if len(set(stypes)) < 2:
                    continue
                sig = (stypes, tuple(inst.polarities))
                grouped[sig].append(inst)

            out: list[Level2Schema] = []
            for (stypes, pols), insts in grouped.items():
                # Deduplicate instances: require at least 1 slot with genuinely distinct
                # non-substring concrete entities
                diverse: list[SchemaInstance] = []
                for inst in insts:
                    if all(
                        any(
                            not _are_near_duplicate_nodes(a, b)
                            for a, b in zip(inst.nodes, prev.nodes, strict=True)
                        )
                        for prev in diverse
                    ):
                        diverse.append(inst)

                if len(diverse) < min_support:
                    continue

                # Require >= min_support DISTINCT episodes/topics so one single episode
                # (e.g. stator_voltage vs internal_emf in one generator run) cannot self-induce!
                ep_union: set[str] = set()
                for inst in diverse:
                    if inst.episode_scopes:
                        ep_union.update(inst.episode_scopes)
                    elif inst.doc_ids:
                        ep_union.add(_episode_scope(inst.doc_ids[0]))
                if len(ep_union) < min_support:
                    continue

                ep_topics = sorted({_clean_episode_topic(ep) for ep in ep_union if ep})

                # For coarse superclass schemas on live embeddings, verify the supporting
                # episode topics are actually in the same broad domain (avg pairwise sim >= 0.54)
                # so engines unify with engines, NOT engines with human organs!
                if tier_level == "coarse" and not self.bridge.config.is_offline and len(ep_topics) >= 2:
                    t_vecs = [_unit_vec(v) for v in self.bridge.embed(ep_topics[:6])]
                    sims = [
                        float(np.dot(t_vecs[i], t_vecs[j]))
                        for i in range(len(t_vecs))
                        for j in range(i + 1, len(t_vecs))
                    ]
                    if sims and (sum(sims) / len(sims)) < 0.54:
                        continue

                # Detect invariant anchors (same exact concrete node across >=75% of instances)
                invariant_anchors: dict[int, str] = {}
                for slot_idx in range(len(stypes)):
                    counts: dict[str, int] = defaultdict(int)
                    for inst in diverse:
                        counts[inst.nodes[slot_idx]] += 1
                    top_node, top_cnt = max(counts.items(), key=lambda kv: kv[1])
                    if top_cnt >= max(2, int(np.ceil(0.75 * len(diverse)))):
                        invariant_anchors[slot_idx] = top_node

                if len(invariant_anchors) == len(stypes):
                    continue
                # For 1-hop laws (star-shaped hub motifs like cache_hit -> [load]), require a
                # genuine invariant hub shared across >=2 distinct episodes!
                if len(pols) == 1 and not invariant_anchors:
                    continue

                rep_rels: list[str] = []
                for h in range(len(pols)):
                    rcounts: dict[str, int] = defaultdict(int)
                    for inst in diverse:
                        rcounts[inst.relations[h]] += 1
                    rep_rels.append(max(rcounts.items(), key=lambda kv: kv[1])[0])

                first_lbl = invariant_anchors.get(0, stypes[0])
                last_lbl = invariant_anchors.get(len(stypes) - 1, stypes[-1])
                prefix = "schema" if tier_level == "fine" else "coarse_schema"
                schema_id = _slugify(f"{prefix}_{first_lbl}_to_{last_lbl}_{len(pols)}hop")
                tag = "" if tier_level == "fine" else " [Coarse]"
                pretty_name = f"{first_lbl.replace('_', ' ').title()} -> {last_lbl.replace('_', ' ').title()} ({len(pols)}-hop{tag})"
                conf = min(
                    0.99,
                    (0.55 if tier_level == "fine" else 0.45)
                    + 0.14 * len(diverse)
                    + 0.05 * len(pols),
                )

                out.append(
                    Level2Schema(
                        schema_id=schema_id,
                        name=pretty_name,
                        slot_types=list(stypes),
                        invariant_anchors=invariant_anchors,
                        edge_polarities=list(pols),
                        edge_relations=rep_rels,
                        instances=diverse,
                        confidence=conf,
                        episode_topics=ep_topics,
                        abstraction_level=tier_level,
                    )
                )
            return out

        fine_candidates = _extract_candidates("fine")
        coarse_candidates = _extract_candidates("coarse")

        # Drop coarse schemas whose concrete instance sets are already covered by a fine schema
        fine_node_sets = [
            frozenset(tuple(inst.nodes) for inst in s.instances) for s in fine_candidates
        ]
        filtered_coarse = [
            cs
            for cs in coarse_candidates
            if not any(
                frozenset(tuple(inst.nodes) for inst in cs.instances).issubset(fns)
                for fns in fine_node_sets
            )
        ]

        candidates = fine_candidates + filtered_coarse

        # Prefer multi-hop (>=2) over 1-hop hub laws, then fine > coarse, then longer & higher-support
        candidates.sort(
            key=lambda s: (
                1 if s.num_hops >= 2 else 0,
                1 if s.abstraction_level == "fine" else 0,
                s.num_hops,
                s.support,
                len(s.invariant_anchors),
            ),
            reverse=True,
        )
        kept: list[Level2Schema] = []
        for cand in candidates:
            subsumed = False
            c_sig = list(zip(cand.slot_types, strict=True))
            for k in kept:
                if (
                    k.abstraction_level == cand.abstraction_level
                    and k.num_hops > cand.num_hops
                    and k.support >= cand.support
                ):
                    for offset in range(len(k.slot_types) - len(cand.slot_types) + 1):
                        if (
                            k.slot_types[offset : offset + len(cand.slot_types)] == cand.slot_types
                            and k.edge_polarities[offset : offset + len(cand.edge_polarities)]
                            == cand.edge_polarities
                        ):
                            subsumed = True
                            break
                if subsumed:
                    break
            if not subsumed and c_sig:
                kept.append(cand)

        # Embed clean, non-boilerplate component & topic descriptors (NO generic
        # "Causal pathway schema" prefix that inflates cross-domain cosine similarity!)
        if kept:
            comp_descs: list[str] = []
            topic_descs: list[str] = []
            for sch in kept:
                concrete_terms = list(
                    dict.fromkeys(
                        n.replace("_", " ")
                        for inst in sch.instances[:4]
                        for n in inst.nodes
                    )
                )
                comp_descs.append(", ".join(concrete_terms))
                real_topics = [
                    t for t in sch.episode_topics if t and not t.startswith("doc ")
                ]
                topic_descs.append(
                    ", ".join(real_topics) if real_topics else ", ".join(concrete_terms[:6])
                )
            comp_vecs = self.bridge.embed(comp_descs)
            topic_vecs = self.bridge.embed(topic_descs)
            for sch, cv, tv in zip(kept, comp_vecs, topic_vecs, strict=True):
                sch.prototype_vec = _unit_vec(cv).tolist()
                sch.topic_prototype_vec = _unit_vec(tv).tolist()

        # Store induced schemas on kg_brain (replacing stale signatures cleanly)
        kg_brain.schemas = {s.schema_id: s for s in kept[:25]}
        return kept[:25]

    def propose_hypothesis(
        self,
        topic: str,
        kg_brain: CorticalBrain,
        *,
        min_similarity: float | None = None,
    ) -> SchemaHypothesis | None:
        """0-LLM Top-Down Prediction: match an unseen topic to Monty's Level-2 Schemas."""
        from monty_lang.learning.schema_columns import schema_similarity

        if not kg_brain.schemas:
            return None

        dim = self.bridge.config.embedding_dim
        if min_similarity is not None:
            thresh = min_similarity
        elif self.bridge.config.is_local:
            # Cosines of unrelated directions have a standard deviation of 1/sqrt(dim).
            thresh = _CHANCE_SIGMAS / float(np.sqrt(dim))
        else:
            thresh = 0.12 if self.bridge.config.is_offline else 0.68
        topic_clean = topic.strip()
        q_vec = _unit_vec(self.bridge.embed([topic_clean])[0])
        topic_tokens = set(re.findall(r"[a-z0-9]+", topic_clean.lower()))

        best_sch: Level2Schema | None = None
        best_score = -1.0

        similarity = schema_similarity(kg_brain.store, q_vec)
        for sch in kg_brain.schemas.values():
            scores = similarity.get(sch.schema_id)
            if not scores or "schema_components" not in scores:
                continue
            comp_sim = scores["schema_components"]
            base_sim = 0.60 * scores.get("schema_topic", comp_sim) + 0.40 * comp_sim

            # Mild lexical bonus ONLY when genuine domain words overlap (no free hop inflation!)
            schema_words = set(
                re.findall(
                    r"[a-z0-9]+",
                    " ".join(
                        sch.slot_types
                        + list(sch.invariant_anchors.values())
                        + getattr(sch, "episode_topics", [])
                        + [n for inst in sch.instances[:4] for n in inst.nodes]
                    ).lower(),
                )
            )
            overlap = len(
                (topic_tokens & schema_words)
                - {
                    "the", "and", "for", "with", "how", "does", "our", "my",
                    "into", "from", "work", "system", "control", "human", "doc",
                }
            )
            tier_bonus = 0.02 if getattr(sch, "abstraction_level", "fine") == "fine" else 0.0
            score = base_sim + 0.03 * min(overlap, 2) + tier_bonus
            if score > best_score:
                best_score = score
                best_sch = sch

        if best_sch is None or best_score < thresh:
            return None

        # Construct the 0-LLM Top-Down Hypothesis!
        predicted_slots: list[dict[str, Any]] = []
        for idx, stype in enumerate(best_sch.slot_types):
            analogies = list(
                dict.fromkeys(inst.nodes[idx] for inst in best_sch.instances if idx < len(inst.nodes))
            )
            if idx in best_sch.invariant_anchors:
                predicted_slots.append(
                    {
                        "index": idx,
                        "slot_type": stype,
                        "status": "invariant",
                        "value": best_sch.invariant_anchors[idx],
                        "analogies": analogies[:4],
                    }
                )
            else:
                predicted_slots.append(
                    {
                        "index": idx,
                        "slot_type": stype,
                        "status": "missing",
                        "value": f"?[{stype} for {topic_clean}]",
                        "analogies": analogies[:4],
                    }
                )

        return SchemaHypothesis(
            matched=True,
            schema_id=best_sch.schema_id,
            schema_name=best_sch.name,
            template=best_sch.format_template(),
            match_score=round(float(best_score), 3),
            predicted_slots=predicted_slots,
            edge_polarities=list(best_sch.edge_polarities),
            edge_relations=list(best_sch.edge_relations),
            source_instances=[list(inst.nodes) for inst in best_sch.instances[:4]],
            llm_chat_calls=0,
        )

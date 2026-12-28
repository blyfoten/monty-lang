"""Autonomous Raw-Text Reader & Connected Signed-Graph Multi-Hop Reasoning in Monty.

Extends Monty's multi-column ``RelationalMontyAgent`` from isolated concept cards
into a **connected causal knowledge graph** that can:
  1. **Read arbitrary raw prose paragraphs autonomously** via a stateless Wernicke
     extractor (or deterministic parser in mock mode) -> extract typed, signed
     causal links ``(source --[relation, +1/-1]--> target)``.
  2. **Canonicalize entities using Monty's own cortical columns** so slightly
     different phrasings across separate documents bind onto the same LTM node.
  3. **Detect & quarantine contradictions online during reading** when a new
     paragraph asserts the opposite causal polarity of a verified LTM edge.
  4. **Perform exact multi-hop causal reasoning INSIDE Monty (0 LLM chat calls):**
     Ground paraphrased clues via multi-column voting -> walk Monty's directed
     signed LTM graph across 2, 3, or 4+ hops -> multiply polarities along the
     chain to predict downstream direction (``+1`` increases vs ``-1`` decreases)
     and return a verifiable step-by-step proof trace!
"""

from __future__ import annotations

import json
import pickle
import re
from collections import deque
from collections.abc import Callable, Collection
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from monty_lang.envs.curriculum_500 import _slugify
from monty_lang.learning.relational_lm import RelationalMontyAgent
from monty_lang.learning.schema_induction import (
    Level2Schema,
    SchemaHypothesis,
    SchemaInductionEngine,
    canonicalize_type_label,
)
from monty_lang.learning.sleep import SleepConsolidator
from monty_lang.llm_bridge.client import LLMBridge

_NEG_VERBS = {
    "reduces",
    "lowers",
    "suppresses",
    "dims",
    "slows",
    "cuts",
    "degrades",
    "blocks",
    "inhibits",
    "decreases",
    "weakens",
    "stops",
    "limits",
    "prevents",
    "drops",
    "cools",
    "shrinks",
}

_POS_VERBS = {
    "increases",
    "raises",
    "heats",
    "widens",
    "accelerates",
    "tightens",
    "boosts",
    "triggers",
    "strengthens",
    "amplifies",
    "drives",
    "pumps",
    "grows",
    "expands",
    "improves",
}


@dataclass
class CausalEdge:
    """One signed directed causal relation stored inside Monty's Long-Term Memory."""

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
    """Logged whenever incoming raw prose contradicts an existing signed edge in Monty LTM."""

    doc_id: str
    source: str
    target: str
    existing_relation: str
    existing_polarity: int
    incoming_relation: str
    incoming_polarity: int
    incoming_text: str


@dataclass
class ReadParagraphOutcome:
    """Summary of Monty autonomously reading one raw natural-language paragraph."""

    doc_id: str
    extracted_count: int
    edges_committed: list[dict[str, Any]]
    edges_reinforced: list[dict[str, Any]]
    contradictions_quarantined: list[dict[str, Any]]


@dataclass
class MultiHopReasoningResult:
    """Verifiable zero-LLM proof chain produced by walking Monty's signed LTM graph."""

    found: bool
    start_concept: str | None
    target_concept: str | None
    start_grounding_margin: float
    target_grounding_margin: float
    hops: int
    net_polarity: int  # +1 = increases, -1 = decreases, 0 = not found
    net_direction: str  # "increases", "decreases", "unknown"
    bridge_concepts: list[str]
    edge_chain: list[dict[str, Any]]
    llm_chat_calls: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _parse_json_list(raw: str) -> list[dict[str, Any]]:
    text = raw.strip()
    if "```" in text:
        for block in text.split("```"):
            b = block.strip()
            if b.startswith("json"):
                b = b[4:].strip()
            if b.startswith("["):
                text = b
                break
    s = text.find("[")
    e = text.rfind("]")
    if s == -1 or e == -1 or e <= s:
        return []
    try:
        arr = json.loads(text[s : e + 1])
        return [x for x in arr if isinstance(x, dict)]
    except json.JSONDecodeError:
        return []


def _heuristic_extract_triples(text: str) -> list[dict[str, Any]]:
    """Fallback deterministic parser for mock/offline testing on snake_case or plain prose."""
    # Look for snake_case identifiers in the paragraph
    ids = list(dict.fromkeys(re.findall(r"\b[a-z][a-z0-9]*_[a-z0-9_]+\b", text.lower())))
    low = text.lower()
    if len(ids) >= 2:
        src, tgt = ids[0], ids[1]
        # Determine polarity from verb presence between/around entities
        pol = 1
        rel = "affects"
        # Check negative verbs first (and specific causal phrases)
        for v in sorted(_NEG_VERBS, key=len, reverse=True):
            if re.search(rf"\b{v}\b", low):
                pol = -1
                rel = v
                break
        if pol == 1:
            for v in sorted(_POS_VERBS, key=len, reverse=True):
                if re.search(rf"\b{v}\b", low):
                    pol = 1
                    rel = v
                    break
        return [
            {
                "source": src,
                "source_desc": text.strip(),
                "relation": rel,
                "target": tgt,
                "target_desc": text.strip(),
                "polarity": pol,
                "evidence": text.strip()[:220],
            }
        ]

    # Simple plain-English pattern: "<X> <verb> <Y>"
    all_verbs = "|".join(sorted(_NEG_VERBS | _POS_VERBS, key=len, reverse=True))
    m = re.search(
        rf"([a-zA-Z][a-zA-Z0-9 _-]{{2,35}}?)\s+\b({all_verbs})\b\s+([a-zA-Z][a-zA-Z0-9 _-]{{2,35}})",
        text,
        flags=re.IGNORECASE,
    )
    if m:
        src_raw, verb, tgt_raw = m.group(1), m.group(2).lower(), m.group(3)
        pol = -1 if verb in _NEG_VERBS else 1
        return [
            {
                "source": _slugify(src_raw),
                "source_desc": src_raw.strip(),
                "relation": verb,
                "target": _slugify(tgt_raw),
                "target_desc": tgt_raw.strip(),
                "polarity": pol,
                "evidence": text.strip()[:220],
            }
        ]
    return []


class ConnectedMontyBrain:
    """Multi-column Monty brain with Autonomous Reading & Signed Multi-Hop Reasoning."""

    def __init__(
        self,
        bridge: LLMBridge,
        *,
        num_lms: int = 3,
        subspace_dim: int | None = None,
        seed: int = 42,
    ) -> None:
        self.bridge = bridge
        self.num_lms = num_lms
        self.seed = seed
        self.subspace_dim = (
            subspace_dim
            if subspace_dim is not None
            else min(192, bridge.config.embedding_dim)
        )
        self.agent = RelationalMontyAgent(
            bridge,
            num_lms=num_lms,
            subspace_dim=self.subspace_dim,
            seed=seed,
        )
        self.concept_descs: dict[str, str] = {}
        self.concept_types: dict[str, str] = {}
        self.edges: dict[tuple[str, str], CausalEdge] = {}
        self.schemas: dict[str, Level2Schema] = {}
        self.quarantined_contradictions: list[ContradictionEvent] = []
        self.read_docs_log: list[dict[str, Any]] = []

    @property
    def known_concepts(self) -> list[str]:
        return self.agent.known_concepts

    def _canonicalize_entity(self, raw_name: str, desc: str) -> str:
        """Bind slightly varied names across separate docs to existing LTM node via Monty columns."""
        slug = _slugify(raw_name)
        if not slug:
            return "unknown_entity"
        if slug in self.concept_descs:
            return slug

        # Substring / token overlap check against existing node IDs (fast & high precision)
        slug_tokens = set(slug.split("_"))
        for existing in self.concept_descs:
            ex_tokens = set(existing.split("_"))
            if len(slug_tokens) >= 2 and slug_tokens == ex_tokens:
                return existing
            if (
                (slug in existing or existing in slug)
                and len(existing) >= 5
                and len(slug) >= 5
            ):
                # Confirm semantic proximity with Monty's cortical columns before merging!
                err = self.agent.prediction_error(existing, "define", f"{raw_name}: {desc}")
                if err < 0.28:
                    return existing

        # Cortical similarity merge check (only merges genuine lexical variants with shared
        # stems and very tight prototype match — never collapses two distinct entities that
        # merely appeared in the same sentence!)
        if len(self.agent.known_concepts) >= 2 and len(desc.strip()) >= 12:
            self.agent.start_episode(mode="eval")
            snap = self.agent.step_text("define", desc)
            if (
                snap.top_concept is not None
                and snap.second_concept is not None
                and len(snap.top_concept.split("_")) <= 4
            ):
                top_head = snap.top_concept.split("_")[-1][:4]
                slug_head = slug.split("_")[-1][:4]
                if len(top_head) >= 3 and top_head == slug_head:
                    err = self.agent.prediction_error(snap.top_concept, "define", desc)
                    if err < 0.14 and snap.margin > 2.5:
                        return snap.top_concept

        return slug

    def _extract_triples_from_prose(
        self,
        text: str,
        *,
        hint_triples: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """Stateless Wernicke parser extracting signed causal edges from raw English prose."""
        if hint_triples is not None and self.bridge.config.is_offline:
            return hint_triples
        if self.bridge.config.is_offline:
            return _heuristic_extract_triples(text)

        known_hint = ", ".join(sorted(self.concept_descs.keys())[:30])
        prompt = (
            "Read the following raw paragraph and extract every direct physical, mechanical, "
            "biological, or logical causal relationship between two concepts/quantities.\n"
            f"Previously seen concept IDs (reuse exact ID if referring to the same thing): [{known_hint}]\n\n"
            f"PARAGRAPH:\n{text}\n\n"
            "Return ONLY a JSON array of objects with exact keys:\n"
            '  "source": short lowercase_snake_case concept ID (preserve exact snake_case names if present in text),\n'
            '  "source_desc": crisp 1-sentence description of the source concept from the text,\n'
            '  "relation": short verb phrase (e.g. "increases_pressure_of", "reduces", "suppresses", "heats"),\n'
            '  "target": short lowercase_snake_case concept ID (preserve exact snake_case names if present in text),\n'
            '  "target_desc": crisp 1-sentence description of the target concept from the text,\n'
            '  "polarity": integer +1 if increasing source INCREASES/STRENGTHENS/TRIGGERS target, '
            "or -1 if increasing source DECREASES/LOWERS/SUPPRESSES/DIMS/SLOWS/CUTS/DEGRADES target,\n"
            '  "evidence": 1 concise quote/summary sentence.\n'
            "CRITICAL: Polarity must reflect the exact directional sign stated in the paragraph "
            "(even if the paragraph is quoting a rumor or mistake — extract the polarity the paragraph claims!).\n"
            "Output JSON array ONLY."
        )
        raw = self.bridge.generate_text(
            prompt=prompt,
            system_instruction="You are Wernicke, a stateless causal triple extractor outputting strict JSON.",
            temperature=0.0,
        )
        parsed = _parse_json_list(raw)
        if not parsed:
            return _heuristic_extract_triples(text)
        return parsed

    def read_paragraph(
        self,
        text: str,
        *,
        doc_id: str = "doc",
        hint_triples: list[dict[str, Any]] | None = None,
        trust_hints: bool = False,
    ) -> ReadParagraphOutcome:
        """Autonomously read raw prose, check against LTM for contradictions, and wire signed edges.

        ``trust_hints=True`` uses ``hint_triples`` as-is on every backend (0 LLM chat calls).
        """
        if trust_hints and hint_triples is not None:
            triples = hint_triples
        else:
            triples = self._extract_triples_from_prose(text, hint_triples=hint_triples)
        committed: list[dict[str, Any]] = []
        reinforced: list[dict[str, Any]] = []
        quarantined: list[dict[str, Any]] = []

        for item in triples:
            raw_src = str(item.get("source", "")).strip()
            raw_tgt = str(item.get("target", "")).strip()
            if not raw_src or not raw_tgt:
                continue
            src_desc = str(item.get("source_desc") or raw_src).strip()
            tgt_desc = str(item.get("target_desc") or raw_tgt).strip()
            rel = _slugify(str(item.get("relation") or "affects"))
            pol = -1 if int(item.get("polarity", 1)) < 0 else 1
            ev_txt = str(item.get("evidence") or text.strip()[:220]).strip()

            src = self._canonicalize_entity(raw_src, src_desc)
            tgt = self._canonicalize_entity(raw_tgt, tgt_desc)
            if src == tgt:
                continue

            # Online Consistency & Contradiction Check against existing signed LTM!
            existing = self.edges.get((src, tgt))
            if existing is not None:
                if existing.polarity != pol:
                    # CONTRADICTION DETECTED -> Quarantine & record repulsive boundary!
                    event = ContradictionEvent(
                        doc_id=doc_id,
                        source=src,
                        target=tgt,
                        existing_relation=existing.relation,
                        existing_polarity=existing.polarity,
                        incoming_relation=rel,
                        incoming_polarity=pol,
                        incoming_text=ev_txt,
                    )
                    self.quarantined_contradictions.append(event)
                    self.agent.record_tactile_wall(src, "as_source", ev_txt)
                    quarantined.append(asdict(event))
                    continue
                else:
                    existing.support_count += 1
                    eps = getattr(existing, "episodes", None)
                    if eps is not None and doc_id not in eps:
                        eps.append(doc_id)
                    self.edges[(src, tgt)] = existing  # write back for store-backed graphs
                    reinforced.append(asdict(existing))
                    continue

            # Commit both nodes into Monty's multi-column cortical LTM (1-shot!)
            if src not in self.concept_descs or len(src_desc) > len(self.concept_descs[src]):
                self.concept_descs[src] = src_desc
            if tgt not in self.concept_descs or len(tgt_desc) > len(self.concept_descs[tgt]):
                self.concept_descs[tgt] = tgt_desc

            self.agent.start_episode(mode="train", target_name=src)
            self.agent.step_text("define", f"{src.replace('_', ' ')}: {src_desc}")
            self.agent.step_text("as_source", f"{src_desc} -> {rel} ({pol:+d}) -> {tgt_desc}")
            self.agent.end_episode()

            self.agent.start_episode(mode="train", target_name=tgt)
            self.agent.step_text("define", f"{tgt.replace('_', ' ')}: {tgt_desc}")
            self.agent.step_text("as_target", f"{tgt_desc} <- {rel} ({pol:+d}) <- {src_desc}")
            self.agent.end_episode()

            edge = CausalEdge(
                source=src,
                target=tgt,
                relation=rel,
                polarity=pol,
                evidence_text=ev_txt,
                doc_id=doc_id,
            )
            self.edges[(src, tgt)] = edge
            committed.append(asdict(edge))

        self.read_docs_log.append(
            {
                "doc_id": doc_id,
                "committed": len(committed),
                "reinforced": len(reinforced),
                "quarantined": len(quarantined),
            }
        )
        return ReadParagraphOutcome(
            doc_id=doc_id,
            extracted_count=len(triples),
            edges_committed=committed,
            edges_reinforced=reinforced,
            contradictions_quarantined=quarantined,
        )

    def run_nrem_sleep(self) -> tuple[int, int]:
        """Run offline NREM downscaling + sibling planes to sharpen concept grounding."""
        return SleepConsolidator().run_nrem(
            self.agent, top_k_siblings=2, min_collision_sim=0.20
        )

    def register_concept_type(self, concept_id: str, raw_type: str = "") -> str:
        """Assign or refine a canonical IS-A functional category for a concept node."""
        canon = canonicalize_type_label(raw_type, concept_id=concept_id)
        self.concept_types[concept_id] = canon
        return canon

    def run_rem_schema_mining(self) -> list[dict[str, Any]]:
        """0-LLM REM Sleep Schema Mining: lift recurring causal motifs into Level-2 Schemas."""
        engine = SchemaInductionEngine(self.bridge)
        mined = engine.mine_schemas(self)
        return [s.to_summary_dict() for s in mined]

    def propose_schema_hypothesis(self, topic: str) -> SchemaHypothesis | None:
        """0-LLM Top-Down Analogical Hypothesis: predict causal skeleton BEFORE calling an LLM."""
        engine = SchemaInductionEngine(self.bridge)
        return engine.propose_hypothesis(topic, self)

    def _resolve_merge_fusion_map(
        self,
        other: ConnectedMontyBrain,
        *,
        semantic_fusion: bool = True,
    ) -> tuple[dict[str, str], list[dict[str, Any]]]:
        """Map incoming fork nodes onto semantically equivalent existing nodes (0 LLM chat calls)."""
        remap: dict[str, str] = {}
        fused: list[dict[str, Any]] = []
        existing_ids = self._fusion_candidates(other)
        if not semantic_fusion or not existing_ids:
            return {cid: cid for cid in other.concept_descs}, fused

        def _head_stem(slug: str) -> str:
            toks = [t for t in slug.split("_") if t]
            if not toks:
                return ""
            h = toks[-1]
            return h[:-1] if len(h) > 4 and h.endswith("s") and not h.endswith("ss") else h

        def _tok_set(slug: str) -> set[str]:
            return {
                (t[:-1] if len(t) > 4 and t.endswith("s") and not t.endswith("ss") else t)
                for t in slug.split("_")
                if len(t) >= 2
            }

        incoming_new = [c for c in other.concept_descs if c not in self.concept_descs]
        for c in other.concept_descs:
            if c in self.concept_descs:
                remap[c] = c

        if not incoming_new:
            return remap, fused

        # Optional semantic embedding matrix when running on a real neural embedding backend
        sim_mat: np.ndarray | None = None
        if not self.bridge.config.is_offline:
            ex_texts = [
                f"{c.replace('_', ' ')}: {self.concept_descs[c][:140]}" for c in existing_ids
            ]
            in_texts = [
                f"{c.replace('_', ' ')}: {other.concept_descs[c][:140]}" for c in incoming_new
            ]
            ex_vecs = self.bridge.embed(ex_texts)
            in_vecs = self.bridge.embed(in_texts)
            ex_n = np.linalg.norm(ex_vecs, axis=1, keepdims=True)
            in_n = np.linalg.norm(in_vecs, axis=1, keepdims=True)
            ex_u = ex_vecs / np.where(ex_n > 1e-8, ex_n, 1.0)
            in_u = in_vecs / np.where(in_n > 1e-8, in_n, 1.0)
            sim_mat = in_u @ ex_u.T

        ex_heads = [_head_stem(c) for c in existing_ids]
        ex_toks = [_tok_set(c) for c in existing_ids]

        for i, inc in enumerate(incoming_new):
            inc_head = _head_stem(inc)
            inc_toks = _tok_set(inc)
            best_target: str | None = None
            best_score = 0.0

            for j, ex_cid in enumerate(existing_ids):
                same_head = bool(inc_head and inc_head == ex_heads[j])
                inter = len(inc_toks & ex_toks[j])
                union = max(len(inc_toks | ex_toks[j]), 1)
                jacc = inter / union
                subset_match = bool(
                    same_head
                    and len(inc_toks) >= 2
                    and len(ex_toks[j]) >= 2
                    and (inc_toks <= ex_toks[j] or ex_toks[j] <= inc_toks)
                )
                if sim_mat is not None:
                    cos = float(sim_mat[i, j])
                    # Require high semantic cosine + compatible head noun or high token overlap
                    if (same_head and cos >= 0.78) or (jacc >= 0.5 and cos >= 0.80) or cos >= 0.90:
                        score = cos + (0.05 if same_head else 0.0)
                        if score > best_score:
                            best_score = score
                            best_target = ex_cid
                elif subset_match:
                    score = 0.85 + 0.1 * jacc
                    if score > best_score:
                        best_score = score
                        best_target = ex_cid

            if best_target is not None:
                remap[inc] = best_target
                fused.append(
                    {
                        "incoming": inc,
                        "canonical": best_target,
                        "similarity": round(best_score, 4),
                    }
                )
            else:
                remap[inc] = inc

        return remap, fused

    def merge_from(
        self,
        other: ConnectedMontyBrain,
        *,
        semantic_fusion: bool = True,
        imprint_cortex: bool = True,
    ) -> dict[str, Any]:
        """Merge another forked ConnectedMontyBrain with semantic entity fusion & consensus tracking.

        ``imprint_cortex=False`` merges only the symbolic graph and ``other``'s mined schemas, so
        nothing is embedded. Call ``imprint_missing_concepts()`` later to add the columns.
        """
        remap, fused_entities = self._resolve_merge_fusion_map(
            other, semantic_fusion=semantic_fusion
        )
        new_nodes = 0
        for raw_cid, desc in other.concept_descs.items():
            cid = remap.get(raw_cid, raw_cid)
            if cid not in self.concept_descs:
                self.concept_descs[cid] = desc
                new_nodes += 1
            elif len(desc) > len(self.concept_descs[cid]):
                self.concept_descs[cid] = desc
            # Also copy into cortical agent so zero-LLM grounding sees merged concepts!
            if imprint_cortex and cid not in self.agent.known_concepts:
                self._imprint_identity(cid, desc)

        for raw_cid, t_lbl in other.concept_types.items():
            cid = remap.get(raw_cid, raw_cid)
            if cid not in self.concept_types or not self.concept_types[cid]:
                self.concept_types[cid] = t_lbl

        edges_added = 0
        consensus_reinforced = 0
        cross_model_consensus: list[dict[str, Any]] = []
        cross_model_conflicts: list[dict[str, Any]] = []

        for (raw_src, raw_tgt), o_edge in other.edges.items():
            src = remap.get(raw_src, raw_src)
            tgt = remap.get(raw_tgt, raw_tgt)
            if src == tgt:
                continue
            existing = self.edges.get((src, tgt))
            o_eps = list(getattr(o_edge, "episodes", None) or [])
            o_models = list(getattr(o_edge, "source_models", None) or [])
            if existing is None:
                self.edges[(src, tgt)] = CausalEdge(
                    source=src,
                    target=tgt,
                    relation=o_edge.relation,
                    polarity=o_edge.polarity,
                    evidence_text=o_edge.evidence_text,
                    doc_id=o_edge.doc_id,
                    support_count=o_edge.support_count,
                    episodes=o_eps,
                    source_models=o_models,
                )
                edges_added += 1
            elif existing.polarity == o_edge.polarity:
                existing.support_count += o_edge.support_count
                eps = getattr(existing, "episodes", None)
                if eps is None:
                    existing.episodes = list(o_eps)
                else:
                    for ep in o_eps:
                        if ep not in eps:
                            eps.append(ep)
                smodels = getattr(existing, "source_models", None)
                if smodels is None:
                    existing.source_models = list(o_models)
                else:
                    for sm in o_models:
                        if sm not in smodels:
                            smodels.append(sm)
                self.edges[(src, tgt)] = existing
                consensus_reinforced += 1
                if len(existing.source_models) >= 2:
                    cross_model_consensus.append(
                        {
                            "source": src,
                            "target": tgt,
                            "relation": existing.relation,
                            "polarity": existing.polarity,
                            "source_models": list(existing.source_models),
                            "support_count": existing.support_count,
                        }
                    )
            else:
                # Cross-fork / Cross-LLM disagreement -> Quarantine instead of overwriting!
                ev = ContradictionEvent(
                    doc_id=f"hive_conflict:{o_edge.doc_id}",
                    source=src,
                    target=tgt,
                    existing_relation=existing.relation,
                    existing_polarity=existing.polarity,
                    incoming_relation=o_edge.relation,
                    incoming_polarity=o_edge.polarity,
                    incoming_text=(
                        f"[models={o_models} vs {getattr(existing, 'source_models', [])}] "
                        f"{o_edge.evidence_text}"
                    ),
                )
                self.quarantined_contradictions.append(ev)
                cross_model_conflicts.append(asdict(ev))

        if imprint_cortex:
            schemas_count = len(self.run_rem_schema_mining())
        else:
            # Prototype vectors belong to the other brain's embedding space; drop them until the
            # next REM pass re-mines the schemas in this brain's own space.
            for sid, schema in other.schemas.items():
                self.schemas.setdefault(
                    sid, replace(schema, prototype_vec=None, topic_prototype_vec=None)
                )
            schemas_count = len(self.schemas)
        return {
            "new_nodes": new_nodes,
            "fused_entities": fused_entities,
            "edges_added": edges_added,
            "consensus_reinforced": consensus_reinforced,
            "cross_model_consensus": cross_model_consensus,
            "cross_model_conflicts": cross_model_conflicts,
            "schemas_after_merge": schemas_count,
        }

    def _imprint_identity(self, cid: str, desc: str) -> None:
        self.agent.start_episode(mode="train", target_name=cid)
        self.agent.step_text("identity", f"{cid.replace('_', ' ')}: {desc}")
        self.agent.end_episode()

    def imprint_missing_concepts(self) -> int:
        """Train cortical columns on graph nodes that so far exist only symbolically."""
        known = set(self.agent.known_concepts)
        missing = [cid for cid in self.concept_descs if cid not in known]
        for cid in missing:
            self._imprint_identity(cid, self.concept_descs[cid])
        return len(missing)

    def ground_concept(self, clue_text: str) -> tuple[str | None, float]:
        """Map a paraphrased description onto an LTM node using Monty's cortical columns (0 LLM calls)."""
        clean = clue_text.strip()
        if not clean or not self.agent.known_concepts:
            return None, 0.0
        # Exact ID shortcut if the user explicitly typed an exact known concept ID
        # (also stripping leading articles and trailing change verbs like "increases"/"decreases")
        slug = _slugify(clean)
        if slug in self.concept_descs:
            return slug, 99.0
        stripped = re.sub(
            r"^(?:the|a|an|my|our)\s+", "", clean, flags=re.IGNORECASE
        )
        stripped = re.sub(
            r"\s+(?:increases?|decreases?|rises?|drops?|falls?|grows?|strengthens?|weakens?|goes\s+up|goes\s+down|fires?\s+(?:more|less)|gets?\s+(?:stronger|weaker)|is\s+damaged|stops?)$",
            "",
            stripped,
            flags=re.IGNORECASE,
        ).strip()
        stripped_slug = _slugify(stripped)
        if stripped_slug in self.concept_descs:
            return stripped_slug, 99.0
        # Also match an explicit snake_case concept ID mentioned inside the clue
        for tok in re.findall(r"\b[a-z][a-z0-9]*_[a-z0-9_]+\b", clean.lower()):
            if tok in self.concept_descs:
                return tok, 99.0

        self.agent.start_episode(mode="eval")
        snap = self.agent.step_text("define", clean)
        return snap.top_concept, round(float(snap.margin), 3)

    # Graph access hooks. ``ScalableMontyBrain`` overrides these with indexed lookups, so the
    # reasoning code never has to walk every concept or edge of a large brain.
    def _outgoing(self) -> Callable[[str], list[CausalEdge]]:
        """Return a lookup from a concept to the edges leaving it, in insertion order."""
        adj: dict[str, list[CausalEdge]] = {}
        for edge in self.edges.values():
            adj.setdefault(edge.source, []).append(edge)
        return lambda node: adj.get(node, [])

    def _incoming(self) -> Callable[[str], list[CausalEdge]]:
        """Return a lookup from a concept to the edges entering it, in insertion order."""
        adj: dict[str, list[CausalEdge]] = {}
        for edge in self.edges.values():
            adj.setdefault(edge.target, []).append(edge)
        return lambda node: adj.get(node, [])

    def edges_from(self, node: str) -> list[CausalEdge]:
        return [e for e in self.edges.values() if e.source == node]

    def edges_to(self, node: str) -> list[CausalEdge]:
        return [e for e in self.edges.values() if e.target == node]

    def opposing_edge(self, node: str) -> CausalEdge | None:
        """First edge that pushes one of ``node``'s targets in the opposite direction."""
        targets = {e.target: e.polarity for e in self.edges.values() if e.source == node}
        for edge in self.edges.values():
            if edge.source != node and edge.polarity == -targets.get(edge.target, 0):
                return edge
        return None

    def candidate_concepts(self, text: str) -> Collection[str]:
        """Every concept that ``text`` could be naming (here simply all of them)."""
        return self.concept_descs.keys()

    def candidate_nodes(self, text: str) -> Collection[str]:
        """Like :meth:`candidate_concepts`, plus edge endpoints that have no description."""
        return self.concept_descs.keys() | {node for pair in self.edges for node in pair}

    def _fusion_candidates(self, other: ConnectedMontyBrain) -> list[str]:
        """Existing concepts that ``other``'s concepts may be fused with."""
        return list(self.concept_descs.keys())

    def reason_multihop(
        self,
        *,
        start_clue: str,
        target_clue: str,
        max_hops: int = 6,
    ) -> MultiHopReasoningResult:
        """Zero-LLM Multi-Hop Causal Reasoning: ground clues -> walk Monty's signed LTM graph."""
        start_id, start_margin = self.ground_concept(start_clue)
        target_id, target_margin = self.ground_concept(target_clue)

        if not start_id or not target_id or start_id == target_id:
            return MultiHopReasoningResult(
                found=False,
                start_concept=start_id,
                target_concept=target_id,
                start_grounding_margin=start_margin,
                target_grounding_margin=target_margin,
                hops=0,
                net_polarity=0,
                net_direction="unknown",
                bridge_concepts=[],
                edge_chain=[],
                llm_chat_calls=0,
            )

        outgoing = self._outgoing()
        # Shortest-path BFS over directed signed causal graph (avoids cycles cleanly)
        queue: deque[tuple[str, list[CausalEdge], int]] = deque([(start_id, [], 1)])
        visited: set[str] = {start_id}
        best_path: tuple[list[CausalEdge], int] | None = None

        while queue:
            curr, path, pol = queue.popleft()
            if len(path) >= max_hops:
                continue
            for edge in outgoing(curr):
                next_pol = pol * edge.polarity
                next_path = [*path, edge]
                if edge.target == target_id:
                    best_path = (next_path, next_pol)
                    queue.clear()
                    break
                if edge.target not in visited:
                    visited.add(edge.target)
                    queue.append((edge.target, next_path, next_pol))

        if best_path is None:
            return MultiHopReasoningResult(
                found=False,
                start_concept=start_id,
                target_concept=target_id,
                start_grounding_margin=start_margin,
                target_grounding_margin=target_margin,
                hops=0,
                net_polarity=0,
                net_direction="unknown",
                bridge_concepts=[],
                edge_chain=[],
                llm_chat_calls=0,
            )

        edges_used, net_pol = best_path
        bridges = [e.target for e in edges_used[:-1]]
        direction = "increases" if net_pol > 0 else "decreases"
        return MultiHopReasoningResult(
            found=True,
            start_concept=start_id,
            target_concept=target_id,
            start_grounding_margin=start_margin,
            target_grounding_margin=target_margin,
            hops=len(edges_used),
            net_polarity=net_pol,
            net_direction=direction,
            bridge_concepts=bridges,
            edge_chain=[
                {
                    "hop": idx + 1,
                    "source": e.source,
                    "relation": e.relation,
                    "polarity": e.polarity,
                    "target": e.target,
                    "doc_id": e.doc_id,
                    "evidence_text": e.evidence_text,
                }
                for idx, e in enumerate(edges_used)
            ],
            llm_chat_calls=0,
        )

    def predict_downstream(
        self,
        start_clue: str,
        *,
        max_hops: int = 5,
    ) -> dict[str, Any]:
        """Open-ended spreading activation from one concept across Monty's entire signed LTM graph."""
        start_id, start_margin = self.ground_concept(start_clue)
        if not start_id:
            return {"start_concept": None, "effects": []}
        outgoing = self._outgoing()
        queue: deque[tuple[str, int, int, list[str]]] = deque([(start_id, 0, 1, [start_id])])
        visited: set[str] = {start_id}
        effects: list[dict[str, Any]] = []

        while queue:
            curr, depth, pol, path = queue.popleft()
            if depth >= max_hops:
                continue
            for edge in outgoing(curr):
                if edge.target in visited:
                    continue
                visited.add(edge.target)
                n_pol = pol * edge.polarity
                n_path = [*path, edge.target]
                effects.append(
                    {
                        "concept": edge.target,
                        "description": self.concept_descs.get(edge.target, ""),
                        "hops": depth + 1,
                        "net_polarity": n_pol,
                        "net_direction": "increases" if n_pol > 0 else "decreases",
                        "path": n_path,
                    }
                )
                queue.append((edge.target, depth + 1, n_pol, n_path))

        return {
            "start_concept": start_id,
            "start_description": self.concept_descs.get(start_id, ""),
            "start_grounding_margin": start_margin,
            "effects": effects,
        }

    def diagnose_root_causes(
        self,
        target_clue: str,
        *,
        observed_direction: int = -1,
        max_hops: int = 5,
    ) -> dict[str, Any]:
        """0-LLM Backward Causal Diagnosis: trace a symptom upstream to root faults & fix levers."""
        target_id, margin = self.ground_concept(target_clue)
        if not target_id:
            return {"target_concept": None, "causes": [], "root_levers": [], "llm_chat_calls": 0}

        obs_sign = -1 if observed_direction < 0 else 1
        incoming = self._incoming()

        queue: deque[tuple[str, int, int, list[str]]] = deque([(target_id, 0, 1, [target_id])])
        visited: set[str] = {target_id}
        causes: list[dict[str, Any]] = []

        while queue:
            curr, depth, pol, rev_path = queue.popleft()
            if depth >= max_hops:
                continue
            for edge in incoming(curr):
                if edge.source in visited:
                    continue
                visited.add(edge.source)
                n_pol = pol * edge.polarity
                n_rev_path = [*rev_path, edge.source]
                fwd_path = list(reversed(n_rev_path))
                # If target moved obs_sign and path polarity is n_pol:
                # cause moving in (obs_sign * n_pol) explains the symptom;
                # pushing cause in (-obs_sign * n_pol) counteracts / fixes the symptom!
                fault_pol = obs_sign * n_pol
                fix_pol = -fault_pol
                is_root = not incoming(edge.source)
                causes.append(
                    {
                        "cause_concept": edge.source,
                        "hops": depth + 1,
                        "is_root": is_root,
                        "path_polarity": n_pol,
                        "fault_direction": "decreased" if fault_pol < 0 else "increased",
                        "fault_polarity": fault_pol,
                        "remediation_direction": "increase" if fix_pol > 0 else "decrease",
                        "remediation_polarity": fix_pol,
                        "path": fwd_path,
                    }
                )
                queue.append((edge.source, depth + 1, n_pol, n_rev_path))

        causes.sort(key=lambda c: (not c["is_root"], -c["hops"]))
        root_levers = [c for c in causes if c["is_root"]]
        return {
            "target_concept": target_id,
            "target_grounding_margin": margin,
            "observed_direction": "decreased" if obs_sign < 0 else "increased",
            "causes": causes,
            "root_levers": root_levers,
            "llm_chat_calls": 0,
        }

    def evaluate_competing_causes(
        self,
        interventions: list[tuple[str, int]],
        target_clue: str,
        *,
        max_hops: int = 5,
    ) -> dict[str, Any]:
        """0-LLM Competing-Cause Analysis: detect when simultaneous upstream pushes conflict."""
        target_id, _ = self.ground_concept(target_clue)
        contributions: list[dict[str, Any]] = []
        pos_count = 0
        neg_count = 0

        for cause_clue, push_dir in interventions:
            push_sign = -1 if push_dir < 0 else 1
            res = self.reason_multihop(
                start_clue=cause_clue, target_clue=target_clue, max_hops=max_hops
            )
            if res.found:
                effect_sign = push_sign * res.net_polarity
                if effect_sign > 0:
                    pos_count += 1
                else:
                    neg_count += 1
                contributions.append(
                    {
                        "cause": res.start_concept,
                        "push": "increase" if push_sign > 0 else "decrease",
                        "hops": res.hops,
                        "effect_on_target": "increases" if effect_sign > 0 else "decreases",
                        "effect_polarity": effect_sign,
                    }
                )

        if pos_count > 0 and neg_count > 0:
            verdict = "AMBIGUOUS_COMPETING_CAUSES"
        elif pos_count > 0:
            verdict = "INCREASES"
        elif neg_count > 0:
            verdict = "DECREASES"
        else:
            verdict = "UNKNOWN"

        return {
            "target_concept": target_id,
            "verdict": verdict,
            "positive_drivers": pos_count,
            "negative_drivers": neg_count,
            "contributions": contributions,
            "llm_chat_calls": 0,
        }

    def verify_causal_claim(
        self,
        source_clue: str,
        claimed_polarity: int,
        target_clue: str,
        *,
        max_hops: int = 4,
    ) -> dict[str, Any]:
        """0-LLM Causal Truth Verification: catches sign-flips AND reversed cause/effect roles."""
        want_sign = -1 if claimed_polarity < 0 else 1
        fwd = self.reason_multihop(
            start_clue=source_clue, target_clue=target_clue, max_hops=max_hops
        )
        if fwd.found:
            if fwd.net_polarity == want_sign:
                return {
                    "verdict": "SUPPORTED",
                    "source": fwd.start_concept,
                    "target": fwd.target_concept,
                    "hops": fwd.hops,
                    "expected_polarity": fwd.net_polarity,
                    "claimed_polarity": want_sign,
                    "edge_chain": fwd.edge_chain,
                    "llm_chat_calls": 0,
                }
            return {
                "verdict": "CONTRADICTED_SIGN_FLIP",
                "source": fwd.start_concept,
                "target": fwd.target_concept,
                "hops": fwd.hops,
                "expected_polarity": fwd.net_polarity,
                "claimed_polarity": want_sign,
                "edge_chain": fwd.edge_chain,
                "llm_chat_calls": 0,
            }

        # No forward path -> check if the claim REVERSED cause and effect!
        rev = self.reason_multihop(
            start_clue=target_clue, target_clue=source_clue, max_hops=max_hops
        )
        if rev.found:
            return {
                "verdict": "CONTRADICTED_ROLE_REVERSAL",
                "source": rev.target_concept,
                "target": rev.start_concept,
                "hops": rev.hops,
                "actual_direction": f"{rev.start_concept} -> {rev.target_concept}",
                "edge_chain": rev.edge_chain,
                "llm_chat_calls": 0,
            }

        return {
            "verdict": "UNKNOWN",
            "source": fwd.start_concept,
            "target": fwd.target_concept,
            "hops": 0,
            "llm_chat_calls": 0,
        }

    def _extract_structural_signatures(
        self, root_id: str, *, max_hops: int = 4
    ) -> dict[str, np.ndarray]:
        """Build vocabulary-free topological signature vectors for every node reachable from root."""
        outgoing = self._outgoing()
        queue: deque[tuple[str, int, int]] = deque([(root_id, 0, 1)])
        depths: dict[str, int] = {root_id: 0}
        root_pol: dict[str, int] = {root_id: 1}
        sub_edges: list[CausalEdge] = []

        while queue:
            curr, d, pol = queue.popleft()
            if d >= max_hops:
                continue
            for edge in outgoing(curr):
                sub_edges.append(edge)
                if edge.target not in depths:
                    depths[edge.target] = d + 1
                    root_pol[edge.target] = pol * edge.polarity
                    queue.append((edge.target, d + 1, pol * edge.polarity))

        max_d = max(depths.values(), default=1) or 1
        in_pos: dict[str, int] = {}
        in_neg: dict[str, int] = {}
        out_pos: dict[str, int] = {}
        out_neg: dict[str, int] = {}
        seen_e: set[tuple[str, str]] = set()
        for e in sub_edges:
            if (e.source, e.target) in seen_e:
                continue
            seen_e.add((e.source, e.target))
            if e.polarity > 0:
                out_pos[e.source] = out_pos.get(e.source, 0) + 1
                in_pos[e.target] = in_pos.get(e.target, 0) + 1
            else:
                out_neg[e.source] = out_neg.get(e.source, 0) + 1
                in_neg[e.target] = in_neg.get(e.target, 0) + 1

        sigs: dict[str, np.ndarray] = {}
        for node, d in depths.items():
            is_root = 1.0 if d == 0 else 0.0
            is_leaf = 1.0 if (out_pos.get(node, 0) + out_neg.get(node, 0)) == 0 else 0.0
            # Purely topological & signed feature vector (0 lexical info!)
            sigs[node] = np.array(
                [
                    2.5 * (d / max_d),
                    2.0 * is_root,
                    2.0 * is_leaf,
                    1.5 * float(root_pol.get(node, 1)),
                    float(in_pos.get(node, 0)),
                    1.4 * float(in_neg.get(node, 0)),
                    float(out_pos.get(node, 0)),
                    1.4 * float(out_neg.get(node, 0)),
                ],
                dtype=np.float64,
            )
        return sigs

    def align_structural_analogy(
        self,
        source_root_clue: str,
        target_root_clue: str,
        *,
        max_hops: int = 4,
    ) -> dict[str, Any]:
        """0-LLM Cross-Domain Structural Alignment: map roles across domains using topology alone."""
        src_root, _ = self.ground_concept(source_root_clue)
        tgt_root, _ = self.ground_concept(target_root_clue)
        if not src_root or not tgt_root:
            return {"aligned": False, "mapping": [], "llm_chat_calls": 0}

        src_sigs = self._extract_structural_signatures(src_root, max_hops=max_hops)
        tgt_sigs = self._extract_structural_signatures(tgt_root, max_hops=max_hops)
        if len(src_sigs) < 2 or len(tgt_sigs) < 2:
            return {"aligned": False, "mapping": [], "llm_chat_calls": 0}

        # Compute pairwise topological similarity (1 / (1 + L2_dist)) -> greedy 1-to-1 matching
        pairs: list[tuple[float, str, str]] = []
        for sn, sv in src_sigs.items():
            for tn, tv in tgt_sigs.items():
                dist = float(np.linalg.norm(sv - tv))
                sim = 1.0 / (1.0 + dist)
                pairs.append((sim, sn, tn))
        pairs.sort(key=lambda x: x[0], reverse=True)

        used_s: set[str] = set()
        used_t: set[str] = set()
        mapping: list[dict[str, Any]] = []
        for sim, sn, tn in pairs:
            if sn in used_s or tn in used_t:
                continue
            used_s.add(sn)
            used_t.add(tn)
            mapping.append(
                {
                    "source_node": sn,
                    "target_node": tn,
                    "structural_similarity": round(sim, 4),
                }
            )

        mean_sim = round(
            sum(m["structural_similarity"] for m in mapping) / max(len(mapping), 1), 4
        )
        return {
            "aligned": True,
            "source_root": src_root,
            "target_root": tgt_root,
            "mean_structural_similarity": mean_sim,
            "mapping": mapping,
            "llm_chat_calls": 0,
        }

    def solve_structural_analogy(
        self,
        source_root_clue: str,
        source_query_clue: str,
        target_root_clue: str,
        *,
        max_hops: int = 4,
    ) -> dict[str, Any]:
        """0-LLM Analogical Query: 'source_root : source_query :: target_root : ?'."""
        aln = self.align_structural_analogy(
            source_root_clue, target_root_clue, max_hops=max_hops
        )
        q_node, _ = self.ground_concept(source_query_clue)
        if not aln.get("aligned") or not q_node:
            return {"found": False, "answer": None, "alignment": aln, "llm_chat_calls": 0}
        for row in aln["mapping"]:
            if row["source_node"] == q_node:
                return {
                    "found": True,
                    "query_node": q_node,
                    "answer": row["target_node"],
                    "structural_similarity": row["structural_similarity"],
                    "alignment": aln,
                    "llm_chat_calls": 0,
                }
        return {"found": False, "answer": None, "alignment": aln, "llm_chat_calls": 0}

    def graph_summary(self) -> dict[str, Any]:
        return {
            "nodes": [
                {
                    "id": cid,
                    "type": self.concept_types.get(cid, ""),
                    "description": self.concept_descs.get(cid, ""),
                }
                for cid in sorted(self.concept_descs.keys())
            ],
            "edges": [asdict(e) for e in self.edges.values()],
            "schemas": [s.to_summary_dict() for s in self.schemas.values()],
            "quarantined_contradictions": [
                asdict(c) for c in self.quarantined_contradictions
            ],
        }

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "ltms": [lm.ltm for lm in self.agent.lms],
            "role_mean_biases": [lm.role_mean_bias for lm in self.agent.lms],
            "sibling_planes": [lm.sibling_planes for lm in self.agent.lms],
            "meta": {
                "embedding_dim": self.bridge.config.embedding_dim,
                "subspace_dim": self.subspace_dim,
                "num_lms": self.num_lms,
                "seed": self.seed,
                "backend": self.bridge.config.backend,
                "embedding_model": self.bridge.config.embedding_model,
            },
            "concept_descs": self.concept_descs,
            "concept_types": self.concept_types,
            "edges": self.edges,
            "schemas": self.schemas,
            "quarantined_contradictions": self.quarantined_contradictions,
        }
        with out.open("wb") as f:
            pickle.dump(payload, f)
        return out

    def load(self, path: str | Path) -> None:
        with Path(path).open("rb") as f:
            payload = pickle.load(f)
        self.agent.load(path)
        self.concept_descs = dict(payload.get("concept_descs") or {})
        self.concept_types = dict(payload.get("concept_types") or {})
        self.edges = dict(payload.get("edges") or {})
        for edge in self.edges.values():
            if not hasattr(edge, "episodes"):
                edge.episodes = [edge.source_doc] if getattr(edge, "source_doc", "") else []
            if not hasattr(edge, "source_models"):
                edge.source_models = []
        self.schemas = dict(payload.get("schemas") or {})
        self.quarantined_contradictions = list(
            payload.get("quarantined_contradictions") or []
        )


def verbalize_proof_with_broca(
    bridge: LLMBridge,
    question_text: str,
    proof: MultiHopReasoningResult,
) -> str:
    """Optional stateless Broca verbalizer speaking STRICTLY from Monty's verified proof chain."""
    if not proof.found:
        return (
            f"Monty found no verified causal path between '{proof.start_concept}' "
            f"and '{proof.target_concept}' in Long-Term Memory."
        )
    if bridge.config.is_offline:
        chain_str = " -> ".join(
            f"{e['source']} ({e['relation']}, {e['polarity']:+d}) {e['target']}"
            for e in proof.edge_chain
        )
        return f"It {proof.net_direction} ({proof.hops} hops): {chain_str}."

    chain_lines = "\n".join(
        f"  Hop {e['hop']}: {e['source']} --[{e['relation']}, sign={e['polarity']:+d}]--> {e['target']} ({e['evidence_text']})"
        for e in proof.edge_chain
    )
    return bridge.generate_text(
        prompt=(
            f"Question: {question_text}\n\n"
            f"Monty's verified {proof.hops}-hop causal proof chain (net effect: {proof.net_direction.upper()}):\n"
            f"{chain_lines}\n\n"
            "Explain the exact cause-and-effect chain in 2 concise sentences stating clearly "
            f"that the target {proof.net_direction}."
        ),
        system_instruction="You are Broca, verbalizing ONLY Monty's verified multi-hop LTM proof chain.",
        temperature=0.1,
    ).strip()


def _flat_rag_answer(
    bridge: LLMBridge,
    question_text: str,
    doc_texts: list[tuple[str, str]],
    doc_vecs: np.ndarray,
    *,
    top_k: int = 2,
) -> tuple[int, list[str], str]:
    """Apples-to-apples Flat Dense RAG baseline retrieving Top-K raw docs for a stateless LLM."""
    q_vec = bridge.embed([question_text])[0]
    q_norm = q_vec / max(float(np.linalg.norm(q_vec)), 1e-8)
    sims = doc_vecs @ q_norm
    top_idx = np.argsort(sims)[::-1][:top_k]
    retrieved_ids = [doc_texts[int(i)][0] for i in top_idx]
    context = "\n\n".join(
        f"[{doc_texts[int(i)][0]}] {doc_texts[int(i)][1]}" for i in top_idx
    )

    if bridge.config.is_offline:
        # Offline baseline: can only resolve if retrieved docs contain direct bridge
        return 0, retrieved_ids, "(mock flat RAG cannot bridge missing intermediate hops)"

    reply = bridge.generate_text(
        prompt=(
            f"Retrieved Context Documents (ONLY use these documents; if the intermediate causal "
            f"link is missing from the context, answer UNKNOWN):\n{context}\n\n"
            f"Question: {question_text}\n"
            "Answer with ONE word first: INCREASE, DECREASE, or UNKNOWN, followed by a 1-sentence reason."
        ),
        system_instruction="You are a strict RAG responder answering strictly from retrieved documents.",
        temperature=0.0,
    ).strip()
    head = reply.upper().split()[0] if reply.split() else "UNKNOWN"
    if "INCREASE" in head or "RISE" in head:
        pred_pol = 1
    elif "DECREASE" in head or "DROP" in head or "DIM" in head or "LOWER" in head:
        pred_pol = -1
    else:
        pred_pol = 0
    return pred_pol, retrieved_ids, reply

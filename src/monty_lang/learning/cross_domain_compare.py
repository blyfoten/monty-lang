"""0-LLM Cross-Domain Structural Comparison & Analogy Organ ("Numenta Cup · Multi-Angle").

Intersects all four cortical abstraction layers for any pair of concepts ``(A, B)`` using
strictly zero LLM calls, zero SymPy, zero SQLite, and zero raw prose caching:

1. **Layer 1 — Typed Synaptic Graph Intersection (`CorticalStore`):**
   - Shared exact ``(relation, target)`` facts (e.g. both ``known_for = heliocentrism``,
     both ``is_a = astronomer``).
   - Shared cross-relation bridge neighbors (e.g. ``galileo_galilei --[work_institutions]-->
     university_of_padua <--[alma_mater]-- nicolaus_copernicus``).
   - Contrasting values along shared semantic relation axes (e.g. ``birth_place`` or ``field``).
2. **Layer 2 — Recursive Entity Schema Hierarchy (`EntitySchemaIndex`):**
   - Detects shared Level-2 Entity Schema or shared Level-3 Super-Schema (or notes distinct
     domains when comparing across categories).
3. **Layer 3 — Stage 4 Nested EventFrame Isomorphism (`NestedPropositionStore`):**
   - Shared inner proposition viewed from two epistemic angles (verified by 65k-bit SDR
     unbinding containment, e.g. ``Copernicus proposed THAT [Earth orbit the Sun]`` vs
     ``Galileo proved THAT [Earth orbit the Sun]``).
   - Cross-domain Gentner structure-mapping between identical relational skeletons (e.g.
     ``homeostasis`` and ``recursion`` both matching ``WHEN [trigger] UNTIL [terminator]``).
   - Directed multi-hop ``IF_THEN`` causal chains connecting ``A`` and ``B``.
4. **Layer 4 — Cortical Grid-Cell Reference Frame Displacement (`CorticalGridMemory`):**
   - Exact forward/backward grid-cell step displacement if ``A`` and ``B`` share a learned
     ``CorticalGridFrame`` (linear, cyclic, or multi-axis).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

from monty_lang.learning.continuous_grid import ContinuousManifoldMemory
from monty_lang.learning.cortical_grid import CorticalGridMemory
from monty_lang.learning.cortical_reader import CorticalGrammarModel
from monty_lang.learning.entity_schemas import EntitySchemaIndex
from monty_lang.learning.nested_frames import NestedPropositionStore
from monty_lang.naming import slugify

# Non-semantic navigation / noisy relations excluded from primary Layer-1 semantic intersection
_NOISY_RELATIONS: frozenset[str] = frozenset(
    {
        "wikilink",
        "category",
        "see_also",
        "redirect",
        "related",
        "same_as",
    }
)


def _clean_entity_phrase(raw: str) -> str:
    s = raw.strip().strip("?!.,;:\"'() ")
    s = re.sub(r"^(?:the|a|an)\s+", "", s, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", s).strip()


def extract_comparison_pair(text: str) -> tuple[str, str] | None:
    """Extract an ordered ``(concept_a, concept_b)`` pair from a comparison/connection query."""
    clean = text.strip().rstrip("?!. ")
    if not clean:
        return None

    patterns = (
        # "Compare A and/with/to/vs B" / "Contrast A and B"
        r"^(?:please\s+)?(?:compare|contrast)\s+(.+?)\s+(?:and|with|to|vs\.?|versus)\s+(.+)$",
        # "How are A and B related / connected / similar / linked / alike / analogous?"
        (
            r"^how\s+(?:are|do|does)\s+(.+?)\s+and\s+(.+?)\s+"
            r"(?:related|connected|similar|compare|differ|linked|alike|analogous)(?:\s+to\s+each\s+other)?$"
        ),
        # "How does A compare to/with B?" / "How is A related/similar to B?"
        r"^how\s+(?:does|do|is|are)\s+(.+?)\s+(?:compare|relate|connect|similar|analogous)\s+(?:to|with)\s+(.+)$",
        # "What do A and B have in common?"
        r"^what\s+(?:do|does)\s+(.+?)\s+and\s+(.+?)\s+have\s+in\s+common$",
        # "What is the connection/relationship/link/similarity/analogy/difference between A and B?"
        (
            r"^(?:what(?:'s|\s+is|\s+are)\s+(?:the\s+)?)?"
            r"(?:connection|relationship|link|similarity|similarities|analogy|difference|differences)"
            r"\s+between\s+(.+?)\s+and\s+(.+)$"
        ),
        # "A vs B" / "A versus B"
        r"^([A-Za-z0-9_'\- ]{2,48}?)\s+(?:vs\.?|versus)\s+([A-Za-z0-9_'\- ]{2,48})$",
    )

    for pat in patterns:
        m = re.match(pat, clean, flags=re.IGNORECASE)
        if m:
            a = _clean_entity_phrase(m.group(1))
            b = _clean_entity_phrase(m.group(2))
            if a and b and a.lower() != b.lower():
                return a, b
    return None


def resolve_exact_concept_id(store: Any, label: str) -> str | None:
    """Resolve ``label`` strictly via exact ID or alias lookup (never noisy vector hallucination)."""
    clean = _clean_entity_phrase(label)
    if not clean:
        return None
    candidates = [
        slugify(clean),
        clean.lower().replace(" ", "_"),
        clean.lower(),
    ]
    for cand in candidates:
        if cand and cand in store:
            return cand
    for alias_q in (clean, clean.lower(), slugify(clean)):
        if not alias_q:
            continue
        hit = store.resolve_alias(alias_q)
        if hit and hit in store:
            return str(hit)
    return None


def _semantic_profile(store: Any, cid: str) -> dict[str, list[tuple[str, float]]]:
    """Gather clean outgoing typed semantic facts ``{rel: [(target, weight), ...]}``."""
    profile: dict[str, list[tuple[str, float]]] = {}
    for rel, _cnt in store.typed_relations_of(cid, direction="out"):
        if rel in _NOISY_RELATIONS or rel.startswith("induced:"):
            continue
        targets = store.step_typed(cid, rel, top_k=12)
        if targets:
            profile[rel] = [(str(dst), float(w)) for dst, w, _ in targets]
    return profile


def _pretty(cid: str) -> str:
    return cid.replace("_", " ")


@dataclass
class CrossDomainComparison:
    """Structured multi-layer intersection of two concepts across all 4 cortical layers."""

    raw_a: str
    raw_b: str
    cid_a: str | None
    cid_b: str | None
    # Layer 1: Typed Synapses
    shared_facts: list[dict[str, Any]] = field(default_factory=list)
    cross_relation_bridges: list[dict[str, Any]] = field(default_factory=list)
    contrasting_facts: list[dict[str, Any]] = field(default_factory=list)
    # Layer 2: Level-2 / Level-3 Entity Schema Hierarchy
    hierarchy_a: dict[str, Any] = field(default_factory=dict)
    hierarchy_b: dict[str, Any] = field(default_factory=dict)
    shared_l2_schema: str | None = None
    shared_l3_super_schema: str | None = None
    # Layer 3: Stage 4 Nested EventFrames
    shared_inner_content: list[dict[str, Any]] = field(default_factory=list)
    structural_analogies: list[dict[str, Any]] = field(default_factory=list)
    causal_chain: dict[str, Any] | None = None
    # Layer 4: Cortical Grid-Cell Reference Frame & Continuous Phase Manifolds
    shared_grid_frame: dict[str, Any] | None = None
    isomorphic_manifold: dict[str, Any] | None = None

    @property
    def active_layers(self) -> list[str]:
        layers: list[str] = []
        if self.shared_facts or self.cross_relation_bridges or self.contrasting_facts:
            layers.append("L1:TypedSynapses")
        if self.shared_l2_schema or self.shared_l3_super_schema:
            layers.append("L2:EntitySchemas")
        if self.shared_inner_content or self.structural_analogies or self.causal_chain:
            layers.append("L3:NestedEventFrames")
        if self.shared_grid_frame is not None:
            layers.append("L4:GridReferenceFrame")
        if self.isomorphic_manifold is not None:
            layers.append("L4:ContinuousPhaseManifold")
        return layers

    @property
    def has_findings(self) -> bool:
        return bool(self.active_layers)

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_a": self.raw_a,
            "raw_b": self.raw_b,
            "cid_a": self.cid_a,
            "cid_b": self.cid_b,
            "active_layers": self.active_layers,
            "shared_facts": self.shared_facts,
            "cross_relation_bridges": self.cross_relation_bridges,
            "contrasting_facts": self.contrasting_facts,
            "hierarchy_a": self.hierarchy_a,
            "hierarchy_b": self.hierarchy_b,
            "shared_l2_schema": self.shared_l2_schema,
            "shared_l3_super_schema": self.shared_l3_super_schema,
            "shared_inner_content": self.shared_inner_content,
            "structural_analogies": self.structural_analogies,
            "causal_chain": self.causal_chain,
            "shared_grid_frame": self.shared_grid_frame,
            "isomorphic_manifold": self.isomorphic_manifold,
        }

    def render_summary(self) -> str:
        """Render a concise, glass-box English synthesis across all active cortical layers (0 LLM)."""
        name_a = _pretty(self.cid_a) if self.cid_a else self.raw_a
        name_b = _pretty(self.cid_b) if self.cid_b else self.raw_b
        layers = self.active_layers
        header = (
            f"[Cross-Domain Cortical Comparison · {', '.join(layers)} · 0 LLM] "
            f"{name_a} ↔ {name_b}:"
        )
        lines: list[str] = [header]

        # Layer 1: Shared typed facts & cross-relation bridges
        if self.shared_facts:
            fact_bits = [
                f"{f['relation']}={_pretty(f['target'])} (w={f['score']:.2f})"
                for f in self.shared_facts[:5]
            ]
            lines.append("• Shared facts (Typed Synapses): " + "; ".join(fact_bits) + ".")
        if self.cross_relation_bridges:
            bridge_bits = [
                f"{_pretty(b['target'])} ({name_a} via {b['rel_a']} ↔ {name_b} via {b['rel_b']})"
                for b in self.cross_relation_bridges[:3]
            ]
            lines.append("• Cross-relation bridges: " + "; ".join(bridge_bits) + ".")

        # Layer 2: Shared Level-2 / Level-3 Entity Schema hierarchy
        if self.shared_l2_schema and self.shared_l3_super_schema:
            lines.append(
                f"• Shared cortical hierarchy: Level-2 '{self.shared_l2_schema}' "
                f"under Level-3 '{self.shared_l3_super_schema}'."
            )
        elif self.shared_l3_super_schema:
            lines.append(f"• Shared Level-3 Super-Schema: '{self.shared_l3_super_schema}'.")
        elif self.shared_l2_schema:
            lines.append(f"• Shared Level-2 Entity Schema: '{self.shared_l2_schema}'.")

        # Layer 3a: Shared inner proposition (same object viewed from two angles!)
        for item in self.shared_inner_content[:2]:
            lines.append(
                f"• Shared inner proposition (65k-bit SDR containment={item['sdr_containment']:.2f}): "
                f"both reference [{item['shared_clause']}] "
                f"({item['agent_a']} '{item['action_a']}' vs {item['agent_b']} '{item['action_b']}')."
            )

        # Layer 3b: Cross-domain structural isomorphism (Gentner structure-mapping!)
        for ana in self.structural_analogies[:2]:
            align_bits = [
                f"{al['role']}: [{al['a']}] ↔ [{al['b']}]"
                for al in ana["role_alignments"]
            ]
            lines.append(
                f"• Cross-domain structural analogy ({ana['skeleton']} skeleton): "
                + "; ".join(align_bits)
                + "."
            )

        # Layer 3c: Directed IF_THEN multi-hop chain
        if self.causal_chain is not None:
            ch = self.causal_chain["chain"]
            chain_str = " ⇒ ".join([ch[0]["condition"], *[c["effect"] for c in ch]])
            lines.append(
                f"• Directed {self.causal_chain['hops']}-hop conditional chain: {chain_str}."
            )

        # Layer 4: Shared Grid-Cell Reference Frame displacement
        if self.shared_grid_frame is not None:
            gf = self.shared_grid_frame
            rev = (
                f", reverse={gf['backward_steps']} step(s)"
                if gf.get("backward_steps") is not None
                else ""
            )
            lines.append(
                f"• Shared Grid-Cell Frame '{gf['frame_name']}': "
                f"forward displacement Δ({gf['src']} → {gf['dst']}) = {gf['forward_steps']} step(s){rev}."
            )

        # Layer 4b: Continuous/Log-Scale Phase Manifold Isomorphism
        if self.isomorphic_manifold is not None:
            im = self.isomorphic_manifold
            lines.append(
                f"• Isomorphic continuous phase manifold ({im['kind']}, dimensionless signature={im['signature']}): "
                f"[{im['law_a']}] ↔ [{im['law_b']}]."
            )

        # Contrasting dimensions (gives clean symmetry for "Compare A and B")
        if self.contrasting_facts:
            diff_bits = [
                f"{d['relation']}: {', '.join(_pretty(x) for x in d['a'][:2])} vs "
                f"{', '.join(_pretty(x) for x in d['b'][:2])}"
                for d in self.contrasting_facts[:3]
            ]
            lines.append("• Key contrasts: " + "; ".join(diff_bits) + ".")

        return "\n".join(lines)


def compare_concepts_multilayer(
    store: Any,
    raw_a: str,
    raw_b: str,
    *,
    entity_schemas: EntitySchemaIndex | None = None,
    nested_store: NestedPropositionStore | None = None,
    grid_memory: CorticalGridMemory | None = None,
    continuous_manifolds: ContinuousManifoldMemory | None = None,
    grammar: CorticalGrammarModel | None = None,
) -> CrossDomainComparison:
    """Intersect two concepts across all 4 cortical layers (0 LLM, 0 SymPy, 0 SQLite)."""
    cid_a = resolve_exact_concept_id(store, raw_a)
    cid_b = resolve_exact_concept_id(store, raw_b)

    res = CrossDomainComparison(raw_a=raw_a, raw_b=raw_b, cid_a=cid_a, cid_b=cid_b)

    # ------------------------------------------------------------------
    # Layer 1: Typed Synaptic Graph Intersection
    # ------------------------------------------------------------------
    if cid_a is not None and cid_b is not None:
        prof_a = _semantic_profile(store, cid_a)
        prof_b = _semantic_profile(store, cid_b)

        # 1a. Exact shared (relation, target) pairs
        shared_facts: list[dict[str, Any]] = []
        contrasting_facts: list[dict[str, Any]] = []
        for rel in sorted(set(prof_a) & set(prof_b)):
            map_a = dict(prof_a[rel])
            map_b = dict(prof_b[rel])
            common_targets = set(map_a) & set(map_b)
            for tgt in common_targets:
                gmean = math.sqrt(max(0.0, map_a[tgt]) * max(0.0, map_b[tgt]))
                shared_facts.append(
                    {
                        "relation": rel,
                        "target": tgt,
                        "weight_a": round(map_a[tgt], 3),
                        "weight_b": round(map_b[tgt], 3),
                        "score": round(gmean, 3),
                    }
                )
            only_a = [t for t, _ in prof_a[rel] if t not in common_targets]
            only_b = [t for t, _ in prof_b[rel] if t not in common_targets]
            if only_a and only_b:
                contrasting_facts.append(
                    {"relation": rel, "a": only_a[:4], "b": only_b[:4]}
                )
        shared_facts.sort(key=lambda x: (-x["score"], x["relation"], x["target"]))
        res.shared_facts = shared_facts
        res.contrasting_facts = contrasting_facts

        # 1b. Cross-relation shared neighbor bridges (same target via different typed relations!)
        targets_a: dict[str, tuple[str, float]] = {}
        for rel, items in prof_a.items():
            for tgt, w in items:
                if tgt not in targets_a or w > targets_a[tgt][1]:
                    targets_a[tgt] = (rel, w)
        targets_b: dict[str, tuple[str, float]] = {}
        for rel, items in prof_b.items():
            for tgt, w in items:
                if tgt not in targets_b or w > targets_b[tgt][1]:
                    targets_b[tgt] = (rel, w)
        already_shared_targets = {f["target"] for f in shared_facts}
        bridges: list[dict[str, Any]] = []
        for tgt in set(targets_a) & set(targets_b):
            if tgt in already_shared_targets or tgt in (cid_a, cid_b):
                continue
            rel_a, wa = targets_a[tgt]
            rel_b, wb = targets_b[tgt]
            if rel_a != rel_b:
                bridges.append(
                    {
                        "target": tgt,
                        "rel_a": rel_a,
                        "rel_b": rel_b,
                        "score": round(math.sqrt(max(0.0, wa) * max(0.0, wb)), 3),
                    }
                )
        bridges.sort(key=lambda x: (-x["score"], x["target"]))
        res.cross_relation_bridges = bridges

    # ------------------------------------------------------------------
    # Layer 2: Level-2 / Level-3 Entity Schema Hierarchy
    # ------------------------------------------------------------------
    if entity_schemas is not None and cid_a is not None and cid_b is not None:
        ha = entity_schemas.concept_hierarchy(store, cid_a)
        hb = entity_schemas.concept_hierarchy(store, cid_b)
        res.hierarchy_a = ha
        res.hierarchy_b = hb
        if ha.get("level2_id") and ha.get("level2_id") == hb.get("level2_id"):
            res.shared_l2_schema = str(ha.get("level2_schema"))
        if ha.get("level3_id") and ha.get("level3_id") == hb.get("level3_id"):
            res.shared_l3_super_schema = str(ha.get("level3_super_schema"))

    # ------------------------------------------------------------------
    # Layer 3: Stage 4 Nested EventFrame Isomorphism & Shared Content
    # ------------------------------------------------------------------
    if nested_store is not None and nested_store.propositions:
        lbl_a = cid_a or raw_a
        lbl_b = cid_b or raw_b
        n_cmp = nested_store.compare_propositions(lbl_a, lbl_b, grammar=grammar)
        res.shared_inner_content = n_cmp["shared_inner_content"]
        res.structural_analogies = n_cmp["structural_analogies"]
        res.causal_chain = n_cmp["causal_chain"]

    # ------------------------------------------------------------------
    # Layer 4: Cortical Grid-Cell Reference Frame Displacement
    # ------------------------------------------------------------------
    if grid_memory is not None and grid_memory.frames:
        pair_candidates = [(raw_a, raw_b)]
        if cid_a and cid_b:
            pair_candidates.append((cid_a, cid_b))
            pair_candidates.append((_pretty(cid_a), _pretty(cid_b)))
        for la, lb in pair_candidates:
            fr = grid_memory.find_frame_for_concepts(la, lb)
            if fr is not None:
                fwd = fr.distance_steps(la, lb)
                bwd = fr.distance_steps(lb, la)
                if fwd is not None or bwd is not None:
                    res.shared_grid_frame = {
                        "frame_name": fr.name,
                        "src": la,
                        "dst": lb,
                        "forward_steps": fwd,
                        "backward_steps": bwd,
                    }
                    break

    # ------------------------------------------------------------------
    # Layer 4b: Continuous/Log-Scale Phase Manifold Isomorphism
    # ------------------------------------------------------------------
    if continuous_manifolds is not None and continuous_manifolds.manifolds:
        res.isomorphic_manifold = continuous_manifolds.compare_manifolds(
            cid_a or raw_a, cid_b or raw_b
        )

    return res

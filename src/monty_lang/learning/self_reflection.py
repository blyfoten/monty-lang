"""Autonomous Self-Reflecting Brain Loop (Unified CorticalGap Currency, 0 LLM Reflection).

Implements Monty's self-directed cognitive loop across all four cortical abstraction layers
with strictly zero domain-specific heuristics and built-in anti-self-confirmation guardrails:

1. **Reflect (0 LLM):** Each cortical organ proposes typed :class:`CorticalGap` records:
   - ``EntitySchemaIndex`` -> ``missing_schema_slot`` (high-prevalence expected L2 slots missing)
   - ``PredictiveSleepModel`` -> ``high_prediction_error`` (concepts with lowest predictive margin)
   - ``CorticalStore`` -> ``dangling_causal_endpoint`` & ``coherence_conflict`` (non-wikilink causal gaps)
   - ``NestedPropositionStore`` -> ``unlinked_nested_concept`` (Stage 4 concepts lacking semantic grounding)
2. **Diagnose (0 LLM):** Ranks gaps via ``uncertainty * structural_reach * drive_weight / (1 + attempts)``
   modulated by persistent :class:`HomeostaticDrives` (epistemic, consolidation, coherence).
3. **Self-Answer Gate (0 LLM):** Attempts internal recall / Predictive Sleep prediction BEFORE
   querying a Tutor and logs ``prediction_before_ask`` so redundant Tutor calls are skipped.
4. **Targeted Tutor Ask (Optional, Budgeted):** When genuinely uncertain and a Tutor is provided,
   invokes :class:`CuriosityExplorer` (0-LLM Broca questions -> 0-LLM Wernicke + Stage 4 Nested
   + Grid digestion -> structured counterfactual verification).
5. **Canary Guard + Sleep Consolidation:** Snapshots a frozen held-out canary set of known facts
   before learning/sleep and verifies 100% retention afterwards; persists full reflection audit log
   in ``CorticalStore`` metadata (``self_reflection_log_v1``).
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from monty_lang.learning.cortical_brain import CorticalBrain
from monty_lang.learning.cortical_reader import CorticalGrammarModel
from monty_lang.learning.dialogue_agency import ActiveDialoguePolicy, HomeostaticDrives
from monty_lang.learning.entity_schemas import EntitySchemaIndex
from monty_lang.learning.lexicon import (
    NON_CAUSAL_GRAPH_RELATIONS,
    is_valid_concept_span,
)
from monty_lang.learning.nested_frames import NestedPropositionStore
from monty_lang.learning.predictive_sleep import PredictiveSleepModel
from monty_lang.llm_bridge.client import LLMBridge
from monty_lang.naming import slugify

GapKind = Literal[
    "missing_schema_slot",
    "high_prediction_error",
    "dangling_causal_endpoint",
    "coherence_conflict",
    "unlinked_nested_concept",
]


@dataclass
class CorticalGap:
    """Single domain-agnostic currency emitted by every cortical organ during self-reflection."""

    gap_id: str
    kind: GapKind
    subject: str
    relation: str
    uncertainty: float
    structural_reach: float
    attempts: int
    priority: float
    source_organ: str
    rationale: str
    prediction_before_ask: str = ""
    pre_confidence: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ReflectionCycleReport:
    """Transparent Glass-Box audit of one autonomous self-reflection & learning cycle."""

    timestamp: float
    focus_topic: str
    gaps_proposed_by_organ: dict[str, int]
    top_gaps: list[dict[str, Any]]
    self_answered_count: int
    tutor_asked_count: int
    tutor_calls_used: int
    new_concepts_learned: int
    typed_synapses_added: int
    nested_propositions_added: int
    verified_edges_added: int
    sleep_triggered: bool
    canary_checked: int
    canary_passed: int
    canary_ok: bool
    drives_before: dict[str, float]
    drives_after: dict[str, float]
    actions: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _drive_weight(drives: HomeostaticDrives, kind: GapKind) -> float:
    """Compute homeostatic priority multiplier (drives modulate weights, never hardcode topics)."""
    if kind == "coherence_conflict":
        return 1.0 + 1.5 * drives.coherence_tension
    if kind in ("missing_schema_slot", "high_prediction_error"):
        return 1.0 + 1.2 * drives.epistemic_pressure
    return 1.0 + 0.8 * drives.epistemic_pressure


def _sample_candidate_cids(
    store: Any,
    *,
    focus_topic: str = "",
    limit: int = 80,
) -> list[str]:
    """Select candidate concepts from CorticalStore (focus-centered or recent + distributed sample)."""
    cids: list[str] = []
    seen: set[str] = set()

    def _add(cid: str) -> None:
        if cid and cid not in seen and cid in store and is_valid_concept_span(cid, allow_generic_nouns=True):
            seen.add(cid)
            cids.append(cid)

    if focus_topic.strip():
        slug = slugify(focus_topic)
        _add(slug)
        if slug in store:
            for rel, _cnt in store.typed_relations_of(slug, direction="out")[:10]:
                if rel in NON_CAUSAL_GRAPH_RELATIONS or rel.startswith("induced:"):
                    continue
                for dst, _w, _ in store.step_typed(slug, rel, top_k=6):
                    _add(str(dst))
                    if len(cids) >= limit:
                        return cids

    # Include most recently added / touched concepts + evenly strided sample across store
    live = store.live_ids()
    n_live = len(live)
    if n_live > 0:
        for lid in reversed(live[-min(30, n_live) :]):
            lbl = store.label_of(int(lid))
            if lbl:
                _add(str(lbl))
            if len(cids) >= limit:
                return cids
        stride = max(1, n_live // max(1, limit))
        for idx in range(0, n_live, stride):
            lbl = store.label_of(int(live[idx]))
            if lbl:
                _add(str(lbl))
            if len(cids) >= limit:
                break
    return cids


def snapshot_canary_facts(store: Any, *, sample_size: int = 20) -> list[tuple[str, str, str]]:
    """Freeze a small held-out canary set of high-confidence typed facts for post-sleep integrity."""
    canary: list[tuple[str, str, str]] = []
    live = store.live_ids()
    if len(live) == 0:
        return canary
    stride = max(1, len(live) // max(1, sample_size * 4))
    for idx in range(0, len(live), stride):
        cid = store.label_of(int(live[idx]))
        if not cid:
            continue
        for rel, _cnt in store.typed_relations_of(cid, direction="out"):
            if rel in NON_CAUSAL_GRAPH_RELATIONS or rel.startswith("induced:"):
                continue
            hits = store.step_typed(cid, rel, top_k=1)
            if hits and float(hits[0][1]) >= 0.85:
                canary.append((str(cid), str(rel), str(hits[0][0])))
                break
        if len(canary) >= sample_size:
            break
    return canary


def verify_canary_facts(store: Any, canary: list[tuple[str, str, str]]) -> tuple[int, int]:
    """Verify frozen canary facts remain intact after autonomous learning/consolidation."""
    if not canary:
        return 0, 0
    passed = 0
    for src, rel, dst in canary:
        hits = store.step_typed(src, rel, top_k=5)
        if any(str(t) == dst for t, _, _ in hits):
            passed += 1
    return passed, len(canary)


class SelfReflectionEngine:
    """Domain-agnostic autonomous self-reflection & budgeted tutor-asking coordinator."""

    LOG_META_KEY = "self_reflection_log_v1"
    ATTEMPTS_META_KEY = "self_reflection_attempts_v1"

    def __init__(
        self,
        brain: CorticalBrain,
        *,
        grammar: CorticalGrammarModel | None = None,
        max_attempts_per_gap: int = 2,
    ) -> None:
        self.brain = brain
        self.grammar = grammar
        self.max_attempts_per_gap = max_attempts_per_gap
        raw_attempts = brain.store.get_meta(self.ATTEMPTS_META_KEY, None)
        self._attempts: dict[str, int] = (
            {str(k): int(v) for k, v in raw_attempts.items()}
            if isinstance(raw_attempts, dict)
            else {}
        )

    def _save_attempts(self) -> None:
        self.brain.store.set_meta(self.ATTEMPTS_META_KEY, dict(self._attempts))

    def _append_log(self, report: ReflectionCycleReport) -> None:
        raw = self.brain.store.get_meta(self.LOG_META_KEY, None)
        hist = list(raw) if isinstance(raw, list) else []
        hist.append(report.to_dict())
        # Keep latest 40 reflection cycles compact in metadata
        self.brain.store.set_meta(self.LOG_META_KEY, hist[-40:])

    def propose_gaps(
        self,
        *,
        focus_topic: str = "",
        drives: HomeostaticDrives | None = None,
        max_gaps: int = 20,
    ) -> tuple[list[CorticalGap], dict[str, int]]:
        """Run 0-LLM self-reflection across all 4 cortical organs and return ranked CorticalGaps."""
        store = self.brain.store
        active_drives = drives or ActiveDialoguePolicy.from_cortical_store(store).drives
        candidates = _sample_candidate_cids(store, focus_topic=focus_topic, limit=80)

        gaps: list[CorticalGap] = []
        seen_ids: set[str] = set()
        by_organ: dict[str, int] = {
            "EntitySchemaIndex": 0,
            "PredictiveSleepModel": 0,
            "CorticalStore": 0,
            "NestedPropositionStore": 0,
        }

        def _add_gap(
            *,
            kind: GapKind,
            subject: str,
            relation: str,
            uncertainty: float,
            structural_reach: float,
            source_organ: str,
            rationale: str,
        ) -> None:
            gid = f"{kind}:{subject}:{relation or '*'}"
            if gid in seen_ids:
                return
            att = self._attempts.get(gid, 0)
            if att >= self.max_attempts_per_gap:
                return
            seen_ids.add(gid)
            dw = _drive_weight(active_drives, kind)
            prio = round(uncertainty * structural_reach * dw / (1.0 + att), 4)
            gaps.append(
                CorticalGap(
                    gap_id=gid,
                    kind=kind,
                    subject=subject,
                    relation=relation,
                    uncertainty=round(uncertainty, 3),
                    structural_reach=round(structural_reach, 3),
                    attempts=att,
                    priority=prio,
                    source_organ=source_organ,
                    rationale=rationale,
                )
            )
            by_organ[source_organ] = by_organ.get(source_organ, 0) + 1

        # ------------------------------------------------------------------
        # Organ 1: EntitySchemaIndex -> missing high-prevalence L2 slots
        # ------------------------------------------------------------------
        ent_idx = EntitySchemaIndex.from_store(store)
        if ent_idx is not None and ent_idx.schemas:
            for cid in candidates:
                sc, missing = ent_idx.missing_expected_slots(store, cid, top_k=2)
                if sc is None or not missing or sc.coherence < 0.45:
                    continue
                out_rel_set = {
                    r
                    for r, _ in store.typed_relations_of(cid, direction="out")
                    if r not in NON_CAUSAL_GRAPH_RELATIONS and not r.startswith("induced:")
                }
                # Require concept's existing typed relations to genuinely overlap the schema signature
                # so noisy/mixed REM clusters never propose off-category slots!
                sig_rels = {
                    (r[0] if isinstance(r, tuple) else str(r))
                    for r in sc.expected_relations
                }
                if out_rel_set and sig_rels and not (out_rel_set & sig_rels):
                    continue
                deg = len(out_rel_set)
                reach = 1.0 + math.log1p(deg)
                for rel_name, prev in missing:
                    if prev < 0.50:
                        continue
                    _add_gap(
                        kind="missing_schema_slot",
                        subject=cid,
                        relation=rel_name,
                        uncertainty=min(0.98, float(prev)),
                        structural_reach=reach,
                        source_organ="EntitySchemaIndex",
                        rationale=(
                            f"Level-2 schema '{sc.name}' (coh={sc.coherence:.2f}) expects '{rel_name}' "
                            f"(prevalence={prev:.0%}), missing on '{cid}'."
                        ),
                    )

        # ------------------------------------------------------------------
        # Organ 2: PredictiveSleepModel -> lowest predictive-margin concepts
        # ------------------------------------------------------------------
        pred_model = PredictiveSleepModel.from_store(store)
        if pred_model is not None and pred_model.feat_weights:
            for cid in candidates[:60]:
                out_rels = [
                    r
                    for r, _ in store.typed_relations_of(cid, direction="out")
                    if r not in NON_CAUSAL_GRAPH_RELATIONS and not r.startswith("induced:")
                ]
                if len(out_rels) < 2:
                    continue
                # Ask Predictive Sleep to predict each relation from the OTHER relations!
                for target_rel in out_rels[:3]:
                    preds = pred_model.predict_for_concept(
                        store, cid, target_rel, schema_index=ent_idx, top_k=2
                    )
                    if not preds:
                        continue
                    top_tgt, top_score = preds[0]
                    actual_tgts = {str(d) for d, _, _ in store.step_typed(cid, target_rel, top_k=5)}
                    margin = (
                        float(top_score) - float(preds[1][1]) if len(preds) >= 2 else float(top_score)
                    )
                    if str(top_tgt) not in actual_tgts and float(top_score) > 0.0:
                        _add_gap(
                            kind="high_prediction_error",
                            subject=cid,
                            relation=target_rel,
                            uncertainty=min(0.95, max(0.45, 1.0 - max(0.0, margin))),
                            structural_reach=1.0 + 0.25 * len(out_rels),
                            source_organ="PredictiveSleepModel",
                            rationale=(
                                f"Predictive Sleep predicted {cid}.{target_rel}={top_tgt} "
                                f"(score={top_score:.2f}), conflicting with stored LTM."
                            ),
                        )

        # ------------------------------------------------------------------
        # Organ 3: CorticalStore -> dangling causal endpoints & contradictions
        # ------------------------------------------------------------------
        q_log = getattr(self.brain, "quarantined_contradictions", ())
        recent_q = list(q_log[-8:]) if q_log else []
        for q_item in recent_q:
            src = str(
                q_item.get("source") if isinstance(q_item, dict) else getattr(q_item, "source", "")
            ).strip()
            tgt = str(
                q_item.get("target") if isinstance(q_item, dict) else getattr(q_item, "target", "")
            ).strip()
            if src and is_valid_concept_span(src, grammar=self.grammar, allow_generic_nouns=True):
                _add_gap(
                    kind="coherence_conflict",
                    subject=src,
                    relation=tgt,
                    uncertainty=0.95,
                    structural_reach=1.8,
                    source_organ="CorticalStore",
                    rationale=f"Quarantined causal contradiction on {src} -> {tgt} awaits conditional resolution.",
                )

        causal_edges = [
            e
            for e in store.strongest_edges(2000)
            if e.relation not in NON_CAUSAL_GRAPH_RELATIONS
        ]
        sources_with_out = {e.source for e in causal_edges}
        in_counts: dict[str, int] = {}
        for e in causal_edges:
            in_counts[e.target] = in_counts.get(e.target, 0) + 1
        for tgt, in_deg in sorted(in_counts.items(), key=lambda kv: -kv[1])[:25]:
            if tgt in sources_with_out:
                continue
            if not is_valid_concept_span(tgt, grammar=self.grammar):
                continue
            _add_gap(
                kind="dangling_causal_endpoint",
                subject=tgt,
                relation="",
                uncertainty=0.78,
                structural_reach=1.0 + math.log1p(in_deg),
                source_organ="CorticalStore",
                rationale=f"Causal endpoint '{tgt}' has {in_deg} incoming edge(s) but 0 outgoing consequences.",
            )

        # ------------------------------------------------------------------
        # Organ 4: NestedPropositionStore -> Stage 4 concepts lacking LTM grounding
        # ------------------------------------------------------------------
        nested = NestedPropositionStore.from_store(store)
        for prop in nested.propositions[-30:]:
            for cand_txt in (prop.primary.agent, prop.secondary.agent):
                slug = slugify(cand_txt)
                if not slug or not is_valid_concept_span(slug, grammar=self.grammar):
                    continue
                if slug not in store or len(store.typed_relations_of(slug, direction="out")) == 0:
                    _add_gap(
                        kind="unlinked_nested_concept",
                        subject=slug,
                        relation="",
                        uncertainty=0.82,
                        structural_reach=1.35,
                        source_organ="NestedPropositionStore",
                        rationale=(
                            f"Stage 4 proposition '{prop.render()[:80]}' references '{slug}', "
                            "which lacks typed semantic grounding in CorticalStore."
                        ),
                    )

        gaps.sort(key=lambda g: (-g.priority, g.gap_id))
        return gaps[:max_gaps], by_organ

    def try_self_answer(self, gap: CorticalGap) -> bool:
        """Attempt 0-LLM internal self-answering BEFORE asking any external Tutor.

        Records ``gap.prediction_before_ask`` and ``gap.pre_confidence``. Returns True iff
        Monty already has high-confidence calibrated internal evidence (saving a Tutor call!).
        """
        store = self.brain.store
        if gap.relation and gap.subject in store:
            # 1. Check direct calibrated typed synapse first
            hits = store.step_typed(gap.subject, gap.relation, top_k=1)
            if hits and float(hits[0][1]) >= 0.85:
                gap.prediction_before_ask = str(hits[0][0])
                gap.pre_confidence = round(float(hits[0][1]), 3)
                return True
            # 2. Check Predictive Sleep internal world-model prediction
            pred_model = PredictiveSleepModel.from_store(store)
            if pred_model is not None and pred_model.feat_weights:
                ent_idx = EntitySchemaIndex.from_store(store)
                preds = pred_model.predict_for_concept(
                    store, gap.subject, gap.relation, schema_index=ent_idx, top_k=2
                )
                if preds:
                    gap.prediction_before_ask = str(preds[0][0])
                    top_s = float(preds[0][1])
                    gap.pre_confidence = round(min(0.99, max(0.0, top_s)), 3)
                    # Only skip Tutor if Predictive Sleep is overwhelmingly confident & unambiguous
                    margin = top_s - (float(preds[1][1]) if len(preds) >= 2 else 0.0)
                    if top_s >= 0.88 and margin >= 0.35:
                        return True
        return False

    def run_cycle(
        self,
        *,
        focus_topic: str = "",
        tutor_bridge: LLMBridge | None = None,
        max_gaps_to_address: int = 2,
        max_turns_per_gap: int = 4,
        allow_sleep: bool = True,
    ) -> ReflectionCycleReport:
        """Run one complete autonomous Self-Reflection -> Self-Answer -> Budgeted Tutor -> Sleep cycle."""
        from monty_lang.pipelines.curiosity_explorer import CuriosityExplorer

        store = self.brain.store
        policy = ActiveDialoguePolicy.from_cortical_store(store)
        drives_before = policy.drives.to_dict()

        # Freeze held-out canary set BEFORE any learning or sleep!
        canary = snapshot_canary_facts(store, sample_size=20)

        # 1. 0-LLM Self-Reflection across all 4 cortical organs
        gaps, by_organ = self.propose_gaps(
            focus_topic=focus_topic,
            drives=policy.drives,
            max_gaps=max(10, max_gaps_to_address * 4),
        )

        self_answered = 0
        tutor_asked = 0
        tutor_calls = 0
        new_concepts = 0
        typed_added = 0
        nested_added = 0
        verified_added = 0
        actions: list[dict[str, Any]] = []

        addressed = 0
        for gap in gaps:
            if addressed >= max_gaps_to_address:
                break

            # 2. Try 0-LLM self-answer first!
            if self.try_self_answer(gap):
                self_answered += 1
                self._attempts[gap.gap_id] = self._attempts.get(gap.gap_id, 0) + 1
                actions.append(
                    {
                        "gap_id": gap.gap_id,
                        "action": "SELF_ANSWERED_0LLM",
                        "prediction": gap.prediction_before_ask,
                        "confidence": gap.pre_confidence,
                    }
                )
                continue

            # 3. Ask Tutor ONLY when genuinely uncertain and a tutor_bridge is available
            if tutor_bridge is None or tutor_bridge.config.is_local:
                actions.append(
                    {
                        "gap_id": gap.gap_id,
                        "action": "DEFERRED_NO_TUTOR",
                        "priority": gap.priority,
                        "rationale": gap.rationale,
                    }
                )
                addressed += 1
                continue

            self._attempts[gap.gap_id] = self._attempts.get(gap.gap_id, 0) + 1
            explorer = CuriosityExplorer(
                self.brain.bridge,
                tutor_bridge=tutor_bridge,
                brain=self.brain,
                grammar=self.grammar,
            )
            topic_str = gap.subject.replace("_", " ")
            ctx_hint = (
                f"focus on attribute '{gap.relation.replace('_', ' ')}' of {topic_str}"
                if gap.relation
                else gap.rationale
            )
            rep = explorer.explore(
                topic_str,
                max_turns=max_turns_per_gap,
                dynamic_stop=True,
                min_turns=min(2, max_turns_per_gap),
                context_hint=ctx_hint,
            )
            tutor_asked += 1
            addressed += 1
            tutor_calls += rep.turns_executed
            new_concepts += len(rep.new_concepts_learned)
            typed_added += rep.typed_synapses_added
            nested_added += rep.nested_propositions_added
            verified_added += rep.verified_edges_added

            # Update homeostatic drives honestly based on real learning outcome
            if rep.typed_synapses_added > 0 or rep.verified_edges_added > 0 or rep.nested_propositions_added > 0:
                policy.drives.on_action_executed("FORAGE")
                policy.drives.on_novel_memory(0.18)
            else:
                policy.drives.on_surprise(0.10)

            actions.append(
                {
                    "gap_id": gap.gap_id,
                    "action": "ASKED_TUTOR",
                    "topic": topic_str,
                    "prediction_before_ask": gap.prediction_before_ask,
                    "turns_used": rep.turns_executed,
                    "typed_synapses_added": rep.typed_synapses_added,
                    "nested_propositions_added": rep.nested_propositions_added,
                    "verified_edges_added": rep.verified_edges_added,
                    "stop_reason": rep.stop_reason,
                }
            )

        # 4. Homeostatic Sleep Consolidation (only when pressure high or new causal edges added)
        sleep_triggered = False
        if allow_sleep and (
            policy.drives.consolidation_pressure >= 0.72
            or verified_added >= 2
        ):
            if 4 <= self.brain.num_concepts <= 50_000:
                self.brain.run_nrem_sleep()
            if verified_added > 0:
                self.brain.run_rem_schema_mining()
            policy.drives.on_action_executed("SLEEP_CONSOLIDATE")
            sleep_triggered = True

        policy.persist_to_cortical_store(store)
        self._save_attempts()

        # 5. Held-out Canary Integrity Verification!
        canary_passed, canary_checked = verify_canary_facts(store, canary)
        canary_ok = (canary_passed == canary_checked) if canary_checked > 0 else True

        report = ReflectionCycleReport(
            timestamp=time.time(),
            focus_topic=focus_topic,
            gaps_proposed_by_organ=by_organ,
            top_gaps=[g.to_dict() for g in gaps[:8]],
            self_answered_count=self_answered,
            tutor_asked_count=tutor_asked,
            tutor_calls_used=tutor_calls,
            new_concepts_learned=new_concepts,
            typed_synapses_added=typed_added,
            nested_propositions_added=nested_added,
            verified_edges_added=verified_added,
            sleep_triggered=sleep_triggered,
            canary_checked=canary_checked,
            canary_passed=canary_passed,
            canary_ok=canary_ok,
            drives_before=drives_before,
            drives_after=policy.drives.to_dict(),
            actions=actions,
        )
        self._append_log(report)
        return report

"""Autonomous Curious Monty Explorer (Bounded Self-Directed Monty <-> LLM Loop).

Lets Monty drive its own learning by inspecting gaps, missing causal dynamics,
colliding siblings, and unverified claims inside its Long-Term Memory—with
three built-in scientific guardrails:

  1. **Anti-Hallucination Guardrail (Tentative Buffer + Flipped Verification):**
     Newly extracted causal edges start *tentative*. Monty asks a flipped
     counterfactual follow-up ("If X *decreases* instead, does Y move in the
     opposite direction?") before promoting the edge to verified LTM; self-
     contradicting LLM answers are quarantined instead of locked into memory!
  2. **Anti-Drift Guardrail (Topic Focus Filter):**
     Scores every discovered frontier concept against the user's goal topic
     embedding and prunes off-topic rabbit holes automatically.
  3. **Hard Budget Guardrail + Periodic Micro-NREM Naps:**
     Enforces a strict ``max_turns`` cap and runs periodic offline NREM sleep
     to sharpen newly acquired concepts without catastrophic forgetting.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from monty_lang.learning.cortical_brain import CorticalBrain
from monty_lang.learning.cortical_intent import Mention, Token, tokenize
from monty_lang.learning.cortical_reader import (
    CorticalGrammarModel,
    CorticalReadingSession,
)
from monty_lang.learning.cortical_views import CausalEdge
from monty_lang.learning.entity_schemas import EntitySchemaIndex
from monty_lang.learning.knowledge_graph_lm import _parse_json_list
from monty_lang.llm_bridge.client import LLMBridge, LocalGenerationUnavailableError
from monty_lang.naming import slugify as _slugify

# Sleep rewrites the whole mapped base, so larger brains only nap when asked to.
_MAX_NAP_CONCEPTS = 50_000

CuriosityDrive = Literal[
    "frontier_gap",
    "schema_slot_fill",
    "entity_schema_slot",
    "causal_probe",
    "context_probe",
    "verify_counterfactual",
    "sibling_disambiguate",
]


@dataclass
class CuriosityTask:
    """One prioritized question in Monty's internal curiosity queue."""

    priority: float
    drive: CuriosityDrive
    concept_id: str
    secondary_id: str | None = None
    tentative_edge: dict[str, Any] | None = None
    hypothesis: dict[str, Any] | None = None
    depth: int = 0


@dataclass
class ExplorationTurnLog:
    turn: int
    drive: CuriosityDrive
    concept_id: str
    question: str
    llm_answer: str
    action_taken: str
    new_concepts_added: list[str]
    edges_tentative: int
    edges_verified: int
    contradictions_caught: int
    rabbit_holes_pruned: int
    prediction_error: float


@dataclass
class ExplorationReport:
    goal_topic: str
    max_turns: int
    turns_executed: int
    concepts_before: int
    concepts_after: int
    new_concepts_learned: list[str]
    verified_edges_added: int
    tentative_edges_remaining: int
    self_contradictions_caught: int
    rabbit_holes_pruned: int
    nrem_naps_taken: int
    discovered_multihop_chains: list[dict[str, Any]]
    turns: list[ExplorationTurnLog] = field(default_factory=list)
    schema_transfer_used: bool = False
    pre_llm_hypothesis: dict[str, Any] | None = None
    turns_saved_estimate: int = 0
    schemas_mined_after: list[dict[str, Any]] = field(default_factory=list)
    stop_reason: str = "budget_reached"
    tutor_model: str = ""
    entity_schema_matched: str = ""
    entity_schema_slots_filled: list[str] = field(default_factory=list)
    wernicke_clauses_parsed: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _unit_vec(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / n) if n > 1e-8 else v


def _mock_explore_answer(task: CuriosityTask, goal_topic: str) -> str:
    """Deterministic structured physics/engineering responses for offline mock testing."""
    c = task.concept_id
    # Deterministic rich mini-domain for offline tests ("electric_motor" / generic topic)
    c_clean = c.replace("_", " ")
    if task.drive == "entity_schema_slot" and task.secondary_id:
        slot_clean = task.secondary_id.replace("_", " ")
        mock_vals = {
            "capital": "Valoria",
            "currency": "Kronar",
            "languages": "Valoric",
            "birth_place": "Oakhaven",
            "awards": "Golden Quill Prize",
        }
        val = mock_vals.get(task.secondary_id, "Valoria")
        return f"The {slot_clean} of {c_clean.title()} is {val}."
    if task.drive == "schema_slot_fill" and task.hypothesis:
        slug = _slugify(goal_topic)
        slots = task.hypothesis.get("predicted_slots") or []
        filled: list[str] = []
        for s in slots:
            if s.get("status") == "invariant":
                filled.append(str(s["value"]))
            else:
                st = _slugify(str(s.get("slot_type", "part")))
                prefix = slug.split("_")[-1] if slug else "target"
                filled.append(f"{prefix}_{st}")
        clauses = [
            f"{filled[i]} drives {filled[i + 1]}" for i in range(len(filled) - 1)
        ]
        return (
            f"CONFIRMED structural match for {goal_topic}: "
            + "; ".join(clauses)
            + "."
        )
    if task.drive == "frontier_gap":
        chain_map: dict[str, str] = {
            _slugify(goal_topic): (
                f"{c} is a core electromechanical system driven by stator_current; "
                f"higher {c} increases rotor_torque and raises winding_heat. "
                "Key components: stator_current, rotor_torque, winding_heat."
            ),
            "stator_current": (
                "stator_current is the electric current flowing through stationary copper coils. "
                "Higher stator_current strengthens magnetic_flux and raises winding_heat."
            ),
            "rotor_torque": (
                "rotor_torque is the rotational twisting force applied to the drive shaft. "
                "Higher rotor_torque accelerates shaft_speed while raising bearing_load."
            ),
            "winding_heat": (
                "winding_heat is thermal energy dissipated in copper motor coils. "
                "Excess winding_heat raises coil_resistance and lowers motor_efficiency."
            ),
            "magnetic_flux": (
                "magnetic_flux is the magnetic field density crossing the motor air gap. "
                "Stronger magnetic_flux increases rotor_torque."
            ),
            "coil_resistance": (
                "coil_resistance is the electrical resistance of heated copper windings. "
                "Higher coil_resistance reduces stator_current under fixed supply voltage."
            ),
            "motor_efficiency": (
                "motor_efficiency is the ratio of mechanical shaft output power to electrical input power. "
                "Higher cooling_airflow lowers winding_heat and increases motor_efficiency."
            ),
        }
        return chain_map.get(
            c,
            f"{c_clean} is a specialized component within {goal_topic} that interacts closely with {c}_load and efficiency.",
        )
    if task.drive == "causal_probe":
        if c == "rotor_torque":
            return "Increasing rotor_torque accelerates shaft_speed (+1) and increases bearing_load (+1)."
        if c == "winding_heat":
            return "Increasing winding_heat lowers motor_efficiency (-1) and raises coil_resistance (+1)."
        if c == "stator_current":
            return "Increasing stator_current strengthens magnetic_flux (+1) and raises winding_heat (+1)."
        return f"Increasing {c} strengthens {c}_output (+1) and lowers system_slack (-1)."
    if task.drive == "verify_counterfactual" and task.tentative_edge:
        src = task.tentative_edge["source"]
        tgt = task.tentative_edge["target"]
        pol = int(task.tentative_edge["polarity"])
        opp = "decreases" if pol > 0 else "increases"
        return f"CONFIRMED: When {src} decreases, {tgt} reliably {opp} in the opposite direction."
    if task.drive == "context_probe":
        return (
            f"In {goal_topic}, {c_clean} holds under normal operating regimes and breaks down "
            "or reverses under extreme saturation or boundary violations."
        )
    if task.drive == "sibling_disambiguate" and task.secondary_id:
        return (
            f"{c} primarily governs energy conversion in {goal_topic}, whereas "
            f"{task.secondary_id} governs dissipative loss or downstream load."
        )
    return f"{c_clean} operates inside {goal_topic}."


class CuriosityExplorer:
    """Bounded, self-directed curiosity loop driving Monty to learn from an LLM."""

    def __init__(
        self,
        bridge: LLMBridge,
        *,
        tutor_bridge: LLMBridge | None = None,
        brain: CorticalBrain | None = None,
        grammar: CorticalGrammarModel | None = None,
        relevance_threshold: float = 0.36,
        max_depth: int = 3,
        seed: int = 42,
    ) -> None:
        self.bridge = bridge
        # Separate Tutor LLM bridge lets forked Monty brains learn from DIFFERENT LLMs
        # (e.g. gemini-3.1-flash-lite) while sharing the EXACT same local embedding bridge!
        self.tutor_bridge = tutor_bridge or bridge
        self.brain = brain if brain is not None else CorticalBrain(bridge, seed=seed)
        if grammar is not None:
            self.grammar: CorticalGrammarModel | None = grammar
        else:
            default_g = CorticalGrammarModel.discover_default()
            self.grammar = CorticalGrammarModel.load(default_g) if default_g is not None else None
        self.entity_schemas: EntitySchemaIndex | None = EntitySchemaIndex.from_store(self.brain.store)
        self.relevance_threshold = relevance_threshold
        self.max_depth = max_depth

        self._queue: list[CuriosityTask] = []
        self._asked_keys: set[tuple[str, str, str]] = set()
        self._tentative_edges: dict[tuple[str, str], dict[str, Any]] = {}
        self._topic_vec: np.ndarray | None = None
        self._explored_concepts: list[str] = []

    @property
    def touched(self) -> list[str]:
        """Every concept this explorer has written to."""
        return list(self._explored_concepts)

    def _enqueue(self, task: CuriosityTask) -> None:
        key = (task.drive, task.concept_id, task.secondary_id or "")
        if key in self._asked_keys:
            return
        # Deduplicate queue by key, keeping higher priority
        for existing in self._queue:
            if (existing.drive, existing.concept_id, existing.secondary_id or "") == key:
                existing.priority = max(existing.priority, task.priority)
                return
        self._queue.append(task)

    def _pop_next_task(self) -> CuriosityTask | None:
        if not self._queue:
            return None
        self._queue.sort(key=lambda t: t.priority, reverse=True)
        task = self._queue.pop(0)
        self._asked_keys.add((task.drive, task.concept_id, task.secondary_id or ""))
        return task

    def _topic_relevance(self, concept_name: str, desc: str) -> float:
        """Anti-drift guardrail: measure semantic similarity to the user's goal topic."""
        if self._topic_vec is None:
            return 1.0
        if self.bridge.config.is_offline:
            # In offline mock mode, reject explicit off-topic distractors cleanly
            low = f"{concept_name} {desc}".lower()
            if any(w in low for w in ("astrology", "horoscope", "celebrity", "gossip")):
                return 0.05
            return 0.85
        v = _unit_vec(self.bridge.embed([f"{concept_name.replace('_', ' ')}: {desc}"])[0])
        return float(np.dot(v, self._topic_vec))

    def _commit_concept(self, cid: str, *, role: str, text: str, family: str) -> bool:
        """Store newly discovered knowledge; ``True`` if the concept was unknown."""
        store = self.brain.store
        record = store.get(cid)
        with store.transaction():
            store.upsert(
                cid, family=family if record is None else None, facts={role: text},
                description=None if record is not None and record.description else text,
            )
            self.brain.start_episode(mode="train", target_name=cid)
            self.brain.step_text(role, f"{cid.replace('_', ' ')}: {text}")
            self.brain.end_episode()
        if cid not in self._explored_concepts:
            self._explored_concepts.append(cid)
        return record is None

    def _extract_structured_answer(
        self,
        answer_text: str,
        *,
        focus_concept: str,
    ) -> tuple[str, list[dict[str, Any]], list[str]]:
        """Extract clean definition, candidate causal edges, and new frontier terms."""
        if self.bridge.config.backend == "mock" or self.tutor_bridge.config.is_offline:
            # The scripted tutor names every concept as a snake_case identifier.
            def identifiers(tokens: list[Token]) -> list[Mention]:
                return [Mention(i, i, t.text, t.text) for i, t in enumerate(tokens) if "_" in t.text]

            edges = self.brain.extract_relations(answer_text, find=identifiers)
            named = dict.fromkeys(m.phrase for m in identifiers(tokenize(answer_text)))
            frontier = [name for name in named if name != focus_concept]
            return answer_text.strip(), edges, frontier

        prompt = (
            f"Focus concept: {focus_concept}\n"
            f"Tutor explanation:\n{answer_text}\n\n"
            "Extract a JSON array of objects representing ALL direct signed causal links stated above.\n"
            "Each object must have keys:\n"
            '  "source": short lowercase_snake_case concept ID (reuse canonical hub names when applicable),\n'
            '  "source_type": short 1-2 word abstract functional category for the source (in ANY domain, e.g. "cache", "rate", "regulator", "conduit", "store", "signal", "policy"),\n'
            '  "source_desc": crisp 1-sentence description,\n'
            '  "relation": short verb phrase (e.g. "increases", "lowers", "drives", "reduces"),\n'
            '  "target": short lowercase_snake_case concept ID,\n'
            '  "target_type": short 1-2 word abstract functional category for the target,\n'
            '  "target_desc": crisp 1-sentence description,\n'
            '  "polarity": +1 if increasing source increases/triggers target, -1 if it decreases/reduces/inhibits target,\n'
            '  "evidence": 1 concise summary sentence.\n'
            "Output strict JSON array ONLY (or [] if no direct causal link)."
        )
        raw = self.tutor_bridge.generate_text(
            prompt=prompt,
            system_instruction="You are Wernicke, extracting signed causal links as strict JSON.",
            temperature=0.0,
        )
        edges = _parse_json_list(raw)
        frontier = []
        for e in edges:
            for k in ("source", "target"):
                nm = _slugify(str(e.get(k, "")))
                if nm and nm != focus_concept and nm not in frontier:
                    frontier.append(nm)
        return answer_text.strip(), edges, frontier

    def _ask_tutor(
        self,
        task: CuriosityTask,
        goal_topic: str,
        *,
        context_hint: str = "",
    ) -> tuple[str, str]:
        """Formulate Monty's curious question and query the LLM partner."""
        c = task.concept_id.replace("_", " ")
        ctx_clean = context_hint.strip()
        topic_ref = f"{goal_topic} ({ctx_clean})" if ctx_clean else goal_topic
        if task.drive == "entity_schema_slot" and task.secondary_id:
            slot_clean = task.secondary_id.replace("_", " ")
            sc_name = str((task.hypothesis or {}).get("schema_name", "entity"))
            q = (
                f"Schema-guided curiosity check for '{c}' (matched Level-2 Schema '{sc_name}'): "
                f"my memory is missing its expected '{slot_clean}' attribute. "
                f"What is the {slot_clean} of {c}? Answer concisely in 1-2 factual sentences naming the exact entity or value."
            )
        elif task.drive == "schema_slot_fill" and task.hypothesis:
            tmpl = str(task.hypothesis.get("template", ""))
            missing = [
                f"[{s['slot_type']}] (analogous to {', '.join(s.get('analogies') or [])})"
                for s in (task.hypothesis.get("predicted_slots") or [])
                if s.get("status") == "missing"
            ]
            examples = [
                " -> ".join(inst) for inst in (task.hypothesis.get("source_instances") or [])[:3]
            ]
            q = (
                f"Hypothesis-first schema transfer check for '{goal_topic}': "
                f"from prior pathways ({'; '.join(examples)}), my Level-2 model predicts that "
                f"'{goal_topic}' follows the causal skeleton: {tmpl}. "
                f"FIRST: If this pathway is from a completely different domain or does NOT structurally "
                f"apply to '{goal_topic}', reply starting with NOT_A_MATCH and briefly explain what "
                f"'{goal_topic}' actually is instead. "
                f"OTHERWISE, reply starting with MATCH, fill in the exact domain-specific names "
                f"for the missing slots: {'; '.join(missing)}, state the direct step-by-step "
                "cause-and-effect chain using those exact names, and note any structural exception."
            )
        elif task.drive == "frontier_gap":
            q = (
                f"In the context of {goal_topic}, what is '{c}' (identity), what are its key "
                f"components, actors, or internal elements (structure), what setting or scope does "
                f"it operate in (context), and what direct antecedent-to-consequence relationships "
                "connect it to neighboring concepts?"
            )
        elif task.drive == "causal_probe":
            q = (
                f"In {goal_topic}, if '{c}' increases, intensifies, or occurs more strongly, what "
                "specific downstream outcomes, actors, or quantities directly increase or decrease, and why?"
            )
        elif task.drive == "context_probe":
            q = (
                f"In {goal_topic}, under what specific context, era, regime, or boundary conditions "
                f"does '{c}' hold true — and where does its behavior break down, reverse, or differ "
                "from its closest lookalike?"
            )
        elif task.drive == "verify_counterfactual" and task.tentative_edge:
            src = task.tentative_edge["source"].replace("_", " ")
            tgt = task.tentative_edge["target"].replace("_", " ")
            pol = int(task.tentative_edge["polarity"])
            claim_dir = "increases" if pol > 0 else "decreases"
            opp_dir = "decrease" if pol > 0 else "increase"
            q = (
                f"Counterfactual verification check in {goal_topic}: earlier I noted that "
                f"increasing '{src}' {claim_dir} '{tgt}'. If '{src}' DECREASES instead, "
                f"does '{tgt}' reliably {opp_dir}? Reply starting with CONFIRMED or CONTRADICTED and explain briefly."
            )
        else:
            other = (task.secondary_id or "neighbor").replace("_", " ")
            q = (
                f"In {goal_topic}, my memory sees '{c}' and '{other}' as closely related. "
                f"How do '{c}' and '{other}' strictly contrast in identity, role, or boundary cases?"
            )

        if self.tutor_bridge.config.backend == "mock":
            return q, _mock_explore_answer(task, goal_topic)

        prompt_text = f"[Sense & domain grounding: {ctx_clean}]\n{q}" if ctx_clean else q
        sys_msg = (
            "You are a precise, clear domain tutor teaching a curious Monty agent. "
            "Answer accurately in 2-3 crisp, concrete sentences naming specific mechanisms, actors, or quantities."
        )
        if ctx_clean:
            sys_msg += (
                f" Stay strictly within this sense/domain grounding ({topic_ref}); "
                "never drift to homonyms or unrelated meanings of the word."
            )
        ans = self.tutor_bridge.generate_text(
            prompt=prompt_text,
            system_instruction=sys_msg,
            temperature=0.2,
        ).strip()
        return q, ans

    def _discover_new_multihop_chains(self) -> list[dict[str, Any]]:
        """Run 0-LLM spreading activation across newly learned graph to reveal 2+ hop chains."""
        chains: list[dict[str, Any]] = []
        seen_pairs: set[tuple[str, str]] = set()
        for start in self._explored_concepts[:10]:
            spread = self.brain.predict_downstream(start, max_hops=4)
            for ef in spread.get("effects", []):
                if ef["hops"] >= 2:
                    pair = (start, ef["concept"])
                    if pair not in seen_pairs:
                        seen_pairs.add(pair)
                        chains.append(
                            {
                                "start": start,
                                "target": ef["concept"],
                                "hops": ef["hops"],
                                "net_direction": ef["net_direction"],
                                "net_polarity": ef["net_polarity"],
                                "path": ef["path"],
                            }
                        )
        chains.sort(key=lambda x: x["hops"], reverse=True)
        return chains[:10]

    def explore(
        self,
        goal_topic: str,
        *,
        max_turns: int = 10,
        dynamic_stop: bool = True,
        min_turns: int = 5,
        surprise_floor: float = 0.25,
        context_hint: str = "",
        save_path: str | Path | None = None,
    ) -> ExplorationReport:
        """Run a bounded autonomous curiosity exploration loop around ``goal_topic``.

        When ``dynamic_stop=True``, Monty monitors its own verification debt,
        marginal information gain, 6-coordinate coverage, and cortical surprise
        to stop early once the topic has converged instead of burning a fixed
        number of turns. When ``context_hint`` is provided, Monty anchors both
        the tutor prompts and anti-drift embedding vector to that exact sense
        (preventing polysemy / homonym sense-hopping).
        """
        topic = goal_topic.strip()
        if not topic:
            raise ValueError("Goal topic cannot be empty.")
        if self.tutor_bridge.config.is_local:
            # Never substitute scripted mock answers here: they would be stored as real facts.
            raise LocalGenerationUnavailableError(
                "Curiosity exploration needs a teacher LLM, but the "
                f"'{self.tutor_bridge.config.backend}' backend is embedding-only."
            )
        ctx_hint = context_hint.strip()
        anchor_text = f"{topic} ({ctx_hint})" if ctx_hint else topic
        budget = max(1, min(int(max_turns), 30))
        min_req = max(1, min(int(min_turns), budget))
        family_tag = f"explored_{_slugify(topic)[:20]}"
        tutor_model_name = (
            f"{self.tutor_bridge.config.backend}:{self.tutor_bridge.config.chat_model}"
        )

        self._topic_vec = _unit_vec(self.bridge.embed([anchor_text])[0])
        concepts_before = self.brain.num_concepts
        new_concepts_total: list[str] = []
        verified_added = 0
        contradictions_caught = 0
        pruned_total = 0
        nrem_naps = 0
        turn_logs: list[ExplorationTurnLog] = []
        stop_reason = "budget_reached"
        low_gain_streak = 0
        context_stored = False

        seed_id = _slugify(topic)
        entity_schema_matched = ""
        entity_schema_slots_filled: list[str] = []
        wernicke_clauses_parsed = 0

        # --- LEVEL-2 ENTITY SCHEMA SLOT CHECK (0 LLM!) ---
        # If this entity already matches an unsupervised REM Level-2 Entity Schema (e.g. Country,
        # City, Author, Landmark), queue targeted questions strictly for its missing expected slots!
        entity_slot_tasks_queued = 0
        if self.entity_schemas is not None and seed_id in self.brain.store:
            sc_match, missing_slots = self.entity_schemas.missing_expected_slots(
                self.brain.store, seed_id, top_k=min(3, max(1, budget - 1))
            )
            if sc_match is not None and missing_slots:
                entity_schema_matched = sc_match.name
                for slot_idx, (rel_name, prev) in enumerate(missing_slots):
                    self._enqueue(
                        CuriosityTask(
                            priority=11.5 - 0.2 * slot_idx,
                            drive="entity_schema_slot",
                            concept_id=seed_id,
                            secondary_id=rel_name,
                            hypothesis={"schema_name": sc_match.name, "slot": rel_name, "prevalence": prev},
                            depth=0,
                        )
                    )
                    entity_slot_tasks_queued += 1

        # --- LEVEL-2 CAUSAL SCHEMA TRANSFER CHECK (0 LLM chat calls!) ---
        # Before exploring blindly from scratch, check if Monty already induced a
        # higher-level Level-2 causal schema from related prior topics!
        hyp = self.brain.propose_schema_hypothesis(anchor_text) if entity_slot_tasks_queued == 0 else None
        schema_transfer_used = False
        pre_llm_hypothesis: dict[str, Any] | None = None
        if hyp is not None and hyp.matched:
            schema_transfer_used = True
            pre_llm_hypothesis = hyp.to_dict()
            self._enqueue(
                CuriosityTask(
                    priority=12.0,
                    drive="schema_slot_fill",
                    concept_id=seed_id,
                    hypothesis=pre_llm_hypothesis,
                    depth=0,
                )
            )
        elif entity_slot_tasks_queued == 0:
            self._enqueue(
                CuriosityTask(priority=10.0, drive="frontier_gap", concept_id=seed_id, depth=0)
            )

        for turn_idx in range(1, budget + 1):
            # In schema-transfer or entity-schema-slot mode, stop early once queued slots finish!
            if schema_transfer_used and not self._queue and turn_idx > 1:
                stop_reason = "schema_transfer_converged"
                break
            if entity_slot_tasks_queued > 0 and not self._queue and turn_idx > 1:
                stop_reason = "entity_schema_slots_filled"
                break

            # Dynamic Convergence Stopping (0 LLM!): stop early when verification debt is 0
            # AND either marginal information gain dried up OR core 6-coordinate mastery is reached!
            if (
                dynamic_stop
                and not schema_transfer_used
                and turn_idx > min_req
                and not self._tentative_edges
            ):
                recent_errs = [t.prediction_error for t in turn_logs[-2:]]
                avg_recent_err = (
                    sum(recent_errs) / len(recent_errs) if recent_errs else 1.0
                )
                if low_gain_streak >= 2:
                    stop_reason = "converged_low_info_gain"
                    break
                if (
                    context_stored
                    and verified_added >= 3
                    and avg_recent_err < surprise_floor
                ):
                    stop_reason = "converged_low_surprise"
                    break

            # If queue runs dry in from-scratch mode, spawn a sibling disambiguation
            if not self._queue and not schema_transfer_used and len(self._explored_concepts) >= 2:
                self._enqueue(
                    CuriosityTask(
                        priority=4.0,
                        drive="sibling_disambiguate",
                        concept_id=self._explored_concepts[0],
                        secondary_id=self._explored_concepts[-1],
                        depth=1,
                    )
                )

            task = self._pop_next_task()
            if task is None:
                break

            question, answer = self._ask_tutor(task, topic, context_hint=ctx_hint)
            turn_new: list[str] = []
            turn_tent = 0
            turn_ver = 0
            turn_contra = 0
            turn_pruned = 0

            # Measure Monty's surprise (prediction error) BEFORE updating LTM
            pred_err = (
                self.brain.prediction_error(task.concept_id, "define", answer)
                if task.concept_id in self.brain.store
                else 1.0
            )

            # --- HANDLE VERIFICATION FOLLOW-UP (Anti-Hallucination Guardrail!) ---
            if task.drive == "verify_counterfactual" and task.tentative_edge:
                te = task.tentative_edge
                src, tgt = te["source"], te["target"]
                pol = int(te["polarity"])
                head = answer.upper().strip()
                confirmed = ("CONTRADICT" not in head[:30]) and (
                    "CONFIRMED" in head[:30] or "YES" in head[:20] or "OPPOSITE" in head[:80]
                )
                if confirmed:
                    # Promote tentative edge -> Verified Monty Signed LTM!
                    existing = self.brain.edges.get((src, tgt))
                    if existing is not None and existing.polarity != pol:
                        contradictions_caught += 1
                        turn_contra += 1
                        action_taken = f"Quarantined conflict against existing LTM edge {src} -> {tgt}"
                    else:
                        ep_scope = f"explore:{seed_id}"
                        self.brain.edges[(src, tgt)] = CausalEdge(
                            source=src,
                            target=tgt,
                            relation=te["relation"],
                            polarity=pol,
                            evidence_text=te["evidence"],
                            doc_id=f"{ep_scope}:t{turn_idx}",
                            episodes=[ep_scope],
                            source_models=[tutor_model_name],
                        )
                        self._tentative_edges.pop((src, tgt), None)
                        verified_added += 1
                        turn_ver += 1
                        action_taken = f"PROMOTED verified edge: {src} --[{te['relation']}, {pol:+d}]--> {tgt}"
                else:
                    # LLM contradicted its own earlier claim -> Quarantine!
                    self._tentative_edges.pop((src, tgt), None)
                    contradictions_caught += 1
                    turn_contra += 1
                    action_taken = f"REJECTED self-contradicting claim: {src} -> {tgt}"

            elif task.drive == "entity_schema_slot" and task.secondary_id:
                slot_rel = task.secondary_id
                self._commit_concept(
                    task.concept_id, role=slot_rel, text=answer, family=family_tag
                )
                entity_schema_slots_filled.append(slot_rel)
                # Digest the tutor's answer through Monty's own Round-2 0-LLM Wernicke!
                parsed_targets: list[str] = []
                slot_words = set(slot_rel.split("_")) | {
                    "the", "a", "an", "is", "are", "was", "were",
                    "it", "its", "he", "she", "they", "which", "that", "who",
                }
                subj_words = set(task.concept_id.split("_"))
                if self.grammar is not None:
                    rsess = CorticalReadingSession(self.grammar)
                    rsess.stm.observe(
                        task.concept_id.replace("_", " "),
                        upos="PROPN",
                        role="AGENT",
                        sentence_idx=-1,
                    )
                    revents = rsess.read_passage(answer)
                    wernicke_clauses_parsed += len(revents)
                    for rev in revents:
                        for cand_span in (rev.patient, *(sp for _, sp in rev.obliques), rev.agent):
                            c_slug = _slugify(cand_span)
                            if not c_slug or c_slug == task.concept_id or c_slug == slot_rel:
                                continue
                            c_parts = set(c_slug.split("_"))
                            if c_parts <= (slot_words | subj_words | {"of", "in", "for", "s"}):
                                continue
                            if c_slug not in parsed_targets:
                                parsed_targets.append(c_slug)
                # Commit calibrated typed synapses for targets that exist (or create them cleanly)
                typed_added: list[str] = []
                for tgt_slug in parsed_targets[:3]:
                    if tgt_slug not in self.brain.store:
                        self._commit_concept(tgt_slug, role="identity", text=f"Related {slot_rel.replace('_', ' ')} of {task.concept_id.replace('_', ' ')}.", family=family_tag)
                        turn_new.append(tgt_slug)
                        new_concepts_total.append(tgt_slug)
                    self.brain.store.add_typed_synapses([(task.concept_id, slot_rel, tgt_slug, 0.92, 1)])
                    typed_added.append(tgt_slug)
                action_taken = (
                    f"Filled Level-2 Schema slot '{task.concept_id}.{slot_rel}' via 0-LLM Wernicke "
                    + (f"-> typed synapse(s): {', '.join(typed_added)}" if typed_added else "(stored in LTM)")
                )

            elif task.drive == "context_probe":
                self._commit_concept(
                    task.concept_id, role="context", text=answer, family=family_tag
                )
                context_stored = True
                action_taken = f"Stored context & boundary scope for '{task.concept_id}'"

            elif task.drive == "sibling_disambiguate":
                self._commit_concept(
                    task.concept_id, role="contrast", text=answer, family=family_tag
                )
                action_taken = f"Stored contrast boundary separating {task.concept_id} vs {task.secondary_id}"

            else:
                # frontier_gap, schema_slot_fill, or causal_probe -> Universal Cognitive Coordinates!
                role_name = (
                    "identity"
                    if task.drive in ("frontier_gap", "schema_slot_fill")
                    else "antecedent"
                )
                is_new = self._commit_concept(
                    task.concept_id, role=role_name, text=answer, family=family_tag
                )
                if is_new:
                    turn_new.append(task.concept_id)
                    new_concepts_total.append(task.concept_id)
                # On the initial frontier_gap for the seed topic, also queue one context/boundary probe!
                if task.drive == "frontier_gap" and task.depth == 0:
                    self._enqueue(
                        CuriosityTask(
                            priority=6.9,
                            drive="context_probe",
                            concept_id=task.concept_id,
                            depth=0,
                        )
                    )

                # Extract causal edges & unknown frontier concepts!
                _, cand_edges, frontier_names = self._extract_structured_answer(
                    answer, focus_concept=task.concept_id
                )

                edge_cap = 4 if task.drive == "schema_slot_fill" else 3
                for e in cand_edges[:edge_cap]:
                    raw_src = str(e.get("source", "")).strip()
                    raw_tgt = str(e.get("target", "")).strip()
                    s_desc = str(e.get("source_desc") or raw_src).strip()
                    t_desc = str(e.get("target_desc") or raw_tgt).strip()
                    src = self.brain._canonicalize_entity(raw_src, s_desc)
                    tgt = self.brain._canonicalize_entity(raw_tgt, t_desc)
                    if not src or not tgt or src == tgt or src == "unknown_entity" or tgt == "unknown_entity":
                        continue
                    s_type = str(e.get("source_type") or "").strip()
                    t_type = str(e.get("target_type") or "").strip()
                    rel = _slugify(str(e.get("relation") or "affects"))
                    pol = -1 if int(e.get("polarity", 1)) < 0 else 1
                    ev_txt = str(e.get("evidence") or answer[:200]).strip()

                    # Anti-Drift Guardrail: check topic relevance of both source & target!
                    rel_score = min(
                        self._topic_relevance(src, s_desc),
                        self._topic_relevance(tgt, t_desc),
                    )
                    if rel_score < self.relevance_threshold:
                        pruned_total += 1
                        turn_pruned += 1
                        continue

                    # Check against already-verified LTM edges for contradiction or reinforcement!
                    existing = self.brain.edges.get((src, tgt))
                    if existing is not None:
                        if existing.polarity != pol:
                            contradictions_caught += 1
                            turn_contra += 1
                        else:
                            # Reinforce shared hub edge & tag with current episode so REM
                            # schema mining preserves unbroken paths across shared hubs!
                            existing.support_count += 1
                            ep_scope = f"explore:{seed_id}"
                            if ep_scope not in existing.episodes:
                                existing.episodes.append(ep_scope)
                            if tutor_model_name not in existing.source_models:
                                existing.source_models.append(tutor_model_name)
                            self.brain.edges[(src, tgt)] = existing
                        continue

                    # Commit basic node descriptions & IS-A functional types!
                    for nid, ndesc, ntype in ((src, s_desc, s_type), (tgt, t_desc, t_type)):
                        is_new = self._commit_concept(
                            nid, role="identity", text=ndesc, family=family_tag
                        )
                        self.brain.register_concept_type(nid, ntype)
                        if is_new:
                            turn_new.append(nid)
                            new_concepts_total.append(nid)

                    # Place edge in TENTATIVE buffer & enqueue high-priority flipped verification!
                    te_dict = {
                        "source": src,
                        "target": tgt,
                        "relation": rel,
                        "polarity": pol,
                        "evidence": ev_txt,
                    }
                    self._tentative_edges[(src, tgt)] = te_dict
                    turn_tent += 1
                    self._enqueue(
                        CuriosityTask(
                            priority=9.2,
                            drive="verify_counterfactual",
                            concept_id=src,
                            secondary_id=tgt,
                            tentative_edge=te_dict,
                            depth=task.depth,
                        )
                    )

                # Explicit NOT_A_MATCH bailout: if the LLM says the proposed Level-2 schema
                # belongs to a different domain, cancel schema transfer & learn from scratch!
                if task.drive == "schema_slot_fill":
                    head_u = answer.upper().strip()[:40]
                    if "NOT_A_MATCH" in head_u or "NOT A MATCH" in head_u:
                        schema_transfer_used = False
                        pre_llm_hypothesis = None
                        self._enqueue(
                            CuriosityTask(
                                priority=10.0,
                                drive="frontier_gap",
                                concept_id=task.concept_id,
                                depth=0,
                            )
                        )
                        action_taken = (
                            f"Rejected cross-domain schema transfer for '{task.concept_id}' "
                            "(NOT_A_MATCH) -> falling back to from-scratch exploration"
                        )
                        turn_logs.append(
                            ExplorationTurnLog(
                                turn=turn_idx,
                                drive=task.drive,
                                concept_id=task.concept_id,
                                question=question,
                                llm_answer=answer,
                                action_taken=action_taken,
                                new_concepts_added=turn_new,
                                edges_tentative=0,
                                edges_verified=0,
                                contradictions_caught=0,
                                rabbit_holes_pruned=0,
                                prediction_error=round(float(pred_err), 3),
                            )
                        )
                        continue

                # In schema_slot_fill mode, we do NOT fan out into a 10-turn breadth-first crawl:
                # we just verify the filled hypothesis edges and stop early! (Unless 0 edges were
                # extracted, in which case fall back to a regular frontier_gap.)
                if task.drive == "schema_slot_fill":
                    if turn_tent == 0:
                        schema_transfer_used = False
                        self._enqueue(
                            CuriosityTask(
                                priority=9.0,
                                drive="frontier_gap",
                                concept_id=task.concept_id,
                                depth=0,
                            )
                        )
                elif task.depth < self.max_depth:
                    for fname in frontier_names[:3]:
                        if self._topic_relevance(fname, fname) < self.relevance_threshold:
                            pruned_total += 1
                            turn_pruned += 1
                            continue
                        if fname not in self._explored_concepts:
                            self._enqueue(
                                CuriosityTask(
                                    priority=8.0 - 0.8 * task.depth,
                                    drive="frontier_gap",
                                    concept_id=fname,
                                    depth=task.depth + 1,
                                )
                            )
                        else:
                            self._enqueue(
                                CuriosityTask(
                                    priority=6.5 - 0.5 * task.depth,
                                    drive="causal_probe",
                                    concept_id=fname,
                                    depth=task.depth + 1,
                                )
                            )

                if task.drive == "frontier_gap" and turn_tent == 0:
                    self._enqueue(
                        CuriosityTask(
                            priority=7.0,
                            drive="causal_probe",
                            concept_id=task.concept_id,
                            depth=task.depth,
                        )
                    )

                action_taken = (
                    f"Schema slot-fill for '{task.concept_id}'; queued {turn_tent} filled edge(s) for verification"
                    if task.drive == "schema_slot_fill"
                    else f"Learned '{task.concept_id}' ({role_name}); queued {turn_tent} tentative edge(s) for verification"
                )

            turn_logs.append(
                ExplorationTurnLog(
                    turn=turn_idx,
                    drive=task.drive,
                    concept_id=task.concept_id,
                    question=question,
                    llm_answer=answer,
                    action_taken=action_taken,
                    new_concepts_added=turn_new,
                    edges_tentative=turn_tent,
                    edges_verified=turn_ver,
                    contradictions_caught=turn_contra,
                    rabbit_holes_pruned=turn_pruned,
                    prediction_error=round(float(pred_err), 3),
                )
            )

            # Track consecutive low-information-gain exploratory turns for dynamic stopping
            if task.drive in ("frontier_gap", "causal_probe"):
                if not turn_new and turn_tent == 0:
                    low_gain_streak += 1
                else:
                    low_gain_streak = 0

            # Periodic micro-NREM nap every 6 turns to consolidate newly acquired knowledge!
            if turn_idx % 6 == 0 and 4 <= self.brain.num_concepts <= _MAX_NAP_CONCEPTS:
                self.brain.run_nrem_sleep()
                nrem_naps += 1

        # Final consolidation nap + 0-LLM REM Schema Mining (only when causal edges were added)!
        if 4 <= self.brain.num_concepts <= _MAX_NAP_CONCEPTS:
            self.brain.run_nrem_sleep()
            nrem_naps += 1
        schemas_after = (
            self.brain.run_rem_schema_mining()
            if verified_added > 0
            else [s.to_summary_dict() for s in self.brain.schemas.values()]
        )

        if save_path is not None:
            self.brain.save(save_path)

        chains = self._discover_new_multihop_chains() if verified_added > 0 else []
        turns_saved = (
            max(0, budget - len(turn_logs))
            if (schema_transfer_used or stop_reason.startswith("converged_"))
            else 0
        )
        return ExplorationReport(
            goal_topic=topic,
            max_turns=budget,
            turns_executed=len(turn_logs),
            concepts_before=concepts_before,
            concepts_after=self.brain.num_concepts,
            new_concepts_learned=list(dict.fromkeys(new_concepts_total)),
            verified_edges_added=verified_added,
            tentative_edges_remaining=len(self._tentative_edges),
            self_contradictions_caught=contradictions_caught,
            rabbit_holes_pruned=pruned_total,
            nrem_naps_taken=nrem_naps,
            discovered_multihop_chains=chains,
            turns=turn_logs,
            schema_transfer_used=schema_transfer_used,
            pre_llm_hypothesis=pre_llm_hypothesis,
            turns_saved_estimate=turns_saved,
            schemas_mined_after=schemas_after,
            stop_reason=stop_reason,
            tutor_model=tutor_model_name,
            entity_schema_matched=entity_schema_matched,
            entity_schema_slots_filled=entity_schema_slots_filled,
            wernicke_clauses_parsed=wernicke_clauses_parsed,
        )

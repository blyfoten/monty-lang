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

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from monty_lang.envs.curriculum_500 import _slugify
from monty_lang.learning.knowledge_graph_lm import (
    CausalEdge,
    ConnectedMontyBrain,
    _parse_json_list,
)
from monty_lang.learning.relational_lm import RelationalMontyAgent
from monty_lang.learning.sparse_sdr_lm import SparseSDRMontyAgent
from monty_lang.llm_bridge.client import LLMBridge, LocalGenerationUnavailableError

CuriosityDrive = Literal[
    "frontier_gap",
    "schema_slot_fill",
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
        kg_brain: ConnectedMontyBrain | None = None,
        main_agent: RelationalMontyAgent | SparseSDRMontyAgent | None = None,
        concept_cards: dict[str, dict[str, Any]] | None = None,
        relevance_threshold: float = 0.36,
        max_depth: int = 3,
        seed: int = 42,
    ) -> None:
        self.bridge = bridge
        # Separate Tutor LLM bridge lets forked Monty brains learn from DIFFERENT LLMs
        # (e.g. gemini-helium vs gemini-3-flash-preview vs local Ollama) while sharing
        # the EXACT same embedding bridge (self.bridge) so SDR coordinates stay aligned!
        self.tutor_bridge = tutor_bridge or bridge
        self.kg_brain = kg_brain or ConnectedMontyBrain(
            bridge,
            num_lms=3,
            subspace_dim=min(192, bridge.config.embedding_dim),
            seed=seed,
        )
        self.main_agent = main_agent
        self.concept_cards = concept_cards if concept_cards is not None else {}
        self.relevance_threshold = relevance_threshold
        self.max_depth = max_depth

        self._queue: list[CuriosityTask] = []
        self._asked_keys: set[tuple[str, str, str]] = set()
        self._tentative_edges: dict[tuple[str, str], dict[str, Any]] = {}
        self._topic_vec: np.ndarray | None = None
        self._explored_concepts: list[str] = []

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

    def _commit_concept_to_main_ltm(
        self,
        cid: str,
        *,
        role: str,
        text: str,
        family: str,
    ) -> bool:
        """Store newly discovered knowledge into both ConnectedMontyBrain and main Playground LTM."""
        is_new = cid not in self.concept_cards
        self.kg_brain.concept_descs.setdefault(cid, text)
        self.kg_brain.agent.start_episode(mode="train", target_name=cid)
        self.kg_brain.agent.step_text(role, f"{cid.replace('_', ' ')}: {text}")
        self.kg_brain.agent.end_episode()

        if self.main_agent is not None:
            self.main_agent.start_episode(mode="train", target_name=cid)
            self.main_agent.step_text(role, f"{cid.replace('_', ' ')}: {text}")
            self.main_agent.end_episode()

        card = self.concept_cards.setdefault(
            cid, {"family": family, "is_novel": False, "facts": {}}
        )
        card.setdefault("facts", {})[role] = text
        if cid not in self._explored_concepts:
            self._explored_concepts.append(cid)
        return is_new

    def _extract_structured_answer(
        self,
        answer_text: str,
        *,
        focus_concept: str,
    ) -> tuple[str, list[dict[str, Any]], list[str]]:
        """Extract clean definition, candidate causal edges, and new frontier terms."""
        if self.bridge.config.backend == "mock" or self.tutor_bridge.config.is_offline:
            # Parse mock answer deterministically for causal verbs + snake_case frontier terms
            ids = list(dict.fromkeys(re.findall(r"\b[a-z][a-z0-9]*_[a-z0-9_]+\b", answer_text.lower())))
            edges: list[dict[str, Any]] = []
            neg_words = ("lowers", "reduces", "slows", "cuts", "decreases", "drops", "blocks")
            pos_words = ("increases", "raises", "strengthens", "accelerates", "heats", "boosts")
            for sent in re.split(r"[.;]", answer_text):
                s_low = sent.lower()
                s_ids = list(dict.fromkeys(re.findall(r"\b[a-z][a-z0-9]*_[a-z0-9_]+\b", s_low)))
                if len(s_ids) >= 2:
                    src = s_ids[0]
                    for tgt in s_ids[1:]:
                        pol = -1 if any(w in s_low for w in neg_words) else 1
                        rel = next((w for w in neg_words if w in s_low), None) or next(
                            (w for w in pos_words if w in s_low), "affects"
                        )
                        edges.append(
                            {
                                "source": src,
                                "source_desc": sent.strip(),
                                "relation": rel,
                                "target": tgt,
                                "target_desc": sent.strip(),
                                "polarity": pol,
                                "evidence": sent.strip(),
                            }
                        )
            frontier = [x for x in ids if x != focus_concept]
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
        frontier: list[str] = []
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
        if task.drive == "schema_slot_fill" and task.hypothesis:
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
            spread = self.kg_brain.predict_downstream(start, max_hops=4)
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
        concepts_before = len(self.concept_cards)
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

        # --- LEVEL-2 SCHEMA TRANSFER CHECK (0 LLM chat calls!) ---
        # Before exploring blindly from scratch, check if Monty already induced a
        # higher-level Level-2 causal schema from related prior topics!
        hyp = self.kg_brain.propose_schema_hypothesis(anchor_text)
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
        else:
            self._enqueue(
                CuriosityTask(priority=10.0, drive="frontier_gap", concept_id=seed_id, depth=0)
            )

        for turn_idx in range(1, budget + 1):
            # In schema-transfer mode, stop early once the filled hypothesis edges are verified!
            if schema_transfer_used and not self._queue and turn_idx > 1:
                stop_reason = "schema_transfer_converged"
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
                self.kg_brain.agent.prediction_error(task.concept_id, "define", answer)
                if task.concept_id in self.kg_brain.known_concepts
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
                    existing = self.kg_brain.edges.get((src, tgt))
                    if existing is not None and existing.polarity != pol:
                        contradictions_caught += 1
                        turn_contra += 1
                        action_taken = f"Quarantined conflict against existing LTM edge {src} -> {tgt}"
                    else:
                        ep_scope = f"explore:{seed_id}"
                        self.kg_brain.edges[(src, tgt)] = CausalEdge(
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

            elif task.drive == "context_probe":
                self._commit_concept_to_main_ltm(
                    task.concept_id, role="context", text=answer, family=family_tag
                )
                context_stored = True
                action_taken = f"Stored context & boundary scope for '{task.concept_id}'"

            elif task.drive == "sibling_disambiguate":
                self._commit_concept_to_main_ltm(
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
                is_new = self._commit_concept_to_main_ltm(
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
                    src = self.kg_brain._canonicalize_entity(raw_src, s_desc)
                    tgt = self.kg_brain._canonicalize_entity(raw_tgt, t_desc)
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
                    existing = self.kg_brain.edges.get((src, tgt))
                    if existing is not None:
                        if existing.polarity != pol:
                            contradictions_caught += 1
                            turn_contra += 1
                        else:
                            # Reinforce shared hub edge & tag with current episode so REM
                            # schema mining preserves unbroken paths across shared hubs!
                            existing.support_count += 1
                            ep_scope = f"explore:{seed_id}"
                            eps = getattr(existing, "episodes", None)
                            if eps is None:
                                existing.episodes = [ep_scope]
                            elif ep_scope not in eps:
                                eps.append(ep_scope)
                            smodels = getattr(existing, "source_models", None)
                            if smodels is None:
                                existing.source_models = [tutor_model_name]
                            elif tutor_model_name not in smodels:
                                smodels.append(tutor_model_name)
                            self.kg_brain.edges[(src, tgt)] = existing
                        continue

                    # Commit basic node descriptions & IS-A functional types!
                    for nid, ndesc, ntype in ((src, s_desc, s_type), (tgt, t_desc, t_type)):
                        self.kg_brain.register_concept_type(nid, ntype)
                        if self._commit_concept_to_main_ltm(
                            nid, role="identity", text=ndesc, family=family_tag
                        ):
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
            if turn_idx % 6 == 0 and len(self.kg_brain.known_concepts) >= 4:
                self.kg_brain.run_nrem_sleep()
                nrem_naps += 1

        # Final consolidation nap + 0-LLM REM Schema Mining!
        if len(self.kg_brain.known_concepts) >= 4:
            self.kg_brain.run_nrem_sleep()
            nrem_naps += 1
        schemas_after = self.kg_brain.run_rem_schema_mining()

        if save_path is not None:
            self.kg_brain.save(save_path)

        chains = self._discover_new_multihop_chains()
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
            concepts_after=len(self.concept_cards),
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
        )

"""Unified Conversational Monty ("Executive Prefrontal Loop" + Working Memory).

Connects all of Monty's cognitive organs behind a single natural conversation:
  1. **Concept LTM & Socratic Disambiguation** (``RelationalMontyAgent`` — 500+ concepts)
  2. **Autonomous Raw-Text Reading & Signed Multi-Hop Reasoning** (``ConnectedMontyBrain``)
  3. **Tactile Physics/Math Verification & Contradiction Catching** (tactile surface normals)
  4. **Goal-Directed Symbolic Equation Solving** (``MotorMathAgent`` + SymPy, 0 LLM)
  5. **Discourse Working Memory (STM)** — resolves cross-turn references (``it``, ``that``,
     ``the opposite``, ``the other one``) before routing (``DiscourseWorkingMemory``).
  6. **Honest Out-of-Memory Gate** — refuses to let Broca hallucinate from LLM
     pretraining when Monty's LTM does not actually know an answer!
  7. **Abstract Causal Understanding** (0 LLM) — root-cause diagnosis, competing causes,
     structural analogy, and claim verification (``cognitive_router``).
"""

from __future__ import annotations

import json
import re
from collections import deque
from collections.abc import Container, MutableMapping
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, cast

from monty_lang.envs.curriculum_500 import _slugify
from monty_lang.envs.sympy_verifier import (
    MECHANICAL_MATH_LAWS,
    PERTURBATION_DOWN_ROLE,
    PERTURBATION_UP_ROLE,
)
from monty_lang.learning.cognitive_roles import (
    UNIVERSAL_ROLES,
    UNIVERSAL_SOCRATIC_QUESTIONS,
    lead_fact_from_card,
)
from monty_lang.learning.cognitive_router import (
    direction_from_phrase,
    execute_cognitive_route,
    route_cognitive_intent,
    route_mentions_known_concept,
)
from monty_lang.learning.discourse_memory import (
    DiscourseWorkingMemory,
    ResolutionResult,
)
from monty_lang.learning.knowledge_graph_lm import (
    ConnectedMontyBrain,
    verbalize_proof_with_broca,
)
from monty_lang.learning.relational_lm import RelationalMontyAgent
from monty_lang.learning.scalable_brain import ScalableMontyAgent
from monty_lang.learning.sparse_sdr_lm import SparseSDRMontyAgent
from monty_lang.llm_bridge.client import LLMBridge

CognitiveOrgan = Literal[
    "ltm_lookup",
    "socratic_clarify",
    "one_shot_teach",
    "contradiction_blocked",
    "multihop_reason",
    "tactile_check",
    "sympy_solver",
    "auto_curiosity_learn",
    "honest_unknown",
    "sleep_consolidate",
    "root_cause_diagnosis",
    "competing_causes",
    "structural_analogy",
    "claim_verification",
]

# Intents that always win over the causal reasoning skills and use the user's verbatim words.
_PRIORITY_INTENTS = frozenset({"sleep", "solve_math", "teach"})

# Organs whose answers introduce discourse entities. The 4 reasoning skills update the working
# memory themselves; sleep, algebra, and unknowns leave the current topic untouched.
_DISCOURSE_ORGANS = frozenset(
    {
        "ltm_lookup",
        "socratic_clarify",
        "one_shot_teach",
        "contradiction_blocked",
        "multihop_reason",
        "tactile_check",
        "auto_curiosity_learn",
    }
)


@dataclass
class ChatTurnResult:
    """One complete conversational turn with Monty's reply AND transparent Glass-Box trace."""

    turn: int
    user_text: str
    reply: str
    organ: CognitiveOrgan
    raw_mode: bool
    llm_chat_calls_this_turn: int
    active_concept: str | None
    confidence_note: str
    brain_trace: dict[str, Any] = field(default_factory=dict)
    # Texts this turn had to embed (0 = exact match or cached) and mean wall time for each.
    embedded_texts: int = 0
    embed_ms_per_text: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _find_exact_concept_in_text(text: str, known_set: Container[str]) -> str | None:
    """O(words) exact concept lookup ONLY for explicit name queries ('What is X?', 'Define X', or 1-3 word inputs).

    Prevents descriptive clues ('A rotating disc wheel...') or trivia ('Who won the 1998 World Cup?')
    from falsely triggering on incidental words like 'won' (currency) or 'wheel'.
    """
    low = text.strip().lower()
    # 1) Explicit snake_case concept ID mention (always intentional, e.g. 'vortel_ring', 'calyx_gate')
    for m in re.findall(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b", low):
        if m in known_set:
            return m

    # 2) Explicit lookup phrasing: "what is a <X>?", "define <X>", "tell me about <X>", "what about <X>"
    m_ask = re.match(
        r"^(?:and\s+)?(?:what\s+(?:is|are)(?:\s+the\s+parts\s+of)?|(?:what|how)\s+about|tell\s+me\s+about|explain|define|describe)\s+(?:an?\s+|the\s+)?([a-z0-9 \-]{2,40})[?.!]*$",
        low,
    )
    if m_ask:
        cand = _slugify(m_ask.group(1))
        if cand in known_set:
            return cand
        # Handle simple plural ("bicycles" -> "bicycle")
        if cand.endswith("s") and cand[:-1] in known_set:
            return cand[:-1]

    # 3) Short bare 1-3 word concept name ("bicycle", "steam turbine")
    tokens = re.findall(r"[a-z][a-z0-9]*", low)
    if 1 <= len(tokens) <= 3:
        cand = "_".join(tokens)
        if cand in known_set:
            return cand
    return None


class _AnyOf:
    """Membership in any of several containers, without copying them into one set."""

    def __init__(self, *parts: Container[str]) -> None:
        self._parts = parts

    def __contains__(self, item: object) -> bool:
        return any(item in part for part in self._parts)


def _is_explicit_topic_question(text: str) -> bool:
    """True when the user asks directly about a named topic ('How does X work?', 'What is X?', etc.)."""
    return bool(
        re.match(
            r"^(?:can you\s+|could you\s+|please\s+)?"
            r"(?:what is|what are|how does|how do|explain|describe|tell me about|define|who is|who was|who won)\b",
            text.strip().lower(),
        )
    )


def _extract_topic_from_question(text: str) -> str:
    """Extract a clean exploration topic from a natural question like 'How does a Stirling engine work?'."""
    t = text.strip().rstrip("?!. ")
    t = re.sub(
        r"^(?:can you\s+|please\s+)?(?:explain|describe|define|tell me about|what is|what are|how does|how do)\s+(?:an?\s+|the\s+)?",
        "",
        t,
        flags=re.IGNORECASE,
    )
    t = re.sub(r"\s+(?:work|works|function|functions|operate|operates)$", "", t, flags=re.IGNORECASE)
    return t.strip() or text.strip()


def _extract_json_obj(raw: str) -> dict[str, Any]:
    text = raw.strip()
    if "```" in text:
        for block in text.split("```"):
            b = block.strip()
            if b.startswith("json"):
                b = b[4:].strip()
            if b.startswith("{"):
                text = b
                break
    s = text.find("{")
    e = text.rfind("}")
    if s == -1 or e == -1 or e <= s:
        return {}
    try:
        parsed = json.loads(text[s : e + 1])
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}


def _detect_equation_request(text: str) -> tuple[str, str] | None:
    """Detect algebraic/physics equations or derivatives cleanly without needing an LLM."""
    t = text.strip()
    # Explicit derivative syntax: d/dx(...)
    m_d = re.search(r"(d/d[a-zA-Z]\w*\s*\([^)]+\))", t)
    if m_d:
        return m_d.group(1), ""

    # Equation with '=' (e.g., "Solve E = m*v^2/2 for v", "can you rearrange 4*(y-3)+8 = 20 for y?")
    if "=" in t:
        # Try extracting target variable ("for v", "isolate x")
        m_for = re.search(r"\b(?:for|isolate)\s+([a-zA-Z][a-zA-Z0-9_]*)\b", t, flags=re.IGNORECASE)
        target = m_for.group(1) if m_for else ""
        # Extract the equation chunk containing '='
        cleaned = re.sub(
            r"^(?:please\s+|can you\s+|could you\s+)?(?:solve|rearrange|compute|isolate|calculate)\s+",
            "",
            t,
            flags=re.IGNORECASE,
        )
        cleaned = re.sub(
            r"\s*\b(?:for|isolate)\s+[a-zA-Z][a-zA-Z0-9_]*\b.*$",
            "",
            cleaned,
            flags=re.IGNORECASE,
        )
        cleaned = cleaned.strip(" ?.!\"'`")
        if "=" in cleaned and len(cleaned) <= 80:
            lhs, rhs = cleaned.split("=", 1)
            # Guard against English sentences that happen to use '='
            if re.search(r"[0-9*+/\^()]|\b[a-zA-Z]{1,6}\b", lhs) and re.search(
                r"[0-9*+/\^()]|\b[a-zA-Z]{1,6}\b", rhs
            ):
                return cleaned, target
    return None


def _heuristic_route(
    user_text: str,
    *,
    active_concept: str | None,
    known_laws: set[str],
    kg_nodes: set[str],
) -> dict[str, Any]:
    """Fast zero-LLM deterministic intent & entity router (used in Raw Mode & mock)."""
    low = user_text.strip().lower()

    # 1. Explicit sleep request
    if re.search(r"\b(go to sleep|run sleep|consolidate memory|nrem)\b", low):
        return {"intent": "sleep"}

    # 2. Math / physics equation solver
    eq_hit = _detect_equation_request(user_text)
    if eq_hit is not None:
        return {"intent": "solve_math", "equation": eq_hit[0], "target": eq_hit[1]}

    # 3. Teaching / remembering new facts or causal rules
    if re.match(
        r"^(?:remember|learn|teach|note|fyi|fact|add)\b",
        low,
    ) or re.search(r"\b(?:remember that|teach you|note that|here is a new|read this)\b", low):
        # Check if teaching a named concept ("Remember that ember_valve is a ...")
        m_def = re.search(
            r"(?:remember that|teach(?:\s+me|\s+monty)?(?:\s+that)?|learn(?:\s+that)?|note that)\s+(?:an?\s+|the\s+)?([a-zA-Z][a-zA-Z0-9_-]{2,32})\s+(?:is|are|:)\s+(.+)",
            user_text,
            flags=re.IGNORECASE,
        )
        # Also detect causal verbs -> route to Autonomous Reader / Connected Graph!
        has_causal_verb = bool(
            re.search(
                r"\b(increases|reduces|lowers|raises|causes|triggers|suppresses|dims|slows|accelerates|cuts|heats|widens|tightens|degrades|blocks|chokes)\b",
                low,
            )
        )
        return {
            "intent": "teach",
            "concept_name": _slugify(m_def.group(1)) if m_def else "",
            "fact_text": m_def.group(2).strip() if m_def else user_text.strip(),
            "has_causal": has_causal_verb,
        }

    # 4. Physics/claim verification or gaslighting check
    law_keywords: dict[str, tuple[str, ...]] = {
        "lever_torque_balance": ("lever", "wrench", "crowbar", "fulcrum", "handle"),
        "gear_ratio_kinematics": ("gear", "pinion", "teeth", "sprocket"),
        "hooke_spring_energy": ("spring", "coil", "stretch", "compress", "elastic"),
        "ohm_power_law": ("resistor", "resistance", "ohm", "voltage", "battery", "wattage"),
        "power_rule_derivative": ("derivative", "differentiating", "exponent"),
        "bernoulli_venturi": ("venturi", "pipe", "constriction", "diffuser", "throat", "carburetor"),
    }
    matched_law = None
    for lid, kws in law_keywords.items():
        if lid in known_laws and any(kw in low for kw in kws):
            matched_law = lid
            break

    is_claim_check = (
        re.search(
            r"\b(wouldn'?t|doesn'?t|true that|is it true|confirm|verify|if i double|if i triple|tripling|doubling|halving|shortening|cutting|stretching|squeezing)\b",
            low,
        )
        is not None
    )
    if matched_law and is_claim_check:
        down_words = ("half", "halv", "shorten", "one-third", "cut", "slow", "wider", "diffuser", "drop", "reduc", "releas")
        slot = PERTURBATION_DOWN_ROLE if any(w in low for w in down_words) else PERTURBATION_UP_ROLE
        # Strip conversational question wrappers ("Wait, wouldn't ...", "Is it true that ...")
        # so the tactile surface normal tests the exact underlying physical claim!
        core_claim = re.sub(
            r"^(?:wait\s*,?\s*)?(?:wouldn'?t|would\s+not|doesn'?t|does\s+not|is\s+it\s+true\s+that|isn'?t\s+it\s+true\s+that|confirm\s+that|verify\s+that)\s+",
            "",
            user_text.strip(),
            flags=re.IGNORECASE,
        ).strip(" ?")
        return {
            "intent": "check_claim",
            "concept_id": matched_law,
            "role": slot,
            "claim": core_claim or user_text.strip(),
        }

    # 5. Multi-hop "What happens to Y if X..." / "Why..." causal query
    m_what_if = re.search(
        r"what happens to\s+(.+?)\s+(?:if|when)\s+(.+?)[?.!]*$",
        user_text,
        flags=re.IGNORECASE,
    )
    if m_what_if:
        return {
            "intent": "multihop",
            "target_clue": m_what_if.group(1).strip(),
            "start_clue": m_what_if.group(2).strip(),
        }
    m_if_what = re.search(
        r"(?:if|when)\s+(.+?),\s*what happens(?:\s+to\s+(.+?))?[?.!]*$",
        user_text,
        flags=re.IGNORECASE,
    )
    if m_if_what:
        return {
            "intent": "multihop",
            "start_clue": m_if_what.group(1).strip(),
            "target_clue": (m_if_what.group(2) or "").strip(),
        }

    # Mentioning any known KG causal node with "downstream" / "effect" / "happens"
    # (in order of mention, so the start/target choice is deterministic).
    low_spaced = low.replace("_", " ")
    mentioned_kg = sorted(
        (n for n in kg_nodes if n.replace("_", " ") in low_spaced),
        key=lambda n: (low_spaced.index(n.replace("_", " ")), -len(n), n),
    )
    if mentioned_kg and any(w in low for w in ("happens", "effect", "downstream", "leads to", "causes", "impact")):
        return {
            "intent": "multihop",
            "start_clue": mentioned_kg[0],
            "target_clue": mentioned_kg[1] if len(mentioned_kg) > 1 else "",
        }

    # 6. Default: LTM Lookup / Identification / Socratic follow-up
    query = user_text.strip()
    if active_concept and re.search(r"\b(it|its|that|this one)\b", low):
        query = f"{active_concept.replace('_', ' ')}: {query}"
    return {"intent": "lookup", "query": query}


def _reasoning_confidence_note(organ: CognitiveOrgan, trace: dict[str, Any]) -> str:
    """One-line Glass-Box label for a causal reasoning skill's result."""
    if organ == "root_cause_diagnosis":
        return f"Backward diagnosis ({len(trace['root_levers'])} root lever(s), 0 LLM)"
    if organ == "structural_analogy":
        return f"Topology alignment -> {trace.get('answer') or 'no match'} (0 LLM)"
    return f"{trace['verdict']} (0 LLM)"


class UnifiedMontyChat:
    """Single natural conversational interface orchestrating all of Monty's cognitive organs."""

    def __init__(
        self,
        *,
        bridge: LLMBridge,
        agent: RelationalMontyAgent | SparseSDRMontyAgent,
        concept_cards: MutableMapping[str, dict[str, Any]],
        kg_brain: ConnectedMontyBrain,
        solve_fn: Any,
        poke_fn: Any,
        sleep_fn: Any,
        explore_fn: Any = None,
    ) -> None:
        self.bridge = bridge
        self.agent = agent
        self.concept_cards = concept_cards
        self.kg_brain = kg_brain
        self.solve_fn = solve_fn
        self.poke_fn = poke_fn
        self.sleep_fn = sleep_fn
        self.explore_fn = explore_fn

        # Conversational Working Memory (STM)
        self.working_memory = DiscourseWorkingMemory()
        self._resolution = ResolutionResult(original_text="", resolved_text="")
        self.turn_count: int = 0
        self.active_concept: str | None = None
        self.recent_concepts: deque[str] = deque(maxlen=6)
        self.history: list[ChatTurnResult] = []
        self.facts_taught_since_sleep: int = 0
        self._socratic_active: bool = False
        self._socratic_visited_roles: set[str] = set()

    def reset_conversation(self) -> None:
        self.working_memory.reset()
        self._resolution = ResolutionResult(original_text="", resolved_text="")
        self.turn_count = 0
        self.active_concept = None
        self.recent_concepts.clear()
        self.history.clear()
        self._socratic_active = False
        self._socratic_visited_roles.clear()

    def _remember_active(self, cid: str | None) -> None:
        if not cid:
            return
        self.active_concept = cid
        if cid in self.recent_concepts:
            self.recent_concepts.remove(cid)
        self.recent_concepts.appendleft(cid)

    # ------------------------------------------------------------------
    # Discourse Working Memory + 0-LLM Causal Reasoning Skills
    # ------------------------------------------------------------------
    def _ltm(self) -> Container[str]:
        """Known LTM concepts, for membership tests only."""
        known = self.agent.known_concepts
        return set(known) if isinstance(known, list) else known

    def _discourse_concepts(self, text: str) -> set[str]:
        """Concepts that count as discourse entities when mentioned in ``text``.

        Every KG node and multi-word LTM concept qualifies. A WordNet-scale LTM also stores
        everyday single words ("change", "speed"), so those only count when asked for by name.
        """
        ltm = self._ltm()
        # A store-backed LTM is the same store as its graph, so the graph's lookup covers both.
        in_ltm = ltm if isinstance(ltm, set) else ()
        known = {c for c in in_ltm if "_" in c} | set(self.kg_brain.candidate_nodes(text))
        named = _find_exact_concept_in_text(text, ltm)
        if named is not None:
            known.add(named)
        return known

    def _resolve_discourse(self, text: str, *, verbatim: bool) -> ResolutionResult:
        """Resolve references against earlier turns, then record this turn's entities."""
        known = self._discourse_concepts(text)
        if verbatim:
            self.working_memory.observe_user_turn(
                text, known_concepts=known, kg_brain=self.kg_brain
            )
            return ResolutionResult(original_text=text, resolved_text=text)
        return self.working_memory.prepare_turn(
            text, known_concepts=known, kg_brain=self.kg_brain
        )

    def _text_for_legacy_routes(self, text: str) -> str:
        """Choose between the user's words and the reference-resolved text for the older organs.

        Resolved text is used when it turns the message into a graph question, a law check, or
        a question about one named concept. Anything else (such as a clue answering a Socratic
        question) keeps the original words and the ``active_concept`` handling.
        """
        if not self._resolution.had_resolutions:
            return text
        resolved = re.sub(
            r"^(?:and\s+)?what\s+if\s+", "What happens if ", self._resolution.resolved_text, flags=re.IGNORECASE
        )
        if self._heuristic_intent(resolved) in {"multihop", "check_claim"}:
            return resolved
        is_question = text.endswith("?") or _is_explicit_topic_question(text)
        known = _AnyOf(self._ltm(), self.kg_brain.concept_descs)
        if is_question and _find_exact_concept_in_text(resolved, known) is not None:
            return resolved
        return text

    def _known_laws(self) -> set[str]:
        ltm = self._ltm()
        return {law for law in MECHANICAL_MATH_LAWS if law in ltm}

    def _heuristic_intent(self, text: str) -> str:
        route = _heuristic_route(
            text,
            active_concept=self.active_concept,
            known_laws=self._known_laws(),
            kg_nodes=set(self.kg_brain.candidate_concepts(text)),
        )
        return str(route["intent"])

    def _try_reasoning_skill(self, user_text: str, *, raw_mode: bool) -> ChatTurnResult | None:
        """Answer with one of the 4 causal reasoning skills, or return None if none applies."""
        route = route_cognitive_intent(
            self._resolution.resolved_text,
            kg_brain=self.kg_brain,
            working_memory=self.working_memory,
            known_laws=self._known_laws(),
        )
        if route is None or not route_mentions_known_concept(route, self.kg_brain):
            return None

        self._socratic_active = False
        raw_reply, organ_name, kg_trace = execute_cognitive_route(
            route, self.kg_brain, self.working_memory
        )
        organ = cast("CognitiveOrgan", organ_name)
        if organ == "honest_unknown":
            note = "Honest Out-of-Memory Gate (No Hallucination)"
        else:
            self._remember_active(self.working_memory.active_concept)
            note = _reasoning_confidence_note(organ, kg_trace)
        trace = {**kg_trace, "route": route}
        reply, b_calls = self._verbalize_with_broca(
            user_text, {**trace, "organ": organ, "finding": raw_reply}, raw_reply, raw_mode=raw_mode
        )
        return self._record_turn(user_text, reply, organ, raw_mode, b_calls, note, trace)

    def _kg_concept_facts(self, cid: str) -> dict[str, str]:
        """Describe a causal-graph node that has no concept card in the main LTM."""
        facts = {"define": self.kg_brain.concept_descs[cid]}
        effects = [f"{e.target} ({e.polarity:+d})" for e in self.kg_brain.edges_from(cid)]
        causes = [f"{e.source} ({e.polarity:+d})" for e in self.kg_brain.edges_to(cid)]
        if causes:
            facts["driven by"] = ", ".join(causes)
        if effects:
            facts["drives"] = ", ".join(effects)
        return facts

    def _route_with_wernicke(self, user_text: str, *, raw_mode: bool) -> tuple[dict[str, Any], int]:
        """Route user message via zero-LLM heuristics first, optionally refined by stateless Wernicke."""
        known_laws = self._known_laws()
        kg_nodes = set(self.kg_brain.candidate_concepts(user_text))

        heur = _heuristic_route(
            user_text,
            active_concept=self.active_concept,
            known_laws=known_laws,
            kg_nodes=kg_nodes,
        )
        # Trust deterministic exact matches so we don't waste an extra 6s LLM round-trip!
        # Only invoke the stateless LLM Wernicke router on ambiguous free-form lookup turns
        # where no exact concept name or clear rule matched.
        has_exact_concept = (
            _find_exact_concept_in_text(user_text, _AnyOf(self._ltm(), kg_nodes))
            is not None
        )
        if (
            raw_mode
            or self.bridge.config.is_offline
            or heur["intent"] in {"solve_math", "sleep", "multihop", "teach", "check_claim"}
            or has_exact_concept
        ):
            return heur, 0

        # In Broca/Natural mode on Vertex, let stateless Wernicke classify subtle free-form phrasing
        # (resolving pronouns against recent_concepts cleanly without answering the question itself!)
        recent_str = ", ".join(self.recent_concepts) if self.recent_concepts else "none"
        prompt = (
            f"Active conversation concepts (most recent first): [{recent_str}]\n"
            f"User message: {user_text}\n\n"
            "Classify the user's intent strictly into ONE JSON object (do NOT answer the question!):\n"
            '  "intent": one of "teach" | "multihop" | "check_claim" | "solve_math" | "lookup" | "sleep",\n'
            '  "concept_name": snake_case name if teaching or explicitly naming a concept else "",\n'
            '  "start_clue": upstream cause phrase (only for "multihop"),\n'
            '  "target_clue": downstream target phrase (only for "multihop", empty if asking all effects),\n'
            '  "equation": equation string (only for "solve_math"),\n'
            '  "target": variable to solve for (only for "solve_math"),\n'
            '  "resolved_query": user message with pronouns like "it"/"that" replaced by the active concept if needed.\n'
            "Output strict JSON ONLY."
        )
        raw = self.bridge.generate_text(
            prompt=prompt,
            system_instruction="You are Wernicke, a stateless intent router. Never answer questions; output JSON only.",
            temperature=0.0,
        )
        parsed = _extract_json_obj(raw)
        if not parsed or parsed.get("intent") not in {
            "teach",
            "multihop",
            "check_claim",
            "solve_math",
            "lookup",
            "sleep",
        }:
            return heur, 1
        # Merge helpful heuristic fields (like matched law concept_id & slot)
        merged = {**heur, **{k: v for k, v in parsed.items() if v not in ("", None)}}
        return merged, 1

    def _verbalize_with_broca(
        self,
        user_text: str,
        thought_packet: dict[str, Any],
        raw_reply: str,
        *,
        raw_mode: bool,
    ) -> tuple[str, int]:
        """Strictly grounded Broca verbalization: speaks ONLY from Monty's thought packet."""
        if raw_mode or self.bridge.config.is_offline:
            return raw_reply, 0
        reply = self.bridge.generate_text(
            prompt=(
                f"User said: {user_text}\n\n"
                f"MONTY'S VERIFIED THOUGHT PACKET (SPEAK STRICTLY FROM THIS — NEVER ADD OUTSIDE FACTS):\n"
                f"{json.dumps(thought_packet, indent=2)}\n\n"
                "Respond naturally, warmly, and concisely in 1-3 sentences using ONLY the information "
                "in Monty's thought packet. If status is 'honest_unknown', clearly say you do not "
                "have that in your Long-Term Memory yet and invite the user to teach you."
            ),
            system_instruction=(
                "You are Broca, Monty's stateless voice. You have NO memory or world knowledge of "
                "your own — you ONLY translate Monty's verified thought packet into natural English."
            ),
            temperature=0.2,
        ).strip()
        return (reply or raw_reply), 1

    def handle_message(
        self,
        user_text: str,
        *,
        raw_mode: bool = False,
        auto_learn_unknowns: bool = False,
        auto_learn_turns: int = 10,
    ) -> ChatTurnResult:
        """Process one natural conversational message through Monty's unified cognitive loop."""
        clean = user_text.strip()
        if not clean:
            raise ValueError("Message cannot be empty.")

        self.turn_count += 1
        stats = self.bridge.stats
        self._embed_mark = (stats.embedded_texts, stats.total_embed_seconds)
        has_priority = self._heuristic_intent(clean) in _PRIORITY_INTENTS
        self._resolution = self._resolve_discourse(clean, verbatim=has_priority)
        if not has_priority:
            reasoned = self._try_reasoning_skill(clean, raw_mode=raw_mode)
            if reasoned is not None:
                return reasoned

        llm_calls = 0
        routed_text = self._text_for_legacy_routes(clean)
        route, r_calls = self._route_with_wernicke(routed_text, raw_mode=raw_mode)
        llm_calls += r_calls
        intent = str(route.get("intent", "lookup"))

        # Reset Socratic STM whenever the user switches to a different cognitive route
        # or starts a brand-new standalone question ("Who/What/Where/When/Why ...?")
        if intent != "lookup" or re.match(r"^(?:who|what|where|when|why|how)\b", clean.lower()):
            self._socratic_active = False

        # --- ROUTE 1: Sleep Consolidation (NREM + REM Level-2 Schema Mining) ---
        if intent == "sleep":
            res = self.sleep_fn()
            self.kg_brain.imprint_missing_concepts()
            schemas_mined = self.kg_brain.run_rem_schema_mining()
            self.facts_taught_since_sleep = 0
            raw_reply = (
                f"Completed offline NREM + REM sleep in {res['elapsed_ms']} ms (0 LLM calls): "
                f"centered {res['roles_centered']} roles, built {res['sibling_planes_built']} "
                f"inter-sibling separating planes, and mined {len(schemas_mined)} Level-2 causal schema(s)."
            )
            reply, b_calls = self._verbalize_with_broca(
                clean,
                {"organ": "sleep_consolidate", "stats": res, "schemas_mined": schemas_mined[:5]},
                raw_reply,
                raw_mode=raw_mode,
            )
            return self._record_turn(
                clean, reply, "sleep_consolidate", raw_mode, llm_calls + b_calls,
                f"Offline NREM+REM complete ({len(schemas_mined)} Level-2 schemas)",
                {
                    "roles_centered": res["roles_centered"],
                    "planes": res["sibling_planes_built"],
                    "schemas_mined": schemas_mined,
                },
            )

        # --- ROUTE 2: Zero-LLM SymPy Motor Solver ---
        if intent == "solve_math":
            eq = str(route.get("equation", clean))
            tgt = str(route.get("target", ""))
            try:
                sol = self.solve_fn(equation=eq, target=tgt)
                steps_txt = " -> ".join(s["action_chosen"] for s in sol["steps"])
                raw_reply = (
                    f"Solved via SymPy Motor Actions (0 LLM thinking): {sol['final_equation']} "
                    f"in {sol['steps_taken']} steps ({steps_txt}, walls={sol['walls_hit']})."
                )
                reply, b_calls = self._verbalize_with_broca(
                    clean,
                    {
                        "organ": "sympy_solver",
                        "solved": sol["solved"],
                        "final_equation": sol["final_equation"],
                        "motor_sequence": steps_txt,
                        "steps_taken": sol["steps_taken"],
                    },
                    raw_reply,
                    raw_mode=raw_mode,
                )
                return self._record_turn(
                    clean, reply, "sympy_solver", raw_mode, llm_calls + b_calls,
                    f"{'Exact SymPy Goal' if sol['solved'] else 'Incomplete'} ({sol['steps_taken']} steps)",
                    {"final_equation": sol["final_equation"], "steps": [s["action_chosen"] for s in sol["steps"]]},
                )
            except ValueError as exc:
                # Fall through to normal lookup if not actually a parseable equation
                intent = "lookup"
                route["resolved_query"] = clean
                route["parse_note"] = str(exc)

        # --- ROUTE 3: Autonomous Teaching / Raw-Text Reading + Contradiction Quarantine ---
        if intent == "teach":
            kg_out = self.kg_brain.read_paragraph(clean, doc_id=f"chat_turn_{self.turn_count}")
            if kg_out.contradictions_quarantined:
                q = kg_out.contradictions_quarantined[0]
                self._remember_active(q["source"])
                raw_reply = (
                    f"Hold on — that contradicts my verified memory! I already know "
                    f"{q['source']} {q['existing_relation']} ({q['existing_polarity']:+d}) {q['target']}, "
                    f"whereas your message claims {q['incoming_relation']} ({q['incoming_polarity']:+d}). "
                    "I quarantined this claim instead of overwriting my LTM."
                )
                reply, b_calls = self._verbalize_with_broca(
                    clean,
                    {"organ": "contradiction_blocked", "contradiction": q},
                    raw_reply,
                    raw_mode=raw_mode,
                )
                return self._record_turn(
                    clean, reply, "contradiction_blocked", raw_mode, llm_calls + b_calls,
                    "Contradiction Quarantined", {"quarantined": q},
                )

            # Commit concept card into main RelationalMontyAgent LTM as well!
            cname = str(route.get("concept_name") or "").strip()
            fact_text = str(route.get("fact_text") or clean).strip()
            if not cname and kg_out.edges_committed:
                cname = kg_out.edges_committed[0]["source"]
            if cname:
                cid = _slugify(cname)
                self.agent.start_episode(mode="train", target_name=cid)
                self.agent.step_text("define", fact_text)
                self.agent.end_episode()
                card = self.concept_cards.setdefault(
                    cid, {"family": "chat_learned", "is_novel": True, "facts": {}}
                )
                card.setdefault("facts", {})["define"] = fact_text
                self._remember_active(cid)
            elif kg_out.edges_committed:
                self._remember_active(kg_out.edges_committed[0]["source"])

            self.facts_taught_since_sleep += 1
            edges_str = ", ".join(
                f"{e['source']} --[{e['relation']}, {e['polarity']:+d}]--> {e['target']}"
                for e in kg_out.edges_committed
            )
            raw_reply = (
                "Got it — committed to Monty's Long-Term Memory in 1 shot"
                + (f" under '{self.active_concept}'" if self.active_concept else "")
                + (f" with causal link(s): {edges_str}." if edges_str else ".")
            )
            packet = {
                "organ": "one_shot_teach",
                "concept_id": self.active_concept,
                "stored_fact": fact_text,
                "causal_edges_committed": kg_out.edges_committed,
            }
            reply, b_calls = self._verbalize_with_broca(
                clean, packet, raw_reply, raw_mode=raw_mode
            )
            return self._record_turn(
                clean, reply, "one_shot_teach", raw_mode, llm_calls + b_calls,
                f"1-Shot Learned ({len(kg_out.edges_committed)} edges)",
                packet,
            )

        # --- ROUTE 4: Multi-Hop Causal Reasoning Inside Monty's Signed LTM Graph ---
        if intent == "multihop":
            start_clue = str(route.get("start_clue") or self.active_concept or clean).strip()
            target_clue = str(route.get("target_clue") or "").strip()
            pushed_down = bool(
                re.search(
                    r"\b(decreas|drop|fall|weaken|less|lower|reduc|stop|damag|goes\s+down)",
                    start_clue.lower(),
                )
            )

            if target_clue:
                proof = self.kg_brain.reason_multihop(
                    start_clue=start_clue, target_clue=target_clue
                )
                if proof.found:
                    # Handle counterfactual decrease questions ("if X decreases") cleanly!
                    if pushed_down:
                        proof.net_polarity = -proof.net_polarity
                        proof.net_direction = (
                            "increases" if proof.net_polarity > 0 else "decreases"
                        )
                    self._remember_active(proof.target_concept)
                    chain_str = " -> ".join(
                        f"{e['source']} ({e['relation']}, {e['polarity']:+d}) {e['target']}"
                        for e in proof.edge_chain
                    )
                    raw_reply = (
                        f"Monty {proof.hops}-hop proof (0 LLM thinking): {proof.target_concept} "
                        f"{proof.net_direction.upper()} ({proof.net_polarity:+d}). Path: {chain_str}."
                    )
                    if not raw_mode and not self.bridge.config.is_offline:
                        reply = verbalize_proof_with_broca(self.bridge, clean, proof)
                        llm_calls += 1
                    else:
                        reply = raw_reply
                    return self._record_turn(
                        clean, reply, "multihop_reason", raw_mode, llm_calls,
                        f"{proof.hops}-hop signed proof ({proof.net_direction})",
                        {**proof.to_dict(), "start_polarity": -1 if pushed_down else 1},
                    )
            else:
                spread = self.kg_brain.predict_downstream(start_clue, max_hops=4)
                # "What about the opposite?" / "What if it drops?" push the resolved cause down.
                spread_down = (
                    self._resolution.had_resolutions and direction_from_phrase(routed_text) == -1
                )
                spread["start_polarity"] = -1 if spread_down else 1
                if spread_down:
                    for eff in spread["effects"]:
                        eff["net_polarity"] = -eff["net_polarity"]
                        eff["net_direction"] = (
                            "increases" if eff["net_polarity"] > 0 else "decreases"
                        )
                if spread.get("effects"):
                    self._remember_active(spread["start_concept"])
                    eff_lines = "; ".join(
                        f"Hop {e['hops']}: {e['concept']} {e['net_direction']} ({e['net_polarity']:+d})"
                        for e in spread["effects"][:5]
                    )
                    raw_reply = (
                        f"Monty spreading activation from {spread['start_concept']} "
                        f"({'↓' if spread_down else '↑'}, 0 LLM thinking): "
                        f"{eff_lines}."
                    )
                    reply, b_calls = self._verbalize_with_broca(
                        clean,
                        {"organ": "multihop_reason", "spreading_activation": spread},
                        raw_reply,
                        raw_mode=raw_mode,
                    )
                    return self._record_turn(
                        clean, reply, "multihop_reason", raw_mode, llm_calls + b_calls,
                        f"Spreading activation ({len(spread['effects'])} downstream nodes)",
                        spread,
                    )
            # Fall through cleanly to LTM lookup if no causal graph path exists yet

        # --- ROUTE 5: Tactile Claim / Physics Verification ---
        if intent == "check_claim":
            cid = str(route.get("concept_id") or self.active_concept or "")
            role = str(route.get("role") or "auto")
            claim = str(route.get("claim") or clean)
            if cid and cid in self.agent.known_concepts:
                poke = self.poke_fn(concept_id=cid, role=role, claim=claim)
                self._remember_active(cid)
                verdict = poke["verdict"]
                raw_reply = (
                    f"[{verdict}] on {cid}.{poke['role']}: {poke['explanation']} "
                    + (f"Verified memory: {poke['stored_fact']}" if poke.get("stored_fact") else "")
                )
                reply, b_calls = self._verbalize_with_broca(
                    clean,
                    {"organ": "tactile_check", "verification": poke},
                    raw_reply,
                    raw_mode=raw_mode,
                )
                return self._record_turn(
                    clean, reply, "tactile_check", raw_mode, llm_calls + b_calls,
                    f"{verdict} (plane={poke.get('tactile_plane_margin')})",
                    poke,
                )

        # --- ROUTE 6: LTM Lookup / Identification + Socratic Clarification + Honest "I Don't Know" ---
        query = str(route.get("resolved_query") or route.get("query") or routed_text)

        # O(words) exact concept name lookup (scales cleanly to 50,000+ concepts!)
        exact_cid = _find_exact_concept_in_text(query, self._ltm())
        if exact_cid is None and isinstance(self.agent, ScalableMontyAgent):
            exact_cid = self.agent.aliases.resolve(
                _find_exact_concept_in_text(query, self.agent.aliases)
            )

        if exact_cid is not None:
            self._socratic_active = False
            self._remember_active(exact_cid)
            card = self.concept_cards.get(exact_cid, {})
            facts = card.get("facts") or {}
            raw_reply = (
                f"[{exact_cid} | {card.get('family', '?')}] "
                + " ".join(f"{r}: {t}" for r, t in list(facts.items())[:3])
            )
            reply, b_calls = self._verbalize_with_broca(
                clean,
                {"organ": "ltm_lookup", "concept_id": exact_cid, "card": card},
                raw_reply,
                raw_mode=raw_mode,
            )
            return self._record_turn(
                clean, reply, "ltm_lookup", raw_mode, llm_calls + b_calls,
                f"Exact LTM Match ({exact_cid})",
                {"concept_id": exact_cid, "family": card.get("family"), "facts": facts},
            )

        # Concepts known only to the causal graph (e.g. the swarm-fused brain) have no LTM card.
        kg_cid = _find_exact_concept_in_text(query, self.kg_brain.concept_descs)
        if kg_cid is not None:
            self._socratic_active = False
            self._remember_active(kg_cid)
            facts = self._kg_concept_facts(kg_cid)
            raw_reply = f"[{kg_cid} | causal graph] " + " ".join(
                f"{role}: {txt}" for role, txt in facts.items()
            )
            trace = {"concept_id": kg_cid, "family": "causal_graph", "facts": facts}
            reply, b_calls = self._verbalize_with_broca(
                clean, {"organ": "ltm_lookup", **trace}, raw_reply, raw_mode=raw_mode
            )
            return self._record_turn(
                clean, reply, "ltm_lookup", raw_mode, llm_calls + b_calls,
                f"Exact Causal Graph Match ({kg_cid})",
                trace,
            )

        # Otherwise run Monty's multi-column cortical lookup!
        if not self._socratic_active:
            self.agent.start_episode(mode="eval")
            self._socratic_visited_roles = set()

        role_to_step = next(
            (r for r in UNIVERSAL_ROLES if r not in self._socratic_visited_roles), "identity"
        )
        snap = self.agent.step_text(role_to_step, query)
        self._socratic_visited_roles.add(role_to_step)

        if snap.top_concept is None:
            return self._honest_unknown(
                clean,
                raw_mode,
                llm_calls,
                {"reason": "empty_ltm"},
                auto_learn_unknowns=auto_learn_unknowns,
                auto_learn_turns=auto_learn_turns,
            )

        # Honest Out-of-Memory Gate: check direct semantic cosine similarity to #1's stored prototype!
        # Prevents hallucinating a random weak match when the user asks about something NOT in LTM!
        pred_err = self.agent.prediction_error(snap.top_concept, "identity", query)
        best_sim = 1.0 - pred_err
        top_ev = float(snap.top_evidence)

        # Check if the user asked directly about a named topic that isn't actually in LTM
        # (e.g., "How does a Stirling engine work?" when LTM only has generic "engine").
        topic_missing_from_top = False
        if _is_explicit_topic_question(clean):
            topic = _extract_topic_from_question(clean)
            topic_tokens = [
                w
                for w in re.findall(r"[a-z0-9]+", topic.lower())
                if len(w) >= 3
                and w not in {"the", "and", "for", "with", "from", "into", "about", "does", "work"}
            ]
            top_card = self.concept_cards.get(snap.top_concept, {})
            top_blob = (
                snap.top_concept.replace("_", " ")
                + " "
                + " ".join(str(v) for v in (top_card.get("facts") or {}).values())
            ).lower()
            if (
                topic_tokens
                and not all(tok in top_blob for tok in topic_tokens)
                and best_sim < 0.78
            ):
                topic_missing_from_top = True

        # When no exact concept name matched and best semantic cosine is weak (< 0.48 on Vertex),
        # or the asked named topic is absent from the closest concept card, treat as unknown
        # (either auto-learn 10 steps or report honest_unknown!).
        out_of_memory = (
            topic_missing_from_top
            # Word-SDR cosines are noise-centered: chance matches stay below ~0.15 at d=256.
            or (self.bridge.config.is_local and best_sim < 0.20)
            or (
                not self.bridge.config.is_offline
                and (best_sim < 0.48 or (best_sim < 0.54 and top_ev < 4.5))
            )
            or (
                self.bridge.config.is_offline
                and best_sim < 0.12
                and top_ev < 1.2
            )
        )
        if out_of_memory:
            self._socratic_active = False
            return self._honest_unknown(
                clean,
                raw_mode,
                llm_calls,
                {
                    "closest_candidate": snap.top_concept,
                    "similarity": round(best_sim, 3),
                    "top_evidence": round(top_ev, 3),
                },
                auto_learn_unknowns=auto_learn_unknowns,
                auto_learn_turns=auto_learn_turns,
            )

        # Tight top-2 margin? Ask a natural Socratic clarifying question across 6 universal roles!
        if (
            snap.second_concept is not None
            and snap.margin < 1.25
            and len(self._socratic_visited_roles) < 3
        ):
            self._socratic_active = True
            next_role = self.agent.propose_next_role(
                list(UNIVERSAL_ROLES), self._socratic_visited_roles
            )
            clarify_q = UNIVERSAL_SOCRATIC_QUESTIONS.get(
                next_role, f"Can you tell me about its {next_role}?"
            )
            raw_reply = (
                f"I'm torn between '{snap.top_concept}' and '{snap.second_concept}' "
                f"(margin={snap.margin:+.2f}). {clarify_q}"
            )
            reply, b_calls = self._verbalize_with_broca(
                clean,
                {
                    "organ": "socratic_clarify",
                    "top_candidates": [snap.top_concept, snap.second_concept],
                    "margin": round(snap.margin, 2),
                    "clarifying_question": clarify_q,
                },
                raw_reply,
                raw_mode=raw_mode,
            )
            return self._record_turn(
                clean, reply, "socratic_clarify", raw_mode, llm_calls + b_calls,
                f"Splitting {snap.top_concept} vs {snap.second_concept} (margin {snap.margin:+.2f})",
                {
                    "top": snap.top_concept,
                    "second": snap.second_concept,
                    "margin": round(snap.margin, 3),
                    "asked_role": next_role,
                },
            )

        # Confident cortical match!
        self._socratic_active = False
        self._remember_active(snap.top_concept)
        card = self.concept_cards.get(snap.top_concept, {})
        facts = card.get("facts") or {}
        lead = lead_fact_from_card(facts)
        raw_reply = (
            f"That matches '{snap.top_concept}' [{card.get('family', '?')}] "
            f"(margin={snap.margin:+.2f}, sim={best_sim:.2f}): {lead}"
        )
        reply, b_calls = self._verbalize_with_broca(
            clean,
            {
                "organ": "ltm_lookup",
                "concept_id": snap.top_concept,
                "family": card.get("family"),
                "margin": round(snap.margin, 2),
                "stored_facts": facts,
            },
            raw_reply,
            raw_mode=raw_mode,
        )
        return self._record_turn(
            clean, reply, "ltm_lookup", raw_mode, llm_calls + b_calls,
            f"Matched {snap.top_concept} (margin {snap.margin:+.2f})",
            {
                "concept_id": snap.top_concept,
                "runner_up": snap.second_concept,
                "margin": round(snap.margin, 3),
                "similarity": round(best_sim, 3),
                "facts": facts,
            },
        )

    def _honest_unknown(
        self,
        user_text: str,
        raw_mode: bool,
        llm_calls: int,
        trace: dict[str, Any],
        *,
        auto_learn_unknowns: bool = False,
        auto_learn_turns: int = 10,
    ) -> ChatTurnResult:
        # Local backends have no teacher LLM to learn from, so unknowns stay honest.
        if (
            auto_learn_unknowns
            and self.explore_fn is not None
            and not self.bridge.config.is_local
        ):
            topic = _extract_topic_from_question(user_text)
            rep = self.explore_fn(topic=topic, max_turns=auto_learn_turns)
            new_c = rep.get("new_concepts_learned") or []
            if new_c:
                self._remember_active(new_c[0])
            turns = rep.get("turns") or []
            lead_ans = turns[0]["llm_answer"] if turns else ""
            chains = rep.get("discovered_multihop_chains") or []
            ver_edges = int(rep.get("verified_edges_added", 0))
            transfer_used = bool(rep.get("schema_transfer_used"))
            pre_hyp = rep.get("pre_llm_hypothesis")
            turns_saved = int(rep.get("turns_saved_estimate", 0))
            schemas_after = rep.get("schemas_mined_after") or []
            turns_exec = int(rep.get("turns_executed", auto_learn_turns))

            if transfer_used and pre_hyp:
                raw_reply = (
                    f"[LEVEL-2 SCHEMA TRANSFER] I hadn't stored '{topic}' yet, BUT BEFORE calling "
                    f"the LLM I matched my induced schema '{pre_hyp.get('schema_name')}' "
                    f"({pre_hyp.get('template')}) with 0 LLM calls! "
                    f"Using targeted slot-filling, I learned & verified '{topic}' in just {turns_exec} step(s) "
                    f"(saving ~{turns_saved} turns vs learning from scratch: +{len(new_c)} concepts, "
                    f"+{ver_edges} verified causal edges, {len(chains)} multi-hop chains).\n"
                    f"Teacher LLM slot-fill response (Turn 1): {lead_ans}"
                )
                conf_note = (
                    f"Schema Transfer '{topic}' ({turns_exec} steps, saved ~{turns_saved} turns: "
                    f"+{len(new_c)} concepts, +{ver_edges} verified edges)"
                )
            else:
                raw_reply = (
                    f"I didn't have '{topic}' in my Long-Term Memory yet, so I ran a "
                    f"{turns_exec}-step curiosity loop.\n"
                    f"Monty's new mental model: +{len(new_c)} concepts, +{ver_edges} counterfactual-verified "
                    f"causal edges, {len(chains)} multi-hop chains, {len(schemas_after)} Level-2 schema(s) total.\n"
                    f"Quoted from Teacher LLM (Turn 1): {lead_ans}"
                )
                conf_note = (
                    f"Auto-Learned '{topic}' ({turns_exec} steps: +{len(new_c)} concepts, "
                    f"+{ver_edges} verified edges, {len(schemas_after)} L2 schemas)"
                )

            packet = {
                "organ": "auto_curiosity_learn",
                "topic_learned": topic,
                "schema_transfer_used": transfer_used,
                "pre_llm_hypothesis": pre_hyp,
                "turns_executed": turns_exec,
                "turns_saved_estimate": turns_saved,
                "new_concepts": new_c,
                "verified_edges_added": ver_edges,
                "core_summary": lead_ans,
                "multihop_chains": chains[:4],
                "schemas_mined_count": len(schemas_after),
            }
            reply, b_calls = self._verbalize_with_broca(
                user_text, packet, raw_reply, raw_mode=raw_mode
            )
            # Count explorer's LLM turns honestly when using a live backend
            exp_calls = (
                turns_exec
                if not self.bridge.config.is_offline
                else 0
            )
            return self._record_turn(
                user_text,
                reply,
                "auto_curiosity_learn",
                raw_mode,
                llm_calls + b_calls + exp_calls,
                conf_note,
                {
                    "topic": topic,
                    "schema_transfer_used": transfer_used,
                    "pre_llm_hypothesis": pre_hyp,
                    "turns_saved_estimate": turns_saved,
                    "schemas_mined_after": schemas_after,
                    "new_concepts_learned": new_c,
                    "verified_edges_added": ver_edges,
                    "self_contradictions_caught": rep.get("self_contradictions_caught", 0),
                    "rabbit_holes_pruned": rep.get("rabbit_holes_pruned", 0),
                    "nrem_naps_taken": rep.get("nrem_naps_taken", 0),
                    "discovered_multihop_chains": chains,
                    "turns": turns,
                },
            )

        raw_reply = (
            "I don't have that in my Long-Term Memory yet — I won't guess from LLM pretraining. "
            "If you want me to learn it, just say 'Remember that <concept> is ...'!"
        )
        reply, b_calls = self._verbalize_with_broca(
            user_text,
            {"organ": "honest_unknown", "status": "honest_unknown", **trace},
            raw_reply,
            raw_mode=raw_mode,
        )
        return self._record_turn(
            user_text, reply, "honest_unknown", raw_mode, llm_calls + b_calls,
            "Honest Out-of-Memory Gate (No Hallucination)",
            trace,
        )

    def _record_turn(
        self,
        user_text: str,
        reply: str,
        organ: CognitiveOrgan,
        raw_mode: bool,
        llm_calls: int,
        confidence_note: str,
        brain_trace: dict[str, Any],
    ) -> ChatTurnResult:
        if organ in _DISCOURSE_ORGANS:
            self.working_memory.update_from_answer(
                skill=organ,
                # Two tied candidates are both in focus; neither is the active concept yet.
                active_concept=None if organ == "socratic_clarify" else self.active_concept,
                result_data=brain_trace,
                kg_brain=self.kg_brain,
            )
        brain_trace = {
            **brain_trace,
            "resolved_text": self._resolution.resolved_text,
            "reference_resolutions": [r.to_dict() for r in self._resolution.resolutions],
            "working_memory": self.working_memory.snapshot(),
        }
        stats = self.bridge.stats
        embedded = stats.embedded_texts - self._embed_mark[0]
        embed_ms = (stats.total_embed_seconds - self._embed_mark[1]) * 1000.0
        res = ChatTurnResult(
            turn=self.turn_count,
            user_text=user_text,
            reply=reply,
            organ=organ,
            raw_mode=raw_mode,
            llm_chat_calls_this_turn=llm_calls,
            active_concept=self.active_concept,
            confidence_note=confidence_note,
            brain_trace=brain_trace,
            embedded_texts=embedded,
            embed_ms_per_text=round(embed_ms / embedded, 3) if embedded else 0.0,
        )
        self.history.append(res)
        return res

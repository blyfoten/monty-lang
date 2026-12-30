"""Unified Conversational Monty ("Executive Prefrontal Loop" + Working Memory).

One conversation over one :class:`CorticalBrain`:
  1. The **Cortical Intent Column** reads the message: which action, about which concepts.
  2. The decaying **Cortical Working Memory** supplies what "it", "both", or "the opposite" mean.
  3. The matching organ answers: signed synapses (diagnosis, prediction, claims, analogy), concept
     memory with Socratic disambiguation, tactile checks, the SymPy solver, teaching, or sleep.
  4. An **Honest Out-of-Memory Gate** refuses to let Broca answer from LLM pretraining when Monty's
     own memory does not contain the answer.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, cast

from monty_lang.learning.cognitive_roles import (
    PERTURBATION_DOWN_ROLE,
    PERTURBATION_UP_ROLE,
    UNIVERSAL_ROLES,
    UNIVERSAL_SOCRATIC_QUESTIONS,
    lead_fact_from_card,
)
from monty_lang.learning.continuous_grid import (
    ContinuousManifoldMemory,
    ContinuousPhaseAxis,
    CoupledPhaseManifold,
)
from monty_lang.learning.cortical_brain import CorticalBrain
from monty_lang.learning.cortical_broca import (
    BrocaFrame,
    CorticalBrocaModel,
)
from monty_lang.learning.cortical_grid import CorticalGridMemory
from monty_lang.learning.cortical_intent import (
    Mention,
    Percept,
    Slot,
    Token,
    WorkingMemory,
    intent_column,
    tokenize,
)
from monty_lang.learning.cortical_reader import (
    ROLE_ID_ACTION,
    ROLE_ID_AGENT,
    ROLE_ID_OBLIQUE,
    ROLE_ID_PATIENT,
    ROLE_ID_POLARITY,
    CorticalGrammarModel,
    OrthographicSDRIndex,
    _simple_stem,
    encode_phrase_sdr,
)
from monty_lang.learning.cross_domain_compare import (
    compare_concepts_multilayer,
    extract_comparison_pair,
)
from monty_lang.learning.dialogue_agency import (
    ActiveDialoguePolicy,
    PolicyDecision,
    TurnEvidenceSignals,
)
from monty_lang.learning.entity_schemas import EntitySchemaIndex
from monty_lang.learning.nested_frames import (
    EPISTEMIC_THAT_QUERY_VERBS_PATTERN,
    EPISTEMIC_THAT_VERBS_PATTERN,
    NestedPropositionStore,
    extract_nested_propositions,
)
from monty_lang.naming import slugify as _slugify
from monty_lang.pipelines.causal_skills import follow_up, reason

CognitiveOrgan = Literal[
    "ltm_lookup",
    "typed_fact_lookup",
    "event_frame_lookup",
    "graph_set_lookup",
    "socratic_clarify",
    "one_shot_teach",
    "contradiction_blocked",
    "multihop_reason",
    "tactile_check",
    "grid_reference_frame",
    "continuous_phase_manifold",
    "nested_proposition",
    "sympy_solver",
    "auto_curiosity_learn",
    "honest_unknown",
    "sleep_consolidate",
    "root_cause_diagnosis",
    "competing_causes",
    "structural_analogy",
    "cross_domain_compare",
    "claim_verification",
]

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


_OPERATORS = frozenset("=+-*/^()")
_LAW_SIMILARITY = {True: 0.45, False: 0.52}  # by ``is_offline``; below this a claim is about something else
_NAMED_LAW = 0.35  # added if the claim uses a word of the law's name, such as "lever"
_SURE_QUESTION = 0.6
_SHOWN_LINKS = 8
_MAX_MENTION_WORDS = 5
# Universal Dependencies open-class lexical categories (excluding closed-class DET/ADP/AUX/PRON/CCONJ/SCONJ/PART/OTHER)
_OPEN_CLASS_UPOS = frozenset({"NOUN", "PROPN", "ADJ", "ADV", "VERB", "NUM"})
_NOMINAL_INNER_UPOS = frozenset({"NOUN", "PROPN", "ADJ", "ADV", "VERB", "NUM", "ADP", "CCONJ"})
_CONTENT_QUERY_UPOS = frozenset({"NOUN", "PROPN", "ADJ", "VERB"})


@lru_cache(maxsize=2)
def _load_cached_grammar(path_str: str) -> CorticalGrammarModel:
    return CorticalGrammarModel.load(path_str)


def _discover_grammar() -> CorticalGrammarModel | None:
    cand: Path | None = CorticalGrammarModel.discover_default()
    if cand is None:
        return None
    try:
        return _load_cached_grammar(str(cand.resolve()))
    except Exception:  # noqa: BLE001
        return None


@lru_cache(maxsize=2)
def _load_cached_broca(path_str: str) -> CorticalBrocaModel:
    return CorticalBrocaModel.load(path_str)


def _discover_broca() -> CorticalBrocaModel | None:
    cand: Path | None = CorticalBrocaModel.discover_default()
    if cand is None:
        return None
    try:
        return _load_cached_broca(str(cand.resolve()))
    except Exception:  # noqa: BLE001
        return None


def extract_equation(text: str) -> tuple[str, str] | None:
    """The equation (or ``d/dx(...)``) in a message, and the symbol to solve it for."""
    at = text.find("d/d")
    end = text.rfind(")")
    if at >= 0 and "(" in text[at:end]:
        return text[at : end + 1], ""
    words = [w for w in (w.strip("?!.,;:\"'`") for w in text.split()) if w]
    first = next((i for i, w in enumerate(words) if "=" in w), None)
    if first is None:
        return None
    last = first
    # Two operands never touch, so the equation ends where a word follows an operand.
    while first > 0 and (words[first][0] in _OPERATORS - {"("} or words[first - 1][-1] in _OPERATORS - {")"}):
        first -= 1
    while last + 1 < len(words) and (
        words[last][-1] in _OPERATORS - {")"} or words[last + 1][0] in _OPERATORS - {"("}
    ):
        last += 1
    equation = " ".join(words[first : last + 1])
    if not all(side.strip() for side in equation.split("=", 1)):
        return None
    symbols = {t.text for t in tokenize(equation)}
    rest = [w for w in words[:first] + words[last + 1 :] if w.lower() in symbols and w[0].isalpha()]
    return equation, rest[-1] if rest else ""


class UnifiedMontyChat:
    """Single natural conversational interface orchestrating all of Monty's cognitive organs."""

    def __init__(
        self,
        brain: CorticalBrain,
        *,
        solve_fn: Callable[..., dict[str, Any]] | None = None,
        sleep_fn: Callable[[], dict[str, Any]],
        explore_fn: Callable[..., dict[str, Any]] | None = None,
        grammar: CorticalGrammarModel | None = None,
        broca: CorticalBrocaModel | None = None,
        use_default_grammar: bool = True,
    ) -> None:
        assert brain.bridge is not None
        self.brain = brain
        self.bridge = brain.bridge
        self.solve_fn = solve_fn
        self.sleep_fn = sleep_fn
        self.explore_fn = explore_fn
        self.grammar: CorticalGrammarModel | None = (
            grammar if grammar is not None else (_discover_grammar() if use_default_grammar else None)
        )
        self.broca: CorticalBrocaModel | None = (
            broca if broca is not None else (_discover_broca() if use_default_grammar else None)
        )
        self._ortho_index: OrthographicSDRIndex | None = None
        self._ortho_count: int = -1
        self.agency = ActiveDialoguePolicy.from_cortical_store(self.brain.store)
        self._last_decision: PolicyDecision | None = None
        self.entity_schemas: EntitySchemaIndex | None = EntitySchemaIndex.from_store(self.brain.store)
        self.grid_memory: CorticalGridMemory = CorticalGridMemory.from_store(self.brain.store)
        self.continuous_manifolds: ContinuousManifoldMemory = ContinuousManifoldMemory.from_store(
            self.brain.store
        )
        self.nested_store: NestedPropositionStore = NestedPropositionStore.from_store(self.brain.store)
        self.working_memory = WorkingMemory()
        self.facts_taught_since_sleep: int = 0
        self.reset_conversation()

    def _get_ortho_index(self) -> OrthographicSDRIndex:
        """Lazily build the 16k-bit sparse char-3gram SDR column over stored concept labels."""
        cur_count = self.brain.store.count("concepts")
        if self._ortho_index is None or self._ortho_count != cur_count:
            self._ortho_index = OrthographicSDRIndex(list(self.brain.store.iter_labels()))
            self._ortho_count = cur_count
        return self._ortho_index

    def _strip_possessive(self, word: str) -> str:
        return word[:-2] if word.endswith("'s") and len(word) > 3 else word

    def _cortical_upos(self, raw_text: str, tokens: list[Token]) -> list[str] | None:
        """Run Level-1 learned UD UPOS column on original-cased token slices."""
        if self.grammar is None or not tokens:
            return None
        orig_forms = [raw_text[t.start : t.end] for t in tokens]
        return self.grammar.predict_upos(orig_forms)

    def _cortical_mentions(self, raw_text: str, tokens: list[Token]) -> list[Mention]:
        """3-Level cortical mention grounding: Level-1 UPOS gate -> exact LTM -> Level-2 char-SDR.

        With ``self.grammar`` loaded, only spans that start/end on learned nominal tokens
        (``NOUN``/``PROPN``/``ADJ``/``NUM``) or explicit snake_case identifiers query LTM.
        Function words (``who``/``PRON``, ``Hello``/``OTHER``, ``the``/``DET``, ``in``/``ADP``,
        ``do``/``AUX``) are never hijacked by homonymous Wikipedia articles.
        """
        upos = self._cortical_upos(raw_text, tokens)
        if upos is None:
            return self.brain.mentions(tokens)

        found: list[Mention] = []
        n = len(tokens)
        i = 0
        intent_vocab = intent_column().vocabulary
        has_typed_store = bool(self.brain.store.typed_relations())
        ef_store = self.brain.store.event_frames

        while i < n:
            matched: Mention | None = None
            max_j = min(n, i + _MAX_MENTION_WORDS)
            for j in range(max_j, i, -1):
                span_toks = tokens[i:j]
                words = [self._strip_possessive(t.text) for t in span_toks]
                if not all(w and w[0].isalnum() for w in words):
                    continue
                is_ident = len(words) == 1 and "_" in words[0]
                span_upos = upos[i:j]
                if not is_ident:
                    if len(words) == 1:
                        # Single-word entity must be learned NOUN or PROPN
                        if span_upos[0] not in {"NOUN", "PROPN"}:
                            continue
                    else:
                        # Multi-word stored concept: edges must be open-class lexical words
                        # (rejects closed-class function edges like DET/ADP/AUX/PRON/OTHER)
                        if span_upos[0] not in _OPEN_CLASS_UPOS or span_upos[-1] not in _OPEN_CLASS_UPOS:
                            continue
                        if not all(u in _NOMINAL_INNER_UPOS for u in span_upos):
                            continue

                cid = self.brain.lookup(words)
                if cid is not None and (
                    len(words) > 1
                    or is_ident
                    or self.brain.is_causal(cid)
                    or (has_typed_store and bool(self.brain.store.typed_relations_of(cid, direction="out")))
                    or (ef_store is not None and bool(ef_store.instances_by_entity(cid)))
                ):
                    matched = Mention(i, j - 1, cid, " ".join(words))
                    break

            if matched is not None:
                found.append(matched)
                i = matched.last + 1
                continue

            # Level-2 orthographic sparse char-3gram SDR fallback on contiguous nominal spans
            # that missed exact lookup (e.g. "JK rowlings" -> "j_k_rowling", "eiffel ptower" -> "eiffel_tower").
            if upos[i] in {"PROPN", "NOUN", "ADJ"} and tokens[i].text and tokens[i].text[0].isalnum():
                end = i + 1
                while (
                    end < n
                    and (end - i) < _MAX_MENTION_WORDS
                    and upos[end] in {"PROPN", "NOUN", "ADJ"}
                    and tokens[end].text
                    and tokens[end].text[0].isalnum()
                ):
                    end += 1
                span_u = upos[i:end]
                # Require at least one nominal token, and >= 2 words when starting on ADJ (e.g. "eiffel ptower")
                has_nom = any(u in {"PROPN", "NOUN"} for u in span_u)
                if has_nom and (span_u[0] != "ADJ" or (end - i) >= 2):
                    cand_words = [self._strip_possessive(t.text) for t in tokens[i:end]]
                    has_propn = any(u == "PROPN" for u in span_u)
                    if has_propn or (len(cand_words) >= 2 and not all(w[:5] in intent_vocab for w in cand_words)):
                        phrase = " ".join(cand_words)
                        ortho_hit = self._get_ortho_index().match(phrase, min_score=0.78, min_margin=0.06)
                        if ortho_hit is not None:
                            found.append(Mention(i, end - 1, ortho_hit[0], phrase))
                            i = end
                            continue
            i += 1
        return found

    def reset_conversation(self) -> None:
        self.working_memory.reset()
        self.turn_count: int = 0
        self.history: list[ChatTurnResult] = []
        self._percept = Percept("recall")
        self._socratic_roles: set[str] = set()  # roles probed so far in an open clarification

    @property
    def active_concept(self) -> str | None:
        return self.working_memory.focus

    def _answer(
        self,
        user_text: str,
        reply: str,
        organ: CognitiveOrgan,
        raw_mode: bool,
        note: str,
        trace: dict[str, Any],
        *,
        llm_calls: int = 0,
    ) -> ChatTurnResult:
        """Phrase a finished finding and record the turn with its Glass-Box trace."""
        if not raw_mode and not self.bridge.config.is_offline:
            packet = {**trace, "organ": organ, "finding": reply}
            reply = self._broca(user_text, packet) or reply
            llm_calls += 1
        percept = self._percept
        slots = {"cause": percept.causes, "effect": [percept.effect], "topic": [percept.topic]}
        trace = {
            **trace,
            "percept": asdict(percept),
            "recalled": [
                {"word": s.recalled, "role": role, "concept": s.concept}
                for role, group in slots.items() for s in group if s and s.recalled
            ],
            "working_memory": self.working_memory.snapshot(),
            **({"agency": self._last_decision.to_dict()} if self._last_decision is not None else {}),
        }
        stats = self.bridge.stats
        embedded = stats.embedded_texts - self._embed_mark[0]
        embed_ms = (stats.total_embed_seconds - self._embed_mark[1]) * 1000.0
        turn = ChatTurnResult(
            turn=self.turn_count,
            user_text=user_text,
            reply=reply,
            organ=organ,
            raw_mode=raw_mode,
            llm_chat_calls_this_turn=llm_calls,
            active_concept=self.active_concept,
            confidence_note=note,
            brain_trace=trace,
            embedded_texts=embedded,
            embed_ms_per_text=round(embed_ms / embedded, 3) if embedded else 0.0,
        )
        self.history.append(turn)
        return turn

    def _broca(self, user_text: str, thought_packet: dict[str, Any]) -> str:
        """Strictly grounded Broca verbalization: speaks ONLY from Monty's thought packet."""
        return self.bridge.generate_text(
            prompt=(
                f"User said: {user_text}\n\n"
                f"MONTY'S VERIFIED THOUGHT PACKET (SPEAK STRICTLY FROM THIS — NEVER ADD OUTSIDE FACTS):\n"
                f"{json.dumps(thought_packet, indent=2)}\n\n"
                "Respond naturally, warmly, and concisely in 1-3 sentences using ONLY the information "
                "in Monty's thought packet. If organ is 'honest_unknown', clearly say you do not "
                "have that in your Long-Term Memory yet and invite the user to teach you."
            ),
            system_instruction=(
                "You are Broca, Monty's stateless voice. You have NO memory or world knowledge of "
                "your own — you ONLY translate Monty's verified thought packet into natural English."
            ),
            temperature=0.2,
        ).strip()

    def _observe_user_feedback(self, clean: str) -> dict[str, Any] | None:
        """Detect user correction or clarification feedback and update ActionModelStore online."""
        if self.agency.last_action_id is None:
            return None
        toks = tokenize(clean)
        words = [t.text for t in toks if t.text and t.text[0].isalnum()]
        if not words or len(words) > 10:
            return None
        # Detect corrective disagreement via learned UD NEGATION column (zero regexes)
        is_neg_feedback = False
        if self.grammar is not None:
            _, _, clauses = self.grammar.parse_sentence(clean)
            if any(cl.negated for cl in clauses) and len(words) <= 7 and not clean.endswith("?") or words[0] == "no" and len(words) <= 6 and not clean.endswith("?"):
                is_neg_feedback = True
        elif words[0] == "no" and len(words) <= 6 and not clean.endswith("?"):
            is_neg_feedback = True

        if is_neg_feedback:
            fb = self.agency.record_feedback("USER_CORRECTED")
            self.agency.persist_to_cortical_store(self.brain.store)
            return fb
        if self.agency.last_action_id == 1 and not clean.endswith("?"):  # ASK_CLARIFICATION followed by user clue
            fb = self.agency.record_feedback("ENTROPY_DROPPED")
            self.agency.persist_to_cortical_store(self.brain.store)
            return fb
        return None

    def handle_message(
        self,
        user_text: str,
        *,
        raw_mode: bool = False,
        auto_learn_unknowns: bool = False,
        auto_learn_turns: int = 10,
    ) -> ChatTurnResult:
        """Process one natural conversational message through Stage 5 Active-Inference Agency."""
        clean = user_text.strip()
        if not clean:
            raise ValueError("Message cannot be empty.")

        self.turn_count += 1
        stats, stm = self.bridge.stats, self.working_memory
        self._embed_mark = (stats.embedded_texts, stats.total_embed_seconds)
        self._last_decision = None
        stm.decay()

        # 1. Online ActionModelStore adaptation from user's reaction to Monty's previous turn
        self._observe_user_feedback(clean)

        percept = intent_column().read(clean, lambda toks: self._cortical_mentions(clean, toks), stm)
        if percept.action in ("opposite", "reverse"):
            percept = follow_up(self.brain, percept, stm)
        self._percept = percept

        # Direct imperative teaching & cortical grid-cell / continuous-manifold / nested rules & queries
        grid_taught = self._try_grid_frame_teach(clean, raw_mode)
        if grid_taught is not None:
            self._last_decision = self.agency.select_action(
                TurnEvidenceSignals(clear_memory_score=1.0, can_sleep=False),
                allowed_actions=("ANSWER",),
                apply_drives=False,
            )
            return grid_taught
        cont_taught = self._try_continuous_manifold_teach(clean, raw_mode)
        if cont_taught is not None:
            self._last_decision = self.agency.select_action(
                TurnEvidenceSignals(clear_memory_score=1.0, can_sleep=False),
                allowed_actions=("ANSWER",),
                apply_drives=False,
            )
            return cont_taught
        nested_taught = self._try_nested_proposition_teach(clean, raw_mode)
        if nested_taught is not None:
            self._last_decision = self.agency.select_action(
                TurnEvidenceSignals(clear_memory_score=1.0, can_sleep=False),
                allowed_actions=("ANSWER",),
                apply_drives=False,
            )
            return nested_taught
        if percept.action == "teach":
            self.agency.drives.on_novel_memory(0.22)
            self._last_decision = self.agency.select_action(
                TurnEvidenceSignals(clear_memory_score=1.0, can_sleep=False),
                allowed_actions=("ANSWER",),
                apply_drives=False,
            )
            self.agency.persist_to_cortical_store(self.brain.store)
            return self._teach(clean, percept, raw_mode)
        grid_ans = self._try_grid_frame_query(clean, raw_mode)
        if grid_ans is not None:
            self._last_decision = self.agency.select_action(
                TurnEvidenceSignals(clear_memory_score=1.0, can_sleep=False),
                allowed_actions=("ANSWER",),
                apply_drives=False,
            )
            return grid_ans
        cont_ans = self._try_continuous_manifold_query(clean, raw_mode)
        if cont_ans is not None:
            self._last_decision = self.agency.select_action(
                TurnEvidenceSignals(clear_memory_score=1.0, can_sleep=False),
                allowed_actions=("ANSWER",),
                apply_drives=False,
            )
            return cont_ans
        nested_ans = self._try_nested_proposition_query(clean, raw_mode)
        if nested_ans is not None:
            self._last_decision = self.agency.select_action(
                TurnEvidenceSignals(clear_memory_score=1.0, can_sleep=False),
                allowed_actions=("ANSWER",),
                apply_drives=False,
            )
            return nested_ans
        equation = extract_equation(clean)
        if equation and self.solve_fn is not None:
            solved = self._solve(clean, *equation, raw_mode)
            if solved is not None:
                self._last_decision = self.agency.select_action(
                    TurnEvidenceSignals(clear_memory_score=1.0, can_sleep=False),
                    allowed_actions=("ANSWER",),
                    apply_drives=False,
                )
                return solved

        # 2. Gather belief signals across Monty's memory organs (no fixed if/else early exits)
        signals = TurnEvidenceSignals(
            can_forage=bool(auto_learn_unknowns and self.explore_fn is not None and not self.bridge.config.is_local),
            can_sleep=True,
        )
        explicit_sleep = percept.action == "sleep" and percept.confidence > 0.5
        if explicit_sleep:
            signals.consolidation_score = 1.0

        direct_candidate: ChatTurnResult | None = None
        multihop_candidate: ChatTurnResult | None = None
        contradiction_candidate: ChatTurnResult | None = None
        unknown_trace: dict[str, Any] = {}
        verify_event_candidate: ChatTurnResult | None = None

        if not explicit_sleep:
            is_compare_prompt = extract_comparison_pair(clean) is not None
            # Always let calibrated factual organs (Graph Sets, Typed Synapses, Stage 3 EventFrames)
            # compete on recall/diagnose/predict/clue turns so low-confidence intent guesses never mask facts.
            if percept.action not in ("verify", "analogy", "compare") and not is_compare_prompt:
                direct_candidate = (
                    self._try_graph_set_lookup(clean, percept, raw_mode)
                    or self._try_typed_fact_lookup(clean, percept, raw_mode)
                    or self._try_event_frame_lookup(clean, percept, raw_mode)
                )
                if direct_candidate is not None:
                    signals.clear_memory_score = 0.96

            if direct_candidate is None:
                answer = reason(self.brain, percept, stm)
                if answer is not None:
                    if answer.organ != "honest_unknown":
                        verdict = str(answer.trace.get("verdict", ""))
                        if answer.organ == "claim_verification" and verdict.startswith("CONTRADICTED"):
                            signals.contradiction_score = 1.0
                            contradiction_candidate = self._answer(
                                clean,
                                answer.reply,
                                cast("CognitiveOrgan", answer.organ),
                                raw_mode,
                                answer.note,
                                answer.trace,
                            )
                        else:
                            signals.multihop_score = 0.98
                            multihop_candidate = self._answer(
                                clean,
                                answer.reply,
                                cast("CognitiveOrgan", answer.organ),
                                raw_mode,
                                answer.note,
                                answer.trace,
                            )
                    else:
                        if not is_compare_prompt:
                            direct_candidate = self._try_typed_fact_lookup(
                                clean, percept, raw_mode
                            ) or self._try_event_frame_lookup(
                                clean, percept, raw_mode, polar_verify=(percept.action == "verify")
                            )
                        if direct_candidate is not None:
                            signals.clear_memory_score = 0.92
                        else:
                            signals.unknown_score = 0.95
                            unknown_trace = dict(answer.trace)

                if (
                    is_compare_prompt
                    and direct_candidate is None
                    and multihop_candidate is None
                    and contradiction_candidate is None
                ):
                    cmp_ans = self._try_cross_domain_compare(clean, raw_mode, stm)
                    if cmp_ans is not None:
                        signals.multihop_score = 0.96
                        signals.unknown_score = 0.0
                        multihop_candidate = cmp_ans

                if direct_candidate is None and multihop_candidate is None and contradiction_candidate is None:
                    checked = self._check_law(clean, raw_mode) if percept.action == "verify" else None
                    if checked is not None:
                        verdict = str(checked.brain_trace.get("verdict", ""))
                        if "REJECT" in verdict or "CONTRADICT" in verdict or "LIE" in verdict:
                            signals.contradiction_score = 1.0
                            contradiction_candidate = checked
                        else:
                            signals.clear_memory_score = 0.96
                            direct_candidate = checked
                    elif percept.action == "verify":
                        verify_event_candidate = self._try_event_frame_lookup(
                            clean, percept, raw_mode, polar_verify=True
                        )
                        if verify_event_candidate is not None:
                            if verify_event_candidate.brain_trace.get("negated"):
                                signals.contradiction_score = 0.95
                                contradiction_candidate = verify_event_candidate
                            else:
                                signals.clear_memory_score = 0.95
                                direct_candidate = verify_event_candidate

        # Determine feasible actions from gathered memory signals
        feasible: list[Any] = ["ABSTAIN"]
        if explicit_sleep or self.agency.drives.consolidation_pressure >= 0.72:
            feasible.append("SLEEP_CONSOLIDATE")
        if direct_candidate is not None:
            feasible.append("ANSWER")
        if multihop_candidate is not None:
            feasible.append("REASON_MULTI_HOP")
        if contradiction_candidate is not None:
            feasible.append("CHALLENGE_CONTRADICTION")
        if signals.can_forage and signals.unknown_score > 0.5:
            feasible.append("FORAGE")

        # If no direct/multihop/contradiction/sleep hit, delegate to _recall (which scores
        # exact LTM, ambiguity/Socratic EIG, or honest missing-attribute / unknown).
        if not explicit_sleep and direct_candidate is None and multihop_candidate is None and contradiction_candidate is None:
            if signals.unknown_score >= 0.9:
                decision = self.agency.select_action(signals, allowed_actions=feasible)
                self._last_decision = decision
                self.agency.persist_to_cortical_store(self.brain.store)
                if decision.action == "SLEEP_CONSOLIDATE":
                    return self._sleep(clean, raw_mode)
                if decision.action == "FORAGE" and self.explore_fn is not None:
                    return self._learn_by_curiosity(clean, raw_mode, auto_learn_turns)
                return self._honest_unknown(
                    clean,
                    raw_mode,
                    {**unknown_trace, "status": "agency_abstain", "entropy_bits": decision.entropy_bits},
                    auto_learn_unknowns=auto_learn_unknowns,
                    auto_learn_turns=auto_learn_turns,
                )
            return self._recall(
                clean, percept, raw_mode, auto_learn_unknowns=auto_learn_unknowns, auto_learn_turns=auto_learn_turns
            )

        # 3. Stage 5 Active-Inference Action Selection (EIG + Pragmatic Utility + Homeostatic Drives)
        decision = self.agency.select_action(signals, allowed_actions=feasible)
        self._last_decision = decision
        self.agency.persist_to_cortical_store(self.brain.store)

        if decision.action == "SLEEP_CONSOLIDATE":
            return self._sleep(clean, raw_mode)
        if decision.action == "CHALLENGE_CONTRADICTION" and contradiction_candidate is not None:
            self._socratic_roles = set()
            stm.last = percept
            contradiction_candidate.brain_trace["agency"] = decision.to_dict()
            return contradiction_candidate
        if decision.action == "REASON_MULTI_HOP" and multihop_candidate is not None:
            self._socratic_roles = set()
            stm.last = percept
            multihop_candidate.brain_trace["agency"] = decision.to_dict()
            return multihop_candidate
        if decision.action == "ANSWER" and direct_candidate is not None:
            direct_candidate.brain_trace["agency"] = decision.to_dict()
            return direct_candidate
        if decision.action == "FORAGE" and self.explore_fn is not None:
            return self._learn_by_curiosity(clean, raw_mode, auto_learn_turns)
        return self._honest_unknown(
            clean,
            raw_mode,
            {"status": "agency_abstain", "entropy_bits": decision.entropy_bits},
            auto_learn_unknowns=False,
            auto_learn_turns=auto_learn_turns,
        )

    def _sleep(self, text: str, raw_mode: bool) -> ChatTurnResult:
        """NREM (prototypes, planes, compaction), then REM (Level-2 schema mining)."""
        self.brain.imprint_missing_concepts()
        res = self.sleep_fn()
        schemas_mined = self.brain.run_rem_schema_mining()
        self.facts_taught_since_sleep = 0
        reply = (
            f"Completed offline NREM + REM sleep in {res['elapsed_ms']} ms (0 LLM calls): "
            f"centered {res['roles_centered']} roles, built {res['sibling_planes_built']} "
            f"inter-sibling separating planes, and mined {len(schemas_mined)} Level-2 causal schema(s)."
        )
        trace = {
            "roles_centered": res["roles_centered"],
            "planes": res["sibling_planes_built"],
            "schemas_mined": schemas_mined,
        }
        note = f"Offline NREM+REM complete ({len(schemas_mined)} Level-2 schemas)"
        return self._answer(text, reply, "sleep_consolidate", raw_mode, note, trace)

    def _solve(self, text: str, equation: str, symbol: str, raw_mode: bool) -> ChatTurnResult | None:
        """Optional external SymPy motor solver; ``None`` when decoupled or not an equation."""
        if self.solve_fn is None:
            return None
        try:
            sol = self.solve_fn(equation=equation, target=symbol)
        except ValueError:
            return None
        actions = [s["action_chosen"] for s in sol["steps"]]
        reply = (
            f"Solved via SymPy Motor Actions (0 LLM thinking): {sol['final_equation']} "
            f"in {sol['steps_taken']} steps ({' -> '.join(actions)}, walls={sol['walls_hit']})."
        )
        note = f"{'Exact SymPy Goal' if sol['solved'] else 'Incomplete'} ({sol['steps_taken']} steps)"
        trace = {"final_equation": sol["final_equation"], "solved": sol["solved"], "steps": actions}
        return self._answer(text, reply, "sympy_solver", raw_mode, note, trace)

    def _try_grid_frame_teach(self, text: str, raw_mode: bool) -> ChatTurnResult | None:
        """Learn ordered conceptual spaces & procedural operator rules into Grid-Cell Frames (0 LLM, 0 SymPy)."""
        import re

        body = re.sub(
            r"^\s*(?:please\s+)?(?:remember|learn|note)\s+(?:that\s+)?",
            "",
            text.strip(),
            flags=re.IGNORECASE,
        ).strip()
        if not body or body.endswith("?"):
            return None
        low = body.lower()
        has_order_cue = bool(re.search(r"\b(?:comes?\s+after|follows?|precedes?)\b", low))
        has_proc_cue = bool(
            re.match(r"^\s*to\s+[a-z][a-z0-9_-]*\b", low)
            and re.search(r"\b(?:forward|backward|repeat|times|step|move)\b", low)
        )
        if not has_order_cue and not has_proc_cue:
            return None

        # Pick an existing grid frame that shares any concept/operator, or allocate a domain-agnostic frame
        words = set(re.findall(r"[a-z0-9_]+", low))
        chosen_name: str | None = None
        for fname, fr in self.grid_memory.frames.items():
            if any(w in fr.label_to_state or w in fr.operators for w in words):
                chosen_name = fname
                break
        if chosen_name is None:
            if has_proc_cue and not has_order_cue and self.grid_memory.frames:
                # Attach procedural rule to the most recently created frame
                chosen_name = list(self.grid_memory.frames.keys())[-1]
            else:
                chosen_name = f"grid_frame_{len(self.grid_memory.frames) + 1}"

        outcome = self.grid_memory.ingest_english_rules(
            body,
            frame_name=chosen_name,
            grammar=self.grammar,
        )
        if outcome.transitions_added == 0 and not outcome.operators_grounded:
            return None

        self.grid_memory.save_to_store(self.brain.store)
        self.brain.reload_grid_memory()
        fr = self.grid_memory.frames[outcome.frame_name]
        parts: list[str] = []
        if outcome.transitions_added:
            parts.append(f"+{outcome.transitions_added} ordered transition(s)")
        if outcome.cycle_period_detected:
            parts.append(f"auto-detected cyclic period={outcome.cycle_period_detected}")
        if outcome.operators_grounded:
            parts.append(f"grounded operator(s): {', '.join(outcome.operators_grounded)}")
        reply = (
            f"[Cortical Grid Frame '{fr.name}' · 0 LLM, 0 SymPy] Learned "
            + "; ".join(parts)
            + f" (total anchored locations={len(fr.label_to_state)}, Wernicke events={outcome.wernicke_events_parsed})."
        )
        return self._answer(
            text,
            reply,
            "grid_reference_frame",
            raw_mode,
            f"Grid Frame Learned ({fr.name})",
            {"grid_ingestion": outcome.to_dict(), "frame": fr.to_dict()},
        )

    def _try_grid_frame_query(self, text: str, raw_mode: bool) -> ChatTurnResult | None:
        """Answer operator, stepping, and distance queries strictly via learned Grid-Cell Frames (0 LLM, 0 SymPy)."""
        import re

        if not self.grid_memory.frames:
            return None
        clean = text.strip().rstrip("?!.")
        low = clean.lower()

        # 1. Binary operator query: e.g. "What is 14 + 9?", "What is 6 times 7?", "What is 19 - 7?"
        op_alias = {
            "+": "add",
            "plus": "add",
            "-": "subtract",
            "minus": "subtract",
            "*": "multiply",
            "×": "multiply",
            "times": "multiply",
            "^": "power",
            "**": "power",
            "pow": "power",
        }
        bin_matches: list[tuple[str, str, str]] = [
            (m.group(1), m.group(2), m.group(3))
            for m in re.finditer(r"\b([a-z0-9_]+)\s*(\*\*|\^|\+|\-|\*|×)\s*([a-z0-9_]+)\b", low)
        ] + [
            (m.group(1), m.group(2), m.group(3))
            for m in re.finditer(r"\b([a-z0-9_]+)\s+([a-z][a-z0-9_]{2,15})\s+([a-z0-9_]+)\b", low)
        ]
        for a_lbl, raw_op, b_lbl in bin_matches:
            op_name = op_alias.get(raw_op, raw_op)
            fr = self.grid_memory.find_frame_with_operator(op_name, a_lbl, b_lbl)
            if fr is not None:
                tr = fr.execute(op_name, a_lbl, b_lbl, record_visited=True)
                if tr.output is not None:
                    reply = (
                        f"[Cortical Grid Frame '{fr.name}' · {tr.operator} ({tr.operator_kind}), 0 LLM, 0 SymPy] "
                        f"{a_lbl} {raw_op} {b_lbl} = {tr.output} (motor_steps={tr.motor_steps})."
                    )
                    return self._answer(
                        text,
                        reply,
                        "grid_reference_frame",
                        raw_mode,
                        f"Grid Operator ({fr.name}.{tr.operator})",
                        {"grid_trace": tr.to_dict()},
                    )
            # Zero-shot inverse fallback for '-' / 'minus' / 'subtract' from learned 'add'!
            if op_name == "subtract":
                fr_add = self.grid_memory.find_frame_with_operator("add", a_lbl, b_lbl)
                if fr_add is not None:
                    tr = fr_add.execute_inverse("add", a_lbl, b_lbl)
                    if tr.output is not None:
                        reply = (
                            f"[Cortical Grid Frame '{fr_add.name}' · zero-shot inverse(add), 0 LLM, 0 SymPy] "
                            f"{a_lbl} - {b_lbl} = {tr.output} (pure reverse grid-cell phase roll)."
                        )
                        return self._answer(
                            text,
                            reply,
                            "grid_reference_frame",
                            raw_mode,
                            f"Grid Inverse ({fr_add.name}.add)",
                            {"grid_trace": tr.to_dict()},
                        )

        # 2. Relative motor stepping (single- or multi-word anchors!):
        #    e.g. "What is 3 days after Friday?", "Who came 2 presidents before Barack Obama?"
        m_step = re.search(
            r"\b(\d+)\s+(?:[a-z]+\s+){0,2}(after|past|ahead\s+of|from|before|earlier\s+than)\s+([a-z0-9_ ]{1,48})$",
            low,
        )
        if m_step:
            steps = int(m_step.group(1))
            dir_word = m_step.group(2)
            anchor = re.sub(r"^(?:the)\s+", "", m_step.group(3).strip())
            fr = self.grid_memory.find_frame_for_concepts(anchor)
            if fr is not None:
                signed = -steps if dir_word.startswith(("before", "earlier")) else steps
                tr = fr.walk_steps(anchor, signed)
                if tr.output is not None:
                    self.brain.set_grid_context(anchor, tr.output)
                    reply = (
                        f"[Cortical Grid Frame '{fr.name}' · grid-cell motor walk, 0 LLM, 0 SymPy] "
                        f"{steps} step(s) {dir_word} '{anchor}' -> {tr.output} "
                        f"(path: {' -> '.join(tr.visited_states)})."
                    )
                    return self._answer(
                        text,
                        reply,
                        "grid_reference_frame",
                        raw_mode,
                        f"Grid Motor Walk ({fr.name})",
                        {"grid_trace": tr.to_dict()},
                    )

        # 3. Distance / interval between two anchored concepts (single- or multi-word!):
        #    e.g. "How many days from Tuesday to Saturday?", "How many presidents from Abraham Lincoln to Barack Obama?"
        m_dist = re.search(
            r"\b(?:how\s+many|distance|interval|steps?)\b.*?\bfrom\s+([a-z0-9_ ]{1,48}?)\s+to\s+([a-z0-9_ ]{1,48})$",
            low,
        )
        if m_dist:
            src_lbl = re.sub(r"^(?:the)\s+", "", m_dist.group(1).strip())
            dst_lbl = re.sub(r"^(?:the)\s+", "", m_dist.group(2).strip())
            fr = self.grid_memory.find_frame_for_concepts(src_lbl, dst_lbl)
            if fr is not None:
                dist = fr.distance_steps(src_lbl, dst_lbl)
                if dist is not None:
                    self.brain.set_grid_context(src_lbl, dst_lbl)
                    reply = (
                        f"[Cortical Grid Frame '{fr.name}' · grid displacement distance, 0 LLM, 0 SymPy] "
                        f"From '{src_lbl}' to '{dst_lbl}' is {dist} forward step(s)."
                    )
                    return self._answer(
                        text,
                        reply,
                        "grid_reference_frame",
                        raw_mode,
                        f"Grid Distance ({fr.name})",
                        {"frame_name": fr.name, "src": src_lbl, "dst": dst_lbl, "distance_steps": dist},
                    )

        return None

    @staticmethod
    def _parse_scaling_word(word_or_phrase: str) -> float | None:
        import re

        low = word_or_phrase.strip().lower()
        table = {
            "double": 2.0, "doubles": 2.0, "doubled": 2.0, "doubling": 2.0,
            "triple": 3.0, "triples": 3.0, "tripled": 3.0, "tripling": 3.0,
            "quadruple": 4.0, "quadruples": 4.0, "quadrupled": 4.0, "quadrupling": 4.0,
            "halve": 0.5, "halves": 0.5, "halved": 0.5, "halving": 0.5, "half": 0.5,
            "quarter": 0.25, "quarters": 0.25, "quartered": 0.25, "quartering": 0.25,
        }
        if low in table:
            return table[low]
        m_num = re.search(r"(\d+(?:\.\d+)?)\s*(?:x|times|fold)\b", low)
        if m_num:
            val = float(m_num.group(1))
            if val > 0:
                return val
        return None

    def _try_continuous_manifold_teach(self, text: str, raw_mode: bool) -> ChatTurnResult | None:
        """Bind a quantitative scaling observation directly onto a log-scale phase manifold (0 LLM, 0 SymPy)."""
        import re

        if text.strip().endswith("?"):
            return None
        body = re.sub(
            r"^\s*(?:please\s+)?(?:remember|learn|note)\s+(?:that\s+)?",
            "",
            text.strip(),
            flags=re.IGNORECASE,
        ).strip().rstrip(".")
        if body == text.strip().rstrip("."):
            return None  # Require explicit teaching imperative

        # e.g. "doubling distance reduces gravity by 4x" / "tripling velocity increases kinetic energy by 9x"
        m = re.match(
            r"^(doubling|tripling|quadrupling|halving)\s+([a-z][a-z0-9_ ]{1,32}?)\s+"
            r"(increases?|raises?|multiplies?|scales?|reduces?|decreases?|drops?|divides?)\s+"
            r"([a-z][a-z0-9_ ]{1,32}?)\s+by\s+(\d+(?:\.\d+)?)\s*(?:x|times|fold)$",
            body,
            flags=re.IGNORECASE,
        )
        if not m:
            return None
        in_mult = self._parse_scaling_word(m.group(1))
        in_var = _slugify(m.group(2))
        dir_verb = m.group(3).lower()
        out_var = _slugify(m.group(4))
        factor = float(m.group(5))
        if not in_mult or not in_var or not out_var or factor <= 0 or in_var == out_var:
            return None
        is_down = dir_verb.startswith(("reduc", "decreas", "drop", "divid"))
        out_mult = (1.0 / factor) if is_down else factor

        # Compute exact log-phase slope α = Δlog(out) / Δlog(in) purely on ContinuousPhaseAxis!
        ax = ContinuousPhaseAxis(scale="log")
        du_in = ax.measure_delta_coord(ax.encode(1.0), ax.encode(in_mult))
        du_out = ax.measure_delta_coord(ax.encode(1.0), ax.encode(out_mult))
        if abs(du_in) < 1e-8:
            return None
        alpha = round(du_out / du_in, 4)
        mf_name = f"log_scaling_{out_var}_{in_var}"
        mf = CoupledPhaseManifold(
            name=mf_name,
            kind="log_power_law",
            variables=[out_var, in_var],
            coeffs=[1.0, -alpha],
            constant=0.0,
            residual_rmse=0.0,
            observations_used=2,
            domain_hint="taught_scaling",
        )
        self.continuous_manifolds.add(mf)
        self.continuous_manifolds.save_to_store(self.brain.store)
        reply = (
            f"[Continuous Log-Scale Phase Manifold '{mf_name}' · 0 LLM, 0 SymPy] "
            f"Learned scaling law {mf.render_law()} "
            f"(Δlog({out_var})/Δlog({in_var}) = {alpha:g})."
        )
        return self._answer(
            text,
            reply,
            "continuous_phase_manifold",
            raw_mode,
            f"Log-Phase Manifold Bound (slope={alpha:g})",
            {"manifold": mf.to_dict()},
        )

    def _try_continuous_manifold_query(self, text: str, raw_mode: bool) -> ChatTurnResult | None:
        """Evaluate forward OR bidirectional inverse counterfactual scaling via continuous log-phase rings."""
        import math
        import re

        if not self.continuous_manifolds.manifolds:
            return None
        clean = text.strip().rstrip("?!.")
        low = clean.lower()

        # Must contain an explicit quantitative scaling cue (prevents colliding with qualitative causal queries!)
        if not re.search(
            r"\b(?:doubl\w*|tripl\w*|quadrupl\w*|halv\w*|quarter\w*|\d+(?:\.\d+)?\s*(?:x|times|fold))\b",
            low,
        ):
            return None

        # Split into target part & intervention condition around "if" / "when"
        m_split = re.search(r"\b(?:if|when)\s+(.+)$", low)
        if not m_split:
            return None
        prefix = low[: m_split.start()]
        cond_str = m_split.group(1)

        # Match candidate manifolds whose variables appear in prefix (target) AND cond_str (interventions)
        best_match: tuple[int, CoupledPhaseManifold, str, dict[str, float]] | None = None
        for mf in self.continuous_manifolds.manifolds.values():
            if mf.kind != "log_power_law":
                continue
            # Match target variable in prefix (longest variable name match wins)
            target_var: str | None = None
            for v in sorted(mf.variables, key=len, reverse=True):
                v_pat = re.escape(v.replace("_", " "))
                if re.search(rf"\b{v_pat}\b", prefix):
                    target_var = v
                    break
            if target_var is None:
                continue

            # Parse every quantitative intervention on other variables in cond_str
            interventions: dict[str, float] = {}
            clauses = re.split(r"\s+and\s+|,\s*", cond_str)
            for cl in clauses:
                cl_s = cl.strip()
                if not cl_s:
                    continue
                if re.search(r"\b(?:stays?\s+constant|remains?\s+(?:constant|fixed|unchanged)|is\s+constant)\b", cl_s):
                    continue
                matched_v: str | None = None
                for v in sorted(mf.variables, key=len, reverse=True):
                    if v == target_var:
                        continue
                    v_pat = re.escape(v.replace("_", " "))
                    if re.search(rf"\b{v_pat}\b", cl_s):
                        matched_v = v
                        break
                if matched_v is None:
                    continue
                # Extract multiplier word or numeric factor
                m_w = re.search(
                    r"\b(doubles?|triples?|quadruples?|halves?|quarters?|doubled|tripled|quadrupled|halved|"
                    r"doubling|tripling|quadrupling|halving|\d+(?:\.\d+)?\s*(?:x|times|fold))\b",
                    cl_s,
                )
                if not m_w:
                    continue
                mult = self._parse_scaling_word(m_w.group(1))
                if mult is None:
                    continue
                if re.search(r"\b(?:reduc\w*|decreas\w*|drop\w*|divid\w*)\b", cl_s) and mult > 1.0:
                    mult = 1.0 / mult
                interventions[matched_v] = mult

            if interventions:
                score = len(interventions) * 10 + len(mf.variables)
                if best_match is None or score > best_match[0]:
                    best_match = (score, mf, target_var, interventions)

        if best_match is None:
            return None

        _, mf, target_var, interventions = best_match
        ratio = mf.predict_scaling_ratio(target_var, interventions)
        delta_log = math.log(ratio) if ratio > 0 else 0.0
        # Nice reciprocal annotation when ratio < 1 (e.g., 0.111x = 1/9x)
        recip_txt = ""
        if 0.0 < ratio < 0.99:
            inv = 1.0 / ratio
            if abs(inv - round(inv)) < 0.02:
                recip_txt = f" (1/{round(inv)}×)"
        int_desc = ", ".join(f"{k.replace('_', ' ')} × {v:g}" for k, v in interventions.items())
        direction_mode = "forward" if target_var == mf.variables[0] else "bidirectional inverse"
        reply = (
            f"[Continuous Log-Scale Phase Manifold '{mf.name}' · {direction_mode} phase shift, 0 LLM, 0 SymPy] "
            f"Under ({int_desc}), '{target_var.replace('_', ' ')}' scales by {ratio:.4g}×{recip_txt} "
            f"(Δlog = {delta_log:+.3f}; law: {mf.render_law(target_var)})."
        )
        return self._answer(
            text,
            reply,
            "continuous_phase_manifold",
            raw_mode,
            f"Log-Phase Scaling ({mf.name}, {direction_mode})",
            {
                "manifold": mf.name,
                "mode": direction_mode,
                "target_var": target_var,
                "interventions_ratio": interventions,
                "predicted_ratio": round(float(ratio), 6),
                "delta_log": round(float(delta_log), 6),
                "law": mf.render_law(target_var),
            },
        )

    def _try_nested_proposition_teach(self, text: str, raw_mode: bool) -> ChatTurnResult | None:
        """Bind multi-clause conditional/epistemic/rule sentences into Stage 4 Nested EventFrames (0 LLM)."""
        import re

        if text.strip().endswith("?"):
            return None
        low = text.strip().lower()
        # Require explicit teaching prefix OR a higher-order subordinator (if/when/until/unless/because/that)
        has_teach_prefix = bool(re.match(r"^(?:please\s+)?(?:remember|learn|note)\s+(?:that\s+)?", low))
        has_subord = bool(
            re.search(
                rf"\b(?:if\s+.+(?:,|then)|when|until|unless|because|although|"
                rf"(?:{EPISTEMIC_THAT_VERBS_PATTERN})\s+that)\b",
                low,
            )
        )
        if not (has_teach_prefix and has_subord):
            return None

        props = extract_nested_propositions(text, grammar=self.grammar)
        if not props:
            return None
        added = self.nested_store.add(props)
        self.nested_store.save_to_store(self.brain.store)
        rendered = "; ".join(p.render() for p in props)
        unbind_checks = [p.verify_sdr_unbinding(self.nested_store.role_table) for p in props]
        reply = (
            f"[Stage 4 Nested EventFrame · 65k-bit Role Binding, 0 LLM] Bound +{added} nested proposition(s): "
            f"{rendered}."
        )
        return self._answer(
            text,
            reply,
            "nested_proposition",
            raw_mode,
            f"Nested EventFrame Bound (+{added})",
            {
                "propositions": [p.to_dict() for p in props],
                "sdr_unbinding": unbind_checks,
            },
        )

    def _try_nested_proposition_query(self, text: str, raw_mode: bool) -> ChatTurnResult | None:
        """Evaluate conditional forward-chaining, UNLESS guards, WHEN/UNTIL, and THAT unbinding (0 LLM)."""
        import re

        if not self.nested_store.propositions:
            return None
        clean = text.strip().rstrip("?!.")
        low = clean.lower()

        # 1. Conditional query: "What happens if X [and Y]?"
        m_if = re.search(r"\bif\s+(.+)$", clean, flags=re.IGNORECASE)
        if m_if and any(w in low for w in ("what", "happen", "occur", "result", "does", "will")):
            cond_body = m_if.group(1).strip()
            cond_part, ctx_part = cond_body, ""
            if " and " in cond_body.lower():
                parts = re.split(r"\s+and\s+", cond_body, maxsplit=1, flags=re.IGNORECASE)
                cond_part, ctx_part = parts[0].strip(), parts[1].strip()
            res = self.nested_store.forward_chain_if(
                cond_part,
                active_context_text=ctx_part,
                grammar=self.grammar,
            )
            if res["found"]:
                if res["suppressed"]:
                    reply = (
                        f"[Stage 4 Nested EventFrame · UNLESS Guard Active, 0 LLM] "
                        f"Effect suppressed because [{res['blocked_by']}] holds."
                    )
                else:
                    steps_str = " ⇒ ".join(
                        [res["chain"][0]["condition"], *[c["effect"] for c in res["chain"]]]
                    )
                    unless_notes = [c["unless"] for c in res["chain"] if c.get("unless")]
                    caveat = f" (unless [{'; '.join(unless_notes)}])" if unless_notes else ""
                    reply = (
                        f"[Stage 4 Nested EventFrame · {res['hops']}-Hop Forward Chain, 0 LLM] "
                        f"{steps_str}{caveat}."
                    )
                return self._answer(
                    text,
                    reply,
                    "nested_proposition",
                    raw_mode,
                    f"Nested Conditional ({res['hops']} hop)",
                    {"nested_eval": res},
                )

        # 2. Epistemic THAT content unbinding: "What did Galileo prove?" / "What did Copernicus propose?"
        m_that = re.match(
            rf"^(?:what\s+(?:did|does|do)\s+(.+?)\s+({EPISTEMIC_THAT_QUERY_VERBS_PATTERN}))\b",
            low,
        )
        if m_that:
            ans = self.nested_store.query_epistemic_content(
                f"{m_that.group(1)} {m_that.group(2)}",
                action_hint=m_that.group(2),
            )
            if ans is not None:
                reply = (
                    f"[Stage 4 Nested EventFrame · Unbound THAT Content, 0 LLM] "
                    f"{ans['outer']} THAT [{ans['content']}]."
                )
                return self._answer(
                    text,
                    reply,
                    "nested_proposition",
                    raw_mode,
                    "Nested Epistemic Unbinding",
                    {"nested_content": ans},
                )

        # 3. Mechanism WHEN / UNTIL unbinding: "When does recursion happen?" / "What stops recursion?"
        if re.match(r"^(?:when\b|why\b|until\s+when\b|what\s+stops?\b)", low):
            ans_w = self.nested_store.query_when_until(clean)
            if ans_w is not None:
                if low.startswith(("until", "what stop")) and ans_w.get("guard"):
                    reply = (
                        f"[Stage 4 Nested EventFrame · Unbound {ans_w['guard_kind']} Guard, 0 LLM] "
                        f"[{ans_w['outer']}] {ans_w['guard_kind']} [{ans_w['guard']}]."
                    )
                else:
                    guard_txt = f" {ans_w['guard_kind']} [{ans_w['guard']}]" if ans_w.get("guard") else ""
                    reply = (
                        f"[Stage 4 Nested EventFrame · Unbound {ans_w['relation']}, 0 LLM] "
                        f"[{ans_w['outer']}] {ans_w['relation']} [{ans_w['inner']}]{guard_txt}."
                    )
                return self._answer(
                    text,
                    reply,
                    "nested_proposition",
                    raw_mode,
                    f"Nested {ans_w['relation']} Unbinding",
                    {"nested_when": ans_w},
                )

        return None

    def _try_cross_domain_compare(
        self,
        text: str,
        raw_mode: bool,
        stm: WorkingMemory,
    ) -> ChatTurnResult | None:
        """Intersect two concepts across all 4 cortical layers (0 LLM, 0 SymPy, 0 SQLite)."""
        pair = extract_comparison_pair(text)
        if pair is None:
            return None
        raw_a, raw_b = pair
        cmp = compare_concepts_multilayer(
            self.brain.store,
            raw_a,
            raw_b,
            entity_schemas=self.entity_schemas,
            nested_store=self.nested_store,
            grid_memory=self.grid_memory,
            continuous_manifolds=self.continuous_manifolds,
            grammar=self.grammar,
        )
        if not cmp.has_findings:
            return None
        if cmp.cid_a:
            stm.excite(cmp.cid_a, cause=1.0)
        if cmp.cid_b:
            stm.excite(cmp.cid_b, cause=1.0)
        if cmp.cid_a and cmp.cid_b:
            stm.focus = None
        if cmp.shared_grid_frame is not None:
            self.brain.set_grid_context(
                cmp.shared_grid_frame["src"],
                cmp.shared_grid_frame["dst"],
            )
        return self._answer(
            text,
            cmp.render_summary(),
            "cross_domain_compare",
            raw_mode,
            f"Cross-Domain Comparison ({', '.join(cmp.active_layers)}, 0 LLM)",
            {"comparison": cmp.to_dict()},
        )

    def _teach(self, text: str, percept: Percept, raw_mode: bool) -> ChatTurnResult:
        """One-shot learning, with contradictions quarantined instead of overwriting memory."""
        stm = self.working_memory
        read = self.brain.read_paragraph(text, doc_id=f"chat_turn_{self.turn_count}")
        if read.contradictions_quarantined:
            q = read.contradictions_quarantined[0]
            self._attend(q["source"])
            reply = (
                f"Hold on — that contradicts my verified memory! I already know "
                f"{q['source']} {q['existing_relation']} ({q['existing_polarity']:+d}) {q['target']}, "
                f"whereas your message claims {q['incoming_relation']} ({q['incoming_polarity']:+d}). "
                "I quarantined this claim instead of overwriting my LTM."
            )
            return self._answer(
                text, reply, "contradiction_blocked", raw_mode, "Contradiction Quarantined", {"quarantined": q}
            )

        edges = [*read.edges_committed, *read.edges_reinforced]
        if percept.topic and percept.fact:
            cid, fact = percept.topic.concept or _slugify(percept.topic.phrase), percept.fact
        elif edges:
            cid, fact = edges[0]["source"], text
        elif self.brain.recognize(text) is not None:  # not a lesson but a description of something known
            return self._recall(text, Percept("clue"), raw_mode, auto_learn_unknowns=False, auto_learn_turns=0)
        else:
            reply = (
                "I couldn't tell which concept that is about, so I stored nothing. "
                "Try 'Remember that <concept> is ...' or '<cause> increases <effect>'."
            )
            trace = {"status": "nothing_to_store"}
            return self._answer(text, reply, "honest_unknown", raw_mode, "Nothing Stored", trace)
        store = self.brain.store
        known = cid in store
        with store.transaction():
            self.brain.start_episode(mode="train", target_name=cid)
            self.brain.step_text("define", fact)
            self.brain.end_episode()
            store.upsert(
                cid, facts={"define": fact}, description=fact if not known else None,
                **({} if known and not edges else {"family": "chat_learned", "is_novel": True}),
            )
        stm.excite(cid, effect=1.0)
        self._attend(cid)
        for edge in edges:
            stm.excite(edge["source"], cause=0.8)
            stm.excite(edge["target"], effect=0.8)

        self.facts_taught_since_sleep += 1
        links = ", ".join(
            f"{e['source']} --[{e['relation']}, {e['polarity']:+d}]--> {e['target']}" for e in edges
        )
        schema_note = ""
        schema_trace: dict[str, Any] | None = None
        if self.entity_schemas is not None:
            sc, missing = self.entity_schemas.missing_expected_slots(store, cid, top_k=5)
            if sc is not None:
                miss_names = [r.replace("_", " ") for r, _ in missing]
                schema_trace = {
                    "schema_id": sc.schema_id,
                    "schema_name": sc.name,
                    "missing_expected_slots": [r for r, _ in missing],
                }
                if miss_names:
                    schema_note = (
                        f" Matched Level-2 Schema '{sc.name}' — expected slots I can explore next: "
                        + ", ".join(miss_names)
                        + "."
                    )
        reply = (
            f"Got it — committed to Monty's Long-Term Memory in 1 shot under '{cid}'"
            + (f" with causal link(s): {links}." if links else ".")
            + schema_note
        )
        trace = {
            "concept_id": cid, "stored_fact": fact,
            "causal_edges_committed": read.edges_committed, "causal_edges_reinforced": read.edges_reinforced,
            **({"entity_schema": schema_trace} if schema_trace is not None else {}),
        }
        note = f"1-Shot Learned ({len(read.edges_committed)} edges)"
        return self._answer(text, reply, "one_shot_teach", raw_mode, note, trace)

    def _check_law(self, claim: str, raw_mode: bool) -> ChatTurnResult | None:
        """Test a claim against the physical law whose stored perturbations are closest to it."""
        brain = self.brain
        roles = [r for r in (PERTURBATION_UP_ROLE, PERTURBATION_DOWN_ROLE) if r in brain.store.roles]
        if not roles:
            return None
        vec, words = self.bridge.embed([claim])[0], {t.text for t in tokenize(claim)}
        hits = [
            (h.score + _NAMED_LAW * bool(words & set(h.concept_id.split("_"))), role, h.concept_id)
            for role in roles for h in brain.store.search(vec, top_k=8, role=role)
        ]
        score, role, law = max(hits, default=(0.0, "", ""))
        if score < _LAW_SIMILARITY[self.bridge.config.is_offline]:
            return None
        poke = brain.check_claim(law, role, claim)
        self._attend(law)
        stored = f" Verified memory: {poke['stored_fact']}" if poke["stored_fact"] else ""
        reply = f"[{poke['verdict']}] on {law}.{poke['role']}: {poke['explanation']}{stored}"
        note = f"{poke['verdict']} (plane={poke['tactile_plane_margin']})"
        return self._answer(claim, reply, "tactile_check", raw_mode, note, poke)

    # ------------------------------------------------------------------
    # Concept memory: recall, Socratic clarification, honest unknowns
    # ------------------------------------------------------------------
    def _attend(self, cid: str) -> None:
        """Bring a concept into focus, on the side of cause or effect where it already is active."""
        stm = self.working_memory
        stm.excite(cid, **{"cause" if cid in stm.cause else "effect": 1.0})
        stm.focus = cid

    def _asked_concept(self, text: str, percept: Percept) -> str | None:
        """The concept a question names, if it asks about nothing else."""
        slots = [s for s in (percept.topic, *percept.causes, percept.effect) if s]
        recalled = next((s.concept for s in slots if s.recalled), None)
        if recalled or percept.action == "clue":
            return recalled
        if (
            percept.action == "recall"
            and percept.topic is not None
            and percept.topic.concept is not None
            and not percept.causes
            and percept.effect is None
            and percept.confidence >= _SURE_QUESTION
        ):
            return percept.topic.concept
        named = self.brain.named_concept(text)
        if named is not None:
            return named
        # Everyday words are not mentions, so check whether the end of the question is a name.
        column, tokens = intent_column(), tokenize(text)
        while tokens and not tokens[-1].text[0].isalnum():
            tokens.pop()
        for start in range(max(1, len(tokens) - 6), len(tokens)):
            cid = self.brain.lookup([t.text for t in tokens[start:]])
            if cid is None or not all(column.knows(t.text) for t in tokens[:start]):
                continue

            def as_name(_: list[Token], first: int = start, cid: str = cid) -> list[Mention]:
                return [Mention(first, len(tokens) - 1, cid, cid)]

            reading = column.read(text, as_name, WorkingMemory())
            if reading.action == "recall" and reading.topic and reading.confidence >= _SURE_QUESTION:
                return cid
        return None

    def _facts(self, cid: str) -> dict[str, str]:
        """What is stored about a concept, including its place in the causal graph."""
        record = self.brain.store.get(cid)
        assert record is not None
        facts = dict(record.facts)
        if not facts and record.description:
            facts["define"] = record.description
        causes = [f"{e.source} ({e.polarity:+d})" for e in self.brain.edges_to(cid)]
        effects = [f"{e.target} ({e.polarity:+d})" for e in self.brain.edges_from(cid)]
        if causes:
            facts["driven by"] = ", ".join(causes[:_SHOWN_LINKS])
        if effects:
            facts["drives"] = ", ".join(effects[:_SHOWN_LINKS])
        return facts

    def _family(self, cid: str) -> str:
        record = self.brain.store.get(cid)
        return record.family if record and record.family else "causal graph"

    def _typed_facts_of(
        self, cid: str, *, max_rels: int = 6, max_targets: int = 3
    ) -> list[dict[str, Any]]:
        """Read bidirectional (out + in) native mmap typed relations + calibrated evidence (0 LLM)."""
        store = self.brain.store
        if not store.typed_relations():
            return []
        entries: list[dict[str, Any]] = []

        def _collect(direction: Literal["out", "in"], limit_rels: int, *, skip_induced: bool = False) -> None:
            rels = store.typed_relations_of(cid, direction=direction)
            added = 0
            for rel_label, _count in rels:
                if skip_induced and rel_label.startswith("induced:"):
                    continue
                if added >= limit_rels:
                    break
                hits = store.step_typed(cid, rel_label, direction=direction, top_k=max_targets)
                if not hits:
                    continue
                targets = []
                for other, score, _sup in hits:
                    src_c, dst_c = (cid, other) if direction == "out" else (other, cid)
                    ev = store.evidence_of(src_c, rel_label, dst_c, limit=1)
                    if ev is not None:
                        summary, mentions = ev
                        m0 = mentions[0] if mentions else None
                        targets.append(
                            {
                                "concept": other,
                                "confidence": round(float(summary.confidence), 3),
                                "independent_pages": int(summary.independent_pages),
                                "channels": list(summary.channels),
                                "low_confidence": bool(summary.low_confidence),
                                "snippet": m0.snippet if m0 else "",
                                "page_id": int(m0.page_id) if m0 else None,
                            }
                        )
                    else:
                        targets.append(
                            {
                                "concept": other,
                                "confidence": round(float(score), 3),
                                "independent_pages": 1,
                                "channels": [],
                                "low_confidence": False,
                                "snippet": "",
                                "page_id": None,
                            }
                        )
                if direction == "in":
                    targets = [t for t in targets if not t["low_confidence"]]
                if targets:
                    label_disp = rel_label if direction == "out" else f"{rel_label} (incoming)"
                    entries.append({"relation": label_disp, "direction": direction, "targets": targets})
                    added += 1

        _collect("out", max_rels, skip_induced=False)
        _collect("in", 3, skip_induced=True)
        return entries

    def _try_event_frame_lookup(
        self, text: str, percept: Percept, raw_mode: bool, *, polar_verify: bool = False
    ) -> ChatTurnResult | None:
        """Query native Stage 3 mmap EventFrameStore via O(1) entity posting lists (0 LLM)."""
        ef_store = self.brain.store.event_frames
        if ef_store is None or ef_store.num_instances == 0:
            return None

        tokens = tokenize(text)
        mentions = self._cortical_mentions(text, tokens)
        candidates: list[str] = []
        mention_spans: dict[str, tuple[int, int]] = {}
        for m in mentions:
            if m.concept and m.concept not in candidates:
                candidates.append(m.concept)
                mention_spans[m.concept] = (m.first, m.last)
        for slot in (percept.topic, percept.effect, *percept.causes):
            if slot and slot.concept and slot.concept not in candidates:
                candidates.append(slot.concept)
        if not candidates:
            return None

        # Parse question structure with Level-1 learned grammar (0 rules)
        q_action_stems: set[str] = set()
        q_content_stems: set[str] = set()
        q_upos: list[str] | None = None
        if self.grammar is not None:
            orig_forms = [text[t.start : t.end] for t in tokens]
            q_upos = self.grammar.predict_upos(orig_forms)
            _, _, q_clauses = self.grammar.parse_tokens(orig_forms)
            _interrog_cop = {
                "what", "who", "whom", "which", "where", "when", "why", "how",
                "be", "is", "are", "was", "were", "been", "being", "do", "does", "did",
            }
            for cl in q_clauses:
                surf = orig_forms[cl.predicate_idx].lower() if 0 <= cl.predicate_idx < len(orig_forms) else ""
                if cl.predicate_stem and surf not in _interrog_cop:
                    q_action_stems.add(cl.predicate_stem)
            for t, u in zip(tokens, q_upos):
                if not t.text or not t.text[0].isalnum():
                    continue
                st = _simple_stem(t.text)
                if u == "VERB" and len(st) >= 3:
                    q_action_stems.add(st)
                if u in {"NOUN", "PROPN", "ADJ", "VERB"} and len(st) >= 3:
                    q_content_stems.add(st)
        else:
            for t in tokens:
                if t.text and t.text[0].isalnum() and len(t.text) >= 3:
                    q_content_stems.add(_simple_stem(t.text))

        # Remove entity-name words, interrogatives, and bare copula "be" from action stems so
        # attribute questions ("Who is the president of Mars?", "How tall is the Eiffel Tower?")
        # must match the asked attribute ("president", "tall") rather than any generic "X be Y" frame.
        entity_stems = {_simple_stem(p) for cid in candidates for p in cid.split("_") if len(p) >= 3}
        q_action_stems -= entity_stems
        q_action_stems -= {"what", "who", "whom", "which", "where", "when", "why", "how", "be", "is", "are", "was", "were"}
        extra_stems = q_content_stems - entity_stems - {"what", "who", "whom", "which", "where", "when", "why", "how", "be"}
        # Simple entity-only lookup ("Who is Marie Curie?", "What is a joke?") has no extra action/modifiers
        if not q_action_stems and not (extra_stems and (len(extra_stems) >= 2 or len(candidates) >= 2)):
            return None

        # Detect polar yes/no verification natively from learned sentence-initial AUX
        is_polar_q = polar_verify or (q_upos is not None and bool(q_upos) and q_upos[0] == "AUX")
        all_frame_query_stems = q_action_stems | extra_stems

        # Gather candidate EventInstance IDs in O(1) via mmap entity posting lists,
        # prioritizing the most specific (fewest postings) entity first.
        posting_counts = {c: len(ef_store.instances_by_entity(c)) for c in candidates[:4]}
        sorted_cands = sorted(candidates[:4], key=lambda c: posting_counts[c])

        # Identify specific anchor entities (PROPN or non-hub concepts with < 500 postings)
        # so multi-entity queries stay faithful to the user's anchor (e.g. Sweden vs Byzantium!).
        specific_anchors: list[str] = []
        for c in sorted_cands:
            is_propn = False
            if q_upos is not None and c in mention_spans:
                lo_i, hi_i = mention_spans[c]
                is_propn = any(q_upos[k] == "PROPN" for k in range(lo_i, min(hi_i + 1, len(q_upos))))
            if is_propn or (0 < posting_counts[c] < 500):
                specific_anchors.append(c)
        if not specific_anchors and sorted_cands:
            specific_anchors = [sorted_cands[0]]

        inst_ids: list[int] = []
        seen_ids: set[int] = set()
        for cid in sorted_cands[:3]:
            for iid in ef_store.instances_by_entity(cid)[:400]:
                if iid not in seen_ids:
                    seen_ids.add(iid)
                    inst_ids.append(iid)
        if not inst_ids:
            return None

        cand_set = set(candidates)
        first_low = tokens[0].text if tokens else ""
        # Detect whether question specifically queries AGENT (who) or TIME/PLACE (when/where)
        ask_time_place = any(t.text in {"when", "where"} for t in tokens[:5])
        ask_agent = any(t.text in {"who", "whom"} for t in tokens[:6])

        best_score = 0.0
        best_pack: tuple[int, str, Any, bool, int] | None = None
        for iid in inst_ids:
            inst = ef_store.get_instance(iid)
            f_rec = ef_store.frame_record(inst.frame_id)
            f_label = f_rec.label if f_rec is not None else ""

            # STRICT CLEAN-BRAIN INVARIANT: score ONLY from structured integer role bindings
            # (frame_label, AGENT, PATIENT, OBLIQUE, TOPIC, TIME, PLACE, POLARITY) — NEVER
            # inspect or word-match inst.evidence!
            frame_hit = bool(
                f_label
                and (
                    f_label in all_frame_query_stems
                    or (
                        len(f_label) >= 4
                        and any(
                            f_label.startswith(s) or s.startswith(f_label)
                            for s in all_frame_query_stems
                            if len(s) >= 4
                        )
                    )
                )
            )
            bound_ents = {e for ents in inst.role_fillers.values() for e in ents}
            # Extract stems strictly from structured bound role fillers + time/place slots
            role_texts: list[str] = [e.replace("_", " ") for e in bound_ents]
            if inst.time:
                role_texts.append(inst.time)
            if inst.place:
                role_texts.append(inst.place)
            role_stems = {
                _simple_stem(w)
                for txt in role_texts
                for w in txt.split()
                if w and any(ch.isalpha() for ch in w)
            }
            extra_hits = len(extra_stems & role_stems)

            # Anchor-faithfulness gate strictly against structured bound entities & role stems
            anchors_ok = True
            for anc in specific_anchors[:2]:
                if anc in bound_ents:
                    continue
                anc_parts = [_simple_stem(p) for p in anc.split("_") if len(p) >= 3]
                if not anc_parts or not any(p in role_stems for p in anc_parts):
                    anchors_ok = False
                    break
            if not anchors_ok:
                continue

            ent_overlap = len(cand_set & bound_ents)
            stem_ent_overlap = sum(
                1 for cid in cand_set if any(_simple_stem(p) in role_stems for p in cid.split("_") if len(p) >= 3)
            )
            eff_ent_overlap = max(ent_overlap, stem_ent_overlap)

            # Strict precision gate: require either a verb/frame hit OR structured modifier + multi-concept match
            if not frame_hit and not (extra_hits >= 2 or (extra_hits >= 1 and eff_ent_overlap >= 2)):
                continue

            score = 0.0
            if frame_hit:
                score += 3.5
            score += 2.0 * extra_hits
            score += 1.6 * eff_ent_overlap

            # Role-readiness bonus
            agents = inst.role_fillers.get(ROLE_ID_AGENT, ())
            patients = inst.role_fillers.get(ROLE_ID_PATIENT, ())
            if ask_agent and agents and not all(a in cand_set for a in agents):
                score += 1.2
            if ask_time_place and (inst.time or inst.place):
                score += 1.2
            if not ask_agent and (agents or patients):
                score += 0.4

            if score > best_score:
                best_score = score
                best_pack = (iid, f_label, inst, frame_hit, extra_hits)

        if best_pack is None or best_score < 3.6:
            return None

        iid, f_label, inst, frame_hit, extra_hits = best_pack
        agents = [a.replace("_", " ") for a in inst.role_fillers.get(ROLE_ID_AGENT, ()) if a]
        patients = [p.replace("_", " ") for p in inst.role_fillers.get(ROLE_ID_PATIENT, ()) if p]
        obliques = [o.replace("_", " ") for o in inst.role_fillers.get(ROLE_ID_OBLIQUE, ()) if o]
        negated = "NEGATED" in inst.role_fillers.get(ROLE_ID_POLARITY, ())

        # Verify 65,536-bit Stage 3 RolePermutationTable round-trip on the winning structured bindings
        sdr_containment = 0.0
        rb = self.brain.store.role_binding
        if rb is not None:
            fillers_sdr = [(ROLE_ID_ACTION, encode_phrase_sdr(f_label or "event", sdr_bits=rb.sdr_bits))]
            if agents:
                fillers_sdr.append((ROLE_ID_AGENT, encode_phrase_sdr(agents[0], sdr_bits=rb.sdr_bits)))
            if patients:
                fillers_sdr.append((ROLE_ID_PATIENT, encode_phrase_sdr(patients[0], sdr_bits=rb.sdr_bits)))
            bound_sdr = rb.compose_event_sdr(fillers_sdr)
            if agents:
                sdr_containment = rb.containment(
                    encode_phrase_sdr(agents[0], sdr_bits=rb.sdr_bits),
                    rb.unbind(ROLE_ID_AGENT, bound_sdr),
                )
            elif patients:
                sdr_containment = rb.containment(
                    encode_phrase_sdr(patients[0], sdr_bits=rb.sdr_bits),
                    rb.unbind(ROLE_ID_PATIENT, bound_sdr),
                )

        # Render strictly from structured bindings — using Monty's own 0-LLM Learned
        # Cortical Broca generator + closed Broca↔Wernicke 65k-SDR verification when available!
        # NEVER quote raw inst.evidence; any binding error fails visibly.
        slot_parts: list[str] = []
        if agents:
            slot_parts.append(f"AGENT={agents[0]}")
        slot_parts.append(f"ACTION={f_label or 'event'}")
        if patients:
            slot_parts.append(f"PATIENT={patients[0]}")
        if inst.time:
            slot_parts.append(f"TIME={inst.time}")
        if inst.place:
            slot_parts.append(f"PLACE={inst.place}")
        if negated:
            slot_parts.append("POLARITY=NEGATED")
        struct_summary = " · ".join(slot_parts)
        prov_ref = inst.evidence if (inst.evidence and inst.evidence.startswith("wiki:")) else f"event:{iid}"

        broca_ver: dict[str, Any] | None = None
        spoken_text = struct_summary
        if self.broca is not None and f_label:
            def _prefer_surface(vals: list[str]) -> str:
                if not vals:
                    return ""
                cased = [v for v in vals if any(ch.isupper() for ch in v)]
                return cased[0] if cased else vals[0]

            b_frame = BrocaFrame(
                action=f_label,
                agent=_prefer_surface(agents),
                patient=_prefer_surface(patients),
                time=inst.time or "",
                place=inst.place or "",
                polarity=-1 if negated else 1,
                dialogue_act="DENY" if negated else "ASSERT",
                voice="active",
                tense="Past",
            )
            b_out = self.broca.generate(
                b_frame,
                wernicke=self.grammar,
                role_table=rb,
                closed_loop=self.grammar is not None,
            )
            if b_out.text:
                spoken_text = b_out.text
                broca_ver = {
                    "plan_used": b_out.plan_used,
                    "attempts": b_out.attempt_count,
                    "repaired": b_out.repaired,
                    "verified": b_out.verified,
                    "containment": b_out.sdr_containment,
                    "polarity_matched": b_out.polarity_matched,
                }

        if is_polar_q:
            verdict_str = "No (NEGATED)" if negated else "Yes (SUPPORTED)"
            reply = f"[Stage 3 Event · {verdict_str}] {spoken_text} ({struct_summary}; ref: {prov_ref})"
        else:
            reply = f"[Stage 3 Event · {f_label or 'fact'}] {spoken_text} ({struct_summary}; ref: {prov_ref})"
        focus_cid = specific_anchors[0] if specific_anchors else candidates[0]
        self._socratic_roles = set()
        self._attend(focus_cid)
        self.working_memory.last = Percept("recall", topic=Slot(focus_cid, focus_cid))
        trace = {
            "event_instance_id": iid,
            "frame": f_label,
            "agents": agents,
            "patients": patients,
            "obliques": obliques,
            "time": inst.time,
            "place": inst.place,
            "negated": negated,
            "polar_verify": is_polar_q,
            "provenance_ref": prov_ref,
            "sdr_containment": round(sdr_containment, 4),
            "score": round(best_score, 3),
            "frame_hit": frame_hit,
            "extra_stem_hits": extra_hits,
            "query_first": first_low,
            **({"broca_verification": broca_ver} if broca_ver is not None else {}),
        }
        note = f"Stage 3 EventFrame #{iid} ({f_label}, score={best_score:.2f}, 65k-SDR={sdr_containment:.2f})"
        return self._answer(text, reply, "event_frame_lookup", raw_mode, note, trace)

    def _try_graph_set_lookup(
        self, text: str, percept: Percept, raw_mode: bool
    ) -> ChatTurnResult | None:
        """Reverse-synapse neighborhood & set query over native mmap incoming typed synapses (0 LLM).

        Handles both:
        - Qualified member queries (e.g. ``"second largest city in Sweden"`` -> ``gothenburg``)
        - Set/list queries (e.g. ``"List five cities in Sweden"`` -> ``stockholm, gothenburg, uppsala, ...``)
        """
        store = self.brain.store
        if not store.typed_relations():
            return None

        tokens = tokenize(text)
        upos = self._cortical_upos(text, tokens)
        mentions = self._cortical_mentions(text, tokens)
        candidates: list[str] = []
        for m in mentions:
            if m.concept and m.concept not in candidates:
                candidates.append(m.concept)
        for slot in (percept.topic, percept.effect, *percept.causes):
            if slot and slot.concept and slot.concept not in candidates:
                candidates.append(slot.concept)
        # Also recover open-class tokens immediately after ADP (e.g. lowercase "of sweden")
        if upos is not None:
            for idx, t in enumerate(tokens):
                if idx > 0 and upos[idx - 1] == "ADP" and upos[idx] in _OPEN_CLASS_UPOS:
                    w = self._strip_possessive(t.text)
                    cid_adp = self.brain.lookup([w]) if w and w[0].isalnum() else None
                    if cid_adp and cid_adp not in candidates:
                        candidates.append(cid_adp)
        if not candidates:
            return None

        # Pick the MOST SPECIFIC anchor (fewest total incoming edges >= 2 — inverse degree
        # specificity!) so e.g. 'sweden' always beats global type hubs like 'city' or 'list'.
        anchor: str | None = None
        in_rels: list[tuple[str, int]] = []
        best_in_total: int | None = None
        for cid in candidates:
            rels = [
                (r, cnt)
                for r, cnt in store.typed_relations_of(cid, direction="in")
                if not r.startswith("induced:") and cnt >= 2
            ]
            if not rels:
                continue
            tot = sum(c for _, c in rels)
            if anchor is None or (best_in_total is not None and tot < best_in_total):
                anchor = cid
                in_rels = rels
                best_in_total = tot
        if anchor is None or not in_rels:
            return None

        # Extract non-anchor open-class modifier/category stems + optional requested count (NUM)
        anchor_stems = {_simple_stem(p) for p in anchor.split("_") if len(p) >= 3}
        anchor_token_indices = {
            k for m in mentions if m.concept == anchor for k in range(m.first, m.last + 1)
        }
        mod_stems: list[str] = []
        req_count: int | None = None
        num_words = {
            "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
            "seven": 7, "eight": 8, "nine": 9, "ten": 10,
        }
        has_plural_noun = False
        for idx, t in enumerate(tokens):
            if idx in anchor_token_indices:
                continue
            w = self._strip_possessive(t.text)
            if not w or not w[0].isalnum():
                continue
            u = upos[idx] if upos is not None else ""
            if w.isdigit():
                req_count = max(2, min(12, int(w)))
                continue
            if w in num_words:
                req_count = num_words[w]
                continue
            if u in {"AUX", "PRON", "DET", "ADP", "CCONJ", "SCONJ", "PART", "PUNCT", "OTHER"}:
                continue
            if u == "VERB" and w in {"list", "name", "show", "give", "find", "know", "tell"}:
                continue
            st = _simple_stem(w)
            if len(st) < 3 or st in anchor_stems:
                continue
            if st not in mod_stems:
                mod_stems.append(st)
            if u == "NOUN" and w.endswith("s") and not w.endswith("ss"):
                has_plural_noun = True

        if not mod_stems:
            return None

        # Scan top incoming calibrated neighbors of anchor across its strongest incoming relations
        # Prioritize spatial/membership relations by member count (subdivision_name, country, location, ...)
        in_rels_sorted = sorted(in_rels, key=lambda rc: -rc[1])[:4]
        scored_members: list[tuple[int, float, str, str, str]] = []
        seen_members: set[str] = set()
        ef_store = store.event_frames

        for rel_label, _cnt in in_rels_sorted:
            hits = store.step_typed(anchor, rel_label, direction="in", top_k=45)
            for member_cid, score, _sup in hits:
                if member_cid in seen_members or member_cid == anchor:
                    continue
                seen_members.add(member_cid)
                ev = store.evidence_of(member_cid, rel_label, anchor, limit=1)
                conf = float(ev[0].confidence) if ev is not None else float(score)
                if ev is not None and ev[0].low_confidence:
                    continue
                rec = store.get(member_cid)
                desc = rec.description if rec and rec.description else ""
                # Combine structured Stage 3 role fillers + typed outgoing targets + concept lead
                struct_tokens: list[str] = []
                if ef_store is not None:
                    for eid in ef_store.instances_by_entity(member_cid)[:3]:
                        e_inst = ef_store.get_instance(eid)
                        for ents in e_inst.role_fillers.values():
                            struct_tokens.extend(e.replace("_", " ") for e in ents)
                text_pool = " ".join([desc, *struct_tokens]).strip()
                if not text_pool:
                    continue
                m_stems = {
                    _simple_stem(w)
                    for w in text_pool.split()
                    if w and any(ch.isalpha() for ch in w)
                }
                # Count how many query modifier stems match this member's stored memory
                matched_mods = sum(1 for ms in mod_stems if ms in m_stems or any(ms[:4] == s[:4] for s in m_stems if len(ms) >= 4 and len(s) >= 4))
                if matched_mods == 0:
                    continue
                scored_members.append((matched_mods, conf, member_cid, rel_label, desc or text_pool))

        if not scored_members:
            return None

        scored_members.sort(key=lambda item: (-item[0], -item[1], item[2]))
        top_hits, top_conf, top_cid, top_rel, top_desc = scored_members[0]
        second_hits = scored_members[1][0] if len(scored_members) > 1 else 0

        # Branch A: Specific qualified member (e.g. "second largest city in Sweden" -> gothenburg!)
        is_list_request = req_count is not None or has_plural_noun or (tokens and tokens[0].text == "list")
        if not is_list_request and len(mod_stems) >= 2 and top_hits >= 2 and top_hits > second_hits:
            self._socratic_roles = set()
            self._attend(top_cid)
            self.working_memory.last = Percept("recall", topic=Slot(top_cid, top_cid))
            reply = f'[Graph Member · {anchor} ← {top_rel.replace("_", " ")}] {top_cid.replace("_", " ")} (conf={top_conf:.2f}) — "{top_desc}"'
            trace = {
                "anchor": anchor,
                "relation": top_rel,
                "member": top_cid,
                "confidence": round(top_conf, 3),
                "matched_modifiers": top_hits,
                "total_modifiers": len(mod_stems),
                "description": top_desc,
            }
            return self._answer(
                text,
                reply,
                "graph_set_lookup",
                raw_mode,
                f"Graph Member ({top_cid} via {anchor} ← {top_rel})",
                trace,
            )

        # Branch B: Set / List query (e.g. "List five cities in Sweden")
        if is_list_request and len(scored_members) >= 2:
            want_n = req_count or 5
            picked = scored_members[:want_n]
            self._socratic_roles = set()
            self._attend(anchor)
            self.working_memory.last = Percept("recall", topic=Slot(anchor, anchor))
            names_str = ", ".join(f"{cid.replace('_', ' ')} ({conf:.2f})" for _, conf, cid, _, _ in picked)
            reply = f"[Graph Set · {anchor} ← {top_rel.replace('_', ' ')} ({len(picked)} shown of {len(scored_members)} matched)] {names_str}"
            trace = {
                "anchor": anchor,
                "relation": top_rel,
                "modifiers": mod_stems,
                "matches": [
                    {
                        "concept": cid,
                        "confidence": round(conf, 3),
                        "relation": rel,
                        "matched_modifiers": hits_n,
                        "description": desc[:160],
                    }
                    for hits_n, conf, cid, rel, desc in picked
                ],
            }
            return self._answer(
                text,
                reply,
                "graph_set_lookup",
                raw_mode,
                f"Graph Set ({len(picked)} members of {anchor})",
                trace,
            )

        return None

    def _match_typed_relation_query(
        self, text: str, percept: Percept
    ) -> tuple[str, str, list[dict[str, Any]]] | None:
        """0-LLM relation-targeted query against native mmap typed synapses (zero relation lists)."""
        store = self.brain.store
        if not store.typed_relations():
            return None
        tokens = tokenize(text)
        mentions = self._cortical_mentions(text, tokens)
        candidates: list[str] = []
        for m in mentions:
            if m.concept and m.concept not in candidates:
                candidates.append(m.concept)
        for slot in (percept.topic, percept.effect, *percept.causes):
            if slot and slot.concept and slot.concept not in candidates:
                candidates.append(slot.concept)
        if not candidates and self.working_memory.focus:
            candidates.append(self.working_memory.focus)
        if not candidates:
            return None

        # Use Level-1 learned UPOS column to extract content words when available (zero stopword list).
        upos = self._cortical_upos(text, tokens)
        if upos is not None:
            all_words = [
                self._strip_possessive(t.text)
                for t, u in zip(tokens, upos)
                if t.text and t.text[0].isalnum() and u in _CONTENT_QUERY_UPOS
            ]
        else:
            intent_vocab = intent_column().vocabulary
            all_words = [
                self._strip_possessive(t.text)
                for t in tokens
                if t.text and t.text[0].isalnum() and t.text[:5] not in intent_vocab
            ]
        rel_meta = {
            info["label"]: info for info in store.typed_relations().values()
        }

        best: tuple[float, str, str] | None = None
        first_tok = tokens[0].text.lower() if tokens else ""
        q_nouns: list[str] = (
            [
                self._strip_possessive(t.text)
                for t, u in zip(tokens, upos)
                if t.text and t.text[0].isalnum() and u == "NOUN" and len(t.text) >= 3
            ]
            if upos is not None
            else []
        )

        for cid in candidates:
            out_rels = store.typed_relations_of(cid, direction="out")
            if not out_rels:
                continue
            cid_parts = {p for p in cid.split("_") if p}
            q_words = [w for w in all_words if w not in cid_parts and len(w) >= 3]
            q_stems = {_simple_stem(w) for w in q_words} | {w[:5] for w in q_words}
            for rel_label, _cnt in out_rels:
                if rel_label.startswith("induced:"):
                    continue
                r_parts = [p for p in rel_label.split("_") if len(p) >= 2]
                r_stems = {_simple_stem(p) for p in r_parts} | {p[:5] for p in r_parts}
                # Also check Wikipedia-learned surface constructions stored natively on this relation!
                info = rel_meta.get(rel_label) or {}
                learned_phrases = [
                    *(info.get("constructions") or ()),
                    *(info.get("inverse_constructions") or ()),
                ]
                c_stems = {
                    _simple_stem(w)
                    for phrase in learned_phrases[:12]
                    for w in phrase.lower().split()
                    if len(w) >= 3
                }
                label_hits = len(q_stems & r_stems)
                if label_hits == 0:
                    label_hits = sum(
                        1
                        for rs in r_stems
                        if len(rs) >= 3 and any(qs.startswith(rs) or rs.startswith(qs) for qs in q_stems if len(qs) >= 3)
                    )
                constr_hits = len(q_stems & c_stems) if not label_hits else 0
                if label_hits == 0 and constr_hits == 0:
                    continue
                if label_hits > 0:
                    score = (label_hits / max(len(r_parts), 1)) + 0.35 * label_hits
                else:
                    score = 0.65 * constr_hits
                score += 0.25 if len(cid_parts) >= 2 else 0.0
                if best is None or score > best[0]:
                    best = (score, cid, rel_label)

        # Tier 2: Self-Memory Grounding (zero hardcoded synonyms!) — use Monty's OWN LTM definitions
        # of the relation concepts & target concepts + UD interrogative class ("where" / "when").
        if best is None:
            for cid in candidates[:2]:
                out_rels = [
                    (r, cnt)
                    for r, cnt in store.typed_relations_of(cid, direction="out")
                    if not r.startswith("induced:")
                ][:14]
                if not out_rels:
                    continue
                cid_parts = {p for p in cid.split("_") if p}
                noun_targets = [w for w in q_nouns if w not in cid_parts]
                # Preload LTM definitions of asked nouns (e.g. "city" -> "... place where many people live")
                noun_def_stems: set[str] = set()
                for nw in noun_targets:
                    n_rec = store.get(nw)
                    if n_rec and n_rec.description:
                        noun_def_stems.update(
                            _simple_stem(tok.strip(".,;:!?\"'()"))
                            for tok in n_rec.description.lower().split()[:24]
                            if len(tok) >= 4
                        )
                # Collect any ADJ/NUM qualifiers (e.g. "second", "largest") so Tier 2 doesn't
                # answer a superlative/ordinal query with an unqualified target (e.g. capital).
                q_quals = (
                    [
                        _simple_stem(t.text)
                        for t, u in zip(tokens, upos)
                        if t.text and t.text[0].isalnum() and u in {"ADJ", "NUM"} and len(t.text) >= 3 and t.text not in cid_parts
                    ]
                    if upos is not None
                    else []
                )
                # UD locative/temporal interrogative cues (same UD classes as CorticalBroca ASK_OBLIQUE)
                interrog_cues: set[str] = set()
                if first_tok == "where":
                    interrog_cues = {_simple_stem(w) for w in ("location", "place", "geography", "country", "city", "region", "address", "headquarters")}
                elif first_tok == "when":
                    interrog_cues = {_simple_stem(w) for w in ("date", "year", "time", "period", "established", "born", "founded")}

                for rel_label, _cnt in out_rels:
                    r_rec = store.get(rel_label)
                    r_desc = (r_rec.description or "").lower() if r_rec else ""
                    r_def_stems = {
                        _simple_stem(tok.strip(".,;:!?\"'()"))
                        for tok in f"{rel_label.replace('_', ' ')} {r_desc}".split()[:36]
                        if len(tok) >= 4
                    }
                    score = 0.0
                    # A. Asked noun (e.g. "city") matches target concepts' own stored LTM definitions
                    if noun_targets:
                        top_hits = store.step_typed(cid, rel_label, top_k=3)
                        tgt_noun_hits = 0
                        for dst, _, _ in top_hits:
                            d_rec = store.get(dst)
                            d_desc = (d_rec.description or "").lower()[:180] if d_rec else ""
                            d_stems = {
                                _simple_stem(tok.strip(".,;:!?\"'()"))
                                for tok in d_desc.split()
                                if len(tok) >= 3
                            }
                            if any(_simple_stem(nw) in d_stems for nw in noun_targets):
                                if q_quals and not all(q in d_stems for q in q_quals):
                                    continue
                                tgt_noun_hits += 1
                        if tgt_noun_hits > 0:
                            # Tie-break strongly toward relations whose own LTM definition aligns with the noun's LTM definition
                            def_overlap = len(r_def_stems & noun_def_stems)
                            score = max(score, 0.72 + 0.12 * tgt_noun_hits + 0.15 * min(def_overlap, 3))
                    # B. UD locative/temporal interrogative ("Where...?" / "When...?") matches relation's LTM definition
                    if interrog_cues:
                        ic_overlap = len(r_def_stems & interrog_cues)
                        if ic_overlap > 0:
                            score = max(score, 0.75 + 0.10 * min(ic_overlap, 3))
                    if score > 0.0:
                        score += 0.25 if len(cid_parts) >= 2 else 0.0
                        if best is None or score > best[0]:
                            best = (score, cid, rel_label)

        # Tier 3: Unsupervised fallback via fitted Word-SDR / embedding similarity
        if best is None and (not self.bridge.config.is_offline or self.bridge.config.is_local):
            for cid in candidates[:2]:
                out_rels = [
                    (r, cnt) for r, cnt in store.typed_relations_of(cid, direction="out")
                    if not r.startswith("induced:")
                ][:14]
                if not out_rels:
                    continue
                cid_parts = {p for p in cid.split("_") if p}
                q_words = [w for w in all_words if w not in cid_parts and len(w) >= 3]
                if not q_words:
                    continue
                rel_labels = [r for r, _ in out_rels]
                vecs = self.bridge.embed([" ".join(q_words), *[r.replace("_", " ") for r in rel_labels]])
                qv = vecs[0]
                sims = vecs[1:] @ qv
                top_i = int(sims.argmax())
                top_sim = float(sims[top_i])
                thresh = 0.56 if self.bridge.config.is_local else 0.72
                if top_sim >= thresh and (best is None or top_sim > best[0]):
                    best = (top_sim, cid, rel_labels[top_i])

        if best is None:
            return None
        _, cid, rel_label = best
        hits = store.step_typed(cid, rel_label, top_k=5)
        if not hits:
            return None
        targets: list[dict[str, Any]] = []
        cid_parts = {p for p in cid.split("_") if p}
        asked_nouns = [_simple_stem(w) for w in q_nouns if w not in cid_parts]
        for dst, score, _sup in hits:
            ev = store.evidence_of(cid, rel_label, dst, limit=1)
            d_rec = store.get(dst)
            d_desc = (d_rec.description or "").lower()[:180] if d_rec else ""
            d_stems = {_simple_stem(tok.strip(".,;:!?\"'()")) for tok in d_desc.split() if len(tok) >= 3}
            type_match = bool(asked_nouns) and any(nw in d_stems for nw in asked_nouns)
            if ev is not None:
                summary, mentions_ev = ev
                m0 = mentions_ev[0] if mentions_ev else None
                targets.append(
                    {
                        "concept": dst,
                        "confidence": round(float(summary.confidence), 3),
                        "independent_pages": int(summary.independent_pages),
                        "channels": list(summary.channels),
                        "low_confidence": bool(summary.low_confidence),
                        "type_match": type_match,
                        "page_id": int(m0.page_id) if m0 else None,
                    }
                )
            else:
                targets.append(
                    {
                        "concept": dst,
                        "confidence": round(float(score), 3),
                        "independent_pages": 1,
                        "channels": [],
                        "low_confidence": False,
                        "type_match": type_match,
                        "page_id": None,
                    }
                )
        calibrated = [t for t in targets if not t["low_confidence"]]
        if not calibrated:
            return None
        # If the user asked for a specific type (e.g. "In what city...?"), surface matching targets first
        calibrated.sort(key=lambda t: (not bool(t.get("type_match")), -float(t["confidence"])))
        return cid, rel_label, calibrated

    def _try_typed_fact_lookup(
        self, text: str, percept: Percept, raw_mode: bool
    ) -> ChatTurnResult | None:
        typed_hit = self._match_typed_relation_query(text, percept)
        if typed_hit is None:
            return None
        cid, rel_label, targets = typed_hit
        self._socratic_roles = set()
        self._attend(cid)
        self.working_memory.last = Percept("recall", topic=Slot(cid, cid))

        vals = ", ".join(
            f"{t['concept'].replace('_', ' ')} (conf={t['confidence']:.2f})" for t in targets[:5]
        )
        page_id = next((t["page_id"] for t in targets if t.get("page_id") is not None), None)
        prov_txt = f" (ref: wiki:page:{page_id})" if page_id is not None else ""
        reply = f"[{cid} · {rel_label.replace('_', ' ')}] {vals}{prov_txt}"
        trace = {
            "concept_id": cid,
            "family": self._family(cid),
            "relation": rel_label,
            "typed_facts": [{"relation": rel_label, "targets": targets}],
        }
        note = f"Typed Synapse ({cid}.{rel_label}, conf={targets[0]['confidence']:.2f})"
        return self._answer(text, reply, "typed_fact_lookup", raw_mode, note, trace)

    def _recall(
        self, text: str, percept: Percept, raw_mode: bool, *, auto_learn_unknowns: bool, auto_learn_turns: int
    ) -> ChatTurnResult:
        brain, stm = self.brain, self.working_memory

        # 1. Qualified reverse graph sets, relation-targeted typed synapses, and Stage 3 EventFrames (0 LLM!)
        # Short-circuit lazily with `or` so only the winning organ appends to chat history.
        factual_res = (
            self._try_graph_set_lookup(text, percept, raw_mode)
            or self._try_typed_fact_lookup(text, percept, raw_mode)
            or self._try_event_frame_lookup(text, percept, raw_mode)
        )
        if factual_res is not None:
            dec = self.agency.select_action(
                TurnEvidenceSignals(clear_memory_score=0.96, can_sleep=False),
                allowed_actions=("ANSWER", "ABSTAIN"),
            )
            self._last_decision = dec
            self.agency.persist_to_cortical_store(self.brain.store)
            factual_res.brain_trace["agency"] = dec.to_dict()
            return factual_res

        cid = self._asked_concept(text, percept)
        if cid is not None:
            self._last_decision = self.agency.select_action(
                TurnEvidenceSignals(clear_memory_score=0.98, can_sleep=False),
                allowed_actions=("ANSWER", "ABSTAIN"),
            )
            self._socratic_roles = set()
            self._attend(cid)
            stm.last = Percept("recall", topic=Slot(cid, cid))
            facts, family = self._facts(cid), self._family(cid)
            typed_facts = self._typed_facts_of(cid, max_rels=6, max_targets=3)
            calibrated_facts = [
                {
                    "relation": tf["relation"],
                    "targets": [x for x in tf["targets"] if not x.get("low_confidence")],
                }
                for tf in typed_facts
            ]
            calibrated_facts = [tf for tf in calibrated_facts if tf["targets"]]
            parts: list[str] = []
            # Lead definition first when available (Wikipedia lead / WordNet gloss)
            if facts.get("define"):
                parts.append(facts["define"])
            if calibrated_facts:
                typed_str = " · ".join(
                    f"{tf['relation'].replace('_', ' ')}: "
                    + ", ".join(f"{x['concept'].replace('_', ' ')} ({x['confidence']:.2f})" for x in tf["targets"])
                    for tf in calibrated_facts[:5]
                )
                parts.append(typed_str)
            # Show any remaining explicit facts ahead of generic unsigned hyperlinks
            for r, t in list(facts.items())[:5]:
                if r == "define":
                    continue
                if (calibrated_facts or typed_facts) and r in ("driven by", "drives"):
                    continue
                parts.append(f"{r}: {t}")
            if not parts and typed_facts:
                parts.append(
                    f"stored in LTM, but only low-confidence co-occurrence links exist "
                    f"({len(typed_facts)} uncalibrated relation(s) in trace; no calibrated definition or facts yet)"
                )
            reply = f"[{cid} | {family}] " + (" | ".join(parts) if parts else "(stored in LTM)")
            trace = {"concept_id": cid, "family": family, "facts": facts, "typed_facts": typed_facts}
            return self._answer(text, reply, "ltm_lookup", raw_mode, f"Exact LTM Match ({cid})", trace)

        # Honest Missing-Attribute Gate: if a question already named a specific known concept
        # (e.g. "Who is the president of Mars?", "How tall is the eiffel ptower?") and asked for an
        # unstored attribute/event, admit the gap honestly instead of falling into clue-guessing.
        if text.endswith("?") and percept.action != "clue":
            toks_q = tokenize(text)
            q_mentions = self._cortical_mentions(text, toks_q)
            q_upos = self._cortical_upos(text, toks_q)
            if q_mentions and q_upos is not None:
                grounded_anchors = [
                    m
                    for m in q_mentions
                    if m.concept
                    and (
                        "_" in m.concept
                        or any(q_upos[k] == "PROPN" for k in range(m.first, min(m.last + 1, len(q_upos))))
                    )
                ]
                if grounded_anchors:
                    anchor_m = grounded_anchors[-1]
                    anchor_cid = anchor_m.concept
                    assert anchor_cid is not None
                    anc_parts = {_simple_stem(p) for p in anchor_cid.split("_") if len(p) >= 3}
                    asked_attrs = [
                        t.text
                        for idx_t, (t, u) in enumerate(zip(toks_q, q_upos))
                        if not (anchor_m.first <= idx_t <= anchor_m.last)
                        and u in {"NOUN", "VERB", "ADJ"}
                        and t.text
                        and t.text[0].isalnum()
                        and len(t.text) >= 3
                        and _simple_stem(t.text) not in anc_parts
                    ]
                    if asked_attrs:
                        self._last_decision = self.agency.select_action(
                            TurnEvidenceSignals(unknown_score=0.96, can_sleep=False),
                            allowed_actions=("ABSTAIN",),
                        )
                        self.agency.persist_to_cortical_store(self.brain.store)
                        attr_str = ", ".join(asked_attrs[:3])
                        schema_check: dict[str, Any] | None = None
                        mismatch_txt = ""
                        if self.entity_schemas is not None:
                            schema_check = self.entity_schemas.check_slot_compatibility(
                                self.brain.store, anchor_cid, asked_attrs[0]
                            )
                            if schema_check.get("status") == "SCHEMA_MISMATCH":
                                mismatch_txt = (
                                    f" (Category check: '{anchor_cid.replace('_', ' ')}' matches schema "
                                    f"'{schema_check['schema_name']}', whereas '{asked_attrs[0]}' typically "
                                    f"belongs to '{schema_check['expected_by_schema']}'.)"
                                )
                        self._socratic_roles = set()
                        self._attend(anchor_cid)
                        reply = (
                            f"[{anchor_cid} | {self._family(anchor_cid)}] I know '{anchor_cid.replace('_', ' ')}', "
                            f"but I don't have a stored fact about '{attr_str}' for it in Long-Term Memory yet.{mismatch_txt}"
                        )
                        trace = {
                            "status": "missing_attribute",
                            "concept_id": anchor_cid,
                            "asked_attributes": asked_attrs,
                            **({"schema_check": schema_check} if schema_check is not None else {}),
                        }
                        return self._answer(
                            text,
                            reply,
                            "honest_unknown",
                            raw_mode,
                            f"Honest Missing Attribute ({anchor_cid}.{asked_attrs[0]})",
                            trace,
                        )

        def unknown(trace: dict[str, Any]) -> ChatTurnResult:
            self._socratic_roles = set()
            return self._honest_unknown(
                text, raw_mode, trace, auto_learn_unknowns=auto_learn_unknowns, auto_learn_turns=auto_learn_turns
            )

        words = [t.text for t in tokenize(text)]
        if percept.action != "clue" and all(map(intent_column().knows, words)):
            reply = "I'm not sure what you are referring to. Name a concept, or ask me to learn one."
            trace = {"status": "no_referent"}
            return self._answer(text, reply, "honest_unknown", raw_mode, "Nothing Named (No Guess)", trace)

        # A question starts over; anything else may answer the clarifying question just asked.
        if not self._socratic_roles or text.endswith("?"):
            brain.start_episode(mode="eval")
            self._socratic_roles = set()
        role = next((r for r in UNIVERSAL_ROLES if r not in self._socratic_roles), "identity")
        snap = brain.step_text(role, text)
        top = snap.top_concept
        if top is None:
            return unknown({"reason": "empty_ltm"})

        similarity = 1.0 - brain.prediction_error(top, "define", text)
        evidence = float(snap.top_evidence)
        if self._is_unfamiliar(similarity, evidence) or (
            similarity < 0.78 and self._names_something_else(text, percept, top)
        ):
            return unknown({
                "closest_candidate": top, "similarity": round(similarity, 3), "top_evidence": round(evidence, 3),
            })

        self._socratic_roles.add(role)
        if snap.second_concept is not None and snap.margin < 1.25 and len(self._socratic_roles) < 3:
            amb_dec = self.agency.select_action(
                TurnEvidenceSignals(
                    clear_memory_score=max(0.0, min(0.65, snap.margin / 1.5)),
                    ambiguity_score=0.95,
                    can_sleep=False,
                ),
                allowed_actions=("ANSWER", "ASK_CLARIFICATION", "ABSTAIN"),
            )
            self._last_decision = amb_dec
            if amb_dec.action == "ASK_CLARIFICATION":
                asked = brain.propose_next_role(list(UNIVERSAL_ROLES), self._socratic_roles)
                question = UNIVERSAL_SOCRATIC_QUESTIONS.get(asked, f"Can you tell me about its {asked}?")
                stm.excite(top, effect=0.5)
                stm.excite(snap.second_concept, effect=0.5)
                stm.focus = None
                reply = (
                    f"I'm torn between '{top}' and '{snap.second_concept}' (margin={snap.margin:+.2f}). {question}"
                )
                trace = {
                    "top": top, "second": snap.second_concept, "margin": round(snap.margin, 3),
                    "asked_role": asked, "clarifying_question": question,
                }
                note = f"Splitting {top} vs {snap.second_concept} (margin {snap.margin:+.2f})"
                return self._answer(text, reply, "socratic_clarify", raw_mode, note, trace)
            if amb_dec.action == "ABSTAIN":
                return unknown({"top": top, "second": snap.second_concept, "margin": round(snap.margin, 3)})

        self._last_decision = self.agency.select_action(
            TurnEvidenceSignals(clear_memory_score=0.95, can_sleep=False),
            allowed_actions=("ANSWER", "ABSTAIN"),
        )
        self._socratic_roles = set()
        self._attend(top)
        stm.last = Percept("recall", topic=Slot(top, top))
        facts, family = self._facts(top), self._family(top)
        reply = (
            f"That matches '{top}' [{family}] (margin={snap.margin:+.2f}, sim={similarity:.2f}): "
            f"{lead_fact_from_card(facts)}"
        )
        trace = {
            "concept_id": top, "family": family, "runner_up": snap.second_concept,
            "margin": round(snap.margin, 3), "similarity": round(similarity, 3), "facts": facts,
        }
        note = f"Matched {top} (margin {snap.margin:+.2f})"
        return self._answer(text, reply, "ltm_lookup", raw_mode, note, trace)

    def _is_unfamiliar(self, similarity: float, evidence: float) -> bool:
        """Honest Out-of-Memory Gate, calibrated for each kind of encoder."""
        config = self.bridge.config
        if config.is_local:
            # Word-SDR cosines are noise-centered: chance matches stay below ~0.15 at d=256.
            return similarity < 0.20
        if config.is_offline:
            return similarity < 0.12 and evidence < 1.2
        return similarity < 0.48 or (similarity < 0.54 and evidence < 4.5)

    def _names_something_else(self, text: str, percept: Percept, top: str) -> bool:
        """The user asked for a named topic, and the closest concept never mentions it."""
        slots = [s for s in (percept.topic, percept.effect, *percept.causes) if s and s.concept is None]
        if percept.action == "clue":
            return False
        name = [t.text for s in slots for t in tokenize(s.phrase) if len(t.text) >= 3]
        if not name or len(name) == len([t for t in tokenize(text) if t.text[0].isalnum()]):
            return False  # nothing but the description itself
        blob = " ".join([top.replace("_", " "), *self._facts(top).values()]).lower()
        return not all(word in blob for word in name)

    def _honest_unknown(
        self,
        user_text: str,
        raw_mode: bool,
        trace: dict[str, Any],
        *,
        auto_learn_unknowns: bool,
        auto_learn_turns: int,
    ) -> ChatTurnResult:
        # Local backends have no teacher LLM to learn from, so unknowns stay honest.
        if auto_learn_unknowns and self.explore_fn is not None and not self.bridge.config.is_local:
            return self._learn_by_curiosity(user_text, raw_mode, auto_learn_turns)
        reply = (
            "I don't have that in my Long-Term Memory yet — I won't guess from LLM pretraining. "
            "If you want me to learn it, just say 'Remember that <concept> is ...'!"
        )
        note = "Honest Out-of-Memory Gate (No Hallucination)"
        return self._answer(user_text, reply, "honest_unknown", raw_mode, note, trace)

    def _learn_by_curiosity(self, user_text: str, raw_mode: bool, max_turns: int) -> ChatTurnResult:
        assert self.explore_fn is not None
        percept = self._percept
        slots = [s for s in (percept.topic, percept.effect, *percept.causes) if s and s.concept is None]
        topic = slots[0].phrase if slots else user_text.strip(" ?!.")
        rep = self.explore_fn(topic=topic, max_turns=max_turns)
        learned = rep["new_concepts_learned"]
        if learned:
            self._attend(learned[0])
        turns, chains, schemas = rep["turns"], rep["discovered_multihop_chains"], rep["schemas_mined_after"]
        lead = turns[0]["llm_answer"] if turns else ""
        executed, saved, verified = rep["turns_executed"], rep["turns_saved_estimate"], rep["verified_edges_added"]
        guess = rep["pre_llm_hypothesis"] if rep["schema_transfer_used"] else None
        if guess:
            reply = (
                f"[LEVEL-2 SCHEMA TRANSFER] I hadn't stored '{topic}' yet, BUT BEFORE calling "
                f"the LLM I matched my induced schema '{guess.get('schema_name')}' "
                f"({guess.get('template')}) with 0 LLM calls! "
                f"Using targeted slot-filling, I learned & verified '{topic}' in just {executed} step(s) "
                f"(saving ~{saved} turns vs learning from scratch: +{len(learned)} concepts, "
                f"+{verified} verified causal edges, {len(chains)} multi-hop chains).\n"
                f"Teacher LLM slot-fill response (Turn 1): {lead}"
            )
            note = (
                f"Schema Transfer '{topic}' ({executed} steps, saved ~{saved} turns: "
                f"+{len(learned)} concepts, +{verified} verified edges)"
            )
        else:
            reply = (
                f"I didn't have '{topic}' in my Long-Term Memory yet, so I ran a "
                f"{executed}-step curiosity loop.\n"
                f"Monty's new mental model: +{len(learned)} concepts, +{verified} counterfactual-verified "
                f"causal edges, {len(chains)} multi-hop chains, {len(schemas)} Level-2 schema(s) total.\n"
                f"Quoted from Teacher LLM (Turn 1): {lead}"
            )
            note = (
                f"Auto-Learned '{topic}' ({executed} steps: +{len(learned)} concepts, "
                f"+{verified} verified edges, {len(schemas)} L2 schemas)"
            )
        kept = (
            "schema_transfer_used", "pre_llm_hypothesis", "turns_saved_estimate", "schemas_mined_after",
            "new_concepts_learned", "verified_edges_added", "self_contradictions_caught",
            "rabbit_holes_pruned", "nrem_naps_taken", "discovered_multihop_chains", "turns",
        )
        # Count the explorer's LLM turns honestly when using a live backend.
        calls = 0 if self.bridge.config.is_offline else executed
        trace = {"topic": topic, **{k: rep[k] for k in kept}}
        return self._answer(
            user_text, reply, "auto_curiosity_learn", raw_mode, note, trace, llm_calls=calls
        )

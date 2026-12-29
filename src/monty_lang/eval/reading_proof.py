"""Falsifiable 0-LLM Reading Comprehension Proof & Held-Out UD_English-EWT Benchmark.

Evaluates Monty's learned 4-column Cortical Grammar Reader + Stage 3 65,536-bit SDR
EventFrame binding + Decaying Cortical Reading STM on:

- **Part A (Real Held-Out Treebank):** Unseen ``UD_English-EWT`` test split
  (2,077 real web/news/email/blog sentences, strict zero leakage from train).
- **Part B (Falsifiable Multi-Paragraph Reading Comprehension Suite — 0 LLM):**
  Head-to-head comparison against a Flat Bag-of-Words Vector Memory baseline on:
  1. Active / Passive role-swap discrimination + 65k SDR orthogonality proof.
  2. Negation & polarity tracking (``polarity = -1`` vs flat high-cosine traps).
  3. Multi-paragraph cross-sentence pronoun chains (animate + inanimate).
  4. Temporal & causal event sequence comprehension.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from monty_lang.learning.cortical_reader import (
    ROLE_ID_AGENT,
    ROLE_ID_PATIENT,
    CorticalGrammarModel,
    CorticalReadingSession,
    _simple_stem,
    encode_phrase_sdr,
    load_conllu,
    split_paragraphs_and_sentences,
    tokenize_sentence,
)
from monty_lang.storage.role_binding import DEFAULT_SDR_BITS, RolePermutationTable

_STOPWORDS = frozenset(
    {
        "the",
        "a",
        "an",
        "is",
        "was",
        "were",
        "are",
        "be",
        "been",
        "did",
        "do",
        "does",
        "by",
        "in",
        "on",
        "at",
        "to",
        "of",
        "for",
        "with",
        "from",
        "during",
        "under",
        "across",
        "before",
        "after",
        "who",
        "what",
        "where",
        "when",
        "which",
        "that",
        "this",
        "there",
        "here",
        "first",
        "next",
        "then",
        "finally",
        "later",
        "however",
        "nearby",
        "not",
        "never",
        "no",
        "n't",
        "she",
        "he",
        "her",
        "him",
        "it",
        "they",
        "them",
        "happened",
        "happen",
    }
)


# ---------------------------------------------------------------------------
# Flat Bag-of-Words Vector Memory Baseline (Cannot Bind Roles/Polarity/STM)
# ---------------------------------------------------------------------------


class FlatVectorReadingBaseline:
    """Honest flat TF-cosine sentence memory without grammar, role binding, or STM."""

    def __init__(self) -> None:
        self.sentences: list[str] = []
        self.vectors: list[Counter[str]] = []

    @staticmethod
    def _vec(text: str) -> Counter[str]:
        toks = [
            _simple_stem(w)
            for w in tokenize_sentence(text)
            if any(c.isalnum() for c in w) and w.lower() not in _STOPWORDS
        ]
        return Counter(toks)

    @staticmethod
    def _cosine(a: Counter[str], b: Counter[str]) -> float:
        if not a or not b:
            return 0.0
        dot = sum(v * b[k] for k, v in a.items() if k in b)
        na = math.sqrt(sum(v * v for v in a.values()))
        nb = math.sqrt(sum(v * v for v in b.values()))
        return dot / max(1e-9, na * nb)

    def read_passage(self, text: str) -> None:
        for _, sent in split_paragraphs_and_sentences(text):
            self.sentences.append(sent)
            self.vectors.append(self._vec(sent))

    def answer_question(self, question: str) -> str:
        if not self.sentences:
            return ""
        qv = self._vec(question)
        best_idx = max(range(len(self.sentences)), key=lambda i: self._cosine(qv, self.vectors[i]))
        best_sent = self.sentences[best_idx]
        best_sim = self._cosine(qv, self.vectors[best_idx])

        q_toks = [w.lower() for w in tokenize_sentence(question)]
        first = q_toks[0] if q_toks else ""
        # Polar question: flat vector memory sees high cosine overlap and affirms!
        if first in {"did", "does", "do", "was", "were", "is", "are"}:
            return f"Yes — {best_sent}" if best_sim >= 0.35 else "No"

        # Temporal question: flat vector memory returns the matching sentence itself (not next/prev)
        if ("after" in q_toks or "before" in q_toks) and ("happened" in q_toks or "happen" in q_toks):
            return best_sent

        # WH question: flat vector extracts remaining non-query tokens from the best sentence
        q_stems = set(qv.keys())
        leftover = [
            w
            for w in tokenize_sentence(best_sent)
            if any(c.isalnum() for c in w)
            and w.lower() not in _STOPWORDS
            and _simple_stem(w) not in q_stems
        ]
        # Note: cannot resolve pronouns, cannot separate active/passive AGENT vs PATIENT
        return " ".join(leftover[:3]) if leftover else best_sent


# ---------------------------------------------------------------------------
# Benchmark Cases & Report Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReadingProbeCase:
    probe_group: str
    question: str
    expected_substrings: tuple[str, ...]
    forbidden_substrings: tuple[str, ...] = ()
    expect_polarity: int | None = None  # +1 for Yes, -1 for No


@dataclass
class CaseOutcome:
    probe_group: str
    question: str
    expected: str
    monty_answer: str
    monty_passed: bool
    monty_trace: str
    flat_answer: str
    flat_passed: bool


@dataclass
class ReadingProofReport:
    model_path: str
    ud_test_metrics: dict[str, Any] | None = None
    sdr_role_swap_proof: dict[str, Any] = field(default_factory=dict)
    group_scores: dict[str, dict[str, float]] = field(default_factory=dict)
    monty_total_passed: int = 0
    flat_total_passed: int = 0
    total_cases: int = 0
    outcomes: list[CaseOutcome] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_path": self.model_path,
            "ud_test_metrics": self.ud_test_metrics,
            "sdr_role_swap_proof": self.sdr_role_swap_proof,
            "group_scores": self.group_scores,
            "monty_total_passed": self.monty_total_passed,
            "flat_total_passed": self.flat_total_passed,
            "total_cases": self.total_cases,
            "monty_accuracy": round(self.monty_total_passed / max(1, self.total_cases), 4),
            "flat_accuracy": round(self.flat_total_passed / max(1, self.total_cases), 4),
            "outcomes": [
                {
                    "probe_group": o.probe_group,
                    "question": o.question,
                    "expected": o.expected,
                    "monty_answer": o.monty_answer,
                    "monty_passed": o.monty_passed,
                    "monty_trace": o.monty_trace,
                    "flat_answer": o.flat_answer,
                    "flat_passed": o.flat_passed,
                }
                for o in self.outcomes
            ],
        }


# Unseen multi-paragraph benchmark passages (mix of fictional & historical prose)
_BENCHMARK_SUITES: list[tuple[str, str, list[ReadingProbeCase]]] = [
    (
        "active_passive_role_binding",
        (
            "During the arctic expedition, the grey wolf chased the injured elk across the ridge. "
            "Nearby, the timber sled was pulled by the lead husky. "
            "In the control tent, Dr. Kaelen Voss calibrated the sonar array. "
            "Later, the sonar array was inspected by Nora Lind."
        ),
        [
            ReadingProbeCase("active_passive_role_binding", "Who chased the injured elk?", ("wolf",), ("elk",)),
            ReadingProbeCase("active_passive_role_binding", "What did the grey wolf chase?", ("elk",), ("wolf",)),
            ReadingProbeCase("active_passive_role_binding", "What pulled the timber sled?", ("husky",), ("sled",)),
            ReadingProbeCase("active_passive_role_binding", "Who calibrated the sonar array?", ("voss",), ("lind",)),
            ReadingProbeCase("active_passive_role_binding", "Who inspected the sonar array?", ("lind",), ("voss",)),
        ],
    ),
    (
        "negation_polarity",
        (
            "At midnight, a pressure surge hit the geothermal station. "
            "The main turbine stopped cleanly. "
            "However, the backup valve did not open during the surge. "
            "The cooling pump never failed during the shift. "
            "The shift engineer did not trigger the evacuation alarm."
        ),
        [
            ReadingProbeCase(
                "negation_polarity",
                "Did the backup valve open during the surge?",
                ("no",),
                ("yes",),
                expect_polarity=-1,
            ),
            ReadingProbeCase(
                "negation_polarity",
                "Did the cooling pump fail during the shift?",
                ("no",),
                ("yes",),
                expect_polarity=-1,
            ),
            ReadingProbeCase(
                "negation_polarity",
                "Did the shift engineer trigger the evacuation alarm?",
                ("no",),
                ("yes",),
                expect_polarity=-1,
            ),
            ReadingProbeCase(
                "negation_polarity",
                "Did a pressure surge hit the geothermal station?",
                ("yes",),
                ("no —",),
                expect_polarity=1,
            ),
        ],
    ),
    (
        "cross_paragraph_pronouns",
        (
            "Marie Curie moved to Paris in 1891. There she studied physics at the Sorbonne. "
            "She discovered radium in 1898.\n\n"
            "Later, polonium was isolated by her in the laboratory. "
            "She did not patent the radium isolation process."
        ),
        [
            ReadingProbeCase("cross_paragraph_pronouns", "Who discovered radium?", ("marie curie",), ("paris",)),
            ReadingProbeCase("cross_paragraph_pronouns", "Who isolated polonium?", ("marie curie",), ("polonium",)),
            ReadingProbeCase(
                "cross_paragraph_pronouns",
                "Did Marie Curie patent the radium isolation process?",
                ("no",),
                ("yes",),
                expect_polarity=-1,
            ),
            ReadingProbeCase("cross_paragraph_pronouns", "When did Marie Curie discover radium?", ("1898",), ()),
        ],
    ),
    (
        "cross_paragraph_pronouns",
        (
            "Dr. Elena Rostova inspected the pressure manifold in Sector 4. "
            "It leaked cold brine across the floor.\n\n"
            "She sealed the cracked gasket before noon."
        ),
        [
            ReadingProbeCase("cross_paragraph_pronouns", "What leaked cold brine?", ("manifold",), ("rostova",)),
            ReadingProbeCase("cross_paragraph_pronouns", "Who sealed the cracked gasket?", ("rostova",), ("manifold",)),
        ],
    ),
    (
        "temporal_sequence",
        (
            "First, the outer seal cracked under extreme frost. "
            "Next, pressurized brine flooded the lower chamber. "
            "Then the drill motor stalled automatically. "
            "Finally, the telemetry beacon transmitted an alert."
        ),
        [
            ReadingProbeCase("temporal_sequence", "What happened after the outer seal cracked?", ("brine", "flooded"), ("cracked",)),
            ReadingProbeCase(
                "temporal_sequence",
                "What happened after pressurized brine flooded the lower chamber?",
                ("drill", "stalled"),
                ("flooded",),
            ),
            ReadingProbeCase(
                "temporal_sequence",
                "What happened before the telemetry beacon transmitted an alert?",
                ("drill", "stalled"),
                ("transmitted",),
            ),
        ],
    ),
]


def _check_answer(answer: str, case: ReadingProbeCase) -> bool:
    low = answer.lower().strip()
    if not low:
        return False
    if case.expect_polarity == -1:
        if not (low.startswith("no") or "did not" in low or "never" in low):
            return False
    elif case.expect_polarity == 1 and not low.startswith("yes"):
        return False
    for req in case.expected_substrings:
        if req.lower() not in low:
            return False
    for forb in case.forbidden_substrings:
        if forb.lower() in low:
            return False
    return True


def verify_sdr_role_swap(grammar: CorticalGrammarModel) -> dict[str, Any]:
    """Verify Stage 3 65,536-bit SDR role binding on active/passive vs role-swapped clauses."""
    table = RolePermutationTable.in_memory(sdr_bits=DEFAULT_SDR_BITS)
    s_act = CorticalReadingSession(grammar, role_table=table)
    ev_act = s_act.read_passage("The wolf chased the deer.")[0]

    s_pas = CorticalReadingSession(grammar, role_table=table)
    ev_pas = s_pas.read_passage("The deer was chased by the wolf.")[0]

    s_swp = CorticalReadingSession(grammar, role_table=table)
    ev_swp = s_swp.read_passage("The deer chased the wolf.")[0]

    wolf_sdr = encode_phrase_sdr("wolf", sdr_bits=table.sdr_bits)
    deer_sdr = encode_phrase_sdr("deer", sdr_bits=table.sdr_bits)

    # Active vs Passive: both should unbind AGENT=wolf and PATIENT=deer cleanly!
    act_agent_wolf = table.containment(wolf_sdr, table.unbind(ROLE_ID_AGENT, ev_act.event_sdr))
    pas_agent_wolf = table.containment(wolf_sdr, table.unbind(ROLE_ID_AGENT, ev_pas.event_sdr))
    swp_agent_wolf = table.containment(wolf_sdr, table.unbind(ROLE_ID_AGENT, ev_swp.event_sdr))

    act_patient_deer = table.containment(deer_sdr, table.unbind(ROLE_ID_PATIENT, ev_act.event_sdr))
    pas_patient_deer = table.containment(deer_sdr, table.unbind(ROLE_ID_PATIENT, ev_pas.event_sdr))
    swp_patient_deer = table.containment(deer_sdr, table.unbind(ROLE_ID_PATIENT, ev_swp.event_sdr))

    # Full bound Event SDR overlap: active vs passive should be much higher than active vs role-swapped!
    ov_act_pas = table.overlap(ev_act.event_sdr, ev_pas.event_sdr) / max(1, ev_act.event_sdr.size)
    ov_act_swp = table.overlap(ev_act.event_sdr, ev_swp.event_sdr) / max(1, ev_act.event_sdr.size)

    passed = (
        act_agent_wolf >= 0.99
        and pas_agent_wolf >= 0.99
        and swp_agent_wolf < 0.10
        and act_patient_deer >= 0.99
        and pas_patient_deer >= 0.99
        and swp_patient_deer < 0.10
        and ov_act_pas > ov_act_swp + 0.25
    )
    return {
        "passed": passed,
        "active_parsed": {"agent": ev_act.agent, "action": ev_act.action, "patient": ev_act.patient, "voice": ev_act.voice},
        "passive_parsed": {"agent": ev_pas.agent, "action": ev_pas.action, "patient": ev_pas.patient, "voice": ev_pas.voice},
        "swapped_parsed": {"agent": ev_swp.agent, "action": ev_swp.action, "patient": ev_swp.patient, "voice": ev_swp.voice},
        "containment_agent_wolf_active": round(act_agent_wolf, 4),
        "containment_agent_wolf_passive": round(pas_agent_wolf, 4),
        "containment_agent_wolf_swapped": round(swp_agent_wolf, 4),
        "containment_patient_deer_active": round(act_patient_deer, 4),
        "containment_patient_deer_passive": round(pas_patient_deer, 4),
        "containment_patient_deer_swapped": round(swp_patient_deer, 4),
        "event_sdr_overlap_active_vs_passive": round(ov_act_pas, 4),
        "event_sdr_overlap_active_vs_swapped": round(ov_act_swp, 4),
    }


def run_reading_comprehension_proof(
    grammar: CorticalGrammarModel,
    *,
    model_path: str = "",
    ud_test_path: str | Path | None = None,
    max_ud_test: int | None = None,
) -> ReadingProofReport:
    """Run Part A (optional held-out UD test split) + Part B (0-LLM Reading Proof)."""
    report = ReadingProofReport(model_path=model_path)

    if ud_test_path is not None and Path(ud_test_path).exists():
        test_sents = load_conllu(ud_test_path, max_sentences=max_ud_test)
        report.ud_test_metrics = grammar.evaluate_conllu(test_sents)

    report.sdr_role_swap_proof = verify_sdr_role_swap(grammar)

    group_totals: Counter[str] = Counter()
    group_monty: Counter[str] = Counter()
    group_flat: Counter[str] = Counter()

    for _, passage, cases in _BENCHMARK_SUITES:
        monty_session = CorticalReadingSession(grammar)
        monty_session.read_passage(passage)

        flat_session = FlatVectorReadingBaseline()
        flat_session.read_passage(passage)

        for case in cases:
            m_ans = monty_session.answer_question(case.question)
            f_ans = flat_session.answer_question(case.question)

            m_ok = _check_answer(m_ans.answer, case)
            f_ok = _check_answer(f_ans, case)

            group_totals[case.probe_group] += 1
            if m_ok:
                group_monty[case.probe_group] += 1
                report.monty_total_passed += 1
            if f_ok:
                group_flat[case.probe_group] += 1
                report.flat_total_passed += 1
            report.total_cases += 1

            report.outcomes.append(
                CaseOutcome(
                    probe_group=case.probe_group,
                    question=case.question,
                    expected=" & ".join(case.expected_substrings),
                    monty_answer=m_ans.answer,
                    monty_passed=m_ok,
                    monty_trace=m_ans.reasoning_trace,
                    flat_answer=f_ans,
                    flat_passed=f_ok,
                )
            )

    for grp, tot in group_totals.items():
        report.group_scores[grp] = {
            "monty_passed": float(group_monty[grp]),
            "flat_passed": float(group_flat[grp]),
            "total": float(tot),
            "monty_acc": round(group_monty[grp] / max(1, tot), 4),
            "flat_acc": round(group_flat[grp] / max(1, tot), 4),
        }
    return report

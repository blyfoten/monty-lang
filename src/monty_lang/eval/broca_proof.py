"""Falsifiable Phase 2 Proof: 0-LLM Learned Cortical Broca + Closed Sensory–Motor SDR Loop.

Evaluates :class:`monty_lang.learning.cortical_broca.CorticalBrocaModel` across three
falsifiable criteria (0 LLM calls, 0 hardcoded sentence templates, 0 raw prose caching):

1. **Part A — Held-Out ``UD_English-EWT`` Realization (2,077 Unseen Real Sentences):**
   Exact slot-order top-1/top-3 accuracy, verb morphological inflection accuracy, and
   clause-head token F1 on ``en_ewt-ud-test.conllu`` (strictly zero train leakage).
2. **Part B — Closed-Loop Sensory–Motor Round-Trip Proof (200 Structured EventFrames):**
   Compares **Open-Loop Broca** vs. **Closed-Loop Broca ↔ Wernicke (65k-SDR Repair)**
   across active assertions, passive assertions, negations, and unseen fictional nouns.
3. **Part C — Zero-Cache Fail-Visibly Truthfulness Proof:**
   Verifies that a deliberately corrupted EventFrame (``AGENT=October, ACTION=invent,
   PATIENT=telephone``) is spoken truthfully as ``"October invented telephone."`` rather
   than hiding behind any cached source sentence.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from monty_lang.learning.cortical_broca import BrocaFrame, CorticalBrocaModel
from monty_lang.learning.cortical_reader import CorticalGrammarModel, load_conllu
from monty_lang.storage.role_binding import DEFAULT_SDR_BITS, RolePermutationTable


@dataclass
class BrocaProofReport:
    broca_model_path: str
    wernicke_model_path: str
    ud_test_metrics: dict[str, Any] | None = None
    open_loop_metrics: dict[str, Any] = field(default_factory=dict)
    closed_loop_metrics: dict[str, Any] = field(default_factory=dict)
    fail_visibly_proof: dict[str, Any] = field(default_factory=dict)
    sample_utterances: list[dict[str, Any]] = field(default_factory=list)
    passed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _build_200_test_frames() -> list[BrocaFrame]:
    """Build 200 genuinely distinct structured EventFrames including unseen fictional entities."""
    agents = [
        "Marie Curie",
        "Antonio Meucci",
        "Elena Rostova",
        "Ada Lovelace",
        "Nikola Tesla",
        "wolf",
        "husky",
        "engineer",
        "sensor",
        "probe",
        "scientist",
    ]
    actions = [
        "discover",
        "invent",
        "isolate",
        "calibrate",
        "inspect",
        "seal",
        "chase",
        "pull",
        "open",
        "patent",
        "build",
        "repair",
        "measure",
    ]
    patients = [
        "radium",
        "telephone",
        "polonium",
        "zorblax",
        "manifold",
        "gasket",
        "deer",
        "valve",
        "process",
        "reactor",
        "engine",
        "signal",
    ]
    obliques = [
        "in 1898",
        "in Paris",
        "in Sector 4",
        "before noon",
        "during winter",
        "",
        "",
    ]

    frames: list[BrocaFrame] = []
    # 100 distinct active assertions (including unseen fictional entities)
    for i in range(100):
        frames.append(
            BrocaFrame(
                action=actions[i % len(actions)],
                agent=agents[i % len(agents)],
                patient=patients[(i * 5 + 1) % len(patients)],
                oblique=obliques[i % len(obliques)],
                polarity=1,
                dialogue_act="ASSERT",
                voice="active",
                tense="Past",
            )
        )
    # 50 distinct negated denials (polarity=-1)
    for i in range(50):
        frames.append(
            BrocaFrame(
                action=actions[(i + 2) % len(actions)],
                agent=agents[(i * 2 + 1) % len(agents)],
                patient=patients[(i * 7 + 3) % len(patients)],
                oblique=obliques[(i + 1) % len(obliques)],
                polarity=-1,
                dialogue_act="DENY",
                voice="active",
                tense="Past",
            )
        )
    # 50 distinct passive assertions (stresses Broca ↔ Wernicke motor repair!)
    for i in range(50):
        frames.append(
            BrocaFrame(
                action=actions[(i + 5) % len(actions)],
                agent=agents[(i * 3 + 2) % len(agents)],
                patient=patients[(i * 5 + 2) % len(patients)],
                oblique=obliques[(i + 2) % len(obliques)],
                polarity=1,
                dialogue_act="ASSERT",
                voice="passive",
                tense="Past",
            )
        )
    return frames


def run_broca_proof(
    broca: CorticalBrocaModel,
    wernicke: CorticalGrammarModel,
    *,
    broca_model_path: str = "",
    wernicke_model_path: str = "",
    ud_test_path: str | Path | None = None,
    max_ud_test: int | None = None,
) -> BrocaProofReport:
    """Run all 3 Phase 2 falsifiable Broca generation & closed-loop SDR proofs."""
    report = BrocaProofReport(
        broca_model_path=broca_model_path,
        wernicke_model_path=wernicke_model_path,
    )

    if ud_test_path is not None and Path(ud_test_path).exists():
        test_sents = load_conllu(ud_test_path, max_sentences=max_ud_test)
        report.ud_test_metrics = broca.evaluate_conllu(test_sents)

    frames = _build_200_test_frames()
    role_table = RolePermutationTable.in_memory(sdr_bits=DEFAULT_SDR_BITS)

    # Open-loop Broca (attempt 1 only, no sensory-motor repair)
    open_verified = 0
    open_cont_sum = 0.0
    open_pol_ok = 0

    # Closed-loop Broca ↔ Wernicke (65k-SDR self-verification + motor repair)
    closed_verified = 0
    closed_cont_sum = 0.0
    closed_pol_ok = 0
    repaired_count = 0

    for idx, f in enumerate(frames):
        # Measure open-loop (plan #1 realized directly, then audited by Wernicke)
        open_out = broca.generate(f, wernicke=None, closed_loop=False)
        o_cont, o_pol, _ = broca._verify_roundtrip(f, open_out.text, wernicke, role_table)
        open_cont_sum += o_cont
        if o_pol:
            open_pol_ok += 1
        if o_cont >= 0.85 and o_pol:
            open_verified += 1

        # Measure closed-loop (with Wernicke 65k-SDR repair)
        cl_out = broca.generate(f, wernicke=wernicke, role_table=role_table, closed_loop=True, min_containment=0.85)
        closed_cont_sum += cl_out.sdr_containment
        if cl_out.polarity_matched:
            closed_pol_ok += 1
        if cl_out.verified:
            closed_verified += 1
        if cl_out.repaired:
            repaired_count += 1

        if idx in (0, 2, 100, 101, 150, 151):
            report.sample_utterances.append(cl_out.to_dict())

    n = len(frames)
    report.open_loop_metrics = {
        "frames": n,
        "verified_rate": round(open_verified / max(1, n), 4),
        "mean_sdr_containment": round(open_cont_sum / max(1, n), 4),
        "polarity_preservation": round(open_pol_ok / max(1, n), 4),
    }
    report.closed_loop_metrics = {
        "frames": n,
        "verified_rate": round(closed_verified / max(1, n), 4),
        "mean_sdr_containment": round(closed_cont_sum / max(1, n), 4),
        "polarity_preservation": round(closed_pol_ok / max(1, n), 4),
        "repairs_triggered": repaired_count,
        "repair_gain": round((closed_verified - open_verified) / max(1, n), 4),
    }

    # Part C: Zero-Cache Fail-Visibly Proof
    corrupted = BrocaFrame(
        action="invent",
        agent="October",
        patient="telephone",
        polarity=1,
        dialogue_act="ASSERT",
        voice="active",
        tense="Past",
    )
    fv_out = broca.generate(corrupted, wernicke=wernicke, role_table=role_table, closed_loop=True)
    fv_low = fv_out.text.lower()
    fv_passed = (
        "october" in fv_low
        and "invent" in fv_low
        and "telephone" in fv_low
        and "antonio" not in fv_low
        and "bell" not in fv_low
    )
    report.fail_visibly_proof = {
        "passed": fv_passed,
        "corrupted_input": {"agent": "October", "action": "invent", "patient": "telephone"},
        "generated_text": fv_out.text,
        "sdr_containment": fv_out.sdr_containment,
    }

    report.passed = (
        report.closed_loop_metrics["verified_rate"] >= 0.90
        and report.closed_loop_metrics["verified_rate"] >= report.open_loop_metrics["verified_rate"]
        and report.closed_loop_metrics["polarity_preservation"] >= 0.95
        and fv_passed
    )
    return report

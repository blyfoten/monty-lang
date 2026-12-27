"""Experiment C: Active Socratic Disambiguation Environment.

Models a family of confusable concepts that all share the same ambiguous opening
statement. Monty must use its active policy (choosing clarifying questions that
best separate its top-2 competing hypotheses) to collapse ambiguity in fewer turns
than a random questioning baseline.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from monty_lang.llm_bridge.client import LLMBridge
from monty_lang.sensors.language_sm import LanguageObservation

QUESTION_OFFSETS: dict[str, npt.NDArray[np.float64]] = {
    "opening": np.array([0.00, 0.00, 0.00], dtype=np.float64),
    "ask_repayment": np.array([0.04, 0.00, 0.00], dtype=np.float64),
    "ask_trigger": np.array([0.00, 0.04, 0.00], dtype=np.float64),
    "ask_intermediary": np.array([0.00, 0.00, 0.04], dtype=np.float64),
    "ask_currency": np.array([-0.04, 0.00, 0.00], dtype=np.float64),
    "ask_ownership": np.array([0.00, -0.04, 0.00], dtype=np.float64),
}

CLARIFYING_QUESTIONS: list[str] = [
    "ask_repayment",
    "ask_trigger",
    "ask_intermediary",
    "ask_currency",
    "ask_ownership",
]


@dataclass(frozen=True)
class DialogueScenario:
    """Confusable concept scenario for active question-asking experiments."""

    name: str
    train_answers: dict[str, str]
    eval_answers: dict[str, str]


SHARED_OPENING = (
    "Two parties exchange something valuable when an agreed condition is satisfied."
)

# Notice the deliberate structure:
#   - All 4 share the exact same opening statement (high initial entropy!).
#   - Some questions yield identical answers for subsets (e.g. currency=money for 3 of 4),
#     while specific questions cleanly split competing pairs!
DIALOGUE_SCENARIOS: dict[str, DialogueScenario] = {
    "loan": DialogueScenario(
        name="loan",
        train_answers={
            "opening": SHARED_OPENING,
            "ask_repayment": "Yes, the borrower must repay the principal plus interest over scheduled installments.",
            "ask_trigger": "Funds are released upon signing a credit agreement, not after an accident.",
            "ask_intermediary": "Usually issued directly by a bank or lender to the borrower.",
            "ask_currency": "Denominated in standard cash money.",
            "ask_ownership": "Cash transfers temporarily and returns to the lender with interest.",
        },
        eval_answers={
            "opening": SHARED_OPENING,
            "ask_repayment": "The recipient pays back the borrowed money with added interest over time.",
            "ask_trigger": "Triggered by loan approval rather than a loss event.",
            "ask_intermediary": "Direct lender-to-borrower credit relationship.",
            "ask_currency": "Uses standard cash currency.",
            "ask_ownership": "Temporary money transfer repaid back to the lender.",
        },
    ),
    "insurance_claim": DialogueScenario(
        name="insurance_claim",
        train_answers={
            "opening": SHARED_OPENING,
            "ask_repayment": "No repayment is required once the verified loss payout is made.",
            "ask_trigger": "Payout is triggered specifically by an unexpected covered damage or accident event.",
            "ask_intermediary": "Handled between policyholder and insurer after an adjuster verifies damage.",
            "ask_currency": "Denominated in standard cash money.",
            "ask_ownership": "Compensation permanently covers the claimant's financial loss.",
        },
        eval_answers={
            "opening": SHARED_OPENING,
            "ask_repayment": "Zero repayment owed after the claim compensation is paid.",
            "ask_trigger": "Only triggered when an unforeseen accident or covered loss occurs.",
            "ask_intermediary": "Insurer verifies the claim and pays the policyholder.",
            "ask_currency": "Paid out in regular cash currency.",
            "ask_ownership": "Permanent reimbursement for verified damage.",
        },
    ),
    "escrow_purchase": DialogueScenario(
        name="escrow_purchase",
        train_answers={
            "opening": SHARED_OPENING,
            "ask_repayment": "No repayment; buyer pays once to permanently acquire the asset.",
            "ask_trigger": "Release occurs when inspection milestones and title transfer clear.",
            "ask_intermediary": "A neutral third-party escrow agent holds funds safely until both sides deliver.",
            "ask_currency": "Denominated in standard cash money.",
            "ask_ownership": "Title and property ownership transfer permanently from seller to buyer.",
        },
        eval_answers={
            "opening": SHARED_OPENING,
            "ask_repayment": "One-time purchase payment with no future repayment.",
            "ask_trigger": "Completed once title inspection and closing conditions pass.",
            "ask_intermediary": "Trusted neutral escrow custodian safeguards money during closing.",
            "ask_currency": "Settled in cash currency.",
            "ask_ownership": "Permanent transfer of asset title to the buyer.",
        },
    ),
    "barter_trade": DialogueScenario(
        name="barter_trade",
        train_answers={
            "opening": SHARED_OPENING,
            "ask_repayment": "No repayment; goods or services swap directly on the spot.",
            "ask_trigger": "Happens immediately when both traders agree their goods have equal value.",
            "ask_intermediary": "Direct peer-to-peer swap with no bank or escrow middleman.",
            "ask_currency": "No cash money is used at all; physical goods or labor are swapped directly.",
            "ask_ownership": "Both parties permanently trade ownership of their physical items.",
        },
        eval_answers={
            "opening": SHARED_OPENING,
            "ask_repayment": "Direct swap with nothing owed afterwards.",
            "ask_trigger": "Settled immediately once both sides accept the goods offered.",
            "ask_intermediary": "Person-to-person direct exchange without any middleman.",
            "ask_currency": "Completely cashless exchange of physical goods or skills.",
            "ask_ownership": "Each side permanently keeps the item traded by the other.",
        },
    ),
}


class ActiveDialogueEnvironment:
    """Interactive clarifying-question environment for Monty active inference."""

    def __init__(
        self,
        bridge: LLMBridge,
        scenarios: dict[str, DialogueScenario] | None = None,
        *,
        use_llm_responses: bool = True,
        seed: int = 42,
    ) -> None:
        self.bridge = bridge
        self.scenarios = scenarios or DIALOGUE_SCENARIOS
        self.use_llm_responses = (
            use_llm_responses and bridge.config.backend != "mock"
        )
        self.rng = np.random.default_rng(seed)
        self._active: DialogueScenario | None = None
        self._split: str = "train"

    @property
    def available_questions(self) -> list[str]:
        return list(CLARIFYING_QUESTIONS)

    def reset(self, scenario_name: str, *, split: str = "train") -> LanguageObservation:
        if scenario_name not in self.scenarios:
            raise KeyError(f"Unknown scenario '{scenario_name}'")
        self._active = self.scenarios[scenario_name]
        self._split = split
        return self.step("opening")

    def step(self, question: str) -> LanguageObservation:
        if self._active is None:
            raise RuntimeError("Call reset() before step().")
        if question not in QUESTION_OFFSETS:
            raise ValueError(f"Unknown question '{question}'")

        answers = (
            self._active.train_answers
            if self._split == "train"
            else self._active.eval_answers
        )
        base_answer = answers[question]

        if self.use_llm_responses and question != "opening":
            text = self.bridge.generate_text(
                prompt=(
                    f"Question asked: {question}\n"
                    f"Ground-truth answer: {base_answer}\n"
                    f"Rephrase concisely (<= 20 words) WITHOUT naming '{self._active.name}'."
                ),
                system_instruction="You answer clarifying questions in a blind disambiguation game.",
                temperature=0.3,
            )
        else:
            text = base_answer

        return LanguageObservation(
            text=text,
            action_taken=question,
            relation_tag=question,
            explicit_location=QUESTION_OFFSETS[question].copy(),
            confidence=1.0,
        )

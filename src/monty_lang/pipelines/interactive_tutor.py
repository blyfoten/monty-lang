"""Closed-loop Conversational Touch & Curiosity Self-Play (Monty <-> LLM + SymPy).

Implements sensorimotor feedback in language/math/mechanics space:
  1. Monty starts with partial and *deliberately flawed* beliefs on 6 mechanical
     and mathematical laws.
  2. Using intrinsic curiosity (highest unresolved prediction error), Monty emits
     conversational motor actions (``test_counterfactual``, ``probe_boundary``,
     ``attempt_transfer``) to poke the LLM + SymPy environment.
  3. SymPy verifies exact equations symbolically and the LLM responds with
     grounded tactile feedback (``confirmed`` vs. ``rejected`` + correction).
  4. Monty measures its forward ``prediction_error``, revises its LTM graph
     online, and stores rejected misconceptions as repulsive negative boundaries.
  5. After wiping the LLM and reloading Monty's LTM ``.pkl``, held-out unseen
     counterfactual probes verify whether Monty genuinely improved from touch.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from monty_lang.envs.sympy_verifier import (
    MECHANICAL_MATH_LAWS,
    PERTURBATION_DOWN_ROLE,
    PERTURBATION_UP_ROLE,
    MechanicalMathLaw,
    SymPyCheckResult,
    verify_law_with_sympy,
)
from monty_lang.learning.relational_lm import RelationalMontyAgent
from monty_lang.llm_bridge.client import LLMBridge

ActionKind = Literal["test_counterfactual", "probe_boundary", "attempt_transfer"]
ContactStatus = Literal["confirmed", "partial", "rejected"]


@dataclass
class ConversationalAction:
    """One motor output emitted by Monty into the conversational environment."""

    law_id: str
    action_type: ActionKind
    target_role: str
    utterance: str
    claimed_direction: str | None = None


@dataclass
class TactileFeedback:
    """Sensory resistance + exact symbolic check returned to Monty."""

    contact_status: ContactStatus
    reply_text: str
    prediction_error_before: float
    prediction_error_after: float
    sympy_result: SymPyCheckResult | None = None


@dataclass
class SelfPlayTurnLog:
    turn: int
    law_id: str
    action_type: str
    contact_status: str
    pred_error_before: float
    pred_error_after: float
    sympy_exact: str | None
    utterance: str
    feedback_reply: str


@dataclass
class SelfPlayReport:
    pre_touch_accuracy: float
    post_touch_accuracy: float
    pre_touch_mean_margin: float
    post_touch_mean_margin: float
    round1_mean_pred_error: float
    final_round_mean_pred_error: float
    total_turns: int
    rejections_corrected: int
    sympy_checks_run: int
    checkpoint_verified: bool
    per_law: list[dict[str, Any]]
    turns: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _resolve_perturbation_role(
    agent: RelationalMontyAgent,
    law_id: str,
    preferred_role: str,
) -> str:
    """Use action-conditioned role if present in LTM, else fall back to legacy 'perturbation'."""
    g = agent.lms[0].ltm.get(law_id)
    if g is not None and preferred_role in g.node_vecs:
        return preferred_role
    if g is not None and "perturbation" in g.node_vecs:
        return "perturbation"
    return preferred_role


def _evaluate_held_out_laws(
    agent: RelationalMontyAgent,
    laws: dict[str, MechanicalMathLaw],
) -> tuple[float, float, dict[str, dict[str, Any]]]:
    """Blind evaluation: does Monty score unseen true counterfactuals above false ones?"""
    hits: list[float] = []
    margins: list[float] = []
    details: dict[str, dict[str, Any]] = {}

    for law_id, law in laws.items():
        slot = _resolve_perturbation_role(agent, law_id, PERTURBATION_UP_ROLE)
        # Combine evidence on both action-conditioned perturbation and boundary slots
        true_score = agent.score_claim(law_id, slot, law.held_out_true) + (
            0.35 * agent.score_claim(law_id, "boundary", law.held_out_true)
        )
        false_score = agent.score_claim(law_id, slot, law.held_out_false) + (
            0.35 * agent.score_claim(law_id, "boundary", law.held_out_false)
        )
        margin = true_score - false_score
        ok = margin > 0.0
        hits.append(1.0 if ok else 0.0)
        margins.append(margin)
        details[law_id] = {
            "true_score": round(true_score, 3),
            "false_score": round(false_score, 3),
            "margin": round(margin, 3),
            "correct": ok,
        }

    return float(np.mean(hits)), float(np.mean(margins)), details


def _evaluate_inverse_laws(
    agent: RelationalMontyAgent,
    laws: dict[str, MechanicalMathLaw],
) -> tuple[float, float, dict[str, dict[str, Any]]]:
    """Blind evaluation on unseen scale_down (inverse-direction) probes constructed during REM."""
    hits: list[float] = []
    margins: list[float] = []
    details: dict[str, dict[str, Any]] = {}

    for law_id, law in laws.items():
        if law.held_out_down_true is None or law.held_out_down_false is None:
            continue
        true_score = agent.score_claim(
            law_id, PERTURBATION_DOWN_ROLE, law.held_out_down_true
        )
        false_score = agent.score_claim(
            law_id, PERTURBATION_DOWN_ROLE, law.held_out_down_false
        )
        margin = true_score - false_score
        ok = margin > 0.0
        hits.append(1.0 if ok else 0.0)
        margins.append(margin)
        details[law_id] = {
            "true_score": round(true_score, 3),
            "false_score": round(false_score, 3),
            "margin": round(margin, 3),
            "correct": ok,
        }

    if not hits:
        return 0.0, 0.0, {}
    return float(np.mean(hits)), float(np.mean(margins)), details


class InteractiveTutorLoop:
    """Autonomous closed-loop conversational touch trainer (Monty <-> LLM + SymPy)."""

    def __init__(
        self,
        bridge: LLMBridge,
        *,
        laws: dict[str, MechanicalMathLaw] | None = None,
        num_lms: int = 3,
        seed: int = 42,
    ) -> None:
        self.bridge = bridge
        self.laws = laws or MECHANICAL_MATH_LAWS
        self.num_lms = num_lms
        self.seed = seed
        self.agent = RelationalMontyAgent(
            bridge,
            num_lms=num_lms,
            subspace_dim=min(192, bridge.config.embedding_dim),
            seed=seed,
        )
        # Track per-law curiosity state: remaining actions + last prediction error
        self._pending_actions: dict[str, list[ActionKind]] = {}
        self._curiosity_error: dict[str, float] = {}
        self._current_belief_text: dict[str, str] = {}

    def seed_naive_beliefs(self) -> None:
        """Initialize Monty with basic definitions + flawed physical/math intuitions."""
        for law_id, law in self.laws.items():
            self.agent.start_episode(mode="train", target_name=law_id)
            self.agent.step_text("define", law.initial_define)
            # Seed Monty's initial *wrong* intuition on the action-conditioned perturbation slot!
            self.agent.step_text(PERTURBATION_UP_ROLE, law.initial_misconception)
            self.agent.end_episode()

            self._current_belief_text[law_id] = law.initial_misconception
            self._pending_actions[law_id] = [
                "test_counterfactual",
                "probe_boundary",
                "attempt_transfer",
            ]
            # High initial curiosity across all untested laws
            self._curiosity_error[law_id] = 1.0

    def _select_next_action(self) -> ConversationalAction | None:
        """Curiosity-driven motor policy: pick the law with highest unresolved surprise."""
        available = [lid for lid, acts in self._pending_actions.items() if acts]
        if not available:
            return None
        # Highest unresolved error first (tie-break deterministically by law order)
        law_id = max(available, key=lambda lid: self._curiosity_error.get(lid, 0.0))
        action_type = self._pending_actions[law_id].pop(0)
        law = self.laws[law_id]

        if action_type == "test_counterfactual":
            return ConversationalAction(
                law_id=law_id,
                action_type="test_counterfactual",
                target_role=PERTURBATION_UP_ROLE,
                utterance=(
                    f"Testing my hypothesis for {law_id}: '{self._current_belief_text[law_id]}'. "
                    f"{law.probe_question}"
                ),
                claimed_direction=law.probe_direction_claimed,
            )

        if action_type == "probe_boundary":
            return ConversationalAction(
                law_id=law_id,
                action_type="probe_boundary",
                target_role="boundary",
                utterance=(
                    f"Probing boundaries of {law_id} ({law.equation_str}): "
                    "What physical or mathematical invariant forbids my previous misconception?"
                ),
            )

        return ConversationalAction(
            law_id=law_id,
            action_type="attempt_transfer",
            target_role=PERTURBATION_UP_ROLE,
            utterance=(
                f"Checking updated grasp of {law_id}: '{self._current_belief_text[law_id]}'. "
                "Confirm with one crisp physical/mathematical restatement."
            ),
        )

    def _step_environment(self, action: ConversationalAction) -> tuple[ContactStatus, str, SymPyCheckResult | None]:
        """Execute Monty's conversational poke against SymPy + the LLM partner."""
        law = self.laws[action.law_id]

        if action.action_type == "test_counterfactual":
            sym_res = verify_law_with_sympy(
                action.law_id, action.claimed_direction or "increase"
            )
            status: ContactStatus = "confirmed" if sym_res.passed else "rejected"
            if self.bridge.config.backend == "mock":
                reply = sym_res.truth_statement
            else:
                reply = self.bridge.generate_text(
                    prompt=(
                        f"Student hypothesis: {action.utterance}\n"
                        f"Exact SymPy check: {sym_res.exact_expression} | {sym_res.misconception_rebuttal}\n"
                        f"Ground-truth law: {law.true_perturbation}\n"
                        "Give a direct, concrete 1-sentence correction (<= 24 words) stating the exact directional scaling."
                    ),
                    system_instruction="You are a precise physics/math tutor providing tactile error-correcting feedback.",
                    temperature=0.2,
                )
                reply = reply.strip() or sym_res.truth_statement
            return status, reply, sym_res

        if action.action_type == "probe_boundary":
            if self.bridge.config.backend == "mock":
                reply = law.true_boundary
            else:
                reply = self.bridge.generate_text(
                    prompt=(
                        f"Law: {law.law_id} ({law.equation_str})\n"
                        f"Reference boundary invariant: {law.true_boundary}\n"
                        "Explain in one crisp sentence (<= 24 words) what is strictly impossible or conserved here."
                    ),
                    system_instruction="You are a concise physics/math tutor stating exact conservation boundaries.",
                    temperature=0.2,
                )
                reply = reply.strip() or law.true_boundary
            return "confirmed", reply, None

        # attempt_transfer: Monty tests its newly revised understanding and gets confirmation
        sym_res = verify_law_with_sympy(action.law_id, "decrease" if action.law_id != "hooke_spring_energy" else "4x")
        if self.bridge.config.backend == "mock":
            reply = law.true_perturbation
        else:
            reply = self.bridge.generate_text(
                prompt=(
                    f"Student revised claim: {action.utterance}\n"
                    f"Verified equation: {law.equation_str} ({sym_res.exact_expression})\n"
                    f"Core principle: {law.true_perturbation}\n"
                    "Confirm the revised rule in one clear sentence (<= 24 words) describing how scaling the input affects the output."
                ),
                system_instruction="You confirm correct physics/math reasoning concisely.",
                temperature=0.2,
            )
            reply = reply.strip() or law.true_perturbation
        return "confirmed", reply, sym_res

    def run(
        self,
        *,
        checkpoint_dir: str | Path | None = None,
    ) -> SelfPlayReport:
        """Run full Before -> Closed-Loop Self-Play -> Context-Wipe -> After experiment."""
        self.seed_naive_beliefs()

        # 1. Pre-Touch blind held-out evaluation (before talking to LLM / SymPy)
        pre_acc, pre_margin, pre_details = _evaluate_held_out_laws(self.agent, self.laws)

        # 2. Autonomous closed-loop conversational touch
        turn_logs: list[SelfPlayTurnLog] = []
        round1_errors: list[float] = []
        final_round_errors: list[float] = []
        rejections = 0
        sympy_count = 0
        turn_idx = 0

        while True:
            action = self._select_next_action()
            if action is None:
                break
            turn_idx += 1

            status, reply_text, sym_res = self._step_environment(action)
            if sym_res is not None:
                sympy_count += 1
            if status == "rejected":
                rejections += 1

            # Monty measures pre-update prediction error & refines its LTM online!
            rejected_text = (
                self._current_belief_text[action.law_id]
                if status == "rejected"
                else None
            )
            err_before = self.agent.refine_from_feedback(
                action.law_id,
                action.target_role,
                reply_text,
                accepted=(status == "confirmed"),
                rejected_text=rejected_text,
            )
            err_after = self.agent.prediction_error(
                action.law_id, action.target_role, reply_text
            )

            # Update curiosity priority & current working belief text
            self._curiosity_error[action.law_id] = err_after + (
                0.35 if status == "rejected" else 0.0
            )
            if action.target_role == PERTURBATION_UP_ROLE:
                self._current_belief_text[action.law_id] = reply_text

            if action.action_type == "test_counterfactual":
                round1_errors.append(err_before)
            elif action.action_type == "attempt_transfer":
                final_round_errors.append(err_before)

            turn_logs.append(
                SelfPlayTurnLog(
                    turn=turn_idx,
                    law_id=action.law_id,
                    action_type=action.action_type,
                    contact_status=status,
                    pred_error_before=round(err_before, 4),
                    pred_error_after=round(err_after, 4),
                    sympy_exact=sym_res.exact_expression if sym_res else None,
                    utterance=action.utterance,
                    feedback_reply=reply_text,
                )
            )

        # 3. Context wipe + checkpoint persistence check
        ckpt_ok = False
        eval_agent = self.agent
        if checkpoint_dir is not None:
            ckpt = Path(checkpoint_dir) / "self_play_ltm.pkl"
            self.agent.save(ckpt)
            fresh = RelationalMontyAgent(
                self.bridge,
                num_lms=self.num_lms,
                subspace_dim=min(192, self.bridge.config.embedding_dim),
                seed=self.seed,
            )
            fresh.load(ckpt)
            eval_agent = fresh
            ckpt_ok = len(fresh.known_concepts) == len(self.laws)

        # 4. Post-Touch blind held-out evaluation
        post_acc, post_margin, post_details = _evaluate_held_out_laws(eval_agent, self.laws)

        per_law = [
            {
                "law_id": lid,
                "domain": law.domain,
                "pre_ok": pre_details[lid]["correct"],
                "pre_margin": pre_details[lid]["margin"],
                "post_ok": post_details[lid]["correct"],
                "post_margin": post_details[lid]["margin"],
                "margin_gain": round(
                    post_details[lid]["margin"] - pre_details[lid]["margin"], 3
                ),
            }
            for lid, law in self.laws.items()
        ]

        return SelfPlayReport(
            pre_touch_accuracy=pre_acc,
            post_touch_accuracy=post_acc,
            pre_touch_mean_margin=round(pre_margin, 3),
            post_touch_mean_margin=round(post_margin, 3),
            round1_mean_pred_error=round(float(np.mean(round1_errors)), 4),
            final_round_mean_pred_error=round(float(np.mean(final_round_errors)), 4),
            total_turns=turn_idx,
            rejections_corrected=rejections,
            sympy_checks_run=sympy_count,
            checkpoint_verified=ckpt_ok,
            per_law=per_law,
            turns=[asdict(t) for t in turn_logs],
        )

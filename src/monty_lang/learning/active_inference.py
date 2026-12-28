"""Stage 5 Component B: Active Hypothesis Testing & Closed-Loop Recognition.

Implements Astra Section 6 & Section 9.6:
  - Bounded double-buffered hypothesis beam (max 64 hypotheses, 16 candidate actions,
    16 outcomes/action, 32 steps) with per-frame diversity quotas.
  - Explicit separation of open-world UNMENTIONED (neutral) vs confirmed OBSERVED / ABSENT.
  - Vectorized Expected Information Gain per unit cost:
        a* = argmax_a (H(H) - E_{o|a}[H(H | o, a)]) / C(a)
  - Calibrated stopping & abstention on indistinguishable hypotheses.
  - Four selectable policies for falsifiable comparison:
        "eig", "random", "fixed", "most_probable_feature".
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol

import numpy as np
import numpy.typing as npt

from monty_lang.storage.action_models import ActionModelStore, HypothesisBeam
from monty_lang.storage.object_frames import ObjectFrameStore

MAX_HYPOTHESES = 64
MAX_CANDIDATE_ACTIONS = 16
MAX_OUTCOMES_PER_ACTION = 16
MAX_INFERENCE_STEPS = 32

ObservationStatus = Literal["observed", "absent", "unmentioned"]
PolicyName = Literal["eig", "random", "fixed", "most_probable_feature"]
RecognitionStatus = Literal[
    "RECOGNIZED",
    "ABSTAIN_INDISTINGUISHABLE",
    "ABSTAIN_BUDGET",
    "CONTINUE",
]


class ActiveEnvironment(Protocol):
    """Minimal deterministic hidden-object environment interface (Astra Section 9.6)."""

    def observe(self, pose: str | int) -> tuple[str, ObservationStatus] | str:
        """Observe the current or specified pose, returning feature name (and optional status)."""
        ...

    def move(self, action: str | int) -> tuple[str, ObservationStatus] | str:
        """Execute a movement/inspection action and return the resulting observation."""
        ...


@dataclass(frozen=True, slots=True)
class ActiveInferenceConfig:
    max_hypotheses: int = MAX_HYPOTHESES
    max_per_frame: int = 8
    max_candidate_actions: int = MAX_CANDIDATE_ACTIONS
    max_outcomes_per_action: int = MAX_OUTCOMES_PER_ACTION
    max_steps: int = MAX_INFERENCE_STEPS
    confidence_threshold: float = 0.88
    margin_threshold: float = 0.45
    abstain_entropy_threshold: float = 0.35
    min_eig_threshold: float = 1e-3
    unmentioned_penalty: float = 0.0
    contradiction_floor: float = 1e-4
    cost_exponent: float = 1.0


@dataclass(frozen=True, slots=True)
class StepTrace:
    step: int
    action_id: int
    action_name: str
    outcome_name: str
    status: ObservationStatus
    eig_bits: float
    action_cost: float
    entropy_bits: float
    top_frame: str
    top_prob: float


@dataclass(slots=True)
class RecognitionResult:
    status: RecognitionStatus
    predicted_frame: str | None
    predicted_frame_id: int | None
    confidence: float
    runner_up_prob: float
    entropy_bits: float
    num_observations: int
    total_cost: float
    policy: str
    elapsed_ms: float
    posterior_by_frame: dict[str, float] = field(default_factory=dict)
    trace: list[StepTrace] = field(default_factory=list)


class ActiveInferenceEngine:
    """CPU-efficient closed-loop active hypothesis testing engine."""

    def __init__(
        self,
        action_models: ActionModelStore,
        *,
        object_frames: ObjectFrameStore | None = None,
        config: ActiveInferenceConfig | None = None,
    ) -> None:
        self.action_models = action_models
        self.object_frames = object_frames
        self.config = config or ActiveInferenceConfig()
        self.beam = HypothesisBeam(capacity=self.config.max_hypotheses)
        self.seen_actions: set[int] = set()
        self.observed_features: dict[int, int] = {}
        self._history_counter = 0

    def reset(
        self,
        *,
        frame_ids: Sequence[int] | None = None,
        pose_ids: Sequence[int] | None = None,
        log_priors: Sequence[float] | None = None,
    ) -> None:
        """Initialize the double-buffered hypothesis beam with candidate frames."""
        self.seen_actions.clear()
        self.observed_features.clear()
        self._history_counter = 0

        nf = self.action_models.num_frames
        if nf == 0:
            self.beam.clear()
            return

        if frame_ids is None:
            f_arr = np.arange(nf, dtype=np.uint32)
        else:
            f_arr = np.asarray(frame_ids, dtype=np.uint32)

        if pose_ids is None:
            p_arr = np.zeros(len(f_arr), dtype=np.uint32)
        else:
            p_arr = np.asarray(pose_ids, dtype=np.uint32)

        if log_priors is None:
            lw_arr = np.full(len(f_arr), -math.log(max(1, len(f_arr))), dtype=np.float32)
        else:
            lw_arr = np.asarray(log_priors, dtype=np.float32)

        self.beam.load(f_arr, p_arr, lw_arr)
        if self.beam.count > self.config.max_hypotheses:
            self.beam.prune_with_diversity(self.config.max_hypotheses, self.config.max_per_frame)

    def assimilate(
        self,
        action_id: int,
        outcome_id: int | None,
        *,
        status: ObservationStatus = "observed",
        mark_seen: bool = True,
    ) -> float:
        """Update hypothesis beam log-weights in place via double-buffered swap.

        Explicitly distinguishes:
          - status == "unmentioned": open-world neutral (unmentioned_penalty, default 0.0)
          - status == "observed": log P(outcome | frame, action)
          - status == "absent": confirmed absence (uses "none" outcome or contradiction floor)

        Returns the updated frame posterior entropy in bits.
        """
        if mark_seen and action_id >= 0:
            self.seen_actions.add(action_id)

        n = self.beam.count
        if n == 0:
            return 0.0

        # Open-world unmentioned: do not penalize hypotheses for features not yet inspected
        if status == "unmentioned":
            if self.config.unmentioned_penalty != 0.0:
                cur = self.beam.active
                dst = self.beam.scratch
                dst[:n] = cur
                dst["log_weight"][:n] += np.float32(self.config.unmentioned_penalty)
                self.beam.commit_scratch(n)
            return self.beam.frame_entropy(self.action_models.num_frames)

        cur = self.beam.active
        dst = self.beam.scratch
        dst[:n] = cur
        frames = cur["frame"].astype(np.intp, copy=False)

        log_prob_mat = self.action_models.log_prob_matrix
        no = self.action_models.num_outcomes
        floor_ll = float(math.log(max(self.config.contradiction_floor, 1e-7)))

        if status == "absent":
            none_id = self.action_models.outcome_to_id.get("none")
            if none_id is not None and 0 <= action_id < self.action_models.num_actions:
                ll = log_prob_mat[frames, action_id, none_id]
            else:
                ll = np.full(n, floor_ll, dtype=np.float32)
        else:
            if outcome_id is not None and 0 <= outcome_id < no and 0 <= action_id < self.action_models.num_actions:
                ll = log_prob_mat[frames, action_id, outcome_id]
            else:
                other_id = self.action_models.outcome_to_id.get("__OTHER__")
                if other_id is not None and 0 <= action_id < self.action_models.num_actions:
                    ll = log_prob_mat[frames, action_id, other_id]
                else:
                    ll = np.full(n, floor_ll, dtype=np.float32)

        # Optional Stage 4 cross-pose dependency modulation if ObjectFrameStore is attached
        if self.object_frames is not None and outcome_id is not None:
            self.observed_features[action_id] = outcome_id

        self._history_counter += 1
        dst["log_weight"][:n] = cur["log_weight"] + ll
        # Keep log_weights numerically centered near 0
        max_lw = float(np.max(dst["log_weight"][:n]))
        dst["log_weight"][:n] -= np.float32(max_lw)
        dst["history_id"][:n] = np.uint32(self._history_counter)
        self.beam.commit_scratch(n)

        if self.beam.count > self.config.max_hypotheses:
            self.beam.prune_with_diversity(self.config.max_hypotheses, self.config.max_per_frame)

        return self.beam.frame_entropy(self.action_models.num_frames)

    def candidate_actions(
        self,
        available_actions: Sequence[int] | None = None,
    ) -> npt.NDArray[np.int32]:
        """Return bounded array of candidate unvisited action IDs (<= max_candidate_actions)."""
        na = self.action_models.num_actions
        if available_actions is None:
            cands = [a for a in range(na) if a not in self.seen_actions]
        else:
            cands = [int(a) for a in available_actions if 0 <= int(a) < na and int(a) not in self.seen_actions]
        if len(cands) > self.config.max_candidate_actions:
            cands = cands[: self.config.max_candidate_actions]
        return np.asarray(cands, dtype=np.int32)

    def evaluate_actions_eig(
        self,
        candidate_actions: Sequence[int] | npt.NDArray[np.int32] | None = None,
    ) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Vectorized EIG(a) and EIG(a) / C(a) for all candidate actions.

        Complexity: O(K * A * O) in contiguous float32/float64 NumPy ops.
        Returns (action_ids, eig_bits, eig_per_cost).
        """
        if candidate_actions is None:
            a_ids = self.candidate_actions()
        else:
            a_ids = np.asarray(candidate_actions, dtype=np.int32)
        if len(a_ids) == 0 or self.beam.count == 0:
            empty = np.zeros(0, dtype=np.float64)
            return a_ids, empty, empty

        cur = self.beam.active
        frames = cur["frame"].astype(np.intp, copy=False)
        p_h = self.beam.posterior()  # (K,)

        # Mutual information identity: EIG(a) = H(O | a) - sum_h p(h) * H(O | h, a)
        nf = self.action_models.num_frames
        p_f = np.bincount(frames, weights=p_h, minlength=nf).astype(np.float32, copy=False)
        nz = np.flatnonzero(p_f > 1e-9)
        p_nz = p_f[nz]
        p_o = np.tensordot(p_nz, self.action_models.prob_matrix[nz][:, a_ids, :], axes=([0], [0])).astype(
            np.float64, copy=False
        )
        h_o = -np.sum(p_o * np.log2(np.maximum(p_o, 1e-12)), axis=1)
        h_o_given_h = np.dot(p_nz.astype(np.float64), self.action_models.cond_entropy_bits[nz][:, a_ids])
        eig = np.maximum(0.0, h_o - h_o_given_h)

        costs = np.maximum(1e-3, self.action_models.action_costs[a_ids].astype(np.float64))
        if self.config.cost_exponent != 1.0:
            costs = np.power(costs, self.config.cost_exponent)
        scores = eig / costs
        return a_ids, eig, scores

    def select_action(
        self,
        *,
        policy: PolicyName = "eig",
        available_actions: Sequence[int] | None = None,
        fixed_sequence: Sequence[int] | None = None,
        rng: np.random.Generator | None = None,
    ) -> tuple[int | None, float]:
        """Select next action ID and its expected information gain (bits)."""
        a_ids = self.candidate_actions(available_actions)
        if len(a_ids) == 0:
            return None, 0.0

        if policy == "eig":
            a_ids, eigs, scores = self.evaluate_actions_eig(a_ids)
            best_idx = int(np.argmax(scores))
            return int(a_ids[best_idx]), float(eigs[best_idx])

        if policy == "random":
            gen = rng if rng is not None else np.random.default_rng(0)
            pick = int(a_ids[int(gen.integers(0, len(a_ids)))])
            _, eigs, _ = self.evaluate_actions_eig(np.array([pick], dtype=np.int32))
            return pick, float(eigs[0]) if len(eigs) > 0 else 0.0

        if policy == "fixed":
            if fixed_sequence:
                cand_set = {int(x) for x in a_ids}
                for a in fixed_sequence:
                    if int(a) in cand_set:
                        _, eigs, _ = self.evaluate_actions_eig(np.array([int(a)], dtype=np.int32))
                        return int(a), float(eigs[0]) if len(eigs) > 0 else 0.0
            pick = int(a_ids[0])
            return pick, 0.0

        if policy == "most_probable_feature":
            # Naive greedy confirmation baseline: pick action with highest max_o P(o | a)
            cur = self.beam.active
            frames = cur["frame"].astype(np.intp, copy=False)
            p_h = self.beam.posterior()
            p_ho = self.action_models.prob_matrix[frames][:, a_ids, :].astype(np.float64, copy=False)
            p_o = np.tensordot(p_h, p_ho, axes=([0], [0]))  # (A, O)
            max_prob = np.max(p_o, axis=1)
            best_idx = int(np.argmax(max_prob))
            pick = int(a_ids[best_idx])
            _, eigs, _ = self.evaluate_actions_eig(np.array([pick], dtype=np.int32))
            return pick, float(eigs[0]) if len(eigs) > 0 else 0.0

        raise ValueError(f"Unknown policy: {policy!r}")

    def top_frames(self) -> tuple[int | None, float, float, float]:
        """Return (top_frame_id, top_prob, runner_up_prob, frame_entropy_bits)."""
        nf = self.action_models.num_frames
        if nf == 0 or self.beam.count == 0:
            return None, 0.0, 0.0, 0.0
        fp = self.beam.frame_posterior(nf)
        order = np.argsort(-fp, kind="stable")
        top_id = int(order[0])
        top_p = float(fp[top_id])
        second_p = float(fp[int(order[1])]) if nf > 1 else 0.0
        nz = fp[fp > 1e-15]
        ent = float(-np.sum(nz * np.log2(nz))) if len(nz) > 0 else 0.0
        return top_id, top_p, second_p, ent

    def check_stopping(
        self,
        *,
        steps_taken: int,
        max_steps: int,
        max_remaining_eig: float | None = None,
    ) -> RecognitionStatus:
        """Decide whether to RECOGNIZE, ABSTAIN, or CONTINUE."""
        top_id, top_p, second_p, ent = self.top_frames()
        if top_id is None:
            return "ABSTAIN_INDISTINGUISHABLE"

        margin = top_p - second_p
        if top_p >= self.config.confidence_threshold and margin >= self.config.margin_threshold:
            return "RECOGNIZED"

        if max_remaining_eig is not None and max_remaining_eig < self.config.min_eig_threshold:
            # No remaining action can separate the surviving hypotheses -> calibrated abstention
            return "ABSTAIN_INDISTINGUISHABLE"

        if steps_taken >= max_steps:
            if ent > self.config.abstain_entropy_threshold or top_p < self.config.confidence_threshold:
                return "ABSTAIN_BUDGET"
            return "RECOGNIZED"

        return "CONTINUE"

    def recognize(
        self,
        env: ActiveEnvironment,
        *,
        initial_pose: str | None = "root",
        policy: PolicyName = "eig",
        max_steps: int = 10,
        available_actions: Sequence[int] | None = None,
        fixed_sequence: Sequence[int] | None = None,
        rng: np.random.Generator | None = None,
        record_trace: bool = False,
    ) -> RecognitionResult:
        """Run a complete closed-loop active recognition episode."""
        t0 = time.perf_counter()
        self.reset()
        budget = min(int(max_steps), self.config.max_steps)
        trace: list[StepTrace] = []
        num_obs = 0
        total_cost = 0.0

        def _parse_obs(raw: tuple[str, ObservationStatus] | str) -> tuple[str, ObservationStatus]:
            if isinstance(raw, tuple):
                return str(raw[0]), raw[1]
            return str(raw), "observed"

        # Optional initial observation at root pose (counts as observation #1 if present)
        if initial_pose is not None:
            raw_init = env.observe(initial_pose)
            feat, obs_status = _parse_obs(raw_init)
            aid = self.action_models.action_to_id.get(initial_pose, -1)
            oid = self.action_models.outcome_to_id.get(feat)
            ent = self.assimilate(aid, oid, status=obs_status, mark_seen=(aid >= 0))
            num_obs += 1
            c_init = float(self.action_models.action_costs[aid]) if 0 <= aid < self.action_models.num_actions else 1.0
            total_cost += c_init
            top_id, top_p, _, _ = self.top_frames()
            if record_trace:
                trace.append(
                    StepTrace(
                        step=0,
                        action_id=aid,
                        action_name=initial_pose,
                        outcome_name=feat,
                        status=obs_status,
                        eig_bits=0.0,
                        action_cost=c_init,
                        entropy_bits=ent,
                        top_frame=self.action_models.frame_names[top_id] if top_id is not None else "",
                        top_prob=top_p,
                    )
                )

        status: RecognitionStatus = self.check_stopping(steps_taken=num_obs, max_steps=budget)

        step = 1
        while status == "CONTINUE" and num_obs < budget:
            # Check whether any remaining action carries information (for calibrated abstention)
            cands = self.candidate_actions(available_actions)
            if len(cands) == 0:
                status = self.check_stopping(steps_taken=num_obs, max_steps=budget, max_remaining_eig=0.0)
                break

            if policy == "eig":
                a_ids, eigs, scores = self.evaluate_actions_eig(cands)
                max_eig = float(np.max(eigs)) if len(eigs) > 0 else 0.0
                if max_eig < self.config.min_eig_threshold:
                    status = self.check_stopping(steps_taken=num_obs, max_steps=budget, max_remaining_eig=max_eig)
                    break
                best_idx = int(np.argmax(scores))
                aid = int(a_ids[best_idx])
                chosen_eig = float(eigs[best_idx])
            else:
                # For non-EIG baselines, still allow abstention if no action has any EIG left
                aid_opt, chosen_eig = self.select_action(
                    policy=policy,
                    available_actions=cands,
                    fixed_sequence=fixed_sequence,
                    rng=rng,
                )
                if aid_opt is None:
                    status = self.check_stopping(steps_taken=num_obs, max_steps=budget, max_remaining_eig=0.0)
                    break
                aid = aid_opt

            aname = self.action_models.action_names[aid]
            raw_obs = env.move(aname)
            feat, obs_status = _parse_obs(raw_obs)
            oid = self.action_models.outcome_to_id.get(feat)
            ent = self.assimilate(aid, oid, status=obs_status, mark_seen=True)
            num_obs += 1
            acost = float(self.action_models.action_costs[aid])
            total_cost += acost

            top_id, top_p, _, _ = self.top_frames()
            if record_trace:
                trace.append(
                    StepTrace(
                        step=step,
                        action_id=aid,
                        action_name=aname,
                        outcome_name=feat,
                        status=obs_status,
                        eig_bits=chosen_eig,
                        action_cost=acost,
                        entropy_bits=ent,
                        top_frame=self.action_models.frame_names[top_id] if top_id is not None else "",
                        top_prob=top_p,
                    )
                )

            status = self.check_stopping(steps_taken=num_obs, max_steps=budget)
            step += 1

        if status == "CONTINUE":
            status = self.check_stopping(steps_taken=num_obs, max_steps=budget, max_remaining_eig=0.0)

        top_id, top_p, second_p, ent = self.top_frames()
        fp = self.beam.frame_posterior(self.action_models.num_frames)
        posterior_map = {
            self.action_models.frame_names[i]: float(fp[i])
            for i in range(self.action_models.num_frames)
        }
        pred_id = top_id if status == "RECOGNIZED" else None
        pred_name = self.action_models.frame_names[pred_id] if pred_id is not None else None
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return RecognitionResult(
            status=status,
            predicted_frame=pred_name,
            predicted_frame_id=pred_id,
            confidence=top_p,
            runner_up_prob=second_p,
            entropy_bits=ent,
            num_observations=num_obs,
            total_cost=total_cost,
            policy=policy,
            elapsed_ms=elapsed_ms,
            posterior_by_frame=posterior_map,
            trace=trace,
        )

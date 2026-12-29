"""Stage 5 Component B: Active Hypothesis Testing & Closed-Loop Recognition.

Implements Astra Section 6 & Section 9.6:
  - Bounded double-buffered hypothesis beam (max 64 hypotheses, 16 candidate actions,
    16 outcomes/action, 32 steps) with per-frame diversity quotas. The bounds limit work, not
    what can be concluded: hypotheses are admitted by score with the rest held in reserve, and
    actions are shortlisted by how informative they are.
  - With object frames attached, predictions depend on the features observed so far (Stage 4
    dependencies) and on where in the frame each hypothesis places the sensor (transitions).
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
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

import numpy as np
import numpy.typing as npt

from monty_lang.storage.action_models import (
    HYPOTHESIS_DTYPE,
    INSPECT_PREFIX,
    ActionModelStore,
    HypothesisBeam,
)
from monty_lang.storage.object_frames import ObjectFrameStore, TransitionPrediction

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


_Row = npt.NDArray[np.float64]


class _FrameDynamics:
    """What a Stage 4 object-frame model adds to frame-level action models.

    An action that names a place in a frame ("inspect:<path>") puts the sensor at that pose. Its
    compiled outcome model is reweighted by the frame's dependencies on the features seen at other
    poses. An action that names one of the frame's transitions leads from the current pose to the
    destinations learned for it, and what is sensed there is predicted by the destination. In any
    other case the frame-level model applies and the sensor stays where it is.
    """

    def __init__(self, models: ActionModelStore, frames: ObjectFrameStore) -> None:
        self.models = models
        self.frames = frames
        self._feature = [frames.feature_to_id.get(name) for name in models.outcome_names]
        self._outcome = {f: o for o, f in enumerate(self._feature) if f is not None}
        self._operator = [frames.action_to_id.get(name) for name in models.action_names]
        self._location: dict[tuple[int, int], int | None] = {}
        # Only then can an action that tells nothing by itself make another one informative.
        self.is_sequential = frames.num_dependencies > 0 or any(o is not None for o in self._operator)

    def root_pose(self, frame: int) -> int:
        record = self.frames.frame_by_concept(self.models.frame_names[frame])
        return 0 if record is None else record.root_pose

    def location(self, frame: int, action: int) -> int | None:
        """The pose an action inspects in a frame, or None if it does not name one."""
        key = (frame, action)
        if key not in self._location:
            self._location[key] = self.frames.resolve_pose_id(
                self.models.frame_names[frame],
                self.models.action_names[action].removeprefix(INSPECT_PREFIX),
            )
        return self._location[key]

    def moves(self, frame: int, pose: int, action: int) -> tuple[TransitionPrediction, ...]:
        """Where a movement action leads from a pose of this frame."""
        operator = self._operator[action]
        if operator is None or self.location(frame, action) is not None:
            return ()
        record = self.frames.frame_by_concept(self.models.frame_names[frame])
        if record is None or self.frames.lookup_pose(record.frame_id, pose) is None:
            return ()
        return self.frames.move(pose, operator)

    def context(self, frame: int, observed: Mapping[int, int]) -> dict[int, int]:
        """Observations (action -> outcome) as the {pose: feature} they mean in one frame.

        Where a movement action led depends on the hypothesis, so it is not part of the context.
        """
        out: dict[int, int] = {}
        for action, outcome in observed.items():
            pose, feature = self.location(frame, action), self._feature[outcome]
            if pose is not None and feature is not None:
                out[pose] = feature
        return out

    def inspected(self, frame: int, action: int, context: Mapping[int, int]) -> _Row | None:
        """P(outcome | frame, inspected place, context), or None if the context changes nothing."""
        pose = self.location(frame, action)
        if pose is None or not context or self.models.get_model(frame, action) is None:
            return None
        base = self.frames.predict_emissions(pose)
        given = self.frames.predict_emissions(pose, {p: f for p, f in context.items() if p != pose})
        if given is base:
            return None
        before = {e.feature_id: e.probability for e in base}
        row = self.models.prob_matrix[frame, action].astype(np.float64)
        for e in given:
            outcome = self._outcome.get(e.feature_id)
            if outcome is not None and before[e.feature_id] > 0.0:
                row[outcome] *= e.probability / before[e.feature_id]
        return row / np.sum(row)

    def sensed_at(self, pose: int, action: int, context: Mapping[int, int]) -> _Row:
        """P(outcome | an action that led to this pose, context)."""
        row = np.zeros(self.models.num_outcomes, dtype=np.float64)
        support = 0
        for e in self.frames.predict_emissions(pose, {p: f for p, f in context.items() if p != pose}):
            column = self.models.outcome_column(action, self._outcome.get(e.feature_id))
            if column is not None:
                row[column] += e.probability
                support += e.count
        return self.models.smoothed(action, row, support)


def _bits(distributions: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Entropy along the last axis."""
    return -np.sum(distributions * np.log2(np.maximum(distributions, 1e-12)), axis=-1)


class ActiveInferenceEngine:
    """CPU-efficient closed-loop active hypothesis testing engine.

    Without ``object_frames`` the outcome models are per frame: a pose is carried along with its
    hypothesis but predicts nothing. With them, poses are pose IDs of that store.
    """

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
        self.beam = HypothesisBeam(
            capacity=self.config.max_hypotheses, max_per_frame=self.config.max_per_frame
        )
        self.seen_actions: set[int] = set()
        # action -> outcome: what later predictions are conditioned on when object frames are attached
        self.observed_features: dict[int, int] = {}
        self._dynamics = None if object_frames is None else _FrameDynamics(action_models, object_frames)
        self._rng = np.random.default_rng(0)
        self._history_counter = 0

    def reset(
        self,
        *,
        frame_ids: Sequence[int] | None = None,
        pose_ids: Sequence[int] | None = None,
        log_priors: Sequence[float] | None = None,
    ) -> None:
        """Initialize the hypothesis beam with candidate frames, by default at their root pose."""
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

        if pose_ids is not None:
            p_arr = np.asarray(pose_ids, dtype=np.uint32)
        elif self._dynamics is not None:
            p_arr = np.array([self._dynamics.root_pose(f) for f in f_arr.tolist()], dtype=np.uint32)
        else:
            p_arr = np.zeros(len(f_arr), dtype=np.uint32)

        if log_priors is None:
            lw_arr = np.full(len(f_arr), -math.log(max(1, len(f_arr))), dtype=np.float32)
        else:
            lw_arr = np.asarray(log_priors, dtype=np.float32)

        self.beam.load(f_arr, p_arr, lw_arr)

    def assimilate(
        self,
        action_id: int,
        outcome_id: int | None,
        *,
        status: ObservationStatus = "observed",
        mark_seen: bool = True,
    ) -> float:
        """Update every hypothesis, admitted or in reserve, and re-rank the beam.

        Explicitly distinguishes:
          - status == "unmentioned": open-world neutral, changes nothing
          - status == "observed": log P(outcome | hypothesis, action)
          - status == "absent": confirmed absence, the outcome "none"

        An outcome the action is not known to have counts as ``__OTHER__``.

        Returns the updated frame posterior entropy in bits.
        """
        if mark_seen and action_id >= 0:
            self.seen_actions.add(action_id)

        if status == "absent":
            outcome_id = self.action_models.outcome_to_id.get("none")
        column = self.action_models.outcome_column(action_id, outcome_id)
        if status != "unmentioned" and column is not None and self.beam.count:
            updated = self._advance(self.beam.hypotheses(), action_id, column, self.observed_features)
            self._history_counter += 1
            self.beam.load(
                updated["frame"], updated["pose"], updated["log_weight"],
                np.full(len(updated), self._history_counter),
            )
            if self._dynamics is not None and outcome_id is not None:
                self.observed_features[action_id] = outcome_id
        return self.beam.frame_entropy(self.action_models.num_frames)

    def _advance(
        self, hypotheses: npt.NDArray[Any], action: int, column: int, observed: Mapping[int, int]
    ) -> npt.NDArray[Any]:
        """The hypotheses after an action produced an outcome: reweighted, and moved with the sensor.

        A movement with several possible destinations splits a hypothesis; hypotheses that end up at
        the same pose of the same frame are merged.
        """
        frames = hypotheses["frame"].astype(np.intp)
        weights = hypotheses["log_weight"] + self.action_models.log_prob_matrix[frames, action, column]
        poses = hypotheses["pose"]
        if (dyn := self._dynamics) is not None:
            merged: dict[tuple[int, int], float] = {}
            contexts = {f: dyn.context(f, observed) for f in set(frames.tolist())}
            rows = {f: dyn.inspected(f, action, context) for f, context in contexts.items()}
            for i, (frame, pose) in enumerate(zip(frames.tolist(), poses.tolist(), strict=True)):
                row, place = rows[frame], dyn.location(frame, action)
                prior = float(hypotheses["log_weight"][i])
                if moves := dyn.moves(frame, pose, action):
                    ends = [
                        (m.destination_pose_id, prior + math.log(max(1e-12, m.probability * float(
                            dyn.sensed_at(m.destination_pose_id, action, contexts[frame])[column]
                        ))))
                        for m in moves
                    ]
                else:
                    weight = float(weights[i]) if row is None else prior + math.log(max(row[column], 1e-7))
                    ends = [(pose if place is None else place, weight)]
                for end, weight in ends:
                    merged[frame, end] = float(np.logaddexp(merged.get((frame, end), -math.inf), weight))
            frames, poses = np.array(list(merged), dtype=np.int64).T
            weights = np.array(list(merged.values()))
        out = np.zeros(len(frames), dtype=HYPOTHESIS_DTYPE)
        out["frame"], out["pose"] = frames, poses
        out["log_weight"] = weights - np.max(weights)  # keep the numbers centered near 0
        return out

    def _unvisited(self, available_actions: Sequence[int] | None) -> npt.NDArray[np.int32]:
        na = self.action_models.num_actions
        actions = range(na) if available_actions is None else (int(a) for a in available_actions)
        return np.array(
            [a for a in actions if 0 <= a < na and a not in self.seen_actions], dtype=np.int32
        )

    def candidate_actions(
        self,
        available_actions: Sequence[int] | None = None,
    ) -> npt.NDArray[np.int32]:
        """The unvisited actions, or the max_candidate_actions with most information per cost."""
        a_ids = self._unvisited(available_actions)
        limit = self.config.max_candidate_actions
        if len(a_ids) > limit:
            _, _, scores = self.evaluate_actions_eig(a_ids)
            a_ids = a_ids[np.sort(np.argsort(-scores, kind="stable")[:limit])]
        return a_ids

    def _predict(
        self, hypotheses: npt.NDArray[Any], a_ids: npt.NDArray[np.int32], observed: Mapping[int, int]
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Per action: the outcome distribution P(o | a), and the expected entropy of P(o | h, a)."""
        am = self.action_models
        lw = hypotheses["log_weight"].astype(np.float64)
        p_h = np.exp(lw - np.max(lw))
        p_h /= np.sum(p_h)
        frames = hypotheses["frame"].astype(np.intp)
        p_f = np.bincount(frames, weights=p_h, minlength=am.num_frames)
        nz = np.flatnonzero(p_f > 1e-9)
        p_nz = p_f[nz]
        # A bounded number of actions at a time keeps the working set small.
        step = self.config.max_candidate_actions
        p_o = np.concatenate([
            np.tensordot(
                p_nz.astype(np.float32), am.prob_matrix[np.ix_(nz, a_ids[i : i + step])], axes=([0], [0])
            )
            for i in range(0, len(a_ids), step)
        ]).astype(np.float64)
        h_o_given_h = p_nz @ am.cond_entropy_bits[np.ix_(nz, a_ids)].astype(np.float64)

        if (dyn := self._dynamics) is not None:
            contexts = {f: dyn.context(f, observed) for f in nz.tolist()}

            def replace(j: int, frame: int, weight: float, row: _Row) -> None:
                p_o[j] += weight * (row - am.prob_matrix[frame, a_ids[j]])
                h_o_given_h[j] += weight * (float(_bits(row)) - float(am.cond_entropy_bits[frame, a_ids[j]]))

            likely = [
                (f, p, w)
                for f, p, w in zip(frames.tolist(), hypotheses["pose"].tolist(), p_h.tolist(), strict=True)
                if w > 1e-9 and f in contexts
            ]
            for j, action in enumerate(a_ids.tolist()):
                for frame, context in contexts.items():
                    row = dyn.inspected(frame, action, context)
                    if row is not None:
                        replace(j, frame, float(p_f[frame]), row)
                for frame, pose, weight in likely:
                    if moves := dyn.moves(frame, pose, action):
                        replace(j, frame, weight, sum(
                            (m.probability * dyn.sensed_at(m.destination_pose_id, action, contexts[frame])
                             for m in moves),
                            np.zeros(am.num_outcomes),
                        ))
            np.maximum(p_o, 0.0, out=p_o)
        return p_o, h_o_given_h

    def _information_gain(
        self, hypotheses: npt.NDArray[Any], a_ids: npt.NDArray[np.int32], observed: Mapping[int, int]
    ) -> npt.NDArray[np.float64]:
        # Mutual information identity: EIG(a) = H(O | a) - sum_h p(h) * H(O | h, a)
        p_o, h_o_given_h = self._predict(hypotheses, a_ids, observed)
        return np.maximum(0.0, _bits(p_o) - h_o_given_h)

    def _two_step_gain(self, a_ids: npt.NDArray[np.int32]) -> npt.NDArray[np.float64]:
        """Expected bits from each action followed by the best next one.

        The next step is evaluated for the max_outcomes_per_action likeliest outcomes, so this can
        only underestimate the gain.
        """
        hypotheses = self.beam.hypotheses()
        p_o, h_o_given_h = self._predict(hypotheses, a_ids, self.observed_features)
        gains = np.maximum(0.0, _bits(p_o) - h_o_given_h)
        if len(a_ids) < 2:
            return gains
        for j, action in enumerate(a_ids.tolist()):
            others = np.delete(a_ids, j)
            for column in np.argsort(-p_o[j], kind="stable")[: self.config.max_outcomes_per_action].tolist():
                if p_o[j, column] > 1e-6:
                    then = self._advance(hypotheses, action, column, self.observed_features)
                    observed = {**self.observed_features, action: column}
                    gains[j] += p_o[j, column] * np.max(self._information_gain(then, others, observed))
        return gains

    def evaluate_actions_eig(
        self,
        candidate_actions: Sequence[int] | npt.NDArray[np.int32] | None = None,
    ) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Vectorized EIG(a) and EIG(a) / C(a) for all candidate actions.

        Complexity: O(K * A * O) in contiguous float32/float64 NumPy ops for the K admitted
        hypotheses. Only if nothing separates those, the reserve is considered as well.
        Returns (action_ids, eig_bits, eig_per_cost).
        """
        if candidate_actions is None:
            a_ids = self.candidate_actions()
        else:
            a_ids = np.asarray(candidate_actions, dtype=np.int32)
        if len(a_ids) == 0 or self.beam.count == 0:
            empty = np.zeros(0, dtype=np.float64)
            return a_ids, empty, empty
        eig = self._information_gain(self.beam.active, a_ids, self.observed_features)
        if np.max(eig) < self.config.min_eig_threshold and self.beam.residual_mass > 0.0:
            eig = self._information_gain(self.beam.hypotheses(), a_ids, self.observed_features)
        return a_ids, eig, self._per_cost(a_ids, eig)

    def _per_cost(
        self, a_ids: npt.NDArray[np.int32], eig: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        costs = np.maximum(1e-3, self.action_models.action_costs[a_ids].astype(np.float64))
        return eig / np.power(costs, self.config.cost_exponent)

    def _most_informative(
        self, available_actions: Sequence[int] | None
    ) -> tuple[int | None, float, float]:
        """(best action by gain per cost, its gain, the largest gain of any available action).

        If no single action tells anything, but observations can change what other actions predict,
        the gain is that of two steps.
        """
        a_ids, eig, scores = self.evaluate_actions_eig(self.candidate_actions(available_actions))
        if len(eig) == 0:
            return None, 0.0, 0.0
        if (
            np.max(eig) < self.config.min_eig_threshold
            and self._dynamics is not None
            and self._dynamics.is_sequential
        ):
            a_ids = self._unvisited(available_actions)
            eig = self._two_step_gain(a_ids)
            scores = self._per_cost(a_ids, eig)
        best = int(np.argmax(scores))
        return int(a_ids[best]), float(eig[best]), float(np.max(eig))

    def select_action(
        self,
        *,
        policy: PolicyName = "eig",
        available_actions: Sequence[int] | None = None,
        fixed_sequence: Sequence[int] | None = None,
        rng: np.random.Generator | None = None,
    ) -> tuple[int | None, float]:
        """Select next action ID and its expected information gain (bits)."""
        if policy == "eig":
            aid, gain, _ = self._most_informative(available_actions)
            return aid, gain

        a_ids = self._unvisited(available_actions)
        if len(a_ids) == 0 or self.beam.count == 0:
            return None, 0.0

        if policy == "random":
            gen = rng if rng is not None else self._rng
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
            p_o, _ = self._predict(self.beam.active, a_ids, self.observed_features)  # (A, O)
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

        # Optional initial observation at root pose (counts as observation #1 if present). A pose
        # that no action model describes could not tell us anything, so it is not paid for.
        aid = -1 if initial_pose is None else self.action_models.action_to_id.get(initial_pose, -1)
        if initial_pose is not None and aid >= 0:
            raw_init = env.observe(initial_pose)
            feat, obs_status = _parse_obs(raw_init)
            oid = self.action_models.outcome_to_id.get(feat)
            ent = self.assimilate(aid, oid, status=obs_status)
            num_obs += 1
            c_init = float(self.action_models.action_costs[aid])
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
            if len(self._unvisited(available_actions)) == 0:
                status = self.check_stopping(steps_taken=num_obs, max_steps=budget, max_remaining_eig=0.0)
                break

            if policy == "eig":
                aid_opt, chosen_eig, max_eig = self._most_informative(available_actions)
                if max_eig < self.config.min_eig_threshold:
                    status = self.check_stopping(steps_taken=num_obs, max_steps=budget, max_remaining_eig=max_eig)
                    break
            else:
                # For non-EIG baselines, still allow abstention if no action has any EIG left
                aid_opt, chosen_eig = self.select_action(
                    policy=policy,
                    available_actions=available_actions,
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

"""Monty Learning Module orchestration for online conceptual language learning.

Wraps one or more real ``tbp.monty`` ``EvidenceGraphLM`` instances so they can:
  1. Learn new linguistic concepts / relational frames online in 1-2 episodes via
     ``update_ltm_from_stm()`` (no backpropagation, no LLM weight updates).
  2. Perform multi-step evidence accumulation and lateral voting across LMs.
  3. Propose information-maximizing semantic actions / clarifying questions by
     comparing the stored reference-frame graphs of the top competing hypotheses.
  4. Persist and reload Long-Term Memory (LTM) checkpoints cleanly for GCP Spot VMs.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from tbp.monty.cmp import Message
from tbp.monty.context import RuntimeContext
from tbp.monty.frameworks.experiments.mode import ExperimentMode
from tbp.monty.frameworks.models.abstract_monty_classes import PrimaryTarget
from tbp.monty.frameworks.models.evidence_matching.learning_module import (
    EvidenceGraphLM,
)

from monty_lang.sensors.language_sm import LanguageSensorModule


@dataclass
class HypothesisSnapshot:
    """Readable summary of Monty's internal belief state at a step."""

    top_concept: str | None
    top_evidence: float
    second_concept: str | None
    second_evidence: float
    margin: float
    entropy: float
    possible_matches: list[str]
    all_evidences: dict[str, float] = field(default_factory=dict)


def _softmax_entropy(scores: dict[str, float], temperature: float = 1.0) -> float:
    if len(scores) <= 1:
        return 0.0
    vals = np.array(list(scores.values()), dtype=np.float64) / max(temperature, 1e-6)
    vals = vals - np.max(vals)
    probs = np.exp(vals)
    probs /= np.sum(probs)
    return float(-np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0))))


class MontyLanguageAgent:
    """High-level agent combining LanguageSensorModule(s) with TBP Monty EvidenceGraphLM(s)."""

    def __init__(
        self,
        sensor_modules: list[LanguageSensorModule],
        *,
        max_match_distance: float = 0.025,
        object_evidence_threshold: float = 1.0,
        x_percent_threshold: float = 20.0,
        max_graph_size: float = 0.3,
        num_model_voxels_per_dim: int = 60,
        seed: int = 42,
    ) -> None:
        if not sensor_modules:
            raise ValueError("At least one LanguageSensorModule is required.")

        self.sensor_modules = {sm.sensor_module_id: sm for sm in sensor_modules}
        self.rng = np.random.RandomState(seed)
        self.ctx = RuntimeContext(rng=self.rng)
        self.mode: ExperimentMode = ExperimentMode.EVAL
        self._current_target: str | None = None

        # Build one real tbp.monty EvidenceGraphLM per sensor module (allowing lateral voting)
        self.lms: dict[str, EvidenceGraphLM] = {}
        for idx, sm in enumerate(sensor_modules):
            lm_id = f"lang_lm_{idx}"
            lm = EvidenceGraphLM(
                max_match_distance=max_match_distance,
                tolerances={sm.sensor_module_id: sm.default_tolerances()},
                feature_weights={sm.sensor_module_id: sm.default_feature_weights()},
                feature_evidence_increment=4,
                evidence_threshold_config="all",
                past_weight=1.0,
                present_weight=1.0,
                vote_weight=0.5,
                object_evidence_threshold=object_evidence_threshold,
                x_percent_threshold=x_percent_threshold,
                max_graph_size=max_graph_size,
                num_model_voxels_per_dim=num_model_voxels_per_dim,
                use_multithreading=False,
            )
            lm.learning_module_id = lm_id
            self.lms[lm_id] = lm

        # Track per-concept action signatures seen during training so the active
        # motor policy can pick high-divergence actions to separate top-2 hypotheses.
        self._action_feature_memory: dict[str, dict[str, list[npt.NDArray[np.float64]]]] = {}

    @property
    def primary_lm(self) -> EvidenceGraphLM:
        return next(iter(self.lms.values()))

    @property
    def known_concepts(self) -> list[str]:
        return list(self.primary_lm.get_all_known_object_ids())

    def start_episode(
        self,
        *,
        mode: ExperimentMode,
        target_name: str | None = None,
    ) -> None:
        """Reset Short-Term Memory (STM) and sensors for a new training or eval episode."""
        self.mode = mode
        self._current_target = target_name
        for sm in self.sensor_modules.values():
            sm.reset()

        primary_target = (
            PrimaryTarget(
                object_name=target_name,
                euler_rotation=np.zeros(3, dtype=np.float64),
                position=np.zeros(3, dtype=np.float64),
                rotation=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
                scale=np.ones(3, dtype=np.float64),
                quat_rotation=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
            )
            if target_name is not None
            else None
        )

        for lm in self.lms.values():
            lm.set_experiment_mode(mode)
            lm.reset_stm()
            lm.fixme_reset_ground_truth(primary_target=primary_target)
            lm.init_from_ltm()

    def step(
        self,
        messages: list[Message],
        *,
        action_name: str | None = None,
    ) -> HypothesisSnapshot:
        """Feed CMP ``Message``(s) into Monty's EvidenceGraphLM(s) and run lateral voting."""
        compute_matches = (
            self.mode is ExperimentMode.EVAL
            or len(self.known_concepts) > 0
        )

        # Route each message to its paired LM
        msg_by_sm = {m.sender_id: m for m in messages}
        sm_ids = list(self.sensor_modules.keys())
        lm_list = list(self.lms.values())

        for sm_id, lm in zip(sm_ids, lm_list, strict=True):
            msg = msg_by_sm.get(sm_id)
            if msg is None:
                continue
            lm.receive(
                ctx=self.ctx,
                sm_percepts=[msg],
                lm_percepts=[],
                lm_contexts=[],
                lm_votes=[],
                compute_possible_matches=compute_matches,
            )

            # Record action-conditional feature signature during training for active policy
            if (
                self.mode is ExperimentMode.TRAIN
                and self._current_target is not None
                and action_name is not None
            ):
                vec = np.asarray(
                    msg.non_morphological_features["semantic_vec"], dtype=np.float64
                )
                self._action_feature_memory.setdefault(self._current_target, {}).setdefault(
                    action_name, []
                ).append(vec)

        # Lateral voting across multiple LMs (Thousand Brains consensus)
        if len(lm_list) > 1 and compute_matches and len(self.known_concepts) > 0:
            raw_votes = [lm.send_out_vote() for lm in lm_list]
            for i, lm in enumerate(lm_list):
                merged_states: dict[str, list[Message]] = {}
                for j, vote in enumerate(raw_votes):
                    if j == i or vote is None:
                        continue
                    for graph_id, msg_list in vote.get("possible_states", {}).items():
                        merged_states.setdefault(graph_id, []).extend(msg_list)
                if merged_states:
                    lm.receive_votes(merged_states)

        return self.inspect_hypotheses()

    def end_episode(self) -> None:
        """Commit STM observations to Long-Term Memory (LTM) if in TRAIN mode."""
        if self.mode is ExperimentMode.TRAIN:
            for lm in self.lms.values():
                if self._current_target is not None:
                    # Bind graph_id directly to the concept name and commit STM -> LTM
                    lm.detected_object = self._current_target
                    lm.primary_target = self._current_target
                    lm.detected_rotation_r = None
                    lm.buffer.stats.setdefault(
                        "detected_location_rel_body", np.zeros(3, dtype=np.float64)
                    )
                    lm.buffer.stats.setdefault(
                        "detected_location_on_model", np.zeros(3, dtype=np.float64)
                    )
                lm.update_ltm_from_stm()

    def inspect_hypotheses(self) -> HypothesisSnapshot:
        """Read aggregated evidence scores across all LMs."""
        combined: dict[str, float] = {}
        for lm in self.lms.values():
            graph_ids, evidences = lm.evidence_for_each_graph()
            for obj_id, ev in zip(graph_ids, evidences, strict=True):
                if obj_id == "patch_off_object":
                    continue
                combined[obj_id] = combined.get(obj_id, 0.0) + float(ev)

        if not combined:
            return HypothesisSnapshot(
                top_concept=None,
                top_evidence=0.0,
                second_concept=None,
                second_evidence=0.0,
                margin=0.0,
                entropy=0.0,
                possible_matches=[],
                all_evidences={},
            )

        ranked = sorted(combined.items(), key=lambda kv: kv[1], reverse=True)
        top_c, top_e = ranked[0]
        sec_c, sec_e = ranked[1] if len(ranked) > 1 else (None, 0.0)
        margin = top_e - sec_e if sec_c is not None else top_e

        return HypothesisSnapshot(
            top_concept=top_c,
            top_evidence=top_e,
            second_concept=sec_c,
            second_evidence=sec_e,
            margin=margin,
            entropy=_softmax_entropy(combined),
            possible_matches=list(self.primary_lm.get_possible_matches()),
            all_evidences=combined,
        )

    def propose_next_action(
        self,
        available_actions: list[str],
        visited_actions: set[str],
    ) -> str:
        """Active disambiguation policy: pick the unexplored action that best splits top-2 concepts.

        Inspects Monty's current top-2 competing hypotheses and compares their stored
        action-conditional semantic signatures. Falls back to the first unvisited action
        if fewer than 2 hypotheses exist.
        """
        candidates = [a for a in available_actions if a not in visited_actions]
        if not candidates:
            return available_actions[0]

        snap = self.inspect_hypotheses()
        if snap.top_concept is None or snap.second_concept is None:
            return candidates[0]

        mem_a = self._action_feature_memory.get(snap.top_concept, {})
        mem_b = self._action_feature_memory.get(snap.second_concept, {})

        best_action = candidates[0]
        best_divergence = -1.0

        for action in candidates:
            vecs_a = mem_a.get(action)
            vecs_b = mem_b.get(action)
            if vecs_a and vecs_b:
                mean_a = np.mean(vecs_a, axis=0)
                mean_b = np.mean(vecs_b, axis=0)
                divergence = float(np.linalg.norm(mean_a - mean_b))
            elif bool(vecs_a) ^ bool(vecs_b):
                # Highly informative: one candidate defines this slot and the other does not
                divergence = 1.5
            else:
                divergence = 0.0

            if divergence > best_divergence:
                best_divergence = divergence
                best_action = action

        return best_action

    def save(self, path: str | Path) -> Path:
        """Persist Monty's LTM graph models and action memory to disk (for GCS sync)."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "lm_states": {lm_id: lm.state_dict() for lm_id, lm in self.lms.items()},
            "action_feature_memory": self._action_feature_memory,
        }
        with out.open("wb") as f:
            pickle.dump(payload, f)
        return out

    def load(self, path: str | Path) -> None:
        """Restore Monty's LTM graph models and action memory from disk."""
        with Path(path).open("rb") as f:
            payload = pickle.load(f)
        for lm_id, state in payload["lm_states"].items():
            if lm_id in self.lms:
                self.lms[lm_id].load_state_dict(state)
        self._action_feature_memory = payload.get("action_feature_memory", {})

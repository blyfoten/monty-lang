"""Anti-illusion evaluation benchmarks proving Monty (not just the LLM) learned language.

Benchmarks:
  1. ``run_context_wipe_benchmark`` (Experiment B):
     Teaches Monty invented words ("blicket", "dax", "zorf") + real concepts in
     1-shot conceptual-space exploration, saves/reloads Monty's LTM checkpoint,
     wipes any LLM context completely, and evaluates on held-out paraphrased clues
     that never mention the target word.
  2. ``run_active_disambiguation_benchmark`` (Experiment C):
     Trains Monty on 4 confusable financial/exchange concepts sharing an identical
     ambiguous opening statement, then compares Monty's Active Disambiguation Policy
     against a Random Query baseline in turns-to-converge and accuracy.
  3. ``run_contradiction_benchmark``:
     Measures whether Monty's learned reference-frame graphs give significantly
     lower evidence to contradictory statements than to consistent paraphrases.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from tbp.monty.frameworks.experiments.mode import ExperimentMode

from monty_lang.envs.active_dialogue import (
    DIALOGUE_SCENARIOS,
    ActiveDialogueEnvironment,
)
from monty_lang.envs.conceptual_space import (
    BUILTIN_CONCEPTS,
    DEFAULT_ACTIONS,
    ConceptualSpaceEnvironment,
)
from monty_lang.learning.language_agent import MontyLanguageAgent
from monty_lang.llm_bridge.client import LLMBridge
from monty_lang.sensors.language_sm import LanguageSensorModule


@dataclass
class ConceptTrialResult:
    concept: str
    predicted: str | None
    correct: bool
    top_evidence: float
    margin: float
    steps_taken: int
    evidences: dict[str, float] = field(default_factory=dict)


@dataclass
class ContextWipeReport:
    accuracy: float
    mean_margin: float
    known_concepts: list[str]
    trials: list[ConceptTrialResult]
    checkpoint_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ActiveDisambiguationReport:
    active_accuracy: float
    random_accuracy: float
    active_mean_turns: float
    random_mean_turns: float
    active_mean_margin: float
    random_mean_margin: float
    per_scenario: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ContradictionReport:
    consistent_mean_evidence: float
    contradiction_mean_evidence: float
    separation_gap: float
    detection_accuracy: float
    details: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_default_agent(
    bridge: LLMBridge,
    *,
    num_lms: int = 2,
    seed: int = 42,
) -> tuple[MontyLanguageAgent, list[LanguageSensorModule]]:
    """Create a multi-LM Monty agent (with distinct random projections for lateral voting)."""
    sms = [
        LanguageSensorModule(
            sensor_module_id=f"lang_sm_{i}",
            bridge=bridge,
            feature_dim=12,
            sdr_bands=4,
        )
        for i in range(num_lms)
    ]
    # Give each sensor module a distinct orthogonal view of the same embedding space
    # (analogous to multiple cortical columns viewing different receptive-field aspects)
    for i, sm in enumerate(sms):
        if i > 0:
            from monty_lang.llm_bridge.projection import SemanticReferenceFrameProjector

            sm.projector = SemanticReferenceFrameProjector(
                input_dim=bridge.config.embedding_dim,
                feature_dim=12,
                seed=seed + i * 97,
            )
    agent = MontyLanguageAgent(sensor_modules=sms, seed=seed)
    return agent, sms


def run_context_wipe_benchmark(
    bridge: LLMBridge,
    *,
    concepts: list[str] | None = None,
    checkpoint_dir: str | Path | None = None,
    use_llm_paraphrasing: bool = True,
    random_translation: bool = False,
    num_lms: int = 2,
    seed: int = 42,
) -> ContextWipeReport:
    """Benchmark 1: Teach novel concepts online, wipe context, reload LTM, and probe blind."""
    target_concepts = concepts or list(BUILTIN_CONCEPTS.keys())
    env = ConceptualSpaceEnvironment(
        bridge=bridge,
        use_llm_paraphrasing=use_llm_paraphrasing,
        seed=seed,
    )
    agent, sms = build_default_agent(bridge, num_lms=num_lms, seed=seed)

    # --- Phase 1: 1-shot online training per concept ---
    for concept_name in target_concepts:
        agent.start_episode(mode=ExperimentMode.TRAIN, target_name=concept_name)
        obs = env.reset(concept_name, split="train", random_translation=False)
        msgs = [sm.step(obs) for sm in sms]
        agent.step(msgs, action_name="define")
        for action in DEFAULT_ACTIONS[1:]:
            obs = env.step(action)
            msgs = [sm.step(obs) for sm in sms]
            agent.step(msgs, action_name=action)
        agent.end_episode()

    # Optional checkpoint round-trip (proves knowledge persists on disk / GCS)
    ckpt_str: str | None = None
    if checkpoint_dir is not None:
        ckpt_path = Path(checkpoint_dir) / "monty_context_wipe.pkl"
        agent.save(ckpt_path)
        ckpt_str = str(ckpt_path)
        # Re-instantiate a fresh agent and reload Monty's LTM from disk!
        agent, sms = build_default_agent(bridge, num_lms=num_lms, seed=seed)
        agent.load(ckpt_path)

    # --- Phase 2: Blind context-wiped evaluation on paraphrased clues ---
    trials: list[ConceptTrialResult] = []
    for concept_name in target_concepts:
        agent.start_episode(mode=ExperimentMode.EVAL, target_name=None)
        obs = env.reset(
            concept_name, split="eval", random_translation=random_translation
        )
        visited = {"define"}
        snap = agent.step([sm.step(obs) for sm in sms], action_name="define")
        steps_taken = 1

        for _ in range(len(DEFAULT_ACTIONS) - 1):
            next_action = agent.propose_next_action(DEFAULT_ACTIONS, visited)
            visited.add(next_action)
            obs = env.step(next_action)
            snap = agent.step([sm.step(obs) for sm in sms], action_name=next_action)
            steps_taken += 1

        trials.append(
            ConceptTrialResult(
                concept=concept_name,
                predicted=snap.top_concept,
                correct=(snap.top_concept == concept_name),
                top_evidence=round(snap.top_evidence, 4),
                margin=round(snap.margin, 4),
                steps_taken=steps_taken,
                evidences={k: round(v, 4) for k, v in snap.all_evidences.items()},
            )
        )

    accuracy = float(np.mean([1.0 if t.correct else 0.0 for t in trials]))
    mean_margin = float(np.mean([t.margin for t in trials]))

    return ContextWipeReport(
        accuracy=accuracy,
        mean_margin=mean_margin,
        known_concepts=agent.known_concepts,
        trials=trials,
        checkpoint_path=ckpt_str,
    )


def run_active_disambiguation_benchmark(
    bridge: LLMBridge,
    *,
    use_llm_responses: bool = True,
    confidence_margin: float = 0.85,
    relative_margin_ratio: float = 0.12,
    min_turns: int = 2,
    num_lms: int = 2,
    seed: int = 42,
) -> ActiveDisambiguationReport:
    """Benchmark 2: Compare Monty's Active Policy vs. Random Questions on ambiguous dialogues."""
    env = ActiveDialogueEnvironment(
        bridge=bridge,
        use_llm_responses=use_llm_responses,
        seed=seed,
    )
    agent, sms = build_default_agent(bridge, num_lms=num_lms, seed=seed)
    scenario_names = list(DIALOGUE_SCENARIOS.keys())

    # Train Monty on all 4 confusable scenarios
    for name in scenario_names:
        agent.start_episode(mode=ExperimentMode.TRAIN, target_name=name)
        obs = env.reset(name, split="train")
        agent.step([sm.step(obs) for sm in sms], action_name="opening")
        for q in env.available_questions:
            obs = env.step(q)
            agent.step([sm.step(obs) for sm in sms], action_name=q)
        agent.end_episode()

    def _is_confident(snap_margin: float, snap_top_ev: float, turns: int) -> bool:
        if turns < min_turns:
            return False
        threshold = max(confidence_margin, relative_margin_ratio * abs(snap_top_ev))
        return snap_margin >= threshold

    rng = np.random.default_rng(seed + 101)
    per_scenario: list[dict[str, Any]] = []
    active_hits, random_hits = [], []
    active_turns_list, random_turns_list = [], []
    active_margins, random_margins = [], []

    for name in scenario_names:
        # 1) Monty Active Policy
        agent.start_episode(mode=ExperimentMode.EVAL)
        obs = env.reset(name, split="eval")
        snap_a = agent.step([sm.step(obs) for sm in sms], action_name="opening")
        visited_a: set[str] = set()
        turns_a = 0
        for _ in range(len(env.available_questions)):
            q = agent.propose_next_action(env.available_questions, visited_a)
            visited_a.add(q)
            obs = env.step(q)
            snap_a = agent.step([sm.step(obs) for sm in sms], action_name=q)
            turns_a += 1
            if _is_confident(snap_a.margin, snap_a.top_evidence, turns_a):
                break

        # 2) Random Query Baseline
        rand_order = list(env.available_questions)
        rng.shuffle(rand_order)
        agent.start_episode(mode=ExperimentMode.EVAL)
        obs = env.reset(name, split="eval")
        snap_r = agent.step([sm.step(obs) for sm in sms], action_name="opening")
        turns_r = 0
        for q in rand_order:
            obs = env.step(q)
            snap_r = agent.step([sm.step(obs) for sm in sms], action_name=q)
            turns_r += 1
            if _is_confident(snap_r.margin, snap_r.top_evidence, turns_r):
                break

        active_ok = snap_a.top_concept == name
        random_ok = snap_r.top_concept == name
        active_hits.append(1.0 if active_ok else 0.0)
        random_hits.append(1.0 if random_ok else 0.0)
        active_turns_list.append(turns_a)
        random_turns_list.append(turns_r)
        active_margins.append(snap_a.margin)
        random_margins.append(snap_r.margin)

        per_scenario.append(
            {
                "scenario": name,
                "active_pred": snap_a.top_concept,
                "active_turns": turns_a,
                "active_margin": round(snap_a.margin, 4),
                "random_pred": snap_r.top_concept,
                "random_turns": turns_r,
                "random_margin": round(snap_r.margin, 4),
            }
        )

    return ActiveDisambiguationReport(
        active_accuracy=float(np.mean(active_hits)),
        random_accuracy=float(np.mean(random_hits)),
        active_mean_turns=float(np.mean(active_turns_list)),
        random_mean_turns=float(np.mean(random_turns_list)),
        active_mean_margin=float(np.mean(active_margins)),
        random_mean_margin=float(np.mean(random_margins)),
        per_scenario=per_scenario,
    )


def run_contradiction_benchmark(
    bridge: LLMBridge,
    *,
    num_lms: int = 2,
    seed: int = 42,
) -> ContradictionReport:
    """Benchmark 3: Test whether Monty's LM evidence drops sharply on contradictions."""
    env = ConceptualSpaceEnvironment(
        bridge=bridge, use_llm_paraphrasing=False, seed=seed
    )
    agent, sms = build_default_agent(bridge, num_lms=num_lms, seed=seed)
    target_concepts = list(BUILTIN_CONCEPTS.keys())

    for name in target_concepts:
        agent.start_episode(mode=ExperimentMode.TRAIN, target_name=name)
        obs = env.reset(name, split="train")
        agent.step([sm.step(obs) for sm in sms], action_name="define")
        for action in DEFAULT_ACTIONS[1:]:
            obs = env.step(action)
            agent.step([sm.step(obs) for sm in sms], action_name=action)
        agent.end_episode()

    probe_actions = ["define", "parts", "effect"]
    consistent_scores: list[float] = []
    contradiction_scores: list[float] = []
    detections: list[float] = []
    details: list[dict[str, Any]] = []

    for name in target_concepts:
        # Consistent probe
        agent.start_episode(mode=ExperimentMode.EVAL)
        obs = env.reset(name, split="eval")
        snap_ok = agent.step([sm.step(obs) for sm in sms], action_name="define")
        for action in probe_actions[1:]:
            obs = env.step(action)
            snap_ok = agent.step([sm.step(obs) for sm in sms], action_name=action)
        ev_consistent = snap_ok.all_evidences.get(name, 0.0)

        # Contradiction probe
        agent.start_episode(mode=ExperimentMode.EVAL)
        obs = env.reset(name, split="contradiction")
        snap_bad = agent.step([sm.step(obs) for sm in sms], action_name="define")
        for action in probe_actions[1:]:
            obs = env.step(action)
            snap_bad = agent.step([sm.step(obs) for sm in sms], action_name=action)
        ev_contradiction = snap_bad.all_evidences.get(name, 0.0)

        consistent_scores.append(ev_consistent)
        contradiction_scores.append(ev_contradiction)
        detected = ev_consistent > ev_contradiction
        detections.append(1.0 if detected else 0.0)
        details.append(
            {
                "concept": name,
                "consistent_evidence": round(ev_consistent, 4),
                "contradiction_evidence": round(ev_contradiction, 4),
                "gap": round(ev_consistent - ev_contradiction, 4),
                "detected": detected,
            }
        )

    c_mean = float(np.mean(consistent_scores))
    b_mean = float(np.mean(contradiction_scores))
    return ContradictionReport(
        consistent_mean_evidence=round(c_mean, 4),
        contradiction_mean_evidence=round(b_mean, 4),
        separation_gap=round(c_mean - b_mean, 4),
        detection_accuracy=float(np.mean(detections)),
        details=details,
    )

"""Head-to-head stress tests: Stock 3D tbp.monty EvidenceGraphLM vs. N-D RelationalGraphLM.

Evaluates three critical research questions for Monty-like language understanding:
  1. **Scale & Confusable-Sibling Stress Test (N = 8 -> 16 -> 32 -> 64 concepts):**
     Does accuracy, margin, or CPU latency collapse as tightly confusable concepts
     pack into memory?
  2. **Compositional Role-Reversal Minimal Pairs ("wolf chased rabbit" vs "rabbit chased wolf"):**
     Compares Flat Sentence-Embedding (RAG baseline) vs. Stock 3D Monty vs.
     N-D ``RelationalGraphLM`` (VSA orthogonal role binding + directed edges).
  3. **Continual Learning Retention (16 -> 32 -> 48 -> 64 without replay):**
     Measures Batch-1 retention as 48 additional concepts are committed online.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from tbp.monty.frameworks.experiments.mode import ExperimentMode

from monty_lang.envs.concept_bank_64 import (
    COMP_ROLES,
    CONCEPT_BANK_64,
    ROLE_REVERSAL_PAIRS,
    STRESS_ROLES,
    ConceptEntry,
)
from monty_lang.envs.conceptual_space import ACTION_OFFSETS
from monty_lang.eval.benchmarks import build_default_agent
from monty_lang.learning.relational_lm import RelationalMontyAgent
from monty_lang.llm_bridge.client import LLMBridge
from monty_lang.sensors.language_sm import LanguageObservation

COMP_OFFSETS: dict[str, np.ndarray] = {
    "agent": np.array([0.00, 0.00, 0.00], dtype=np.float64),
    "action": np.array([0.04, 0.00, 0.00], dtype=np.float64),
    "patient": np.array([0.00, 0.04, 0.00], dtype=np.float64),
    "outcome": np.array([0.00, 0.00, 0.04], dtype=np.float64),
}


@dataclass
class ScalePointMetrics:
    num_concepts: int
    monty3d_acc: float
    monty3d_margin: float
    monty3d_ms_per_eval: float
    relational_acc: float
    relational_margin: float
    relational_ms_per_eval: float
    relational_active_acc: float
    relational_active_turns: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RoleReversalMetrics:
    flat_rag_acc: float
    flat_rag_twin_flip_rate: float
    flat_rag_twin_margin: float
    monty3d_acc: float
    monty3d_twin_flip_rate: float
    monty3d_twin_margin: float
    relational_acc: float
    relational_twin_flip_rate: float
    relational_twin_margin: float
    per_pair: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RetentionPoint:
    total_concepts: int
    batch1_retention_acc: float
    all_seen_acc: float
    batch1_margin: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _pre_embed_batched(bridge: LLMBridge, texts: list[str], batch_size: int = 32) -> None:
    """Warm LLMBridge's embedding cache in fast batched RPCs."""
    unique = list(dict.fromkeys(texts))
    for i in range(0, len(unique), batch_size):
        bridge.embed(unique[i : i + batch_size])


def _eval_scale_point(
    bridge: LLMBridge,
    subset: list[ConceptEntry],
    *,
    seed: int = 42,
) -> ScalePointMetrics:
    # 1. Stock 3D tbp.monty EvidenceGraphLM (2 LMs)
    m3d_agent, m3d_sms = build_default_agent(bridge, num_lms=2, seed=seed)
    for entry in subset:
        m3d_agent.start_episode(mode=ExperimentMode.TRAIN, target_name=entry.name)
        for role in STRESS_ROLES:
            obs = LanguageObservation(
                text=entry.train[role],
                action_taken=role,
                relation_tag=role,
                explicit_location=ACTION_OFFSETS[role].copy(),
            )
            m3d_agent.step([sm.step(obs) for sm in m3d_sms], action_name=role)
        m3d_agent.end_episode()

    m3d_hits, m3d_margins = [], []
    t0 = time.perf_counter()
    for entry in subset:
        m3d_agent.start_episode(mode=ExperimentMode.EVAL)
        snap = None
        for role in STRESS_ROLES:
            obs = LanguageObservation(
                text=entry.eval[role],
                action_taken=role,
                relation_tag=role,
                explicit_location=ACTION_OFFSETS[role].copy(),
            )
            snap = m3d_agent.step([sm.step(obs) for sm in m3d_sms], action_name=role)
        assert snap is not None
        m3d_hits.append(1.0 if snap.top_concept == entry.name else 0.0)
        m3d_margins.append(snap.margin)
    m3d_ms = 1000.0 * (time.perf_counter() - t0) / max(len(subset), 1)

    # 2. Generalized N-D RelationalGraphLM (3 LMs with VSA role binding + lateral voting)
    rel_agent = RelationalMontyAgent(bridge, num_lms=3, subspace_dim=48, seed=seed)
    for entry in subset:
        rel_agent.start_episode(mode="train", target_name=entry.name)
        for role in STRESS_ROLES:
            rel_agent.step_text(role, entry.train[role])
        rel_agent.end_episode()

    rel_hits, rel_margins = [], []
    t1 = time.perf_counter()
    for entry in subset:
        rel_agent.start_episode(mode="eval")
        snap = None
        for role in STRESS_ROLES:
            snap = rel_agent.step_text(role, entry.eval[role])
        assert snap is not None
        rel_hits.append(1.0 if snap.top_concept == entry.name else 0.0)
        rel_margins.append(snap.margin)
    rel_ms = 1000.0 * (time.perf_counter() - t1) / max(len(subset), 1)

    # Active early-stopping disambiguation across all N concepts!
    act_hits, act_turns = [], []
    for entry in subset:
        rel_agent.start_episode(mode="eval")
        visited = {"define"}
        snap = rel_agent.step_text("define", entry.eval["define"])
        turns = 1
        while len(visited) < len(STRESS_ROLES):
            if turns >= 2 and snap.margin >= max(1.8, 0.14 * abs(snap.top_evidence)):
                break
            nxt = rel_agent.propose_next_role(STRESS_ROLES, visited)
            visited.add(nxt)
            snap = rel_agent.step_text(nxt, entry.eval[nxt])
            turns += 1
        act_hits.append(1.0 if snap.top_concept == entry.name else 0.0)
        act_turns.append(turns)

    return ScalePointMetrics(
        num_concepts=len(subset),
        monty3d_acc=float(np.mean(m3d_hits)),
        monty3d_margin=round(float(np.mean(m3d_margins)), 3),
        monty3d_ms_per_eval=round(m3d_ms, 2),
        relational_acc=float(np.mean(rel_hits)),
        relational_margin=round(float(np.mean(rel_margins)), 3),
        relational_ms_per_eval=round(rel_ms, 2),
        relational_active_acc=float(np.mean(act_hits)),
        relational_active_turns=round(float(np.mean(act_turns)), 2),
    )


def run_scale_shootout(
    bridge: LLMBridge,
    *,
    scale_points: list[int] | None = None,
    seed: int = 42,
) -> list[ScalePointMetrics]:
    """Compare Stock 3D tbp.monty vs. N-D RelationalGraphLM from 8 up to 64 confusable concepts."""
    points = scale_points or [8, 16, 32, 64]
    max_n = min(max(points), len(CONCEPT_BANK_64))
    subset_max = CONCEPT_BANK_64[:max_n]

    all_texts: list[str] = []
    for entry in subset_max:
        all_texts.extend(entry.train[r] for r in STRESS_ROLES)
        all_texts.extend(entry.eval[r] for r in STRESS_ROLES)
    _pre_embed_batched(bridge, all_texts)

    results: list[ScalePointMetrics] = []
    for n in points:
        if n <= len(CONCEPT_BANK_64):
            results.append(_eval_scale_point(bridge, CONCEPT_BANK_64[:n], seed=seed))
    return results


def run_role_reversal_shootout(
    bridge: LLMBridge,
    *,
    seed: int = 42,
) -> RoleReversalMetrics:
    """Compare Flat Sentence-RAG vs. Stock 3D Monty vs. N-D RelationalGraphLM on swapped roles."""
    # Pre-embed all sentences and role fillers in one batched pass
    texts: list[str] = []
    for p in ROLE_REVERSAL_PAIRS:
        texts.append(p.train_sentence)
        texts.append(p.eval_sentence)
        texts.extend(p.train_roles[r] for r in COMP_ROLES)
        texts.extend(p.eval_roles[r] for r in COMP_ROLES)
    _pre_embed_batched(bridge, texts)

    # Map each proposition to its swapped twin
    twin_of: dict[str, str] = {}
    by_group: dict[str, list[str]] = {}
    for p in ROLE_REVERSAL_PAIRS:
        by_group.setdefault(p.pair_group, []).append(p.prop_id)
    for grp_ids in by_group.values():
        if len(grp_ids) == 2:
            twin_of[grp_ids[0]] = grp_ids[1]
            twin_of[grp_ids[1]] = grp_ids[0]

    # 0. Flat Sentence-Embedding RAG Baseline
    flat_train_vecs = {
        p.prop_id: bridge.embed([p.train_sentence])[0] for p in ROLE_REVERSAL_PAIRS
    }

    # 1. Stock 3D tbp.monty EvidenceGraphLM
    m3d_agent, m3d_sms = build_default_agent(bridge, num_lms=2, seed=seed)
    for p in ROLE_REVERSAL_PAIRS:
        m3d_agent.start_episode(mode=ExperimentMode.TRAIN, target_name=p.prop_id)
        for role in COMP_ROLES:
            obs = LanguageObservation(
                text=p.train_roles[role],
                action_taken=role,
                relation_tag=role,
                explicit_location=COMP_OFFSETS[role].copy(),
            )
            m3d_agent.step([sm.step(obs) for sm in m3d_sms], action_name=role)
        m3d_agent.end_episode()

    # 2. N-D RelationalGraphLM (VSA Orthogonal Role Binding + Directed Edges)
    rel_agent = RelationalMontyAgent(bridge, num_lms=3, subspace_dim=48, seed=seed)
    for p in ROLE_REVERSAL_PAIRS:
        rel_agent.start_episode(mode="train", target_name=p.prop_id)
        for role in COMP_ROLES:
            rel_agent.step_text(role, p.train_roles[role])
        rel_agent.end_episode()

    flat_hits, flat_flips, flat_tm = [], [], []
    m3d_hits, m3d_flips, m3d_tm = [], [], []
    rel_hits, rel_flips, rel_tm = [], [], []
    per_pair: list[dict[str, Any]] = []

    for p in ROLE_REVERSAL_PAIRS:
        twin_id = twin_of[p.prop_id]

        # Eval Flat RAG
        q_vec = bridge.embed([p.eval_sentence])[0]
        flat_scores = {
            pid: float(np.dot(q_vec, v)) for pid, v in flat_train_vecs.items()
        }
        flat_pred = max(flat_scores, key=flat_scores.__getitem__)
        flat_hits.append(1.0 if flat_pred == p.prop_id else 0.0)
        flat_flips.append(1.0 if flat_pred == twin_id else 0.0)
        flat_tm.append(flat_scores[p.prop_id] - flat_scores[twin_id])

        # Eval Stock 3D Monty
        m3d_agent.start_episode(mode=ExperimentMode.EVAL)
        snap3 = None
        for role in COMP_ROLES:
            obs = LanguageObservation(
                text=p.eval_roles[role],
                action_taken=role,
                relation_tag=role,
                explicit_location=COMP_OFFSETS[role].copy(),
            )
            snap3 = m3d_agent.step([sm.step(obs) for sm in m3d_sms], action_name=role)
        assert snap3 is not None
        m3d_hits.append(1.0 if snap3.top_concept == p.prop_id else 0.0)
        m3d_flips.append(1.0 if snap3.top_concept == twin_id else 0.0)
        m3d_tm.append(
            snap3.all_evidences.get(p.prop_id, 0.0) - snap3.all_evidences.get(twin_id, 0.0)
        )

        # Eval N-D RelationalGraphLM
        rel_agent.start_episode(mode="eval")
        snapr = None
        for role in COMP_ROLES:
            snapr = rel_agent.step_text(role, p.eval_roles[role])
        assert snapr is not None
        rel_hits.append(1.0 if snapr.top_concept == p.prop_id else 0.0)
        rel_flips.append(1.0 if snapr.top_concept == twin_id else 0.0)
        rel_tm.append(
            snapr.all_evidences.get(p.prop_id, 0.0) - snapr.all_evidences.get(twin_id, 0.0)
        )

        per_pair.append(
            {
                "prop_id": p.prop_id,
                "flat_pred": flat_pred,
                "monty3d_pred": snap3.top_concept,
                "relational_pred": snapr.top_concept,
                "flat_twin_margin": round(flat_scores[p.prop_id] - flat_scores[twin_id], 4),
                "relational_twin_margin": round(
                    snapr.all_evidences.get(p.prop_id, 0.0) - snapr.all_evidences.get(twin_id, 0.0),
                    4,
                ),
            }
        )

    return RoleReversalMetrics(
        flat_rag_acc=float(np.mean(flat_hits)),
        flat_rag_twin_flip_rate=float(np.mean(flat_flips)),
        flat_rag_twin_margin=round(float(np.mean(flat_tm)), 4),
        monty3d_acc=float(np.mean(m3d_hits)),
        monty3d_twin_flip_rate=float(np.mean(m3d_flips)),
        monty3d_twin_margin=round(float(np.mean(m3d_tm)), 4),
        relational_acc=float(np.mean(rel_hits)),
        relational_twin_flip_rate=float(np.mean(rel_flips)),
        relational_twin_margin=round(float(np.mean(rel_tm)), 4),
        per_pair=per_pair,
    )


def run_continual_retention_test(
    bridge: LLMBridge,
    *,
    batch_size: int = 16,
    seed: int = 42,
) -> list[RetentionPoint]:
    """Sequentially train batches of 16 concepts with zero replay and track Batch-1 retention."""
    all_texts: list[str] = []
    for entry in CONCEPT_BANK_64:
        all_texts.extend(entry.train[r] for r in STRESS_ROLES)
        all_texts.extend(entry.eval[r] for r in STRESS_ROLES)
    _pre_embed_batched(bridge, all_texts)

    agent = RelationalMontyAgent(bridge, num_lms=3, subspace_dim=48, seed=seed)
    batch1 = CONCEPT_BANK_64[:batch_size]
    points: list[RetentionPoint] = []

    for end_idx in range(batch_size, len(CONCEPT_BANK_64) + 1, batch_size):
        start_idx = end_idx - batch_size
        # Train ONLY the new batch — never replay earlier concepts!
        for entry in CONCEPT_BANK_64[start_idx:end_idx]:
            agent.start_episode(mode="train", target_name=entry.name)
            for role in STRESS_ROLES:
                agent.step_text(role, entry.train[role])
            agent.end_episode()

        # Re-evaluate Batch 1 retention + all seen concepts
        b1_hits, b1_margins = [], []
        for entry in batch1:
            agent.start_episode(mode="eval")
            snap = None
            for role in STRESS_ROLES:
                snap = agent.step_text(role, entry.eval[role])
            assert snap is not None
            b1_hits.append(1.0 if snap.top_concept == entry.name else 0.0)
            b1_margins.append(snap.margin)

        all_hits = []
        for entry in CONCEPT_BANK_64[:end_idx]:
            agent.start_episode(mode="eval")
            snap = None
            for role in STRESS_ROLES:
                snap = agent.step_text(role, entry.eval[role])
            assert snap is not None
            all_hits.append(1.0 if snap.top_concept == entry.name else 0.0)

        points.append(
            RetentionPoint(
                total_concepts=end_idx,
                batch1_retention_acc=float(np.mean(b1_hits)),
                all_seen_acc=float(np.mean(all_hits)),
                batch1_margin=round(float(np.mean(b1_margins)), 3),
            )
        )

    return points

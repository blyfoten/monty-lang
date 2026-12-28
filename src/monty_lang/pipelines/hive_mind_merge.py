"""Multi-LLM Sparse-SDR Hive-Mind Fork & Merge Pipeline.

Demonstrates one of Monty's defining advantages over monolithic neural networks:
  1. Fork K isolated Sparse SDR cortical brains from one baseline (sharing the
     exact same projection seed & embedding sensor so SDR frames stay aligned).
  2. Pair each fork with a *different* Tutor LLM (e.g., ``gemini-helium``,
     ``gemini-3-flash-preview``, or any local/cloud OpenAI-compatible model)
     and let them explore different topics in parallel using Dynamic Stopping.
  3. Losslessly merge all K forks back into a single unified baseline via
     ``SparseSDRMontyAgent.merge_from()`` and ``ConnectedMontyBrain.merge_from()``:
       - Disjoint new concepts concatenate with ZERO interference on baseline LTM.
       - Overlapping causal edges agreed upon by >=2 different LLMs gain
         **Cross-LLM Consensus** provenance.
       - Opposite-sign causal edges between different LLMs are **automatically
         quarantined** instead of silently averaged.
  4. Run one unified offline Sparse NREM + REM sleep pass (0 LLM) to rebuild
     inverted indexes and discover **cross-fork Level-2 Schemas** that no single
     fork knew on its own!
"""

from __future__ import annotations

import copy
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from monty_lang.learning.knowledge_graph_lm import ConnectedMontyBrain
from monty_lang.learning.sparse_sdr_lm import SparseSDRMontyAgent
from monty_lang.llm_bridge.client import LLMBridge, LocalGenerationUnavailableError
from monty_lang.llm_bridge.config import LLMBridgeConfig, is_local_backend
from monty_lang.pipelines.curiosity_explorer import CuriosityExplorer


@dataclass
class ForkAssignment:
    """Configuration for one independent Monty worker fork."""

    fork_id: str
    topic: str
    chat_model: str = "gemini-helium"
    backend: str | None = None  # defaults to embed_bridge backend
    location: str | None = None
    base_url: str | None = None
    max_turns: int = 8
    dynamic_stop: bool = True
    min_turns: int = 4


@dataclass
class ForkRunSummary:
    fork_id: str
    topic: str
    tutor_model: str
    turns_executed: int
    max_turns: int
    stop_reason: str
    new_concepts: list[str]
    verified_edges_added: int
    self_contradictions_caught: int
    elapsed_seconds: float


@dataclass
class HiveMindMergeReport:
    num_forks: int
    concepts_before: int
    concepts_after: int
    new_concepts_total: int
    baseline_retention_before: float
    baseline_retention_after: float
    edges_added: int
    cross_model_consensus: list[dict[str, Any]]
    cross_model_conflicts: list[dict[str, Any]]
    schemas_after_merge: list[dict[str, Any]]
    nrem_seconds: float
    total_elapsed_seconds: float
    forks: list[ForkRunSummary] = field(default_factory=list)
    saved_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _evaluate_retention_probe(
    agent: SparseSDRMontyAgent,
    concept_cards: dict[str, dict[str, Any]],
    probe_ids: list[str],
) -> float:
    """Check 0-LLM 1-step cortical recall accuracy on a fixed probe of baseline concepts."""
    valid = [cid for cid in probe_ids if cid in concept_cards and cid in agent.known_concepts]
    if not valid:
        return 1.0
    hits = 0
    for cid in valid:
        facts = concept_cards[cid].get("facts") or {}
        text = facts.get("identity") or facts.get("define") or next(iter(facts.values()), "")
        if not text:
            continue
        agent.start_episode(mode="eval")
        snap = agent.step_text("identity", text)
        if snap.top_concept == cid:
            hits += 1
    return round(hits / len(valid), 4)


def run_sparse_hive_mind_merge(
    *,
    embed_bridge: LLMBridge,
    base_agent: SparseSDRMontyAgent,
    base_kg: ConnectedMontyBrain,
    concept_cards: dict[str, dict[str, Any]],
    assignments: list[ForkAssignment],
    retention_probe_ids: list[str] | None = None,
    max_workers: int = 4,
    run_post_merge_nrem: bool = True,
    save_merged_agent_path: str | Path | None = None,
) -> HiveMindMergeReport:
    """Fork K Sparse SDR brains against diverse LLMs, explore in parallel, and merge losslessly."""
    if not assignments:
        raise ValueError("Provide at least one ForkAssignment.")

    t_start = time.perf_counter()
    concepts_before = base_agent.num_concepts

    # Pick a clean retention probe of early baseline concepts (prefer novel truth-serum concepts!)
    if retention_probe_ids is None:
        novels = [cid for cid, c in concept_cards.items() if c.get("is_novel")]
        retention_probe_ids = (novels[:8] if novels else list(concept_cards.keys())[:8])

    ret_before = _evaluate_retention_probe(base_agent, concept_cards, retention_probe_ids)

    def _build_tutor_bridge(assign: ForkAssignment) -> LLMBridge:
        backend = assign.backend or embed_bridge.config.backend
        if is_local_backend(backend):
            raise LocalGenerationUnavailableError(
                f"Fork '{assign.fork_id}' needs a teacher LLM, but '{backend}' is embedding-only."
            )
        if backend == "mock":
            return LLMBridge(
                LLMBridgeConfig(
                    backend="mock",
                    chat_model=assign.chat_model,
                    embedding_dim=embed_bridge.config.embedding_dim,
                    seed=embed_bridge.config.seed,
                )
            )
        return LLMBridge(
            LLMBridgeConfig(
                backend=backend,
                project=embed_bridge.config.project,
                location=assign.location or embed_bridge.config.location,
                chat_model=assign.chat_model,
                embedding_model=embed_bridge.config.embedding_model,
                embedding_dim=embed_bridge.config.embedding_dim,
                base_url=assign.base_url or embed_bridge.config.base_url,
                seed=embed_bridge.config.seed,
            )
        )

    def _run_one_fork(
        assign: ForkAssignment,
    ) -> tuple[
        ForkRunSummary,
        SparseSDRMontyAgent,
        ConnectedMontyBrain,
        dict[str, dict[str, Any]],
    ]:
        ft0 = time.perf_counter()
        # Isolated Sparse SDR fork sharing the exact baseline seed & projection frame!
        fork_agent = base_agent.clone_fork(bridge=embed_bridge)
        fork_kg = ConnectedMontyBrain(
            embed_bridge,
            num_lms=base_kg.num_lms,
            subspace_dim=base_kg.subspace_dim,
            seed=base_kg.seed,
        )
        fork_cards = copy.deepcopy(concept_cards)
        tutor_bridge = _build_tutor_bridge(assign)

        explorer = CuriosityExplorer(
            embed_bridge,
            tutor_bridge=tutor_bridge,
            kg_brain=fork_kg,
            main_agent=fork_agent,
            concept_cards=fork_cards,
            seed=base_agent.seed,
        )
        rep = explorer.explore(
            assign.topic,
            max_turns=assign.max_turns,
            dynamic_stop=assign.dynamic_stop,
            min_turns=assign.min_turns,
        )
        summary = ForkRunSummary(
            fork_id=assign.fork_id,
            topic=assign.topic,
            tutor_model=rep.tutor_model or assign.chat_model,
            turns_executed=rep.turns_executed,
            max_turns=rep.max_turns,
            stop_reason=rep.stop_reason,
            new_concepts=list(rep.new_concepts_learned),
            verified_edges_added=rep.verified_edges_added,
            self_contradictions_caught=rep.self_contradictions_caught,
            elapsed_seconds=round(time.perf_counter() - ft0, 2),
        )
        return summary, fork_agent, fork_kg, fork_cards

    # Execute all forks in parallel!
    workers = max(1, min(int(max_workers), len(assignments)))
    if workers == 1:
        fork_results = [_run_one_fork(a) for a in assignments]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            fork_results = list(pool.map(_run_one_fork, assignments))

    # --- HIVE-MIND MERGE INTO UNIFIED BASELINE ---
    fork_summaries: list[ForkRunSummary] = []
    all_consensus: list[dict[str, Any]] = []
    all_conflicts: list[dict[str, Any]] = []
    total_edges_added = 0

    for summary, fork_agent, fork_kg, fork_cards in fork_results:
        fork_summaries.append(summary)
        # 1) Lossless Sparse SDR cortical merge (0 interference on baseline concepts!)
        base_agent.merge_from(fork_agent, run_nrem=False)
        # 2) Causal graph merge (cross-LLM consensus + conflict quarantine!)
        kg_stats = base_kg.merge_from(fork_kg)
        total_edges_added += int(kg_stats["edges_added"])
        all_consensus.extend(kg_stats["cross_model_consensus"])
        all_conflicts.extend(kg_stats["cross_model_conflicts"])
        # 3) Merge concept cards
        for cid, card in fork_cards.items():
            if cid not in concept_cards:
                concept_cards[cid] = card
            else:
                dst_facts = concept_cards[cid].setdefault("facts", {})
                for role, txt in (card.get("facts") or {}).items():
                    dst_facts.setdefault(role, txt)

    # --- UNIFIED OFFLINE SLEEP (NREM + REM CROSS-FORK SCHEMAS, 0 LLM!) ---
    nrem_sec = 0.0
    if run_post_merge_nrem:
        _, _, nrem_sec = base_agent.run_sparse_nrem()
    schemas_after = base_kg.run_rem_schema_mining()

    ret_after = _evaluate_retention_probe(base_agent, concept_cards, retention_probe_ids)

    saved_str: str | None = None
    if save_merged_agent_path is not None:
        saved = base_agent.save(save_merged_agent_path)
        saved_str = str(saved)

    return HiveMindMergeReport(
        num_forks=len(assignments),
        concepts_before=concepts_before,
        concepts_after=base_agent.num_concepts,
        new_concepts_total=max(0, base_agent.num_concepts - concepts_before),
        baseline_retention_before=ret_before,
        baseline_retention_after=ret_after,
        edges_added=total_edges_added,
        cross_model_consensus=all_consensus,
        cross_model_conflicts=all_conflicts,
        schemas_after_merge=schemas_after,
        nrem_seconds=nrem_sec,
        total_elapsed_seconds=round(time.perf_counter() - t_start, 2),
        forks=fork_summaries,
        saved_path=saved_str,
    )

"""Multi-LLM Sparse-SDR Hive-Mind Fork & Merge Pipeline.

Demonstrates one of Monty's defining advantages over monolithic neural networks:
  1. Fork K isolated Sparse SDR cortical brains from one baseline (sharing the
     exact same projection seed & embedding sensor so SDR frames stay aligned).
  2. Pair each fork with a *different* Tutor LLM (e.g., ``gemini-3.1-flash-lite``,
     ``gemini-2.5-flash``, or any local/cloud OpenAI-compatible model)
     and let them explore different topics in parallel using Dynamic Stopping.
  3. Losslessly merge all K forks back into a single unified baseline via
     ``CorticalBrain.merge_from()``:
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

import itertools
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from monty_lang.learning.cortical_brain import CorticalBrain
from monty_lang.llm_bridge.client import LLMBridge, LocalGenerationUnavailableError
from monty_lang.llm_bridge.config import (
    LLMBridgeConfig,
    default_chat_model,
    is_local_backend,
)
from monty_lang.pipelines.curiosity_explorer import CuriosityExplorer
from monty_lang.pipelines.curiosity_forager import recall_accuracy


@dataclass
class ForkAssignment:
    """Configuration for one independent Monty worker fork."""

    fork_id: str
    topic: str
    chat_model: str = field(default_factory=default_chat_model)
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


def run_sparse_hive_mind_merge(
    *,
    embed_bridge: LLMBridge,
    brain: CorticalBrain,
    assignments: list[ForkAssignment],
    retention_probe_ids: list[str] | None = None,
    max_workers: int = 4,
    run_post_merge_nrem: bool = True,
    save_merged_path: str | Path | None = None,
) -> HiveMindMergeReport:
    """Fork K Sparse SDR brains against diverse LLMs, explore in parallel, and merge losslessly."""
    if not assignments:
        raise ValueError("Provide at least one ForkAssignment.")

    t_start = time.perf_counter()
    concepts_before = brain.num_concepts

    # Pick a clean retention probe of early baseline concepts (prefer novel truth-serum concepts!)
    if retention_probe_ids is None:
        novel = itertools.islice(brain.store.iter_labels(novel_only=True), 8)
        retention_probe_ids = list(novel) or list(itertools.islice(brain.known_concepts, 8))

    ret_before = recall_accuracy(brain, retention_probe_ids)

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

    def _run_one_fork(assign: ForkAssignment, fork: CorticalBrain) -> ForkRunSummary:
        ft0 = time.perf_counter()
        explorer = CuriosityExplorer(
            embed_bridge, tutor_bridge=_build_tutor_bridge(assign), brain=fork, seed=brain.seed
        )
        rep = explorer.explore(
            assign.topic,
            max_turns=assign.max_turns,
            dynamic_stop=assign.dynamic_stop,
            min_turns=assign.min_turns,
        )
        return ForkRunSummary(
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

    # Forks share the baseline's mapped files copy-on-write, its projection seed, and its encoder.
    forks = [brain.clone_fork(bridge=embed_bridge) for _ in assignments]
    with ThreadPoolExecutor(max_workers=max(1, min(int(max_workers), len(forks)))) as pool:
        fork_summaries = list(pool.map(_run_one_fork, assignments, forks))

    # --- HIVE-MIND MERGE INTO UNIFIED BASELINE ---
    all_consensus: list[dict[str, Any]] = []
    all_conflicts: list[dict[str, Any]] = []
    total_edges_added = 0
    for fork in forks:
        stats = brain.merge_from(fork, run_nrem=False)
        total_edges_added += int(stats["edges_added"])
        all_consensus.extend(stats["cross_model_consensus"])
        all_conflicts.extend(stats["cross_model_conflicts"])
        fork.close()

    # --- UNIFIED OFFLINE SLEEP (NREM + REM CROSS-FORK SCHEMAS, 0 LLM!) ---
    nrem_sec = 0.0
    if run_post_merge_nrem:
        _, _, nrem_sec = brain.run_sparse_nrem()
    schemas_after = brain.run_rem_schema_mining()

    ret_after = recall_accuracy(brain, retention_probe_ids)
    saved_str = str(brain.save(save_merged_path)) if save_merged_path is not None else None

    return HiveMindMergeReport(
        num_forks=len(assignments),
        concepts_before=concepts_before,
        concepts_after=brain.num_concepts,
        new_concepts_total=max(0, brain.num_concepts - concepts_before),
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

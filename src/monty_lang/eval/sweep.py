"""Parallel architecture & hyperparameter sweep runner for monty-lang.

Designed to utilize all CPU cores (locally or on a 16-32 vCPU GCP Compute Engine
VM) while sharing a thread-safe embedding cache in ``LLMBridge`` so repeated text
embeddings hit memory rather than paying redundant API round-trips.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from typing import Any

from monty_lang.eval.benchmarks import (
    run_active_disambiguation_benchmark,
    run_context_wipe_benchmark,
    run_contradiction_benchmark,
)
from monty_lang.llm_bridge.client import LLMBridge


@dataclass
class SweepRow:
    num_lms: int
    random_translation: bool
    seed: int
    context_wipe_acc: float
    context_wipe_margin: float
    active_acc: float
    active_turns: float
    random_acc: float
    random_turns: float
    contradiction_acc: float
    contradiction_gap: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _eval_single_config(
    bridge: LLMBridge,
    *,
    num_lms: int,
    random_translation: bool,
    seed: int,
    use_llm_paraphrasing: bool,
) -> SweepRow:
    cw = run_context_wipe_benchmark(
        bridge,
        use_llm_paraphrasing=use_llm_paraphrasing,
        random_translation=random_translation,
        num_lms=num_lms,
        seed=seed,
    )
    ad = run_active_disambiguation_benchmark(
        bridge,
        use_llm_responses=use_llm_paraphrasing,
        num_lms=num_lms,
        seed=seed,
    )
    cd = run_contradiction_benchmark(bridge, num_lms=num_lms, seed=seed)
    return SweepRow(
        num_lms=num_lms,
        random_translation=random_translation,
        seed=seed,
        context_wipe_acc=cw.accuracy,
        context_wipe_margin=round(cw.mean_margin, 3),
        active_acc=ad.active_accuracy,
        active_turns=round(ad.active_mean_turns, 2),
        random_acc=ad.random_accuracy,
        random_turns=round(ad.random_mean_turns, 2),
        contradiction_acc=cd.detection_accuracy,
        contradiction_gap=round(cd.separation_gap, 3),
    )


def run_parallel_sweep(
    bridge: LLMBridge,
    *,
    lm_counts: list[int] | None = None,
    translations: list[bool] | None = None,
    seeds: list[int] | None = None,
    use_llm_paraphrasing: bool = False,
    max_workers: int = 4,
) -> list[SweepRow]:
    """Run an architecture ablation sweep across LM counts, translations, and seeds."""
    lm_list = lm_counts or [1, 2, 4]
    trans_list = translations or [False, True]
    seed_list = seeds or [42]

    jobs = [
        (n_lms, rand_t, seed)
        for n_lms in lm_list
        for rand_t in trans_list
        for seed in seed_list
    ]

    rows: list[SweepRow] = []
    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(jobs)))) as pool:
        futures = [
            pool.submit(
                _eval_single_config,
                bridge,
                num_lms=n_lms,
                random_translation=rand_t,
                seed=seed,
                use_llm_paraphrasing=use_llm_paraphrasing,
            )
            for (n_lms, rand_t, seed) in jobs
        ]
        for fut in as_completed(futures):
            rows.append(fut.result())

    rows.sort(key=lambda r: (r.num_lms, r.random_translation, r.seed))
    return rows

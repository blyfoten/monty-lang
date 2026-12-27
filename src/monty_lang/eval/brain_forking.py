"""Controlled Brain-Forking Study: Prelearned Brain -> Divergent Curricula -> Early-Knowledge Exam.

Implements a clean developmental split-brain experiment:
  1. **Phase 0 (Prelearning):** Train one foundational ``Base`` brain on Early
     Core Concepts (e.g. Finance + Physics/Mechanics laws via closed-loop tactile
     touch) and serialize its exact LTM state to ``base_brain.pkl``.
  2. **Phase 1 (Fork & Diverge):** Clone ``base_brain.pkl`` into multiple
     independent brains:
       - ``control_frozen``: Untouched snapshot of the prelearned brain.
       - ``similar_*`` cohort: Continues training on **closely related / confusable**
         exercises in the same families (testing retroactive interference vs.
         positive refinement).
       - ``different_*`` cohort: Continues training on **totally unrelated** domains
         (ecology, governance, distributed systems, cognitive biases, fictional
         concepts).
       - ``mixed_*`` cohort: Trains on both similar + different exercises.
  3. **Phase 2 (Early-Knowledge Retention & Divergence Exam):** Evaluates every
     forked brain on the **exact same early exam** (early concept recognition,
     early margin drift vs. Base, early SymPy counterfactual retention, and
     new-domain competence), plus tests **multi-brain federated voting** across
     the diverged forks!
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from monty_lang.envs.concept_bank_64 import (
    CONCEPT_BANK_64,
    STRESS_ROLES,
    ConceptEntry,
)
from monty_lang.envs.sympy_verifier import MECHANICAL_MATH_LAWS
from monty_lang.eval.scale_stress import _pre_embed_batched
from monty_lang.learning.relational_lm import RelationalMontyAgent
from monty_lang.llm_bridge.client import LLMBridge
from monty_lang.pipelines.interactive_tutor import (
    InteractiveTutorLoop,
    _evaluate_held_out_laws,
)


@dataclass(frozen=True)
class ForkSpec:
    """Configuration for one cloned brain branching off ``base_brain.pkl``."""

    brain_id: str
    cohort: str  # "control" | "similar" | "different" | "mixed"
    extra_concepts: list[ConceptEntry]
    reinforce_early: bool = False
    seed_offset: int = 0


@dataclass
class ForkEvalResult:
    brain_id: str
    cohort: str
    total_concepts_in_ltm: int
    early_concept_acc: float
    early_concept_margin: float
    early_in_family_confusions: int
    early_law_acc: float
    early_law_margin: float
    ltm_vector_drift_from_base: float
    post_fork_domain_acc: float
    checkpoint_path: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BrainForkStudyReport:
    base_checkpoint: str
    early_concept_names: list[str]
    early_law_names: list[str]
    brains: list[ForkEvalResult]
    cohort_summary: dict[str, dict[str, float]]
    federated_vote_early_acc: float
    federated_vote_early_margin: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _by_family(family: str) -> list[ConceptEntry]:
    return [c for c in CONCEPT_BANK_64 if c.family == family]


def _compute_early_ltm_drift(
    base: RelationalMontyAgent,
    fork: RelationalMontyAgent,
    early_names: list[str],
) -> float:
    """Mean cosine drift (1 - cos) of early-concept node vectors between Base and Fork."""
    drifts: list[float] = []
    for lm_b, lm_f in zip(base.lms, fork.lms, strict=True):
        for name in early_names:
            gb = lm_b.ltm.get(name)
            gf = lm_f.ltm.get(name)
            if gb is None or gf is None:
                continue
            for role, vb in gb.node_vecs.items():
                vf = gf.node_vecs.get(role)
                if vf is not None:
                    drifts.append(float(np.clip(1.0 - np.dot(vb, vf), 0.0, 2.0)))
    return float(np.mean(drifts)) if drifts else 0.0


def _eval_concept_set(
    agent: RelationalMontyAgent,
    entries: list[ConceptEntry],
    early_families: set[str],
) -> tuple[float, float, int]:
    if not entries:
        return 1.0, 0.0, 0
    hits: list[float] = []
    margins: list[float] = []
    in_family_confusions = 0
    family_of = {c.name: c.family for c in CONCEPT_BANK_64}

    for entry in entries:
        agent.start_episode(mode="eval")
        snap = None
        for role in STRESS_ROLES:
            snap = agent.step_text(role, entry.eval[role])
        assert snap is not None
        ok = snap.top_concept == entry.name
        hits.append(1.0 if ok else 0.0)
        margins.append(snap.margin)
        if (
            not ok
            and snap.top_concept is not None
            and family_of.get(snap.top_concept) in early_families
        ):
            in_family_confusions += 1

    return float(np.mean(hits)), float(np.mean(margins)), in_family_confusions


def _run_single_fork(
    bridge: LLMBridge,
    base_agent: RelationalMontyAgent,
    base_ckpt: Path,
    spec: ForkSpec,
    early_concepts: list[ConceptEntry],
    early_families: set[str],
    output_dir: Path,
    *,
    num_lms: int,
    subspace_dim: int,
    seed: int,
) -> tuple[ForkEvalResult, RelationalMontyAgent]:
    # 1. Boot fresh brain and load exact prelearned Base state
    fork = RelationalMontyAgent(
        bridge, num_lms=num_lms, subspace_dim=subspace_dim, seed=seed
    )
    fork.load(base_ckpt)

    # 2. Run fork-specific post-split curriculum
    rng = np.random.default_rng(seed + spec.seed_offset)
    if spec.reinforce_early:
        # Optional noisy/paraphrased reinforcement of early concepts (e.g. practice)
        for entry in early_concepts:
            order = list(STRESS_ROLES)
            rng.shuffle(order)
            fork.start_episode(mode="train", target_name=entry.name)
            for role in order:
                fork.step_text(role, entry.train[role])
            fork.end_episode()

    extra_order = list(spec.extra_concepts)
    if spec.seed_offset > 0 and extra_order:
        rng.shuffle(extra_order)
    for entry in extra_order:
        fork.start_episode(mode="train", target_name=entry.name)
        for role in STRESS_ROLES:
            fork.step_text(role, entry.train[role])
        fork.end_episode()

    # Save diverged brain state
    fork_ckpt = output_dir / f"brain_{spec.brain_id}.pkl"
    fork.save(fork_ckpt)

    # 3. Evaluate on EARLY concepts, EARLY SymPy laws, LTM drift, and new-domain concepts
    early_acc, early_margin, in_fam_err = _eval_concept_set(
        fork, early_concepts, early_families
    )
    law_acc, law_margin, _ = _evaluate_held_out_laws(fork, MECHANICAL_MATH_LAWS)
    drift = _compute_early_ltm_drift(
        base_agent, fork, [c.name for c in early_concepts]
    )
    post_acc, _, _ = (
        _eval_concept_set(fork, spec.extra_concepts, early_families)
        if spec.extra_concepts
        else (1.0, 0.0, 0)
    )

    res = ForkEvalResult(
        brain_id=spec.brain_id,
        cohort=spec.cohort,
        total_concepts_in_ltm=len(fork.known_concepts),
        early_concept_acc=early_acc,
        early_concept_margin=round(early_margin, 3),
        early_in_family_confusions=in_fam_err,
        early_law_acc=law_acc,
        early_law_margin=round(law_margin, 3),
        ltm_vector_drift_from_base=round(drift, 5),
        post_fork_domain_acc=post_acc,
        checkpoint_path=str(fork_ckpt),
    )
    return res, fork


def run_brain_fork_study(
    bridge: LLMBridge,
    *,
    output_dir: str | Path = Path("runs/brain_fork_study"),
    num_lms: int = 3,
    max_workers: int = 4,
    seed: int = 42,
) -> BrainForkStudyReport:
    """Run the full Base -> Fork (Similar vs. Different) -> Early-Knowledge Comparison study."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    subspace_dim = min(192, bridge.config.embedding_dim)

    # Split our 64-concept bank cleanly into:
    #   - Early Base curriculum: first 4 of Finance + first 4 of Physics + first 4 of Signaling (12 early concepts)
    #     PLUS all 6 SymPy mechanical/math laws via closed-loop tactile touch!
    #   - Similar Cohort curriculum: remaining 4 confusable siblings from EACH of those exact 3 families (12 closely related concepts!)
    #   - Different Cohort curriculum: totally unrelated families (Ecology, Governance, Distributed, Cognition, Novel — up to 32 concepts!)
    early_families = {"finance", "physics", "signaling"}
    early_concepts = (
        _by_family("finance")[:4]
        + _by_family("physics")[:4]
        + _by_family("signaling")[:4]
    )
    similar_pool = (
        _by_family("finance")[4:]
        + _by_family("physics")[4:]
        + _by_family("signaling")[4:]
    )
    diff_eco_gov = _by_family("ecology") + _by_family("governance")
    diff_dist_cog = _by_family("distributed") + _by_family("cognition")
    diff_all_other = (
        _by_family("ecology")
        + _by_family("governance")
        + _by_family("distributed")
        + _by_family("novel")
    )

    # Pre-embed all concept bank strings in fast batched RPCs so parallel forks hit cache
    all_texts: list[str] = []
    for entry in CONCEPT_BANK_64:
        all_texts.extend(entry.train[r] for r in STRESS_ROLES)
        all_texts.extend(entry.eval[r] for r in STRESS_ROLES)
    _pre_embed_batched(bridge, all_texts)

    # --- Phase 0: Prelearn ONE foundational Base Brain ---
    # First run closed-loop tactile touch on the 6 SymPy mechanical/math laws
    tutor = InteractiveTutorLoop(bridge, num_lms=num_lms, seed=seed)
    tutor.run(checkpoint_dir=None)
    base_agent = tutor.agent

    # Also train the 12 Early Core Concepts into Base Brain
    for entry in early_concepts:
        base_agent.start_episode(mode="train", target_name=entry.name)
        for role in STRESS_ROLES:
            base_agent.step_text(role, entry.train[role])
        base_agent.end_episode()

    base_ckpt = out_dir / "base_brain.pkl"
    base_agent.save(base_ckpt)

    # --- Phase 1: Define 7 forked brains starting from identical base_brain.pkl ---
    specs = [
        ForkSpec(
            brain_id="control_frozen",
            cohort="control",
            extra_concepts=[],
            seed_offset=0,
        ),
        ForkSpec(
            brain_id="similar_siblings_a",
            cohort="similar",
            extra_concepts=similar_pool,
            seed_offset=11,
        ),
        ForkSpec(
            brain_id="similar_siblings_b",
            cohort="similar",
            extra_concepts=similar_pool,
            seed_offset=22,
        ),
        ForkSpec(
            brain_id="similar_plus_practice",
            cohort="similar",
            extra_concepts=similar_pool,
            reinforce_early=True,
            seed_offset=33,
        ),
        ForkSpec(
            brain_id="different_eco_gov",
            cohort="different",
            extra_concepts=diff_eco_gov,
            seed_offset=44,
        ),
        ForkSpec(
            brain_id="different_dist_cog",
            cohort="different",
            extra_concepts=diff_dist_cog,
            seed_offset=55,
        ),
        ForkSpec(
            brain_id="different_32_broad",
            cohort="different",
            extra_concepts=diff_all_other,
            seed_offset=66,
        ),
        ForkSpec(
            brain_id="mixed_generalist_44",
            cohort="mixed",
            extra_concepts=similar_pool + diff_all_other,
            seed_offset=77,
        ),
    ]

    # Run all forked brains in parallel!
    results: list[ForkEvalResult] = []
    fork_agents: dict[str, RelationalMontyAgent] = {}
    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(specs)))) as pool:
        futs = {
            pool.submit(
                _run_single_fork,
                bridge,
                base_agent,
                base_ckpt,
                sp,
                early_concepts,
                early_families,
                out_dir,
                num_lms=num_lms,
                subspace_dim=subspace_dim,
                seed=seed,
            ): sp.brain_id
            for sp in specs
        }
        for fut in as_completed(futs):
            res, agent_obj = fut.result()
            results.append(res)
            fork_agents[res.brain_id] = agent_obj

    # Keep deterministic spec order
    order_idx = {sp.brain_id: i for i, sp in enumerate(specs)}
    results.sort(key=lambda r: order_idx[r.brain_id])

    # Cohort summary averages
    cohort_summary: dict[str, dict[str, float]] = {}
    for cohort in ("control", "similar", "different", "mixed"):
        members = [r for r in results if r.cohort == cohort]
        if not members:
            continue
        cohort_summary[cohort] = {
            "count": float(len(members)),
            "mean_early_concept_acc": round(
                float(np.mean([m.early_concept_acc for m in members])), 4
            ),
            "mean_early_concept_margin": round(
                float(np.mean([m.early_concept_margin for m in members])), 3
            ),
            "mean_early_law_acc": round(
                float(np.mean([m.early_law_acc for m in members])), 4
            ),
            "mean_early_law_margin": round(
                float(np.mean([m.early_law_margin for m in members])), 3
            ),
            "mean_ltm_drift": round(
                float(np.mean([m.ltm_vector_drift_from_base for m in members])), 5
            ),
        }

    # Bonus: Federated Multi-Brain Voting (all diverged non-control brains vote together!)
    diverged = [
        fork_agents[r.brain_id] for r in results if r.cohort != "control"
    ]
    fed_hits: list[float] = []
    fed_margins: list[float] = []
    for entry in early_concepts:
        combined_ev: dict[str, float] = {}
        for brain in diverged:
            brain.start_episode(mode="eval")
            snap = None
            for role in STRESS_ROLES:
                snap = brain.step_text(role, entry.eval[role])
            assert snap is not None
            # Each brain casts normalized votes across its hypotheses
            for cid, ev in snap.all_evidences.items():
                combined_ev[cid] = combined_ev.get(cid, 0.0) + float(ev)
        ranked = sorted(combined_ev.items(), key=lambda kv: kv[1], reverse=True)
        fed_hits.append(1.0 if ranked[0][0] == entry.name else 0.0)
        fed_margins.append(
            (ranked[0][1] - ranked[1][1]) / max(len(diverged), 1)
            if len(ranked) > 1
            else ranked[0][1]
        )

    return BrainForkStudyReport(
        base_checkpoint=str(base_ckpt),
        early_concept_names=[c.name for c in early_concepts],
        early_law_names=list(MECHANICAL_MATH_LAWS.keys()),
        brains=results,
        cohort_summary=cohort_summary,
        federated_vote_early_acc=float(np.mean(fed_hits)),
        federated_vote_early_margin=round(float(np.mean(fed_margins)), 3),
    )

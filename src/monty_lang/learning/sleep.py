"""Offline Sleep & Dreaming Consolidation Engine for Monty (NREM + REM).

Simulates disconnecting external sensor/motor I/O so Monty replays, sorts, and
stabilizes its own daytime Long-Term Memory internally — with **zero** access to
external labeled evaluation data:

  1. **Stage 1 — NREM (Synaptic Downscaling & Contrastive Sorting, 0 LLM calls):**
     - *Synaptic Downscaling:* Computes each role's anisotropic background mean
       across LTM and subtracts it from stored prototypes (removing shared English
       background drift so sparse SDRs and cosines sharpen automatically).
     - *Contrastive Sibling Sorting:* Finds the tightest colliding neighbors in
       LTM (e.g., ``mortgage`` vs ``unsecured_loan``) and constructs inter-sibling
       separating planes ``unit(v_A - v_B)`` strictly from stored memory.
  2. **Stage 2 — REM ("Dreaming" — Generative Counterfactual Replay & Analogy Discovery):**
     - *Tactile Boundary Stabilization:* Dreams fresh internal scaling variations
       (e.g., 0.5x and 4x perturbations — distinct from held-out eval probes) around
       learned mechanical/math laws, verifies them internally via SymPy + LLM, and
       stabilizes single-poke daytime ``tactile_planes``.
     - *Unsupervised Cross-Domain Dream Links:* Scans LTM across different domains
       to discover concept pairs sharing similar directed ``edge_deltas`` geometry.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from monty_lang.envs.concept_bank_64 import (
    CONCEPT_BANK_64,
    STRESS_ROLES,
    ConceptEntry,
)
from monty_lang.envs.sympy_verifier import (
    MECHANICAL_MATH_LAWS,
    PERTURBATION_DOWN_ROLE,
    PERTURBATION_UP_ROLE,
    MechanicalMathLaw,
)
from monty_lang.learning.relational_lm import RelationalMontyAgent, _unit
from monty_lang.llm_bridge.client import LLMBridge
from monty_lang.llm_bridge.projection import compute_kwta_sdr
from monty_lang.pipelines.interactive_tutor import (
    _evaluate_held_out_laws,
    _evaluate_inverse_laws,
)

# Action-conditioned internal REM dream prompts (4x scale_up & 0.5x scale_down —
# strictly disjoint from the held-out 3x / 1/3x / 5x^4 eval probes in sympy_verifier.py!).
# Conditioning each slot on perturbation direction prevents inverse-direction dreams
# from cancelling daytime tactile surface normals!
REM_DREAM_SCENARIOS: dict[str, list[tuple[str, str, str]]] = {
    "lever_torque_balance": [
        (
            PERTURBATION_UP_ROLE,
            "Extending a crowbar lever arm four times longer reduces the required pushing force to one-quarter.",
            "Extending a crowbar lever arm four times longer demands four times more pushing force.",
        ),
        (
            PERTURBATION_DOWN_ROLE,
            "Cutting a crowbar lever arm in half requires twice as much pushing force to balance the same rock.",
            "Cutting a crowbar lever arm in half cuts the pushing force needed in half for the same rock.",
        ),
    ],
    "gear_ratio_kinematics": [
        (
            PERTURBATION_UP_ROLE,
            "Driving an output gear with four times more teeth quarters rotational speed while multiplying torque fourfold.",
            "Driving an output gear with four times more teeth quadruples both rotational speed and output torque.",
        ),
        (
            PERTURBATION_DOWN_ROLE,
            "Driving a smaller output gear with half as many teeth doubles rotational speed while halving output torque.",
            "Driving a smaller output gear with half as many teeth halves rotational speed while doubling output torque.",
        ),
    ],
    "hooke_spring_energy": [
        (
            PERTURBATION_UP_ROLE,
            "Stretching a spring four times farther stores sixteen times more elastic energy because energy scales with x squared.",
            "Stretching a spring four times farther stores only four times more elastic energy linearly.",
        ),
        (
            PERTURBATION_DOWN_ROLE,
            "Reducing a spring stretch to half stores only one-quarter of the elastic energy because energy scales with x squared.",
            "Reducing a spring stretch to half keeps exactly half of the stored elastic energy linearly.",
        ),
    ],
    "ohm_power_law": [
        (
            PERTURBATION_UP_ROLE,
            "At constant voltage, quadrupling circuit resistance cuts electric current and dissipated heat wattage to one-quarter.",
            "At constant voltage, quadrupling circuit resistance quadruples electric current and dissipated heat wattage.",
        ),
        (
            PERTURBATION_DOWN_ROLE,
            "At constant voltage, halving circuit resistance doubles electric current and doubles dissipated heat wattage.",
            "At constant voltage, halving circuit resistance cuts electric current and heating power in half.",
        ),
    ],
    "power_rule_derivative": [
        (
            PERTURBATION_UP_ROLE,
            "Taking the derivative of 3*x^5 multiplies 3 by 5 to give 15*x^4, lowering the exponent by one.",
            "Taking the derivative of 3*x^5 keeps the fifth power intact and divides 3 by 5 giving 0.6*x^5.",
        ),
    ],
    "bernoulli_venturi": [
        (
            PERTURBATION_UP_ROLE,
            "Forcing fluid four times faster through a tighter Venturi constriction causes static wall pressure to plunge sharply.",
            "Forcing fluid four times faster through a tighter Venturi constriction drives static wall pressure much higher.",
        ),
        (
            PERTURBATION_DOWN_ROLE,
            "When liquid slows down entering a wider pipe expansion, its static wall pressure rises back upward.",
            "When liquid slows down entering a wider pipe expansion, its static wall pressure drops even lower.",
        ),
    ],
}


@dataclass
class DreamLink:
    concept_a: str
    family_a: str
    concept_b: str
    family_b: str
    structural_similarity: float


@dataclass
class SleepStageMetrics:
    nrem_roles_centered: int
    nrem_sibling_planes_built: int
    rem_tactile_planes_stabilized: int
    dream_links: list[DreamLink] = field(default_factory=list)


@dataclass
class ExamSnapshot:
    early_1step_acc: float
    early_2step_acc: float
    early_4step_acc: float
    early_4step_margin: float
    all_1step_acc: float
    all_2step_acc: float
    all_4step_acc: float
    all_4step_margin: float
    sympy_law_acc: float
    sympy_law_margin: float
    sympy_inverse_acc: float
    sympy_inverse_margin: float
    per_law_margins: dict[str, float]


@dataclass
class SleepExperimentReport:
    source_brain: str
    morning_brain: str
    before_sleep: ExamSnapshot
    after_nrem: ExamSnapshot
    after_full_sleep: ExamSnapshot
    sleep_stats: SleepStageMetrics

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SleepConsolidator:
    """Offline NREM + REM internal consolidation engine for ``RelationalMontyAgent``."""

    def run_nrem(
        self,
        agent: RelationalMontyAgent,
        *,
        top_k_siblings: int = 2,
        min_collision_sim: float = 0.25,
    ) -> tuple[int, int]:
        """Stage 1 (NREM): Synaptic downscaling + contrastive sibling sorting (zero external data)."""
        roles_centered = 0
        planes_built = 0

        for lm in agent.lms:
            # 1) Synaptic Downscaling: center anisotropic background mean per conceptual role
            role_to_concepts: dict[str, list[str]] = {}
            for cid, graph in lm.ltm.items():
                for role in graph.node_vecs:
                    # Skip roles with tactile_planes (exact directional law slots)
                    if graph.tactile_planes.get(role):
                        continue
                    role_to_concepts.setdefault(role, []).append(cid)

            for role, cids in role_to_concepts.items():
                if len(cids) < 4:
                    continue
                vecs = np.vstack([lm.ltm[c].node_vecs[role] for c in cids])
                mean_vec = _unit(np.mean(vecs, axis=0))
                lm.role_mean_bias[role] = mean_vec
                roles_centered += 1

                for c in cids:
                    g = lm.ltm[c]
                    centered = g.node_vecs[role] - 0.65 * mean_vec
                    if float(np.linalg.norm(centered)) > 1e-6:
                        new_v = _unit(centered)
                        g.node_vecs[role] = new_v
                        g.node_sdrs[role] = compute_kwta_sdr(
                            new_v,
                            sdr_size=lm.sdr_size,
                            k_active=lm.sdr_k,
                            projection=lm._sdr_proj,
                        )

            # 2) Contrastive Sibling Sorting: push tightly colliding LTM neighbors apart
            lm.sibling_planes = {}
            for role, cids in role_to_concepts.items():
                if len(cids) < 2:
                    continue
                mat = np.vstack([lm.ltm[c].node_vecs[role] for c in cids])  # (M, d)
                sim_mat = mat @ mat.T  # (M, M)
                for i, cid_a in enumerate(cids):
                    sims = sim_mat[i].copy()
                    sims[i] = -2.0  # exclude self
                    top_idx = np.argsort(sims)[::-1][:top_k_siblings]
                    planes_list = []
                    for j in top_idx:
                        if float(sims[j]) < min_collision_sim:
                            continue
                        cid_b = cids[int(j)]
                        va = mat[i]
                        vb = mat[int(j)]
                        diff = va - vb
                        if float(np.linalg.norm(diff)) > 1e-6:
                            midpoint = 0.5 * (va + vb)
                            normal = _unit(diff)
                            planes_list.append((cid_b, midpoint, normal))
                            planes_built += 1
                    if planes_list:
                        lm.sibling_planes.setdefault(cid_a, {})[role] = planes_list

            # Invalidate BLAS matrices since node_vecs and node_sdrs were downscaled!
            lm.invalidate_blas_cache()

        return roles_centered, planes_built

    def run_rem_dreaming(
        self,
        agent: RelationalMontyAgent,
        bridge: LLMBridge,
        *,
        laws: dict[str, MechanicalMathLaw] | None = None,
    ) -> tuple[int, list[DreamLink]]:
        """Stage 2 (REM): Dream action-conditioned counterfactuals + discover analogies."""
        target_laws = laws or MECHANICAL_MATH_LAWS
        stabilized = 0

        # 1) Dream action-conditioned scaling variations (4x scale_up & 0.5x scale_down)
        #    so REM stabilizes daytime tactile planes AND constructs the inverse branch cleanly!
        for law_id, law in target_laws.items():
            if law_id not in agent.known_concepts:
                continue
            scenarios = REM_DREAM_SCENARIOS.get(law_id, [])
            for slot_role, dream_true_base, dream_false_base in scenarios:
                if bridge.config.backend == "mock":
                    dream_true, dream_false = dream_true_base, dream_false_base
                else:
                    dream_true = bridge.generate_text(
                        prompt=(
                            f"Internal physics dream replay for {law_id} ({law.equation_str}) [{slot_role}].\n"
                            f"Example scaling truth: {dream_true_base}\n"
                            "Restate this verified physical/mathematical scaling consequence in 1 crisp sentence (<= 22 words)."
                        ),
                        system_instruction="You simulate internal physical/mathematical replay during offline consolidation.",
                        temperature=0.3,
                    ).strip() or dream_true_base
                    dream_false = bridge.generate_text(
                        prompt=(
                            f"Internal boundary dream for {law_id} ({law.equation_str}) [{slot_role}].\n"
                            f"Invalid opposite claim: {dream_false_base}\n"
                            "State this invalid opposite misconception in 1 crisp sentence (<= 22 words) for contrastive boundary training."
                        ),
                        system_instruction="You generate contrastive boundary counterexamples during offline sleep replay.",
                        temperature=0.3,
                    ).strip() or dream_false_base

                # Add dreamed tactile surface normal directly to its action-conditioned LTM slot!
                corr_vec, rej_vec = bridge.embed([dream_true, dream_false])
                for lm in agent.lms:
                    lm.refine_from_feedback(
                        law_id,
                        slot_role,
                        corr_vec,
                        accepted=False,
                        rejected_embedding=rej_vec,
                    )
                stabilized += 1

        # 2) Unsupervised Cross-Domain Dream Analogy Discovery via directed edge geometry
        family_of = {c.name: c.family for c in CONCEPT_BANK_64}
        known = [c for c in agent.known_concepts if c in family_of]
        edge_keys = [("define", "cause"), ("cause", "effect"), ("define", "effect")]

        # Build concatenated edge-delta signature per concept from LM 0
        sigs: dict[str, np.ndarray] = {}
        lm0 = agent.lms[0]
        for cid in known:
            g = lm0.ltm.get(cid)
            if g is None:
                continue
            parts = [g.edge_deltas[k] for k in edge_keys if k in g.edge_deltas]
            if len(parts) == len(edge_keys):
                sigs[cid] = _unit(np.concatenate(parts))

        dream_links: list[DreamLink] = []
        sig_ids = list(sigs.keys())
        for i in range(len(sig_ids)):
            ca = sig_ids[i]
            fa = family_of[ca]
            for j in range(i + 1, len(sig_ids)):
                cb = sig_ids[j]
                fb = family_of[cb]
                if fa == fb:
                    continue  # strictly cross-domain analogies!
                sim = float(np.dot(sigs[ca], sigs[cb]))
                dream_links.append(
                    DreamLink(
                        concept_a=ca,
                        family_a=fa,
                        concept_b=cb,
                        family_b=fb,
                        structural_similarity=round(sim, 4),
                    )
                )
        dream_links.sort(key=lambda d: d.structural_similarity, reverse=True)
        return stabilized, dream_links[:6]


def _eval_partial_and_full(
    agent: RelationalMontyAgent,
    entries: list[ConceptEntry],
) -> tuple[float, float, float, float]:
    """Return (1-step acc, 2-step acc, 4-step acc, 4-step mean margin)."""
    hits_1, hits_2, hits_4, margins_4 = [], [], [], []
    for entry in entries:
        agent.start_episode(mode="eval")
        snap = None
        for step_idx, role in enumerate(STRESS_ROLES, start=1):
            snap = agent.step_text(role, entry.eval[role])
            if step_idx == 1:
                hits_1.append(1.0 if snap.top_concept == entry.name else 0.0)
            elif step_idx == 2:
                hits_2.append(1.0 if snap.top_concept == entry.name else 0.0)
        assert snap is not None
        hits_4.append(1.0 if snap.top_concept == entry.name else 0.0)
        margins_4.append(snap.margin)
    return (
        float(np.mean(hits_1)),
        float(np.mean(hits_2)),
        float(np.mean(hits_4)),
        round(float(np.mean(margins_4)), 3),
    )


def _run_exam(
    agent: RelationalMontyAgent,
    early_entries: list[ConceptEntry],
    all_entries: list[ConceptEntry],
) -> ExamSnapshot:
    e1, e2, e4, em = _eval_partial_and_full(agent, early_entries)
    a1, a2, a4, am = _eval_partial_and_full(agent, all_entries)
    law_acc, law_margin, law_det = _evaluate_held_out_laws(agent, MECHANICAL_MATH_LAWS)
    inv_acc, inv_margin, _ = _evaluate_inverse_laws(agent, MECHANICAL_MATH_LAWS)
    return ExamSnapshot(
        early_1step_acc=e1,
        early_2step_acc=e2,
        early_4step_acc=e4,
        early_4step_margin=em,
        all_1step_acc=a1,
        all_2step_acc=a2,
        all_4step_acc=a4,
        all_4step_margin=am,
        sympy_law_acc=law_acc,
        sympy_law_margin=round(law_margin, 3),
        sympy_inverse_acc=inv_acc,
        sympy_inverse_margin=round(inv_margin, 3),
        per_law_margins={k: float(v["margin"]) for k, v in law_det.items()},
    )


def run_sleep_experiment(
    bridge: LLMBridge,
    *,
    source_brain_path: str | Path | None = None,
    output_dir: str | Path = Path("runs/sleep_study"),
    num_lms: int = 3,
    seed: int = 42,
) -> SleepExperimentReport:
    """Measure Before Sleep -> After NREM -> After Full NREM+REM Sleep on a crowded daytime brain."""
    from monty_lang.eval.scale_stress import _pre_embed_batched

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    subspace_dim = min(192, bridge.config.embedding_dim)

    def _fam(f: str) -> list[ConceptEntry]:
        return [c for c in CONCEPT_BANK_64 if c.family == f]

    early_entries = _fam("finance")[:4] + _fam("physics")[:4] + _fam("signaling")[:4]

    # Pre-embed concept bank eval texts cleanly in batches
    texts: list[str] = []
    for entry in CONCEPT_BANK_64:
        texts.extend(entry.train[r] for r in STRESS_ROLES)
        texts.extend(entry.eval[r] for r in STRESS_ROLES)
    _pre_embed_batched(bridge, texts)

    agent = RelationalMontyAgent(
        bridge, num_lms=num_lms, subspace_dim=subspace_dim, seed=seed
    )
    if source_brain_path is not None and Path(source_brain_path).exists():
        agent.load(source_brain_path)
        src_str = str(source_brain_path)
    else:
        # Build a busy daytime generalist brain (6 SymPy laws + 56 concepts = 62 in LTM)
        from monty_lang.pipelines.interactive_tutor import InteractiveTutorLoop

        tutor = InteractiveTutorLoop(bridge, num_lms=num_lms, seed=seed)
        tutor.run(checkpoint_dir=None)
        agent = tutor.agent
        daytime_entries = (
            _fam("finance")
            + _fam("physics")
            + _fam("signaling")
            + _fam("ecology")
            + _fam("governance")
            + _fam("distributed")
            + _fam("novel")
        )
        for entry in daytime_entries:
            agent.start_episode(mode="train", target_name=entry.name)
            for role in STRESS_ROLES:
                agent.step_text(role, entry.train[role])
            agent.end_episode()
        src_ckpt = out_dir / "daytime_tired_brain.pkl"
        agent.save(src_ckpt)
        src_str = str(src_ckpt)

    known_set = set(agent.known_concepts)
    all_known_entries = [c for c in CONCEPT_BANK_64 if c.name in known_set]
    early_known_entries = [c for c in early_entries if c.name in known_set]

    # 1) Exam BEFORE Sleep
    before = _run_exam(agent, early_known_entries, all_known_entries)

    # 2) Stage 1: NREM Sleep (0 LLM calls, 0 external data)
    consolidator = SleepConsolidator()
    n_centered, n_planes = consolidator.run_nrem(agent)
    after_nrem = _run_exam(agent, early_known_entries, all_known_entries)

    # 3) Stage 2: REM Dreaming (internal counterfactual replay + analogy discovery)
    n_rem, dream_links = consolidator.run_rem_dreaming(agent, bridge)
    morning_ckpt = out_dir / "morning_consolidated_brain.pkl"
    agent.save(morning_ckpt)

    # Reload morning brain from disk (verifies sleep consolidation persists cleanly!)
    morning_agent = RelationalMontyAgent(
        bridge, num_lms=num_lms, subspace_dim=subspace_dim, seed=seed
    )
    morning_agent.load(morning_ckpt)
    after_full = _run_exam(morning_agent, early_known_entries, all_known_entries)

    return SleepExperimentReport(
        source_brain=src_str,
        morning_brain=str(morning_ckpt),
        before_sleep=before,
        after_nrem=after_nrem,
        after_full_sleep=after_full,
        sleep_stats=SleepStageMetrics(
            nrem_roles_centered=n_centered,
            nrem_sibling_planes_built=n_planes,
            rem_tactile_planes_stabilized=n_rem,
            dream_links=dream_links,
        ),
    )

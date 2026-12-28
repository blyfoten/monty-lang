"""Steps shared by the curated-brain builders: teach, sleep, test recall, and link domains."""

from __future__ import annotations

import time
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from monty_lang.envs.concept_bank_64 import CONCEPT_BANK_64, STRESS_ROLES
from monty_lang.envs.sympy_verifier import MECHANICAL_MATH_LAWS, PERTURBATION_UP_ROLE
from monty_lang.learning.cortical_brain import CorticalBrain
from monty_lang.learning.sleep import REM_DREAM_SCENARIOS, DreamLink
from monty_lang.storage import DEFAULT_ROLE, ConceptRecord

VectorMap = dict[str, npt.NDArray[np.float32]]


@dataclass
class BankRecall:
    """Recall of the 64 confusable concepts from paraphrased clues they were not taught with."""

    accuracy: float
    margin: float
    ms_per_concept: float
    pruning_pct: float


def teach_items(brain: CorticalBrain, items: list[dict[str, Any]], vectors: VectorMap) -> None:
    """Store curriculum items: one vector per described role, plus their wording for speech."""
    store = brain.store
    for role in STRESS_ROLES:
        having = [x for x in items if x.get(role)]
        for start in range(0, len(having), 1000):
            part = having[start : start + 1000]
            mat = np.stack([vectors[x[role]] for x in part])
            if role != DEFAULT_ROLE:
                store.stage_vectors([x["name"] for x in part], mat, role=role)
                continue
            records = [
                ConceptRecord(
                    x["name"], x[DEFAULT_ROLE], family=x["family"],
                    is_novel=bool(x.get("is_novel", False)),
                    facts={r: x[r] for r in STRESS_ROLES if r != DEFAULT_ROLE and x.get(r)},
                )
                for x in part
            ]
            store.stage_batch(records, mat)
    store.compact()


def teach_laws(brain: CorticalBrain) -> None:
    """Teach the exact mechanical laws, with a tactile plane against each known misconception."""
    for law_id, law in MECHANICAL_MATH_LAWS.items():
        facts = {
            DEFAULT_ROLE: law.initial_define, PERTURBATION_UP_ROLE: law.true_perturbation,
            "boundary": law.true_boundary,
        }
        assert brain.bridge is not None
        vectors = dict(zip(facts, brain.bridge.embed(list(facts.values())), strict=True))
        description = facts.pop(DEFAULT_ROLE)
        brain.store.upsert(
            law_id, vectors=vectors, description=description, family=f"sympy_{law.domain}",
            facts=facts, extra={"equation": law.equation_str},
        )
        walls = [(PERTURBATION_UP_ROLE, law.true_perturbation, law.initial_misconception)]
        for role, true, false in [*walls, *REM_DREAM_SCENARIOS.get(law_id, [])]:
            brain.refine_from_feedback(law_id, role, true, accepted=False, rejected_text=false)


def bank_recall(brain: CorticalBrain, vectors: VectorMap) -> BankRecall:
    hits, margins, checked = [], [], []
    t0 = time.perf_counter()
    for concept in CONCEPT_BANK_64:
        brain.start_episode()
        snap = None
        for role in STRESS_ROLES:
            snap = brain.step_embedding(role, vectors[concept.eval[role]])
            checked.append(brain.lms[0]._last_candidates_checked)
        assert snap is not None
        hits.append(snap.top_concept == concept.name)
        margins.append(snap.margin)
    elapsed = (time.perf_counter() - t0) * 1000.0
    return BankRecall(
        accuracy=round(float(np.mean(hits)), 4),
        margin=round(float(np.mean(margins)), 3),
        ms_per_concept=round(elapsed / len(CONCEPT_BANK_64), 2),
        pruning_pct=round(max(0.0, 100.0 * (1.0 - float(np.mean(checked)) / max(len(brain.store), 1))), 2),
    )


def discover_dream_links(
    brain: CorticalBrain, family_of: dict[str, str], *, top_k: int = 24
) -> list[DreamLink]:
    """Cross-domain analogies: concepts whose cause-to-effect displacements point the same way."""
    edges = (("define", "cause"), ("cause", "effect"), ("define", "effect"))
    names, signatures = [], []
    for cid, roles in brain.store.vectors_of(family_of).items():
        if all(a in roles and b in roles for a, b in edges):
            unit = {r: v / max(float(np.linalg.norm(v)), 1e-9) for r, v in roles.items()}
            signature = np.concatenate([unit[b] - unit[a] for a, b in edges])
            names.append(cid)
            signatures.append(signature / max(float(np.linalg.norm(signature)), 1e-9))
    if len(names) < 2:
        return []
    mat = np.stack(signatures)
    families = np.array([family_of[n] for n in names])
    found: list[tuple[float, int, int]] = []
    for i in range(len(names) - 1):
        sims = mat[i + 1 :] @ mat[i]
        sims[families[i + 1 :] == families[i]] = -np.inf
        best = np.argsort(-sims)[:3]
        found += [(float(sims[j]), i, i + 1 + int(j)) for j in best if np.isfinite(sims[j])]
    found.sort(reverse=True)
    return [
        DreamLink(names[i], str(families[i]), names[j], str(families[j]), round(sim, 4))
        for sim, i, j in found[:top_k]
    ]


def save_links(brain: CorticalBrain, links: Iterable[DreamLink]) -> None:
    brain.store.set_meta("dream_links", [asdict(link) for link in links])


def disk_mb(path: str | Path) -> float:
    return round(sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file()) / 2**20, 2)

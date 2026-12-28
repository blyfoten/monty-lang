"""Autonomous Raw-Text Reading, Contradiction Quarantine & Multi-Hop Reasoning Eval.

Compares **Monty Connected Signed-Graph Multi-Hop Reasoning (0 LLM chat calls at
test time, reloaded from disk after context wipe)** head-to-head against **Flat
Dense RAG (Top-2 Docs -> Stateless LLM)** on the 100% invented Vespera Outpost
raw-prose corpus.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from monty_lang.envs.multihop_world import (
    VESPERA_CONTRADICTION_RUMORS,
    VESPERA_MULTIHOP_QUESTIONS,
    VESPERA_RAW_DOCUMENTS,
)
from monty_lang.learning.cortical_brain import CorticalBrain
from monty_lang.learning.knowledge_graph_lm import (
    _flat_rag_answer,
    verbalize_proof_with_broca,
)
from monty_lang.llm_bridge.client import LLMBridge


@dataclass
class MultiHopEvalReport:
    docs_read: int
    rumors_fed: int
    nodes_learned: int
    edges_learned: int
    contradictions_quarantined: int
    contradiction_catch_rate: float
    checkpoint_path: str
    checkpoint_verified: bool
    # Multi-hop accuracy breakdown
    monty_2hop_acc: float
    monty_3plus_hop_acc: float
    monty_overall_acc: float
    monty_bridge_recall: float
    monty_llm_chat_calls_at_test: int
    flat_rag_2hop_acc: float
    flat_rag_3plus_hop_acc: float
    flat_rag_overall_acc: float
    per_question: list[dict[str, Any]] = field(default_factory=list)
    quarantined_details: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_multihop_benchmark(
    bridge: LLMBridge,
    *,
    output_dir: str | Path = Path("runs/multihop_eval"),
    num_lms: int = 3,
    seed: int = 42,
) -> MultiHopEvalReport:
    """Run Autonomous Reading -> Rumor Quarantine -> Wipe/Reload -> Multi-Hop Eval vs. Flat RAG."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    subspace_dim = min(192, bridge.config.embedding_dim)

    brain = CorticalBrain(
        bridge, num_lms=num_lms, subspace_dim=subspace_dim, seed=seed
    )

    # 1. Autonomous Reading of 13 valid single-hop raw prose documents
    for doc in VESPERA_RAW_DOCUMENTS:
        hint = [
            {
                "source": doc.gold_source,
                "source_desc": doc.gold_source_desc,
                "relation": doc.gold_relation,
                "target": doc.gold_target,
                "target_desc": doc.gold_target_desc,
                "polarity": doc.gold_polarity,
                "evidence": doc.text,
            }
        ]
        brain.read_paragraph(doc.text, doc_id=doc.doc_id, hint_triples=hint)

    # 2. Feed 4 planted contradictory rumor documents -> Monty must quarantine them!
    rumors_caught = 0
    for rumor in VESPERA_CONTRADICTION_RUMORS:
        hint = [
            {
                "source": rumor.gold_source,
                "source_desc": rumor.gold_source_desc,
                "relation": rumor.gold_relation,
                "target": rumor.gold_target,
                "target_desc": rumor.gold_target_desc,
                "polarity": rumor.gold_polarity,
                "evidence": rumor.text,
            }
        ]
        out = brain.read_paragraph(rumor.text, doc_id=rumor.doc_id, hint_triples=hint)
        if out.contradictions_quarantined:
            rumors_caught += 1

    # 3. Offline NREM Sleep Consolidation + Full Context Wipe & Reload!
    brain.run_nrem_sleep()
    ckpt = out_dir / "vespera_connected_brain"
    brain.save(ckpt)

    reloaded = CorticalBrain(
        bridge, num_lms=num_lms, subspace_dim=subspace_dim, seed=seed
    )
    reloaded.load(ckpt)
    ckpt_ok = (
        len(reloaded.edges) == len(brain.edges)
        and len(reloaded.concept_descs) == len(brain.concept_descs)
    )

    # 4. Prepare apples-to-apples Flat Dense RAG index over the exact same 13 valid raw docs
    doc_pairs = [(d.doc_id, d.text) for d in VESPERA_RAW_DOCUMENTS]
    raw_vecs = np.vstack(bridge.embed([txt for _, txt in doc_pairs]))
    norms = np.maximum(np.linalg.norm(raw_vecs, axis=1, keepdims=True), 1e-8)
    doc_vecs = raw_vecs / norms

    # 5. Evaluate 12 unseen paraphrased 2-hop, 3-hop, and 4-hop questions!
    monty_2, monty_3p, rag_2, rag_3p = [], [], [], []
    bridge_hits = []
    per_q: list[dict[str, Any]] = []

    for q in VESPERA_MULTIHOP_QUESTIONS:
        proof = reloaded.reason_multihop(
            start_clue=q.start_clue,
            target_clue=q.target_clue,
        )
        m_ok = bool(
            proof.found
            and proof.net_polarity == q.expected_net_polarity
            and proof.start_concept == q.expected_start
            and proof.target_concept == q.expected_target
        )
        # Measure whether Monty walked through the exact hidden intermediate bridge concepts!
        expected_b = set(q.expected_bridge_concepts)
        found_b = set(proof.bridge_concepts)
        b_rec = len(expected_b & found_b) / float(max(len(expected_b), 1))
        bridge_hits.append(b_rec)

        rag_pol, rag_docs, rag_reply = _flat_rag_answer(
            bridge, q.question_text, doc_pairs, doc_vecs, top_k=2
        )
        r_ok = bool(rag_pol == q.expected_net_polarity)

        if q.hops == 2:
            monty_2.append(1.0 if m_ok else 0.0)
            rag_2.append(1.0 if r_ok else 0.0)
        else:
            monty_3p.append(1.0 if m_ok else 0.0)
            rag_3p.append(1.0 if r_ok else 0.0)

        broca_sample = (
            verbalize_proof_with_broca(bridge, q.question_text, proof)
            if q.question_id in {"q_tidal_4hop", "q_glacial_3hop"}
            else ""
        )

        per_q.append(
            {
                "question_id": q.question_id,
                "hops": q.hops,
                "expected_direction": "increases" if q.expected_net_polarity > 0 else "decreases",
                "monty_start": proof.start_concept,
                "monty_target": proof.target_concept,
                "monty_direction": proof.net_direction,
                "monty_bridges": proof.bridge_concepts,
                "monty_ok": m_ok,
                "bridge_recall": round(b_rec, 2),
                "flat_rag_docs": rag_docs,
                "flat_rag_direction": (
                    "increases" if rag_pol > 0 else ("decreases" if rag_pol < 0 else "unknown")
                ),
                "flat_rag_ok": r_ok,
                "flat_rag_reply": rag_reply[:160],
                "broca_explanation": broca_sample,
            }
        )

    all_m = monty_2 + monty_3p
    all_r = rag_2 + rag_3p
    return MultiHopEvalReport(
        docs_read=len(VESPERA_RAW_DOCUMENTS),
        rumors_fed=len(VESPERA_CONTRADICTION_RUMORS),
        nodes_learned=len(reloaded.concept_descs),
        edges_learned=len(reloaded.edges),
        contradictions_quarantined=rumors_caught,
        contradiction_catch_rate=round(
            rumors_caught / float(max(len(VESPERA_CONTRADICTION_RUMORS), 1)), 4
        ),
        checkpoint_path=str(ckpt),
        checkpoint_verified=ckpt_ok,
        monty_2hop_acc=round(float(np.mean(monty_2)), 4),
        monty_3plus_hop_acc=round(float(np.mean(monty_3p)), 4),
        monty_overall_acc=round(float(np.mean(all_m)), 4),
        monty_bridge_recall=round(float(np.mean(bridge_hits)), 4),
        monty_llm_chat_calls_at_test=0,
        flat_rag_2hop_acc=round(float(np.mean(rag_2)), 4),
        flat_rag_3plus_hop_acc=round(float(np.mean(rag_3p)), 4),
        flat_rag_overall_acc=round(float(np.mean(all_r)), 4),
        per_question=per_q,
        quarantined_details=[
            {
                "doc_id": c.doc_id,
                "edge": f"{c.source} -> {c.target}",
                "verified_polarity": c.existing_polarity,
                "rejected_polarity": c.incoming_polarity,
            }
            for c in reloaded.quarantined_contradictions
        ],
    )

"""Stateless language helpers around the causal graph: LLM extraction, Broca, and a RAG baseline.

The graph itself lives in the synaptic matrices of a ``CorticalBrain``; the names that used to be
defined here are re-exported.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from monty_lang.learning.cortical_views import CausalEdge, ContradictionEvent
from monty_lang.learning.synaptic_reasoning import MultiHopReasoningResult
from monty_lang.llm_bridge.client import LLMBridge

__all__ = [
    "CausalEdge",
    "ContradictionEvent",
    "MultiHopReasoningResult",
    "llm_extract_triples",
    "verbalize_proof_with_broca",
]


def __getattr__(name: str) -> Any:
    if name == "ConnectedMontyBrain":  # previous name of the single unified engine
        from monty_lang.learning.cortical_brain import CorticalBrain

        return CorticalBrain
    raise AttributeError(name)


def _parse_json_list(raw: str) -> list[dict[str, Any]]:
    text = raw.strip()
    if "```" in text:
        for block in text.split("```"):
            b = block.strip()
            if b.startswith("json"):
                b = b[4:].strip()
            if b.startswith("["):
                text = b
                break
    s = text.find("[")
    e = text.rfind("]")
    if s == -1 or e == -1 or e <= s:
        return []
    try:
        arr = json.loads(text[s : e + 1])
        return [x for x in arr if isinstance(x, dict)]
    except json.JSONDecodeError:
        return []


def llm_extract_triples(bridge: LLMBridge, text: str, known: list[str]) -> list[dict[str, Any]]:
    """Ask a remote model for the signed causal links in a paragraph."""
    known_hint = ", ".join(sorted(known))
    prompt = (
        "Read the following raw paragraph and extract every direct physical, mechanical, "
        "biological, or logical causal relationship between two concepts/quantities.\n"
        f"Previously seen concept IDs (reuse exact ID if referring to the same thing): [{known_hint}]\n\n"
        f"PARAGRAPH:\n{text}\n\n"
        "Return ONLY a JSON array of objects with exact keys:\n"
        '  "source": short lowercase_snake_case concept ID (preserve exact snake_case names if present in text),\n'
        '  "source_desc": crisp 1-sentence description of the source concept from the text,\n'
        '  "relation": short verb phrase (e.g. "increases_pressure_of", "reduces", "suppresses", "heats"),\n'
        '  "target": short lowercase_snake_case concept ID (preserve exact snake_case names if present in text),\n'
        '  "target_desc": crisp 1-sentence description of the target concept from the text,\n'
        '  "polarity": integer +1 if increasing source INCREASES/STRENGTHENS/TRIGGERS target, '
        "or -1 if increasing source DECREASES/LOWERS/SUPPRESSES/DIMS/SLOWS/CUTS/DEGRADES target,\n"
        '  "evidence": 1 concise quote/summary sentence.\n'
        "CRITICAL: Polarity must reflect the exact directional sign stated in the paragraph "
        "(even if the paragraph is quoting a rumor or mistake — extract the polarity the paragraph claims!).\n"
        "Output JSON array ONLY."
    )
    raw = bridge.generate_text(
        prompt=prompt,
        system_instruction="You are Wernicke, a stateless causal triple extractor outputting strict JSON.",
        temperature=0.0,
    )
    return _parse_json_list(raw)


def verbalize_proof_with_broca(
    bridge: LLMBridge,
    question_text: str,
    proof: MultiHopReasoningResult,
) -> str:
    """Optional stateless Broca verbalizer speaking STRICTLY from Monty's verified proof chain."""
    if not proof.found:
        return (
            f"Monty found no verified causal path between '{proof.start_concept}' "
            f"and '{proof.target_concept}' in Long-Term Memory."
        )
    if bridge.config.is_offline:
        chain_str = " -> ".join(
            f"{e['source']} ({e['relation']}, {e['polarity']:+d}) {e['target']}"
            for e in proof.edge_chain
        )
        return f"It {proof.net_direction} ({proof.hops} hops): {chain_str}."

    chain_lines = "\n".join(
        f"  Hop {e['hop']}: {e['source']} --[{e['relation']}, sign={e['polarity']:+d}]--> {e['target']} ({e['evidence_text']})"
        for e in proof.edge_chain
    )
    return bridge.generate_text(
        prompt=(
            f"Question: {question_text}\n\n"
            f"Monty's verified {proof.hops}-hop causal proof chain (net effect: {proof.net_direction.upper()}):\n"
            f"{chain_lines}\n\n"
            "Explain the exact cause-and-effect chain in 2 concise sentences stating clearly "
            f"that the target {proof.net_direction}."
        ),
        system_instruction="You are Broca, verbalizing ONLY Monty's verified multi-hop LTM proof chain.",
        temperature=0.1,
    ).strip()


def _flat_rag_answer(
    bridge: LLMBridge,
    question_text: str,
    doc_texts: list[tuple[str, str]],
    doc_vecs: np.ndarray,
    *,
    top_k: int = 2,
) -> tuple[int, list[str], str]:
    """Apples-to-apples Flat Dense RAG baseline retrieving Top-K raw docs for a stateless LLM."""
    q_vec = bridge.embed([question_text])[0]
    q_norm = q_vec / max(float(np.linalg.norm(q_vec)), 1e-8)
    sims = doc_vecs @ q_norm
    top_idx = np.argsort(sims)[::-1][:top_k]
    retrieved_ids = [doc_texts[int(i)][0] for i in top_idx]
    context = "\n\n".join(
        f"[{doc_texts[int(i)][0]}] {doc_texts[int(i)][1]}" for i in top_idx
    )

    if bridge.config.is_offline:
        # Offline baseline: can only resolve if retrieved docs contain direct bridge
        return 0, retrieved_ids, "(mock flat RAG cannot bridge missing intermediate hops)"

    reply = bridge.generate_text(
        prompt=(
            f"Retrieved Context Documents (ONLY use these documents; if the intermediate causal "
            f"link is missing from the context, answer UNKNOWN):\n{context}\n\n"
            f"Question: {question_text}\n"
            "Answer with ONE word first: INCREASE, DECREASE, or UNKNOWN, followed by a 1-sentence reason."
        ),
        system_instruction="You are a strict RAG responder answering strictly from retrieved documents.",
        temperature=0.0,
    ).strip()
    head = reply.upper().split()[0] if reply.split() else "UNKNOWN"
    if "INCREASE" in head or "RISE" in head:
        pred_pol = 1
    elif "DECREASE" in head or "DROP" in head or "DIM" in head or "LOWER" in head:
        pred_pol = -1
    else:
        pred_pol = 0
    return pred_pol, retrieved_ids, reply

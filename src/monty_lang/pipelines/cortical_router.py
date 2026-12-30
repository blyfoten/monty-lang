"""Wernicke-Driven General Cortical Router & Clean 0-LLM Broca Verbalizer.

Centralizes natural-language structural parsing and clean 0-LLM speech realization out of
``unified_chat.py`` so every cortical organ (Continuous/Log-Scale Manifolds, Dimensional Grid,
Stage 4 Nested EventFrames, Discrete Grid Frames, and Cross-Domain Comparison) routes cleanly
through one modular interface without scattered ad-hoc regex blocks or noisy debug banners.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Literal

from monty_lang.learning.cortical_broca import BrocaFrame, CorticalBrocaModel
from monty_lang.learning.cortical_reader import CorticalGrammarModel
from monty_lang.learning.cross_domain_compare import extract_comparison_pair
from monty_lang.learning.nested_frames import EPISTEMIC_THAT_VERBS_PATTERN

RouteIntent = Literal[
    "TEACH_GRID",
    "TEACH_SCALING",
    "TEACH_NESTED",
    "QUERY_DIMENSION",
    "QUERY_SCALING",
    "QUERY_GRID",
    "QUERY_NESTED",
    "QUERY_COMPARE",
    "GENERAL",
]

_SCALE_WORDS: dict[str, float] = {
    "double": 2.0, "doubles": 2.0, "doubled": 2.0, "doubling": 2.0,
    "triple": 3.0, "triples": 3.0, "tripled": 3.0, "tripling": 3.0,
    "quadruple": 4.0, "quadruples": 4.0, "quadrupled": 4.0, "quadrupling": 4.0,
    "halve": 0.5, "halves": 0.5, "halved": 0.5, "halving": 0.5, "half": 0.5,
    "quarter": 0.25, "quarters": 0.25, "quartered": 0.25, "quartering": 0.25,
}


@dataclass(frozen=True)
class RouteDecision:
    intent: RouteIntent
    wernicke_predicates: tuple[str, ...] = ()
    is_imperative_teach: bool = False
    is_question: bool = False


def parse_scale_factor(word_or_phrase: str) -> float | None:
    """Parse a quantitative scaling cue (``doubles``, ``triples``, ``halves``, ``4x``, ``3 times``)."""
    low = word_or_phrase.strip().lower()
    if low in _SCALE_WORDS:
        return _SCALE_WORDS[low]
    m_num = re.search(r"(\d+(?:\.\d+)?)\s*(?:x|times|fold)\b", low)
    if m_num:
        val = float(m_num.group(1))
        if val > 0:
            return val
    return None


def extract_dimensional_pair(text: str) -> tuple[str, str] | None:
    """Extract two quantities/units from a dimensional compatibility question."""
    clean = text.strip().rstrip("?!. ")
    patterns = (
        r"^(?:can\s+(?:you|i|we)\s+)?add\s+([a-z0-9_ ]{2,32}?)\s+(?:and|to|with|\+)\s+([a-z0-9_ ]{2,32})$",
        (
            r"^(?:are|is)\s+([a-z0-9_ ]{2,32}?)\s+and\s+([a-z0-9_ ]{2,32}?)\s+"
            r"(?:dimensionally\s+)?compatible(?:\s+dimensionally)?$"
        ),
        r"^(?:do|does)\s+([a-z0-9_ ]{2,32}?)\s+and\s+([a-z0-9_ ]{2,32}?)\s+have\s+the\s+same\s+(?:dimension|dimensions|units)$",
    )
    for pat in patterns:
        m = re.match(pat, clean, flags=re.IGNORECASE)
        if m:
            a = re.sub(r"^(?:the|a|an)\s+", "", m.group(1).strip(), flags=re.IGNORECASE).strip()
            b = re.sub(r"^(?:the|a|an)\s+", "", m.group(2).strip(), flags=re.IGNORECASE).strip()
            if a and b and a.lower() != b.lower():
                return a, b
    return None


def extract_scaling_query(
    text: str,
    known_vars: set[str],
) -> tuple[str, dict[str, float], set[str]] | None:
    """Extract ``(target_var, interventions_ratio, held_constant_vars)`` from a quantitative counterfactual."""
    if not known_vars:
        return None
    clean = text.strip().rstrip("?!.")
    low = clean.lower()

    if not re.search(
        r"\b(?:doubl\w*|tripl\w*|quadrupl\w*|halv\w*|quarter\w*|\d+(?:\.\d+)?\s*(?:x|times|fold))\b",
        low,
    ):
        return None

    m_split = re.search(r"\b(?:if|when)\s+(.+)$", low)
    if not m_split:
        return None
    prefix = low[: m_split.start()]
    cond_str = m_split.group(1)

    sorted_vars = sorted(known_vars, key=len, reverse=True)
    target_var: str | None = None
    for v in sorted_vars:
        v_pat = re.escape(v.replace("_", " "))
        if re.search(rf"\b{v_pat}\b", prefix):
            target_var = v
            break
    if target_var is None:
        return None

    interventions: dict[str, float] = {}
    held_constant: set[str] = set()
    for cl in re.split(r"\s+and\s+|,\s*", cond_str):
        cl_s = cl.strip()
        if not cl_s:
            continue
        matched_v: str | None = None
        for v in sorted_vars:
            if v == target_var:
                continue
            v_pat = re.escape(v.replace("_", " "))
            if re.search(rf"\b{v_pat}\b", cl_s):
                matched_v = v
                break
        if matched_v is None:
            continue
        if re.search(
            r"\b(?:stays?\s+constant|remains?\s+(?:constant|fixed|unchanged)|is\s+(?:constant|fixed)|holding\s+.+\s+(?:constant|fixed))\b",
            cl_s,
        ):
            held_constant.add(matched_v)
            continue
        m_w = re.search(
            r"\b(doubles?|triples?|quadruples?|halves?|quarters?|doubled|tripled|quadrupled|halved|"
            r"doubling|tripling|quadrupling|halving|\d+(?:\.\d+)?\s*(?:x|times|fold))\b",
            cl_s,
        )
        if not m_w:
            continue
        mult = parse_scale_factor(m_w.group(1))
        if mult is None:
            continue
        if re.search(r"\b(?:reduc\w*|decreas\w*|drop\w*|divid\w*)\b", cl_s) and mult > 1.0:
            mult = 1.0 / mult
        interventions[matched_v] = mult

    if not interventions:
        return None
    return target_var, interventions, held_constant


def classify_turn_route(
    text: str,
    *,
    grammar: CorticalGrammarModel | None = None,
    has_continuous_manifolds: bool = False,
    has_nested_props: bool = False,
    has_grid_frames: bool = False,
) -> RouteDecision:
    """Wernicke-assisted general intent router (replaces scattered ad-hoc checks)."""
    clean = text.strip()
    low = clean.lower()
    is_q = clean.endswith("?") or bool(
        re.match(r"^(?:what|who|where|when|why|how|can|does|do|did|is|are)\b", low)
    )
    is_teach = (not clean.endswith("?")) and bool(
        re.match(r"^(?:please\s+)?(?:remember|learn|note)\s+(?:that\s+)?", low)
    )

    preds: tuple[str, ...] = ()
    if grammar is not None and len(clean) <= 220:
        try:
            _, _, clauses = grammar.parse_sentence(clean)
            preds = tuple(c.predicate_stem for c in clauses if c.predicate_stem)
        except Exception:  # noqa: BLE001
            preds = ()

    if is_teach:
        if re.search(r"\b(?:comes?\s+after|follows?|precedes?)\b", low) or (
            re.search(r"\bto\s+[a-z][a-z0-9_-]*\b", low)
            and re.search(r"\b(?:forward|backward|repeat|times|step|move)\b", low)
        ):
            return RouteDecision("TEACH_GRID", preds, True, False)
        if re.search(
            r"\b(?:doubling|tripling|quadrupling|halving)\b.+\bby\s+\d+(?:\.\d+)?\s*(?:x|times|fold)\b",
            low,
        ):
            return RouteDecision("TEACH_SCALING", preds, True, False)
        if re.search(
            rf"\b(?:if\s+.+(?:,|then)|when|until|unless|because|although|(?:{EPISTEMIC_THAT_VERBS_PATTERN})\s+that)\b",
            low,
        ):
            return RouteDecision("TEACH_NESTED", preds, True, False)
        return RouteDecision("GENERAL", preds, True, False)

    if extract_dimensional_pair(clean) is not None:
        return RouteDecision("QUERY_DIMENSION", preds, False, is_q)
    if has_continuous_manifolds and re.search(
        r"\b(?:doubl\w*|tripl\w*|quadrupl\w*|halv\w*|quarter\w*|\d+(?:\.\d+)?\s*(?:x|times|fold))\b",
        low,
    ):
        return RouteDecision("QUERY_SCALING", preds, False, is_q)
    if extract_comparison_pair(clean) is not None:
        return RouteDecision("QUERY_COMPARE", preds, False, is_q)
    if has_nested_props and (
        re.search(r"\bif\s+", low)
        or re.match(r"^(?:when\b|why\b|until\s+when\b|what\s+stops?\b|what\s+(?:did|does|do)\s+)", low)
    ):
        return RouteDecision("QUERY_NESTED", preds, False, is_q)
    if has_grid_frames and re.search(
        r"(?:\+|\-|\*|×|\^|\b(?:after|before|earlier|later|from\s+.+\s+to|plus|minus|times|power)\b)",
        low,
    ):
        return RouteDecision("QUERY_GRID", preds, False, is_q)

    return RouteDecision("GENERAL", preds, False, is_q)


# ---------------------------------------------------------------------------
# Clean 0-LLM Broca Surface Verbalization (Natural Replies, Metadata in Trace!)
# ---------------------------------------------------------------------------


def verbalize_scaling_reply(
    *,
    target_var: str,
    interventions_ratio: dict[str, float],
    ratio: float,
    steps: list[dict[str, Any]],
    mode: str = "forward",
) -> str:
    """Realize a crisp, natural 0-LLM English reply for single- or multi-manifold scaling."""
    delta_log = math.log(ratio) if ratio > 0 else 0.0
    recip_txt = ""
    if 0.0 < ratio < 0.99:
        inv = 1.0 / ratio
        if abs(inv - round(inv)) < 0.02:
            recip_txt = f" (1/{round(inv)}×)"

    int_desc = ", ".join(f"{k.replace('_', ' ')} × {v:g}" for k, v in interventions_ratio.items())
    t_pretty = target_var.replace("_", " ")
    if len(steps) == 1:
        law = steps[0]["law"]
        return (
            f"Under ({int_desc}), {t_pretty} scales by {ratio:.4g}×{recip_txt} "
            f"({mode} log-phase shift Δlog = {delta_log:+.3f}; law: {law})."
        )
    chain_txt = " ⇒ ".join(
        f"{st['derived_var'].replace('_', ' ')} × {st['ratio']:.4g} [{st['manifold']}]"
        for st in steps
    )
    return (
        f"Across {len(steps)} coupled manifolds ({int_desc}), {t_pretty} scales by {ratio:.4g}×{recip_txt} "
        f"(Δlog = {delta_log:+.3f}): {chain_txt}."
    )


def verbalize_dimensional_reply(chk: dict[str, Any]) -> str:
    """Realize a crisp 0-LLM English reply for dimensional compatibility checks."""
    a, b = chk["var_a"], chk["var_b"]
    if chk["compatible"]:
        return (
            f"Yes — {a} and {b} are dimensionally compatible: both lie at {chk['dim_a']} "
            "on the orthogonal dimensional reference frame."
        )
    return (
        f"No — you cannot add {a} ({chk['dim_a']}) and {b} ({chk['dim_b']}): "
        "they occupy different coordinates on the orthogonal dimensional reference frame (DIMENSION_MISMATCH)."
    )


def verbalize_epistemic_with_broca(
    broca: CorticalBrocaModel | None,
    *,
    outer_text: str,
    content_text: str,
    agent: str = "",
    action: str = "",
) -> str:
    """Realize a clean 0-LLM epistemic THAT answer via CorticalBrocaModel when available."""
    if broca is not None and agent and action:
        utt = broca.generate(
            BrocaFrame(dialogue_act="ASSERT", action=action, agent=agent, patient=f"that {content_text}", tense="Past")
        )
        if utt.text.strip():
            return utt.text.strip()
    return f"{outer_text} that {content_text}."

"""Deterministic 0-LLM Cognitive Intent Router & Execution Helper for Monty.

Detects natural-language phrasings (including pronoun-resolved utterances from
``DiscourseWorkingMemory``) and extracts structured slots for the 4 causal
reasoning skills on ``ConnectedMontyBrain``:
  1. ``root_cause_diagnosis``  -> ``ConnectedMontyBrain.diagnose_root_causes``
  2. ``competing_causes``      -> ``ConnectedMontyBrain.evaluate_competing_causes``
  3. ``structural_analogy``    -> ``ConnectedMontyBrain.solve_structural_analogy``
  4. ``claim_verification``    -> ``ConnectedMontyBrain.verify_causal_claim``

Carefully preserves all existing ``UnifiedMontyChat`` routes (plain lookups,
1-shot teaching, single-cause multi-hop, SymPy math solver, NREM/REM sleep, and
tactile physics-law verification) by returning ``None`` whenever none of the 4
skills match. Makes ZERO LLM or cloud calls.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from monty_lang.envs.curriculum_500 import _slugify

if TYPE_CHECKING:
    from monty_lang.learning.discourse_memory import DiscourseWorkingMemory
    from monty_lang.learning.knowledge_graph_lm import ConnectedMontyBrain

# =============================================================================
# Lexicons & Guards (100% deterministic, 0 LLM)
# =============================================================================

# Physics tactile law keywords (mirrors unified_chat._heuristic_route so we never steal them).
_PHYSICS_LAW_KEYWORDS: dict[str, tuple[str, ...]] = {
    "lever_torque_balance": ("lever", "wrench", "crowbar", "fulcrum", "handle"),
    "gear_ratio_kinematics": ("gear", "pinion", "teeth", "sprocket"),
    "hooke_spring_energy": ("spring", "coil", "stretch", "compress", "elastic"),
    "ohm_power_law": ("resistor", "resistance", "ohm", "voltage", "battery", "wattage"),
    "power_rule_derivative": ("derivative", "differentiating", "exponent"),
    "bernoulli_venturi": ("venturi", "pipe", "constriction", "diffuser", "throat", "carburetor"),
}

_PHYSICS_PERTURBATION_RE = re.compile(
    r"\b(if\s+i\s+double|if\s+i\s+triple|tripling|doubling|halving|shortening|"
    r"stretching|squeezing|compressing|effort\s+force|lever\s+arm|lever\s+handle|"
    r"require\s+more\s+force|require\s+less\s+force)\b",
    re.IGNORECASE,
)

# Directional phrases for observed symptoms & cause pushes.
_NEG_DIRECTION_PATTERNS: tuple[str, ...] = (
    r"go(?:es|ing)?\s+down",
    r"went\s+down",
    r"slow(?:ed|s|ing)?\s+down",
    r"cool(?:ed|s|ing)?\s+down",
    r"drop(?:ped|s|ping)?\s+down",
    r"fall(?:s|ing)?\s+down",
    r"fell\s+down",
    r"drop(?:ped|s|ping)?",
    r"fell",
    r"fall(?:s|ing)?",
    r"decreas(?:e[ds]?|ing)",
    r"declin(?:e[ds]?|ing)",
    r"dip(?:ped|s|ping)?",
    r"plung(?:e[ds]?|ing)",
    r"lower(?:ed|s|ing)?",
    r"slow(?:ed|s|ing)?",
    r"weaken(?:ed|s|ing)?",
    r"shrink(?:s|ing)?",
    r"shrank",
    r"stall(?:ed|s|ing)?",
    r"dim(?:med|s|ming)?",
    r"reduc(?:e[ds]?|ing)",
    r"cool(?:ed|s|ing)?",
    r"too\s+low",
    r"so\s+low",
    r"low",
)

_POS_DIRECTION_PATTERNS: tuple[str, ...] = (
    r"go(?:es|ing)?\s+up",
    r"went\s+up",
    r"speed(?:s|ing)?\s+up",
    r"sped\s+up",
    r"heat(?:ed|s|ing)?\s+up",
    r"warm(?:ed|s|ing)?\s+up",
    r"ramp(?:ed|s|ing)?\s+up",
    r"turn(?:ed|s|ing)?\s+up",
    r"spik(?:e[ds]?|ing)",
    r"rose",
    r"ris(?:e[sn]?|ing)",
    r"increas(?:e[ds]?|ing)",
    r"rais(?:e[ds]?|ing)",
    r"surg(?:e[ds]?|ing)",
    r"jump(?:ed|s|ing)?",
    r"climb(?:ed|s|ing)?",
    r"grow(?:s|n|ing)?",
    r"grew",
    r"soar(?:ed|s|ing)?",
    r"overheat(?:ed|s|ing)?",
    r"accelerat(?:e[ds]?|ing)",
    r"boost(?:ed|s|ing)?",
    r"expand(?:ed|s|ing)?",
    r"widen(?:ed|s|ing)?",
    r"too\s+high",
    r"so\s+high",
    r"excessive",
    r"high",
)

_ALL_DIR_ALT = "|".join(
    sorted((*_NEG_DIRECTION_PATTERNS, *_POS_DIRECTION_PATTERNS), key=len, reverse=True)
)
_NEG_DIR_RE = re.compile(r"\b(?:" + "|".join(_NEG_DIRECTION_PATTERNS) + r")\b", re.IGNORECASE)
_POS_DIR_RE = re.compile(r"\b(?:" + "|".join(_POS_DIRECTION_PATTERNS) + r")\b", re.IGNORECASE)

# Causal verbs with polarity for claim verification (longest first).
_POS_CAUSAL_VERBS: tuple[str, ...] = (
    "send signals up to",
    "sends signals up to",
    "send signals to",
    "sends signals to",
    "heat up",
    "heats up",
    "warm up",
    "warms up",
    "speed up",
    "speeds up",
    "turn up",
    "turns up",
    "drive up",
    "drives up",
    "push up",
    "pushes up",
    "spin up",
    "spins up",
    "ramp up",
    "ramps up",
    "open up",
    "opens up",
    "spin faster",
    "spins faster",
    "increases",
    "increase",
    "raises",
    "raise",
    "heats",
    "heat",
    "warms",
    "warm",
    "widens",
    "widen",
    "accelerates",
    "accelerate",
    "tightens",
    "tighten",
    "boosts",
    "boost",
    "triggers",
    "trigger",
    "strengthens",
    "strengthen",
    "amplifies",
    "amplify",
    "drives",
    "drive",
    "pumps",
    "pump",
    "grows",
    "grow",
    "expands",
    "expand",
    "improves",
    "improve",
    "activates",
    "activate",
    "excites",
    "excite",
    "signals",
    "signal",
    "contracts",
    "contract",
    "opens",
    "open",
    "elevates",
    "elevate",
    "induces",
    "induce",
    "causes",
    "cause",
    "spins",
    "spin",
)

_NEG_CAUSAL_VERBS: tuple[str, ...] = (
    "slow down",
    "slows down",
    "cool down",
    "cools down",
    "cut down",
    "cuts down",
    "flush away",
    "flushes away",
    "bring down",
    "brings down",
    "drive down",
    "drives down",
    "push down",
    "pushes down",
    "drop down",
    "drops down",
    "turn down",
    "turns down",
    "shut down",
    "shuts down",
    "hold back",
    "holds back",
    "reduces",
    "reduce",
    "lowers",
    "lower",
    "suppresses",
    "suppress",
    "dims",
    "dim",
    "slows",
    "slow",
    "cuts",
    "cut",
    "degrades",
    "degrade",
    "blocks",
    "block",
    "inhibits",
    "inhibit",
    "decreases",
    "decrease",
    "weakens",
    "weaken",
    "stops",
    "stop",
    "limits",
    "limit",
    "prevents",
    "prevent",
    "drops",
    "drop",
    "cools",
    "cool",
    "shrinks",
    "shrink",
    "brakes",
    "brake",
    "chokes",
    "choke",
    "dampens",
    "dampen",
    "attenuates",
    "attenuate",
    "closes",
    "close",
    "narrows",
    "narrow",
    "depresses",
    "depress",
    "drains",
    "drain",
)

_POS_VERB_SET = {v.lower() for v in _POS_CAUSAL_VERBS}
_NEG_VERB_SET = {v.lower() for v in _NEG_CAUSAL_VERBS}
_CAUSAL_VERB_ALT = "|".join(
    re.escape(v)
    for v in sorted((*_POS_CAUSAL_VERBS, *_NEG_CAUSAL_VERBS), key=len, reverse=True)
)

# Leading modifiers on a source phrase that invert the effective source->target polarity.
_NEG_SOURCE_MODIFIER_RE = re.compile(
    r"^(?:the\s+)?(?:slower|lower|less|weaker|cooler|smaller|narrower|"
    r"decreasing|reducing|lowering|cooling|weakening|slowing|closing|dropping|stopping)\b",
    re.IGNORECASE,
)

# Periphrastic causatives whose polarity lives in the complement ("cause X to drop").
_CAUSATIVE_VERBS = {"cause", "causes", "trigger", "triggers", "induce", "induces", "drive", "drives"}
_CAUSATIVE_COMPLEMENT_RE = re.compile(rf"\s+to\s+({_ALL_DIR_ALT})$", re.IGNORECASE)

# Stop words that cannot stand alone as a valid entity slot.
_STOP_ONLY = {
    "it", "that", "this", "what", "which", "who", "where", "when", "why", "how",
    "something", "anything", "nothing", "everything", "true", "false", "both",
    "more", "less", "up", "down", "on", "off", "in", "out",
}


# =============================================================================
# Entity Grounding & Common-Target Helpers (0 LLM)
# =============================================================================


def _clean_slot(raw: str) -> str:
    txt = raw.strip().strip(" ?!.,;:\"'`")
    txt = re.sub(r"^(?:the|a|an)\s+", "", txt, flags=re.IGNORECASE)
    return txt.strip()


def direction_from_phrase(phrase: str) -> int | None:
    """Return +1 or -1 if ``phrase`` expresses a directional change, else None."""
    neg_m = _NEG_DIR_RE.search(phrase)
    pos_m = _POS_DIR_RE.search(phrase)
    if neg_m and not pos_m:
        return -1
    if pos_m and not neg_m:
        return 1
    if neg_m and pos_m:
        return -1 if neg_m.start() < pos_m.start() else 1
    return None


def _is_existing_protected_route(user_text: str) -> bool:
    """Return True when ``user_text`` clearly belongs to an existing UnifiedMontyChat organ."""
    t = user_text.strip()
    low = t.lower()
    if not low:
        return True

    # 1) Sleep consolidation
    if re.search(r"\b(go to sleep|run sleep|consolidate memory|nrem)\b", low):
        return True

    # 2) Symbolic math / equation solver (mirrors unified_chat._detect_equation_request)
    if re.search(r"d/d[a-zA-Z]\w*\s*\([^)]+\)", t):
        return True
    if "=" in t and "::" not in t:
        cleaned = re.sub(
            r"^(?:please\s+|can you\s+|could you\s+)?(?:solve|rearrange|compute|isolate|calculate)\s+",
            "",
            t,
            flags=re.IGNORECASE,
        )
        cleaned = re.sub(
            r"\s*\b(?:for|isolate)\s+[a-zA-Z][a-zA-Z0-9_]*\b.*$",
            "",
            cleaned,
            flags=re.IGNORECASE,
        ).strip(" ?.!\"'`")
        if "=" in cleaned and len(cleaned) <= 80:
            lhs, rhs = cleaned.split("=", 1)
            if re.search(r"[0-9*+/\^()]|\b[a-zA-Z]{1,6}\b", lhs) and re.search(
                r"[0-9*+/\^()]|\b[a-zA-Z]{1,6}\b", rhs
            ):
                return True

    # 3) Explicit 1-shot teaching / remembering
    return bool(
        re.match(r"^(?:remember|learn|teach|note|fyi|fact|add)\b", low)
        or re.search(r"\b(?:remember that|teach you|note that|here is a new|read this)\b", low)
    )


def _is_physics_tactile_check(
    user_text: str,
    *,
    kg_brain: ConnectedMontyBrain | None,
    known_laws: set[str] | None,
) -> bool:
    """Return True if utterance targets a tactile physics-law check rather than KG verification."""
    low = user_text.lower()
    laws_to_check = known_laws if known_laws is not None else set(_PHYSICS_LAW_KEYWORDS.keys())
    matched_law = any(
        any(kw in low for kw in kws)
        for lid, kws in _PHYSICS_LAW_KEYWORDS.items()
        if lid in laws_to_check
    )
    if not matched_law:
        return False

    # If the utterance explicitly names a known KG causal node (e.g. cinder_spring, zorblax_coil),
    # do NOT yield to the generic physics keyword ("spring", "coil").
    if kg_brain is not None and kg_brain.concept_descs:
        for cid in kg_brain.candidate_concepts(low):
            phrase = cid.replace("_", " ")
            if cid in low or (
                " " in phrase
                and re.search(r"\b" + re.escape(phrase) + r"\b", low)
            ):
                return False

    return bool(
        _PHYSICS_PERTURBATION_RE.search(low)
        or re.search(
            r"\b(wouldn'?t|doesn'?t|true that|is it true|confirm|verify)\b", low
        )
    )


def ground_phrase_to_kg(
    phrase: str,
    kg_brain: ConnectedMontyBrain,
) -> tuple[str | None, float, str]:
    """Deterministically ground a natural-language phrase to a KG node (0 LLM calls).

    Returns ``(concept_id_or_None, confidence_score, match_method)``.
    Returns ``(None, 0.0, "ungrounded")`` honestly when no KG concept matches
    instead of snapping random unknown phrases to an unrelated node.
    """
    clean = phrase.strip().strip(" ?!.,;:\"'`")
    if not clean or not kg_brain.concept_descs:
        return None, 0.0, "empty"

    known = kg_brain.concept_descs

    # 1) Exact slug match
    slug = _slugify(clean)
    if slug in known:
        return slug, 99.0, "exact_slug"

    # 2) Stripped leading articles/modifiers + trailing change verbs
    stripped = re.sub(r"^(?:the|a|an|my|our|this|that)\s+", "", clean, flags=re.IGNORECASE)
    stripped_slug = _slugify(stripped)
    if stripped_slug in known:
        return stripped_slug, 98.0, "stripped_slug"

    # 3) Explicit snake_case identifier inside phrase
    for tok in re.findall(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b", clean.lower()):
        if tok in known:
            return tok, 97.0, "snake_id"

    # 4) Longest whole-word known concept phrase appearing inside the clue
    #    (handles "faster plume sieve spin" -> "plume_sieve", "heating the brine jacket" -> "brine_jacket").
    low_clean = clean.lower()
    ordered_ids = sorted(kg_brain.candidate_concepts(clean), key=len, reverse=True)
    for cid in ordered_ids:
        c_phrase = cid.replace("_", " ")
        pat = r"\b" + r"[\s_-]+".join(re.escape(w) for w in c_phrase.split()) + r"s?\b"
        if re.search(pat, low_clean):
            return cid, 95.0, "substring_concept"

    # 5) Simple singularization ("solar heaters" -> "solar_heater")
    if stripped_slug.endswith("s") and stripped_slug[:-1] in known:
        return stripped_slug[:-1], 92.0, "plural_slug"

    # 6) Token subset match on content tokens (e.g. "auger rotational speed" -> "auger_speed")
    p_tokens = {
        (t[:-1] if len(t) > 4 and t.endswith("s") and not t.endswith("ss") else t)
        for t in re.findall(r"[a-z0-9]+", low_clean)
        if len(t) >= 3
    }
    best_tok_cid: str | None = None
    best_tok_score = 0.0
    for cid in ordered_ids:
        c_tokens = {
            (t[:-1] if len(t) > 4 and t.endswith("s") and not t.endswith("ss") else t)
            for t in cid.split("_")
            if len(t) >= 3
        }
        if not c_tokens:
            continue
        inter = len(p_tokens & c_tokens)
        if inter == len(c_tokens) and len(c_tokens) >= 2:
            score = inter / max(len(p_tokens), 1)
            if score > best_tok_score:
                best_tok_score = score
                best_tok_cid = cid
    if best_tok_cid is not None:
        return best_tok_cid, round(85.0 + 5.0 * best_tok_score, 2), "token_subset"

    # 7) Cortical column fallback with honest similarity/margin gate (never blindly snaps!)
    cid, margin = kg_brain.ground_concept(clean)
    if cid is None:
        return None, 0.0, "ungrounded"

    err_id = kg_brain.agent.prediction_error(cid, "identity", clean)
    err_def = kg_brain.agent.prediction_error(cid, "define", clean)
    best_sim = 1.0 - min(err_id, err_def)
    is_offline = kg_brain.bridge.config.is_offline
    sim_thresh = 0.45 if is_offline else 0.52
    margin_thresh = 0.30 if is_offline else 0.25

    if best_sim >= sim_thresh and margin >= margin_thresh:
        return cid, round(best_sim, 3), "cortical_grounding"

    return None, 0.0, "ungrounded"


def infer_common_downstream_target(
    causes: Sequence[str],
    kg_brain: ConnectedMontyBrain,
    *,
    working_memory: DiscourseWorkingMemory | None = None,
    max_hops: int = 5,
) -> str | None:
    """Infer the closest common downstream KG target shared by all given causes."""
    if len(causes) < 2 or not kg_brain.edges:
        return None

    grounded_causes: list[str] = []
    for c in causes:
        cid, _, _ = ground_phrase_to_kg(c, kg_brain)
        if cid is None:
            return None
        grounded_causes.append(cid)

    reach_maps: list[dict[str, int]] = []
    for cid in grounded_causes:
        spread = kg_brain.predict_downstream(cid, max_hops=max_hops)
        rmap: dict[str, int] = {}
        for eff in spread.get("effects") or []:
            node = str(eff["concept"])
            hops = int(eff["hops"])
            if node not in rmap or hops < rmap[node]:
                rmap[node] = hops
        reach_maps.append(rmap)

    common = set(reach_maps[0].keys())
    for rm in reach_maps[1:]:
        common &= set(rm.keys())
    common -= set(grounded_causes)
    if not common:
        return None

    wm_ids = set(working_memory.recent_concepts) if working_memory is not None else set()
    # Prefer closest common node (min max-hops, then min total-hops, then WM presence, then name).
    ranked = sorted(
        common,
        key=lambda n: (
            max(rm[n] for rm in reach_maps),
            sum(rm[n] for rm in reach_maps),
            0 if n in wm_ids else 1,
            n,
        ),
    )
    return ranked[0]


# =============================================================================
# Slot Extractors for the 4 Reasoning Skills
# =============================================================================


def _extract_structural_analogy(text: str) -> dict[str, Any] | None:
    t = text.strip()

    # 1) Colon syntax: "vortel_ring : ice_friction :: zorblax_coil : ?"
    m_colon = re.match(
        r"^(.+?)\s*:\s*(.+?)\s*::\s*(.+?)\s*:\s*(?:\?|what|___+|x)\s*[?.!]*$",
        t,
        flags=re.IGNORECASE,
    )
    if m_colon:
        a, b, c = (_clean_slot(m_colon.group(i)) for i in (1, 2, 3))
        if a and b and c:
            return {"intent": "structural_analogy", "a": a, "b": b, "c": c}

    # 2) "What is to C as B is to A?" (note inverted order!)
    m_what_to = re.match(
        r"^(?:what|\?)\s+is\s+to\s+(.+?)\s+(?:as|what|like)\s+(.+?)\s+is\s+to\s+(.+?)[?.!]*$",
        t,
        flags=re.IGNORECASE,
    )
    if m_what_to:
        c = _clean_slot(m_what_to.group(1))
        b = _clean_slot(m_what_to.group(2))
        a = _clean_slot(m_what_to.group(3))
        if a and b and c:
            return {"intent": "structural_analogy", "a": a, "b": b, "c": c}

    # 3) "A is to B as C is to ?/what"
    m_is_to = re.match(
        r"^(?:analogy\s*:\s*)?(.+?)\s+is\s+to\s+(.+?)\s+(?:as|like)\s+(.+?)\s+is\s+to\s+(?:\?|what|which(?:\s+\w+)?|___+)\s*[?.!]*$",
        t,
        flags=re.IGNORECASE,
    )
    if m_is_to:
        a, b, c = (_clean_slot(m_is_to.group(i)) for i in (1, 2, 3))
        if a and b and c:
            return {"intent": "structural_analogy", "a": a, "b": b, "c": c}

    # 4) "B is to A as ?/what is to C"
    m_rev_is_to = re.match(
        r"^(?:analogy\s*:\s*)?(.+?)\s+is\s+to\s+(.+?)\s+(?:as|like)\s+(?:what|\?)\s+is\s+to\s+(.+?)[?.!]*$",
        t,
        flags=re.IGNORECASE,
    )
    if m_rev_is_to:
        b = _clean_slot(m_rev_is_to.group(1))
        a = _clean_slot(m_rev_is_to.group(2))
        c = _clean_slot(m_rev_is_to.group(3))
        if a and b and c:
            return {"intent": "structural_analogy", "a": a, "b": b, "c": c}

    # 5) "In C, what corresponds to B in A?" / "What in C corresponds to B in A?"
    m_corr1 = re.match(
        r"^in\s+(.+?),\s*what\s+(?:corresponds\s+to|plays\s+the\s+role\s+of|matches|is\s+analogous\s+to)\s+(.+?)\s+in\s+(.+?)[?.!]*$",
        t,
        flags=re.IGNORECASE,
    )
    if m_corr1:
        c = _clean_slot(m_corr1.group(1))
        b = _clean_slot(m_corr1.group(2))
        a = _clean_slot(m_corr1.group(3))
        if a and b and c:
            return {"intent": "structural_analogy", "a": a, "b": b, "c": c}

    m_corr2 = re.match(
        r"^what\s+in\s+(.+?)\s+(?:corresponds\s+to|plays\s+the\s+role\s+of|matches|is\s+analogous\s+to)\s+(.+?)\s+in\s+(.+?)[?.!]*$",
        t,
        flags=re.IGNORECASE,
    )
    if m_corr2:
        c = _clean_slot(m_corr2.group(1))
        b = _clean_slot(m_corr2.group(2))
        a = _clean_slot(m_corr2.group(3))
        if a and b and c:
            return {"intent": "structural_analogy", "a": a, "b": b, "c": c}

    return None


def _parse_cause_interventions(clause: str) -> list[tuple[str, int]]:
    """Parse a multi-cause clause into ``[(cause_phrase, push_dir), ...]`` (requires >= 2 causes)."""
    s = clause.strip().strip(" ?!.,;")
    if not s:
        return []

    # Strip trailing "simultaneously" / "at the same time" / "together"
    s = re.sub(
        r"\s+(?:simultaneously|at\s+the\s+same\s+time|together)$",
        "",
        s,
        flags=re.IGNORECASE,
    ).strip()

    # Case 1: "both <X> and <Y> <dir>" OR "<X> and <Y> both <dir>" OR "<X> and <Y> <dir>"
    m_shared = re.match(
        rf"^(?:both\s+)?(.+?)\s+and\s+(.+?)\s+(?:both\s+)?({_ALL_DIR_ALT})$",
        s,
        flags=re.IGNORECASE,
    )
    if m_shared:
        c1_raw, c2_raw, dir_raw = m_shared.group(1), m_shared.group(2), m_shared.group(3)
        # Ensure neither side already contains its own independent direction verb (handled in Case 2).
        if direction_from_phrase(c1_raw) is None and direction_from_phrase(c2_raw) is None:
            shared_dir = direction_from_phrase(dir_raw) or 1
            c1 = _clean_slot(c1_raw)
            c2 = _clean_slot(c2_raw)
            if c1 and c2 and c1.lower() != c2.lower() and c1.lower() not in _STOP_ONLY and c2.lower() not in _STOP_ONLY:
                return [(c1, shared_dir), (c2, shared_dir)]

    # Case 2: Independent directions per clause:
    # "solar heater increases and cryo chiller decreases"
    # "solar heater goes up while cryo chiller goes down"
    parts = re.split(r"\s+(?:and|while|whereas|,)\s+", s, flags=re.IGNORECASE)
    if len(parts) >= 2:
        parsed: list[tuple[str, int]] = []
        for p in parts:
            p_clean = re.sub(r"^(?:both|if|when)\s+", "", p.strip(), flags=re.IGNORECASE).strip()
            if not p_clean:
                continue
            # Try "<entity> <dir>"
            m_ed = re.match(rf"^(.+?)\s+({_ALL_DIR_ALT})$", p_clean, flags=re.IGNORECASE)
            if m_ed:
                ent = _clean_slot(m_ed.group(1))
                d = direction_from_phrase(m_ed.group(2)) or 1
                if ent and ent.lower() not in _STOP_ONLY:
                    parsed.append((ent, d))
                    continue
            # Try "<dir_gerund> <entity>" (e.g. "increasing solar heater")
            m_de = re.match(
                r"^(increasing|raising|heating|boosting|opening|decreasing|lowering|reducing|cooling|closing)\s+(.+)$",
                p_clean,
                flags=re.IGNORECASE,
            )
            if m_de:
                d = direction_from_phrase(m_de.group(1)) or 1
                ent = _clean_slot(m_de.group(2))
                if ent and ent.lower() not in _STOP_ONLY:
                    parsed.append((ent, d))
                    continue
        # Only accept if ALL non-empty parts parsed as distinct causes and len >= 2.
        if len(parsed) >= 2 and len({c.lower() for c, _ in parsed}) >= 2:
            return parsed

    return []


def _extract_competing_causes(
    text: str,
    *,
    kg_brain: ConnectedMontyBrain | None,
    working_memory: DiscourseWorkingMemory | None,
) -> dict[str, Any] | None:
    t = text.strip()

    causes: list[tuple[str, int]] = []
    target_raw: str | None = None

    # 1) "Compare X and/vs Y [on/for Z]"
    m_cmp = re.match(
        r"^(?:please\s+|can\s+you\s+|could\s+you\s+)?compare\s+(.+?)\s+(?:and|vs\.?|versus|with|against)\s+(.+?)"
        r"(?:\s+(?:on|for|affecting|regarding|with\s+respect\s+to)\s+(.+?))?[?.!]*$",
        t,
        flags=re.IGNORECASE,
    )
    if m_cmp:
        raw_a = m_cmp.group(1).strip()
        raw_b = m_cmp.group(2).strip()
        target_raw = _clean_slot(m_cmp.group(3)) if m_cmp.group(3) else None

        for raw_c in (raw_a, raw_b):
            d = 1
            m_lead = re.match(
                r"^(increasing|raising|heating|boosting|decreasing|lowering|reducing|cooling)\s+(.+)$",
                raw_c,
                flags=re.IGNORECASE,
            )
            if m_lead:
                d = direction_from_phrase(m_lead.group(1)) or 1
                c_name = _clean_slot(m_lead.group(2))
            else:
                c_name = _clean_slot(raw_c)
            if c_name and c_name.lower() not in _STOP_ONLY:
                causes.append((c_name, d))

    # 2) "If/When <2+ causes>, what happens [to Z]?"
    if len(causes) < 2:
        m_if_then = re.match(
            r"^(?:if|when|suppose(?:\s+that)?)\s+(.+?)(?:,\s*|\s+)what\s+(?:happens|will\s+happen|is\s+the\s+(?:net\s+)?effect)"
            r"(?:\s+(?:to|on)\s+(.+?))?[?.!]*$",
            t,
            flags=re.IGNORECASE,
        )
        if m_if_then:
            parsed = _parse_cause_interventions(m_if_then.group(1))
            if len(parsed) >= 2:
                causes = parsed
                target_raw = _clean_slot(m_if_then.group(2)) if m_if_then.group(2) else None

    # 3) "What happens [to Z] if/when <2+ causes>?"
    if len(causes) < 2:
        m_what_if = re.match(
            r"^what\s+(?:happens|will\s+happen|is\s+the\s+(?:net\s+)?effect)"
            r"(?:\s+(?:to|on)\s+(.+?))?\s+(?:if|when)\s+(.+?)[?.!]*$",
            t,
            flags=re.IGNORECASE,
        )
        if m_what_if:
            parsed = _parse_cause_interventions(m_what_if.group(2))
            if len(parsed) >= 2:
                causes = parsed
                target_raw = _clean_slot(m_what_if.group(1)) if m_what_if.group(1) else None

    # 4) Standalone multi-cause "What if <2+ causes>?" (e.g. "What if solar_heater and cryo_chiller both go down?")
    if len(causes) < 2:
        m_short_if = re.match(r"^(?:and\s+)?what\s+if\s+(.+?)[?.!]*$", t, flags=re.IGNORECASE)
        if m_short_if:
            parsed = _parse_cause_interventions(m_short_if.group(1))
            if len(parsed) >= 2:
                causes = parsed

    if len(causes) < 2:
        return None

    target_inferred = False
    if not target_raw:
        if kg_brain is not None:
            inferred = infer_common_downstream_target(
                [c for c, _ in causes],
                kg_brain,
                working_memory=working_memory,
            )
            if inferred is not None:
                target_raw = inferred
                target_inferred = True
        if not target_raw and working_memory is not None:
            snap = working_memory.snapshot()
            if snap.get("competing_target"):
                target_raw = str(snap["competing_target"])
                target_inferred = True

    return {
        "intent": "competing_causes",
        "causes": causes,
        "target": target_raw,
        "target_inferred": target_inferred,
    }


def _extract_root_cause_diagnosis(
    text: str,
    *,
    working_memory: DiscourseWorkingMemory | None,
) -> dict[str, Any] | None:
    t = text.strip()
    low = t.lower()

    wants_fix = bool(
        re.search(
            r"\b(?:how\s+(?:do|can|should|to)\s+(?:i|we)?\s*(?:fix|remediat\w*|solve|repair|restore|recover|correct|bring|reduce|lower|increase|raise|stop|cut)|fix\s+it|remediat\w*)\b",
            low,
        )
    )

    # 1) "Why did/does/is/has/was <target> <dir> [and how do I fix ...]?"
    m_why = re.match(
        rf"^why\s+(?:did|does|do|is|are|was|were|has|have)\s+(.+?)\s+(?:suddenly\s+|keep\s+|so\s+|too\s+)?({_ALL_DIR_ALT})"
        r"(?:\s*(?:,|and|;)\s*(?:how\s+(?:do|can|should)\s+(?:i|we)\s+.+?))?[?.!]*$",
        t,
        flags=re.IGNORECASE,
    )
    if m_why:
        tgt = _clean_slot(m_why.group(1))
        obs_dir = direction_from_phrase(m_why.group(2))
        if tgt and obs_dir is not None and tgt.lower() not in _STOP_ONLY:
            return {
                "intent": "root_cause_diagnosis",
                "target": tgt,
                "observed_direction": obs_dir,
                "wants_fix": wants_fix,
            }

    # 2) "What caused/causes/is causing/made <target> [to] <dir> [and how do I fix ...]?"
    m_what_caused = re.match(
        rf"^what\s+(?:caused|causes|is\s+causing|was\s+causing|made|makes)\s+(.+?)\s+(?:to\s+)?({_ALL_DIR_ALT})"
        r"(?:\s*(?:,|and|;)\s*(?:how\s+.+?))?[?.!]*$",
        t,
        flags=re.IGNORECASE,
    )
    if m_what_caused:
        tgt = _clean_slot(m_what_caused.group(1))
        obs_dir = direction_from_phrase(m_what_caused.group(2))
        if tgt and obs_dir is not None and tgt.lower() not in _STOP_ONLY:
            return {
                "intent": "root_cause_diagnosis",
                "target": tgt,
                "observed_direction": obs_dir,
                "wants_fix": wants_fix,
            }

    # 3) "<target> <dir> [,;] [and] how do/can I fix ... | why?"
    m_stmt_fix = re.match(
        rf"^(.+?)\s+(?:just\s+|suddenly\s+)?({_ALL_DIR_ALT})\s*(?:[,;.]\s*|\s+and\s+)"
        r"(?:how\s+(?:can|do|should)\s+(?:i|we)\s+(?:fix|remediat\w*|solve|repair|restore|correct|address|bring\s+.+?)|why\??).*$",
        t,
        flags=re.IGNORECASE,
    )
    if m_stmt_fix:
        tgt = _clean_slot(m_stmt_fix.group(1))
        obs_dir = direction_from_phrase(m_stmt_fix.group(2))
        if tgt and obs_dir is not None and tgt.lower() not in _STOP_ONLY:
            return {
                "intent": "root_cause_diagnosis",
                "target": tgt,
                "observed_direction": obs_dir,
                "wants_fix": True,
            }

    # 4) "Diagnose [why] <target> [<dir>]" / "Root cause of <target> [<dir>]"
    m_diag = re.match(
        r"^(?:please\s+)?(?:diagnose(?:\s+why)?|find\s+the\s+root\s+cause\s+of|root\s+cause\s+of)\s+(.+?)[?.!]*$",
        t,
        flags=re.IGNORECASE,
    )
    if m_diag:
        body = m_diag.group(1).strip()
        m_bd = re.match(rf"^(.+?)\s+({_ALL_DIR_ALT})$", body, flags=re.IGNORECASE)
        if m_bd:
            tgt = _clean_slot(m_bd.group(1))
            obs_dir = direction_from_phrase(m_bd.group(2)) or -1
        else:
            obs_dir = direction_from_phrase(body) or -1
            tgt = _clean_slot(re.sub(rf"\b({_ALL_DIR_ALT})\b", "", body, flags=re.IGNORECASE))
        if tgt and tgt.lower() not in _STOP_ONLY:
            return {
                "intent": "root_cause_diagnosis",
                "target": tgt,
                "observed_direction": obs_dir,
                "wants_fix": True,
            }

    # 5) "[And] How do/can I fix/remediate/restore <target> [<dir>]?"
    m_how_fix = re.match(
        r"^(?:and\s+)?how\s+(?:do|can|should)\s+(?:i|we)\s+(?:fix|remediat\w*|solve|repair|restore|correct|address)\s+(.+?)[?.!]*$",
        t,
        flags=re.IGNORECASE,
    )
    if m_how_fix:
        body = m_how_fix.group(1).strip()
        obs_dir: int | None = None
        # Check for trailing or leading direction ("auger speed dropping", "high ash fallout", "low auger speed")
        m_tail = re.match(rf"^(.+?)\s+(?:being\s+)?({_ALL_DIR_ALT})$", body, flags=re.IGNORECASE)
        m_head = re.match(r"^(high|excessive|spiking|rising|low|dropping|falling)\s+(.+)$", body, flags=re.IGNORECASE)
        if m_tail:
            tgt = _clean_slot(m_tail.group(1))
            obs_dir = direction_from_phrase(m_tail.group(2))
        elif m_head:
            obs_dir = direction_from_phrase(m_head.group(1))
            tgt = _clean_slot(m_head.group(2))
        else:
            tgt = _clean_slot(body)
        if obs_dir is None and working_memory is not None and tgt:
            ent = working_memory.get_entity(tgt)
            if ent is not None and ent.polarity in (-1, 1):
                obs_dir = ent.polarity
        if obs_dir is None:
            obs_dir = -1
        if tgt and tgt.lower() not in _STOP_ONLY:
            return {
                "intent": "root_cause_diagnosis",
                "target": tgt,
                "observed_direction": obs_dir,
                "wants_fix": True,
            }

    # 6) "How do/can I <reduce/lower/cut/stop | increase/raise/boost/bring up> <target>?"
    m_how_dir = re.match(
        r"^(?:and\s+)?how\s+(?:do|can|should)\s+(?:i|we)\s+"
        r"(reduce|lower|cut|stop|decrease|bring\s+down|suppress|increase|raise|boost|bring\s+up|speed\s+up)\s+(.+?)[?.!]*$",
        t,
        flags=re.IGNORECASE,
    )
    if m_how_dir:
        action_word = m_how_dir.group(1).lower()
        tgt = _clean_slot(m_how_dir.group(2))
        # Wanting to reduce X => observed symptom is X too high (+1);
        # wanting to increase X => observed symptom is X too low (-1).
        want_down = any(w in action_word for w in ("reduce", "lower", "cut", "stop", "decrease", "down", "suppress"))
        obs_dir = 1 if want_down else -1
        if tgt and tgt.lower() not in _STOP_ONLY:
            return {
                "intent": "root_cause_diagnosis",
                "target": tgt,
                "observed_direction": obs_dir,
                "wants_fix": True,
            }

    return None


def _extract_claim_verification(
    text: str,
    *,
    kg_brain: ConnectedMontyBrain | None,
    known_laws: set[str] | None,
) -> dict[str, Any] | None:
    t = text.strip()
    if _is_physics_tactile_check(t, kg_brain=kg_brain, known_laws=known_laws):
        return None

    claim_body: str | None = None
    is_aux_question = False

    # Wrapper 1: "True or false: <claim>" / "Verify: <claim>" / "Check whether <claim>"
    m_wrap1 = re.match(
        r"^(?:true\s+or\s+false\s*[:,-]?\s*|"
        r"(?:please\s+)?(?:verify|check|confirm)(?:\s+that|\s+whether|\s+if)?\s*[:,-]?\s*|"
        r"(?:is\s+it|isn'?t\s+it)\s+(?:really\s+|actually\s+)?true\s+that\s+)(.+?)[?.!]*$",
        t,
        flags=re.IGNORECASE,
    )
    if m_wrap1:
        claim_body = m_wrap1.group(1).strip()

    # Wrapper 2: "Does/Doesn't/Do/Will/Would/Can <source> [really] <causal_verb> <target>?"
    if claim_body is None:
        m_wrap2 = re.match(
            r"^(?:wait\s*,?\s*)?(?:does|doesn'?t|do|don'?t|will|won'?t|would|wouldn'?t|can)\s+(.+?)[?.!]*$",
            t,
            flags=re.IGNORECASE,
        )
        if m_wrap2:
            claim_body = m_wrap2.group(1).strip()
            is_aux_question = True

    if not claim_body:
        return None

    # Find causal verb splitting source and target.
    m_rel = re.search(
        rf"^(.+?)\s+(?:(?:does\s+not|doesn'?t|do\s+not|don'?t|not)\s+)?(?:really\s+|actually\s+|always\s+|directly\s+)?\b({_CAUSAL_VERB_ALT})\b\s+(.+)$",
        claim_body,
        flags=re.IGNORECASE,
    )
    if not m_rel:
        return None

    raw_src = m_rel.group(1).strip()
    matched_verb = m_rel.group(2).strip().lower()
    raw_tgt = m_rel.group(3).strip()

    # Clean trailing adverbs/fillers from source ("brine jacket really" -> "brine jacket")
    raw_src = re.sub(
        r"\s+(?:really|actually|always|directly|also|even|actually)$",
        "",
        raw_src,
        flags=re.IGNORECASE,
    ).strip()

    if not raw_src or not raw_tgt:
        return None
    if _clean_slot(raw_src).lower() in _STOP_ONLY or _clean_slot(raw_tgt).lower() in _STOP_ONLY:
        return None
    if len(raw_src) > 80 or len(raw_tgt) > 80:
        return None

    # Determine base polarity from verb lexicon.
    if matched_verb in _NEG_VERB_SET:
        pol = -1
    elif matched_verb in _POS_VERB_SET:
        pol = 1
    else:
        return None

    # "Does X cause Y to drop?" claims X decreases Y: read the sign from the complement.
    if matched_verb in _CAUSATIVE_VERBS:
        m_complement = _CAUSATIVE_COMPLEMENT_RE.search(raw_tgt)
        if m_complement:
            pol = direction_from_phrase(m_complement.group(1)) or pol
            raw_tgt = raw_tgt[: m_complement.start()].strip()

    # Handle explicit inner negation ("Is it true that X does not increase Y?").
    between_src_verb = claim_body[len(m_rel.group(1)) : m_rel.start(2)]
    if not is_aux_question and re.search(r"\b(?:does\s+not|doesn'?t|do\s+not|don'?t|not)\b", between_src_verb, flags=re.IGNORECASE):
        pol = -pol

    # Handle source-side decreasing modifier ("Does slower plume sieve spin increase ash fallout?").
    if _NEG_SOURCE_MODIFIER_RE.search(raw_src):
        pol = -pol

    return {
        "intent": "claim_verification",
        "source": raw_src,
        "claimed_polarity": pol,
        "target": raw_tgt,
        "verb": matched_verb,
    }


# =============================================================================
# Public Router & Execution Helper
# =============================================================================


def route_cognitive_intent(
    user_text: str,
    *,
    kg_brain: ConnectedMontyBrain | None = None,
    working_memory: DiscourseWorkingMemory | None = None,
    known_laws: set[str] | None = None,
) -> dict[str, Any] | None:
    """Deterministically route natural chat text to one of the 4 causal KG skills, or None.

    Precedence:
      0. Early exit (returns ``None``) for protected existing routes:
         sleep, SymPy equation solving, and 1-shot teaching/remembering.
      1. ``structural_analogy`` (unambiguous A:B::C:? / is-to-as syntax)
      2. ``competing_causes`` (requires >= 2 distinct causes; never steals 1-cause multihop)
      3. ``root_cause_diagnosis`` (backward why/caused/fix/remediate queries)
      4. ``claim_verification`` (truth-check causal claims; yields to physics tactile checks)
    """
    clean = user_text.strip()
    if _is_existing_protected_route(clean):
        return None

    analogy = _extract_structural_analogy(clean)
    if analogy is not None:
        return analogy

    competing = _extract_competing_causes(
        clean, kg_brain=kg_brain, working_memory=working_memory
    )
    if competing is not None:
        return competing

    diag = _extract_root_cause_diagnosis(clean, working_memory=working_memory)
    if diag is not None:
        return diag

    claim = _extract_claim_verification(
        clean, kg_brain=kg_brain, known_laws=known_laws
    )
    if claim is not None:
        return claim

    return None


def route_mentions_known_concept(route: dict[str, Any], kg_brain: ConnectedMontyBrain) -> bool:
    """Return True when at least one entity slot of ``route`` grounds to a KG node.

    Callers use this to leave questions that are entirely outside the causal graph
    ("Why did the stock market drop?") to their other organs.
    """
    slots = [str(route[k]) for k in ("target", "source", "a", "b", "c") if route.get(k)]
    slots.extend(str(cause) for cause, _ in route.get("causes") or [])
    return any(ground_phrase_to_kg(slot, kg_brain)[0] is not None for slot in slots)


def _not_in_memory_result(
    intent: str,
    missing: list[str],
    detail: str,
) -> tuple[str, str, dict[str, Any]]:
    missing_str = ", ".join(f"'{m}'" for m in missing)
    reply = (
        f"I don't have {missing_str} in my causal knowledge graph memory yet — "
        f"{detail} Teach me first with 'Remember that ...' and I'll reason over it!"
    )
    trace = {
        "intent": intent,
        "status": "not_in_memory",
        "ungrounded": missing,
        "llm_chat_calls": 0,
    }
    return reply, "honest_unknown", trace


def execute_cognitive_route(
    route: dict[str, Any],
    kg_brain: ConnectedMontyBrain,
    working_memory: DiscourseWorkingMemory | None = None,
    *,
    max_hops: int = 5,
) -> tuple[str, str, dict[str, Any]]:
    """Execute a routed causal skill against ``ConnectedMontyBrain`` with 0 LLM calls.

    Updates ``working_memory`` (if provided) and returns ``(reply_text, organ_name, brain_trace)``.
    Returns an honest ``("... not in memory ...", "honest_unknown", trace)`` result whenever
    required entities cannot be grounded in the KG rather than guessing.
    """
    intent = str(route.get("intent") or "")

    # -------------------------------------------------------------------------
    # 1. Backward Root-Cause Diagnosis
    # -------------------------------------------------------------------------
    if intent == "root_cause_diagnosis":
        raw_target = str(route.get("target") or "").strip()
        obs_dir = -1 if int(route.get("observed_direction", -1)) < 0 else 1
        tgt_id, tgt_conf, tgt_method = ground_phrase_to_kg(raw_target, kg_brain)
        if tgt_id is None:
            return _not_in_memory_result(
                intent,
                [raw_target or "that target"],
                "so I cannot diagnose its upstream root causes without guessing.",
            )

        diag = kg_brain.diagnose_root_causes(
            tgt_id, observed_direction=obs_dir, max_hops=max_hops
        )
        roots = diag.get("root_levers") or []
        causes = diag.get("causes") or []
        obs_label = "decreased (-1)" if obs_dir < 0 else "increased (+1)"

        if not causes:
            reply = (
                f"Root-cause check (0 LLM): '{tgt_id}' is in my causal graph, "
                "but it has no upstream causes recorded — it is itself a root lever."
            )
        elif len(roots) == 1:
            r = roots[0]
            path_str = " -> ".join(r["path"])
            reply = (
                f"Root-cause diagnosis (0 LLM): '{tgt_id}' {obs_label} traces back "
                f"{r['hops']} hop(s) to root lever '{r['cause_concept']}' "
                f"(likely fault: {r['cause_concept']} {r['fault_direction']}). "
                f"Fix: {r['remediation_direction'].upper()} '{r['cause_concept']}' "
                f"({r['remediation_polarity']:+d}). Path: {path_str}."
            )
        else:
            shown = roots if roots else causes[:2]
            lever_lines = "; ".join(
                f"'{r['cause_concept']}' (fault: {r['fault_direction']}, "
                f"fix: {r['remediation_direction'].upper()} {r['remediation_polarity']:+d}, "
                f"path: {' -> '.join(r['path'])})"
                for r in shown[:4]
            )
            reply = (
                f"Root-cause diagnosis (0 LLM): '{tgt_id}' {obs_label} has "
                f"{len(shown)} upstream root lever(s): {lever_lines}."
            )

        trace: dict[str, Any] = {
            **diag,
            "intent": intent,
            "grounding": {"target": tgt_id, "confidence": tgt_conf, "method": tgt_method},
            "wants_fix": bool(route.get("wants_fix", False)),
            "llm_chat_calls": 0,
        }
        if working_memory is not None:
            working_memory.update_from_answer(
                skill="root_cause_diagnosis",
                result_data=trace,
                kg_brain=kg_brain,
            )
        return reply, "root_cause_diagnosis", trace

    # -------------------------------------------------------------------------
    # 2. Competing-Cause Detection
    # -------------------------------------------------------------------------
    if intent == "competing_causes":
        raw_causes = list(route.get("causes") or [])
        raw_target = route.get("target")

        grounded_interventions: list[tuple[str, int]] = []
        missing: list[str] = []
        grounding_log: list[dict[str, Any]] = []
        for c_phrase, push_dir in raw_causes:
            cid, conf, method = ground_phrase_to_kg(str(c_phrase), kg_brain)
            if cid is None:
                missing.append(str(c_phrase))
            else:
                grounded_interventions.append((cid, -1 if int(push_dir) < 0 else 1))
                grounding_log.append(
                    {"input": c_phrase, "concept": cid, "push": push_dir, "method": method, "confidence": conf}
                )

        if missing:
            return _not_in_memory_result(
                intent,
                missing,
                "so I cannot compare their causal effects without guessing.",
            )

        target_id: str | None = None
        target_inferred = bool(route.get("target_inferred", False))
        if raw_target:
            target_id, _, _ = ground_phrase_to_kg(str(raw_target), kg_brain)
            if target_id is None:
                return _not_in_memory_result(
                    intent,
                    [str(raw_target)],
                    "so I cannot evaluate competing effects on that target.",
                )
        else:
            target_id = infer_common_downstream_target(
                [cid for cid, _ in grounded_interventions],
                kg_brain,
                working_memory=working_memory,
                max_hops=max_hops,
            )
            target_inferred = target_id is not None

        if target_id is None:
            cause_names = ", ".join(f"'{c}'" for c, _ in grounded_interventions)
            reply = (
                f"Competing-cause check (0 LLM): I know {cause_names}, "
                "but they share no common downstream target in my causal graph memory yet."
            )
            trace = {
                "intent": intent,
                "verdict": "UNKNOWN",
                "target_concept": None,
                "interventions": grounded_interventions,
                "contributions": [],
                "llm_chat_calls": 0,
            }
            return reply, "competing_causes", trace

        comp = kg_brain.evaluate_competing_causes(
            grounded_interventions, target_id, max_hops=max_hops
        )
        verdict = comp["verdict"]
        contribs = comp.get("contributions") or []
        contrib_str = "; ".join(
            f"'{c['cause']}' ({c['push']}) -> {c['effect_on_target']} '{target_id}' "
            f"({c['effect_polarity']:+d}, {c['hops']} hop)"
            for c in contribs
        )
        tgt_note = f"'{target_id}'" + (" (inferred common downstream target)" if target_inferred else "")

        if verdict == "AMBIGUOUS_COMPETING_CAUSES":
            reply = (
                f"Competing-cause verdict: AMBIGUOUS_COMPETING_CAUSES on {tgt_note} (0 LLM). "
                f"Opposing drivers conflict, so I refuse to guess net direction without magnitudes: {contrib_str}."
            )
        elif verdict in {"INCREASES", "DECREASES"}:
            reply = (
                f"Competing-cause verdict: '{target_id}' {verdict} (0 LLM; aligned drivers on {tgt_note}): "
                f"{contrib_str}."
            )
        else:
            reply = (
                f"Competing-cause verdict: UNKNOWN on {tgt_note} (0 LLM) — "
                "no verified causal paths connect those causes to the target."
            )

        trace = {
            **comp,
            "intent": intent,
            "target_inferred": target_inferred,
            "grounding": grounding_log,
            "llm_chat_calls": 0,
        }
        if working_memory is not None:
            working_memory.update_from_answer(
                skill="competing_causes",
                result_data=trace,
                kg_brain=kg_brain,
            )
        return reply, "competing_causes", trace

    # -------------------------------------------------------------------------
    # 3. Cross-Domain Structural Analogy
    # -------------------------------------------------------------------------
    if intent == "structural_analogy":
        raw_a = str(route.get("a") or "").strip()
        raw_b = str(route.get("b") or "").strip()
        raw_c = str(route.get("c") or "").strip()

        a_id, _, a_m = ground_phrase_to_kg(raw_a, kg_brain)
        b_id, _, b_m = ground_phrase_to_kg(raw_b, kg_brain)
        c_id, _, c_m = ground_phrase_to_kg(raw_c, kg_brain)

        missing = [
            raw
            for raw, cid in ((raw_a, a_id), (raw_b, b_id), (raw_c, c_id))
            if cid is None
        ]
        if missing:
            return _not_in_memory_result(
                intent,
                missing,
                "so I cannot align their causal graph topology without guessing.",
            )

        assert a_id is not None and b_id is not None and c_id is not None
        res = kg_brain.solve_structural_analogy(
            a_id, b_id, c_id, max_hops=min(max_hops, 4)
        )
        if res.get("found") and res.get("answer"):
            ans = str(res["answer"])
            sim = float(res.get("structural_similarity", 0.0))
            reply = (
                f"Structural analogy (0 LLM, topology similarity={sim:.2f}): "
                f"'{a_id}' : '{b_id}' :: '{c_id}' : '{ans}' "
                "(aligned purely from signed causal graph topology)."
            )
        else:
            reply = (
                f"Structural analogy (0 LLM): I found '{a_id}', '{b_id}', and '{c_id}' in memory, "
                "but could not align a matching structural role between those causal subgraphs."
            )

        trace = {
            **res,
            "intent": intent,
            "a": a_id,
            "b": b_id,
            "c": c_id,
            "grounding": {"a": (a_id, a_m), "b": (b_id, b_m), "c": (c_id, c_m)},
            "llm_chat_calls": 0,
        }
        if working_memory is not None:
            working_memory.update_from_answer(
                skill="structural_analogy",
                result_data=trace,
                kg_brain=kg_brain,
            )
        return reply, "structural_analogy", trace

    # -------------------------------------------------------------------------
    # 4. Causal Claim Verification (Sign-Flip & Role-Reversal Lie Detection)
    # -------------------------------------------------------------------------
    if intent == "claim_verification":
        raw_src = str(route.get("source") or "").strip()
        raw_tgt = str(route.get("target") or "").strip()
        claimed_pol = -1 if int(route.get("claimed_polarity", 1)) < 0 else 1

        src_id, src_conf, src_m = ground_phrase_to_kg(raw_src, kg_brain)
        tgt_id, tgt_conf, tgt_m = ground_phrase_to_kg(raw_tgt, kg_brain)
        missing = [
            raw for raw, cid in ((raw_src, src_id), (raw_tgt, tgt_id)) if cid is None
        ]
        if missing:
            return _not_in_memory_result(
                intent,
                missing,
                "so I cannot verify that causal claim against my memory.",
            )

        assert src_id is not None and tgt_id is not None
        res = kg_brain.verify_causal_claim(
            src_id, claimed_pol, tgt_id, max_hops=min(max_hops, 4)
        )
        verdict = str(res["verdict"])
        chain = res.get("edge_chain") or []
        chain_str = " -> ".join(
            f"{e['source']} ({e['relation']}, {e['polarity']:+d}) {e['target']}"
            for e in chain
        )
        claimed_word = "increases (+1)" if claimed_pol > 0 else "decreases (-1)"

        if verdict == "SUPPORTED":
            reply = (
                f"Claim verification: SUPPORTED (0 LLM, {res['hops']} hop(s)). "
                f"Verified: '{src_id}' {claimed_word} '{tgt_id}'. Path: {chain_str}."
            )
        elif verdict == "CONTRADICTED_SIGN_FLIP":
            exp_pol = int(res["expected_polarity"])
            exp_word = "increases (+1)" if exp_pol > 0 else "decreases (-1)"
            reply = (
                f"Claim verification: CONTRADICTED_SIGN_FLIP (0 LLM, {res['hops']} hop(s)). "
                f"The claim says '{src_id}' {claimed_word} '{tgt_id}', but verified memory shows "
                f"'{src_id}' actually {exp_word} '{tgt_id}'. Path: {chain_str}."
            )
        elif verdict == "CONTRADICTED_ROLE_REVERSAL":
            reply = (
                f"Claim verification: CONTRADICTED_ROLE_REVERSAL (0 LLM, {res['hops']} hop(s)). "
                f"Cause and effect are reversed: actual causal direction is {res.get('actual_direction')} "
                f"(not {src_id} -> {tgt_id}). Path: {chain_str}."
            )
        else:
            reply = (
                f"Claim verification: UNKNOWN (0 LLM). Both '{src_id}' and '{tgt_id}' are in memory, "
                "but no verified directed causal path connects them."
            )

        trace = {
            **res,
            "intent": intent,
            "source": src_id,
            "target": tgt_id,
            "claimed_polarity": claimed_pol,
            "grounding": {
                "source": {"id": src_id, "confidence": src_conf, "method": src_m},
                "target": {"id": tgt_id, "confidence": tgt_conf, "method": tgt_m},
            },
            "llm_chat_calls": 0,
        }
        if working_memory is not None:
            working_memory.update_from_answer(
                skill="claim_verification",
                result_data=trace,
                kg_brain=kg_brain,
            )
        return reply, "claim_verification", trace

    raise ValueError(f"Unsupported cognitive route intent: {intent!r}")

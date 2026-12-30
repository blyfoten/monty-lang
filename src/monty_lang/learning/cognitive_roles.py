"""Universal 6-Coordinate Cognitive Reference Frame for Monty-Lang.

Replaces the narrow 4-role physical-mechanism slots (define/parts/cause/effect)
with 6 domain-agnostic cognitive coordinates that apply cleanly across physical
mechanisms, history, narratives, social/ethical concepts, economics, software,
and mathematics:

  1. ``identity``    — What or who is it at its core? (generalizes ``define``)
  2. ``structure``   — Key components, actors, terms, or internal elements (generalizes ``parts``)
  3. ``antecedent``  — What drives, motivates, precedes, or triggers it? (generalizes ``cause``)
  4. ``consequence`` — What outcome, change, or implication does it produce? (generalizes ``effect``)
  5. ``context``     — Setting, era, operating regime, or axiomatic scope where it holds
  6. ``contrast``    — Boundary cases, opposites, and closest lookalikes it is NOT

Includes seamless bidirectional aliasing so legacy ``.pkl`` brains built with
``define/parts/cause/effect`` continue working without needing a rebuild.
"""

from __future__ import annotations

from typing import Final

UNIVERSAL_ROLES: Final[tuple[str, ...]] = (
    "identity",
    "structure",
    "antecedent",
    "consequence",
    "context",
    "contrast",
)

# Directional perturbation coordinate roles (shared across cortical brain, chat & tactile verifiers)
PERTURBATION_UP_ROLE: Final[str] = "perturbation:scale_up"
PERTURBATION_DOWN_ROLE: Final[str] = "perturbation:scale_down"

LEGACY_ROLE_TO_UNIVERSAL: Final[dict[str, str]] = {
    "define": "identity",
    "parts": "structure",
    "cause": "antecedent",
    "effect": "consequence",
    "identity": "identity",
    "structure": "structure",
    "antecedent": "antecedent",
    "consequence": "consequence",
    "context": "context",
    "contrast": "contrast",
}

UNIVERSAL_TO_LEGACY: Final[dict[str, str]] = {
    "identity": "define",
    "structure": "parts",
    "antecedent": "cause",
    "consequence": "effect",
}

UNIVERSAL_SOCRATIC_QUESTIONS: Final[dict[str, str]] = {
    "identity": "How would you define what or who it is at its core?",
    "structure": "What are its key components, actors, or internal structure?",
    "antecedent": "What triggers, motivates, precedes, or drives it?",
    "consequence": "What measurable outcome, change, or implication does it produce?",
    "context": "In what setting, era, regime, or boundary scope does it hold true?",
    "contrast": "How does it strictly differ from its closest lookalike or opposite?",
    # Legacy aliases for backwards compatibility
    "define": "How would you define what or who it is at its core?",
    "parts": "What are its key components, actors, or internal structure?",
    "cause": "What triggers, motivates, precedes, or drives it?",
    "effect": "What measurable outcome, change, or implication does it produce?",
}


def normalize_role(role: str) -> str:
    """Map a legacy or universal role name to its canonical universal coordinate."""
    clean = role.strip().lower()
    return LEGACY_ROLE_TO_UNIVERSAL.get(clean, clean)


def resolve_role_for_ltm(role: str, available_roles: set[str]) -> str:
    """Resolve a role name against an agent's actual stored role keys (backwards compatible)."""
    clean = role.strip().lower()
    if clean in available_roles:
        return clean
    uni = LEGACY_ROLE_TO_UNIVERSAL.get(clean)
    if uni and uni in available_roles:
        return uni
    leg = UNIVERSAL_TO_LEGACY.get(uni or clean)
    if leg and leg in available_roles:
        return leg
    if (
        leg
        and (available_roles & set(LEGACY_ROLE_TO_UNIVERSAL))
        and not (available_roles & set(UNIVERSAL_TO_LEGACY))
    ):
        return leg
    return clean


def lead_fact_from_card(facts: dict[str, str] | None) -> str:
    """Pick the primary summary fact from a concept card (supports universal & legacy keys)."""
    if not facts:
        return "(stored in LTM)"
    for key in ("identity", "define", "structure", "parts", "antecedent", "cause"):
        val = facts.get(key)
        if val:
            return val
    return next(iter(facts.values()), "(stored in LTM)")

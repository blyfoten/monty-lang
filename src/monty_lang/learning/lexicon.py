"""Domain-Agnostic Closed-Class English Lexicon & Concept Admission Gate (0 LLM).

Single source of truth for English closed-class function words (pronouns, auxiliaries,
determiners, interrogatives, prepositions, conjunctions), UD-grounded concept admission,
non-causal navigation relation filtering, and structured counterfactual verdict parsing.

Design Principle
----------------
No domain-specific noun or concept lists belong here. Only closed-class grammatical words
and morphosyntactic admission rules (UD UPOS tags when ``CorticalGrammarModel`` is loaded)
are used so the brain stays 100% general across any domain.
"""

from __future__ import annotations

import re
from typing import Any, Literal

from monty_lang.naming import slugify

# Closed-class pronouns (never standalone concepts in LTM or curiosity frontiers)
REFLEXIVE_PRONOUNS: frozenset[str] = frozenset(
    {
        "myself", "yourself", "himself", "herself", "itself",
        "ourselves", "yourselves", "themselves", "oneself",
    }
)

PERSONAL_AND_DEMONSTRATIVE_PRONOUNS: frozenset[str] = frozenset(
    {
        "i", "me", "my", "mine", "you", "your", "yours",
        "he", "him", "his", "she", "her", "hers", "it", "its",
        "we", "us", "our", "ours", "they", "them", "their", "theirs",
        "this", "that", "these", "those",
        "who", "whom", "whose", "which", "what", "where", "when", "why", "how",
        "someone", "somebody", "something", "anyone", "anybody", "anything",
        "everyone", "everybody", "everything", "no_one", "nobody", "nothing",
        "each", "either", "neither", "both", "all", "some", "any", "none", "other", "others",
    }
)

CLOSED_CLASS_AUX_AND_LIGHT_VERBS: frozenset[str] = frozenset(
    {
        "be", "am", "is", "are", "was", "were", "been", "being",
        "do", "does", "did", "done", "doing",
        "have", "has", "had", "having",
        "can", "could", "may", "might", "must", "shall", "should", "will", "would",
        "use", "uses", "used", "using",
        "make", "makes", "made", "making",
        "get", "gets", "got", "gotten",
        "give", "gives", "gave", "given",
        "take", "takes", "took", "taken",
        "become", "becomes", "became",
        "seem", "seems", "seemed",
        "occur", "occurs", "occurred",
        "happen", "happens", "happened",
        "involve", "involves", "involved",
        "include", "includes", "included",
        "contain", "contains", "contained",
        "describe", "describes", "described",
        "affect", "affects", "affected",
    }
)

CLOSED_CLASS_FUNCTION_WORDS: frozenset[str] = frozenset(
    {
        "the", "a", "an", "and", "or", "but", "nor", "for", "yet", "so",
        "if", "then", "else", "unless", "until", "because", "although", "though",
        "while", "whereas", "since", "as", "than", "whether",
        "in", "on", "at", "to", "from", "by", "with", "without", "of",
        "into", "onto", "over", "under", "between", "among", "through", "during",
        "before", "after", "about", "against", "within", "across", "around",
        "not", "no", "never", "yes", "also", "very", "more", "most", "less", "least",
        "here", "there", "now", "well", "just", "only", "even", "still", "such",
    }
)

# Generic discourse shell nouns that carry no standalone domain content when isolated
GENERIC_DISCOURSE_NOUNS: frozenset[str] = frozenset(
    {
        "process", "system", "way", "ways", "part", "parts", "set", "type", "types",
        "form", "forms", "example", "examples", "gap", "gaps", "level", "levels",
        "order", "time", "state", "states", "change", "changes", "problem", "problems",
        "task", "tasks", "rule", "rules", "context", "scope", "value", "values",
        "result", "results", "outcome", "outcomes", "entity", "concept", "thing",
        "things", "fact", "facts", "case", "cases", "factor", "factors", "feature",
        "features", "aspect", "aspects", "role", "roles", "ability", "capacity",
    }
)

ALL_REJECTED_CONCEPT_SLUGS: frozenset[str] = (
    REFLEXIVE_PRONOUNS
    | PERSONAL_AND_DEMONSTRATIVE_PRONOUNS
    | CLOSED_CLASS_AUX_AND_LIGHT_VERBS
    | CLOSED_CLASS_FUNCTION_WORDS
    | GENERIC_DISCOURSE_NOUNS
)

# Structural / graph-navigation relations that are NEVER directed scalar causal edges
NON_CAUSAL_GRAPH_RELATIONS: frozenset[str] = frozenset(
    {
        "wikilink",
        "category",
        "see_also",
        "redirect",
        "is_a",
        "related",
        "same_as",
        "alias",
        "part_of",
        "has_part",
        "instance_of",
    }
)

# Abstract / uncountable suffixes where English suppresses bare definite article "the"
ABSTRACT_NO_DET_SUFFIXES: tuple[str, ...] = (
    "ity", "tion", "sion", "ism", "ness", "ment", "ance", "ence", "ing",
    "ship", "hood", "logy", "graphy", "sis",
)

# UPOS tags that cannot serve as the lexical head of a concept node
_REJECTED_HEAD_UPOS: frozenset[str] = frozenset(
    {"PRON", "AUX", "VERB", "DET", "ADP", "CCONJ", "SCONJ", "PART", "PUNCT", "INTJ", "SYM"}
)


def is_reflexive_or_pronoun(span: str) -> bool:
    """Return True if ``span`` is purely a pronoun (e.g. ``itself``, ``they``, ``this``)."""
    slug = slugify(span)
    return bool(slug) and (slug in REFLEXIVE_PRONOUNS or slug in PERSONAL_AND_DEMONSTRATIVE_PRONOUNS)


def resolve_reflexive_span(span: str, fallback_subject: str) -> str:
    """Resolve reflexive pronouns (``itself``/``themselves``) to ``fallback_subject``."""
    slug = slugify(span)
    if slug in REFLEXIVE_PRONOUNS:
        return slugify(fallback_subject)
    return slug


def is_valid_concept_span(
    span: str,
    *,
    grammar: Any = None,
    max_words: int = 4,
    allow_generic_nouns: bool = False,
) -> bool:
    """Domain-agnostic admission gate for LTM concepts, curiosity frontiers, and edge endpoints.

    Rejects pronouns (``itself``, ``they``), bare verbs/auxiliaries (``uses``, ``is``),
    function words, overly long clauses, and (when Round-2 UD ``grammar`` is supplied)
    single-token spans whose UD tag is ``PRON``/``VERB``/``AUX``/``DET``/``ADP``.
    """
    raw = re.sub(r"\*+", "", span or "").strip().strip(".,;:!?\"'()")
    if not raw:
        return False
    slug = slugify(raw)
    if not slug or len(slug) < 3:
        return False
    if slug.isdigit():
        return False
    words = [w for w in slug.split("_") if w]
    if not words or len(words) > max_words:
        return False
    # Reject closed-class words and (unless explicitly allowed) generic discourse shells
    rejected = (
        (ALL_REJECTED_CONCEPT_SLUGS - GENERIC_DISCOURSE_NOUNS)
        if allow_generic_nouns
        else ALL_REJECTED_CONCEPT_SLUGS
    )
    if slug in rejected:
        return False
    # Reject spans made entirely of function/pronoun/aux words (e.g. "of the", "to it")
    if all(w in rejected for w in words):
        return False
    # Reject spans whose head (last word) is a pronoun or preposition/conjunction
    if words[-1] in (REFLEXIVE_PRONOUNS | PERSONAL_AND_DEMONSTRATIVE_PRONOUNS | CLOSED_CLASS_FUNCTION_WORDS):
        return False
    # Single-word UD UPOS gate when CorticalGrammarModel is available:
    # A standalone concept cannot be a bare PRON, AUX, VERB, DET, ADP, CCONJ, or SCONJ.
    if len(words) == 1 and grammar is not None and hasattr(grammar, "tag_sentence"):
        tagged = grammar.tag_sentence(words[0])
        if tagged:
            upos = str(getattr(tagged[0], "upos", "") or "").upper()
            if upos in _REJECTED_HEAD_UPOS:
                return False
    return True


VerdictKind = Literal["CONFIRMED", "CONTRADICTED", "CONDITIONAL", "UNKNOWN"]


def parse_counterfactual_verdict(answer_text: str) -> tuple[VerdictKind, str]:
    """Parse a full Tutor counterfactual reply into a structured verdict (never ``head[:30]``).

    Guarantees:
    - Scans the entire reply for explicit verdict markers (``CONFIRMED`` vs ``CONTRADICTED``).
    - Recognizes qualified / conditional replies (``IF ...`` / ``DEPENDS`` / ``ONLY WHEN`` / ``UNLESS``)
      when no unconditional verdict marker is present.
    - ``UNKNOWN`` never silently promotes to ``CONFIRMED``.
    """
    txt = (answer_text or "").strip()
    if not txt:
        return "UNKNOWN", "empty_reply"

    upper = txt.upper()
    has_confirmed = bool(re.search(r"\bCONFIRMED\b", upper))
    has_contradicted = bool(re.search(r"\b(?:CONTRADICTED|CONTRADICTS|REFUTED|FALSE|INCORRECT)\b", upper))
    has_not_confirmed = bool(re.search(r"\bNOT\s+CONFIRMED\b", upper))
    has_unknown = bool(
        re.search(r"\b(?:UNKNOWN|UNCERTAIN|CANNOT\s+DETERMINE|NO\s+DIRECT\s+(?:CAUSAL\s+)?(?:LINK|RELATIONSHIP|EFFECT))\b", upper)
    )
    has_conditional = bool(
        re.search(r"\b(?:DEPENDS\s+ON|ONLY\s+(?:IF|WHEN)|UNLESS|CONDITIONALLY)\b", upper)
    )

    if has_not_confirmed or (has_contradicted and not has_confirmed):
        return "CONTRADICTED", "explicit_contradicted_marker"
    if has_confirmed and not has_contradicted:
        return "CONFIRMED", "explicit_confirmed_marker"
    if has_confirmed and has_contradicted:
        # Whichever explicit standalone verdict marker appears later (often summary sentence) wins,
        # unless "NOT CONFIRMED" appeared.
        last_c = max(m.start() for m in re.finditer(r"\bCONFIRMED\b", upper))
        last_x = max(m.start() for m in re.finditer(r"\b(?:CONTRADICTED|REFUTED|FALSE)\b", upper))
        if last_c > last_x:
            return "CONFIRMED", "final_confirmed_marker"
        return "CONTRADICTED", "final_contradicted_marker"
    if has_unknown:
        return "UNKNOWN", "explicit_unknown_marker"
    if has_conditional:
        return "CONDITIONAL", "conditional_qualification"

    # Fallback on leading affirmative / negative only if unambiguous
    first_sent = re.split(r"[.!?\n]", upper, maxsplit=1)[0].strip()
    if re.match(r"^(?:YES|CORRECT|TRUE|INDEED)\b", first_sent):
        return "CONFIRMED", "leading_affirmative"
    if re.match(r"^(?:NO|NOT\s+NECESSARILY|NEITHER)\b", first_sent):
        return "CONTRADICTED", "leading_negative"

    return "UNKNOWN", "no_clear_verdict_marker"

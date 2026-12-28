"""Deterministic 0-LLM Discourse Working Memory (Short-Term Memory) for Monty.

Tracks a bounded, salience- and recency-ordered set of discourse entities
mentioned by the user and produced by Monty's reasoning organs across turns.
Provides deterministic cross-turn reference resolution (pronouns, demonstrative
noun phrases, competing/opposite entity references, polarity flips, causal
role reversals, and follow-up ellipsis) with a transparent per-resolution trace
for Glass-Box inspection — making ZERO LLM calls.
"""

from __future__ import annotations

import re
from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from monty_lang.envs.curriculum_500 import _slugify

if TYPE_CHECKING:
    from monty_lang.learning.knowledge_graph_lm import ConnectedMontyBrain

EntityRole = Literal[
    "subject",
    "object",
    "topic",
    "symptom",
    "cause",
    "target",
    "root_lever",
    "competing_cause",
    "analogy_source",
    "analogy_answer",
]

ResolutionKind = Literal[
    "pronoun",
    "plural_pronoun",
    "demonstrative",
    "competing_entity",
    "polarity_flip",
    "role_reversal",
    "ellipsis",
]

# Role salience boosts when recording entities.
_ROLE_SALIENCE_BONUS: dict[str, float] = {
    "analogy_answer": 0.45,
    "root_lever": 0.35,
    "symptom": 0.30,
    "competing_cause": 0.28,
    "target": 0.25,
    "cause": 0.22,
    "topic": 0.20,
    "subject": 0.15,
    "object": 0.10,
    "analogy_source": 0.08,
}

# Direction cues for observing stated polarity in user utterances.
_NEG_DIR_RE = re.compile(
    r"\b("
    r"drop(?:ped|s|ping)?|fell|fall(?:s|ing)?|decreas(?:e[ds]?|ing)|"
    r"lower(?:ed|s|ing)?|low|slow(?:ed|s|ing)?(?:\s+down)?|"
    r"declin(?:e[ds]?|ing)|dip(?:ped|s|ping)?|plung(?:e[ds]?|ing)|"
    r"shrink(?:s|ing)?|shrank|weaken(?:ed|s|ing)?|stall(?:ed|s|ing)?|"
    r"cool(?:ed|s|ing)?(?:\s+down)?|dim(?:med|s|ming)?|"
    r"go(?:es|ing)?\s+down|went\s+down|reduc(?:e[ds]?|ing)|cut(?:s|ting)?"
    r")\b",
    re.IGNORECASE,
)

_POS_DIR_RE = re.compile(
    r"\b("
    r"spik(?:e[ds]?|ing)|ros[e]|ris(?:e[sn]?|ing)|increas(?:e[ds]?|ing)|"
    r"rais(?:e[ds]?|ing)|high(?:er)?|surg(?:e[ds]?|ing)|jump(?:ed|s|ing)?|"
    r"climb(?:ed|s|ing)?|grow(?:s|n|ing)?|grew|soar(?:ed|s|ing)?|"
    r"heat(?:ed|s|ing)?(?:\s+up)?|warm(?:ed|s|ing)?(?:\s+up)?|"
    r"accelerat(?:e[ds]?|ing)|boost(?:ed|s|ing)?|overheat(?:ed|s|ing)?|"
    r"go(?:es|ing)?\s+up|went\s+up|speed(?:s|ing)?\s+up|sped\s+up|"
    r"expand(?:ed|s|ing)?|widen(?:ed|s|ing)?|open(?:ed|s|ing)?"
    r")\b",
    re.IGNORECASE,
)

# Demonstrative noun phrases -> preferred discourse entity roles.
_DEMONSTRATIVE_ROLE_MAP: list[tuple[re.Pattern[str], tuple[EntityRole, ...], str]] = [
    (
        re.compile(
            r"\b(?:that|this|the)\s+(?:symptom|problem|issue|fault|drop|spike|anomaly)\b(?!\s+(?:of|on|for)\b)",
            re.IGNORECASE,
        ),
        ("symptom", "target", "object", "topic"),
        "demonstrative symptom phrase",
    ),
    (
        re.compile(
            r"\b(?:that|this|the)\s+(?:effect|outcome|result|target|downstream\s+(?:node|effect))\b(?!\s+(?:of|on|for)\b)",
            re.IGNORECASE,
        ),
        ("target", "symptom", "analogy_answer", "object", "topic"),
        "demonstrative effect/target phrase",
    ),
    (
        re.compile(
            r"\b(?:that|this|the)\s+(?:root\s+cause|root\s+lever|lever|cause|driver|source|input)\b(?!\s+(?:of|on|for)\b)",
            re.IGNORECASE,
        ),
        ("root_lever", "cause", "competing_cause", "subject", "topic"),
        "demonstrative cause/lever phrase",
    ),
    (
        re.compile(
            r"\b(?:that|this)\s+(?:answer|concept|node|component|system|device|part|one)\b",
            re.IGNORECASE,
        ),
        ("analogy_answer", "root_lever", "topic", "target", "cause", "symptom"),
        "demonstrative concept phrase",
    ),
]

# Lexical antonym stems used as a secondary hint for entity opposites (e.g. cache_hit <-> cache_miss).
_LEXICAL_OPPOSITES: dict[str, str] = {
    "hit": "miss",
    "miss": "hit",
    "heater": "chiller",
    "chiller": "heater",
    "heat": "cool",
    "cool": "heat",
    "hot": "cold",
    "cold": "hot",
    "solar": "cryo",
    "cryo": "solar",
    "up": "down",
    "down": "up",
    "high": "low",
    "low": "high",
    "tightening": "easing",
    "easing": "tightening",
    "positive": "negative",
    "negative": "positive",
    "hand": "foot",
    "foot": "hand",
}

# Complementizer verbs after which "that" is NOT an anaphoric pronoun.
_COMPLEMENTIZER_BEFORE_THAT_RE = re.compile(
    r"\b(?:remember|learn|teach|note|verify|confirm|check|prove|show|know|think|say|said|"
    r"mean|means|believe|claim|claims|stated|true|false|possible|sure|clear|obvious|"
    r"suggest|suggests|indicate|indicates|heard|told|assuming|assume|suppose)\s+$",
    re.IGNORECASE,
)

# Expletive "it" contexts ("is it true", "is it possible", "does it mean", "it is true").
_EXPLETIVE_IT_BEFORE_RE = re.compile(
    r"\b(?:is|was|isn't|wasn't|would|could)\s+$",
    re.IGNORECASE,
)
_EXPLETIVE_IT_AFTER_RE = re.compile(
    r"^\s+(?:really\s+|actually\s+)?(?:true|false|possible|correct|right|wrong|clear|likely|certain)\b",
    re.IGNORECASE,
)

# Clauses that indicate fixing/remediating a symptom rather than targeting a lever.
_FIX_CONTEXT_RE = re.compile(
    r"\b(?:fix|remediat(?:e|ion)|solve|repair|correct|restore|recover|counteract|address|resolve|stop)\b",
    re.IGNORECASE,
)

# Backward "why" questions, which ask about an effect rather than about its lever.
_WHY_CONTEXT_RE = re.compile(
    r"\b(?:why|what\s+(?:causes?|caused|makes?|made|is\s+causing))\b", re.IGNORECASE
)

# Clause boundary pattern for separating multi-clause utterances.
_CLAUSE_BOUNDARY_RE = re.compile(
    r"(?:[;.!?]|,\s+|\b(?:and|then|so|but|while|whereas)\b)",
    re.IGNORECASE,
)

# Common English stop words that should never be treated as bare entity slugs.
_NON_ENTITY_WORDS: set[str] = {
    "what", "why", "how", "when", "where", "who", "which", "does", "do", "did",
    "is", "are", "was", "were", "can", "could", "would", "will", "should",
    "it", "its", "that", "this", "they", "them", "their", "there", "here",
    "true", "false", "yes", "no", "and", "or", "but", "if", "then", "not",
    "the", "a", "an", "to", "of", "in", "on", "at", "for", "with", "from", "by",
    "about", "tell", "compare", "cause", "effect", "fix", "stop", "happen", "both",
    "other", "one", "opposite", "reverse", "more", "less",
}

# Longest concept name (in words) searched for inside an utterance.
_MAX_MENTION_WORDS = 10

# Words that may follow a standalone pronoun ("that increases ...", "this and ...").
_PRONOUN_FOLLOWERS: frozenset[str] = frozenset(
    {
        "is", "was", "are", "were", "does", "do", "did", "can", "could", "will", "would",
        "should", "has", "have", "had", "increase", "increases", "decrease", "decreases",
        "drop", "drops", "dropped", "spike", "spikes", "spiked", "fall", "falls", "fell",
        "rise", "rises", "rose", "cause", "causes", "caused", "raise", "raises", "lower",
        "lowers", "reduce", "reduces", "heat", "heats", "cool", "cools", "slow", "slows",
        "cut", "cuts", "open", "opens", "close", "closes", "go", "goes", "mean", "means",
        "happen", "happens", "happened", "work", "works", "and", "or", "to", "on", "in",
        "for", "with", "instead", "again", "really", "actually",
    }
)

# "that <verb>" is anaphoric only after these words (or clause-initially); after a noun it
# is a relative pronoun ("a wheel that is round").
_WORDS_BEFORE_ANAPHORIC_THAT: frozenset[str] = frozenset(
    {
        "do", "does", "did", "is", "was", "will", "would", "can", "could", "should", "may",
        "might", "if", "when", "while", "because", "and", "but", "or", "so", "then",
        "cause", "causes", "caused", "causing", "make", "makes", "made",
    }
)


@dataclass
class DiscourseEntity:
    """One entity tracked in Monty's short-term discourse working memory."""

    entity_id: str
    surface_form: str
    turn_index: int
    role: EntityRole = "topic"
    polarity: int | None = None
    salience: float = 1.0
    source: Literal["user", "monty"] = "user"
    skill: str | None = None
    opposites: list[str] = field(default_factory=list)
    mention_count: int = 1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ReferenceResolution:
    """Transparent record of one deterministic cross-turn reference resolution."""

    reference: str
    resolved_to: str
    kind: ResolutionKind
    reason: str
    entity_id: str | None = None
    polarity: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ResolutionResult:
    """Output of resolving cross-turn references on one user utterance."""

    original_text: str
    resolved_text: str
    resolutions: list[ReferenceResolution] = field(default_factory=list)
    inherited_polarity: int | None = None
    inherited_target: str | None = None
    inherited_skill: str | None = None
    active_concept: str | None = None

    @property
    def had_resolutions(self) -> bool:
        return bool(self.resolutions)

    def to_dict(self) -> dict[str, Any]:
        return {
            "original_text": self.original_text,
            "resolved_text": self.resolved_text,
            "had_resolutions": self.had_resolutions,
            "resolutions": [r.to_dict() for r in self.resolutions],
            "inherited_polarity": self.inherited_polarity,
            "inherited_target": self.inherited_target,
            "inherited_skill": self.inherited_skill,
            "active_concept": self.active_concept,
        }


def _collect_known_concepts(
    known_concepts: Iterable[str] | None,
    kg_brain: ConnectedMontyBrain | None,
    wm_entities: Sequence[DiscourseEntity],
) -> set[str]:
    known: set[str] = {e.entity_id for e in wm_entities}
    if known_concepts is not None:
        known.update(c for c in known_concepts if c)
    if kg_brain is not None:
        known.update(kg_brain.concept_descs.keys())
        for src, tgt in kg_brain.edges:
            known.add(src)
            known.add(tgt)
    return known


def _can_be_entity(cid: str) -> bool:
    """Reject function words and direction words ("drop", "slow down") as discourse entities."""
    phrase = cid.replace("_", " ")
    return (
        len(cid) >= 3
        and cid not in _NON_ENTITY_WORDS
        and not _NEG_DIR_RE.fullmatch(phrase)
        and not _POS_DIR_RE.fullmatch(phrase)
    )


def _extract_mentions_with_spans(
    text: str,
    known_concepts: set[str],
) -> list[tuple[int, int, str, str]]:
    """Find known concept mentions (snake_case or space-separated) with character spans.

    Returns non-overlapping list of ``(start, end, concept_id, matched_surface)``
    sorted by start offset.
    """
    if not text.strip():
        return []
    hits: list[tuple[int, int, str, str]] = []

    # 1) Explicit snake_case identifiers (always intentional).
    for m in re.finditer(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b", text, flags=re.IGNORECASE):
        cid = m.group(0).lower()
        hits.append((m.start(), m.end(), cid, m.group(0)))

    # 2) Space- or hyphen-separated forms of known concepts. Looking n-grams up in the set
    #    keeps this O(words) even for 10k-50k concept brains.
    tokens = [(m.start(), m.end(), m.group(0)) for m in re.finditer(r"[a-z0-9]+", text.lower())]
    for i, (start, _, _) in enumerate(tokens):
        words: list[str] = []
        for j in range(i, min(i + _MAX_MENTION_WORDS, len(tokens))):
            if j > i and not re.fullmatch(r"[\s_-]+", text[tokens[j - 1][1] : tokens[j][0]]):
                break
            words.append(tokens[j][2])
            end = tokens[j][1]
            cid = "_".join(words)
            if cid not in known_concepts and len(words) > 1 and cid.endswith("s"):
                cid = cid[:-1]
            if cid in known_concepts and _can_be_entity(cid):
                hits.append((start, end, cid, text[start:end]))

    # Greedy non-overlapping selection preferring longer spans, then earlier start.
    hits.sort(key=lambda h: (-(h[1] - h[0]), h[0]))
    selected: list[tuple[int, int, str, str]] = []
    for h in hits:
        s, e = h[0], h[1]
        if any(not (e <= ps or s >= pe) for ps, pe, _, _ in selected):
            continue
        selected.append(h)
    selected.sort(key=lambda h: h[0])
    return selected


def _detect_local_polarity(text: str) -> int | None:
    """Detect whether a text snippet states a positive (+1) or negative (-1) direction."""
    neg_m = _NEG_DIR_RE.search(text)
    pos_m = _POS_DIR_RE.search(text)
    if neg_m and not pos_m:
        return -1
    if pos_m and not neg_m:
        return 1
    if neg_m and pos_m:
        # Prefer whichever direction cue appears first in the clause.
        return -1 if neg_m.start() < pos_m.start() else 1
    return None


def _entity_display(entity_id: str) -> str:
    """Canonical surface form used in resolved text (preserves exact snake_case ID)."""
    return entity_id


class DiscourseWorkingMemory:
    """Bounded, salience/recency-ordered Short-Term Memory for multi-turn dialogue.

    Designed for direct integration into ``UnifiedMontyChat``:
      1. Before routing a turn, call ``resolve_references(user_text, ...)``
         (or ``prepare_turn(user_text, ...)`` which resolves then observes).
      2. After executing a cognitive skill or LTM organ, call
         ``update_from_answer(skill=..., result_data=..., active_concept=...)``.
      3. Call ``reset()`` when resetting a conversation.
    """

    def __init__(
        self,
        *,
        max_entities: int = 16,
        max_turns: int = 32,
        salience_decay: float = 0.80,
    ) -> None:
        self.max_entities = max(2, int(max_entities))
        self.max_turns = max(4, int(max_turns))
        self.salience_decay = float(salience_decay)

        self._turn_index: int = 0
        self._entities: dict[str, DiscourseEntity] = {}
        self._active_concept: str | None = None
        self._last_skill: str | None = None
        self._last_result: dict[str, Any] = {}
        self._competing_pair: tuple[str, str] | None = None
        self._competing_target: str | None = None
        self._last_user_text: str = ""
        self._turn_log: deque[dict[str, Any]] = deque(maxlen=self.max_turns)

    def reset(self) -> None:
        """Clear all short-term discourse state."""
        self._turn_index = 0
        self._entities.clear()
        self._active_concept = None
        self._last_skill = None
        self._last_result = {}
        self._competing_pair = None
        self._competing_target = None
        self._last_user_text = ""
        self._turn_log.clear()

    @property
    def turn_index(self) -> int:
        return self._turn_index

    @property
    def active_concept(self) -> str | None:
        return self._active_concept

    @property
    def last_skill(self) -> str | None:
        return self._last_skill

    @property
    def last_result(self) -> dict[str, Any]:
        return dict(self._last_result)

    @property
    def entities(self) -> list[DiscourseEntity]:
        """Entities ordered by descending salience, then recency, then entity_id."""
        return sorted(
            self._entities.values(),
            key=lambda e: (-e.salience, -e.turn_index, e.entity_id),
        )

    @property
    def recent_concepts(self) -> list[str]:
        return [e.entity_id for e in self.entities]

    def get_entity(self, entity_id: str) -> DiscourseEntity | None:
        return self._entities.get(_slugify(entity_id)) or self._entities.get(entity_id)

    def get_by_role(
        self,
        roles: Sequence[EntityRole],
        *,
        exclude: set[str] | None = None,
    ) -> DiscourseEntity | None:
        """Return highest-salience entity matching the earliest preferred role."""
        excl = exclude or set()
        ordered = self.entities
        for wanted_role in roles:
            for ent in ordered:
                if ent.role == wanted_role and ent.entity_id not in excl:
                    return ent
        return None

    def get_competing_pair(self) -> tuple[str, str] | None:
        """Return the most recent competing/paired entities if available."""
        if self._competing_pair is not None:
            return self._competing_pair
        comp = [e.entity_id for e in self.entities if e.role == "competing_cause"]
        if len(comp) >= 2:
            return (comp[0], comp[1])
        return None

    def _upsert_entity(
        self,
        entity_id: str,
        *,
        surface_form: str | None = None,
        role: EntityRole = "topic",
        polarity: int | None = None,
        source: Literal["user", "monty"] = "user",
        skill: str | None = None,
        salience_boost: float = 1.0,
        opposites: Sequence[str] | None = None,
    ) -> DiscourseEntity:
        cid = _slugify(entity_id)
        if not cid:
            cid = entity_id.strip().lower()
        bonus = _ROLE_SALIENCE_BONUS.get(role, 0.15)
        existing = self._entities.get(cid)
        if existing is not None:
            existing.turn_index = self._turn_index
            existing.mention_count += 1
            if surface_form:
                existing.surface_form = surface_form
            existing.role = role
            if polarity is not None:
                existing.polarity = -1 if polarity < 0 else 1
            existing.source = source
            if skill is not None:
                existing.skill = skill
            existing.salience = round(
                min(existing.salience * 0.35 + salience_boost + bonus, 5.0), 4
            )
            if opposites:
                for opp in opposites:
                    opp_cid = _slugify(opp)
                    if opp_cid and opp_cid != cid and opp_cid not in existing.opposites:
                        existing.opposites.append(opp_cid)
            ent = existing
        else:
            clean_opps = [
                _slugify(o) for o in (opposites or []) if _slugify(o) and _slugify(o) != cid
            ]
            ent = DiscourseEntity(
                entity_id=cid,
                surface_form=surface_form or cid.replace("_", " "),
                turn_index=self._turn_index,
                role=role,
                polarity=(-1 if polarity < 0 else 1) if polarity is not None else None,
                salience=round(salience_boost + bonus, 4),
                source=source,
                skill=skill,
                opposites=clean_opps,
                mention_count=1,
            )
            self._entities[cid] = ent
        self._prune()
        return ent

    def _link_opposites(self, a_id: str, b_id: str) -> None:
        a_cid, b_cid = _slugify(a_id), _slugify(b_id)
        if not a_cid or not b_cid or a_cid == b_cid:
            return
        if a_cid in self._entities and b_cid not in self._entities[a_cid].opposites:
            self._entities[a_cid].opposites.append(b_cid)
        if b_cid in self._entities and a_cid not in self._entities[b_cid].opposites:
            self._entities[b_cid].opposites.append(a_cid)
        self._competing_pair = (a_cid, b_cid)

    def _prune(self) -> None:
        if len(self._entities) <= self.max_entities:
            return
        keep = {e.entity_id for e in self.entities[: self.max_entities]}
        for cid in list(self._entities.keys()):
            if cid not in keep:
                del self._entities[cid]

    def _decay_salience(self) -> None:
        for ent in self._entities.values():
            ent.salience = round(ent.salience * self.salience_decay, 4)

    def get_opposite_entity(
        self,
        entity_id: str | None = None,
        *,
        exclude: set[str] | None = None,
        kg_brain: ConnectedMontyBrain | None = None,
    ) -> tuple[str | None, str]:
        """Find the competing/opposite entity in working memory or KG.

        Resolution order:
          1. Explicit competing/opposite link stored on ``entity_id`` in WM.
          2. Active competing pair in WM (the partner of ``entity_id`` or excluded entity).
          3. KG-backed opposite-polarity sibling sharing the same downstream target.
          4. Lexical-antonym sibling present in WM or KG (e.g. ``cache_hit`` <-> ``cache_miss``).
        """
        excl = set(exclude or set())
        anchor = _slugify(entity_id) if entity_id else self._active_concept
        if anchor:
            excl.add(anchor)

        # 1) Explicit opposite recorded on the anchor entity in WM.
        if anchor and anchor in self._entities:
            for opp in self._entities[anchor].opposites:
                if opp not in excl:
                    return opp, f"recorded competing/opposite peer of '{anchor}' in working memory"

        # 2) Active competing pair in WM.
        pair = self.get_competing_pair()
        if pair is not None:
            p0, p1 = pair
            if anchor == p0:
                return p1, f"competing counterpart of '{p0}' in active pair ({p0}, {p1})"
            if anchor == p1:
                return p0, f"competing counterpart of '{p1}' in active pair ({p0}, {p1})"
            # If one of the pair is excluded (mentioned in current utterance), return the other.
            if p0 in excl and p1 not in excl:
                return p1, f"other member of active competing pair ({p0}, {p1})"
            if p1 in excl and p0 not in excl:
                return p0, f"other member of active competing pair ({p0}, {p1})"

        # 3) KG-backed opposite-polarity sibling sharing a downstream target.
        if anchor and kg_brain is not None:
            anchor_targets = {
                e.target: e.polarity for e in kg_brain.edges.values() if e.source == anchor
            }
            if anchor_targets:
                for edge in kg_brain.edges.values():
                    if (
                        edge.source != anchor
                        and edge.target in anchor_targets
                        and edge.polarity == -anchor_targets[edge.target]
                    ):
                        return (
                            edge.source,
                            f"KG opposite-polarity sibling of '{anchor}' on shared target '{edge.target}'",
                        )

        # 4) Lexical-antonym match in WM or KG (e.g. cache_hit <-> cache_miss).
        if anchor:
            anchor_toks = anchor.split("_")
            pool = list(self._entities.keys())
            if kg_brain is not None:
                pool.extend(c for c in kg_brain.concept_descs if c not in self._entities)
            for idx, tok in enumerate(anchor_toks):
                opp_tok = _LEXICAL_OPPOSITES.get(tok)
                if not opp_tok:
                    continue
                cand_toks = list(anchor_toks)
                cand_toks[idx] = opp_tok
                cand = "_".join(cand_toks)
                if cand in pool and cand != anchor:
                    return cand, f"lexical opposite of '{anchor}' in memory"

        return None, ""

    def _pick_singular_referent(
        self,
        *,
        full_text: str,
        pronoun_pos: int,
        current_mentions: list[tuple[int, int, str, str]],
    ) -> tuple[DiscourseEntity | None, str]:
        """Select the best referent for a singular pronoun ('it', 'its', 'that', 'this')."""
        # 1) Check earlier-clause mention in the SAME utterance (e.g. "Why did auger speed drop and how do I fix it?").
        before_text = full_text[:pronoun_pos]
        same_clause_ids: set[str] = set()
        earlier_clause_ids: list[str] = []

        last_boundary = -1
        for m in _CLAUSE_BOUNDARY_RE.finditer(before_text):
            last_boundary = m.end()

        for s, e, cid, _ in current_mentions:
            if e <= pronoun_pos:
                if last_boundary != -1 and e <= last_boundary:
                    earlier_clause_ids.append(cid)
                else:
                    same_clause_ids.add(cid)
            elif s > pronoun_pos:
                # Entity after the pronoun in the same clause is also excluded (no forward coref).
                clause_after = full_text[pronoun_pos:s]
                if not _CLAUSE_BOUNDARY_RE.search(clause_after):
                    same_clause_ids.add(cid)

        # Extract the local clause around the pronoun to check for fix/remediation intent.
        local_clause = full_text[max(last_boundary, 0) :]
        is_fix_clause = bool(_FIX_CONTEXT_RE.search(local_clause))

        if earlier_clause_ids:
            chosen_cid = earlier_clause_ids[-1]
            existing = self._entities.get(chosen_cid)
            ent = existing or DiscourseEntity(
                entity_id=chosen_cid,
                surface_form=chosen_cid.replace("_", " "),
                turn_index=self._turn_index,
                role="topic",
            )
            return ent, f"antecedent '{chosen_cid}' introduced in earlier clause of same turn"

        # 2) In a fix/remediation clause ("and how do I fix it?"), prefer the active symptom!
        if is_fix_clause:
            sym = self.get_by_role(("symptom", "target", "topic"), exclude=same_clause_ids)
            if sym is not None:
                return sym, f"active {sym.role} '{sym.entity_id}' for remediation/fix question"

        # 3) "Why did it drop?" asks about the effect in the latest answer, not its cause.
        if _WHY_CONTEXT_RE.search(local_clause):
            latest_turn = max((e.turn_index for e in self._entities.values()), default=0)
            for ent in self.entities:
                if (
                    ent.turn_index == latest_turn
                    and ent.role in {"symptom", "target"}
                    and ent.entity_id not in same_clause_ids
                ):
                    return ent, f"latest {ent.role} '{ent.entity_id}' for backward causal question"

        # 4) Prefer highest-salience entity in WM not already named in the same simple clause.
        for ent in self.entities:
            if ent.entity_id not in same_clause_ids:
                return (
                    ent,
                    (
                        f"most salient discourse entity '{ent.entity_id}' "
                        f"(role={ent.role}, turn={ent.turn_index}, salience={ent.salience:.2f})"
                    ),
                )
        return None, ""

    def _pick_plural_referents(
        self,
        *,
        exclude: set[str] | None = None,
    ) -> tuple[list[str], str]:
        """Select 2+ referents for plural pronouns ('they', 'them')."""
        excl = exclude or set()
        pair = self.get_competing_pair()
        if pair is not None and pair[0] not in excl and pair[1] not in excl:
            return [pair[0], pair[1]], f"active competing pair ({pair[0]}, {pair[1]})"

        # Two most recent entities from the latest turn.
        ordered = [e for e in self.entities if e.entity_id not in excl]
        if len(ordered) >= 2:
            latest_turn = ordered[0].turn_index
            same_turn = [e.entity_id for e in ordered if e.turn_index == latest_turn]
            if len(same_turn) >= 2:
                return same_turn[:2], f"co-active entities from turn {latest_turn}"
            return [ordered[0].entity_id, ordered[1].entity_id], "top-2 salient entities in working memory"
        if len(ordered) == 1:
            return [ordered[0].entity_id], "sole salient entity in working memory"
        return [], ""

    def _resolve_opposite_or_reverse_utterance(
        self,
        text: str,
        current_mentions: list[tuple[int, int, str, str]],
        kg_brain: ConnectedMontyBrain | None,
    ) -> ResolutionResult | None:
        """Handle 'the opposite', 'the other one', and 'the reverse' deterministically."""
        low = text.strip().lower()

        # 1) Whole-utterance follow-up: "What about the reverse?" / "And the reverse?" / "Try the reverse"
        m_rev_whole = re.match(
            r"^(?:and\s+)?(?:what\s+about|how\s+about|try|check|test)?\s*the\s+reverse\b[?.!]*$",
            low,
        )
        if m_rev_whole:
            if self._last_skill == "claim_verification" and self._last_result.get("source") and self._last_result.get("target"):
                src = str(self._last_result["source"])
                tgt = str(self._last_result["target"])
                pol = int(self._last_result.get("claimed_polarity") or 1)
                verb = "increase" if pol > 0 else "decrease"
                rewritten = f"Does {tgt} {verb} {src}?"
                return ResolutionResult(
                    original_text=text,
                    resolved_text=rewritten,
                    resolutions=[
                        ReferenceResolution(
                            reference="the reverse",
                            resolved_to=f"{tgt} -> {src}",
                            kind="role_reversal",
                            reason=f"reversed cause/effect roles of prior claim ({src} -> {tgt})",
                            entity_id=tgt,
                            polarity=pol,
                        )
                    ],
                    inherited_polarity=pol,
                    inherited_target=src,
                    inherited_skill="claim_verification",
                    active_concept=self._active_concept,
                )
            if self._last_skill in {"multihop", "multihop_reason"} and self._last_result.get("start_concept") and self._last_result.get("target_concept"):
                src = str(self._last_result["start_concept"])
                tgt = str(self._last_result["target_concept"])
                rewritten = f"Does {tgt} increase {src}?"
                return ResolutionResult(
                    original_text=text,
                    resolved_text=rewritten,
                    resolutions=[
                        ReferenceResolution(
                            reference="the reverse",
                            resolved_to=f"{tgt} -> {src}",
                            kind="role_reversal",
                            reason=f"reversed causal direction of prior path ({src} -> {tgt})",
                            entity_id=tgt,
                            polarity=1,
                        )
                    ],
                    inherited_polarity=1,
                    inherited_target=src,
                    inherited_skill="claim_verification",
                    active_concept=self._active_concept,
                )

        # 2) Explicit direction-flip phrases inside an utterance:
        #    "What if solar heater does the opposite?", "What if the opposite happens?",
        #    "What if it goes in the opposite direction?"
        m_dir_opp = re.search(
            r"\b(?:does|do|did|goes|go|went|moves?|happens?)\s+(?:in\s+)?the\s+opposite(?:\s+(?:direction|way|polarity))?\b(?!\s+of\b)"
            r"|\bthe\s+opposite\s+happens?\b"
            r"|\bin\s+the\s+opposite\s+(?:direction|way)\b",
            text,
            flags=re.IGNORECASE,
        )
        if m_dir_opp and self._entities:
            # Determine which entity's polarity to flip.
            target_ent: DiscourseEntity | None = None
            if current_mentions:
                cid = current_mentions[-1][2]
                target_ent = self._entities.get(cid)
            if target_ent is None and self._last_skill == "root_cause_diagnosis":
                # "What if the opposite happens?" -> flip the symptom direction;
                # "What if I do the opposite?" -> flip the root lever action!
                if re.search(r"\b(?:i|we|you)\s+do\s+the\s+opposite\b", low):
                    target_ent = self.get_by_role(("root_lever", "cause"))
                else:
                    target_ent = self.get_by_role(("symptom", "target"))
            if target_ent is None:
                target_ent = self.get_entity(self._active_concept) if self._active_concept else None
            if target_ent is None and self.entities:
                target_ent = self.entities[0]

            stored_pol = target_ent.polarity if target_ent and target_ent.polarity is not None else None
            if stored_pol is None and self._last_result.get("observed_direction") in (-1, 1):
                stored_pol = int(self._last_result["observed_direction"])
            if stored_pol is None:
                stored_pol = 1
            flipped = -stored_pol
            dir_word = "increases" if flipped > 0 else "decreases"

            # Special-case "What if the opposite happens to <entity>?"
            m_happens_to = re.search(
                r"\bthe\s+opposite\s+happens?\s+to\s+(.+?)[?.!]*$",
                text,
                flags=re.IGNORECASE,
            )
            if m_happens_to:
                tgt_phrase = (
                    target_ent.entity_id
                    if target_ent is not None
                    else m_happens_to.group(1).strip()
                )
                rewritten = (
                    f"Why did {tgt_phrase} {'increase' if flipped > 0 else 'decrease'}?"
                    if self._last_skill == "root_cause_diagnosis"
                    else f"What if {tgt_phrase} {dir_word}?"
                )
                return ResolutionResult(
                    original_text=text,
                    resolved_text=rewritten,
                    resolutions=[
                        ReferenceResolution(
                            reference=m_dir_opp.group(0),
                            resolved_to=f"{tgt_phrase} {dir_word} ({flipped:+d})",
                            kind="polarity_flip",
                            reason=(
                                f"flipped stored polarity of '{tgt_phrase}' from {stored_pol:+d} to {flipped:+d}"
                            ),
                            entity_id=target_ent.entity_id if target_ent else None,
                            polarity=flipped,
                        )
                    ],
                    inherited_polarity=flipped,
                    inherited_target=target_ent.entity_id if target_ent else None,
                    inherited_skill=self._last_skill,
                    active_concept=self._active_concept,
                )

            # Special-case bare "What if the opposite happens?" after root_cause_diagnosis
            if (
                re.search(r"\bthe\s+opposite\s+happens?\b", low)
                and not current_mentions
                and self._last_skill == "root_cause_diagnosis"
                and target_ent is not None
            ):
                rewritten = f"Why did {target_ent.entity_id} {'increase' if flipped > 0 else 'decrease'}?"
                return ResolutionResult(
                    original_text=text,
                    resolved_text=rewritten,
                    resolutions=[
                        ReferenceResolution(
                            reference=m_dir_opp.group(0),
                            resolved_to=f"{target_ent.entity_id} {dir_word} ({flipped:+d})",
                            kind="polarity_flip",
                            reason=f"flipped stored symptom polarity of '{target_ent.entity_id}' from {stored_pol:+d} to {flipped:+d}",
                            entity_id=target_ent.entity_id,
                            polarity=flipped,
                        )
                    ],
                    inherited_polarity=flipped,
                    inherited_target=target_ent.entity_id,
                    inherited_skill="root_cause_diagnosis",
                    active_concept=self._active_concept,
                )

            # Special-case "What if I do the opposite?" after root_cause_diagnosis
            if (
                re.search(r"\b(?:i|we|you)\s+do\s+the\s+opposite\b", low)
                and self._last_skill == "root_cause_diagnosis"
                and target_ent is not None
            ):
                sym = self.get_by_role(("symptom", "target"))
                sym_id = sym.entity_id if sym else str(self._last_result.get("target_concept") or "")
                rewritten = (
                    f"What happens to {sym_id} if {target_ent.entity_id} {dir_word}?"
                    if sym_id
                    else f"What happens if {target_ent.entity_id} {dir_word}?"
                )
                return ResolutionResult(
                    original_text=text,
                    resolved_text=rewritten,
                    resolutions=[
                        ReferenceResolution(
                            reference=m_dir_opp.group(0),
                            resolved_to=f"{target_ent.entity_id} {dir_word} ({flipped:+d})",
                            kind="polarity_flip",
                            reason=f"flipped remediation polarity of '{target_ent.entity_id}' from {stored_pol:+d} to {flipped:+d}",
                            entity_id=target_ent.entity_id,
                            polarity=flipped,
                        )
                    ],
                    inherited_polarity=flipped,
                    inherited_target=sym_id or target_ent.entity_id,
                    inherited_skill="multihop",
                    active_concept=self._active_concept,
                )

            # General inline direction replacement (e.g. "What if solar heater does the opposite?")
            rewritten = text[: m_dir_opp.start()] + dir_word + text[m_dir_opp.end() :]
            ent_id = target_ent.entity_id if target_ent else None
            return ResolutionResult(
                original_text=text,
                resolved_text=rewritten,
                resolutions=[
                    ReferenceResolution(
                        reference=m_dir_opp.group(0),
                        resolved_to=f"{dir_word} ({flipped:+d})",
                        kind="polarity_flip",
                        reason=(
                            f"flipped stored polarity of '{ent_id}' from {stored_pol:+d} to {flipped:+d}"
                            if ent_id
                            else f"flipped direction from {stored_pol:+d} to {flipped:+d}"
                        ),
                        entity_id=ent_id,
                        polarity=flipped,
                    )
                ],
                inherited_polarity=flipped,
                inherited_target=ent_id,
                inherited_skill=self._last_skill,
                active_concept=self._active_concept,
            )

        # 3) Whole-utterance "What about the opposite?" / "And the opposite?" / "Try the opposite"
        m_opp_whole = re.match(
            r"^(?:and\s+)?(?:what\s+about|how\s+about|try|check|test)?\s*the\s+opposite\b[?.!]*$",
            low,
        )
        if m_opp_whole:
            # 3a) If last turn was a causal claim verification, flip claimed polarity!
            if (
                self._last_skill == "claim_verification"
                and self._last_result.get("source")
                and self._last_result.get("target")
            ):
                src = str(self._last_result["source"])
                tgt = str(self._last_result["target"])
                prev_pol = int(self._last_result.get("claimed_polarity") or 1)
                flipped = -prev_pol
                verb = "increase" if flipped > 0 else "decrease"
                rewritten = f"Does {src} {verb} {tgt}?"
                return ResolutionResult(
                    original_text=text,
                    resolved_text=rewritten,
                    resolutions=[
                        ReferenceResolution(
                            reference="the opposite",
                            resolved_to=f"{src} {verb}s {tgt} ({flipped:+d})",
                            kind="polarity_flip",
                            reason=f"flipped claimed polarity of prior claim from {prev_pol:+d} to {flipped:+d}",
                            entity_id=src,
                            polarity=flipped,
                        )
                    ],
                    inherited_polarity=flipped,
                    inherited_target=tgt,
                    inherited_skill="claim_verification",
                    active_concept=self._active_concept,
                )

            # 3a') After a forward multi-hop answer, flip the direction the *cause* was pushed.
            if self._last_skill in {"multihop", "multihop_reason"} and self._last_result.get(
                "start_concept"
            ):
                src = str(self._last_result["start_concept"])
                prev_pol = -1 if self._last_result.get("start_polarity") == -1 else 1
                flipped = -prev_pol
                dir_word = "increases" if flipped > 0 else "decreases"
                effect_tgt = self._last_result.get("target_concept")
                rewritten = (
                    f"What happens to {effect_tgt} if {src} {dir_word}?"
                    if effect_tgt
                    else f"What happens if {src} {dir_word}?"
                )
                return ResolutionResult(
                    original_text=text,
                    resolved_text=rewritten,
                    resolutions=[
                        ReferenceResolution(
                            reference="the opposite",
                            resolved_to=f"{src} {dir_word} ({flipped:+d})",
                            kind="polarity_flip",
                            reason=f"flipped pushed direction of cause '{src}' from {prev_pol:+d} to {flipped:+d}",
                            entity_id=src,
                            polarity=flipped,
                        )
                    ],
                    inherited_polarity=flipped,
                    inherited_target=src,
                    inherited_skill=self._last_skill,
                    active_concept=self._active_concept,
                )

            # 3b) If the active concept has a competing/opposite entity in WM or KG, switch to it!
            opp_id, opp_reason = self.get_opposite_entity(
                self._active_concept, kg_brain=kg_brain
            )
            if opp_id is not None and self._last_skill not in {"root_cause_diagnosis"}:
                rewritten = f"Tell me about {opp_id}"
                return ResolutionResult(
                    original_text=text,
                    resolved_text=rewritten,
                    resolutions=[
                        ReferenceResolution(
                            reference="the opposite",
                            resolved_to=opp_id,
                            kind="competing_entity",
                            reason=opp_reason,
                            entity_id=opp_id,
                        )
                    ],
                    inherited_target=opp_id,
                    inherited_skill=self._last_skill,
                    active_concept=opp_id,
                )

            # 3c) If last turn was root_cause_diagnosis, flip the observed symptom direction!
            if self._last_skill == "root_cause_diagnosis":
                tgt_id = str(self._last_result.get("target_concept") or "")
                sym = self.get_entity(tgt_id) if tgt_id else self.get_by_role(("symptom", "target"))
                if sym is not None:
                    prev_pol = sym.polarity if sym.polarity is not None else -1
                    flipped = -prev_pol
                    verb = "increase" if flipped > 0 else "decrease"
                    rewritten = f"Why did {sym.entity_id} {verb}?"
                    return ResolutionResult(
                        original_text=text,
                        resolved_text=rewritten,
                        resolutions=[
                            ReferenceResolution(
                                reference="the opposite",
                                resolved_to=f"{sym.entity_id} {verb}d ({flipped:+d})",
                                kind="polarity_flip",
                                reason=f"flipped symptom polarity of '{sym.entity_id}' from {prev_pol:+d} to {flipped:+d}",
                                entity_id=sym.entity_id,
                                polarity=flipped,
                            )
                        ],
                        inherited_polarity=flipped,
                        inherited_target=sym.entity_id,
                        inherited_skill="root_cause_diagnosis",
                        active_concept=self._active_concept,
                    )

            # 3d) If active entity has a stored polarity (e.g. multihop), flip its polarity!
            if self._active_concept and self._active_concept in self._entities:
                ent = self._entities[self._active_concept]
                if ent.polarity is not None:
                    flipped = -ent.polarity
                    dir_word = "increases" if flipped > 0 else "decreases"
                    rewritten = f"What happens if {ent.entity_id} {dir_word}?"
                    return ResolutionResult(
                        original_text=text,
                        resolved_text=rewritten,
                        resolutions=[
                            ReferenceResolution(
                                reference="the opposite",
                                resolved_to=f"{ent.entity_id} {dir_word} ({flipped:+d})",
                                kind="polarity_flip",
                                reason=f"flipped stored polarity of '{ent.entity_id}' from {ent.polarity:+d} to {flipped:+d}",
                                entity_id=ent.entity_id,
                                polarity=flipped,
                            )
                        ],
                        inherited_polarity=flipped,
                        inherited_target=ent.entity_id,
                        inherited_skill=self._last_skill,
                        active_concept=self._active_concept,
                    )

            # 3e) Fallback: competing opposite entity even if last_skill was root_cause_diagnosis
            if opp_id is not None:
                return ResolutionResult(
                    original_text=text,
                    resolved_text=f"Tell me about {opp_id}",
                    resolutions=[
                        ReferenceResolution(
                            reference="the opposite",
                            resolved_to=opp_id,
                            kind="competing_entity",
                            reason=opp_reason,
                            entity_id=opp_id,
                        )
                    ],
                    inherited_target=opp_id,
                    inherited_skill=self._last_skill,
                    active_concept=opp_id,
                )

        return None

    def resolve_references(
        self,
        user_text: str,
        *,
        known_concepts: Iterable[str] | None = None,
        kg_brain: ConnectedMontyBrain | None = None,
    ) -> ResolutionResult:
        """Deterministically resolve cross-turn references without mutating working memory."""
        original = user_text.strip()
        if not original:
            return ResolutionResult(
                original_text=user_text,
                resolved_text=user_text,
                active_concept=self._active_concept,
            )

        known = _collect_known_concepts(known_concepts, kg_brain, self.entities)
        current_mentions = _extract_mentions_with_spans(original, known)
        current_ids = {cid for _, _, cid, _ in current_mentions}

        # 1) Whole-utterance ellipsis / opposite / reverse handlers.
        opp_res = self._resolve_opposite_or_reverse_utterance(
            original, current_mentions, kg_brain
        )
        if opp_res is not None:
            return opp_res

        low = original.lower()
        # Bare ellipsis: "and why?" / "why?" when an active symptom+polarity exists.
        if re.match(r"^(?:and\s+)?why\??$", low):
            sym = self.get_by_role(("symptom", "target", "topic"))
            if sym is not None and sym.polarity is not None:
                verb = "drop" if sym.polarity < 0 else "spike"
                rewritten = f"Why did {sym.entity_id} {verb}?"
                return ResolutionResult(
                    original_text=original,
                    resolved_text=rewritten,
                    resolutions=[
                        ReferenceResolution(
                            reference=original,
                            resolved_to=f"{sym.entity_id} ({sym.polarity:+d})",
                            kind="ellipsis",
                            reason=f"expanded follow-up ellipsis from active {sym.role} '{sym.entity_id}'",
                            entity_id=sym.entity_id,
                            polarity=sym.polarity,
                        )
                    ],
                    inherited_polarity=sym.polarity,
                    inherited_target=sym.entity_id,
                    inherited_skill="root_cause_diagnosis",
                    active_concept=self._active_concept,
                )

        # Bare fix ellipsis without pronoun: "how do I fix?" / "and how to fix?"
        if re.match(r"^(?:and\s+)?how\s+(?:do\s+i|can\s+i|to)\s+(?:fix|remediate|solve)\??$", low):
            sym = self.get_by_role(("symptom", "target", "topic"))
            if sym is not None:
                pol = sym.polarity if sym.polarity is not None else -1
                rewritten = f"How do I fix {sym.entity_id}?"
                return ResolutionResult(
                    original_text=original,
                    resolved_text=rewritten,
                    resolutions=[
                        ReferenceResolution(
                            reference=original,
                            resolved_to=sym.entity_id,
                            kind="ellipsis",
                            reason=f"supplied omitted target '{sym.entity_id}' for remediation follow-up",
                            entity_id=sym.entity_id,
                            polarity=pol,
                        )
                    ],
                    inherited_polarity=pol,
                    inherited_target=sym.entity_id,
                    inherited_skill="root_cause_diagnosis",
                    active_concept=self._active_concept,
                )

        resolved = original
        resolutions: list[ReferenceResolution] = []
        inherited_polarity: int | None = None
        inherited_target: str | None = None

        # 2) Inline competing/other entity phrases: "the other one", "the other", "the opposite [one]".
        other_pat = re.compile(
            r"\bthe\s+(?:other\s+(?:one|cause|driver|lever|concept|node|system)|opposite\s+one|other|opposite)\b"
            r"(?!\s+of\b)",
            re.IGNORECASE,
        )

        def _replace_other(match: re.Match[str]) -> str:
            nonlocal inherited_target
            span_txt = match.group(0)
            # Bare "the other" before a noun is an ordinary determiner ("the other day").
            next_word = re.match(r"\s+([a-z]+)", match.string[match.end() :], flags=re.IGNORECASE)
            if (
                span_txt.lower().endswith("other")
                and next_word
                and next_word.group(1).lower() not in _PRONOUN_FOLLOWERS
            ):
                return span_txt
            # Anchor on the first entity mentioned in this utterance, else active_concept.
            anchor = current_mentions[0][2] if current_mentions else self._active_concept
            opp_id, reason = self.get_opposite_entity(
                anchor, exclude=current_ids, kg_brain=kg_brain
            )
            pair = self.get_competing_pair()
            if (
                opp_id is None
                and "other" in span_txt.lower()
                and self._last_skill == "competing_causes"
                and pair is not None
            ):
                # Right after "Compare X and Y" neither side is in focus. The first-named cause
                # is the default focus, so "the other one" is the second.
                opp_id = pair[1]
                reason = f"second member of the pair just compared ({pair[0]}, {pair[1]})"
            if opp_id is None and "other" in span_txt.lower():
                # Fallback for "the other one": second most salient distinct entity in WM.
                for ent in self.entities:
                    if ent.entity_id not in current_ids and ent.entity_id != anchor:
                        opp_id = ent.entity_id
                        reason = f"alternate salient entity '{opp_id}' in working memory"
                        break
            if opp_id is None:
                return span_txt
            inherited_target = opp_id
            resolutions.append(
                ReferenceResolution(
                    reference=span_txt,
                    resolved_to=opp_id,
                    kind="competing_entity",
                    reason=reason,
                    entity_id=opp_id,
                )
            )
            return _entity_display(opp_id)

        resolved = other_pat.sub(_replace_other, resolved)

        # 3) Demonstrative noun phrases ("that symptom", "this effect", "that lever", "this one").
        for dem_re, pref_roles, label in _DEMONSTRATIVE_ROLE_MAP:
            def _replace_dem(
                match: re.Match[str],
                roles: tuple[EntityRole, ...] = pref_roles,
                lbl: str = label,
            ) -> str:
                nonlocal inherited_polarity, inherited_target
                span_txt = match.group(0)
                ent = self.get_by_role(roles, exclude=current_ids)
                if ent is None:
                    ent = self.get_by_role(roles)
                if ent is None and self.entities:
                    ent = self.entities[0]
                if ent is None:
                    return span_txt
                if ent.polarity is not None and inherited_polarity is None:
                    inherited_polarity = ent.polarity
                if inherited_target is None:
                    inherited_target = ent.entity_id
                resolutions.append(
                    ReferenceResolution(
                        reference=span_txt,
                        resolved_to=ent.entity_id,
                        kind="demonstrative",
                        reason=f"{lbl} matched {ent.role} '{ent.entity_id}' (turn={ent.turn_index})",
                        entity_id=ent.entity_id,
                        polarity=ent.polarity,
                    )
                )
                return _entity_display(ent.entity_id)

            resolved = dem_re.sub(_replace_dem, resolved)

        # 4) Plural pronouns ("they", "them") and bare-subject "both <verb>".
        plural_pat = re.compile(r"\b(they|them)\b", re.IGNORECASE)
        if plural_pat.search(resolved):
            refs, reason = self._pick_plural_referents(exclude=current_ids)
            if refs:
                rep_str = " and ".join(_entity_display(r) for r in refs)

                def _replace_plural(match: re.Match[str]) -> str:
                    resolutions.append(
                        ReferenceResolution(
                            reference=match.group(0),
                            resolved_to=rep_str,
                            kind="plural_pronoun",
                            reason=reason,
                            entity_id=refs[0],
                        )
                    )
                    return rep_str

                resolved = plural_pat.sub(_replace_plural, resolved)
        elif not current_ids:
            # Bare "What if both increase?" / "What if both go down?"
            m_bare_both = re.search(
                r"\bboth\b(?=\s+(?:increas|decreas|go|went|drop|fall|fell|ris|rose|spik|slow|heat|cool|open|close))",
                resolved,
                flags=re.IGNORECASE,
            )
            if m_bare_both:
                refs, reason = self._pick_plural_referents(exclude=current_ids)
                if len(refs) >= 2:
                    rep_str = f"{_entity_display(refs[0])} and {_entity_display(refs[1])} both"
                    resolutions.append(
                        ReferenceResolution(
                            reference=m_bare_both.group(0),
                            resolved_to=f"{refs[0]} and {refs[1]}",
                            kind="plural_pronoun",
                            reason=f"expanded bare 'both' via {reason}",
                            entity_id=refs[0],
                        )
                    )
                    resolved = (
                        resolved[: m_bare_both.start()]
                        + rep_str
                        + resolved[m_bare_both.end() :]
                    )

        # 5) Singular pronouns ("it", "its", standalone "that", standalone "this").
        # Re-scan mentions on `resolved` so earlier replacements are respected.
        updated_mentions = _extract_mentions_with_spans(resolved, known)
        pron_pat = re.compile(r"\b(its|it|that|this)\b", re.IGNORECASE)
        out_parts: list[str] = []
        last_idx = 0
        for m in pron_pat.finditer(resolved):
            word = m.group(0)
            wlow = word.lower()
            before = resolved[: m.start()]
            after = resolved[m.end() :]

            # Guard 1: Skip expletive "it" ("Is it true that ...").
            if wlow == "it" and _EXPLETIVE_IT_BEFORE_RE.search(before) and _EXPLETIVE_IT_AFTER_RE.search(after):
                continue

            # Guard 2: Skip complementizer, relative, and determiner uses of "that"/"this".
            if wlow in {"that", "this"}:
                if wlow == "that" and _COMPLEMENTIZER_BEFORE_THAT_RE.search(before):
                    continue
                next_word = re.match(r"\s+([a-z][a-z0-9_-]*)", after, flags=re.IGNORECASE)
                if next_word:
                    if next_word.group(1).lower() not in _PRONOUN_FOLLOWERS:
                        continue
                    prev_word = re.search(r"([a-z0-9_]+)\s+$", before, flags=re.IGNORECASE)
                    if (
                        wlow == "that"
                        and prev_word
                        and prev_word.group(1).lower() not in _WORDS_BEFORE_ANAPHORIC_THAT
                    ):
                        continue

            ent, reason = self._pick_singular_referent(
                full_text=resolved,
                pronoun_pos=m.start(),
                current_mentions=updated_mentions,
            )
            if ent is None:
                continue

            replacement = f"{_entity_display(ent.entity_id)}'s" if wlow == "its" else _entity_display(ent.entity_id)
            if ent.polarity is not None and inherited_polarity is None:
                inherited_polarity = ent.polarity
            if inherited_target is None:
                inherited_target = ent.entity_id

            resolutions.append(
                ReferenceResolution(
                    reference=word,
                    resolved_to=ent.entity_id,
                    kind="pronoun",
                    reason=reason,
                    entity_id=ent.entity_id,
                    polarity=ent.polarity,
                )
            )
            out_parts.append(resolved[last_idx : m.start()])
            out_parts.append(replacement)
            last_idx = m.end()

        if out_parts:
            out_parts.append(resolved[last_idx:])
            resolved = "".join(out_parts)

        # Carry forward symptom polarity on fix follow-ups like "and how do I fix it?".
        if _FIX_CONTEXT_RE.search(resolved) and inherited_polarity is None:
            sym = self.get_by_role(("symptom", "target"))
            if sym is not None and sym.polarity is not None:
                inherited_polarity = sym.polarity
                if inherited_target is None:
                    inherited_target = sym.entity_id

        return ResolutionResult(
            original_text=original,
            resolved_text=resolved,
            resolutions=resolutions,
            inherited_polarity=inherited_polarity,
            inherited_target=inherited_target,
            inherited_skill=self._last_skill if resolutions else None,
            active_concept=self._active_concept,
        )

    def observe_user_turn(
        self,
        user_text: str,
        *,
        resolved_text: str | None = None,
        known_concepts: Iterable[str] | None = None,
        kg_brain: ConnectedMontyBrain | None = None,
        entities: Sequence[tuple[str, EntityRole, int | None]] | None = None,
    ) -> list[DiscourseEntity]:
        """Advance turn counter, decay older salience, and record user-mentioned entities."""
        self._turn_index += 1
        self._decay_salience()
        text_to_scan = (resolved_text or user_text).strip()
        self._last_user_text = text_to_scan

        known = _collect_known_concepts(known_concepts, kg_brain, self.entities)
        mentions = _extract_mentions_with_spans(text_to_scan, known)
        local_pol = _detect_local_polarity(text_to_scan)

        recorded: list[DiscourseEntity] = []
        seen_ids: list[str] = []

        # Explicitly supplied entities take priority.
        if entities:
            for eid, role, pol in entities:
                ent = self._upsert_entity(
                    eid,
                    role=role,
                    polarity=pol,
                    source="user",
                    skill="user_mention",
                    salience_boost=1.05,
                )
                recorded.append(ent)
                seen_ids.append(ent.entity_id)

        # Extract entities mentioned in the utterance with position-aware role & local polarity.
        low_text = text_to_scan.lower()
        is_symptom_stmt = bool(
            local_pol is not None
            and (
                re.search(r"\b(?:why\s+did|what\s+caused|how\s+(?:do|can)\s+i\s+fix|diagnose|root\s+cause)\b", low_text)
                or len(mentions) == 1
            )
        )
        for idx, (s, e, cid, surf) in enumerate(mentions):
            if cid in seen_ids:
                continue
            # Inspect local window around the mention for polarity.
            win_start = max(0, s - 28)
            win_end = min(len(text_to_scan), e + 32)
            mention_pol = _detect_local_polarity(text_to_scan[win_start:win_end])
            if mention_pol is None and len(mentions) == 1:
                mention_pol = local_pol

            role: EntityRole
            if is_symptom_stmt and idx == 0:
                role = "symptom"
            elif idx == 0:
                role = "subject" if len(mentions) > 1 else "topic"
            else:
                role = "object"

            ent = self._upsert_entity(
                cid,
                surface_form=surf,
                role=role,
                polarity=mention_pol,
                source="user",
                skill="user_mention",
                salience_boost=1.0,
            )
            recorded.append(ent)
            seen_ids.append(ent.entity_id)

        if recorded:
            self._active_concept = recorded[0].entity_id

        self._turn_log.append(
            {
                "turn": self._turn_index,
                "speaker": "user",
                "text": text_to_scan,
                "entities": [e.entity_id for e in recorded],
            }
        )
        return recorded

    def prepare_turn(
        self,
        user_text: str,
        *,
        known_concepts: Iterable[str] | None = None,
        kg_brain: ConnectedMontyBrain | None = None,
    ) -> ResolutionResult:
        """Resolve cross-turn references first, then observe the resolved user turn."""
        res = self.resolve_references(
            user_text, known_concepts=known_concepts, kg_brain=kg_brain
        )
        self.observe_user_turn(
            user_text,
            resolved_text=res.resolved_text,
            known_concepts=known_concepts,
            kg_brain=kg_brain,
        )
        return res

    def update_from_answer(
        self,
        *,
        skill: str,
        active_concept: str | None = None,
        entities: Sequence[dict[str, Any]] | None = None,
        result_data: dict[str, Any] | None = None,
        kg_brain: ConnectedMontyBrain | None = None,
    ) -> None:
        """Update short-term working memory with entities & structure from Monty's answer."""
        data = dict(result_data or {})
        self._last_skill = skill
        self._last_result = data

        # Explicit entity descriptors if caller passes them directly.
        if entities:
            for item in entities:
                eid = str(item.get("entity_id") or "").strip()
                if not eid:
                    continue
                self._upsert_entity(
                    eid,
                    surface_form=item.get("surface_form"),
                    role=item.get("role", "topic"),
                    polarity=item.get("polarity"),
                    source="monty",
                    skill=skill,
                    salience_boost=float(item.get("salience_boost", 1.15)),
                    opposites=item.get("opposites"),
                )

        # Skill-specific structured ingestion.
        if skill == "root_cause_diagnosis":
            tgt = data.get("target_concept")
            obs_dir_raw = data.get("observed_direction")
            obs_pol = (
                int(obs_dir_raw)
                if isinstance(obs_dir_raw, int)
                else (-1 if str(obs_dir_raw).lower().startswith("dec") else 1)
            )
            self._last_result["observed_direction"] = obs_pol
            if tgt:
                self._upsert_entity(
                    str(tgt),
                    role="symptom",
                    polarity=obs_pol,
                    source="monty",
                    skill=skill,
                    salience_boost=1.20,
                )
            roots = data.get("root_levers") or []
            root_ids: list[tuple[str, int]] = []
            for idx, r in enumerate(roots[:4]):
                cid = str(r.get("cause_concept") or "")
                if not cid:
                    continue
                fix_pol = int(r.get("remediation_polarity", 1))
                path_pol = int(r.get("path_polarity", 1))
                self._upsert_entity(
                    cid,
                    role="root_lever",
                    polarity=fix_pol,
                    source="monty",
                    skill=skill,
                    salience_boost=1.35 if idx == 0 else 1.18,
                )
                root_ids.append((cid, path_pol))
            # If two root levers have opposite path polarities on the same target, link as competing peers!
            if len(root_ids) >= 2 and root_ids[0][1] == -root_ids[1][1]:
                self._link_opposites(root_ids[0][0], root_ids[1][0])
                if tgt:
                    self._competing_target = str(tgt)
            if roots and roots[0].get("cause_concept"):
                self._active_concept = _slugify(str(roots[0]["cause_concept"]))
            elif tgt:
                self._active_concept = _slugify(str(tgt))

        elif skill == "competing_causes":
            tgt = data.get("target_concept")
            if tgt:
                self._competing_target = _slugify(str(tgt))
                self._upsert_entity(
                    str(tgt),
                    role="target",
                    polarity=None,
                    source="monty",
                    skill=skill,
                    salience_boost=1.18,
                )
            contribs = data.get("contributions") or []
            cause_ids: list[str] = []
            for idx, c in enumerate(contribs):
                cid = str(c.get("cause") or "")
                if not cid:
                    continue
                push_pol = -1 if str(c.get("push", "")).lower().startswith("dec") else 1
                self._upsert_entity(
                    cid,
                    role="competing_cause",
                    polarity=push_pol,
                    source="monty",
                    skill=skill,
                    salience_boost=1.30 if idx == 0 else 1.25,
                )
                cause_ids.append(_slugify(cid))
            if len(cause_ids) >= 2:
                self._link_opposites(cause_ids[0], cause_ids[1])
            if tgt:
                self._active_concept = _slugify(str(tgt))
            elif cause_ids:
                self._active_concept = cause_ids[0]

        elif skill == "structural_analogy":
            ans = data.get("answer")
            aln = data.get("alignment") or {}
            src_root = data.get("a") or aln.get("source_root")
            src_q = data.get("query_node") or data.get("b")
            tgt_root = data.get("c") or aln.get("target_root")
            for cid, r_role, boost in (
                (src_root, "analogy_source", 0.95),
                (src_q, "analogy_source", 1.00),
                (tgt_root, "topic", 1.10),
            ):
                if cid:
                    self._upsert_entity(
                        str(cid),
                        role=r_role,
                        source="monty",
                        skill=skill,
                        salience_boost=boost,
                    )
            if ans:
                self._upsert_entity(
                    str(ans),
                    role="analogy_answer",
                    source="monty",
                    skill=skill,
                    salience_boost=1.40,
                )
                self._active_concept = _slugify(str(ans))

        elif skill == "claim_verification":
            src = data.get("source")
            tgt = data.get("target")
            claimed_pol = data.get("claimed_polarity")
            if src:
                self._upsert_entity(
                    str(src),
                    role="cause",
                    polarity=int(claimed_pol) if claimed_pol in (-1, 1) else None,
                    source="monty",
                    skill=skill,
                    salience_boost=1.25,
                )
            if tgt:
                self._upsert_entity(
                    str(tgt),
                    role="target",
                    polarity=None,
                    source="monty",
                    skill=skill,
                    salience_boost=1.18,
                )
            if src:
                self._active_concept = _slugify(str(src))

        elif skill in {"multihop", "multihop_reason"}:
            src = data.get("start_concept")
            tgt = data.get("target_concept")
            net_pol = data.get("net_polarity")
            if src:
                self._upsert_entity(
                    str(src),
                    role="cause",
                    polarity=-1 if data.get("start_polarity") == -1 else 1,
                    source="monty",
                    skill=skill,
                    salience_boost=1.15,
                )
            if tgt:
                self._upsert_entity(
                    str(tgt),
                    role="target",
                    polarity=int(net_pol) if net_pol in (-1, 1) else None,
                    source="monty",
                    skill=skill,
                    salience_boost=1.30,
                )
                self._active_concept = _slugify(str(tgt))

        elif skill == "socratic_clarify":
            top = data.get("top")
            sec = data.get("second")
            if top:
                self._upsert_entity(str(top), role="topic", source="monty", skill=skill, salience_boost=1.25)
            if sec:
                self._upsert_entity(str(sec), role="topic", source="monty", skill=skill, salience_boost=1.20)
            if top and sec:
                self._link_opposites(str(top), str(sec))

        elif active_concept or data.get("concept_id"):
            cid = str(active_concept or data.get("concept_id"))
            self._upsert_entity(
                cid,
                role="topic",
                source="monty",
                skill=skill,
                salience_boost=1.25,
            )
            self._active_concept = _slugify(cid)

        # Explicit active_concept override if caller passed one.
        if active_concept:
            ac_slug = _slugify(active_concept)
            if ac_slug not in self._entities:
                self._upsert_entity(
                    ac_slug,
                    role="topic",
                    source="monty",
                    skill=skill,
                    salience_boost=1.20,
                )
            self._active_concept = ac_slug

        # Auto-discover KG opposite-polarity sibling for the active concept if available.
        if kg_brain is not None and self._active_concept:
            opp_id, _ = self.get_opposite_entity(self._active_concept, kg_brain=kg_brain)
            if opp_id and opp_id in self._entities:
                self._link_opposites(self._active_concept, opp_id)

        self._turn_log.append(
            {
                "turn": self._turn_index,
                "speaker": "monty",
                "skill": skill,
                "active_concept": self._active_concept,
            }
        )

    def snapshot(self) -> dict[str, Any]:
        """Return a JSON-serializable Glass-Box snapshot of current working memory."""
        return {
            "turn_index": self._turn_index,
            "active_concept": self._active_concept,
            "last_skill": self._last_skill,
            "competing_pair": list(self._competing_pair) if self._competing_pair else None,
            "competing_target": self._competing_target,
            "entities": [e.to_dict() for e in self.entities],
        }

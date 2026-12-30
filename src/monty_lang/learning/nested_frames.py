"""Unlock 1: Nested EventFrames (Stage 4 Higher-Order Frame-to-Frame SDR Binding, 0 LLM).

Extends Monty's Stage 3 atomic EventFrames so an EventFrame can bind *other* EventFrames
as structured arguments via orthogonal 65,536-bit :class:`RolePermutationTable` channels:

- ``IF_THEN``:     ``IF [condition_frame] THEN [effect_frame] (UNLESS [guard_frame])``
- ``WHEN``:        ``[outer_frame] WHEN [condition_frame] (UNTIL [guard_frame])``
- ``BECAUSE``:     ``[effect_frame] BECAUSE [cause_frame]``
- ``CONTENT_THAT``: ``[agent, mental/speech_verb] THAT [content_frame]``
- ``ALTHOUGH``:    ``[outer_frame] ALTHOUGH [contrast_frame]``

Key Guarantees
--------------
- **Zero raw prose stored:** Only structured ``(action, agent, patient, oblique, polarity)``
  clause bindings and their 65,536-bit permuted SDRs are persisted in ``CorticalStore`` meta
  (``nested_frames_v1``).
- **Invertible 65k-bit SDR composition:** Each nested proposition composes its constituent
  frame SDRs into orthogonal role channels (roles 10..17 of ``RolePermutationTable``) so
  any inner clause can be algebraically unbound and verified by SDR containment.
- **0-LLM inference:** Supports conditional forward-chaining (``A ⇒ B ⇒ C``), ``UNLESS``
  inhibitor gating, ``UNTIL`` termination extraction, and epistemic ``THAT`` content unbinding.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

from monty_lang.learning.cortical_reader import (
    ROLE_ID_ACTION,
    ROLE_ID_AGENT,
    ROLE_ID_OBLIQUE,
    ROLE_ID_PATIENT,
    ROLE_ID_POLARITY,
    CorticalGrammarModel,
    CorticalReadingSession,
    _simple_stem,
    encode_phrase_sdr,
)
from monty_lang.storage.role_binding import DEFAULT_SDR_BITS, RolePermutationTable

# Higher-order Frame-to-Frame orthogonal permutation channels (roles 10..17 out of 256!)
ROLE_ID_FRAME_OUTER = 10
ROLE_ID_FRAME_CONDITION = 11
ROLE_ID_FRAME_EFFECT = 12
ROLE_ID_FRAME_CONTENT = 13
ROLE_ID_FRAME_UNTIL = 14
ROLE_ID_FRAME_UNLESS = 15
ROLE_ID_FRAME_CAUSE = 16
ROLE_ID_FRAME_CONTRAST = 17

FrameRelation = Literal[
    "IF_THEN",
    "WHEN",
    "BECAUSE",
    "CONTENT_THAT",
    "ALTHOUGH",
]

_REL_TO_INNER_ROLE: dict[FrameRelation, int] = {
    "IF_THEN": ROLE_ID_FRAME_EFFECT,
    "WHEN": ROLE_ID_FRAME_CONDITION,
    "BECAUSE": ROLE_ID_FRAME_CAUSE,
    "CONTENT_THAT": ROLE_ID_FRAME_CONTENT,
    "ALTHOUGH": ROLE_ID_FRAME_CONTRAST,
}

# Canonical epistemic & speech-report verbs taking a finite "that" complement clause
EPISTEMIC_THAT_VERBS_PATTERN = (
    r"prove[ds]?|believe[ds]?|show(?:ed|s|n)?|know[ns]?|knew|state[ds]?|"
    r"claim(?:ed|s)?|discover(?:ed|s)?|mean[st]?|predict(?:ed|s)?|"
    r"propose[ds]?|hypothesize[ds]?|suggest(?:ed|s)?|argue[ds]?|"
    r"observe[ds]?|theorize[ds]?|conclude[ds]?|demonstrate[ds]?|"
    r"warn(?:ed|s)?|report(?:ed|s)?"
)
EPISTEMIC_THAT_QUERY_VERBS_PATTERN = (
    r"prove|believe|show|know|state|claim|discover|predict|mean|"
    r"propose|hypothesize|suggest|argue|observe|theorize|conclude|"
    r"demonstrate|warn|report"
)

_STOP_STEMS: frozenset[str] = frozenset(
    {
        "the", "a", "an", "to", "of", "in", "on", "at", "by", "for", "with", "that",
        "is", "are", "was", "were", "be", "been", "do", "does", "did", "what", "who",
        "when", "where", "why", "how", "if", "then", "until", "unless", "and", "or",
        "happen", "occur", "it", "its", "this", "these", "those",
    }
)


def _clean_phrase(txt: str) -> str:
    s = re.sub(r"\s+", " ", txt.strip().strip(".,;:!?\"'()"))
    return s


def _phrase_stems(txt: str) -> set[str]:
    words = re.findall(r"[a-zA-Z0-9]+", txt.lower())
    return {_simple_stem(w) for w in words if len(w) >= 2 and _simple_stem(w) not in _STOP_STEMS}


@dataclass(frozen=True)
class AtomicClause:
    """Structured Stage 3 clause (zero raw prose) serving as a node inside a NestedProposition."""

    action: str
    agent: str = ""
    patient: str = ""
    oblique: str = ""
    polarity: int = 1  # +1 affirmed, -1 negated

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "agent": self.agent,
            "patient": self.patient,
            "oblique": self.oblique,
            "polarity": self.polarity,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> AtomicClause:
        return cls(
            action=str(d.get("action", "")),
            agent=str(d.get("agent", "")),
            patient=str(d.get("patient", "")),
            oblique=str(d.get("oblique", "")),
            polarity=-1 if int(d.get("polarity", 1)) < 0 else 1,
        )

    def render(self) -> str:
        """Compact structured surface realization (no raw prose stored)."""
        neg = "not " if self.polarity < 0 else ""
        parts = [p for p in (self.agent, f"{neg}{self.action}".strip(), self.patient, self.oblique) if p]
        return " ".join(parts)

    def content_stems(self) -> set[str]:
        return _phrase_stems(f"{self.agent} {self.action} {self.patient} {self.oblique}")

    def encode_sdr(self, role_table: RolePermutationTable) -> npt.NDArray[np.uint16]:
        """Bind this atomic clause into a 65,536-bit role-permuted SDR."""
        sdr_bits = role_table.sdr_bits
        fillers: list[tuple[int, npt.NDArray[np.uint16]]] = [
            (ROLE_ID_ACTION, encode_phrase_sdr(self.action or "event", sdr_bits=sdr_bits)),
            (
                ROLE_ID_POLARITY,
                encode_phrase_sdr("AFFIRMED" if self.polarity > 0 else "NEGATED", sdr_bits=sdr_bits),
            ),
        ]
        if self.agent:
            fillers.append((ROLE_ID_AGENT, encode_phrase_sdr(self.agent, sdr_bits=sdr_bits)))
        if self.patient:
            fillers.append((ROLE_ID_PATIENT, encode_phrase_sdr(self.patient, sdr_bits=sdr_bits)))
        if self.oblique:
            fillers.append((ROLE_ID_OBLIQUE, encode_phrase_sdr(self.oblique, sdr_bits=sdr_bits)))
        return role_table.compose_event_sdr(fillers)


@dataclass
class NestedProposition:
    """Stage 4 Frame-to-Frame higher-order proposition (e.g. IF-THEN-UNLESS, WHEN-UNTIL, THAT)."""

    prop_id: str
    relation: FrameRelation
    primary: AtomicClause  # Condition (for IF_THEN) or Outer/Effect (for WHEN/BECAUSE/CONTENT_THAT/ALTHOUGH)
    secondary: AtomicClause  # Effect (for IF_THEN) or Condition/Cause/Content/Contrast
    guard_kind: Literal["", "UNTIL", "UNLESS"] = ""
    guard: AtomicClause | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "prop_id": self.prop_id,
            "relation": self.relation,
            "primary": self.primary.to_dict(),
            "secondary": self.secondary.to_dict(),
            "guard_kind": self.guard_kind,
            "guard": self.guard.to_dict() if self.guard is not None else None,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> NestedProposition:
        return cls(
            prop_id=str(d["prop_id"]),
            relation=d["relation"],
            primary=AtomicClause.from_dict(d["primary"]),
            secondary=AtomicClause.from_dict(d["secondary"]),
            guard_kind=d.get("guard_kind") or "",
            guard=AtomicClause.from_dict(d["guard"]) if d.get("guard") else None,
        )

    def compose_nested_sdr(self, role_table: RolePermutationTable) -> npt.NDArray[np.uint16]:
        """Recursively bind constituent clause SDRs into higher-order orthogonal channels."""
        p_sdr = self.primary.encode_sdr(role_table)
        s_sdr = self.secondary.encode_sdr(role_table)
        p_role = ROLE_ID_FRAME_CONDITION if self.relation == "IF_THEN" else ROLE_ID_FRAME_OUTER
        s_role = _REL_TO_INNER_ROLE[self.relation]
        pairs: list[tuple[int, npt.NDArray[np.uint16]]] = [
            (p_role, p_sdr),
            (s_role, s_sdr),
        ]
        if self.guard is not None and self.guard_kind:
            g_role = ROLE_ID_FRAME_UNTIL if self.guard_kind == "UNTIL" else ROLE_ID_FRAME_UNLESS
            pairs.append((g_role, self.guard.encode_sdr(role_table)))
        return role_table.compose_event_sdr(pairs)

    def verify_sdr_unbinding(self, role_table: RolePermutationTable) -> dict[str, float]:
        """Algebraically unbind each nested clause SDR and return exact containment scores."""
        comp = self.compose_nested_sdr(role_table)
        p_role = ROLE_ID_FRAME_CONDITION if self.relation == "IF_THEN" else ROLE_ID_FRAME_OUTER
        s_role = _REL_TO_INNER_ROLE[self.relation]
        p_sdr = self.primary.encode_sdr(role_table)
        s_sdr = self.secondary.encode_sdr(role_table)
        out = {
            "primary_containment": round(
                role_table.containment(p_sdr, role_table.unbind(p_role, comp)), 4
            ),
            "secondary_containment": round(
                role_table.containment(s_sdr, role_table.unbind(s_role, comp)), 4
            ),
        }
        if self.guard is not None and self.guard_kind:
            g_role = ROLE_ID_FRAME_UNTIL if self.guard_kind == "UNTIL" else ROLE_ID_FRAME_UNLESS
            g_sdr = self.guard.encode_sdr(role_table)
            out["guard_containment"] = round(
                role_table.containment(g_sdr, role_table.unbind(g_role, comp)), 4
            )
        return out

    def render(self) -> str:
        if self.relation == "IF_THEN":
            base = f"IF [{self.primary.render()}] THEN [{self.secondary.render()}]"
        elif self.relation == "WHEN":
            base = f"[{self.primary.render()}] WHEN [{self.secondary.render()}]"
        elif self.relation == "BECAUSE":
            base = f"[{self.primary.render()}] BECAUSE [{self.secondary.render()}]"
        elif self.relation == "CONTENT_THAT":
            base = f"[{self.primary.render()}] THAT [{self.secondary.render()}]"
        else:
            base = f"[{self.primary.render()}] ALTHOUGH [{self.secondary.render()}]"
        if self.guard is not None and self.guard_kind:
            base += f" {self.guard_kind} [{self.guard.render()}]"
        return base


# ---------------------------------------------------------------------------
# 1. Zero-LLM Clause Parsing via Round-2 Wernicke
# ---------------------------------------------------------------------------


def _parse_single_clause(
    clause_text: str,
    grammar: CorticalGrammarModel | None,
) -> AtomicClause:
    """Parse one English clause into a structured :class:`AtomicClause` (0 LLM)."""
    clean = _clean_phrase(clause_text)
    if not clean:
        return AtomicClause(action="")

    # Detect explicit negation cleanly
    low = clean.lower()
    negated = bool(re.search(r"\b(?:not|never|no\s+longer|doesn't|don't|didn't|cannot|can't)\b", low))

    if grammar is not None:
        rs = CorticalReadingSession(grammar)
        evs = rs.read_passage(clean + ".")
        if evs:
            # Prefer non-copula clause if multiple extracted, else first
            chosen = next((e for e in evs if e.action_stem and e.action_stem != "be"), evs[0])
            obl_str = " ".join(f"{p} {sp}".strip() for p, sp in chosen.obliques[:2]).strip()
            ag = _clean_phrase(chosen.agent)
            pt = _clean_phrase(chosen.patient)
            act = _simple_stem(chosen.action_stem or "")
            if act and (ag or pt):
                return AtomicClause(
                    action=act,
                    agent=ag,
                    patient=pt,
                    oblique=obl_str,
                    polarity=-1 if (getattr(chosen, "polarity", 1) < 0 or negated) else 1,
                )

    # Lightweight SVO / SV fallback when Wernicke skips bare present-tense 3rd-person singulars
    # (e.g. "pressure rises", "temperature increases", "valve opens", "prices rise")
    toks = re.findall(r"[A-Za-z0-9'-]+", clean)
    toks_no_neg = [t for t in toks if t.lower() not in {"not", "never", "does", "do", "did"}]
    if len(toks_no_neg) == 2:
        return AtomicClause(
            action=_simple_stem(toks_no_neg[1]),
            agent=toks_no_neg[0],
            polarity=-1 if negated else 1,
        )
    if len(toks_no_neg) >= 3:
        # Look for a middle verb (ends with s/ed/es or common verb stems)
        verb_idx = 1
        for i in range(1, len(toks_no_neg)):
            tl = toks_no_neg[i].lower()
            if (
                i == len(toks_no_neg) - 1
                and len(toks_no_neg) <= 4
                and toks_no_neg[0].lower() in {"the", "a", "an", "higher", "lower"}
            ):
                # Intransitive: "the valve opens" / "a base case stops"
                verb_idx = i
                break
            if tl in {
                "increases", "increase", "decreases", "decrease", "rises", "rise",
                "falls", "fall", "drops", "drop", "stops", "stop", "opens", "open",
                "closes", "close", "calls", "call", "orbits", "orbit", "proved", "prove",
                "proposed", "propose", "proposes", "hypothesized", "hypothesize",
                "suggested", "suggest", "argued", "argue", "observed", "observe",
                "theorized", "theorize", "concluded", "conclude", "demonstrated", "demonstrate",
                "believes", "believe", "showed", "show", "causes", "cause", "reduces",
                "reduce", "raises", "raise", "happens", "happen", "occurs", "occur",
                "executes", "execute", "prevents", "prevent", "triggers", "trigger",
            }:
                verb_idx = i
                break
        ag = " ".join(toks_no_neg[:verb_idx]).strip()
        act = _simple_stem(toks_no_neg[verb_idx])
        pt = " ".join(toks_no_neg[verb_idx + 1 :]).strip()
        return AtomicClause(action=act, agent=ag, patient=pt, polarity=-1 if negated else 1)

    return AtomicClause(action=_simple_stem(clean), polarity=-1 if negated else 1)


def extract_nested_propositions(
    text: str,
    *,
    grammar: CorticalGrammarModel | None = None,
) -> list[NestedProposition]:
    """Extract Stage 4 Frame-to-Frame :class:`NestedProposition`s from English text (0 LLM)."""
    body = re.sub(
        r"^\s*(?:please\s+)?(?:remember|learn|note)\s+(?:that\s+)?",
        "",
        text.strip(),
        flags=re.IGNORECASE,
    ).strip()
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", body) if s.strip()]
    out: list[NestedProposition] = []

    for sent in sentences:
        s_clean = sent.strip().rstrip(".!?")
        if not s_clean:
            continue

        # Peel trailing guard clause ("... unless <G>" or "... until <G>") first!
        guard_kind: Literal["", "UNTIL", "UNLESS"] = ""
        guard_clause: AtomicClause | None = None
        m_guard = re.search(r"\s+(unless|until)\s+(.+)$", s_clean, flags=re.IGNORECASE)
        core = s_clean
        if m_guard:
            g_word = m_guard.group(1).upper()
            guard_kind = "UNLESS" if g_word == "UNLESS" else "UNTIL"
            guard_clause = _parse_single_clause(m_guard.group(2), grammar)
            core = s_clean[: m_guard.start()].strip().rstrip(",")

        # 1. IF <cond> [,] [then] <effect>
        m_if = re.match(
            r"^if\s+(.+?)(?:,\s*(?:then\s+)?|\s+then\s+)(.+)$",
            core,
            flags=re.IGNORECASE,
        )
        if m_if:
            p = _parse_single_clause(m_if.group(1), grammar)
            s = _parse_single_clause(m_if.group(2), grammar)
            if p.action and s.action:
                pid = f"if_{p.agent}_{p.action}_then_{s.agent}_{s.action}".lower().replace(" ", "_")[:64]
                out.append(NestedProposition(pid, "IF_THEN", p, s, guard_kind, guard_clause))
                continue

        # 2. <outer> when <cond>
        m_when = re.match(r"^(.+?)\s+when\s+(.+)$", core, flags=re.IGNORECASE)
        if m_when:
            p = _parse_single_clause(m_when.group(1), grammar)
            s = _parse_single_clause(m_when.group(2), grammar)
            if p.action and s.action:
                pid = f"when_{p.agent}_{p.action}_{s.action}".lower().replace(" ", "_")[:64]
                out.append(NestedProposition(pid, "WHEN", p, s, guard_kind, guard_clause))
                continue

        # 3. <effect> because <cause>
        m_bec = re.match(r"^(.+?)\s+because\s+(.+)$", core, flags=re.IGNORECASE)
        if m_bec:
            p = _parse_single_clause(m_bec.group(1), grammar)
            s = _parse_single_clause(m_bec.group(2), grammar)
            if p.action and s.action:
                pid = f"because_{p.agent}_{p.action}_{s.action}".lower().replace(" ", "_")[:64]
                out.append(NestedProposition(pid, "BECAUSE", p, s, guard_kind, guard_clause))
                continue

        # 4. Although <contrast>, <outer>  OR  <outer> although <contrast>
        m_alth = re.match(r"^although\s+(.+?),\s*(.+)$", core, flags=re.IGNORECASE)
        if m_alth:
            s = _parse_single_clause(m_alth.group(1), grammar)
            p = _parse_single_clause(m_alth.group(2), grammar)
            if p.action and s.action:
                pid = f"although_{p.agent}_{p.action}_{s.action}".lower().replace(" ", "_")[:64]
                out.append(NestedProposition(pid, "ALTHOUGH", p, s, guard_kind, guard_clause))
                continue

        # 5. Epistemic / Speech Complement: "<Agent> <proved/proposed/believes/showed/...> that <Content>"
        m_that = re.match(
            rf"^(.+?\b(?:{EPISTEMIC_THAT_VERBS_PATTERN}))\s+that\s+(.+)$",
            core,
            flags=re.IGNORECASE,
        )
        if m_that:
            p = _parse_single_clause(m_that.group(1), grammar)
            s = _parse_single_clause(m_that.group(2), grammar)
            if p.action and s.action:
                pid = f"that_{p.agent}_{p.action}_{s.action}".lower().replace(" ", "_")[:64]
                out.append(NestedProposition(pid, "CONTENT_THAT", p, s, guard_kind, guard_clause))
                continue

    return out


# ---------------------------------------------------------------------------
# 2. NestedPropositionStore: Persistence + 0-LLM Forward Chaining & Unbinding
# ---------------------------------------------------------------------------


def _clause_match_score(a: AtomicClause, b: AtomicClause) -> float:
    """Overlap similarity between two structured clauses (0 raw prose)."""
    sa = a.content_stems()
    sb = b.content_stems()
    if not sa or not sb:
        return 0.0
    inter = len(sa & sb)
    if inter == 0:
        return 0.0
    # Require action stem agreement or strong entity+action overlap
    act_match = _simple_stem(a.action) == _simple_stem(b.action)
    base = inter / min(len(sa), len(sb))
    return base * (1.0 if act_match else 0.72) * (1.0 if a.polarity == b.polarity else -0.5)


_DEFAULT_ROLE_TABLE: RolePermutationTable | None = None


def _get_default_role_table() -> RolePermutationTable:
    global _DEFAULT_ROLE_TABLE
    if _DEFAULT_ROLE_TABLE is None:
        _DEFAULT_ROLE_TABLE = RolePermutationTable.in_memory(sdr_bits=DEFAULT_SDR_BITS)
    return _DEFAULT_ROLE_TABLE


class NestedPropositionStore:
    """Stores Stage 4 Frame-to-Frame propositions inside ``CorticalStore`` meta (0 LLM, 0 SQLite)."""

    META_KEY = "nested_frames_v1"

    def __init__(
        self,
        propositions: list[NestedProposition] | None = None,
        *,
        role_table: RolePermutationTable | None = None,
    ) -> None:
        self.propositions: list[NestedProposition] = list(propositions or [])
        self._role_table: RolePermutationTable | None = role_table

    @property
    def role_table(self) -> RolePermutationTable:
        if self._role_table is None:
            self._role_table = _get_default_role_table()
        return self._role_table

    def add(self, props: list[NestedProposition]) -> int:
        existing_ids = {p.prop_id for p in self.propositions}
        added = 0
        for p in props:
            if p.prop_id not in existing_ids:
                self.propositions.append(p)
                existing_ids.add(p.prop_id)
                added += 1
        return added

    def save_to_store(self, store: Any) -> None:
        store.set_meta(self.META_KEY, [p.to_dict() for p in self.propositions])

    @classmethod
    def from_store(cls, store: Any) -> NestedPropositionStore:
        raw = store.get_meta(cls.META_KEY, None)
        if not isinstance(raw, list):
            return cls()
        props = [NestedProposition.from_dict(d) for d in raw if isinstance(d, dict)]
        return cls(props)

    def forward_chain_if(
        self,
        condition_text: str,
        *,
        start_clause: AtomicClause | None = None,
        active_context_text: str = "",
        grammar: CorticalGrammarModel | None = None,
        max_hops: int = 4,
    ) -> dict[str, Any]:
        """Forward-chain across ``IF_THEN`` propositions with ``UNLESS`` inhibitor gating (0 LLM)."""
        cond_clause = start_clause if start_clause is not None else _parse_single_clause(condition_text, grammar)
        ctx_clause = _parse_single_clause(active_context_text, grammar) if active_context_text else None
        if_props = [p for p in self.propositions if p.relation == "IF_THEN"]

        chain: list[dict[str, Any]] = []
        used_ids: set[str] = set()
        current = cond_clause
        blocked_by: str | None = None

        for _hop in range(max_hops):
            best_p: NestedProposition | None = None
            best_sc = 0.0
            for p in if_props:
                if p.prop_id in used_ids:
                    continue
                sc = _clause_match_score(current, p.primary)
                if sc > best_sc:
                    best_sc = sc
                    best_p = p
            if best_p is None or best_sc < 0.55:
                break
            used_ids.add(best_p.prop_id)

            # Check UNLESS inhibitor against active context!
            suppressed = False
            if (
                best_p.guard_kind == "UNLESS"
                and best_p.guard is not None
                and ctx_clause is not None
                and _clause_match_score(ctx_clause, best_p.guard) >= 0.55
            ):
                suppressed = True
                blocked_by = best_p.guard.render()

            chain.append(
                {
                    "prop_id": best_p.prop_id,
                    "condition": best_p.primary.render(),
                    "effect": best_p.secondary.render(),
                    "unless": best_p.guard.render() if (best_p.guard and best_p.guard_kind == "UNLESS") else None,
                    "suppressed": suppressed,
                    "match_score": round(best_sc, 3),
                    "sdr_unbinding": best_p.verify_sdr_unbinding(self.role_table),
                }
            )
            if suppressed:
                break
            current = best_p.secondary

        return {
            "found": bool(chain),
            "query_condition": cond_clause.render(),
            "suppressed": blocked_by is not None,
            "blocked_by": blocked_by,
            "final_effect": None if (not chain or blocked_by is not None) else chain[-1]["effect"],
            "hops": len(chain),
            "chain": chain,
        }

    def query_epistemic_content(
        self,
        agent_or_query: str,
        *,
        action_hint: str = "",
    ) -> dict[str, Any] | None:
        """Unbind ``CONTENT_THAT`` proposition for an agent/verb (e.g. 'What did Galileo prove?')."""
        q_stems = _phrase_stems(agent_or_query)
        act_stem = _simple_stem(action_hint) if action_hint else ""
        best: tuple[float, NestedProposition] | None = None
        for p in self.propositions:
            if p.relation != "CONTENT_THAT":
                continue
            p_stems = p.primary.content_stems()
            overlap = len(q_stems & p_stems)
            if overlap == 0:
                continue
            sc = overlap / max(1, len(p_stems))
            if act_stem and _simple_stem(p.primary.action) == act_stem:
                sc += 0.5
            if best is None or sc > best[0]:
                best = (sc, p)
        if best is None or best[0] < 0.45:
            return None
        sc, prop = best
        return {
            "found": True,
            "prop_id": prop.prop_id,
            "outer": prop.primary.render(),
            "content": prop.secondary.render(),
            "score": round(sc, 3),
            "sdr_unbinding": prop.verify_sdr_unbinding(self.role_table),
        }

    def query_when_until(self, topic_query: str) -> dict[str, Any] | None:
        """Unbind ``WHEN`` condition and optional ``UNTIL`` terminator (e.g. 'recursion')."""
        q_stems = _phrase_stems(topic_query)
        best: tuple[float, NestedProposition] | None = None
        for p in self.propositions:
            if p.relation not in ("WHEN", "BECAUSE"):
                continue
            p_stems = p.primary.content_stems()
            overlap = len(q_stems & p_stems)
            if overlap == 0:
                continue
            sc = overlap / max(1, len(p_stems))
            if best is None or sc > best[0]:
                best = (sc, p)
        if best is None or best[0] < 0.4:
            return None
        sc, prop = best
        return {
            "found": True,
            "prop_id": prop.prop_id,
            "relation": prop.relation,
            "outer": prop.primary.render(),
            "inner": prop.secondary.render(),
            "guard_kind": prop.guard_kind or None,
            "guard": prop.guard.render() if prop.guard else None,
            "score": round(sc, 3),
            "sdr_unbinding": prop.verify_sdr_unbinding(self.role_table),
        }

    def find_propositions_for_concept(self, label: str) -> list[NestedProposition]:
        """Return Stage 4 propositions whose primary (topic/agent) clause mentions ``label``."""
        q_stems = _phrase_stems(label.replace("_", " "))
        if not q_stems:
            return []
        matches: list[NestedProposition] = []
        for p in self.propositions:
            p_stems = p.primary.content_stems()
            if q_stems & p_stems:
                matches.append(p)
        return matches

    def compare_propositions(
        self,
        label_a: str,
        label_b: str,
        *,
        grammar: CorticalGrammarModel | None = None,
    ) -> dict[str, Any]:
        """Intersect Stage 4 propositions for two concepts (0 LLM, 65k-bit SDR unbinding).

        Discovers three distinct higher-order relationships:
        1. ``shared_inner_content``: Two agents/perspectives bound to the *same* inner
           proposition (e.g. ``Copernicus proposed THAT [Earth orbit the Sun]`` vs
           ``Galileo proved THAT [Earth orbit the Sun]``) verified by 65k-bit SDR containment.
        2. ``structural_analogies``: Cross-domain Gentner structure-mapping between two
           propositions sharing an identical relational skeleton (e.g. both ``WHEN + UNTIL``),
           explicitly aligning trigger/terminator/condition/inhibitor roles.
        3. ``causal_chain``: A directed multi-hop ``IF_THEN`` chain connecting ``label_a``
           to ``label_b`` (or ``label_b`` to ``label_a``).
        """
        props_a = self.find_propositions_for_concept(label_a)
        props_b = self.find_propositions_for_concept(label_b)
        rt = self.role_table

        shared_inner: list[dict[str, Any]] = []
        structural_analogies: list[dict[str, Any]] = []
        seen_shared_pairs: set[tuple[str, str]] = set()

        for pa in props_a:
            for pb in props_b:
                if pa.prop_id == pb.prop_id:
                    continue
                pair_key = (pa.prop_id, pb.prop_id)
                if pair_key in seen_shared_pairs:
                    continue

                # 1. Shared inner proposition (same object/claim viewed from two angles!)
                if pa.relation == pb.relation == "CONTENT_THAT":
                    sdr_a = pa.secondary.encode_sdr(rt)
                    sdr_b = pb.secondary.encode_sdr(rt)
                    sdr_sim = min(
                        rt.containment(sdr_a, sdr_b),
                        rt.containment(sdr_b, sdr_a),
                    )
                    stem_sim = _clause_match_score(pa.secondary, pb.secondary)
                    if sdr_sim >= 0.65 or stem_sim >= 0.70:
                        seen_shared_pairs.add(pair_key)
                        shared_inner.append(
                            {
                                "relation": pa.relation,
                                "prop_a": pa.render(),
                                "prop_b": pb.render(),
                                "shared_clause": pa.secondary.render(),
                                "agent_a": pa.primary.agent or label_a,
                                "agent_b": pb.primary.agent or label_b,
                                "action_a": pa.primary.action,
                                "action_b": pb.primary.action,
                                "sdr_containment": round(float(sdr_sim), 4),
                                "stem_similarity": round(float(stem_sim), 3),
                            }
                        )
                        continue

                # 2. Cross-domain structural isomorphism (same relational skeleton across domains!)
                if (
                    pa.relation == pb.relation
                    and pa.guard_kind == pb.guard_kind
                    and pa.relation in ("WHEN", "IF_THEN", "BECAUSE", "ALTHOUGH")
                ):
                    # Ensure distinct inner content (cross-domain analogy, not identical rule)
                    inner_sim = _clause_match_score(pa.secondary, pb.secondary)
                    if inner_sim >= 0.85:
                        continue
                    alignments: list[dict[str, str]] = []
                    if pa.relation == "WHEN":
                        alignments.append(
                            {"role": "trigger (WHEN)", "a": pa.secondary.render(), "b": pb.secondary.render()}
                        )
                    elif pa.relation == "IF_THEN":
                        alignments.append(
                            {"role": "condition (IF)", "a": pa.primary.render(), "b": pb.primary.render()}
                        )
                        alignments.append(
                            {"role": "effect (THEN)", "a": pa.secondary.render(), "b": pb.secondary.render()}
                        )
                    elif pa.relation == "BECAUSE":
                        alignments.append(
                            {"role": "cause (BECAUSE)", "a": pa.secondary.render(), "b": pb.secondary.render()}
                        )
                    elif pa.relation == "ALTHOUGH":
                        alignments.append(
                            {"role": "concession (ALTHOUGH)", "a": pa.secondary.render(), "b": pb.secondary.render()}
                        )
                    if pa.guard is not None and pb.guard is not None and pa.guard_kind:
                        g_role = (
                            "terminator (UNTIL)"
                            if pa.guard_kind == "UNTIL"
                            else "inhibitor (UNLESS)"
                        )
                        alignments.append(
                            {"role": g_role, "a": pa.guard.render(), "b": pb.guard.render()}
                        )
                    skeleton = f"{pa.relation}+{pa.guard_kind}" if pa.guard_kind else pa.relation
                    seen_shared_pairs.add(pair_key)
                    structural_analogies.append(
                        {
                            "skeleton": skeleton,
                            "prop_a": pa.render(),
                            "prop_b": pb.render(),
                            "role_alignments": alignments,
                        }
                    )

        # 3. Directed multi-hop IF_THEN chain connecting label_a -> label_b or label_b -> label_a
        causal_chain: dict[str, Any] | None = None
        if_props = [p for p in self.propositions if p.relation == "IF_THEN"]
        for src_lbl, dst_lbl in ((label_a, label_b), (label_b, label_a)):
            src_stems = _phrase_stems(src_lbl.replace("_", " "))
            dst_stems = _phrase_stems(dst_lbl.replace("_", " "))
            if not src_stems or not dst_stems:
                continue
            # Find IF_THEN entry propositions whose condition matches src_lbl
            seed_props = [
                p
                for p in if_props
                if len(src_stems & p.primary.content_stems()) / len(src_stems) >= 0.5
            ]
            for seed in seed_props:
                ch = self.forward_chain_if(
                    "",
                    start_clause=seed.primary,
                    grammar=grammar,
                    max_hops=5,
                )
                if not ch["found"]:
                    continue
                matched_idx: int | None = None
                for idx, step in enumerate(ch["chain"]):
                    eff_stems = _phrase_stems(step["effect"])
                    if len(dst_stems & eff_stems) / len(dst_stems) >= 0.5:
                        matched_idx = idx
                        break
                if matched_idx is not None:
                    trimmed = ch["chain"][: matched_idx + 1]
                    causal_chain = {
                        "direction": f"{src_lbl} -> {dst_lbl}",
                        "hops": len(trimmed),
                        "chain": trimmed,
                    }
                    break
            if causal_chain is not None:
                break

        return {
            "props_a": [p.render() for p in props_a],
            "props_b": [p.render() for p in props_b],
            "shared_inner_content": shared_inner,
            "structural_analogies": structural_analogies,
            "causal_chain": causal_chain,
        }

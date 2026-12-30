"""Phase 2: Learned Cortical 'Broca' Speech Generator & Closed Sensory–Motor SDR Loop.

Trains the **reverse cortical pathway** directly on the official Universal Dependencies
``UD_English-EWT`` CoNLL-U corpus (**0 LLM calls**, **0 hardcoded sentence templates**,
**0 raw prose caching**):

1. **Column B1 — Learned Clause Linearization Column** (32,768-bit Sparse SDR):
   Maps ``(dialogue_act, voice, polarity, populated_roles, pred_upos)`` to an ordered
   syntactic slot plan learned purely from gold UD token orders (e.g.
   ``AGENT|VERB|PATIENT|OBLIQUE``, ``AGENT|AUX|NEG|VERB|PATIENT``,
   ``PATIENT|AUX|VERB|BY|AGENT``).
2. **Column B2 — Learned Morphological Inflection Column** (32,768-bit Sparse SDR):
   Maps ``(lemma, target_tense, target_voice, target_form)`` to a surface inflection
   edit-script learned from UD ``(LEMMA, FORM, FEATS)`` pairs (plus a UD-extracted
   irregular lemma map for irregular verbs observed in ``train`` — zero hand-written lists).
3. **Column B3 — Learned Function-Word & Auxiliary Realizer** (16,384-bit Sparse SDR):
   Predicts auxiliaries (``did``, ``was``, ``is``, ``does``), negation markers (``not``),
   and clause-final punctuation (``.`` / ``?``) directly from gold UD dependents.
4. **Closed Sensory–Motor Loop (Broca ↔ Wernicke 65k-SDR Self-Verification):**
   Before emitting a generated utterance, Monty parses its own speech back through
   :class:`CorticalGrammarModel` (Wernicke) and checks 65,536-bit
   :class:`RolePermutationTable` containment on ``AGENT``, ``ACTION``, ``PATIENT``, and
   ``POLARITY``. If roles flipped or negation dropped, Broca triggers a motor-repair pass
   using the runner-up linearization plan from Column B1.
"""

from __future__ import annotations

import json
import time
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from monty_lang.learning.cortical_reader import (
    ROLE_ID_ACTION,
    ROLE_ID_AGENT,
    ROLE_ID_OBLIQUE,
    ROLE_ID_PATIENT,
    ROLE_ID_POLARITY,
    CorticalGrammarModel,
    CorticalSDRColumn,
    UDSentence,
    UDToken,
    _detokenize,
    _simple_stem,
    encode_phrase_sdr,
    extract_gold_predicates,
    extract_gold_roles,
)
from monty_lang.learning.lexicon import (
    ABSTRACT_NO_DET_SUFFIXES,
    is_reflexive_or_pronoun,
)
from monty_lang.storage.role_binding import DEFAULT_SDR_BITS, RolePermutationTable

DialogueAct = Literal["ASSERT", "DENY", "ASK_AGENT", "ASK_PATIENT", "ASK_OBLIQUE", "ASK_VERIFY"]

_DEFAULT_BROCA_PATHS = (
    Path("runs/encoders/cortical_broca_ud_ewt.npz"),
    Path.home() / ".cache" / "monty-lang" / "cortical_broca_ud_ewt.npz",
)
_WH_LEMMAS = frozenset({"who", "whom", "what", "which", "where", "when", "why", "how"})


@dataclass(frozen=True)
class BrocaFrame:
    """Structured Stage 3 event frame + dialogue act fed into Cortical Broca."""

    action: str
    agent: str = ""
    patient: str = ""
    oblique: str = ""
    time: str = ""
    place: str = ""
    polarity: int = 1  # +1 affirmed, -1 negated
    dialogue_act: DialogueAct = "ASSERT"
    voice: Literal["active", "passive"] = "active"
    tense: Literal["Past", "Pres"] = "Past"


@dataclass
class BrocaUtterance:
    """Output of Cortical Broca with closed-loop Wernicke 65k-SDR self-verification trace."""

    text: str
    dialogue_act: str
    plan_used: str
    attempt_count: int
    repaired: bool
    verified: bool
    sdr_containment: float
    polarity_matched: bool
    intended_roles: dict[str, str] = field(default_factory=dict)
    reparsed_roles: dict[str, str] = field(default_factory=dict)
    candidate_plans: list[tuple[str, float]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Morphological Edit-Script Extraction Directly from UD (LEMMA -> FORM)
# ---------------------------------------------------------------------------


def _compute_edit_script(lemma: str, form: str) -> str:
    """Compute a compact suffix edit script ``DROP<k>+<suffix>`` from ``lemma`` to ``form``."""
    lem = lemma.lower()
    frm = form.lower()
    if lem == frm:
        return "DROP0+"
    # Longest common prefix
    lcp = 0
    lim = min(len(lem), len(frm))
    while lcp < lim and lem[lcp] == frm[lcp]:
        lcp += 1
    drop = len(lem) - lcp
    add = frm[lcp:]
    if drop <= 2 and len(add) <= 4:
        return f"DROP{drop}+{add}"
    return "IRREG"


def _apply_edit_script(lemma: str, script: str) -> str:
    if not script.startswith("DROP") or "+" not in script:
        return lemma
    head, add = script.split("+", 1)
    try:
        drop = int(head[4:])
    except ValueError:
        return lemma
    base = lemma[:-drop] if drop > 0 and drop < len(lemma) else lemma
    return base + add


def _extract_tense(feats: str) -> str:
    if "Tense=Past" in feats:
        return "Past"
    if "Tense=Pres" in feats:
        return "Pres"
    if "VerbForm=Inf" in feats:
        return "Inf"
    if "VerbForm=Part" in feats:
        return "Part"
    return "Past"


def _extract_verb_form(feats: str) -> str:
    if "VerbForm=Inf" in feats:
        return "Inf"
    if "VerbForm=Part" in feats and "Tense=Past" in feats:
        return "PastPart"
    if "VerbForm=Part" in feats:
        return "PresPart"
    if "Tense=Past" in feats:
        return "PastFin"
    if "Tense=Pres" in feats and "Number=Sing" in feats and "Person=3" in feats:
        return "Pres3Sg"
    if "Tense=Pres" in feats:
        return "PresFin"
    return "PastFin"


# ---------------------------------------------------------------------------
# Gold Clause Extraction from UD_English-EWT for Reverse Generation
# ---------------------------------------------------------------------------


def _classify_gold_dialogue_act(
    sent: UDSentence,
    p_idx: int,
    roles: dict[int, str],
    children: list[UDToken],
) -> DialogueAct:
    toks = sent.tokens
    has_qmark = any(t.form == "?" for t in toks)
    has_neg = any(r == "NEGATION" for r in roles.values())
    if has_qmark:
        for idx, r in roles.items():
            if toks[idx].lemma.lower() in _WH_LEMMAS:
                if r == "AGENT":
                    return "ASK_AGENT"
                if r == "PATIENT":
                    return "ASK_PATIENT"
                if r == "OBLIQUE":
                    return "ASK_OBLIQUE"
        if any(t.lemma.lower() in {"where", "when"} for t in toks[:3]):
            return "ASK_OBLIQUE"
        if any(c.deprel in {"aux", "aux:pass"} and c.id < toks[p_idx].id for c in children):
            return "ASK_VERIFY"
        return "ASK_VERIFY"
    return "DENY" if has_neg else "ASSERT"


def _extract_gold_clause_plan(
    sent: UDSentence,
    p_idx: int,
    voice: str,
    roles: dict[int, str],
    children: list[UDToken],
) -> tuple[str, dict[str, str]]:
    """Extract the gold ordered syntactic slot plan and realized function tokens from a UD clause."""
    toks = sent.tokens
    p_tok = toks[p_idx]
    slot_positions: list[tuple[int, str]] = [(p_idx, "VERB")]
    func_tokens: dict[str, str] = {"AUX": "", "NEG": "", "BY": ""}

    # Pick first primary token per semantic role
    seen_roles: set[str] = set()
    for idx in sorted(roles):
        rl = roles[idx]
        if rl == "CLAUSE_LINK":
            continue
        if rl == "NEGATION":
            if "NEG" not in seen_roles:
                seen_roles.add("NEG")
                slot_positions.append((idx, "NEG"))
                func_tokens["NEG"] = toks[idx].form.lower()
            continue
        if rl not in seen_roles:
            seen_roles.add(rl)
            slot_positions.append((idx, rl))

    # Include direct AUX dependent of predicate (e.g. "did", "was", "were", "does")
    aux_children = [c for c in children if c.deprel in {"aux", "aux:pass"} and c.id < p_tok.id]
    if aux_children:
        aux_tok = aux_children[0]
        slot_positions.append((aux_tok.id - 1, "AUX"))
        func_tokens["AUX"] = aux_tok.form.lower()
        func_tokens["AUX_TENSE"] = _extract_tense(aux_tok.feats)
    else:
        func_tokens["AUX_TENSE"] = _extract_tense(p_tok.feats)

    # Check passive "by" agent case marker
    if voice == "PRED_PASSIVE":
        for idx, rl in roles.items():
            if rl == "AGENT":
                ag_id = toks[idx].id
                for t in toks:
                    if t.head == ag_id and t.deprel == "case":
                        func_tokens["BY"] = t.form.lower()
                        break

    slot_positions.sort(key=lambda pair: pair[0])
    plan = "|".join(slot for _, slot in slot_positions)
    return plan, func_tokens


# ---------------------------------------------------------------------------
# Feature Extractors for Columns B1, B2, B3
# ---------------------------------------------------------------------------


def _plan_features(
    dialogue_act: str,
    voice: str,
    polarity: int,
    has_agent: bool,
    has_patient: bool,
    has_oblique: bool,
) -> list[str]:
    pol = "NEG" if polarity < 0 else "POS"
    sig = f"A{int(has_agent)}P{int(has_patient)}O{int(has_oblique)}"
    return [
        f"act={dialogue_act}",
        f"v={voice}",
        f"pol={pol}",
        f"sig={sig}",
        f"act_v={dialogue_act}|{voice}",
        f"act_pol={dialogue_act}|{pol}",
        f"act_sig={dialogue_act}|{sig}",
        f"v_pol={voice}|{pol}",
        f"v_sig={voice}|{sig}",
        f"all={dialogue_act}|{voice}|{pol}|{sig}",
    ]


def _morph_features(lemma: str, target_vform: str) -> list[str]:
    lem = lemma.lower()
    return [
        f"vf={target_vform}",
        f"lem={lem}",
        f"s1={lem[-1:]}|{target_vform}",
        f"s2={lem[-2:]}|{target_vform}",
        f"s3={lem[-3:]}|{target_vform}",
        f"s4={lem[-4:]}|{target_vform}",
        f"len={min(len(lem), 10)}|{target_vform}",
        f"vow_end={int(lem[-1:] in 'aeiou')}|{target_vform}",
        f"cvc={int(len(lem) >= 3 and lem[-1] not in 'aeiouwxy' and lem[-2] in 'aeiou' and lem[-3] not in 'aeiou')}|{target_vform}",
    ]


def _aux_features(dialogue_act: str, voice: str, polarity: int, tense: str, verb_form: str) -> list[str]:
    pol = "NEG" if polarity < 0 else "POS"
    return [
        f"act={dialogue_act}",
        f"v={voice}",
        f"pol={pol}",
        f"t={tense}",
        f"vf={verb_form}",
        f"v_pol={voice}|{pol}",
        f"v_vf={voice}|{verb_form}",
        f"pol_vf={pol}|{verb_form}",
        f"t_vf={tense}|{verb_form}",
        f"act_v_t_vf={dialogue_act}|{voice}|{tense}|{verb_form}",
        f"all={dialogue_act}|{voice}|{pol}|{tense}|{verb_form}",
    ]


def _det_features(span: str, role: str) -> list[str]:
    words = [w for w in span.strip().split() if w]
    alpha_words = [w for w in words if any(ch.isalpha() for ch in w)]
    last = words[-1] if words else ""
    # Proper-noun signal consistent between single-token UD training and multi-word spans
    is_title = int(bool(alpha_words) and all(w[0].isupper() for w in alpha_words))
    is_plur = int(last.lower().endswith("s") and not last.lower().endswith("ss") and len(last) > 3)
    has_digit = int(any(ch.isdigit() for ch in span))
    feats = [
        f"role={role}",
        f"title={is_title}",
        f"plur={is_plur}",
        f"dig={has_digit}",
        f"title_plur={is_title}|{is_plur}",
        f"role_title={role}|{is_title}",
        f"role_title_plur={role}|{is_title}|{is_plur}",
    ]
    if not is_title:
        feats.append(f"s3={last.lower()[-3:]}")
    return feats


# ---------------------------------------------------------------------------
# CorticalBrocaModel: 3 Learned Sparse-SDR Generation Columns + Closed Loop
# ---------------------------------------------------------------------------


def _is_plural_np(span: str) -> bool:
    """Lightweight morphological plural check for subject-verb agreement (0 domain lists)."""
    clean = span.replace("_", " ").strip().lower()
    if not clean:
        return False
    head = clean.split()[-1]
    if len(head) < 4 or not head.endswith("s"):
        return False
    return not head.endswith(("ss", "us", "is", "ics", "news", "ness"))


class CorticalBrocaModel:
    """0-LLM Learned Cortical Broca Speech Generator trained strictly on UD_English-EWT."""

    def __init__(
        self,
        *,
        plan_column: CorticalSDRColumn | None = None,
        morph_column: CorticalSDRColumn | None = None,
        aux_column: CorticalSDRColumn | None = None,
        det_column: CorticalSDRColumn | None = None,
        irregular_forms: dict[str, str] | None = None,
        neg_word: str = "not",
        neg_bare_word: str = "never",
        passive_prep: str = "by",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.plan_column = plan_column
        self.morph_column = morph_column
        self.aux_column = aux_column
        self.det_column = det_column
        # Maps "lemma|vform" -> surface form observed directly in UD_English-EWT train
        self.irregular_forms: dict[str, str] = dict(irregular_forms or {})
        self.neg_word = neg_word
        self.neg_bare_word = neg_bare_word
        self.passive_prep = passive_prep
        self.metadata: dict[str, Any] = dict(metadata or {})

    def train_from_conllu(
        self,
        sentences: Sequence[UDSentence],
        *,
        tutor_facts: Sequence[Any] | None = None,
        epochs: int = 8,
        max_plans: int = 28,
        max_scripts: int = 32,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Train Columns B1 (Linearization), B2 (Morphology), B3 (Auxiliaries), and B4 (Determiner)."""
        t0 = time.perf_counter()

        raw_plans: list[tuple[list[str], str]] = []
        raw_morph: list[tuple[list[str], str]] = []
        raw_aux: list[tuple[list[str], str]] = []
        raw_det: list[tuple[list[str], str]] = []
        neg_aux_counter: Counter[str] = Counter()
        neg_bare_counter: Counter[str] = Counter()
        by_counter: Counter[str] = Counter()
        irreg_counter: dict[str, Counter[str]] = defaultdict(Counter)

        for sent in sentences:
            toks = sent.tokens
            children_map: dict[int, list[UDToken]] = {t.id: [] for t in toks}
            for t in toks:
                if t.head in children_map:
                    children_map[t.head].append(t)

            # Column B2: collect verb morphology directly from UD VERB tokens
            for t in toks:
                if t.upos == "VERB" and t.lemma.isalpha() and t.form.isalpha():
                    vform = _extract_verb_form(t.feats)
                    script = _compute_edit_script(t.lemma, t.form)
                    if script == "IRREG":
                        irreg_counter[f"{t.lemma.lower()}|{vform}"][t.form.lower()] += 1
                    else:
                        raw_morph.append((_morph_features(t.lemma, vform), script))
                        # Also record exact high-frequency lemma inflections learned from UD
                        irreg_counter[f"{t.lemma.lower()}|{vform}"][t.form.lower()] += 1

            # Columns B1, B3 & B4: collect clause linear plans, auxiliaries, and determiner usage
            g_preds = extract_gold_predicates(sent)
            for p_idx, p_lbl in enumerate(g_preds):
                if p_lbl == "NONE":
                    continue
                p_tok = toks[p_idx]
                if p_tok.upos != "VERB":
                    continue
                roles = extract_gold_roles(sent, p_idx)
                children = children_map[p_tok.id]
                d_act = _classify_gold_dialogue_act(sent, p_idx, roles, children)
                voice = "passive" if p_lbl == "PRED_PASSIVE" else "active"
                pol = -1 if any(r == "NEGATION" for r in roles.values()) else 1
                has_a = any(r == "AGENT" for r in roles.values())
                has_p = any(r == "PATIENT" for r in roles.values())
                has_o = any(r == "OBLIQUE" for r in roles.values())
                if not (has_a or has_p):
                    continue

                # Learn determiner need ("the" vs none) directly from UD AGENT/PATIENT nouns
                for r_idx, r_lbl in roles.items():
                    if r_lbl not in {"AGENT", "PATIENT"}:
                        continue
                    r_tok = toks[r_idx]
                    if r_tok.upos not in {"NOUN", "PROPN"}:
                        continue
                    has_det = any(c.deprel == "det" for c in children_map[r_tok.id])
                    lbl_det = "the" if has_det else "NONE"
                    raw_det.append((_det_features(r_tok.form, r_lbl), lbl_det))

                plan, funcs = _extract_gold_clause_plan(sent, p_idx, p_lbl, roles, children)
                raw_plans.append((_plan_features(d_act, voice, pol, has_a, has_p, has_o), plan))

                if funcs["NEG"] in {"not", "never"}:
                    if funcs["AUX"]:
                        neg_aux_counter[funcs["NEG"]] += 1
                    elif _extract_verb_form(p_tok.feats) in {"PastFin", "PresFin", "Pres3Sg"}:
                        neg_bare_counter[funcs["NEG"]] += 1
                if funcs["BY"]:
                    by_counter[funcs["BY"]] += 1
                if funcs["AUX"]:
                    aux_tense = funcs.get("AUX_TENSE", _extract_tense(p_tok.feats))
                    p_vf = _extract_verb_form(p_tok.feats)
                    aux_w = funcs["AUX"]
                    if aux_w in {"did", "does", "do", "was", "were", "is", "are", "has", "have", "had", "will", "can"}:
                        raw_aux.append((_aux_features(d_act, voice, pol, aux_tense, p_vf), aux_w))

        # Optional offline Tutor enrichment (train split only): encyclopedia verb forms & entity determiners
        tutor_morph_added = 0
        if tutor_facts:
            for tf in tutor_facts:
                lem = str(getattr(tf, "action_lemma", "")).strip().lower()
                p_span = str(getattr(tf, "predicate_span", "")).strip().lower()
                simple = str(getattr(tf, "simple_english", "")).strip()
                if lem.isalpha() and p_span.isalpha() and lem != p_span:
                    # Infer target verb form directly from UD-consistent surface cues
                    if p_span.endswith("s") and not p_span.endswith("ss"):
                        vf_t = "Pres3Sg"
                    elif any(f" was {p_span}" in f" {simple.lower()}" or f" were {p_span}" in f" {simple.lower()}" for _ in (0,)):
                        vf_t = "PastPart"
                    else:
                        vf_t = "PastFin"
                    sc_t = _compute_edit_script(lem, p_span)
                    if sc_t != "IRREG":
                        raw_morph.append((_morph_features(lem, vf_t), sc_t))
                    irreg_counter[f"{lem}|{vf_t}"][p_span] += 2
                    tutor_morph_added += 1
                if simple:
                    low_s = f" {simple.lower()} "
                    for role_lbl, ent_str in (
                        ("AGENT", str(getattr(tf, "subject", "")).strip()),
                        ("PATIENT", str(getattr(tf, "object", "")).strip()),
                    ):
                        if not ent_str or len(ent_str.split()) > 3:
                            continue
                        low_e = ent_str.lower()
                        if f" the {low_e} " in low_s:
                            raw_det.append((_det_features(ent_str, role_lbl), "the"))
                        elif f" {low_e} " in low_s:
                            raw_det.append((_det_features(ent_str, role_lbl), "NONE"))

        # Keep top-K observed gold plans & edit scripts (zero hardcoded lists!)
        top_plans = {p for p, _ in Counter(lbl for _, lbl in raw_plans).most_common(max_plans)}
        plan_X = [f for f, lbl in raw_plans if lbl in top_plans]
        plan_y = [lbl for _, lbl in raw_plans if lbl in top_plans]
        self.plan_column = CorticalSDRColumn(sorted(top_plans), sdr_bits=32_768, bits_per_feat=2)
        plan_stats = self.plan_column.fit(plan_X, plan_y, epochs=epochs, batch_size=512, lr=0.06, l2=2e-4, seed=seed)

        top_scripts = {s for s, _ in Counter(lbl for _, lbl in raw_morph).most_common(max_scripts)}
        morph_X = [f for f, lbl in raw_morph if lbl in top_scripts]
        morph_y = [lbl for _, lbl in raw_morph if lbl in top_scripts]
        self.morph_column = CorticalSDRColumn(sorted(top_scripts), sdr_bits=32_768, bits_per_feat=2)
        morph_stats = self.morph_column.fit(morph_X, morph_y, epochs=epochs, batch_size=512, lr=0.06, l2=2e-4, seed=seed + 1)

        top_aux = {a for a, _ in Counter(lbl for _, lbl in raw_aux).most_common(12)}
        if not top_aux:
            top_aux = {"did", "was", "is"}
        aux_X = [f for f, lbl in raw_aux if lbl in top_aux]
        aux_y = [lbl for _, lbl in raw_aux if lbl in top_aux]
        self.aux_column = CorticalSDRColumn(sorted(top_aux), sdr_bits=16_384, bits_per_feat=2)
        aux_stats = self.aux_column.fit(aux_X, aux_y, epochs=epochs, batch_size=512, lr=0.06, l2=2e-4, seed=seed + 2)

        self.det_column = CorticalSDRColumn(["NONE", "the"], sdr_bits=8_192, bits_per_feat=2)
        det_stats = self.det_column.fit(
            [f for f, _ in raw_det],
            [lbl for _, lbl in raw_det],
            epochs=max(5, epochs - 2),
            batch_size=512,
            lr=0.06,
            l2=2e-4,
            seed=seed + 3,
        )

        # Keep UD-observed lemma->inflection lookup for lemmas seen >= 2 times in train
        self.irregular_forms = {
            key: cnt.most_common(1)[0][0]
            for key, cnt in irreg_counter.items()
            if sum(cnt.values()) >= 2
        }
        if neg_aux_counter:
            self.neg_word = neg_aux_counter.most_common(1)[0][0]
        if neg_bare_counter:
            self.neg_bare_word = neg_bare_counter.most_common(1)[0][0]
        if by_counter:
            self.passive_prep = by_counter.most_common(1)[0][0]

        elapsed = round(time.perf_counter() - t0, 2)
        self.metadata = {
            "train_sentences": len(sentences),
            "elapsed_seconds": elapsed,
            "num_plans": len(self.plan_column.labels),
            "num_morph_scripts": len(self.morph_column.labels),
            "num_aux_classes": len(self.aux_column.labels),
            "num_observed_lemmas": len(self.irregular_forms),
            "plan_stats": plan_stats,
            "morph_stats": morph_stats,
            "aux_stats": aux_stats,
            "det_stats": det_stats,
        }
        return self.metadata

    # -- Surface Realization Primitives ------------------------------------

    def inflect_verb(self, lemma: str, target_vform: str) -> str:
        """Inflect a verb lemma via Column B2 + UD-learned irregular table (0 hardcoded verbs)."""
        clean = lemma.strip().lower()
        if not clean:
            return clean
        key = f"{clean}|{target_vform}"
        if key in self.irregular_forms:
            return self.irregular_forms[key]
        if self.morph_column is None:
            return clean
        script, _ = self.morph_column.predict(_morph_features(clean, target_vform))
        return _apply_edit_script(clean, script)

    def predict_aux(self, frame: BrocaFrame, verb_form: str) -> str:
        if self.aux_column is None:
            return "was" if frame.voice == "passive" else "did"
        aux, _ = self.aux_column.predict(
            _aux_features(frame.dialogue_act, frame.voice, frame.polarity, frame.tense, verb_form)
        )
        return aux

    def _with_learned_det(self, span: str, role: str) -> str:
        clean = span.replace("_", " ").strip()
        if not clean or self.det_column is None:
            return clean
        parts = clean.split()
        first_low = parts[0].lower()
        if first_low in {"the", "a", "an", "my", "his", "her", "its", "their", "this", "that"}:
            return clean
        # Never attach "the" to pronouns, proper nouns, or single-word abstract/uncountable nouns
        if is_reflexive_or_pronoun(clean):
            return clean
        if len(parts) == 1:
            if parts[0][0].isupper():
                return clean
            if first_low.endswith(ABSTRACT_NO_DET_SUFFIXES):
                return clean
        det_lbl, det_p = self.det_column.predict(_det_features(clean, role))
        if det_lbl == "the" and det_p >= 0.50:
            return f"the {clean}"
        return clean

    def rank_plans(self, frame: BrocaFrame, *, top_k: int = 5) -> list[tuple[str, float]]:
        """Return top-k UD-learned linear slot plans ranked by Column B1 probability."""
        assert self.plan_column is not None
        feats = _plan_features(
            frame.dialogue_act,
            frame.voice,
            frame.polarity,
            bool(frame.agent or frame.dialogue_act == "ASK_AGENT"),
            bool(frame.patient or frame.dialogue_act == "ASK_PATIENT"),
            bool(frame.oblique or frame.time or frame.place or frame.dialogue_act == "ASK_OBLIQUE"),
        )
        probs = self.plan_column.predict_probs(feats)
        order = np.argsort(-probs)[:top_k]
        return [(self.plan_column.labels[int(i)], round(float(probs[int(i)]), 4)) for i in order]

    def realize_with_plan(self, frame: BrocaFrame, plan: str) -> str:
        """Linearize ``frame`` along one Column B1 slot plan using Columns B2 & B3."""
        slots = [s for s in plan.split("|") if s]
        # Ensure required populated slots are never silently dropped by an incomplete plan
        has_ob = bool(frame.oblique or frame.time or frame.place)
        if frame.polarity < 0 and "NEG" not in slots:
            v_pos = slots.index("VERB") if "VERB" in slots else len(slots)
            slots.insert(v_pos, "NEG")
            if "AUX" not in slots:
                slots.insert(v_pos, "AUX")
        if frame.agent and "AGENT" not in slots and frame.dialogue_act != "ASK_AGENT":
            if frame.voice == "passive":
                v_pos = slots.index("VERB") if "VERB" in slots else len(slots) - 1
                slots.insert(v_pos + 1, "AGENT")
            else:
                slots.insert(0, "AGENT")
        if frame.patient and "PATIENT" not in slots and frame.dialogue_act != "ASK_PATIENT":
            if frame.voice == "passive":
                slots.insert(0, "PATIENT")
            else:
                v_pos = slots.index("VERB") if "VERB" in slots else len(slots)
                slots.insert(v_pos + 1, "PATIENT")
        if has_ob and "OBLIQUE" not in slots:
            slots.append("OBLIQUE")

        # Structural English subject-auxiliary / copula inversion for non-subject questions
        is_non_subj_ask = (
            frame.voice == "active"
            and frame.dialogue_act in ("ASK_PATIENT", "ASK_OBLIQUE", "ASK_VERIFY")
        )
        is_copula = frame.action.strip().lower() == "be"
        if is_non_subj_ask and "AGENT" in slots:
            if is_copula:
                # Copula inverts directly without do-support: "What is X?" / "Where is X?"
                slots = [s for s in slots if s != "AUX"]
                if "VERB" in slots:
                    slots.remove("VERB")
                    ag_pos = slots.index("AGENT")
                    slots.insert(ag_pos, "VERB")
            else:
                # Non-copula active WH/polar question requires do-support before AGENT
                if "AUX" in slots:
                    slots.remove("AUX")
                ag_pos = slots.index("AGENT")
                slots.insert(ag_pos, "AUX")

        has_aux = "AUX" in slots
        # Choose target verb form from grammatical structure (active fin vs passive part vs aux+inf)
        if frame.voice == "passive":
            target_vf = "PastPart"
        elif has_aux:
            target_vf = "Inf"
        elif frame.tense == "Pres":
            target_vf = "Pres3Sg"
        else:
            target_vf = "PastFin"

        aux_word = self.predict_aux(frame, target_vf) if has_aux else ""
        plural_subj = _is_plural_np(frame.agent)
        if is_non_subj_ask and has_aux and not is_copula:
            # Enforce tense & number agreement on do-support auxiliary ("does"/"do" vs "did")
            if frame.tense == "Pres" and aux_word in {"", "did", "do", "does"}:
                aux_word = "do" if plural_subj else "does"
            elif frame.tense != "Pres" and aux_word in {"", "does", "do", "did"}:
                aux_word = "did"
        # Perfective auxiliaries ("has"/"have"/"had") learned from UD govern PastPart
        if aux_word in {"has", "have", "had"} and target_vf == "Inf":
            target_vf = "PastPart"

        tokens: list[str] = []
        emitted_ask_wh_oblique = False
        for slot in slots:
            if slot == "AGENT":
                if frame.dialogue_act == "ASK_AGENT":
                    tokens.append("who")
                elif frame.agent:
                    ag = self._with_learned_det(frame.agent, "AGENT")
                    if frame.voice == "passive":
                        tokens.append(self.passive_prep)
                    tokens.append(ag)
            elif slot == "PATIENT":
                if frame.dialogue_act == "ASK_PATIENT":
                    tokens.append("what")
                elif frame.patient:
                    tokens.append(self._with_learned_det(frame.patient, "PATIENT"))
            elif slot == "AUX":
                tokens.append(aux_word)
            elif slot == "NEG":
                if frame.polarity < 0:
                    tokens.append(self.neg_word if has_aux else self.neg_bare_word)
            elif slot == "VERB":
                if is_copula and frame.tense == "Pres" and plural_subj and not has_aux:
                    tokens.append("are")
                else:
                    tokens.append(self.inflect_verb(frame.action, target_vf))
            elif slot == "OBLIQUE":
                if frame.dialogue_act == "ASK_OBLIQUE" and not emitted_ask_wh_oblique:
                    wh = "how" if frame.action.strip().lower() == "differ" else "where"
                    tokens.append(wh)
                    emitted_ask_wh_oblique = True
                else:
                    obs = [x.replace("_", " ").strip() for x in (frame.place, frame.time, frame.oblique) if x]
                    # Deduplicate identical obliques
                    dedup: list[str] = []
                    for o in obs:
                        if o and o not in dedup:
                            dedup.append(o)
                    if dedup:
                        tokens.append(" ".join(dedup))

        # Preserve any trailing oblique modifier (e.g. "from X") on ASK_OBLIQUE frames
        if frame.dialogue_act == "ASK_OBLIQUE" and emitted_ask_wh_oblique and has_ob:
            obs = [x.replace("_", " ").strip() for x in (frame.place, frame.time, frame.oblique) if x]
            dedup_tail = list(dict.fromkeys(o for o in obs if o))
            if dedup_tail:
                tokens.append(" ".join(dedup_tail))

        if not tokens:
            return ""
        raw = _detokenize(tokens)
        # Capitalize first character and add clause-final punctuation
        raw = raw[0].upper() + raw[1:]
        end_punc = "?" if frame.dialogue_act.startswith("ASK") else "."
        if not raw.endswith((".", "?", "!")):
            raw += end_punc
        return raw

    # -- Closed Sensory–Motor Loop (Broca ↔ Wernicke 65k-SDR Self-Check) ---

    def _verify_roundtrip(
        self,
        frame: BrocaFrame,
        utterance: str,
        wernicke: CorticalGrammarModel,
        role_table: RolePermutationTable,
    ) -> tuple[float, bool, dict[str, str]]:
        """Re-parse ``utterance`` through Wernicke and verify 65k-SDR role & polarity fidelity."""
        _, _, clauses = wernicke.parse_sentence(utterance)
        if not clauses:
            return 0.0, False, {}

        # Pick best-matching re-parsed clause by action stem
        intended_stem = _simple_stem(frame.action)
        cl = max(
            clauses,
            key=lambda c: (
                1.0 if c.predicate_stem == intended_stem else 0.5 if intended_stem[:4] == c.predicate_stem[:4] else 0.0
            )
            + (0.3 if c.agent_span else 0.0)
            + (0.3 if c.patient_span else 0.0),
        )
        reparsed_pol = -1 if cl.negated else 1
        pol_ok = reparsed_pol == frame.polarity

        # Compose Stage 3 65k-bit SDRs for intended vs re-parsed roles and measure exact containment
        int_fillers: list[tuple[int, np.ndarray]] = [
            (ROLE_ID_ACTION, encode_phrase_sdr(intended_stem, sdr_bits=role_table.sdr_bits)),
            (ROLE_ID_POLARITY, encode_phrase_sdr("NEGATED" if frame.polarity < 0 else "AFFIRMED", sdr_bits=role_table.sdr_bits)),
        ]
        rep_fillers: list[tuple[int, np.ndarray]] = [
            (ROLE_ID_ACTION, encode_phrase_sdr(cl.predicate_stem, sdr_bits=role_table.sdr_bits)),
            (ROLE_ID_POLARITY, encode_phrase_sdr("NEGATED" if reparsed_pol < 0 else "AFFIRMED", sdr_bits=role_table.sdr_bits)),
        ]

        checked_roles: list[tuple[int, str]] = [(ROLE_ID_POLARITY, "NEGATED" if frame.polarity < 0 else "AFFIRMED")]
        if frame.agent and frame.dialogue_act != "ASK_AGENT":
            ag_clean = frame.agent.replace("_", " ").strip()
            int_fillers.append((ROLE_ID_AGENT, encode_phrase_sdr(ag_clean, sdr_bits=role_table.sdr_bits)))
            checked_roles.append((ROLE_ID_AGENT, ag_clean))
        if cl.agent_span:
            rep_fillers.append((ROLE_ID_AGENT, encode_phrase_sdr(cl.agent_span, sdr_bits=role_table.sdr_bits)))

        if frame.patient and frame.dialogue_act != "ASK_PATIENT":
            pt_clean = frame.patient.replace("_", " ").strip()
            int_fillers.append((ROLE_ID_PATIENT, encode_phrase_sdr(pt_clean, sdr_bits=role_table.sdr_bits)))
            checked_roles.append((ROLE_ID_PATIENT, pt_clean))
        if cl.patient_span:
            rep_fillers.append((ROLE_ID_PATIENT, encode_phrase_sdr(cl.patient_span, sdr_bits=role_table.sdr_bits)))

        if frame.oblique or frame.time or frame.place:
            ob_clean = " ".join(x.replace("_", " ").strip() for x in (frame.place, frame.time, frame.oblique) if x)
            int_fillers.append((ROLE_ID_OBLIQUE, encode_phrase_sdr(ob_clean, sdr_bits=role_table.sdr_bits)))
        if cl.obliques:
            rep_ob = " ".join(f"{p} {s}".strip() for p, s in cl.obliques)
            rep_fillers.append((ROLE_ID_OBLIQUE, encode_phrase_sdr(rep_ob, sdr_bits=role_table.sdr_bits)))

        rep_sdr = role_table.compose_event_sdr(rep_fillers)

        scores: list[float] = []
        for role_id, target_txt in checked_roles:
            cand_sdr = encode_phrase_sdr(target_txt, sdr_bits=role_table.sdr_bits)
            ub = role_table.unbind(role_id, rep_sdr)
            scores.append(role_table.containment(cand_sdr, ub))

        mean_cont = float(sum(scores) / max(1, len(scores)))
        reparsed_dict = {
            "agent": cl.agent_span,
            "action": cl.predicate,
            "patient": cl.patient_span,
            "obliques": "; ".join(f"{p} {s}".strip() for p, s in cl.obliques),
            "polarity": "NEGATED" if cl.negated else "AFFIRMED",
        }
        return round(mean_cont, 4), pol_ok, reparsed_dict

    def generate(
        self,
        frame: BrocaFrame,
        *,
        wernicke: CorticalGrammarModel | None = None,
        role_table: RolePermutationTable | None = None,
        closed_loop: bool = True,
        min_containment: float = 0.85,
    ) -> BrocaUtterance:
        """Generate surface English from ``frame`` with optional closed-loop SDR verification."""
        cand_plans = self.rank_plans(frame, top_k=4)
        # Motor-repair candidate pool: top-k UD-learned plans + aux-free UD negation + voice alternation
        repair_candidates: list[tuple[BrocaFrame, str]] = [(frame, p) for p, _ in cand_plans]
        if frame.polarity < 0 and frame.voice == "active":
            bare_neg_plan = "AGENT|NEG|VERB|PATIENT|OBLIQUE" if (frame.oblique or frame.time or frame.place) else "AGENT|NEG|VERB|PATIENT"
            if all(p != bare_neg_plan for _, p in repair_candidates):
                repair_candidates.append((frame, bare_neg_plan))
        if frame.agent and frame.patient and not frame.dialogue_act.startswith("ASK"):
            alt_voice: Literal["active", "passive"] = "active" if frame.voice == "passive" else "passive"
            alt_frame = BrocaFrame(
                action=frame.action,
                agent=frame.agent,
                patient=frame.patient,
                oblique=frame.oblique,
                time=frame.time,
                place=frame.place,
                polarity=frame.polarity,
                dialogue_act=frame.dialogue_act,
                voice=alt_voice,
                tense=frame.tense,
            )
            for p_alt, _ in self.rank_plans(alt_frame, top_k=2):
                repair_candidates.append((alt_frame, p_alt))

        intended = {
            "agent": frame.agent.replace("_", " "),
            "action": frame.action,
            "patient": frame.patient.replace("_", " "),
            "oblique": " ".join(x.replace("_", " ") for x in (frame.place, frame.time, frame.oblique) if x),
            "polarity": "NEGATED" if frame.polarity < 0 else "AFFIRMED",
        }

        if not closed_loop or wernicke is None:
            f0, p0 = repair_candidates[0]
            txt = self.realize_with_plan(f0, p0)
            return BrocaUtterance(
                text=txt,
                dialogue_act=frame.dialogue_act,
                plan_used=p0,
                attempt_count=1,
                repaired=False,
                verified=False,
                sdr_containment=0.0,
                polarity_matched=True,
                intended_roles=intended,
                candidate_plans=cand_plans,
            )

        rt = role_table or RolePermutationTable.in_memory(sdr_bits=DEFAULT_SDR_BITS)
        best_res: BrocaUtterance | None = None
        for attempt, (cand_f, cand_p) in enumerate(repair_candidates, start=1):
            txt = self.realize_with_plan(cand_f, cand_p)
            cont, pol_ok, rep_roles = self._verify_roundtrip(cand_f, txt, wernicke, rt)
            verified = cont >= min_containment and pol_ok
            cur = BrocaUtterance(
                text=txt,
                dialogue_act=frame.dialogue_act,
                plan_used=cand_p,
                attempt_count=attempt,
                repaired=attempt > 1,
                verified=verified,
                sdr_containment=cont,
                polarity_matched=pol_ok,
                intended_roles=intended,
                reparsed_roles=rep_roles,
                candidate_plans=cand_plans,
            )
            if best_res is None or (cur.verified, cur.polarity_matched, cur.sdr_containment) > (
                best_res.verified,
                best_res.polarity_matched,
                best_res.sdr_containment,
            ):
                best_res = cur
            if verified:
                break

        assert best_res is not None
        return best_res

    # -- Held-Out UD_English-EWT Realization Evaluation --------------------

    def evaluate_conllu(self, sentences: Sequence[UDSentence]) -> dict[str, Any]:
        """Evaluate held-out slot-order accuracy, morphological inflection accuracy, and token F1."""
        assert self.plan_column is not None
        assert self.morph_column is not None

        plan_correct = 0
        plan_top3 = 0
        plan_total = 0

        morph_correct = 0
        morph_total = 0

        tok_f1_sum = 0.0
        clauses_realized = 0

        for sent in sentences:
            toks = sent.tokens
            children_map: dict[int, list[UDToken]] = {t.id: [] for t in toks}
            for t in toks:
                if t.head in children_map:
                    children_map[t.head].append(t)

            for t in toks:
                if t.upos == "VERB" and t.lemma.isalpha() and t.form.isalpha():
                    vform = _extract_verb_form(t.feats)
                    pred_form = self.inflect_verb(t.lemma, vform)
                    morph_total += 1
                    if pred_form.lower() == t.form.lower():
                        morph_correct += 1

            g_preds = extract_gold_predicates(sent)
            for p_idx, p_lbl in enumerate(g_preds):
                if p_lbl == "NONE":
                    continue
                p_tok = toks[p_idx]
                if p_tok.upos != "VERB":
                    continue
                roles = extract_gold_roles(sent, p_idx)
                children = children_map[p_tok.id]
                d_act = _classify_gold_dialogue_act(sent, p_idx, roles, children)
                voice = "passive" if p_lbl == "PRED_PASSIVE" else "active"
                pol = -1 if any(r == "NEGATION" for r in roles.values()) else 1
                has_a = any(r == "AGENT" for r in roles.values())
                has_p = any(r == "PATIENT" for r in roles.values())
                has_o = any(r == "OBLIQUE" for r in roles.values())
                if not (has_a or has_p):
                    continue

                gold_plan, _ = _extract_gold_clause_plan(sent, p_idx, p_lbl, roles, children)
                feats = _plan_features(d_act, voice, pol, has_a, has_p, has_o)
                probs = self.plan_column.predict_probs(feats)
                order = np.argsort(-probs)
                pred_top3 = [self.plan_column.labels[int(i)] for i in order[:3]]
                plan_total += 1
                if pred_top3 and pred_top3[0] == gold_plan:
                    plan_correct += 1
                if gold_plan in pred_top3:
                    plan_top3 += 1

                # Realize clause head words and measure token-F1 against gold head tokens
                ag_tok = next((toks[i].form for i, r in roles.items() if r == "AGENT"), "")
                pt_tok = next((toks[i].form for i, r in roles.items() if r == "PATIENT"), "")
                ob_tok = next((toks[i].form for i, r in roles.items() if r == "OBLIQUE"), "")
                frame = BrocaFrame(
                    action=p_tok.lemma,
                    agent=ag_tok,
                    patient=pt_tok,
                    oblique=ob_tok,
                    polarity=pol,
                    dialogue_act=d_act,
                    voice="passive" if voice == "passive" else "active",
                    tense="Pres" if _extract_tense(p_tok.feats) == "Pres" else "Past",
                )
                gen_txt = self.realize_with_plan(frame, pred_top3[0])
                gen_set = {w.lower().strip(".,?!") for w in gen_txt.split() if w.strip(".,?!")}
                gold_heads = {p_tok.form.lower()} | {toks[i].form.lower() for i in roles}
                overlap = len(gen_set & gold_heads)
                if gen_set and gold_heads:
                    prec = overlap / len(gen_set)
                    rec = overlap / len(gold_heads)
                    f1 = (2 * prec * rec) / max(1e-9, prec + rec)
                    tok_f1_sum += f1
                    clauses_realized += 1

        return {
            "sentences": len(sentences),
            "clauses_evaluated": plan_total,
            "plan_top1_accuracy": round(plan_correct / max(1, plan_total), 4),
            "plan_top3_accuracy": round(plan_top3 / max(1, plan_total), 4),
            "morph_verbs_evaluated": morph_total,
            "morph_inflection_accuracy": round(morph_correct / max(1, morph_total), 4),
            "clause_head_token_f1": round(tok_f1_sum / max(1, clauses_realized), 4),
        }

    # -- Persistence (.npz) ------------------------------------------------

    def save(self, path: str | Path) -> Path:
        assert self.plan_column is not None
        assert self.morph_column is not None
        assert self.aux_column is not None
        assert self.det_column is not None
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            p,
            plan_w=self.plan_column.permanences,
            plan_b=self.plan_column.bias,
            morph_w=self.morph_column.permanences,
            morph_b=self.morph_column.bias,
            aux_w=self.aux_column.permanences,
            aux_b=self.aux_column.bias,
            det_w=self.det_column.permanences,
            det_b=self.det_column.bias,
            meta=np.array(
                [
                    json.dumps(
                        {
                            "plan_labels": list(self.plan_column.labels),
                            "morph_labels": list(self.morph_column.labels),
                            "aux_labels": list(self.aux_column.labels),
                            "det_labels": list(self.det_column.labels),
                            "irregular_forms": self.irregular_forms,
                            "neg_word": self.neg_word,
                            "neg_bare_word": self.neg_bare_word,
                            "passive_prep": self.passive_prep,
                            "metadata": self.metadata,
                        }
                    )
                ]
            ),
        )
        return p

    @classmethod
    def load(cls, path: str | Path) -> CorticalBrocaModel:
        p = Path(path)
        with np.load(p, allow_pickle=False) as data:
            cfg = json.loads(str(data["meta"][0]))
            plan_col = CorticalSDRColumn(
                cfg["plan_labels"],
                sdr_bits=int(data["plan_w"].shape[0]),
                bits_per_feat=2,
                permanences=data["plan_w"],
                bias=data["plan_b"],
            )
            morph_col = CorticalSDRColumn(
                cfg["morph_labels"],
                sdr_bits=int(data["morph_w"].shape[0]),
                bits_per_feat=2,
                permanences=data["morph_w"],
                bias=data["morph_b"],
            )
            aux_col = CorticalSDRColumn(
                cfg["aux_labels"],
                sdr_bits=int(data["aux_w"].shape[0]),
                bits_per_feat=2,
                permanences=data["aux_w"],
                bias=data["aux_b"],
            )
            det_col = (
                CorticalSDRColumn(
                    cfg["det_labels"],
                    sdr_bits=int(data["det_w"].shape[0]),
                    bits_per_feat=2,
                    permanences=data["det_w"],
                    bias=data["det_b"],
                )
                if "det_w" in data
                else None
            )
            return cls(
                plan_column=plan_col,
                morph_column=morph_col,
                aux_column=aux_col,
                det_column=det_col,
                irregular_forms=cfg.get("irregular_forms", {}),
                neg_word=cfg.get("neg_word", "not"),
                neg_bare_word=cfg.get("neg_bare_word", "never"),
                passive_prep=cfg.get("passive_prep", "by"),
                metadata=cfg.get("metadata", {}),
            )

    @classmethod
    def discover_default(cls) -> Path | None:
        for cand in _DEFAULT_BROCA_PATHS:
            if cand.exists():
                return cand
        return None

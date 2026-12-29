"""Offline Active-Learning Reading Tutor (Gemini 3.1 Flash-Lite -> 0-LLM Monty Distillation).

Uses the cheapest live Gemini model (``gemini-3.1-flash-lite``, $0.25/1M in, $1.50/1M out)
**strictly offline during training** to teach Monty's own 0-LLM sparse-SDR cortical columns
(:class:`CorticalGrammarModel` and :class:`CorticalBrocaModel`) how complex Wikipedia prose
decomposes into structured Stage 3 EventFrames, copular attributes, IS-A taxonomies, and
resolved cross-sentence pronouns.

At chat / inference time, the tutor is **completely turned off (0 LLM calls)**.

Pipeline:
1. **Active Uncertainty Sampling:** Monty reads candidate Simple English Wikipedia paragraphs
   with its current 0-LLM Wernicke columns and selects the hardest, most linguistically rich
   paragraphs (embedded clauses, copular/quantitative attributes, irregular verbs, cross-sentence
   pronouns, high column uncertainty).
2. **Article-Level Train/Test Split:** Deterministic hash on article title (85% train / 15%
   strictly held-out test — zero article leakage).
3. **Batched Structured Tutor Annotation:** Sends 5 paragraphs per ``gemini-3.1-flash-lite``
   JSON call (resumable JSONL checkpointing) to extract:
   - Exact verbatim spans in the raw sentence (``subject_span``, ``predicate_span``,
     ``object_span``, ``oblique_span``)
   - True English lemma (``action_lemma``, e.g. ``write``, ``discover``, ``be_tall``, ``is_a``)
   - Resolved canonical entities (``subject``, ``object`` — pronouns resolved!)
   - Frame type (``EVENT``, ``IS_A``, ``ATTRIBUTE``, ``LOCATION``), polarity, and a clean
     atomic ``simple_english`` paraphrase (also trains 0-LLM Cortical Broca!).
4. **Span-to-Token Supervision:** Aligns each tutor annotation back to exact token indices in
   the raw Wikipedia sentence so Monty's 0-LLM Wernicke columns learn to parse complex English
   themselves without needing Gemini later.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from monty_lang.learning.cortical_reader import (
    CorticalGrammarModel,
    tokenize_sentence,
)
from monty_lang.llm_bridge.client import LLMBridge
from monty_lang.llm_bridge.config import LLMBridgeConfig
from monty_lang.pipelines.prose_ingest import iter_wikipedia_prose

# Verified cheapest live Gemini model on Vertex AI (Dec 2026)
DEFAULT_TUTOR_MODEL = "gemini-3.1-flash-lite"
_PRICE_IN_PER_1M = 0.25
_PRICE_OUT_PER_1M = 1.50

_TUTOR_SYSTEM_PROMPT = """\
You are a precise linguistic tutor helping a non-LLM cortical language model learn to parse \
complex English encyclopedia prose into structured semantic frames.

For EACH input paragraph (numbered by `id`), split it into its exact input sentences (0-indexed \
by `sent_idx`) and extract the key factual frames from those sentences.

Return ONLY valid JSON matching this exact schema:
{
  "items": [
    {
      "id": 0,
      "facts": [
        {
          "sent_idx": 0,
          "frame_type": "EVENT" | "IS_A" | "ATTRIBUTE" | "LOCATION",
          "subject": "resolved canonical entity name (resolve pronouns like he/she/it/they)",
          "action_lemma": "base lowercase English verb or attribute lemma (e.g. write, invent, discover, build, is_a, located_in, tall, population, born)",
          "object": "resolved object, class, or quantitative value (e.g. 330 metres, chemical element, telephone, Paris)",
          "oblique": "optional time/place modifier (e.g. in 1898, in Paris) or empty string",
          "polarity": 1 or -1,
          "subject_span": "EXACT verbatim substring from sentence[sent_idx] for subject (may be a pronoun like 'it' or 'he')",
          "predicate_span": "EXACT verbatim head word in sentence[sent_idx] (the verb, or head adjective/noun for copular/attribute clauses like 'tall', 'landmark', 'capital')",
          "object_span": "EXACT verbatim substring from sentence[sent_idx] for object/value, or empty string",
          "oblique_span": "EXACT verbatim substring from sentence[sent_idx] for time/place modifier, or empty string",
          "simple_english": "One short, grammatical, self-contained English sentence expressing this single fact."
        }
      ]
    }
  ]
}

Rules:
- Extract 2 to 6 high-value facts per paragraph (prioritize definitions IS_A, locations, quantitative ATTRIBUTEs like height/population/dates, and main active/passive EVENTs).
- `subject_span`, `predicate_span`, `object_span`, `oblique_span` MUST appear verbatim in sentence[sent_idx] (or "" if implicit).
- Always lemmatize irregular verbs cleanly (`wrote` -> `write`, `built` -> `build`, `began` -> `begin`, `made` -> `make`).
- Resolve pronouns (`he`, `she`, `it`, `they`) in `subject` and `object`, while keeping the literal pronoun in `subject_span`/`object_span` so the student sees the coreference link!
- Keep JSON compact and valid. Do not wrap in markdown or explanations.
"""


@dataclass
class TutorFact:
    """One structured semantic fact + verbatim span alignment from the offline tutor."""

    sent_idx: int
    frame_type: str  # EVENT | IS_A | ATTRIBUTE | LOCATION
    subject: str
    action_lemma: str
    object: str
    oblique: str = ""
    polarity: int = 1
    subject_span: str = ""
    predicate_span: str = ""
    object_span: str = ""
    oblique_span: str = ""
    simple_english: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> TutorFact:
        return cls(
            sent_idx=int(d.get("sent_idx", 0)),
            frame_type=str(d.get("frame_type", "EVENT")).upper().strip(),
            subject=str(d.get("subject", "")).strip(),
            action_lemma=str(d.get("action_lemma", "")).strip().lower(),
            object=str(d.get("object", "")).strip(),
            oblique=str(d.get("oblique", "")).strip(),
            polarity=-1 if int(d.get("polarity", 1)) < 0 else 1,
            subject_span=str(d.get("subject_span", "")).strip(),
            predicate_span=str(d.get("predicate_span", "")).strip(),
            object_span=str(d.get("object_span", "")).strip(),
            oblique_span=str(d.get("oblique_span", "")).strip(),
            simple_english=str(d.get("simple_english", "")).strip(),
        )


@dataclass
class TutorParagraphExample:
    """One tutor-annotated Wikipedia paragraph (train or strictly held-out test)."""

    title: str
    split: str  # "train" | "test"
    difficulty_score: float
    sentences: list[str]
    facts: list[TutorFact] = field(default_factory=list)
    tutor_model: str = DEFAULT_TUTOR_MODEL

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "split": self.split,
            "difficulty_score": round(self.difficulty_score, 4),
            "sentences": self.sentences,
            "facts": [f.to_dict() for f in self.facts],
            "tutor_model": self.tutor_model,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> TutorParagraphExample:
        return cls(
            title=str(d["title"]),
            split=str(d.get("split", "train")),
            difficulty_score=float(d.get("difficulty_score", 0.0)),
            sentences=[str(s) for s in d.get("sentences", [])],
            facts=[TutorFact.from_dict(x) for x in d.get("facts", [])],
            tutor_model=str(d.get("tutor_model", DEFAULT_TUTOR_MODEL)),
        )


# ---------------------------------------------------------------------------
# Active Uncertainty Sampling from Simple English Wikipedia
# ---------------------------------------------------------------------------


def _split_for_title(title: str, test_fraction: float = 0.15) -> str:
    h = int(hashlib.blake2b(title.lower().encode("utf-8"), digest_size=4).hexdigest(), 16)
    return "test" if (h % 1000) < int(test_fraction * 1000) else "train"


def score_paragraph_difficulty(
    sentences: Sequence[str],
    wernicke: CorticalGrammarModel | None = None,
) -> float:
    """Score how linguistically informative / challenging a paragraph is for Monty to learn from."""
    if not sentences:
        return 0.0
    text = " ".join(sentences)
    low = text.lower()
    score = 0.0
    # Rich syntactic structures Monty's baseline misses
    if any(cue in low for cue in (" is a ", " is an ", " was a ", " was an ", " are ")):
        score += 1.2  # copular definition / IS-A
    if any(ch.isdigit() for ch in text) and any(
        u in low for u in ("metre", "meter", "km", "mile", "tall", "high", "long", "million", "year", "born", "died")
    ):
        score += 1.5  # quantitative attribute / measurement
    if "," in text and any(w in low for w in (" which ", " who ", " where ", " built ", " known ", " located ")):
        score += 1.4  # embedded / appositive / relative clause
    if len(sentences) >= 2 and any(
        f" {p} " in f" {s.lower()} " for s in sentences[1:] for p in ("he", "she", "it", "they", "his", "her", "its")
    ):
        score += 1.3  # cross-sentence pronoun coreference
    if any(v in low for v in (" wrote ", " built ", " made ", " became ", " began ", " took ", " gave ", " found ")):
        score += 0.9  # irregular verb morphology

    # Measure current Wernicke uncertainty / coverage gaps (true active learning!)
    if wernicke is not None:
        missed_sents = 0
        low_conf_clauses = 0
        for s in sentences[:4]:
            toks, _, clauses = wernicke.parse_sentence(s)
            if len(toks) >= 8 and not clauses:
                missed_sents += 1
            for cl in clauses:
                if cl.voice_confidence < 0.75 or (not cl.agent_span and not cl.patient_span):
                    low_conf_clauses += 1
        score += 0.8 * missed_sents + 0.4 * low_conf_clauses

    return round(score, 4)


def sample_hard_wikipedia_paragraphs(
    wiki_dump_path: str | Path,
    *,
    wernicke: CorticalGrammarModel | None = None,
    target_count: int = 400,
    scan_limit: int = 6_000,
    max_sentences_per_para: int = 4,
    skip_titles: set[str] | None = None,
) -> list[tuple[str, str, float, list[str]]]:
    """Stream Simple Wikipedia and select the highest-value hard paragraphs via active uncertainty."""
    skip = skip_titles or set()
    candidates: list[tuple[float, str, str, list[str]]] = []
    scanned = 0

    for title, _cid, _lead, sents in iter_wikipedia_prose(
        Path(wiki_dump_path),
        max_articles=scan_limit,
        max_sentences_per_article=max_sentences_per_para,
    ):
        scanned += 1
        if title in skip or title.lower().startswith(("list of ", "disambiguation", "category:")):
            continue
        clean_sents = [s for s in sents if 5 <= len(s.split()) <= 42]
        if len(clean_sents) < 2:
            continue
        diff = score_paragraph_difficulty(clean_sents, wernicke=wernicke)
        if diff >= 1.5:
            split = _split_for_title(title)
            candidates.append((diff, title, split, clean_sents))
        if len(candidates) >= target_count * 4 and scanned >= max(2000, target_count * 5):
            break

    # Sort by difficulty descending, keeping balanced ~85% train / 15% test
    candidates.sort(key=lambda item: -item[0])
    want_test = max(20, round(target_count * 0.15))
    want_train = max(1, target_count - want_test)
    picked_train: list[tuple[str, str, float, list[str]]] = []
    picked_test: list[tuple[str, str, float, list[str]]] = []
    for diff, title, split, sents in candidates:
        if split == "test" and len(picked_test) < want_test:
            picked_test.append((title, split, diff, sents))
        elif split == "train" and len(picked_train) < want_train:
            picked_train.append((title, split, diff, sents))
        if len(picked_train) >= want_train and len(picked_test) >= want_test:
            break
    return picked_train + picked_test


# ---------------------------------------------------------------------------
# Batched Gemini 3.1 Flash-Lite Tutor Collection (Resumable JSONL + Cost Cap)
# ---------------------------------------------------------------------------


def load_tutor_dataset(path: str | Path) -> list[TutorParagraphExample]:
    p = Path(path)
    if not p.exists():
        return []
    out: list[TutorParagraphExample] = []
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            try:
                out.append(TutorParagraphExample.from_dict(json.loads(s)))
            except (json.JSONDecodeError, KeyError, TypeError):
                continue
    return out


def _annotate_batch(
    bridge: LLMBridge,
    batch: list[tuple[str, str, float, list[str]]],
    tutor_model: str,
) -> tuple[list[TutorParagraphExample], int, int]:
    """Send one batch of paragraphs to Gemini 3.1 Flash-Lite and parse structured facts."""
    payload = [
        {
            "id": idx,
            "title": title,
            "sentences": [{"sent_idx": si, "text": st} for si, st in enumerate(sents)],
        }
        for idx, (title, _, _, sents) in enumerate(batch)
    ]
    user_prompt = json.dumps(payload, ensure_ascii=False)
    est_in_tokens = (len(_TUTOR_SYSTEM_PROMPT) + len(user_prompt)) // 4
    raw = bridge.generate_text(
        user_prompt,
        system_instruction=_TUTOR_SYSTEM_PROMPT,
        temperature=0.0,
    )
    est_out_tokens = len(raw) // 4
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1]
        cleaned = cleaned.removesuffix("```")
        cleaned = cleaned.strip()

    parsed = json.loads(cleaned)
    items = parsed.get("items", []) if isinstance(parsed, dict) else []
    by_id: dict[int, list[TutorFact]] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        bid = int(item.get("id", -1))
        facts: list[TutorFact] = []
        for f_raw in item.get("facts", []):
            if not isinstance(f_raw, dict):
                continue
            tf = TutorFact.from_dict(f_raw)
            if tf.subject and tf.action_lemma and (tf.object or tf.oblique):
                facts.append(tf)
        by_id[bid] = facts

    examples: list[TutorParagraphExample] = []
    for idx, (title, split, diff, sents) in enumerate(batch):
        facts = by_id.get(idx, [])
        # Clamp sentence indices safely
        valid_facts = [f for f in facts if 0 <= f.sent_idx < len(sents)]
        if valid_facts:
            examples.append(
                TutorParagraphExample(
                    title=title,
                    split=split,
                    difficulty_score=diff,
                    sentences=sents,
                    facts=valid_facts,
                    tutor_model=tutor_model,
                )
            )
    return examples, est_in_tokens, est_out_tokens


def collect_tutor_dataset(
    wiki_dump_path: str | Path,
    output_jsonl: str | Path,
    *,
    wernicke_model_path: str | Path | None = None,
    tutor_model: str = DEFAULT_TUTOR_MODEL,
    backend: str = "vertex",
    max_paragraphs: int = 400,
    batch_size: int = 5,
    workers: int = 4,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Collect a resumable active-learning tutor dataset from Simple Wikipedia via Gemini 3.1 Flash-Lite."""
    t0 = time.perf_counter()
    out_path = Path(output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    existing = load_tutor_dataset(out_path)
    seen_titles = {ex.title for ex in existing}
    remaining = max(0, max_paragraphs - len(existing))

    def _log(msg: str) -> None:
        if log is not None:
            log(msg)

    if remaining == 0:
        _log(f"Tutor dataset already has {len(existing)} paragraphs at {out_path} — reusing cached file.")
        return {
            "output_path": str(out_path),
            "tutor_model": tutor_model,
            "total_paragraphs": len(existing),
            "new_paragraphs": 0,
            "train_paragraphs": sum(1 for e in existing if e.split == "train"),
            "test_paragraphs": sum(1 for e in existing if e.split == "test"),
            "total_facts": sum(len(e.facts) for e in existing),
            "est_cost_usd": 0.0,
            "elapsed_seconds": 0.0,
        }

    wernicke = (
        CorticalGrammarModel.load(wernicke_model_path)
        if wernicke_model_path is not None and Path(wernicke_model_path).exists()
        else None
    )
    _log(f"Active-sampling {remaining} hard Wikipedia paragraphs (already cached: {len(existing)})...")
    sampled = sample_hard_wikipedia_paragraphs(
        wiki_dump_path,
        wernicke=wernicke,
        target_count=remaining,
        scan_limit=max(4_000, remaining * 12),
        skip_titles=seen_titles,
    )
    _log(
        f"Selected {len(sampled)} hard paragraphs "
        f"({sum(1 for _, sp, _, _ in sampled if sp == 'train')} train / "
        f"{sum(1 for _, sp, _, _ in sampled if sp == 'test')} held-out test)."
    )

    batches = [sampled[i : i + batch_size] for i in range(0, len(sampled), batch_size)]
    cfg = LLMBridgeConfig(backend=backend, chat_model=tutor_model)

    total_in_tok = 0
    total_out_tok = 0
    new_examples: list[TutorParagraphExample] = []
    failed_batches = 0

    def _run_one(b_idx: int, batch: list[tuple[str, str, float, list[str]]]) -> tuple[int, list[TutorParagraphExample], int, int]:
        bridge = LLMBridge(cfg)
        exs, tin, tout = _annotate_batch(bridge, batch, tutor_model)
        return b_idx, exs, tin, tout

    with (
        out_path.open("a", encoding="utf-8") as fh,
        concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool,
    ):
        futs = {pool.submit(_run_one, idx, b): idx for idx, b in enumerate(batches)}
        for done, fut in enumerate(concurrent.futures.as_completed(futs), start=1):
            try:
                _, exs, tin, tout = fut.result()
                total_in_tok += tin
                total_out_tok += tout
                for ex in exs:
                    fh.write(json.dumps(ex.to_dict(), ensure_ascii=False) + "\n")
                    new_examples.append(ex)
                fh.flush()
            except (json.JSONDecodeError, KeyError, TypeError, ValueError, RuntimeError, OSError) as exc:
                failed_batches += 1
                _log(f"  [batch {futs[fut]}] skipped due to parse/API error: {type(exc).__name__}: {str(exc)[:120]}")
            if done % 10 == 0 or done == len(batches):
                est_usd = (total_in_tok / 1_000_000) * _PRICE_IN_PER_1M + (total_out_tok / 1_000_000) * _PRICE_OUT_PER_1M
                _log(
                    f"  Progress: {done}/{len(batches)} batches | +{len(new_examples)} paragraphs | "
                    f"~{total_in_tok // 1000}k in / ~{total_out_tok // 1000}k out tokens (~${est_usd:.3f})"
                )

    all_examples = existing + new_examples
    est_usd = (total_in_tok / 1_000_000) * _PRICE_IN_PER_1M + (total_out_tok / 1_000_000) * _PRICE_OUT_PER_1M
    return {
        "output_path": str(out_path),
        "tutor_model": tutor_model,
        "total_paragraphs": len(all_examples),
        "new_paragraphs": len(new_examples),
        "failed_batches": failed_batches,
        "train_paragraphs": sum(1 for e in all_examples if e.split == "train"),
        "test_paragraphs": sum(1 for e in all_examples if e.split == "test"),
        "total_facts": sum(len(e.facts) for e in all_examples),
        "est_input_tokens": total_in_tok,
        "est_output_tokens": total_out_tok,
        "est_cost_usd": round(est_usd, 4),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Span-to-Token Alignment (Converts Tutor JSON into 0-LLM Column Supervision)
# ---------------------------------------------------------------------------


def find_span_token_range(forms: Sequence[str], span_text: str) -> tuple[int, int] | None:
    """Locate verbatim ``span_text`` inside tokenized ``forms`` -> inclusive ``(start, end)``."""
    clean = span_text.strip()
    if not clean:
        return None
    sub = [t.lower() for t in tokenize_sentence(clean) if t.strip()]
    if not sub:
        return None
    low_forms = [f.lower() for f in forms]
    m = len(sub)
    n = len(low_forms)
    for i in range(n - m + 1):
        if low_forms[i : i + m] == sub:
            return (i, i + m - 1)
    # Fallback: match single head word (last alphanumeric token of span)
    head = next((t for t in reversed(sub) if any(ch.isalnum() for ch in t)), "")
    if head:
        for i, tok in enumerate(low_forms):
            if tok == head:
                return (i, i)
    return None


def align_tutor_examples_to_supervision(
    examples: Sequence[TutorParagraphExample],
) -> list[dict[str, Any]]:
    """Align tutor facts onto token indices for direct 0-LLM Wernicke sparse-SDR training."""
    aligned_sentences: list[dict[str, Any]] = []
    for ex in examples:
        by_sent: dict[int, list[TutorFact]] = {}
        for f in ex.facts:
            if 0 <= f.sent_idx < len(ex.sentences):
                by_sent.setdefault(f.sent_idx, []).append(f)
        for s_idx, facts in sorted(by_sent.items()):
            sent_text = ex.sentences[s_idx]
            forms = tokenize_sentence(sent_text)
            if len(forms) < 3:
                continue
            pred_records: list[dict[str, Any]] = []
            for f in facts:
                p_rng = find_span_token_range(forms, f.predicate_span)
                if p_rng is None:
                    # Try matching action_lemma directly in sentence tokens
                    p_rng = find_span_token_range(forms, f.action_lemma.replace("_", " "))
                if p_rng is None:
                    continue
                p_idx = p_rng[1]  # head token of predicate span
                s_rng = find_span_token_range(forms, f.subject_span) or find_span_token_range(forms, f.subject)
                o_rng = find_span_token_range(forms, f.object_span) or find_span_token_range(forms, f.object)
                ob_rng = find_span_token_range(forms, f.oblique_span) or find_span_token_range(forms, f.oblique)
                if s_rng is None and o_rng is None:
                    continue
                # Determine voice: copular/attribute vs active vs passive
                is_passive = any(
                    forms[k].lower() in {"was", "were", "is", "are", "been", "be"}
                    for k in range(max(0, p_idx - 3), p_idx)
                ) and (
                    f.frame_type == "EVENT"
                    and (forms[p_idx].lower().endswith(("ed", "en", "t")) or (s_rng is not None and s_rng[0] > p_idx))
                )
                pred_records.append(
                    {
                        "pred_idx": p_idx,
                        "frame_type": f.frame_type,
                        "action_lemma": f.action_lemma,
                        "voice": "PRED_PASSIVE" if is_passive else "PRED_ACTIVE",
                        "subject_range": s_rng,
                        "object_range": o_rng,
                        "oblique_range": ob_rng,
                        "polarity": f.polarity,
                    }
                )
            if pred_records:
                aligned_sentences.append(
                    {
                        "title": ex.title,
                        "sentence": sent_text,
                        "forms": forms,
                        "predicates": pred_records,
                    }
                )
    return aligned_sentences

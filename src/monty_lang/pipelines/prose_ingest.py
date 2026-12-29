"""Native WordNet & Simple Wikipedia Prose -> Learned Cortical Reader -> Stage 3 EventFrameStore.

Feeds real encyclopedic prose and definitions directly into a :class:`CorticalStore`
with **zero LLM calls**, **zero regex grammar trees**, and **zero SQLite**:

1. **WordNet Definitions** (``english-wordnet-2024.xml.gz``): populates missing concept
   definitions so everyday nouns (``joke``, ``planet``, ``radium``, …) have crisp
   lexical grounding even when a Wikipedia lead is short or absent.
2. **Simple Wikipedia Prose** (``simplewiki-latest-pages-articles.xml.bz2``):
   - Extracts clean article lead + opening body paragraphs (reusing ``bulk_ingest``'s
     wikitext cleaner) and stores the grounded lead definition on each matching concept.
   - Runs Monty's 4-column learned :class:`CorticalGrammarModel` (trained on
     ``UD_English-EWT``) in parallel across CPU workers to extract active/passive
     unified clauses, negation polarity, and cross-sentence STM pronoun links.
   - Persists every extracted clause natively into ``CorticalStore``'s Stage 3 mmap
     :class:`EventFrameStore` (O(1) entity & frame posting lists, CRC32 headers) plus
     a Stage 3 65,536-bit :class:`RolePermutationTable`.
"""

from __future__ import annotations

import bz2
import gzip
import html
import os
import re
import time
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from monty_lang.learning.cortical_reader import (
    ROLE_ID_ACTION,
    ROLE_ID_AGENT,
    ROLE_ID_OBLIQUE,
    ROLE_ID_PATIENT,
    ROLE_ID_POLARITY,
    CorticalGrammarModel,
    CorticalReadingSession,
    split_paragraphs_and_sentences,
)
from monty_lang.naming import slugify as _slugify
from monty_lang.pipelines.bulk_ingest import (
    _replace_links,
    _strip_balanced,
    is_disambiguation_page,
)
from monty_lang.storage import CorticalStore, EncoderMetadata
from monty_lang.storage.event_frames import (
    ALIGNMENT_DTYPE,
    BINDING_DTYPE,
    CONSTRUCTION_DTYPE,
    EVENT_FRAME_DTYPE,
    EVENT_INSTANCE_DTYPE,
    MENTION_DTYPE,
    MENTION_SLOT_DTYPE,
    U32_DTYPE,
    EventFrameStore,
    _pack_postings,
    _SymbolIndex,
)
from monty_lang.storage.role_binding import DEFAULT_SDR_BITS, RolePermutationTable

# Additional universal Stage 3 role IDs for persisted prose EventFrames
ROLE_ID_TOPIC = 7
ROLE_ID_PREDICATE = 2  # alias of ROLE_ID_ACTION

_MAX_PROSE_WIKITEXT_CHARS = 24_000
_MAX_LEAD_DESC_CHARS = 420
_REDIRECT_RE = re.compile(r"^\s*#redirect\s*\[\[", re.IGNORECASE)


@dataclass
class ProseIngestReport:
    """Summary metrics for one WordNet + Wikipedia prose ingest run."""

    store_dir: str
    wordnet_defs_added: int = 0
    wiki_articles_scanned: int = 0
    wiki_articles_parsed: int = 0
    descriptions_updated: int = 0
    event_frames_count: int = 0
    event_instances_count: int = 0
    event_entities_count: int = 0
    elapsed_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Clean Multi-Paragraph Wikipedia Prose Extractor
# ---------------------------------------------------------------------------


def clean_wikipedia_prose(wikitext: str, *, max_sentences: int = 6) -> tuple[str, list[str]]:
    """Extract clean lead description + up to ``max_sentences`` prose sentences from wikitext."""
    text = wikitext[:_MAX_PROSE_WIKITEXT_CHARS]
    text = re.sub(r"<!--.*?(?:-->|\Z)", "", text, flags=re.DOTALL)
    text = _strip_balanced(text, "{{", "}}")
    text = _strip_balanced(text, "{|", "|}")
    text = re.sub(r"<ref\b[^>]*/>", "", text, flags=re.IGNORECASE)
    text = re.sub(r"<ref\b[^>]*>.*?(?:</ref\s*>|\Z)", "", text, flags=re.IGNORECASE | re.DOTALL)
    text = _replace_links(text)
    # Drop References / See also / External links sections onward
    text = re.split(
        r"^==+\s*(?:References|See also|External links|Notes|Sources|Further reading|Other websites)\b",
        text,
        maxsplit=1,
        flags=re.IGNORECASE | re.MULTILINE,
    )[0]
    text = re.sub(r"^=+[^=\n]+=+\s*$", "\n\n", text, flags=re.MULTILINE)
    text = re.sub(r"\[(?:https?:)?//\S+\s*([^\]\n]*)\]", r"\1", text)
    text = re.sub(r"<[^<>]*>|'{2,}|__[A-Z]+__", "", text)
    text = html.unescape(text)
    text = re.sub(r"\(\s*[,;]?\s*\)", "", text)

    # Keep genuine prose paragraphs (skip bullet lists / tables / headings)
    paras: list[str] = []
    for raw_p in text.split("\n"):
        line = re.sub(r"\s+", " ", raw_p).strip()
        if not line or len(line) < 25:
            continue
        if line[0] in "*#:;|![]{}":
            continue
        paras.append(line)
        if len(paras) >= 5:
            break

    if not paras:
        return "", []

    joined = "\n\n".join(paras)
    sent_pairs = split_paragraphs_and_sentences(joined)
    sentences: list[str] = []
    for _, s in sent_pairs:
        s_clean = s.strip()
        if len(s_clean) < 18 or len(s_clean) > 360:
            continue
        if not any(ch.isalpha() for ch in s_clean):
            continue
        sentences.append(s_clean)
        if len(sentences) >= max_sentences:
            break

    if not sentences:
        return "", []

    # Build concise lead description from the first 1-2 sentences
    lead = sentences[0]
    if len(sentences) > 1 and len(lead) + len(sentences[1]) + 1 <= _MAX_LEAD_DESC_CHARS:
        lead = f"{lead} {sentences[1]}"
    if len(lead) > _MAX_LEAD_DESC_CHARS:
        lead = lead[: _MAX_LEAD_DESC_CHARS - 1].rsplit(" ", 1)[0] + "…"
    return lead, sentences


def iter_wikipedia_prose(
    dump_path: Path,
    *,
    max_articles: int | None = None,
    max_sentences_per_article: int = 6,
) -> Iterator[tuple[str, str, str, list[str]]]:
    """Stream ``(title, concept_id, lead_desc, sentences)`` from a MediaWiki XML dump."""
    opener = bz2.open if dump_path.suffix == ".bz2" else gzip.open if dump_path.suffix == ".gz" else open
    yielded = 0
    with opener(dump_path, "rb") as fh:
        title = ""
        ns = ""
        is_redirect = False
        for _, elem in ET.iterparse(fh, events=("end",)):
            tag = elem.tag.rsplit("}", 1)[-1]
            if tag == "title":
                title = elem.text or ""
            elif tag == "ns":
                ns = (elem.text or "").strip()
            elif tag == "redirect":
                is_redirect = True
            elif tag == "text":
                if ns == "0" and not is_redirect and title and ":" not in title:
                    wt = elem.text or ""
                    if wt and not _REDIRECT_RE.match(wt) and not is_disambiguation_page(title, wt):
                        lead, sents = clean_wikipedia_prose(wt, max_sentences=max_sentences_per_article)
                        if lead and sents:
                            cid = _slugify(title)
                            if cid:
                                yield title, cid, lead, sents
                                yielded += 1
                                if max_articles is not None and yielded >= max_articles:
                                    elem.clear()
                                    return
                elem.clear()
            elif tag == "page":
                title = ""
                ns = ""
                is_redirect = False
                elem.clear()


# ---------------------------------------------------------------------------
# WordNet Gloss Extractor (Zero LLM, Zero External DB)
# ---------------------------------------------------------------------------


def load_wordnet_definitions(wordnet_path: Path) -> dict[str, str]:
    """Extract ``slug -> primary gloss definition`` from Open English WordNet XML (.xml.gz)."""
    if not wordnet_path.exists():
        return {}
    synset_def: dict[str, str] = {}
    lemma_synset: dict[str, str] = {}
    opener = gzip.open if wordnet_path.suffix == ".gz" else open
    with opener(wordnet_path, "rb") as fh:
        cur_lemma = ""
        cur_synset_id = ""
        for event, elem in ET.iterparse(fh, events=("start", "end")):
            tag = elem.tag.rsplit("}", 1)[-1]
            if event == "start":
                if tag == "Synset":
                    cur_synset_id = elem.attrib.get("id", "")
                elif tag == "Lemma":
                    cur_lemma = elem.attrib.get("writtenForm", "")
                elif tag == "Sense" and cur_lemma:
                    sid = elem.attrib.get("synset", "")
                    slug = _slugify(cur_lemma)
                    if slug and sid and slug not in lemma_synset:
                        lemma_synset[slug] = sid
            else:
                if tag == "Definition" and cur_synset_id and cur_synset_id not in synset_def:
                    txt = (elem.text or "").strip()
                    if txt:
                        synset_def[cur_synset_id] = txt
                elif tag in ("Synset", "LexicalEntry"):
                    cur_lemma = ""
                    cur_synset_id = ""
                    elem.clear()

    defs: dict[str, str] = {}
    for slug, sid in lemma_synset.items():
        gloss = synset_def.get(sid)
        if gloss:
            defs[slug] = gloss[:_MAX_LEAD_DESC_CHARS]
    return defs


# ---------------------------------------------------------------------------
# Parallel Cortical Grammar Worker (6 MB .npz Loaded Once per Worker)
# ---------------------------------------------------------------------------

_WORKER_GRAMMAR: CorticalGrammarModel | None = None
_WORKER_ROLE_TABLE: RolePermutationTable | None = None


def _init_worker(model_path: str) -> None:
    global _WORKER_GRAMMAR, _WORKER_ROLE_TABLE
    _WORKER_GRAMMAR = CorticalGrammarModel.load(model_path)
    _WORKER_ROLE_TABLE = RolePermutationTable.in_memory(sdr_bits=DEFAULT_SDR_BITS)


def _parse_article_batch(
    batch: list[tuple[str, str, list[str]]],
) -> list[tuple[str, str, str, str, str, str, str, int, str]]:
    """Parse a batch of ``(title, cid, sentences)`` into compact event tuples.

    Returns tuples of:
      ``(article_cid, action_stem, action_surface, agent, patient, time_ob, place_ob, polarity, sentence)``
    """
    assert _WORKER_GRAMMAR is not None
    assert _WORKER_ROLE_TABLE is not None
    out: list[tuple[str, str, str, str, str, str, str, int, str]] = []
    for title, cid, sentences in batch:
        sess = CorticalReadingSession(_WORKER_GRAMMAR, role_table=_WORKER_ROLE_TABLE)
        # Seed ReadingSTM with the article title as the initial discourse topic
        sess.stm.observe(title, upos="PROPN", role="AGENT", sentence_idx=-1)
        if title.lower() in sess.stm.entities:
            sess.stm.entities[title.lower()].salience = 1.6
        passage = "\n\n".join(sentences)
        events = sess.read_passage(passage)
        for ev in events:
            if not ev.action_stem:
                continue
            # Keep informative events with at least one bound participant or oblique
            if not (ev.agent or ev.patient or ev.obliques):
                continue
            time_ob = ""
            place_ob = ""
            other_ob = ""
            for prep, span in ev.obliques:
                ob_str = f"{prep} {span}".strip()
                if not time_ob and any(ch.isdigit() for ch in span):
                    time_ob = ob_str
                elif not place_ob and prep in {"in", "at", "on", "from", "to", "near", "across"}:
                    place_ob = ob_str
                elif not other_ob:
                    other_ob = ob_str
            if not place_ob and other_ob:
                place_ob = other_ob
            out.append(
                (
                    cid,
                    ev.action_stem,
                    ev.action,
                    ev.agent,
                    ev.patient,
                    time_ob,
                    place_ob,
                    ev.polarity,
                    ev.sentence,
                )
            )
    return out


# ---------------------------------------------------------------------------
# Build Native Stage 3 Binary Mmap EventFrameStore from Parsed Prose Events
# ---------------------------------------------------------------------------


def build_prose_event_frame_store(
    raw_events: list[tuple[str, str, str, str, str, str, str, int, str]],
    *,
    concept_resolver: Callable[[str], str | None] | None = None,
) -> EventFrameStore:
    """Pack parsed cortical prose events directly into a native Stage 3 :class:`EventFrameStore`."""
    if not raw_events:
        return EventFrameStore.empty()

    # Create one EventFrame per unique action stem (sorted by frequency desc)
    stem_counts = Counter(e[1] for e in raw_events)
    frame_labels = [stem for stem, _ in stem_counts.most_common()]
    frame_to_id = {lbl: idx for idx, lbl in enumerate(frame_labels)}

    patterns = _SymbolIndex()
    roles_sym = _SymbolIndex()
    for r_id, r_name in (
        (ROLE_ID_AGENT, "AGENT"),
        (ROLE_ID_ACTION, "ACTION"),
        (ROLE_ID_PATIENT, "PATIENT"),
        (ROLE_ID_OBLIQUE, "OBLIQUE"),
        (ROLE_ID_POLARITY, "POLARITY"),
        (ROLE_ID_TOPIC, "TOPIC"),
    ):
        while len(roles_sym) <= r_id:
            roles_sym.intern(f"role_{len(roles_sym)}")
        roles_sym.list[r_id] = r_name
        roles_sym.map[r_name] = r_id

    entities = _SymbolIndex()
    evidence = _SymbolIndex()
    times = _SymbolIndex()
    places = _SymbolIndex()

    canonical_roles = (ROLE_ID_AGENT, ROLE_ID_PATIENT, ROLE_ID_OBLIQUE, ROLE_ID_POLARITY, ROLE_ID_TOPIC)
    n_frames = len(frame_labels)
    frames_arr = np.empty(n_frames, dtype=EVENT_FRAME_DTYPE)
    event_roles_list: list[int] = []
    constructions_list: list[tuple[int, int, int, int, float, int]] = []
    alignments_list: list[tuple[int, int, float]] = []

    for fid, stem in enumerate(frame_labels):
        r_off = len(event_roles_list)
        event_roles_list.extend(canonical_roles)
        pid = patterns.intern(f"prose:{stem}")
        c_off = len(constructions_list)
        a_off = len(alignments_list)
        for slot_i, role_id in enumerate(canonical_roles):
            alignments_list.append((slot_i, role_id, 1.0))
        constructions_list.append((pid, fid, a_off, len(canonical_roles), 1.0, int(stem_counts[stem])))
        frames_arr[fid] = (fid, int(stem_counts[stem]), r_off, len(canonical_roles), c_off, 1)

    n_inst = len(raw_events)
    inst_arr = np.empty(n_inst, dtype=EVENT_INSTANCE_DTYPE)
    mentions_arr = np.empty(n_inst, dtype=MENTION_DTYPE)
    bindings_rows: list[tuple[int, int]] = []
    mention_slot_rows: list[tuple[int, int]] = []

    def _resolve_label(span: str) -> str:
        clean = span.strip()
        if not clean:
            return ""
        if concept_resolver is not None:
            resolved = concept_resolver(clean)
            if resolved:
                return resolved
        return clean

    for idx, (art_cid, stem, _act_surf, agent, patient, time_ob, place_ob, polarity, sent) in enumerate(raw_events):
        fid = frame_to_id[stem]
        # Store ONLY an opaque external provenance ID — NEVER raw English prose text!
        prov_id = f"wiki:{art_cid or 'doc'}:{idx}"
        ev_id = evidence.intern(prov_id)
        tm_id = times.intern(time_ob) if time_ob else 0
        pl_id = places.intern(place_ob) if place_ob else 0

        b_off = len(bindings_rows)
        seen_pairs: set[tuple[int, int]] = set()

        def _add_binding(role_id: int, val: str, _seen: set[tuple[int, int]] = seen_pairs) -> None:
            if not val:
                return
            eid = entities.intern(val)
            pair = (role_id, eid)
            if pair not in _seen:
                _seen.add(pair)
                bindings_rows.append(pair)

        # Bind canonical entity IDs AND surface forms for O(1) lookup by concept ID
        if agent:
            ag_res = _resolve_label(agent)
            _add_binding(ROLE_ID_AGENT, ag_res)
            if ag_res != agent:
                _add_binding(ROLE_ID_AGENT, agent)
        if patient:
            pt_res = _resolve_label(patient)
            _add_binding(ROLE_ID_PATIENT, pt_res)
            if pt_res != patient:
                _add_binding(ROLE_ID_PATIENT, patient)
        if time_ob:
            _add_binding(ROLE_ID_OBLIQUE, time_ob)
        if place_ob:
            _add_binding(ROLE_ID_OBLIQUE, place_ob)
            # Also bind canonical concept inside oblique (e.g. "in the Solar System" -> "solar_system")
            stripped_pl = place_ob.split(" ", 1)[1] if " " in place_ob else place_ob
            pl_res = _resolve_label(stripped_pl)
            if pl_res and pl_res != place_ob:
                _add_binding(ROLE_ID_OBLIQUE, pl_res)
        if polarity < 0:
            _add_binding(ROLE_ID_POLARITY, "NEGATED")
        if art_cid:
            _add_binding(ROLE_ID_TOPIC, art_cid)

        # Ground multi-word & capitalized entity mentions inside the sentence into TOPIC bindings
        # so O(1) entity posting lists find the event from any participating concept (e.g.
        # "solar_system" in "Jupiter is the largest planet in the Solar System.").
        if concept_resolver is not None:
            raw_words = [w.strip(".,;:!?\"'()[]{}") for w in sent.split()]
            n_w = len(raw_words)
            for wi in range(n_w):
                if not raw_words[wi] or not raw_words[wi][0].isalnum():
                    continue
                for wlen in (3, 2):
                    if wi + wlen <= n_w:
                        cand = " ".join(raw_words[wi : wi + wlen])
                        if any(ch.isupper() for ch in cand) or wlen == 2:
                            res_cid = concept_resolver(cand)
                            if res_cid:
                                _add_binding(ROLE_ID_TOPIC, res_cid)
                                break
                if raw_words[wi][0].isupper() and len(raw_words[wi]) >= 4:
                    res_cid = concept_resolver(raw_words[wi])
                    if res_cid:
                        _add_binding(ROLE_ID_TOPIC, res_cid)

        b_len = len(bindings_rows) - b_off
        inst_arr[idx] = (fid, ev_id, tm_id, pl_id, b_off, b_len)
        pid = patterns.get_id(f"prose:{stem}")
        mentions_arr[idx] = (pid, 0, 0)

    constructions_arr = np.array(constructions_list, dtype=CONSTRUCTION_DTYPE)
    alignments_arr = np.array(alignments_list, dtype=ALIGNMENT_DTYPE)
    event_roles_arr = np.array(event_roles_list, dtype=U32_DTYPE)
    bindings_arr = np.array(bindings_rows, dtype=BINDING_DTYPE) if bindings_rows else np.empty(0, dtype=BINDING_DTYPE)
    mention_slots_arr = (
        np.array(mention_slot_rows, dtype=MENTION_SLOT_DTYPE)
        if mention_slot_rows
        else np.empty(0, dtype=MENTION_SLOT_DTYPE)
    )

    pat_buckets: list[list[int]] = [[] for _ in range(len(patterns))]
    for cidx in range(int(constructions_arr.shape[0])):
        pat_buckets[int(constructions_arr[cidx]["pattern"])].append(cidx)
    pat_span, pat_post = _pack_postings(pat_buckets)

    ent_buckets: list[list[int]] = [[] for _ in range(len(entities))]
    frm_buckets: list[list[int]] = [[] for _ in range(n_frames)]
    for iid in range(n_inst):
        row = inst_arr[iid]
        frm_buckets[int(row["frame"])].append(iid)
        off, length = int(row["bindings_offset"]), int(row["bindings_length"])
        for b in bindings_arr[off : off + length]:
            ent_buckets[int(b["entity"])].append(iid)
    ent_span, ent_post = _pack_postings(ent_buckets)
    frm_span, frm_post = _pack_postings(frm_buckets)

    return EventFrameStore(
        frames=frames_arr,
        event_roles=event_roles_arr,
        constructions=constructions_arr,
        alignments=alignments_arr,
        instances=inst_arr,
        bindings=bindings_arr,
        pattern_span=pat_span,
        pattern_postings=pat_post,
        entity_span=ent_span,
        entity_postings=ent_post,
        frame_span=frm_span,
        frame_postings=frm_post,
        patterns=patterns,
        roles=roles_sym,
        entities=entities,
        evidence=evidence,
        times=times,
        places=places,
        frame_labels=frame_labels,
        mentions=mentions_arr,
        mention_slots=mention_slots_arr,
        read_only=False,
    )


# ---------------------------------------------------------------------------
# End-to-End Prose + WordNet Ingest Pipeline
# ---------------------------------------------------------------------------


def ingest_prose_into_store(
    store_dir: str | Path,
    *,
    encoder: EncoderMetadata,
    reader_model_path: str | Path,
    wikipedia_dump: str | Path | None = None,
    wordnet_xml: str | Path | None = None,
    max_articles: int = 20_000,
    max_sentences_per_article: int = 5,
    workers: int | None = None,
    log: Callable[[str], None] | None = None,
) -> ProseIngestReport:
    """Enrich an existing :class:`CorticalStore` with WordNet definitions & Stage 3 Wikipedia EventFrames."""
    t0 = time.perf_counter()
    report = ProseIngestReport(store_dir=str(store_dir))
    n_workers = workers or max(1, min(6, (os.cpu_count() or 2) - 1))

    def _log(msg: str) -> None:
        if log is not None:
            log(msg)

    with CorticalStore.open(store_dir, encoder=encoder, read_only=False) as store:
        existing_labels = set(store.iter_labels())
        _log(f"Opened store ({len(existing_labels):,} existing concepts)")

        # 1. WordNet definitions for concepts currently missing a description
        if wordnet_xml is not None and Path(wordnet_xml).exists():
            _log(f"Loading WordNet glosses from {wordnet_xml}...")
            wn_defs = load_wordnet_definitions(Path(wordnet_xml))
            wn_added = 0
            for cid, gloss in wn_defs.items():
                if cid not in existing_labels:
                    continue
                rec = store.get(cid)
                if rec is not None and not rec.description:
                    store.upsert(cid, description=gloss, family=rec.family, facts=rec.facts)
                    wn_added += 1
            store.flush()
            report.wordnet_defs_added = wn_added
            _log(f"Added {wn_added:,} WordNet definitions to existing concepts")

        # 2. Stream Simple Wikipedia prose & run 4-column Cortical Grammar Reader in parallel
        raw_events: list[tuple[str, str, str, str, str, str, str, int, str]] = []
        if wikipedia_dump is not None and Path(wikipedia_dump).exists():
            _log(f"Streaming up to {max_articles:,} Simple Wikipedia articles with {n_workers} worker(s)...")
            batch: list[tuple[str, str, list[str]]] = []
            desc_updates: list[tuple[str, str]] = []
            batch_size = 128

            def _submit_all() -> None:
                nonlocal batch
                if not batch:
                    return
                if n_workers <= 1:
                    _init_worker(str(reader_model_path))
                    raw_events.extend(_parse_article_batch(batch))
                batch = []

            if n_workers > 1:
                with ProcessPoolExecutor(
                    max_workers=n_workers,
                    initializer=_init_worker,
                    initargs=(str(reader_model_path),),
                ) as pool:
                    futures = []
                    for title, cid, lead, sents in iter_wikipedia_prose(
                        Path(wikipedia_dump),
                        max_articles=max_articles,
                        max_sentences_per_article=max_sentences_per_article,
                    ):
                        report.wiki_articles_scanned += 1
                        if cid in existing_labels:
                            desc_updates.append((cid, lead))
                        batch.append((title, cid, sents))
                        if len(batch) >= batch_size:
                            futures.append(pool.submit(_parse_article_batch, batch))
                            batch = []
                            # Drain finished futures periodically to cap RAM
                            if len(futures) >= n_workers * 3:
                                raw_events.extend(futures.pop(0).result())
                                report.wiki_articles_parsed += batch_size
                                if report.wiki_articles_parsed % 2560 == 0:
                                    _log(
                                        f"  parsed {report.wiki_articles_parsed:,} articles -> "
                                        f"{len(raw_events):,} Stage 3 events ({time.perf_counter()-t0:.1f}s)"
                                    )
                    if batch:
                        futures.append(pool.submit(_parse_article_batch, batch))
                        batch = []
                    for fut in futures:
                        raw_events.extend(fut.result())
                    report.wiki_articles_parsed = report.wiki_articles_scanned
            else:
                _init_worker(str(reader_model_path))
                for title, cid, lead, sents in iter_wikipedia_prose(
                    Path(wikipedia_dump),
                    max_articles=max_articles,
                    max_sentences_per_article=max_sentences_per_article,
                ):
                    report.wiki_articles_scanned += 1
                    if cid in existing_labels:
                        desc_updates.append((cid, lead))
                    batch.append((title, cid, sents))
                    if len(batch) >= batch_size:
                        raw_events.extend(_parse_article_batch(batch))
                        batch = []
                _submit_all()
                report.wiki_articles_parsed = report.wiki_articles_scanned

            # Persist Wikipedia lead descriptions onto matching concepts
            _log(f"Updating {len(desc_updates):,} Wikipedia lead descriptions in CorticalStore...")
            for cid, lead in desc_updates:
                rec = store.get(cid)
                if rec is not None:
                    store.upsert(cid, description=lead, family=rec.family, facts=rec.facts)
                    report.descriptions_updated += 1
            store.flush()

        # 3. Pack all extracted prose clauses into native Stage 3 mmap EventFrameStore
        if raw_events:
            _log(f"Packing {len(raw_events):,} clauses into Stage 3 mmap EventFrameStore...")

            def _resolve_concept(span: str) -> str | None:
                slug = _slugify(span)
                if slug in existing_labels:
                    return slug
                aliased = store.resolve_alias(span.lower().strip())
                if aliased and aliased in existing_labels:
                    return aliased
                return None

            ef_store = build_prose_event_frame_store(raw_events, concept_resolver=_resolve_concept)
            store.set_event_frames(ef_store)
            if store.role_binding is None:
                store.set_role_binding(RolePermutationTable.in_memory(sdr_bits=DEFAULT_SDR_BITS))
            report.event_frames_count = ef_store.num_frames
            report.event_instances_count = ef_store.num_instances
            report.event_entities_count = len(ef_store._entities)
            _log(
                f"Saved Stage 3 EventFrameStore: {ef_store.num_frames:,} frames, "
                f"{ef_store.num_instances:,} instances, {len(ef_store._entities):,} entities"
            )

    report.elapsed_seconds = round(time.perf_counter() - t0, 2)
    return report


def strip_raw_prose_from_event_frames(
    store_dir: str | Path,
    *,
    encoder: EncoderMetadata,
) -> dict[str, int]:
    """Replace any raw prose strings in ``EventFrameStore._evidence`` with opaque IDs.

    Preserves 100% of structured integer role bindings (``frame``, ``AGENT``, ``PATIENT``,
    ``OBLIQUE``, ``TIME``, ``PLACE``, ``POLARITY``, ``TOPIC``) while enforcing the clean-brain
    invariant (zero raw English text stored in EventFrameStore).
    """
    with CorticalStore.open(store_dir, encoder=encoder, read_only=False) as store:
        ef = store.event_frames
        if ef is None or ef.num_instances == 0:
            return {"instances": 0, "replaced": 0}
        n_inst = ef.num_instances
        new_ev = _SymbolIndex()
        replaced = 0
        inst_arr = np.array(ef._instances, dtype=EVENT_INSTANCE_DTYPE, copy=True)
        for iid in range(int(inst_arr.shape[0])):
            old_ev_id = int(inst_arr[iid]["evidence_id"])
            old_txt = ef._evidence.label(old_ev_id)
            if old_txt and not old_txt.startswith("wiki:"):
                replaced += 1
            # Derive compact opaque provenance key from TOPIC binding (if present)
            b_off = int(inst_arr[iid]["bindings_offset"])
            b_len = int(inst_arr[iid]["bindings_length"])
            topic_lbl = "doc"
            for b in ef._bindings[b_off : b_off + b_len]:
                if int(b["role"]) == ROLE_ID_TOPIC:
                    topic_lbl = ef._entities.label(int(b["entity"])) or "doc"
                    break
            inst_arr[iid]["evidence_id"] = new_ev.intern(f"wiki:{topic_lbl}:{iid}")

        clean_ef = EventFrameStore(
            frames=np.array(ef._frames, dtype=EVENT_FRAME_DTYPE, copy=True),
            event_roles=np.array(ef._event_roles, dtype=U32_DTYPE, copy=True),
            constructions=np.array(ef._constructions, dtype=CONSTRUCTION_DTYPE, copy=True),
            alignments=np.array(ef._alignments, dtype=ALIGNMENT_DTYPE, copy=True),
            instances=inst_arr,
            bindings=np.array(ef._bindings, dtype=BINDING_DTYPE, copy=True),
            pattern_span=np.array(ef._pattern_span, copy=True),
            pattern_postings=np.array(ef._pattern_postings, dtype=U32_DTYPE, copy=True),
            entity_span=np.array(ef._entity_span, copy=True),
            entity_postings=np.array(ef._entity_postings, dtype=U32_DTYPE, copy=True),
            frame_span=np.array(ef._frame_span, copy=True),
            frame_postings=np.array(ef._frame_postings, dtype=U32_DTYPE, copy=True),
            patterns=_SymbolIndex(ef._patterns.list),
            roles=_SymbolIndex(ef._roles.list),
            entities=_SymbolIndex(ef._entities.list),
            evidence=new_ev,
            times=_SymbolIndex(ef._times.list),
            places=_SymbolIndex(ef._places.list),
            frame_labels=list(ef._frame_labels),
            mentions=np.array(ef._mentions, dtype=MENTION_DTYPE, copy=True),
            mention_slots=np.array(ef._mention_slots, dtype=MENTION_SLOT_DTYPE, copy=True),
            read_only=False,
        )
        store.set_event_frames(clean_ef)
        return {"instances": n_inst, "replaced": replaced}

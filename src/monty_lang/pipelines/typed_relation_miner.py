"""Wikipedia-native 0-LLM typed relation extraction and endpoint-pair induction (Stage 2).

Implements Astra Sections 8.3-8.5 without any LLM or hand-written semantic relation dictionary:
  1. Infobox weak supervision: parses MediaWiki {{Infobox ...}} key-value pairs into grounded
     (subject, infobox_key, object) observations.
  2. Surface construction mining: extracts recurring lexical bridges between grounded linked
     entities ([X] <tokens> [Y]) in article sentences.
  3. Endpoint-pair clustering: aligns surface constructions (in both forward and reversed
     endpoint order) to infobox seed relations and clusters remaining high-support constructions
     into latent induced relation IDs, guarded by a functional-conflict penalty.

Every observation keeps its provenance (page, revision, character span, structural position, excerpt)
and ends up in the brain's :class:`~monty_lang.storage.evidence.EvidenceStore`. Extraction only
describes where a link stands; how much that matters is learned in
:mod:`monty_lang.pipelines.fact_confidence`. Doubtful facts are kept with a low confidence.
"""

from __future__ import annotations

import html
import itertools
import math
import re
from array import array
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from monty_lang.pipelines.fact_confidence import Observations, TypeFeatures, score_facts
from monty_lang.storage.cortical_store import CorticalStore
from monty_lang.storage.evidence import (
    CATEGORY,
    CHANNEL_CONSTRUCTION,
    CHANNEL_INFOBOX,
    FACT_DTYPE,
    FLAG_MULTI_CHANNEL,
    MENTION_DTYPE,
    QUAL_AFTER_DELIMITER,
    QUAL_CLAUSE_BREAK,
    QUAL_EMBEDDED,
    QUAL_NESTED_TEMPLATE,
    QUAL_PARENTHETICAL,
    QUAL_REVERSED_BRIDGE,
    QUAL_SECONDARY_INFOBOX,
    WIKILINK,
    EvidenceStore,
    StringInterner,
)

_MAX_INFOBOX_SCAN = 24_000
_MAX_BODY_SCAN = 8_000

_INFOBOX_NOISE_KEYS = frozenset({
    "image", "images", "image_name", "image_file", "image_size", "image_caption",
    "image_alt", "image_skyline", "image_map", "image_flag", "image_seal", "image_shield",
    "caption", "alt", "logo", "logo_size", "logo_caption", "map", "map_caption",
    "map_size", "pushpin_map", "pushpin_label", "pushpin_map_caption",
    "website", "url", "homepage", "footnotes", "references", "ref", "signature",
    "name", "native_name", "other_name", "other_names", "title", "official_name",
    "common_name", "short_name", "nickname", "width", "height", "px", "color",
    "bgcolor", "align", "style", "coordinates", "coord", "latd", "longd",
    "iso_code", "postal_code", "area_code", "issn", "isbn", "oclc", "doi", "pmid",
    "imdb_id", "commons", "wikisource", "portal", "flag", "seal", "shield",
    "coat_of_arms", "motto", "anthem", "utc_offset", "timezone", "time_zone",
    "population_as_of", "population_note", "area_footnotes", "elevation_footnotes",
    "subdivision_type", "leader_title", "established_title", "blank_name",
    "blank_info", "module", "embed", "child", "misc", "notes", "note",
})

_INFOBOX_NOISE_PREFIXES = (
    "image_", "img_", "map_", "pushpin_", "logo_", "flag_", "coat_", "seal_",
    "shield_", "photo_", "caption_", "alt_", "header", "label", "data", "blank_",
    "module", "embed", "below", "above", "footnote", "ref_", "coord", "lat", "long",
    "utc_", "iso_", "postal_", "area_code", "website", "url_", "signature",
)

_BARE_BRIDGE_STOPS = frozenset({
    "and", "or", "the", "a", "an", "in", "of", "to", "for", "with", "on", "at",
    "by", "from", "as", "is", "was", "are", "were", "be", "been", "also", "then",
    "but", "that", "which", "who", "its", "his", "her", "their", "this", "these",
})

_SKIP_LINK_PREFIXES = frozenset({
    "file", "image", "media", "wikipedia", "wp", "help", "template", "portal", "special",
    "user", "user talk", "talk", "mediawiki", "module", "draft", "timedtext", "book",
    "wiktionary", "wikt", "commons", "meta", "wikidata", "d", "q", "s", "b", "v", "n",
    "voy", "species", "incubator", "mw", "c", "m", "category",
})
_LANGUAGE_PREFIX = re.compile(r"^[a-z]{2,3}(?:-[a-z0-9]+)*$")
# A word keeps its apostrophes and digits, so that neither "'s" nor "1980s" leaves a bare "s".
_WORD_RE = re.compile(r"'?\w+(?:'\w+)*")
_QUOTED_RE = re.compile(r"(?<!\w)'([^']+)'(?!\w)")
_COORDINATORS = frozenset({"and", "but", "or", "nor", "yet", "so"})
_REF_RE = re.compile(
    r"<ref\b[^>]*/>|<ref\b[^>]*>.*?(?:</ref\s*>|\Z)", flags=re.IGNORECASE | re.DOTALL
)
_COMMENT_RE = re.compile(r"<!--.*?(?:-->|\Z)", flags=re.DOTALL)
_TAG_RE = re.compile(r"<[^>]+>")
_ENTITY_RE = re.compile(r"&#?\w+;")
_INFOBOX_START_RE = re.compile(r"\{\{\s*infobox\b", flags=re.IGNORECASE)
_SENT_SPLIT_RE = re.compile(r"(?:\.[ \t\n]+|\n{2,}|;[ \t]+)")
_NAMED_ARGUMENT_RE = re.compile(r"\s*([^\[\]{}|=<>]*?)\s*=")
# Everything that can change the structural position of a link inside an infobox value.
_VALUE_TOKEN_RE = re.compile(
    r"\{\{[^{}|]*|\}\}|\||(?:^|\n)[ \t]*[*#]+|<br\s*/?>|<[^<>]*>|[()]"
    r"|:(?=[\s'\x01]|$)|\u2014|(?<=\s)[-\u2013](?=\s)|[^\W_]+",
    flags=re.IGNORECASE,
)
MAX_SNIPPET_CHARS = 180


@dataclass(frozen=True, slots=True)
class TypedObservation:
    """One mention of a possible relation, exactly as a page states it."""

    channel: str  # "infobox" or "constr"
    source: str
    relation: str  # normalized infobox key or surface pattern
    target: str
    span_start: int = 0  # characters in the wikitext of the page
    span_end: int = 0
    position_rank: int = 0
    qualifiers: int = 0
    template_type: str = ""
    field_name: str = ""  # infobox key as written, or the surface pattern
    snippet: str = ""

    def spool_line(
        self, source: str, target: str, *, page_id: int, revision_id: int, page_concept: str
    ) -> str:
        """Tab-separated record for :func:`consolidate_typed_relations`, with resolved slugs."""
        cells = (
            self.channel, source, self.relation, target, page_id, revision_id, page_concept,
            self.span_start, self.span_end, self.position_rank, self.qualifiers,
            self.template_type, self.field_name, self.snippet,
        )
        return "\t".join(" ".join(str(c).split()) for c in cells) + "\n"


def type_spool_line(concept: str, kind: str, label: str) -> str:
    """Spool record for one type feature of a concept, such as a category of its page."""
    return "\t".join(("type", concept, kind, " ".join(label.split()))) + "\n"


def _blank(pattern: re.Pattern[str], text: str) -> str:
    """Replace matches by spaces, so that positions in the text stay valid."""
    return pattern.sub(lambda m: " " * len(m.group()), text)


def _blank_balanced(text: str, opening: str, closing: str, *, fill: str = " ") -> str:
    """Overwrite nested ``opening ... closing`` blocks with ``fill``, to the end if unclosed."""
    out: list[str] = []
    depth = last = 0
    for m in re.finditer(f"{re.escape(opening)}|{re.escape(closing)}", text):
        if m.group() == opening:
            if depth == 0:
                out.append(text[last : m.start()])
                last = m.start()
            depth += 1
        elif depth:
            depth -= 1
            if depth == 0:
                out.append(fill * (m.end() - last))
                last = m.end()
    out.append(fill * (len(text) - last) if depth else text[last:])
    return "".join(out)


def _excerpt(text: str, start: int, end: int) -> str:
    """At most ``MAX_SNIPPET_CHARS`` of ``text`` around ``[start, end)``, in single spaces."""
    whole = " ".join(html.unescape(text).split())
    if len(whole) <= MAX_SNIPPET_CHARS:
        return whole
    room = max(0, MAX_SNIPPET_CHARS - (end - start))
    first = max(0, min(start - room // 2, len(text) - MAX_SNIPPET_CHARS))
    return " ".join(html.unescape(text[first : first + MAX_SNIPPET_CHARS]).split())


def _clean_article_link(body: str) -> str | None:
    """Extract normalized target article title from [[body]], or None if non-article."""
    target = body.split("|", 1)[0].strip().lstrip(":").strip()
    if not target or target.startswith("#"):
        return None
    target = target.split("#", 1)[0].strip()
    if ":" in target:
        prefix, _ = target.split(":", 1)
        key = re.sub(r"[\s_]+", " ", prefix.strip().lower())
        if key in _SKIP_LINK_PREFIXES or _LANGUAGE_PREFIX.match(key):
            return None
    target = re.sub(r"[\s_]+", " ", html.unescape(target)).strip()
    if not target or not re.search(r"[^\W_]", target):
        return None
    return target


def _iter_link_spans(text: str) -> list[tuple[int, int, str]]:
    """Return [(start, end, target_title), ...] for top-level article [[links]]."""
    out: list[tuple[int, int, str]] = []
    depth = 0
    start = 0
    for m in re.finditer(r"\[\[|\]\]", text):
        if m.group() == "[[":
            if depth == 0:
                start = m.start()
            depth += 1
        elif depth:
            depth -= 1
            if depth == 0:
                body = text[start + 2 : m.start()]
                target = _clean_article_link(body)
                if target is not None:
                    out.append((start, m.end(), target))
    return out


def _normalize_infobox_key(raw: str) -> str | None:
    key = html.unescape(raw).strip().lower()
    key = re.sub(r"[\s\-]+", "_", key)
    key = re.sub(r"[^a-z0-9_]", "", key)
    key = re.sub(r"_+", "_", key).strip("_")
    # Strip trailing numeric slot suffixes (e.g., leader_name1 -> leader_name)
    key = re.sub(r"_?\d+$", "", key).strip("_")
    if len(key) < 2 or len(key) > 40:
        return None
    if key in _INFOBOX_NOISE_KEYS or key.startswith(_INFOBOX_NOISE_PREFIXES):
        return None
    return key


def _infoboxes(text: str) -> Iterator[tuple[str, list[tuple[int, int]]]]:
    """``(template type, field spans)`` of every top-level infobox."""
    pos = 0
    while (m := _INFOBOX_START_RE.search(text, pos)) is not None:
        braces = brackets = 0
        cuts: list[int] = []
        for token in re.finditer(r"\{\{|\}\}|\[\[|\]\]|\|", text[m.start() :]):
            kind, at = token.group(), m.start() + token.start()
            if kind == "{{":
                braces += 1
            elif kind == "}}":
                braces -= 1
                if braces == 0:
                    cuts.append(at)
                    pos = at + 2
                    break
            elif kind == "[[":
                brackets += 1
            elif kind == "]]":
                brackets = max(0, brackets - 1)
            elif braces == 1 and brackets == 0:
                cuts.append(at)
        else:
            return
        name = " ".join(text[m.end() : cuts[0]].replace("_", " ").split()).lower()
        yield name, [(a + 1, b) for a, b in itertools.pairwise(cuts)]


def primary_template_type(wikitext: str) -> str:
    """Type of the first infobox of a page, such as ``"settlement"``; empty if there is none."""
    text = _blank(_COMMENT_RE, wikitext[:_MAX_INFOBOX_SCAN])
    return next((name for name, _ in _infoboxes(text)), "")


@dataclass(slots=True)
class _Item:
    """Where the parser stands inside one list item of an infobox value."""

    rank: int = 0  # links seen so far
    parens: int = 0
    delimited: bool = False
    worded: bool = False  # text came before the first link
    named: bool = False  # inside a named argument of a nested template


def _link_positions(value: str) -> Iterator[tuple[int, int, str, int, int]]:
    """``(start, end, target, rank, qualifiers)`` of every link in one infobox value.

    List bullets, line breaks, and the arguments of a nested template each start a new item. What a
    nested template is called does not matter: a link in one of its positional arguments is content
    that it formats, one in a named argument belongs to a record of its own.
    """
    links = _iter_link_spans(value)
    # Links of any kind are opaque, so that "[[Name (qualifier)]]" does not open a parenthesis.
    hidden = _blank_balanced(_ENTITY_RE.sub(_decode_entity, value), "[[", "]]", fill="\x01")
    item = _Item()
    outer: list[tuple[_Item, int, bool]] = []  # item, links before, first argument seen
    count = 0
    content = 0  # where the value of the current argument starts, after its name
    tokens = [(m.start(), m.group()) for m in _VALUE_TOKEN_RE.finditer(hidden)]
    events = sorted([*((at, 1, t) for at, t in tokens), *((s, 0, "") for s, _, _ in links)])
    spans = iter(links)
    for at, is_token, token in events:
        if not is_token:
            start, end, target = next(spans)
            flags = (
                QUAL_PARENTHETICAL * (item.parens > 0)
                | QUAL_NESTED_TEMPLATE * item.named
                | QUAL_AFTER_DELIMITER * item.delimited
                | QUAL_EMBEDDED * item.worded
            )
            yield start, end, target, item.rank, flags
            item.rank += 1
            count += 1
        elif token.startswith("{{"):
            outer.append((item, count, False))
            item = replace(item)
        elif token == "}}":
            if outer:
                item, before, _ = outer.pop()
                item.rank += count - before
        elif token == "|":
            if outer:
                enclosing, before, started = outer[-1]
                outer[-1] = (enclosing, before, True)
                name = _NAMED_ARGUMENT_RE.match(value, at + 1)
                named = enclosing.named or (name is not None and not name[1].isdigit())
                # The first argument continues the text around the template; others are new items.
                item = _Item(named=named) if started else replace(enclosing, named=named)
                content = name.end() if name is not None else at
        elif token == "(":
            item.parens += 1
        elif token == ")":
            item.parens = max(0, item.parens - 1)
        elif token[-1] in "*#" or token[:3].lower() == "<br":
            item = _Item(named=item.named)
        elif token[0] in ":-\u2013\u2014":
            item.delimited = True
        elif token[0] != "<" and at >= content and item.rank == 0 and item.parens == 0:
            item.worded = True


def extract_infobox_observations(
    wikitext: str, subject_title: str, *, max_edges: int = 40
) -> list[TypedObservation]:
    """Every article link in every retained infobox field, with its structural position.

    At most ``max_edges`` different ``(key, target)`` pairs are kept per page.
    """
    text = _blank(_REF_RE, _blank(_COMMENT_RE, wikitext[:_MAX_INFOBOX_SCAN]))
    pairs: set[tuple[str, str]] = set()
    results: list[TypedObservation] = []
    for index, (template, fields) in enumerate(_infoboxes(text)):
        for start, end in fields:
            raw_key, equals, value = text[start:end].partition("=")
            key = _normalize_infobox_key(raw_key) if equals else None
            if key is None:
                continue
            base = start + len(raw_key) + 1
            for a, b, target, rank, flags in _link_positions(value):
                pair = (key, target.casefold())
                if pair not in pairs and len(pairs) >= max_edges:
                    return results
                pairs.add(pair)
                results.append(TypedObservation(
                    "infobox", subject_title, key, target, base + a, base + b, min(rank, 255),
                    flags | QUAL_SECONDARY_INFOBOX * (index > 0), template,
                    " ".join(raw_key.split()), _excerpt(value, a, b),
                ))
    return results


def extract_infobox_relations(
    wikitext: str, *, max_edges: int = 40
) -> list[tuple[str, str]]:
    """Distinct ``(normalized_key, target_title)`` pairs from {{Infobox ...}} templates."""
    distinct: dict[tuple[str, str], str] = {}
    for o in extract_infobox_observations(wikitext, "", max_edges=max_edges):
        distinct.setdefault((o.relation, o.target.casefold()), o.target)
    return [(key, target) for (key, _), target in distinct.items()]


def _decode_entity(match: re.Match[str]) -> str:
    text = html.unescape(match.group())
    return text.ljust(len(match.group())) if len(text) <= len(match.group()) else match.group()


def _is_function_word(word: str) -> bool:
    """Words that relate nothing by themselves. Clitics such as "'s" only mark grammar."""
    return word in _BARE_BRIDGE_STOPS or word.startswith("'")


def _bridge(between: str) -> tuple[str, int] | None:
    """``(pattern, qualifiers)`` of the text between two links, or ``None`` if it relates nothing."""
    text = html.unescape(between).replace("\u2019", "'").replace("\u02bc", "'")
    if any(ch in text for ch in ".;:()!?\n|="):
        return None
    text = re.sub(r"'{2,}(?='s\b)|'{2,}", "", text)  # bold and italics, but not a possessive
    # Letters that touch the link are part of the linked word: "[[mountain]]s near".
    text = re.sub(r"^[^\W\d_]+", "", text)
    if len(" ".join(text.split())) > 64:
        return None
    words = [
        w for w in _WORD_RE.findall(_QUOTED_RE.sub(r"\1", text.lower()))
        if w.replace("'", "").isalpha() and (len(w) > 1 or w in _BARE_BRIDGE_STOPS)
    ]
    if not 1 <= len(words) <= 5 or all(map(_is_function_word, words)):
        return None
    breaks = not _COORDINATORS.isdisjoint(words) or re.search(r"[,\u2013\u2014]", text) is not None
    return " ".join(words), QUAL_CLAUSE_BREAK * breaks


def extract_construction_observations(
    wikitext: str, subject_title: str, *, max_constructions: int = 30
) -> list[TypedObservation]:
    """Lexical bridges between neighboring linked entities of a sentence.

    Captures both [[X]] <tokens> [[Y]] and article-subject lead sentences where the article title
    appears unlinked as subject followed by <tokens> [[Y]]. At most ``max_constructions`` different
    ``(source, pattern, target)`` triples are kept per page.
    """
    text = _blank(_REF_RE, _blank(_COMMENT_RE, wikitext[:_MAX_BODY_SCAN]))
    text = _blank_balanced(_blank_balanced(text, "{{", "}}"), "{|", "|}")
    text = _blank(_TAG_RE, text)
    # Same length as ``text``. Link targets are read from ``text``, which decodes its own entities.
    plain = _ENTITY_RE.sub(_decode_entity, text)

    base_title = re.sub(r"\s*\([^)]*\)$", "", subject_title).strip()
    opening = re.compile(rf"[\s']*(?:the\s+)?({re.escape(base_title)})(?!\w)", re.IGNORECASE)

    triples: set[tuple[str, str, str]] = set()
    results: list[TypedObservation] = []
    ends = [*((m.start(), m.end()) for m in _SENT_SPLIT_RE.finditer(plain)), (len(plain),) * 2]
    begin = 0
    for stop, following in ends:
        start, begin = begin, following
        start += len(plain[start:stop]) - len(plain[start:stop].lstrip())
        sent = plain[start:stop]
        if len(sent.rstrip()) < 10 or sent.startswith(("=", "*", "|", "!")):
            continue
        spans = _iter_link_spans(text[start:stop])
        if not spans:
            continue
        # Ground unlinked article title at sentence start as [X] = subject_title
        head = opening.match(sent) if base_title else None
        if head is not None and head.end(1) <= spans[0][0]:
            spans = [(*head.span(1), subject_title), *spans]

        for rank, ((a, a_end, source), (b, b_end, target)) in enumerate(itertools.pairwise(spans)):
            bridge = _bridge(text[start + a_end : start + b])
            if bridge is None or source.casefold() == target.casefold():
                continue
            pattern, flags = bridge
            triple = (source.casefold(), pattern, target.casefold())
            if triple not in triples and len(triples) >= max_constructions:
                return results
            triples.add(triple)
            results.append(TypedObservation(
                "constr", source, pattern, target, start + a, start + b_end, min(rank, 255), flags,
                "", pattern, _excerpt(text[start:stop], a, b_end),
            ))
    return results


def extract_surface_constructions(
    wikitext: str, subject_title: str, *, max_constructions: int = 30
) -> list[tuple[str, str, str]]:
    """Distinct ``(source_title, pattern, target_title)`` triples from article sentences."""
    found = extract_construction_observations(
        wikitext, subject_title, max_constructions=max_constructions
    )
    return list(dict.fromkeys((o.source, o.relation, o.target) for o in found))


@dataclass
class TypedConsolidationReport:
    """Summary of Stage 2 typed relation consolidation & endpoint-pair induction."""

    observations_read: int = 0
    observations_resolved: int = 0
    observations_unresolved: int = 0
    infobox_relations: int = 0
    induced_relations: int = 0
    constructions_aligned_fwd: int = 0
    constructions_aligned_inv: int = 0
    typed_synapses_written: int = 0
    evidence_facts: int = 0
    evidence_mentions: int = 0
    low_confidence_facts: int = 0
    # Learned reliability per structural position, such as "infobox:parenthetical".
    structural_reliability: dict[str, float] = field(default_factory=dict)
    example_alignments: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "observations_read": self.observations_read,
            "observations_resolved": self.observations_resolved,
            "observations_unresolved": self.observations_unresolved,
            "infobox_relations": self.infobox_relations,
            "induced_relations": self.induced_relations,
            "constructions_aligned_fwd": self.constructions_aligned_fwd,
            "constructions_aligned_inv": self.constructions_aligned_inv,
            "typed_synapses_written": self.typed_synapses_written,
            "evidence_facts": self.evidence_facts,
            "evidence_mentions": self.evidence_mentions,
            "low_confidence_facts": self.low_confidence_facts,
            "structural_reliability": self.structural_reliability,
            "example_alignments": self.example_alignments,
        }


Pair = tuple[int, int]
_CHANNEL_CODES = {"infobox": CHANNEL_INFOBOX, "constr": CHANNEL_CONSTRUCTION}
_NUMBER_COLUMNS = {
    "channel": "b", "source": "q", "relation": "q", "target": "q", "page": "Q", "revision": "Q",
    "page_concept": "q", "start": "q", "end": "q", "rank": "q", "qualifiers": "q",
    "template": "q", "field": "q", "snippet": "q",
}


class _Spool:
    """The observations of one ingest as integer columns, with interned texts."""

    def __init__(self, store: CorticalStore, path: Path, report: TypedConsolidationReport) -> None:
        self._store = store
        self._ids: dict[str, int] = {}
        self.relations, self.templates = StringInterner(), StringInterner([""])
        self.fields, self.snippets = StringInterner(), StringInterner([""])
        self.type_labels = StringInterner()
        columns = {name: array(code) for name, code in _NUMBER_COLUMNS.items()}
        types = array("q"), array("q")
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                cells = line.rstrip("\n").split("\t")
                if cells[0] == "type" and len(cells) == 4:
                    if (concept := self._resolve(cells[1])) >= 0:
                        for feature in _type_features(cells[2], cells[3]):
                            types[0].append(concept)
                            types[1].append(self.type_labels.add(feature))
                    continue
                if cells[0] not in _CHANNEL_CODES or len(cells) not in (4, 14):
                    continue
                report.observations_read += 1
                source, target = self._resolve(cells[1]), self._resolve(cells[3])
                if source < 0 or target < 0 or source == target:
                    report.observations_unresolved += 1
                    continue
                report.observations_resolved += 1
                row = self._row(cells, source, target)
                for column, value in zip(columns.values(), row, strict=True):
                    column.append(value)
        self.columns = {name: np.array(values) for name, values in columns.items()}
        self.type_pairs = tuple(np.array(t, dtype=np.int64) for t in types)

    def _resolve(self, slug: str) -> int:
        """Concept ID of a slug or an unambiguous alias, else -1."""
        found = self._ids.get(slug)
        if found is None:
            concept = self._store.id_of(slug)
            if concept is None:
                label = self._store.resolve_alias(slug)
                concept = None if label is None else self._store.id_of(label)
            found = self._ids[slug] = -1 if concept is None else concept
        return found

    def _row(self, cells: list[str], source: int, target: int) -> tuple[int, ...]:
        channel, _, relation, _, *rest = cells
        code, rel = _CHANNEL_CODES[channel], self.relations.add(f"{channel}\t{relation}")
        if not rest:  # a bare observation, from an unknown page
            page_concept = source if code == CHANNEL_INFOBOX else -1
            name = self.fields.add(relation)
            return (code, source, rel, target, 0, 0, page_concept, 0, 0, 0, 0, 0, name, 0)
        page, revision, slug, start, end, rank, qualifiers, template, name, snippet = rest
        return (
            code, source, rel, target, int(page), int(revision), self._resolve(slug),
            int(start), int(end), int(rank), int(qualifiers), self.templates.add(template),
            self.fields.add(name), self.snippets.add(snippet),
        )

    def pairs(self) -> tuple[dict[str, dict[Pair, int]], dict[str, dict[Pair, int]]]:
        """Independent pages per ``(source, target)`` of every infobox key and surface pattern."""
        c = self.columns
        n = c["page"].size
        # Mentions from unknown pages cannot be told apart, so each stands for itself here.
        known = c["page"] > 0
        page = np.where(known, c["page"], np.arange(n, dtype=np.uint64))
        rows = np.unique(
            np.rec.fromarrays([c["relation"], c["source"], c["target"], known, page],
                              names="r,s,t,k,p")
        )
        out: tuple[dict[str, dict[Pair, int]], ...] = ({}, {})
        if rows.size == 0:
            return out[0], out[1]
        first = np.ones(rows.size, dtype=np.bool_)
        first[1:] = (
            (rows.r[1:] != rows.r[:-1]) | (rows.s[1:] != rows.s[:-1]) | (rows.t[1:] != rows.t[:-1])
        )
        at = np.flatnonzero(first)
        counts = np.diff(at, append=rows.size)
        names = list(self.relations.ids)
        heads = rows[at]
        for r, s, t, count in zip(
            heads.r.tolist(), heads.s.tolist(), heads.t.tolist(), counts.tolist(), strict=True
        ):
            channel, _, name = names[r].partition("\t")
            out[_CHANNEL_CODES[channel]].setdefault(name, {})[s, t] = count
        return out[0], out[1]


def _type_features(kind: str, label: str) -> Iterator[str]:
    """A type label and, for categories, its words: "Rivers of X" and "Rivers of Y" share some."""
    slug = "_".join(re.findall(r"\w+", label.lower().replace("_", " ")))
    if slug:
        yield f"{kind}:{slug}"
        if kind == "category":
            yield from (f"word:{w}" for w in slug.split("_") if not w.isdigit())


def _pair_cosine(a: dict[Pair, int], b: dict[Pair, int]) -> tuple[float, int]:
    """Cosine similarity and shared pair count between two sparse endpoint-pair vectors."""
    if not a or not b:
        return 0.0, 0
    small, large = (a, b) if len(a) <= len(b) else (b, a)
    dot = 0.0
    shared = 0
    for pair, cnt in small.items():
        other = large.get(pair)
        if other:
            dot += cnt * other
            shared += 1
    if shared == 0:
        return 0.0, 0
    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0, 0
    return dot / (norm_a * norm_b), shared


def _conflict_rate(
    src_pairs: dict[Pair, int],
    target_by_subj: dict[int, set[int]],
    *,
    reversed_src: bool = False,
) -> float:
    """Fraction of shared subjects where src assigns a different object than target."""
    shared_subjs = 0
    conflicts = 0
    for x, y in src_pairs:
        subj, obj = (y, x) if reversed_src else (x, y)
        expected = target_by_subj.get(subj)
        if expected is None:
            continue
        shared_subjs += 1
        if obj not in expected:
            conflicts += 1
    return (conflicts / shared_subjs) if shared_subjs >= 5 else 0.0


def consolidate_typed_relations(
    store: CorticalStore,
    spool: Path,
    *,
    min_infobox_support: int = 5,
    min_construction_support: int = 5,
    min_induced_support: int = 15,
    min_shared_pairs: int = 3,
    align_threshold: float = 0.08,
    induced_cluster_threshold: float = 0.22,
    max_infobox_relations: int = 512,
    max_induced_relations: int = 256,
) -> TypedConsolidationReport:
    """Resolve spooled observations, cluster constructions, and write typed synapses and evidence.

    Every mention of a written fact is persisted in the store's evidence sidecar before the spool is
    removed. Mentions from earlier ingests are kept, and all facts are scored together.
    """
    report = TypedConsolidationReport()
    if not spool.is_file():
        return report

    observed = _Spool(store, spool, report)
    infobox_pairs, constr_pairs = observed.pairs()

    # Filter to supported infobox seed relations
    seed_pairs: dict[str, dict[Pair, int]] = dict(sorted(
        ((k, v) for k, v in infobox_pairs.items() if len(v) >= min_infobox_support),
        key=lambda kv: (-len(kv[1]), kv[0]),
    )[:max_infobox_relations])

    # Build subject->objects index and inverted pair index for fast alignment
    seed_by_subj: dict[str, dict[int, set[int]]] = {}
    seed_functional: dict[str, bool] = {}
    pair_to_seeds: dict[Pair, list[str]] = defaultdict(list)
    rev_pair_to_seeds: dict[Pair, list[str]] = defaultdict(list)

    for key, pairs in seed_pairs.items():
        by_subj: dict[int, set[int]] = defaultdict(set)
        for x, y in pairs:
            by_subj[x].add(y)
            pair_to_seeds[(x, y)].append(key)
            rev_pair_to_seeds[(y, x)].append(key)
        seed_by_subj[key] = by_subj
        mean_out = len(pairs) / max(1, len(by_subj))
        seed_functional[key] = mean_out <= 1.6

    # Filter constructions by minimum support
    kept_constrs = {
        pat: pairs
        for pat, pairs in constr_pairs.items()
        if len(pairs) >= min_construction_support
    }

    # Align surface constructions to infobox seed relations (forward & reversed)
    seed_constructions: dict[str, list[str]] = defaultdict(list)
    seed_inv_constructions: dict[str, list[str]] = defaultdict(list)
    # Which relation each infobox key and pattern ended up in, and whether its ends are swapped
    assigned: dict[str, tuple[str, bool]] = {f"infobox\t{k}": (k, False) for k in seed_pairs}
    unaligned_constrs: dict[str, dict[Pair, int]] = {}
    alignment_examples: list[tuple[float, dict[str, Any]]] = []

    for pat, pairs in kept_constrs.items():
        fwd_hits: Counter[str] = Counter()
        inv_hits: Counter[str] = Counter()
        for pair in pairs:
            for k in pair_to_seeds.get(pair, ()):
                fwd_hits[k] += 1
            for k in rev_pair_to_seeds.get(pair, ()):
                inv_hits[k] += 1

        best_key: str | None = None
        best_orient = "fwd"
        best_score = 0.0
        best_shared = 0

        for key, shared in sorted(fwd_hits.items()):
            if shared < min_shared_pairs:
                continue
            cos, sh = _pair_cosine(pairs, seed_pairs[key])
            penalty = (
                0.35 * _conflict_rate(pairs, seed_by_subj[key], reversed_src=False)
                if seed_functional[key]
                else 0.0
            )
            score = cos - penalty
            if score > best_score:
                best_score, best_key, best_orient, best_shared = score, key, "fwd", sh

        if inv_hits:
            rev_pairs = {(y, x): c for (x, y), c in pairs.items()}
            for key, shared in sorted(inv_hits.items()):
                if shared < min_shared_pairs:
                    continue
                cos, sh = _pair_cosine(rev_pairs, seed_pairs[key])
                penalty = (
                    0.35 * _conflict_rate(pairs, seed_by_subj[key], reversed_src=True)
                    if seed_functional[key]
                    else 0.0
                )
                score = cos - penalty
                if score > best_score:
                    best_score, best_key, best_orient, best_shared = score, key, "inv", sh

        if best_key is not None and best_score >= align_threshold:
            assigned[f"constr\t{pat}"] = (best_key, best_orient == "inv")
            if best_orient == "fwd":
                seed_constructions[best_key].append(pat)
                report.constructions_aligned_fwd += 1
            else:
                seed_inv_constructions[best_key].append(pat)
                report.constructions_aligned_inv += 1
            alignment_examples.append((
                best_score,
                {
                    "construction": pat,
                    "relation": best_key,
                    "orientation": best_orient,
                    "score": round(best_score, 4),
                    "shared_pairs": best_shared,
                    "construction_pairs": len(pairs),
                },
            ))
        elif len(pairs) >= min_induced_support:
            unaligned_constrs[pat] = pairs

    # Cluster remaining high-support constructions into latent induced relations
    induced_clusters: list[dict[str, Any]] = []
    pair_to_cluster: dict[Pair, list[int]] = defaultdict(list)
    rev_pair_to_cluster: dict[Pair, list[int]] = defaultdict(list)

    def add_to_cluster(cid: int, new_pairs: dict[Pair, int]) -> None:
        """Merge pairs into a cluster, keeping both lookup indices complete."""
        known = induced_clusters[cid]["pairs"]
        for (x, y), c in new_pairs.items():
            if (x, y) not in known:
                pair_to_cluster[(x, y)].append(cid)
                rev_pair_to_cluster[(y, x)].append(cid)
            known[(x, y)] = known.get((x, y), 0) + c

    # Ties are broken by name, so the result does not depend on the order of the observations.
    for pat, pairs in sorted(unaligned_constrs.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        rev_pairs = {(y, x): c for (x, y), c in pairs.items()}
        fwd_c: Counter[int] = Counter()
        inv_c: Counter[int] = Counter()
        for pair in pairs:
            for cid in pair_to_cluster.get(pair, ()):
                fwd_c[cid] += 1
            for cid in rev_pair_to_cluster.get(pair, ()):
                inv_c[cid] += 1
        best_cid: int | None = None
        best_orient = "fwd"
        best_score = 0.0
        for cid, shared in sorted(fwd_c.items()):
            if shared < min_shared_pairs:
                continue
            cos, _ = _pair_cosine(pairs, induced_clusters[cid]["pairs"])
            if cos > best_score:
                best_score, best_cid, best_orient = cos, cid, "fwd"
        for cid, shared in sorted(inv_c.items()):
            if shared < min_shared_pairs:
                continue
            cos, _ = _pair_cosine(rev_pairs, induced_clusters[cid]["pairs"])
            if cos > best_score:
                best_score, best_cid, best_orient = cos, cid, "inv"
        if best_cid is not None and best_score >= induced_cluster_threshold:
            if best_orient == "fwd":
                induced_clusters[best_cid]["constructions"].append(pat)
                add_to_cluster(best_cid, pairs)
            else:
                induced_clusters[best_cid]["inverse_constructions"].append(pat)
                add_to_cluster(best_cid, rev_pairs)
        elif len(induced_clusters) < max_induced_relations:
            cid = len(induced_clusters)
            induced_clusters.append({
                "label": f"induced:{pat.replace(' ', '_')}",
                "pairs": {},
                "constructions": [pat],
                "inverse_constructions": [],
            })
            add_to_cluster(cid, pairs)

    # Register relations, then score and write every fact with the mentions behind it
    relation_ids: dict[str, int] = {}
    for key, pairs in seed_pairs.items():
        constrs, inv_constrs = seed_constructions.get(key, []), seed_inv_constructions.get(key, [])
        relation_ids[key] = store.register_typed_relation(
            key,
            source="hybrid" if (constrs or inv_constrs) else "infobox",
            support=len(pairs),
            constructions=constrs[:32],
            inverse_constructions=inv_constrs[:32],
        )
        report.infobox_relations += 1
    for cl in induced_clusters:
        label = cl["label"]
        relation_ids[label] = store.register_typed_relation(
            label,
            source="induced",
            support=len(cl["pairs"]),
            constructions=cl["constructions"][:32],
            inverse_constructions=cl["inverse_constructions"][:32],
        )
        report.induced_relations += 1
        for kind, swapped in (("constructions", False), ("inverse_constructions", True)):
            assigned.update((f"constr\t{pat}", (label, swapped)) for pat in cl[kind])

    mentions = _join_earlier(store.evidence_store, _new_mentions(observed, assigned, relation_ids))
    evidence, report.structural_reliability = _build_evidence(store, observed, mentions)
    # Relations count what was written for them, including aligned constructions.
    per_relation = np.bincount(evidence.facts["rel_id"], minlength=1)
    with store.transaction():
        for rid in sorted(set(relation_ids.values())):
            info = store.typed_relations()[rid]
            store.register_typed_relation(
                info["label"], source=info["source"], support=int(per_relation[rid]),
                constructions=info["constructions"],
                inverse_constructions=info["inverse_constructions"],
            )

    report.typed_synapses_written = store.add_typed_synapses(
        (
            (store.label_of(f.src_id) or "", f.rel_id, store.label_of(f.dst_id) or "",
             f.confidence, f.independent_pages)
            for f in evidence.iter_facts()
        ),
        replace=True,
    )
    store.set_evidence_store(evidence, persist=True)
    report.evidence_facts, report.evidence_mentions = evidence.num_facts, evidence.num_mentions
    report.low_confidence_facts = evidence.stats()["low_confidence"]
    alignment_examples.sort(key=lambda kv: (-kv[0], -kv[1]["shared_pairs"]))
    report.example_alignments = [item for _, item in alignment_examples[:25]]
    spool.unlink(missing_ok=True)
    return report


@dataclass
class _Mentions:
    """Mentions with the key of the fact each supports, and the texts they refer to."""

    keys: npt.NDArray[Any]  # src_id, rel_id, dst_id
    page_concept: npt.NDArray[np.int64]
    rows: npt.NDArray[Any]
    pools: tuple[list[str], list[str], list[str]]
    # Per fact key: type consistency and flags concluded by an earlier ingest.
    earlier: dict[tuple[int, int, int], tuple[float, int]] = field(default_factory=dict)


_KEY_DTYPE = np.dtype([(name, "<i8") for name in ("src_id", "rel_id", "dst_id")])


def _new_mentions(
    observed: _Spool, assigned: dict[str, tuple[str, bool]], relation_ids: dict[str, int]
) -> _Mentions:
    """Mentions of the relations that were kept, oriented from subject to object."""
    rid = np.full(len(observed.relations.ids), -1, dtype=np.int64)
    swapped = np.zeros(rid.size, dtype=np.bool_)
    for name, (label, swap) in assigned.items():
        rid[observed.relations.ids[name]] = relation_ids[label]
        swapped[observed.relations.ids[name]] = swap
    relation = observed.columns["relation"]
    kept = np.flatnonzero(rid[relation] >= 0)
    c = {name: column[kept] for name, column in observed.columns.items()}
    swap = swapped[c["relation"]]

    keys = np.empty(kept.size, dtype=_KEY_DTYPE)
    keys["src_id"] = np.where(swap, c["target"], c["source"])
    keys["rel_id"] = rid[c["relation"]]
    keys["dst_id"] = np.where(swap, c["source"], c["target"])
    rows = np.zeros(kept.size, dtype=MENTION_DTYPE)
    for name, column in (
        ("page_id", "page"), ("revision_id", "revision"), ("channel", "channel"),
        ("span_start", "start"), ("span_end", "end"), ("position_rank", "rank"),
        ("template_type_id", "template"), ("field_or_pattern_id", "field"),
        ("snippet_id", "snippet"),
    ):
        rows[name] = c[column]
    rows["qualifier_flags"] = c["qualifiers"] | QUAL_REVERSED_BRIDGE * swap
    pools = (list(observed.templates.ids), list(observed.fields.ids), list(observed.snippets.ids))
    return _Mentions(keys, c["page_concept"], rows, pools)


def _join_earlier(old: EvidenceStore, new: _Mentions) -> _Mentions:
    """Add the mentions of earlier ingests, dropping ones that were just read again."""
    if old.num_facts == 0:
        return new
    fact = np.repeat(np.arange(old.num_facts), old.facts["evidence_count"])
    keys = np.empty(old.num_mentions, dtype=_KEY_DTYPE)
    for name in _KEY_DTYPE.names or ():
        keys[name] = old.facts[name][fact]
    rows = np.array(old.mentions)
    pools = []
    for pool, column, added in zip(
        ("template_types", "fields_or_patterns", "snippets"),
        ("template_type_id", "field_or_pattern_id", "snippet_id"), new.pools, strict=True,
    ):
        texts = StringInterner(added)
        moved = np.array([texts.add(t) for t in old.pool_texts(pool)] or [0], dtype=np.uint32)
        rows[column] = moved[rows[column]]
        pools.append(list(texts.ids))
    keys, rows = np.concatenate([new.keys, keys]), np.concatenate([new.rows, rows])
    page_concept = np.concatenate([new.page_concept, np.full(fact.size, -1)])
    where = (
        "page_id", "revision_id", "channel", "span_start", "span_end", "field_or_pattern_id",
    )
    identity = np.rec.fromarrays(
        [*(keys[n] for n in _KEY_DTYPE.names or ()), *(rows[n] for n in where),
         np.where(rows["page_id"] == 0, np.arange(rows.size), -1)]  # unknown pages never match
    )
    _, kept = np.unique(identity, return_index=True)
    earlier = {
        (f.src_id, f.rel_id, f.dst_id): (f.type_consistency, f.flags) for f in old.iter_facts()
    }
    return _Mentions(
        keys[kept], page_concept[kept], rows[kept], (pools[0], pools[1], pools[2]), earlier
    )


def _build_evidence(
    store: CorticalStore, observed: _Spool, mentions: _Mentions
) -> tuple[EvidenceStore, dict[str, float]]:
    """Score every fact and package it with its mentions."""
    keys, fact = np.unique(mentions.keys, return_inverse=True)
    order = np.argsort(fact, kind="stable")
    fact, rows = fact[order].astype(np.int64), mentions.rows[order]

    links = {
        bit: store.association_arrays(name)
        for bit, name in ((WIKILINK, "wikilink"), (CATEGORY, "category"))
    }
    before = [mentions.earlier.get(key.item()) for key in keys] if mentions.earlier else []
    scores = score_facts(
        keys,
        Observations(
            fact, rows["page_id"], mentions.page_concept[order], rows["channel"].astype(np.int64),
            rows["position_rank"].astype(np.int64), rows["qualifier_flags"].astype(np.int64),
        ),
        _concept_types(store, observed, *links[CATEGORY], highest=_highest_id(keys)),
        {
            bit: np.sort(source.astype(np.uint64) << np.uint64(32) | target.astype(np.uint64))
            for bit, (source, target) in links.items()
        },
        np.isin(keys["rel_id"], [
            rid for rid, info in store.typed_relations().items() if info["source"] == "induced"
        ]),
        earlier_consistency=(
            # Exactly neutral is how an unknown type is stored; it is still unknown.
            np.array([np.nan if b is None or b[0] == 0.5 else b[0] for b in before])
            if before else None
        ),
    )
    facts = np.zeros(keys.size, dtype=FACT_DTYPE)
    for name in _KEY_DTYPE.names or ():
        facts[name] = keys[name]
    facts["confidence"] = scores.confidence
    facts["type_consistency"] = scores.type_consistency
    facts["independent_pages"] = scores.independent_pages
    facts["channel_mask"] = scores.channel_mask
    facts["flags"] = scores.flags
    if before:  # channels that agreed once still do
        facts["flags"] |= np.array(
            [0 if b is None else b[1] & FLAG_MULTI_CHANNEL for b in before], dtype=np.uint8
        )
    rows["extraction_confidence"] = scores.mention_confidence
    pools = []
    for column, texts in zip(
        ("template_type_id", "field_or_pattern_id", "snippet_id"), mentions.pools, strict=True
    ):
        used, rows[column] = np.unique(rows[column], return_inverse=True)
        pools.append([texts[i] for i in used.tolist()])
    return EvidenceStore.build(facts, rows, fact, pools), scores.reliability


def _highest_id(keys: npt.NDArray[Any]) -> int:
    return max(int(keys[side].max(initial=-1)) for side in ("src_id", "dst_id"))


def _concept_types(
    store: CorticalStore,
    observed: _Spool,
    members: npt.NDArray[np.int64],
    categories: npt.NDArray[np.int64],
    *,
    highest: int,
) -> TypeFeatures:
    """Type features from the pages just read and from the categories already in the graph."""
    distinct, which = np.unique(categories, return_inverse=True)
    named = [
        (index, observed.type_labels.add(feature))
        for index, category in enumerate(distinct.tolist())
        for feature in _type_features("category", store.label_of(category) or "")
    ]
    index, feature = np.array(named, dtype=np.int64).reshape(-1, 2).T
    member, inherited = TypeFeatures.build(index, feature, distinct.size).rows(which)
    concepts = np.concatenate([observed.type_pairs[0], members[member]])
    features = np.concatenate([observed.type_pairs[1], inherited])
    return TypeFeatures.build(concepts, features, max(highest, int(concepts.max(initial=-1))) + 1)

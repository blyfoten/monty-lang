"""Streaming bulk ingest of large corpora into a :class:`~monty_lang.storage.CorticalStore`.

Reads Wikipedia XML dumps, Wikidata JSON dumps, JSONL, and TSV (plain, .gz, .bz2, or .xz) one
record at a time, embeds in batches, and commits each batch durably. Memory use depends on the
batch size, not the corpus size. With a local backend nothing touches the network.
"""

from __future__ import annotations

import bz2
import csv
import gzip
import hashlib
import html
import io
import itertools
import json
import lzma
import multiprocessing
import os
import re
import time
import unicodedata
import xml.etree.ElementTree as ET
import zlib
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future, ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Literal

import numpy as np
import numpy.typing as npt

from monty_lang.llm_bridge.client import LLMBridge
from monty_lang.llm_bridge.local_encoder import WordSDRSemanticFoldingEncoder
from monty_lang.naming import slugify as _slugify
from monty_lang.pipelines.typed_relation_miner import (
    TypedObservation,
    consolidate_typed_relations,
    extract_construction_observations,
    extract_infobox_observations,
    primary_template_type,
    type_spool_line,
)
from monty_lang.storage import ConceptRecord, CorticalStore, EdgeRecord, EncoderMetadata

CorpusFormat = Literal["auto", "wikipedia", "wikidata", "jsonl", "tsv"]

_MAX_LINE_BYTES = 64 * 1024 * 1024
_MAX_WIKITEXT_CHARS = 60_000
_MAX_DESCRIPTION_CHARS = 1_000

# Wikidata properties that state causation: property -> (relation, subject is the cause)
_WIKIDATA_CAUSAL = {
    "P1542": ("has_effect", True),
    "P1536": ("immediate_cause_of", True),
    "P828": ("has_effect", False),
    "P1478": ("immediate_cause_of", False),
    "P1479": ("contributes_to", False),
}


@dataclass
class CorpusItem:
    """One concept from a corpus, or a redirect when ``redirect_to`` is set."""

    name: str
    description: str = ""
    family: str = "corpus"
    concept_type: str = ""
    aliases: list[str] = field(default_factory=list)
    facts: dict[str, str] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)
    source_key: str = ""
    redirect_to: str | None = None
    # (relation, target name, polarity)
    edges: list[tuple[str, str, int]] = field(default_factory=list)
    # (source key, target key, relation, polarity), resolved after the whole corpus is read
    keyed_edges: list[tuple[str, str, str, int]] = field(default_factory=list)
    # (target title, weight) Wikipedia links and categories, resolved to synapses after the read
    links: list[tuple[str, float, str]] = field(default_factory=list)
    # Mentions of possible typed relations, with their position on the page
    typed_observations: list[TypedObservation] = field(default_factory=list)
    template_type: str = ""  # type of the page's first infobox
    page_id: int = 0  # MediaWiki page and revision; 0 if unknown
    revision_id: int = 0


@dataclass
class IngestReport:
    """Outcome of one bulk ingest."""

    items_read: int = 0
    concepts_written: int = 0
    redirects: int = 0
    skipped: int = 0
    malformed: int = 0
    edges_added: int = 0
    edges_unresolved: int = 0
    contradictions: int = 0
    resumed_after: int = 0
    wiki_synapses: int = 0
    wiki_links_unresolved: int = 0
    typed_synapses: int = 0
    typed_relations: int = 0
    typed_infobox_relations: int = 0
    typed_induced_relations: int = 0
    typed_constructions_aligned_fwd: int = 0
    typed_constructions_aligned_inv: int = 0
    typed_evidence_mentions: int = 0
    typed_low_confidence: int = 0
    embed_and_store_seconds: float = 0.0
    synapse_seconds: float = 0.0
    typed_seconds: float = 0.0
    compact_seconds: float = 0.0
    remote_calls: int = 0
    store: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Input streams
# ---------------------------------------------------------------------------
def open_corpus(path: Path) -> BinaryIO:
    """Open a corpus for streaming, decompressing by file extension."""
    openers: dict[str, Callable[..., Any]] = {
        ".gz": gzip.open, ".bz2": bz2.open, ".xz": lzma.open,
    }
    return openers.get(path.suffix.lower(), open)(path, "rb")


def detect_format(path: Path) -> CorpusFormat:
    """Guess the corpus format from its first bytes."""
    with open_corpus(path) as fh:
        head = fh.read(4096).lstrip(b"\xef\xbb\xbf \t\r\n")
    if head.startswith(b"<"):
        return "wikipedia"
    if head.startswith(b"["):
        return "wikidata"
    if head.startswith(b"{"):
        is_entity = re.search(rb'"labels"\s*:', head) and re.search(rb'"id"\s*:\s*"Q\d', head)
        return "wikidata" if is_entity else "jsonl"
    if b"\t" in head:
        return "tsv"
    raise ValueError(f"Cannot detect the format of '{path}'. Pass --format explicitly.")


def _iter_lines(fh: BinaryIO, report: IngestReport) -> Iterator[bytes]:
    """Yield lines, discarding any that would not fit in bounded memory."""
    while line := fh.readline(_MAX_LINE_BYTES):
        if len(line) == _MAX_LINE_BYTES and not line.endswith(b"\n"):
            report.malformed += 1
            while (rest := fh.readline(_MAX_LINE_BYTES)) and not rest.endswith(b"\n"):
                pass
            continue
        yield line


# ---------------------------------------------------------------------------
# Wikipedia
# ---------------------------------------------------------------------------
def _strip_balanced(text: str, opening: str, closing: str) -> str:
    """Remove nested ``opening ... closing`` blocks in one linear pass."""
    out: list[str] = []
    depth, last = 0, 0
    for m in re.finditer(f"{re.escape(opening)}|{re.escape(closing)}", text):
        if m.group() == opening:
            if depth == 0:
                out.append(text[last : m.start()])
            depth += 1
        elif depth:
            depth -= 1
            last = m.end()
    if depth == 0:
        out.append(text[last:])
    return "".join(out)


def _replace_links(text: str) -> str:
    """Turn ``[[target|label]]`` into its label and drop files and categories."""
    stack: list[list[str]] = [[]]
    last = 0
    for m in re.finditer(r"\[\[|\]\]", text):
        stack[-1].append(text[last : m.start()])
        last = m.end()
        if m.group() == "[[":
            stack.append([])
        elif len(stack) > 1:
            body = "".join(stack.pop())
            if not re.match(r"\s*(?:file|image|category|media)\s*:", body, re.IGNORECASE):
                stack[-1].append(body.rsplit("|", 1)[-1])
    stack[-1].append(text[last:])
    return "".join(part for level in stack for part in level)


def wikitext_lead(wikitext: str) -> str:
    """Plain text of an article's introduction."""
    text = wikitext[:_MAX_WIKITEXT_CHARS]
    text = re.sub(r"<!--.*?(?:-->|\Z)", "", text, flags=re.DOTALL)
    text = _strip_balanced(text, "{{", "}}")
    text = _strip_balanced(text, "{|", "|}")
    text = re.sub(r"<ref\b[^>]*/>", "", text, flags=re.IGNORECASE)
    text = re.sub(r"<ref\b[^>]*>.*?(?:</ref\s*>|\Z)", "", text, flags=re.IGNORECASE | re.DOTALL)
    text = _replace_links(text)
    text = re.split(r"^=+[^=\n]", text, maxsplit=1, flags=re.MULTILINE)[0]
    text = re.sub(r"\[(?:https?:)?//\S+\s*([^\]\n]*)\]", r"\1", text)
    text = re.sub(r"<[^<>]*>|'{2,}|__[A-Z]+__", "", text)
    text = html.unescape(text)
    text = re.sub(r"\(\s*[,;]?\s*\)", "", text)  # parentheses emptied by removed templates
    return re.sub(r"\s+", " ", text).strip()



# A disambiguation template standing on its own: ``{{disambig}}``, ``{{disambiguation|...}}``,
# ``{{hndis}}``, ``{{geodis}}``. Inline cleanup tags such as ``{{Disambiguation needed}}`` and
# hatnotes such as ``{{other uses}}`` or ``{{about}}`` do not match.
_DISAMBIG_TEMPLATE = re.compile(
    r"\{\{\s*(?:disambig(?:uation)?|disamb|hndis|geodis|(?:human|place) name disambiguation)"
    r"\s*(?:\|[^{}]*)?\}\}",
    re.IGNORECASE,
)
_DISAMBIG_TITLE = re.compile(r"\(\s*disambiguation\s*\)\s*$", re.IGNORECASE)
# Opening prose that announces a list of meanings instead of defining the subject.
_DISAMBIG_INTRO = re.compile(
    r"\b(?:may|might|can|could|must)\s+(?:also\s+)?(?:refer|mean|stand|signify)\b"
    r"|\b(?:may|might|can|could)\s+be\b\s*(?::|any|one|either|several|a few)?"
    r"|\b(?:several|many|multiple|different|various|numerous|following|two|three|four|five|six|"
    r"seven|eight|nine|ten|twelve|twenty|more than one)\b[^.!?]{0,60}?"
    r"\b(?:meanings?|uses|things|places|people|persons|names?|refer|senses|definitions)\b"
    r"|\bname (?:of|for|given to) (?:several|many|multiple|\w+ (?:different|other))\b"
    r"|\bthere (?:are|were|have been) \w+\b|\buses (?:of|for)\b|\bstands? for\b"
    r"|\bdisambiguation\b|\b(?:is|are) the names? of\b",
    re.IGNORECASE,
)


def is_disambiguation_page(title: str, wikitext: str) -> bool:
    """True for pages that only list meanings, not for real articles with a disambiguation tag.

    A title ending in ``(disambiguation)`` is always a disambiguation page. Otherwise a standalone
    disambiguation template only counts when the opening prose (before the first list or section)
    is missing or announces several meanings, so articles such as *Cup* that define their subject
    and then list other meanings are kept.
    """
    if _DISAMBIG_TITLE.search(title):
        return True
    if not _DISAMBIG_TEMPLATE.search(wikitext):
        return False
    text = re.sub(r"<!--.*?(?:-->|\Z)", "", wikitext[:_MAX_WIKITEXT_CHARS], flags=re.DOTALL)
    text = _strip_balanced(text, "{{", "}}")
    text = _replace_links(text)
    intro: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if re.match(r"^[*#:;]", stripped) or re.match(r"^=+", stripped):
            break
        if stripped:
            intro.append(stripped)
    prose = html.unescape(re.sub(r"<[^<>]*>|'{2,}", "", " ".join(intro))).strip()
    prose = re.sub(r"\s+", " ", prose)
    if len(re.sub(r"[^\w]", "", prose)) < 3:
        return True
    # Only the opening sentence decides: a real article may define its subject and then say
    # "X may also mean:" before listing other meanings.
    first = re.split(r"(?<=[.!?])\s+", prose, maxsplit=1)[0]
    if re.search(r"\bmeans\s*:\s*$|\brefers to\s*:\s*$", first, re.IGNORECASE):
        return True
    return bool(_DISAMBIG_INTRO.search(first))


_SKIP_LINK_PREFIXES = frozenset({
    "file", "image", "media", "wikipedia", "wp", "help", "template", "portal", "special",
    "user", "user talk", "talk", "mediawiki", "module", "draft", "timedtext", "book",
    "wiktionary", "wikt", "commons", "meta", "wikidata", "d", "q", "s", "b", "v", "n",
    "voy", "species", "incubator", "mw", "c", "m",
})
_LANGUAGE_PREFIX = re.compile(r"^[a-z]{2,3}(?:-[a-z0-9]+)*$")


def _top_level_links(text: str) -> Iterator[tuple[int, str]]:
    """Yield ``(position, body)`` of every top-level ``[[...]]`` link."""
    depth, start = 0, 0
    for m in re.finditer(r"\[\[|\]\]", text):
        if m.group() == "[[":
            if depth == 0:
                start = m.end()
            depth += 1
        elif depth:
            depth -= 1
            if depth == 0:
                yield start, text[start : m.start()]


def _link_target(body: str) -> tuple[str, str] | None:
    """``(kind, title)`` of a link body, or ``None`` when the link is not an article link."""
    target = body.split("|", 1)[0].strip().lstrip(":").strip()
    if not target or target.startswith("#"):
        return None
    target = target.split("#", 1)[0].strip()
    kind = "link"
    if ":" in target:
        prefix, rest = target.split(":", 1)
        key = re.sub(r"[\s_]+", " ", prefix.strip().lower())
        if key == "category":
            kind, target = "category", rest.strip()
        elif key in _SKIP_LINK_PREFIXES or _LANGUAGE_PREFIX.match(key):
            return None
    target = re.sub(r"[\s_]+", " ", html.unescape(target)).strip()
    if not target or not re.search(r"[^\W_]", target):
        return None
    return kind, target


def extract_wikilinks(
    wikitext: str, *, max_links: int = 40, max_categories: int = 8
) -> list[tuple[str, float, str]]:
    """Outgoing article links and categories of one page, in document order.

    Links before the first section heading (the lead, including the infobox) weigh ``1.0`` and
    later links ``0.5``. Categories weigh ``0.5``. Each target appears once, keeping its strongest
    weight, and at most ``max_links`` article links and ``max_categories`` categories are kept.
    """
    text = wikitext[:_MAX_WIKITEXT_CHARS] if len(wikitext) > _MAX_WIKITEXT_CHARS else wikitext
    text = re.sub(r"<!--.*?(?:-->|\Z)", lambda m: " " * len(m.group()), text, flags=re.DOTALL)
    heading = re.search(r"^=+[^=\n]", text, flags=re.MULTILINE)
    lead_end = heading.start() if heading else len(text)
    best: dict[tuple[str, str], float] = {}
    for position, body in _top_level_links(text):
        parsed = _link_target(body)
        if parsed is None:
            continue
        kind, target = parsed
        weight = 0.5 if kind == "category" or position >= lead_end else 1.0
        key = (kind, target.casefold())
        if key not in best:
            best[key] = weight
        else:
            best[key] = max(best[key], weight)
    links = [(t, w, "wikilink") for (k, t), w in best.items() if k == "link"][:max_links]
    categories = [(t, w, "category") for (k, t), w in best.items() if k == "category"][:max_categories]
    return links + categories


def _xml_id(element: ET.Element | None) -> int:
    text = "" if element is None else (element.text or "").strip()
    return int(text) if text.isascii() and text.isdigit() else 0


def read_wikipedia(fh: BinaryIO, report: IngestReport, *, language: str) -> Iterator[CorpusItem]:
    """Stream articles and redirects from a MediaWiki ``pages-articles`` XML dump."""

    def local(tag: str) -> str:
        return tag.rsplit("}", 1)[-1]

    root: ET.Element | None = None
    for event, elem in ET.iterparse(fh, events=("start", "end")):
        if root is None:
            root = elem
        if event != "end" or local(elem.tag) != "page":
            continue
        # Direct children only: a contributor also has an <id>.
        page = {local(e.tag): e for e in elem}
        revision = {local(e.tag): e for e in page.get("revision", ())}
        fields = {**revision, **page}
        page_id, revision_id = (_xml_id(part.get("id")) for part in (page, revision))
        title = (fields["title"].text or "").strip() if "title" in fields else ""
        namespace = (fields["ns"].text or "0").strip() if "ns" in fields else "0"
        redirect = fields["redirect"].get("title") if "redirect" in fields else None
        wikitext = (fields["text"].text or "") if "text" in fields else ""
        root.clear()  # drops this page and any siblings already handled
        if not title or namespace != "0":
            report.skipped += 1
            continue
        if redirect:
            yield CorpusItem(title, redirect_to=redirect)
            continue
        lead = "" if is_disambiguation_page(title, wikitext) else wikitext_lead(wikitext)
        if not lead:
            report.skipped += 1
            continue
        yield CorpusItem(
            title, lead, family="wikipedia", source_key=f"wiki:{language}:{title}",
            links=extract_wikilinks(wikitext),
            typed_observations=[
                *extract_infobox_observations(wikitext, title),
                *extract_construction_observations(wikitext, title),
            ],
            template_type=primary_template_type(wikitext),
            page_id=page_id,
            revision_id=revision_id,
        )


# ---------------------------------------------------------------------------
# Wikidata, JSONL, TSV
# ---------------------------------------------------------------------------
def _claim_targets(claims: Any, prop: str) -> Iterator[str]:
    for claim in claims.get(prop, []):
        value = claim.get("mainsnak", {}).get("datavalue", {}).get("value", {})
        if claim.get("rank") != "deprecated" and isinstance(value, dict) and value.get("id"):
            yield str(value["id"])


def _wikidata_item(entity: dict[str, Any], language: str) -> CorpusItem | None:
    def text(kind: str) -> str:
        values = entity.get(kind) or {}
        return str((values.get(language) or values.get("mul") or {}).get("value", ""))

    qid, label = str(entity.get("id", "")), text("labels")
    if not qid.startswith("Q") or not label:
        return None
    # Empty maps are serialized as [] in Wikidata dumps.
    claims = entity.get("claims") or {}
    aliases = (entity.get("aliases") or {}).get(language, []) if entity.get("aliases") else []
    edges = []
    for prop, (relation, subject_is_cause) in _WIKIDATA_CAUSAL.items():
        for other in _claim_targets(claims, prop) if claims else ():
            pair = (qid, other) if subject_is_cause else (other, qid)
            edges.append((*pair, relation, 1))
    kinds = list(_claim_targets(claims, "P31")) if claims else []
    return CorpusItem(
        label,
        text("descriptions"),
        family="wikidata",
        aliases=[str(a["value"]) for a in aliases],
        extra={"wikidata_id": qid, **({"instance_of": kinds} if kinds else {})},
        source_key=qid,
        keyed_edges=edges,
    )


def read_wikidata(fh: BinaryIO, report: IngestReport, *, language: str) -> Iterator[CorpusItem]:
    """Stream entities from a Wikidata JSON dump: one array element per line."""
    for line in _iter_lines(fh, report):
        body = line.strip().rstrip(b",")
        if body in (b"", b"[", b"]"):
            continue
        try:
            item = _wikidata_item(json.loads(body), language)
        except (ValueError, AttributeError, KeyError, TypeError):
            report.malformed += 1
            continue
        if item is None:
            report.skipped += 1
        else:
            yield item


def _first(row: dict[str, Any], *keys: str) -> str:
    return next((str(row[k]).strip() for k in keys if row.get(k) not in (None, "")), "")


def _row_item(row: dict[str, Any]) -> CorpusItem | None:
    """Build an item from a JSON object or TSV row with commonly used field names."""
    name = _first(row, "name", "title", "concept", "label", "id")
    if not name:
        return None
    facts = {str(k): str(v) for k, v in dict(row.get("facts") or {}).items() if v}
    aliases = row.get("aliases") or []
    if isinstance(aliases, str):
        aliases = [a.strip() for a in aliases.split("|") if a.strip()]
    edges = []
    for edge in row.get("edges") or []:
        if not edge.get("target"):
            raise ValueError("edge without a target")
        polarity = -1 if int(edge.get("polarity", 1)) < 0 else 1
        edges.append((str(edge.get("relation") or "affects"), str(edge["target"]), polarity))
    return CorpusItem(
        name,
        _first(row, "description", "define", "definition", "text", "abstract", "extract")
        or facts.pop("define", ""),
        family=_first(row, "family", "domain", "category") or "corpus",
        concept_type=_first(row, "type", "concept_type"),
        aliases=[str(a) for a in aliases],
        facts=facts,
        source_key=f"name:{name}",
        edges=edges,
    )


def read_jsonl(fh: BinaryIO, report: IngestReport, *, language: str) -> Iterator[CorpusItem]:
    """Stream JSON objects, one per line."""
    for line in _iter_lines(fh, report):
        if not line.strip():
            continue
        try:
            item = _row_item(json.loads(line))
        except (ValueError, AttributeError, TypeError):
            report.malformed += 1
            continue
        if item is None:
            report.skipped += 1
        else:
            yield item


def read_tsv(fh: BinaryIO, report: IngestReport, *, language: str) -> Iterator[CorpusItem]:
    """Stream TSV rows: with a header, or as name, description, family, aliases (a|b)."""
    text = (line.decode("utf-8", errors="replace") for line in _iter_lines(fh, report))
    csv.field_size_limit(_MAX_LINE_BYTES)
    rows = csv.reader(text, delimiter="\t", quoting=csv.QUOTE_NONE)
    columns = ["name", "description", "family", "aliases"]
    for index, cells in enumerate(rows):
        if index == 0:
            header = [c.strip().lower().lstrip("\ufeff") for c in cells]
            if set(header) & {"name", "title", "concept", "label"}:
                columns = header
                continue
        if not any(c.strip() for c in cells):
            continue
        if len(cells) < 2:
            report.malformed += 1
            continue
        item = _row_item(dict(zip(columns, cells, strict=False)))
        if item is None:
            report.skipped += 1
        else:
            yield item


READERS: dict[str, Callable[..., Iterator[CorpusItem]]] = {
    "wikipedia": read_wikipedia, "wikidata": read_wikidata, "jsonl": read_jsonl, "tsv": read_tsv,
}


# ---------------------------------------------------------------------------
# Synthetic corpus for offline tests and benchmarks
# ---------------------------------------------------------------------------
_MATERIALS = ["amber", "basalt", "cobalt", "copper", "crystal", "glass", "graphite", "indigo", "marble", "quartz", "silver", "zinc"]
_PARTS = ["beacon", "chamber", "compressor", "filter", "gearbox", "lantern", "membrane", "piston", "reactor", "rotor", "turbine", "valve"]
_ACTIONS = ["absorbs", "amplifies", "cools", "diverts", "filters", "measures", "regulates", "rotates", "stabilizes", "stores"]
_TARGETS = ["airflow", "brine", "current", "heat", "light", "moisture", "pollen", "pressure", "sound", "sunlight", "torque", "vibration"]
_PLACES = ["bridges", "canals", "farms", "harbors", "laboratories", "mines", "observatories", "orchards", "ships", "tunnels"]


def synthetic_items(count: int, *, seed: int = 42) -> Iterator[CorpusItem]:
    """Deterministic concepts with varied text and a sparse chain of causal edges."""
    for i in range(count):
        digest = hashlib.blake2b(f"{seed}:{i}".encode(), digest_size=8).digest()
        material = _MATERIALS[digest[0] % len(_MATERIALS)]
        part = _PARTS[digest[1] % len(_PARTS)]
        action, target = _ACTIONS[digest[2] % len(_ACTIONS)], _TARGETS[digest[3] % len(_TARGETS)]
        place = _PLACES[digest[4] % len(_PLACES)]
        code = _word(int.from_bytes(digest[5:8], "little"))
        yield CorpusItem(
            f"{material} {part} {i:07d}",
            f"A {code} {material} {part} that {action} {target} for {place} near {_word(i)}.",
            family=f"synthetic_{part}",
            source_key=f"synthetic:{seed}:{i}",
            keyed_edges=(
                [(f"synthetic:{seed}:{i}", f"synthetic:{seed}:{i + 1}", "affects",
                  1 if digest[5] % 2 else -1)]
                if i % 10 < 4 and i + 1 < count
                else []
            ),
        )


def _word(value: int) -> str:
    """Spell a number as a pronounceable word, so that every description is distinctive."""
    out = ""
    while value or not out:
        value, digit = divmod(value, 70)
        out += "bcdfghjklmnprt"[digit % 14] + "aeiou"[digit // 14]
    return out


# ---------------------------------------------------------------------------
# Embedding
# ---------------------------------------------------------------------------
_worker_encoder: WordSDRSemanticFoldingEncoder | None = None


def _init_worker(seed: int, model: str) -> None:
    global _worker_encoder
    _worker_encoder = (
        WordSDRSemanticFoldingEncoder.load(model) if model
        else WordSDRSemanticFoldingEncoder(seed=seed)
    )


def _encode_in_worker(texts: list[str], dim: int) -> npt.NDArray[np.float32]:
    assert _worker_encoder is not None
    return _worker_encoder.encode(texts, dim).astype(np.float32)


@contextmanager
def _single_threaded_children() -> Iterator[None]:
    """Give worker processes one BLAS thread each, so N workers use N cores."""
    names = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
    saved = {n: os.environ.get(n) for n in names}
    os.environ.update(dict.fromkeys(names, "1"))
    try:
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _embed_batches[T](
    batches: Iterable[tuple[T, list[str]]], bridge: LLMBridge, workers: int
) -> Iterator[tuple[T, npt.NDArray[Any]]]:
    """Embed batches in order, holding at most ``2 * workers`` of them in memory."""
    if workers <= 1 or bridge.config.backend != "local":
        for payload, texts in batches:
            yield payload, bridge.embed(texts, cache=False)
        return
    initargs = (bridge.config.seed, bridge.config.word_sdr_model or "")
    context = multiprocessing.get_context("spawn")
    dim = bridge.config.embedding_dim
    with _single_threaded_children(), ProcessPoolExecutor(
        workers, mp_context=context, initializer=_init_worker, initargs=initargs
    ) as pool:
        waiting: deque[tuple[T, Future[npt.NDArray[np.float32]]]] = deque()
        try:
            for payload, texts in batches:
                waiting.append((payload, pool.submit(_encode_in_worker, texts, dim)))
                if len(waiting) >= 2 * workers:
                    done, future = waiting.popleft()
                    yield done, future.result()
            while waiting:
                done, future = waiting.popleft()
                yield done, future.result()
        finally:
            for _, future in waiting:
                future.cancel()


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
def _alias_slugs(names: Iterable[str]) -> set[str]:
    """Slugs exactly as the chat derives them, so accented names stay findable."""
    return {_slugify(n) for n in names if re.search(r"[A-Za-z0-9]", n)}


def _concept_slug(name: str) -> str:
    """Concept ID for a title: ASCII-folded and in the form the chat looks up."""
    folded = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    if re.search(r"[A-Za-z0-9]", folded):
        return _slugify(folded)
    return f"concept_{hashlib.blake2b(name.encode(), digest_size=4).hexdigest()}"


_LINK_SPOOL = "wiki_links.tsv"
_TYPED_SPOOL = "wiki_typed_relations.tsv"


def _to_records(
    items: list[CorpusItem], store: CorticalStore
) -> tuple[
    list[ConceptRecord],
    list[EdgeRecord],
    list[tuple[str, str, str, int, str]],
    list[tuple[str, str, float, str]],
    list[str],
]:
    """Assign concept IDs without ever overwriting an unrelated concept of the same name.

    Returns concepts, edges, pending edges, links, and lines for the spool of typed observations.
    """
    unique = {item.source_key: item for item in items}
    known = store.by_source(unique)
    slugs = {key: _concept_slug(item.name) for key, item in unique.items()}
    taken = set(store.ids_of(slugs.values()))
    records, edges, pending, links = [], [], [], []
    typed: list[str] = []
    for key, item in unique.items():
        cid = known.get(key)
        if cid is None:
            cid = slugs[key]
            if cid in taken:
                suffix = hashlib.blake2b(key.encode(), digest_size=4).hexdigest()
                cid = f"{cid[:31]}_{suffix}"
            taken.add(cid)
        aliases = _alias_slugs((item.name, *item.aliases))
        records.append(
            ConceptRecord(
                cid,
                item.description[:_MAX_DESCRIPTION_CHARS],
                name=item.name,
                family=item.family,
                concept_type=item.concept_type,
                facts=item.facts,
                aliases=sorted(aliases - {cid}),
                extra=item.extra,
                source_key=key,
            )
        )
        for relation, target, polarity in item.edges:
            target_id = _concept_slug(target)
            if target_id != cid:
                edges.append(
                    EdgeRecord(
                        cid, target_id, _slugify(relation), polarity,
                        evidence_text=item.description[:220], doc_id=key,
                    )
                )
        pending += [(s, t, relation, pol, key) for s, t, relation, pol in item.keyed_edges]
        links += [(cid, _concept_slug(t), weight, relation) for t, weight, relation in item.links]
        # Most categories are no concepts, so the graph does not keep them; as types they matter.
        typed += [type_spool_line(cid, r, t) for t, _, r in item.links if r == "category"]
        if item.template_type:
            typed.append(type_spool_line(cid, "template", item.template_type))
        typed += [
            o.spool_line(
                cid if o.source == item.name else _concept_slug(o.source), _concept_slug(o.target),
                page_id=item.page_id, revision_id=item.revision_id, page_concept=cid,
            )
            for o in item.typed_observations
        ]
    return records, edges, pending, links, typed


def _resolve_wiki_links(store: CorticalStore, spool: Path) -> tuple[int, int]:
    """Turn spooled Wikipedia links into synapses: ``(written, unresolved)``.

    Runs after every article and redirect is stored, so a link resolves no matter where its target
    (or a redirect alias of it) appears in the dump. Targets that are not concepts are looked up as
    aliases; unknown or ambiguous targets are dropped, and no new concepts are created.
    """
    if not spool.is_file():
        return 0, 0
    best: dict[tuple[str, str], tuple[float, str]] = {}
    unresolved = 0
    cache: dict[str, str | None] = {}

    def resolve(slug: str) -> str | None:
        if slug not in cache:
            if store.id_of(slug) is not None:
                cache[slug] = slug
            else:
                cache[slug] = store.resolve_alias(slug)
        return cache[slug]

    with spool.open(encoding="utf-8") as fh:
        for line in fh:
            source, target, weight, relation = line.rstrip("\n").split("\t")
            resolved = resolve(target)
            if resolved is None or resolved == source or store.id_of(source) is None:
                unresolved += 1
                continue
            key = (source, resolved)
            value = (float(weight), relation)
            if key not in best or value[0] > best[key][0]:
                best[key] = value
    edges = [(s, t, w, r) for (s, t), (w, r) in best.items()]
    written = store.add_synapses(edges)
    spool.unlink(missing_ok=True)
    return written, unresolved


def ingest_items(
    store: CorticalStore,
    bridge: LLMBridge,
    items: Iterable[CorpusItem],
    *,
    batch_size: int = 1000,
    workers: int = 1,
    limit: int | None = None,
    resume_key: str | None = None,
    report: IngestReport | None = None,
    keep_text: bool = False,
    consolidate_typed: bool = True,
    typed_consolidation_kwargs: dict[str, Any] | None = None,
    on_batch: Callable[[IngestReport], None] | None = None,
) -> IngestReport:
    """Embed ``items`` and commit them batch by batch, then compact.

    ``keep_text`` also stores each description verbatim, so the chat can quote it. Without it the
    brain keeps only labels, prototypes, and synapses.

    If interrupted, committed batches are kept. Calling again with the same ``resume_key`` skips
    them.
    """
    store.encoder.require_same_space(EncoderMetadata.from_bridge_config(bridge.config))
    report = report or IngestReport()
    progress_key = f"ingest:{resume_key}"
    if resume_key is not None:
        report.resumed_after = int(store.get_meta(progress_key, 0))
    calls_before = bridge.stats.remote_calls
    edges_before = store.count("synapses")
    contradictions_before = len(store.objects("contradiction"))
    t0 = time.perf_counter()

    source = itertools.islice(items, report.resumed_after, limit)
    spool = store.path / _LINK_SPOOL
    typed_spool = store.path / _TYPED_SPOOL
    if report.resumed_after == 0:
        if spool.exists():
            spool.unlink()  # left over from an ingest that did not finish resolving
        if typed_spool.exists():
            typed_spool.unlink()

    def batches() -> Iterator[tuple[tuple[int, list[CorpusItem]], list[str]]]:
        seen = report.resumed_after
        while batch := list(itertools.islice(source, batch_size)):
            seen += len(batch)
            concepts = {i.source_key: i for i in batch if i.redirect_to is None}
            texts = [
                f"{i.name}: {i.description[:_MAX_DESCRIPTION_CHARS]}" if i.description else i.name
                for i in concepts.values()
            ]
            yield (seen, batch), texts

    for (seen, batch), vectors in _embed_batches(batches(), bridge, workers):
        records, edges, pending, links, typed_lines = _to_records(
            [i for i in batch if i.redirect_to is None], store
        )
        redirects = [
            (alias, _concept_slug(i.redirect_to))
            for i in batch
            if i.redirect_to
            for alias in _alias_slugs([i.name])
        ]
        store.stage_batch(
            records,
            vectors,
            edges=edges,
            pending_edges=pending,
            redirects=[(a, c) for a, c in redirects if a != c],
            keep_text=keep_text,
            progress=(progress_key, seen) if resume_key is not None else None,
        )
        if links:
            with spool.open("a", encoding="utf-8") as fh:
                fh.writelines(f"{a}\t{b}\t{w}\t{r}\n" for a, b, w, r in links)
        if typed_lines and consolidate_typed:
            with typed_spool.open("a", encoding="utf-8") as fh:
                fh.writelines(typed_lines)
        report.items_read += len(batch)
        report.concepts_written += len(records)
        report.redirects += len(redirects)
        if on_batch is not None:
            on_batch(report)

    _, report.edges_unresolved = store.resolve_pending_edges()
    report.embed_and_store_seconds = round(time.perf_counter() - t0, 3)
    t1 = time.perf_counter()
    report.wiki_synapses, report.wiki_links_unresolved = _resolve_wiki_links(store, spool)
    report.synapse_seconds = round(time.perf_counter() - t1, 3)
    if consolidate_typed and typed_spool.is_file():
        t2 = time.perf_counter()
        t_rep = consolidate_typed_relations(
            store, typed_spool, **(typed_consolidation_kwargs or {})
        )
        report.typed_seconds = round(time.perf_counter() - t2, 3)
        report.typed_synapses = t_rep.typed_synapses_written
        report.typed_infobox_relations = t_rep.infobox_relations
        report.typed_induced_relations = t_rep.induced_relations
        report.typed_relations = t_rep.infobox_relations + t_rep.induced_relations
        report.typed_constructions_aligned_fwd = t_rep.constructions_aligned_fwd
        report.typed_constructions_aligned_inv = t_rep.constructions_aligned_inv
        report.typed_evidence_mentions = t_rep.evidence_mentions
        report.typed_low_confidence = t_rep.low_confidence_facts
    compaction = store.compact()
    report.compact_seconds = compaction.seconds if compaction else 0.0
    report.edges_added = store.count("synapses") - edges_before
    report.contradictions = len(store.objects("contradiction")) - contradictions_before
    report.remote_calls = bridge.stats.remote_calls - calls_before
    report.store = store.stats()
    return report


def ingest_corpus(
    store: CorticalStore,
    bridge: LLMBridge,
    path: str | Path,
    *,
    fmt: CorpusFormat = "auto",
    language: str = "en",
    resume: bool = False,
    limit: int | None = None,
    **kwargs: Any,
) -> IngestReport:
    """Stream one corpus file into ``store``. See :func:`ingest_items` for other options."""
    corpus = Path(path)
    if fmt == "auto":
        fmt = detect_format(corpus)
    stat = corpus.stat()
    # A changed file gets a new key, so a stale position is never applied to it.
    key = f"{corpus.resolve()}:{stat.st_size}:{stat.st_mtime_ns}:{fmt}:{language}"
    report = IngestReport()
    if not resume:
        store.set_meta(f"ingest:{key}", 0)
    with open_corpus(corpus) as fh:
        items = READERS[fmt](io.BufferedReader(fh, 1 << 20), report, language=language)  # type: ignore[arg-type]
        try:
            return ingest_items(
                store, bridge, items, resume_key=key, limit=limit, report=report, **kwargs
            )
        except (ET.ParseError, EOFError, lzma.LZMAError, zlib.error) as exc:
            raise ValueError(
                f"'{corpus}' is damaged or truncated after {report.items_read:,} items: {exc}. "
                "Finished batches were kept."
            ) from exc

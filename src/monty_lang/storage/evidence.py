"""Native mmap evidence layer: where every typed fact was observed, and how far to trust it.

Two fixed-width tables and three string pools, all memory-mapped:

  - ``facts.mmap``    : one row per ``(src, rel, dst)``, sorted by that key, with its calibrated
    confidence and a slice into the mention table
  - ``mentions.mmap`` : one immutable row per observation (page, revision, channel, character span,
    structural position), grouped by fact, most reliable first
  - ``<pool>_offsets.u64.mmap`` / ``<pool>_bytes.u8.mmap`` : interned UTF-8 text for template
    types, raw infobox fields or surface patterns, and verbatim excerpts
  - ``meta.json``     : row counts and checksums

Mentions are what a source said and never change. Facts are what was concluded from them and can be
recomputed from the mentions at any time.
"""

from __future__ import annotations

import itertools
import json
import zlib
from bisect import bisect_left
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from monty_lang.storage.metadata import StorageCorruptionError, fsync_file
from monty_lang.storage.quantized_memmap import open_readonly_array
from monty_lang.storage.sidecar import MappedTables

EVIDENCE_VERSION = 1

CHANNELS = ("infobox", "construction", "wikilink", "category")
CHANNEL_INFOBOX, CHANNEL_CONSTRUCTION, CHANNEL_WIKILINK, CHANNEL_CATEGORY = range(4)
# Bits of ``channel_mask``: ``1 << channel``.
INFOBOX, CONSTRUCTION, WIKILINK, CATEGORY = (1 << c for c in range(4))

FLAG_LOW_CONFIDENCE = 1  # more likely wrong than right
FLAG_MULTI_CHANNEL = 2  # channels that do not rest on the same link agree
FLAG_INDUCED = 4  # the relation itself was induced from text

# Structural position of a mention. None of these says that a mention is wrong; how reliable each
# position is gets estimated from the corpus.
QUAL_PARENTHETICAL = 1
QUAL_NESTED_TEMPLATE = 2
QUAL_SECONDARY_INFOBOX = 4
QUAL_AFTER_DELIMITER = 8
QUAL_CLAUSE_BREAK = 16
QUAL_REVERSED_BRIDGE = 32  # the text names the object first; describes direction, not quality
QUAL_EMBEDDED = 64  # other text of the same value comes first, as in "5 million [[unit]]"
QUALIFIER_NAMES = {
    QUAL_PARENTHETICAL: "parenthetical",
    QUAL_NESTED_TEMPLATE: "nested_template",
    QUAL_SECONDARY_INFOBOX: "secondary_infobox",
    QUAL_AFTER_DELIMITER: "after_delimiter",
    QUAL_CLAUSE_BREAK: "clause_break",
    QUAL_REVERSED_BRIDGE: "reversed_bridge",
    QUAL_EMBEDDED: "embedded",
}

FACT_DTYPE = np.dtype([
    ("src_id", "<u4"),
    ("rel_id", "<u2"),
    ("dst_id", "<u4"),
    ("confidence", "<f4"),
    ("type_consistency", "<f4"),
    ("independent_pages", "<u4"),
    ("mention_count", "<u4"),
    ("channel_mask", "u1"),
    ("flags", "u1"),
    ("evidence_start", "<u4"),
    ("evidence_count", "<u4"),
])
MENTION_DTYPE = np.dtype([
    ("page_id", "<u8"),
    ("revision_id", "<u8"),
    ("channel", "u1"),
    ("span_start", "<u4"),
    ("span_end", "<u4"),
    ("position_rank", "u1"),
    ("qualifier_flags", "u1"),
    ("extraction_confidence", "<f4"),
    ("template_type_id", "<u4"),
    ("field_or_pattern_id", "<u4"),
    ("snippet_id", "<u4"),
])

_FACTS, _MENTIONS, _META = "facts.mmap", "mentions.mmap", "meta.json"
_POOLS = ("template_types", "fields_or_patterns", "snippets")
_POOL_FIELDS = ("template_type_id", "field_or_pattern_id", "snippet_id")
_U64, _U8 = np.dtype("<u8"), np.dtype("u1")

Ints = npt.NDArray[np.int64]


@dataclass(frozen=True, slots=True)
class FactEvidenceSummary:
    """What was concluded about one ``(src, rel, dst)`` fact."""

    src_id: int
    rel_id: int
    dst_id: int
    confidence: float
    type_consistency: float
    independent_pages: int
    mention_count: int
    channel_mask: int
    flags: int
    evidence_start: int
    evidence_count: int

    @property
    def channels(self) -> tuple[str, ...]:
        return tuple(name for c, name in enumerate(CHANNELS) if self.channel_mask >> c & 1)

    @property
    def low_confidence(self) -> bool:
        return bool(self.flags & FLAG_LOW_CONFIDENCE)


@dataclass(frozen=True, slots=True)
class EvidenceMention:
    """One observation of a fact, traceable to a span of one page revision."""

    page_id: int
    revision_id: int
    channel: str
    span_start: int
    span_end: int
    position_rank: int
    qualifier_flags: int
    extraction_confidence: float
    template_type: str
    field_or_pattern: str
    snippet: str

    @property
    def qualifiers(self) -> tuple[str, ...]:
        return tuple(name for bit, name in QUALIFIER_NAMES.items() if self.qualifier_flags & bit)


class StringInterner:
    """Collects distinct strings in order of first use."""

    def __init__(self, texts: Sequence[str] = ()) -> None:
        self.ids: dict[str, int] = {}
        for text in texts:
            self.add(text)

    def add(self, text: str) -> int:
        return self.ids.setdefault(text, len(self.ids))


def _pack(texts: Sequence[str]) -> tuple[npt.NDArray[np.uint64], npt.NDArray[np.uint8]]:
    data = [t.encode("utf-8", errors="replace") for t in texts]
    offsets = np.zeros(len(data) + 1, dtype=_U64)
    np.cumsum(np.fromiter(map(len, data), dtype=_U64, count=len(data)), out=offsets[1:])
    return offsets, np.frombuffer(b"".join(data), dtype=_U8)


class EvidenceStore(MappedTables):
    """Read-only fact summaries and the mentions behind them."""

    _tables = (
        "facts", "mentions", *(f"{p}_{part}" for p in _POOLS for part in ("offsets", "bytes")),
    )

    def __init__(
        self,
        facts: npt.NDArray[Any],
        mentions: npt.NDArray[Any],
        pools: Sequence[tuple[npt.NDArray[np.uint64], npt.NDArray[np.uint8]]],
        *,
        directory: Path | None = None,
    ) -> None:
        self.facts = facts
        self.mentions = mentions
        for name, (offsets, data) in zip(_POOLS, pools, strict=True):
            setattr(self, f"{name}_offsets", offsets)
            setattr(self, f"{name}_bytes", data)
        self.directory = directory

    # -- building ------------------------------------------------------------------------------

    @classmethod
    def empty(cls) -> EvidenceStore:
        none = np.empty(0, dtype=np.int64)
        return cls.build(np.empty(0, FACT_DTYPE), np.empty(0, MENTION_DTYPE), none, ([], [], []))

    @classmethod
    def build(
        cls,
        facts: npt.NDArray[Any],
        mentions: npt.NDArray[Any],
        mention_fact: npt.NDArray[np.int64],
        pools: Sequence[Sequence[str]],
    ) -> EvidenceStore:
        """Sort and link tables given in any order.

        ``mention_fact[i]`` is the row in ``facts`` that mention ``i`` supports, and ``pools`` holds
        the texts that the three ID columns of ``mentions`` index. The evidence slices and
        ``mention_count`` are filled in here.
        """
        if mention_fact.shape != mentions.shape:
            raise ValueError("Every mention needs exactly one fact.")
        if mentions.size and not 0 <= mention_fact.min() <= mention_fact.max() < facts.size:
            raise ValueError("A mention refers to a fact that does not exist.")
        for column, texts in zip(_POOL_FIELDS, pools, strict=True):
            if mentions.size and int(mentions[column].max()) >= len(texts):
                raise ValueError(f"A mention's {column} is outside its string pool.")
        order = np.lexsort((facts["dst_id"], facts["rel_id"], facts["src_id"]))
        rank = np.empty(facts.size, dtype=np.int64)
        rank[order] = np.arange(facts.size)
        facts = facts[order]
        if np.any(_same_key(facts[1:], facts[:-1])):
            raise ValueError("Duplicate fact keys.")
        owner = rank[mention_fact]
        by_fact = np.lexsort((
            mentions["span_start"], mentions["channel"], mentions["page_id"],
            -mentions["extraction_confidence"].astype(np.float64), owner,
        ))
        counts = np.bincount(owner, minlength=facts.size)
        facts["evidence_start"] = np.cumsum(counts) - counts
        facts["evidence_count"] = facts["mention_count"] = counts
        return cls(facts, mentions[by_fact], [_pack(texts) for texts in pools])

    # -- files ---------------------------------------------------------------------------------

    def _files(self) -> dict[str, npt.NDArray[Any]]:
        files = {_FACTS: self.facts, _MENTIONS: self.mentions}
        for name in _POOLS:
            files[f"{name}_offsets.u64.mmap"] = getattr(self, f"{name}_offsets")
            files[f"{name}_bytes.u8.mmap"] = getattr(self, f"{name}_bytes")
        return files

    def save(self, directory: str | Path) -> Path:
        """Write all tables, then the manifest that makes them valid."""
        self._require_open()
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        meta: dict[str, Any] = {"format_version": EVIDENCE_VERSION, "rows": {}, "crc32": {}}
        for name, table in self._files().items():
            data = np.ascontiguousarray(table)
            _replace(root / name, data.tobytes())
            meta["rows"][name] = int(data.size)
            meta["crc32"][name] = zlib.crc32(data.tobytes())
        _replace(root / _META, (json.dumps(meta, indent=2) + "\n").encode())
        return root

    @classmethod
    def open(
        cls, directory: str | Path, *, read_only: bool = True, verify_crc: bool = False
    ) -> EvidenceStore:
        """Map a saved store. The mapping is always read-only, whatever ``read_only`` says."""
        root = Path(directory)
        try:
            meta = json.loads((root / _META).read_text(encoding="utf-8"))
            version, rows, crcs = int(meta["format_version"]), meta["rows"], meta["crc32"]
            if version != EVIDENCE_VERSION:
                raise StorageCorruptionError(f"Unsupported evidence version {version} in '{root}'.")

            def table(name: str, dtype: np.dtype[Any]) -> npt.NDArray[Any]:
                if verify_crc and zlib.crc32((root / name).read_bytes()) != int(crcs[name]):
                    raise StorageCorruptionError(f"CRC32 mismatch on '{root / name}'.")
                return open_readonly_array(root / name, dtype, (int(rows[name]),))

            store = cls(
                table(_FACTS, FACT_DTYPE), table(_MENTIONS, MENTION_DTYPE),
                [
                    (table(f"{p}_offsets.u64.mmap", _U64), table(f"{p}_bytes.u8.mmap", _U8))
                    for p in _POOLS
                ],
                directory=root,
            )
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise StorageCorruptionError(f"Unreadable evidence store in '{root}': {exc}") from exc
        store.read_only = read_only
        if verify_crc:
            store._check_links()
        return store

    @classmethod
    def exists(cls, directory: str | Path) -> bool:
        return (Path(directory) / _META).is_file()

    def _check_links(self) -> None:
        """Raise unless the tables refer to each other consistently."""
        facts = np.asarray(self.facts)
        counts = facts["evidence_count"].astype(np.int64)
        key = facts["src_id"].astype(np.uint64) << np.uint64(16) | facts["rel_id"]
        ascending = (key[1:] > key[:-1]) | (
            (key[1:] == key[:-1]) & (facts["dst_id"][1:] > facts["dst_id"][:-1])
        )
        ok = bool(np.all(ascending)) and int(counts.sum()) == self.mentions.size
        ok = ok and np.array_equal(facts["evidence_start"], np.cumsum(counts) - counts)
        for name, column in zip(_POOLS, _POOL_FIELDS, strict=True):
            offsets, data = getattr(self, f"{name}_offsets"), getattr(self, f"{name}_bytes")
            ok = ok and offsets.size > 0 and int(offsets[-1]) == data.size
            if ok and self.mentions.size:
                ok = int(self.mentions[column].max()) < offsets.size - 1
        if not ok:
            raise StorageCorruptionError(f"Inconsistent evidence tables in '{self.directory}'.")

    # -- queries -------------------------------------------------------------------------------

    @property
    def num_facts(self) -> int:
        return int(self.facts.size)

    @property
    def num_mentions(self) -> int:
        return int(self.mentions.size)

    def _find(self, src_id: int, rel_id: int, dst_id: int) -> int | None:
        self._require_open()
        facts, want = self.facts, (src_id, rel_id, dst_id)

        def key(row: int) -> tuple[int, int, int]:
            src, rel, dst, *_ = facts[row].item()
            return src, rel, dst

        at = bisect_left(range(facts.size), want, key=key)
        return at if at < facts.size and key(at) == want else None

    def fact_summary(self, src_id: int, rel_id: int, dst_id: int) -> FactEvidenceSummary | None:
        at = self._find(src_id, rel_id, dst_id)
        return None if at is None else FactEvidenceSummary(*self.facts[at].item())

    def confidence_of(self, src_id: int, rel_id: int, dst_id: int) -> float | None:
        at = self._find(src_id, rel_id, dst_id)
        return None if at is None else float(self.facts["confidence"][at])

    def confidences(
        self, src_ids: npt.ArrayLike, rel_ids: npt.ArrayLike, dst_ids: npt.ArrayLike
    ) -> npt.NDArray[np.float32]:
        """Confidence of many facts at once; NaN where nothing is known. Arguments broadcast."""
        self._require_open()
        src, rel, dst = np.broadcast_arrays(
            *(np.atleast_1d(np.asarray(a, dtype=np.int64)) for a in (src_ids, rel_ids, dst_ids))
        )
        out = np.full(src.shape, np.nan, dtype=np.float32)
        if self.num_facts == 0 or src.size == 0:
            return out
        # A binary search per query, all in step, so that only the probed pages are read.
        low, high = np.zeros(src.size, dtype=np.int64), np.full(src.size, self.num_facts)
        while np.any(low < high):
            mid = np.minimum((low + high) // 2, self.num_facts - 1)
            row = self.facts[mid]
            before = (row["src_id"] < src) | (row["src_id"] == src) & (
                (row["rel_id"] < rel) | (row["rel_id"] == rel) & (row["dst_id"] < dst)
            )
            active = low < high
            low = np.where(active & before, mid + 1, low)
            high = np.where(active & ~before, mid, high)
        row = self.facts[np.minimum(low, self.num_facts - 1)]
        found = (row["src_id"] == src) & (row["rel_id"] == rel) & (row["dst_id"] == dst)
        out[found] = row["confidence"][found]
        return out

    def _text(self, pool: str, index: int) -> str:
        offsets = getattr(self, f"{pool}_offsets")
        data = getattr(self, f"{pool}_bytes")[int(offsets[index]) : int(offsets[index + 1])]
        return bytes(data).decode("utf-8")

    def pool_texts(self, pool: str) -> list[str]:
        """All strings of one pool, by ID."""
        self._require_open()
        offsets = getattr(self, f"{pool}_offsets").tolist()
        data = getattr(self, f"{pool}_bytes").tobytes()
        return [data[a:b].decode("utf-8") for a, b in itertools.pairwise(offsets)]

    def mentions_of(
        self, src_id: int, rel_id: int, dst_id: int, limit: int | None = None
    ) -> list[EvidenceMention]:
        """The observations behind one fact, most reliable first."""
        at = self._find(src_id, rel_id, dst_id)
        if at is None:
            return []
        start, count = (int(self.facts[c][at]) for c in ("evidence_start", "evidence_count"))
        take = count if limit is None else max(0, min(count, limit))
        out = []
        for row in self.mentions[start : start + take]:
            page, revision, channel, *rest, template, pattern, snippet = row.item()
            out.append(EvidenceMention(
                page, revision, CHANNELS[channel], *rest,
                self._text("template_types", template),
                self._text("fields_or_patterns", pattern),
                self._text("snippets", snippet),
            ))
        return out

    def iter_facts(self) -> Iterator[FactEvidenceSummary]:
        self._require_open()
        for row in self.facts:
            yield FactEvidenceSummary(*row.item())

    def confidence_histogram(self, bins: int = 10) -> list[int]:
        """Number of facts per equal-width confidence bin over [0, 1]."""
        self._require_open()
        # Cast to contiguous float64 to avoid unaligned float32 SIMD segfaults in NumPy 2.5+.
        confs = np.asarray(self.facts["confidence"], dtype=np.float64)
        return np.histogram(confs, bins=bins, range=(0.0, 1.0))[0].tolist()

    def stats(self) -> dict[str, Any]:
        self._require_open()
        flags, mask = np.asarray(self.facts["flags"]), np.asarray(self.facts["channel_mask"])
        return {
            "facts": self.num_facts,
            "mentions": self.num_mentions,
            "low_confidence": int(np.count_nonzero(flags & FLAG_LOW_CONFIDENCE)),
            "multi_channel": int(np.count_nonzero(flags & FLAG_MULTI_CHANNEL)),
            "induced": int(np.count_nonzero(flags & FLAG_INDUCED)),
            "channels": {
                name: int(np.count_nonzero(mask >> c & 1)) for c, name in enumerate(CHANNELS)
            },
            "mean_confidence": float(self.facts["confidence"].mean()) if self.num_facts else 0.0,
            "confidence_histogram": self.confidence_histogram(),
            "bytes": sum(int(t.nbytes) for t in self._files().values()),
        }


def _same_key(a: npt.NDArray[Any], b: npt.NDArray[Any]) -> npt.NDArray[np.bool_]:
    same = np.ones(a.size, dtype=np.bool_)
    for column in ("src_id", "rel_id", "dst_id"):
        same &= a[column] == b[column]
    return same


def _replace(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    fsync_file(tmp)
    tmp.replace(path)


__all__ = [
    "CATEGORY",
    "CHANNELS",
    "CONSTRUCTION",
    "FACT_DTYPE",
    "FLAG_INDUCED",
    "FLAG_LOW_CONFIDENCE",
    "FLAG_MULTI_CHANNEL",
    "INFOBOX",
    "MENTION_DTYPE",
    "QUAL_AFTER_DELIMITER",
    "QUAL_CLAUSE_BREAK",
    "QUAL_EMBEDDED",
    "QUAL_NESTED_TEMPLATE",
    "QUAL_PARENTHETICAL",
    "QUAL_REVERSED_BRIDGE",
    "QUAL_SECONDARY_INFOBOX",
    "WIKILINK",
    "EvidenceMention",
    "EvidenceStore",
    "FactEvidenceSummary",
    "StringInterner",
]

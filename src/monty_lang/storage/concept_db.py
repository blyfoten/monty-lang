"""SQLite (WAL) side of the cortical store: concept cards, aliases, causal edges, delta log.

One writer connection is used under the store's write lock. Readers borrow pooled connections, so
they never block the writer. The durable vector delta and the active-segment pointer live in the
same database as the cards, so one commit covers a concept's text and its vector.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from monty_lang.storage.metadata import (
    SCHEMA_VERSION,
    StorageCorruptionError,
    StorageError,
)

Durability = Literal["full", "normal"]

_PARAM_CHUNK = 500
_PAGE = 1000

_SCHEMA = """
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL) WITHOUT ROWID;
CREATE TABLE blobs (name TEXT PRIMARY KEY, data BLOB NOT NULL);
CREATE TABLE roles (code INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE);
CREATE TABLE concepts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    cid TEXT NOT NULL UNIQUE,
    name TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    family TEXT NOT NULL DEFAULT 'custom',
    concept_type TEXT NOT NULL DEFAULT '',
    is_novel INTEGER NOT NULL DEFAULT 0,
    token_key TEXT NOT NULL,
    source_key TEXT,
    extra TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX concepts_family ON concepts(family);
CREATE INDEX concepts_novel ON concepts(id) WHERE is_novel = 1;
CREATE INDEX concepts_tokens ON concepts(token_key);
CREATE UNIQUE INDEX concepts_source ON concepts(source_key) WHERE source_key IS NOT NULL;
CREATE TABLE facts (
    concept_id INTEGER NOT NULL REFERENCES concepts(id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    text TEXT NOT NULL,
    PRIMARY KEY (concept_id, role)
) WITHOUT ROWID;
CREATE TABLE aliases (
    alias TEXT NOT NULL, cid TEXT NOT NULL, PRIMARY KEY (alias, cid)
) WITHOUT ROWID;
CREATE INDEX aliases_cid ON aliases(cid);
CREATE TABLE edges (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT NOT NULL,
    target TEXT NOT NULL,
    relation TEXT NOT NULL,
    polarity INTEGER NOT NULL CHECK (polarity IN (-1, 1)),
    evidence_text TEXT NOT NULL,
    doc_id TEXT NOT NULL,
    support_count INTEGER NOT NULL,
    episodes TEXT NOT NULL,
    source_models TEXT NOT NULL,
    UNIQUE (source, target)
);
CREATE INDEX edges_target ON edges(target);
CREATE TABLE pending_edges (
    source_key TEXT NOT NULL, target_key TEXT NOT NULL, relation TEXT NOT NULL,
    polarity INTEGER NOT NULL, doc_id TEXT NOT NULL,
    PRIMARY KEY (source_key, target_key, relation)
) WITHOUT ROWID;
CREATE TABLE tactile (
    id INTEGER PRIMARY KEY,
    concept_id INTEGER NOT NULL REFERENCES concepts(id) ON DELETE CASCADE,
    lm INTEGER NOT NULL, role TEXT NOT NULL, kind TEXT NOT NULL, data BLOB NOT NULL
);
CREATE INDEX tactile_concept ON tactile(concept_id);
CREATE TABLE objects (
    id INTEGER PRIMARY KEY, kind TEXT NOT NULL, key TEXT NOT NULL, payload TEXT NOT NULL,
    UNIQUE (kind, key)
);
CREATE TABLE delta (
    key INTEGER PRIMARY KEY, seq INTEGER NOT NULL, codes BLOB, scale REAL, norm REAL
);
CREATE VIRTUAL TABLE concepts_fts USING fts5(
    cid, description, family, content='concepts', content_rowid='id',
    tokenize='unicode61 remove_diacritics 2', detail=none, columnsize=0
);
CREATE TRIGGER concepts_fts_insert AFTER INSERT ON concepts BEGIN
    INSERT INTO concepts_fts(rowid, cid, description, family)
    VALUES (new.id, new.cid, new.description, new.family);
END;
CREATE TRIGGER concepts_fts_delete AFTER DELETE ON concepts BEGIN
    INSERT INTO concepts_fts(concepts_fts, rowid, cid, description, family)
    VALUES ('delete', old.id, old.cid, old.description, old.family);
END;
CREATE TRIGGER concepts_fts_update AFTER UPDATE OF cid, description, family ON concepts BEGIN
    INSERT INTO concepts_fts(concepts_fts, rowid, cid, description, family)
    VALUES ('delete', old.id, old.cid, old.description, old.family);
    INSERT INTO concepts_fts(rowid, cid, description, family)
    VALUES (new.id, new.cid, new.description, new.family);
END;
"""


@dataclass
class EdgeRecord:
    """One signed causal edge; field-compatible with ``CausalEdge``."""

    source: str
    target: str
    relation: str
    polarity: int
    evidence_text: str = ""
    doc_id: str = ""
    support_count: int = 1
    episodes: list[str] = field(default_factory=list)
    source_models: list[str] = field(default_factory=list)


@dataclass
class ConceptRecord:
    """One concept card. ``description`` doubles as the card's ``define`` fact."""

    concept_id: str
    description: str = ""
    name: str = ""
    family: str = "custom"
    concept_type: str = ""
    is_novel: bool = False
    facts: dict[str, str] = field(default_factory=dict)
    aliases: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)
    source_key: str | None = None

    def to_card(self) -> dict[str, Any]:
        """The ``concept_cards`` dictionary shape used by the chat and Playground."""
        facts = {"define": self.description} if self.description else {}
        return {
            **self.extra,
            "family": self.family,
            "is_novel": self.is_novel,
            "facts": {**facts, **self.facts},
        }


def singular(token: str) -> str:
    """Strip a plain plural "s", matching the chat router's own token normalization."""
    return token[:-1] if len(token) > 4 and token.endswith("s") and not token.endswith("ss") else token


def token_key(text: str) -> str:
    """Order-independent key of the content words in a slug or phrase."""
    words = {singular(t) for t in re.findall(r"[^\W_]+", text.lower()) if len(t) >= 3}
    return " ".join(sorted(words))


def _chunks(items: Sequence[Any]) -> Iterator[Sequence[Any]]:
    for i in range(0, len(items), _PARAM_CHUNK):
        yield items[i : i + _PARAM_CHUNK]


def _marks(items: Sequence[Any]) -> str:
    return ",".join("?" * len(items))


_CONCEPT_COLS = "id, cid, name, description, family, concept_type, is_novel, source_key, extra"
_EDGE_COLS = (
    "source, target, relation, polarity, evidence_text, doc_id, support_count, episodes,"
    " source_models"
)


def _edge(row: Sequence[Any]) -> EdgeRecord:
    return EdgeRecord(*row[:7], json.loads(row[7]), json.loads(row[8]))


class ConceptDB:
    """Connections, transactions, and SQL for one store directory."""

    def __init__(
        self, path: Path, *, read_only: bool, create: bool, durability: Durability
    ) -> None:
        self.path = path
        self.read_only = read_only
        self.write_lock = threading.RLock()
        self._pool: list[sqlite3.Connection] = []
        self._pool_lock = threading.Lock()
        self._closed = False
        self._depth = 0
        self._owner: int | None = None
        self._writer: sqlite3.Connection | None = None
        if not create and not path.is_file():
            raise StorageCorruptionError(f"Not a cortical store (missing {path}).")
        try:
            if not read_only:
                self._writer = self._connect("rwc" if create else "rw")
                if create:
                    self._writer.execute("PRAGMA auto_vacuum=INCREMENTAL")
                self._writer.execute("PRAGMA journal_mode=WAL")
                self._writer.execute(f"PRAGMA synchronous={durability.upper()}")
                self._writer.execute("PRAGMA foreign_keys=ON")
                if create:
                    self._writer.executescript("BEGIN;" + _SCHEMA + "COMMIT;")
                    self._writer.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
            with self.reader() as conn:
                version = conn.execute("PRAGMA user_version").fetchone()[0]
            if version != SCHEMA_VERSION:
                raise StorageCorruptionError(
                    f"Unsupported store schema {version} in '{path}' (expected {SCHEMA_VERSION})."
                )
        except sqlite3.DatabaseError as exc:
            self.close()
            raise StorageCorruptionError(f"Cannot open concept database '{path}': {exc}") from exc
        except BaseException:
            self.close()
            raise

    # -- connections and transactions ----------------------------------------------------------

    def _connect(self, mode: str) -> sqlite3.Connection:
        conn = sqlite3.connect(
            f"{self.path.resolve().as_uri()}?mode={mode}",
            uri=True,
            isolation_level=None,
            check_same_thread=False,
            timeout=30.0,
        )
        conn.execute("PRAGMA cache_size=-4000")
        return conn

    @contextmanager
    def reader(self) -> Iterator[sqlite3.Connection]:
        """Borrow a read connection. Inside a transaction, its thread reads its own writes."""
        if self._owner == threading.get_ident():
            assert self._writer is not None
            yield self._writer
            return
        with self._pool_lock:
            if self._closed:
                raise StorageError("The cortical store is closed.")
            conn = self._pool.pop() if self._pool else None
        if conn is None:
            conn = self._connect("ro")
        try:
            yield conn
        finally:
            if conn.in_transaction:
                conn.rollback()
            with self._pool_lock:
                keep = not self._closed and len(self._pool) < 8
                if keep:
                    self._pool.append(conn)
            if not keep:
                conn.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Serialize writers; nested calls join the outer transaction."""
        if self.read_only:
            raise StorageError("The cortical store was opened read-only.")
        with self.write_lock:
            if self._writer is None:
                raise StorageError("The cortical store is closed.")
            if self._depth:
                yield self._writer
                return
            self._writer.execute("BEGIN IMMEDIATE")
            self._depth, self._owner = 1, threading.get_ident()
            try:
                yield self._writer
                self._writer.execute("COMMIT")
            except BaseException:
                if self._writer.in_transaction:
                    self._writer.execute("ROLLBACK")
                raise
            finally:
                self._depth, self._owner = 0, None

    @property
    def in_transaction(self) -> bool:
        return self._owner == threading.get_ident()

    def reclaim_space(self) -> None:
        """Return pages freed by compaction to the filesystem."""
        with self.write_lock:
            if self._writer is not None and not self._depth:
                self._writer.execute("PRAGMA incremental_vacuum").fetchall()
                self._writer.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()

    def close(self) -> None:
        with self.write_lock:
            with self._pool_lock:
                self._closed = True
                pool, self._pool = self._pool, []
            for conn in pool:
                conn.close()
            if self._writer is not None:
                self._writer.close()  # the last close checkpoints the WAL
                self._writer = None

    # -- metadata ------------------------------------------------------------------------------

    def get_meta(self, key: str, default: str | None = None) -> str | None:
        with self.reader() as conn:
            row = conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row[0] if row else default

    def set_meta(self, key: str, value: str) -> None:
        with self.transaction() as conn:
            conn.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (key, value))

    def get_blob(self, name: str) -> bytes | None:
        with self.reader() as conn:
            row = conn.execute("SELECT data FROM blobs WHERE name=?", (name,)).fetchone()
        return row[0] if row else None

    def set_blob(self, name: str, data: bytes) -> None:
        with self.transaction() as conn:
            conn.execute("INSERT OR REPLACE INTO blobs VALUES (?,?)", (name, data))

    # -- concepts ------------------------------------------------------------------------------

    def ids_of(self, cids: Iterable[str]) -> dict[str, int]:
        """Map each known concept ID to its row ID."""
        found: dict[str, int] = {}
        with self.reader() as conn:
            for part in _chunks(list(dict.fromkeys(cids))):
                found.update(
                    conn.execute(f"SELECT cid, id FROM concepts WHERE cid IN ({_marks(part)})", part)
                )
        return found

    def cids_of(self, row_ids: Iterable[int]) -> dict[int, str]:
        found: dict[int, str] = {}
        with self.reader() as conn:
            for part in _chunks(list(dict.fromkeys(row_ids))):
                found.update(
                    conn.execute(f"SELECT id, cid FROM concepts WHERE id IN ({_marks(part)})", part)
                )
        return found

    def cids_by_source(self, source_keys: Iterable[str]) -> dict[str, str]:
        found: dict[str, str] = {}
        with self.reader() as conn:
            for part in _chunks(list(source_keys)):
                found.update(
                    conn.execute(
                        "SELECT source_key, cid FROM concepts WHERE source_key IN"
                        f" ({_marks(part)})",
                        part,
                    )
                )
        return found

    def cids_by_tokens(self, keys: Iterable[str], *, limit: int = 64) -> list[str]:
        """Concepts whose content words equal one of ``keys``, in insertion order."""
        found: list[tuple[int, str]] = []
        with self.reader() as conn:
            for part in _chunks([k for k in dict.fromkeys(keys) if k]):
                found += conn.execute(
                    f"SELECT id, cid FROM concepts WHERE token_key IN ({_marks(part)}) LIMIT ?",
                    [*part, limit],
                )
        return [cid for _, cid in sorted(found)[:limit]]

    def resolve_alias(self, alias: str) -> str | None:
        """Concept for an alias, or ``None`` when it is unknown or ambiguous."""
        with self.reader() as conn:
            rows = conn.execute(
                "SELECT a.cid FROM aliases a JOIN concepts c ON c.cid = a.cid"
                " WHERE a.alias=? LIMIT 2",
                (alias,),
            ).fetchall()
        return rows[0][0] if len(rows) == 1 else None

    def concepts(self, cids: Sequence[str]) -> dict[str, ConceptRecord]:
        out: dict[str, ConceptRecord] = {}
        with self.reader() as conn:
            for part in _chunks(cids):
                rows = conn.execute(
                    f"SELECT {_CONCEPT_COLS} FROM concepts WHERE cid IN ({_marks(part)})", part
                ).fetchall()
                out.update((r.concept_id, r) for r in self._records(conn, rows))
        return out

    def _records(
        self, conn: sqlite3.Connection, rows: Sequence[Sequence[Any]]
    ) -> list[ConceptRecord]:
        by_id: dict[int, ConceptRecord] = {}
        for row_id, cid, name, desc, family, ctype, novel, source_key, extra in rows:
            by_id[row_id] = ConceptRecord(
                cid, desc, name, family, ctype, bool(novel), {}, [], json.loads(extra), source_key
            )
        for part in _chunks(list(by_id)):
            for row_id, role, text in conn.execute(
                f"SELECT concept_id, role, text FROM facts WHERE concept_id IN ({_marks(part)})",
                part,
            ):
                by_id[row_id].facts[role] = text
        return list(by_id.values())

    def aliases_of(self, cid: str) -> list[str]:
        with self.reader() as conn:
            return [r[0] for r in conn.execute("SELECT alias FROM aliases WHERE cid=?", (cid,))]

    def iter_cids(self) -> Iterator[str]:
        """Every concept ID in insertion order, one bounded page at a time."""
        last = 0
        while True:
            with self.reader() as conn:
                rows = conn.execute(
                    "SELECT id, cid FROM concepts WHERE id > ? ORDER BY id LIMIT ?", (last, _PAGE)
                ).fetchall()
            if not rows:
                return
            last = rows[-1][0]
            yield from (r[1] for r in rows)

    def iter_concepts(self) -> Iterator[ConceptRecord]:
        last = 0
        while True:
            with self.reader() as conn:
                rows = conn.execute(
                    f"SELECT {_CONCEPT_COLS} FROM concepts WHERE id > ? ORDER BY id LIMIT ?",
                    (last, _PAGE),
                ).fetchall()
                records = self._records(conn, rows)
            if not rows:
                return
            last = rows[-1][0]
            yield from records

    def search_text(
        self, query: str, *, family: str = "", novel_only: bool = False, limit: int = 80
    ) -> list[str]:
        """Concepts whose ID starts with, or whose text contains words starting with, ``query``."""
        where, params = "", []
        if family:
            where += " AND c.family = ? COLLATE NOCASE"
            params.append(family)
        if novel_only:
            where += " AND c.is_novel = 1"
        words = re.findall(r"[^\W_]+", query.lower())
        with self.reader() as conn:
            if not words:
                sql = f"SELECT c.cid FROM concepts c WHERE 1{where} ORDER BY c.cid LIMIT ?"
                return [r[0] for r in conn.execute(sql, [*params, limit])]
            slug = "_".join(words)
            hits = conn.execute(
                "SELECT c.cid FROM concepts c WHERE c.cid >= ? AND c.cid < ?"
                f"{where} ORDER BY c.cid LIMIT ?",
                [slug, slug + "\U0010ffff", *params, limit],
            ).fetchall()
            match = " ".join(f'"{w}"*' for w in words)
            hits += conn.execute(
                "SELECT c.cid FROM concepts_fts f JOIN concepts c ON c.id = f.rowid"
                f" WHERE concepts_fts MATCH ?{where} LIMIT ?",
                [match, *params, limit],
            ).fetchall()
        return list(dict.fromkeys(r[0] for r in hits))[:limit]

    def families(self) -> list[str]:
        """Distinct families via an index skip-scan, so cost follows families, not concepts."""
        with self.reader() as conn:
            rows = conn.execute(
                "WITH RECURSIVE f(x) AS (SELECT MIN(family) FROM concepts UNION ALL"
                " SELECT (SELECT MIN(family) FROM concepts WHERE family > x) FROM f"
                " WHERE x IS NOT NULL) SELECT x FROM f WHERE x IS NOT NULL"
            )
            return [r[0] for r in rows]

    def is_empty(self) -> bool:
        with self.reader() as conn:
            return conn.execute("SELECT 1 FROM concepts LIMIT 1").fetchone() is None

    def count(self, what: Literal["concepts", "novel", "edges", "delta"]) -> int:
        source = {
            "concepts": "concepts",
            "novel": "concepts WHERE is_novel = 1",
            "edges": "edges",
            "delta": "delta",
        }[what]
        with self.reader() as conn:
            return int(conn.execute(f"SELECT COUNT(*) FROM {source}").fetchone()[0])

    # -- edges ---------------------------------------------------------------------------------

    def _edges_where(self, where: str, params: Sequence[Any]) -> list[EdgeRecord]:
        with self.reader() as conn:
            rows = conn.execute(f"SELECT {_EDGE_COLS} FROM edges {where}", params).fetchall()
        return [_edge(r) for r in rows]

    def get_edge(self, source: str, target: str) -> EdgeRecord | None:
        hits = self._edges_where("WHERE source=? AND target=?", (source, target))
        return hits[0] if hits else None

    def edges_from(self, source: str) -> list[EdgeRecord]:
        return self._edges_where("WHERE source=? ORDER BY id", (source,))

    def edges_to(self, target: str) -> list[EdgeRecord]:
        return self._edges_where("WHERE target=? ORDER BY id", (target,))

    def strongest_edges(self, limit: int) -> list[EdgeRecord]:
        """Best-supported, most recent edges, returned in insertion order."""
        return self._edges_where(
            "WHERE id IN (SELECT id FROM edges ORDER BY support_count DESC, id DESC LIMIT ?)"
            " ORDER BY id",
            (limit,),
        )

    def opposing_edge(self, source: str) -> EdgeRecord | None:
        """First edge pushing one of ``source``'s targets in the opposite direction."""
        hits = self._edges_where(
            "WHERE id = (SELECT MIN(e2.id) FROM edges e1 JOIN edges e2 ON e2.target = e1.target"
            " AND e2.source != e1.source AND e2.polarity = -e1.polarity WHERE e1.source = ?)",
            (source,),
        )
        return hits[0] if hits else None

    def edge_nodes(self, names: Iterable[str]) -> set[str]:
        """The subset of ``names`` that appear as an edge endpoint."""
        found: set[str] = set()
        with self.reader() as conn:
            for part in _chunks(list(names)):
                for col in ("source", "target"):
                    sql = f"SELECT DISTINCT {col} FROM edges WHERE {col} IN ({_marks(part)})"
                    found.update(r[0] for r in conn.execute(sql, part))
        return found

    def iter_edges(self) -> Iterator[EdgeRecord]:
        last = 0
        while True:
            with self.reader() as conn:
                rows = conn.execute(
                    f"SELECT {_EDGE_COLS}, id FROM edges WHERE id > ? ORDER BY id LIMIT ?",
                    (last, _PAGE),
                ).fetchall()
            if not rows:
                return
            last = rows[-1][-1]
            yield from (_edge(r) for r in rows)

    def put_edge(self, edge: EdgeRecord) -> None:
        """Insert or fully replace one edge, keeping its original position."""
        with self.transaction() as conn:
            conn.execute(
                f"INSERT INTO edges ({_EDGE_COLS}) VALUES (?,?,?,?,?,?,?,?,?)"
                " ON CONFLICT (source, target) DO UPDATE SET relation=excluded.relation,"
                " polarity=excluded.polarity, evidence_text=excluded.evidence_text,"
                " doc_id=excluded.doc_id, support_count=excluded.support_count,"
                " episodes=excluded.episodes, source_models=excluded.source_models",
                (
                    edge.source, edge.target, edge.relation, edge.polarity, edge.evidence_text,
                    edge.doc_id, edge.support_count, json.dumps(edge.episodes),
                    json.dumps(edge.source_models),
                ),
            )

    def delete_edge(self, source: str, target: str) -> bool:
        with self.transaction() as conn:
            cur = conn.execute("DELETE FROM edges WHERE source=? AND target=?", (source, target))
            return cur.rowcount > 0

    # -- tactile planes and walls --------------------------------------------------------------

    def replace_tactile(self, cid: str, rows: Iterable[tuple[int, str, str, bytes]]) -> None:
        """Replace a concept's ``(column, role, kind, float32 bytes)`` tactile memories."""
        with self.transaction() as conn:
            row_id = self.ids_of([cid])[cid]
            conn.execute("DELETE FROM tactile WHERE concept_id=?", (row_id,))
            conn.executemany(
                "INSERT INTO tactile (concept_id, lm, role, kind, data) VALUES (?,?,?,?,?)",
                [(row_id, *r) for r in rows],
            )

    def tactile_of(self, cids: Sequence[str]) -> list[tuple[str, int, str, str, bytes]]:
        out: list[tuple[str, int, str, str, bytes]] = []
        with self.reader() as conn:
            for part in _chunks(cids):
                out += conn.execute(
                    "SELECT c.cid, t.lm, t.role, t.kind, t.data FROM tactile t"
                    f" JOIN concepts c ON c.id = t.concept_id WHERE c.cid IN ({_marks(part)})"
                    " ORDER BY t.id",
                    part,
                ).fetchall()
        return out

    # -- small JSON objects (schemas, quarantined contradictions) ------------------------------

    def put_object(self, kind: str, key: str, payload: dict[str, Any]) -> None:
        with self.transaction() as conn:
            conn.execute(
                "INSERT INTO objects (kind, key, payload) VALUES (?,?,?)"
                " ON CONFLICT (kind, key) DO UPDATE SET payload=excluded.payload",
                (kind, key, json.dumps(payload)),
            )

    def delete_objects(self, kind: str) -> None:
        with self.transaction() as conn:
            conn.execute("DELETE FROM objects WHERE kind=?", (kind,))

    def objects(self, kind: str) -> list[tuple[str, dict[str, Any]]]:
        with self.reader() as conn:
            rows = conn.execute(
                "SELECT key, payload FROM objects WHERE kind=? ORDER BY id", (kind,)
            ).fetchall()
        return [(key, json.loads(payload)) for key, payload in rows]

"""Scalable cortical store: SQLite concept cards plus memory-mapped vectors and a delta buffer.

Write path: one SQLite transaction stores the card and the quantized vector (in the ``delta``
table), then the vector becomes searchable in memory. Base files are never modified.

Read path: base segment (memory-mapped) + delta buffer (in RAM), with superseded and deleted base
rows masked out.

Compaction: merges both into a new segment directory while reads and writes continue, then
publishes it by updating the active-segment pointer and clearing the merged delta rows in one
SQLite transaction. SQLite is the only source of truth, so a crash at any point leaves either the
old state or the new one; leftover directories are removed on the next open.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import sqlite3
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, NamedTuple, Self

import numpy as np
import numpy.typing as npt

from monty_lang.storage.concept_db import (
    ConceptDB,
    ConceptRecord,
    Durability,
    EdgeRecord,
    token_key,
)
from monty_lang.storage.delta import DeltaBuffer, DeltaView
from monty_lang.storage.metadata import (
    EncoderMetadata,
    IncompatibleVectorSpaceError,
    StorageCorruptionError,
    StorageError,
    StoreLockedError,
    fsync_file,
)
from monty_lang.storage.quantized_memmap import (
    CODE_DTYPES,
    QuantizedRows,
    RowFilter,
    SimilarityMetric,
    dequantize,
    normalize_rows,
    quantize,
    top_k_rows,
    validate_matrix,
)
from monty_lang.storage.sdr_index import SDR65kEncoder
from monty_lang.storage.segment import (
    MAX_ROLES,
    ROLE_BITS,
    Segment,
    SegmentWriter,
    make_key,
)

logger = logging.getLogger(__name__)

SearchMode = Literal["auto", "sdr", "exact"]

DB_NAME = "cortex.sqlite"
DEFAULT_ROLE = "define"
DEFAULT_COMPACT_ROWS = 20_000

# Below this many rows an exact scan is as fast as the SDR index, so ``auto`` just scans.
_EXACT_ROWS = 20_000
# Banded SimHash finds close neighbors reliably but misses distant ones. ``auto`` therefore tries
# (probes, minimum cosine) in order and accepts the first shortlist whose results are close enough,
# else it scans exactly. The cutoffs find over 99% of single neighbors among 100k random vectors;
# real top-10 recall is measured in docs/track3-scaling.md.
_SDR_LADDER = ((1, 0.88), (3, 0.72))
_SDR_PROBES = 3
_SDR_CANDIDATES = 512
_MERGE_ROWS = 8192


class SearchHit(NamedTuple):
    concept_id: str
    role: str
    score: float


class _Snapshot(NamedTuple):
    segment: Segment | None
    dead: npt.NDArray[np.int64]  # sorted base rows replaced or deleted by the delta
    delta: DeltaView


@dataclass(frozen=True)
class CompactionReport:
    generation: int
    rows: int
    merged_delta_rows: int
    seconds: float


def _lock_file(path: Path) -> int | None:
    """Take an exclusive advisory lock, or return ``None`` on platforms without ``fcntl``."""
    try:
        import fcntl
    except ImportError:
        return None
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        os.close(fd)
        raise StoreLockedError(
            f"'{path.parent}' is already open for writing. Close the other session or open it "
            "read-only."
        ) from exc
    return fd


class CorticalStore:
    """Thread-safe store for 100k-1M concepts. One writer handle, any number of readers.

    A read-only handle sees cards live but vectors as of when it was opened.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        read_only: bool = False,
        durability: Durability = "full",
        compact_rows: int | None = DEFAULT_COMPACT_ROWS,
        _create: EncoderMetadata | None = None,
    ) -> None:
        self.path = Path(path)
        self.read_only = read_only
        self.compact_rows = compact_rows
        self.last_compaction_error: Exception | None = None
        self._segments_dir = self.path / "segments"
        self._mem_lock = threading.Lock()
        self._compact_lock = threading.Lock()
        self._compactor: threading.Thread | None = None
        self._retry_compaction_at = 0.0
        self._closed = False
        # Tests set this to interrupt compaction at a named step.
        self._fault_hook: Callable[[str], None] = lambda step: None

        self._lock_fd = None if read_only else _lock_file(self.path / "LOCK")
        try:
            self._db = ConceptDB(
                self.path / DB_NAME,
                read_only=read_only,
                create=_create is not None,
                durability=durability,
            )
        except BaseException:
            self._release_lock()
            raise
        try:
            if _create is not None:
                self._db.set_meta("encoder", json.dumps(_create.to_dict()))
            self.encoder = self._load_encoder()
            self._sdr = SDR65kEncoder(
                dim=self.encoder.embedding_dim,
                sdr_bits=self.encoder.sdr_bits,
                sdr_k=self.encoder.sdr_k,
                seed=self.encoder.sdr_seed,
            )
            self._load_state()
            if not read_only:
                self._remove_orphans()
                if self._staged_only:
                    self.compact()
        except BaseException:
            self.close()
            raise

    # -- opening and closing -------------------------------------------------------------------

    @staticmethod
    def is_store(path: str | Path) -> bool:
        return (Path(path) / DB_NAME).is_file()

    @classmethod
    def create(cls, path: str | Path, encoder: EncoderMetadata, **kwargs: Any) -> Self:
        """Create an empty store. Refuses to touch a directory that already holds one."""
        root = Path(path)
        if root.exists() and (not root.is_dir() or any(root.iterdir())):
            raise FileExistsError(f"'{root}' already exists and is not an empty directory.")
        (root / "segments").mkdir(parents=True, exist_ok=True)
        return cls(root, _create=encoder, **kwargs)

    @classmethod
    def open(
        cls, path: str | Path, *, encoder: EncoderMetadata | None = None, **kwargs: Any
    ) -> Self:
        """Open an existing store, refusing an ``encoder`` from another vector space."""
        if not cls.is_store(path):
            raise FileNotFoundError(f"No cortical store at '{path}'.")
        if encoder is not None:
            # Checked first so that a refused open has no side effects.
            cls.read_encoder(path).require_same_space(encoder)
        return cls(path, **kwargs)

    @staticmethod
    def read_encoder(path: str | Path) -> EncoderMetadata:
        """Read a store's vector-space description without opening its vectors."""
        db = ConceptDB(Path(path) / DB_NAME, read_only=True, create=False, durability="full")
        try:
            raw = db.get_meta("encoder")
        finally:
            db.close()
        if raw is None:
            raise StorageCorruptionError(f"Store '{path}' has no encoder metadata.")
        return EncoderMetadata.from_dict(json.loads(raw))

    def _load_encoder(self) -> EncoderMetadata:
        raw = self._db.get_meta("encoder")
        if raw is None:
            raise StorageCorruptionError(f"Store '{self.path}' has no encoder metadata.")
        return EncoderMetadata.from_dict(json.loads(raw))

    def _load_state(self) -> None:
        """Map the active segment and replay the durable delta."""
        for attempt in range(5):
            try:
                self._load_state_once()
                return
            except StorageCorruptionError:
                # A writer may have replaced the segment between our two reads.
                if not self.read_only or attempt == 4:
                    raise
                time.sleep(0.05)

    def _load_state_once(self) -> None:
        with self._db.reader() as conn:
            if not conn.in_transaction:
                conn.execute("BEGIN")
            meta = dict(
                conn.execute("SELECT key, value FROM meta WHERE key IN ('segment', 'generation')")
            )
            self._roles = dict(conn.execute("SELECT name, code FROM roles"))
            n_delta, self._seq = conn.execute(
                "SELECT COUNT(*), COALESCE(MAX(seq), 0) FROM delta"
            ).fetchone()
            # An interrupted bulk ingest can leave more delta rows than belong in memory.
            limit = 4 * (self.compact_rows or DEFAULT_COMPACT_ROWS)
            self._staged_only = not self.read_only and n_delta > limit
            rows = (
                []
                if self._staged_only
                else conn.execute(
                    "SELECT key, codes, scale, norm FROM delta ORDER BY key"
                ).fetchall()
            )
        name = meta.get("segment", "")
        segment = Segment(self._segments_dir / name, self.encoder) if name else None
        keys, data, live = self._decode_delta(rows)
        delta = DeltaBuffer.from_rows(
            keys, dequantize(data.codes, data.scales), data.norms, live
        )
        dead = segment.rows_for_keys(keys) if segment else np.empty(0, dtype=np.int64)
        with self._mem_lock:
            self._generation = int(meta.get("generation", 0))
            self._segment, self._delta, self._dead = segment, delta, dead

    def _decode_delta(
        self, rows: Sequence[tuple[int, bytes | None, float, float]]
    ) -> tuple[npt.NDArray[np.int64], QuantizedRows, npt.NDArray[np.bool_]]:
        dtype = CODE_DTYPES[self.encoder.quantization]
        dim = self.encoder.embedding_dim
        blank = bytes(dim * dtype.itemsize)
        raw = b"".join(blank if r[1] is None else r[1] for r in rows)
        try:
            codes = np.frombuffer(raw, dtype=dtype).reshape(len(rows), dim)
        except ValueError as exc:
            raise StorageCorruptionError("A delta row has the wrong vector size.") from exc
        return (
            np.array([r[0] for r in rows], dtype=np.int64),
            QuantizedRows(
                codes,
                np.array([r[2] or 0.0 for r in rows], dtype=np.float32),
                np.array([r[3] or 0.0 for r in rows], dtype=np.float32),
            ),
            np.array([r[1] is not None for r in rows], dtype=np.bool_),
        )

    def _remove_orphans(self) -> None:
        """Delete segment directories that no committed state refers to."""
        active = self._segment.directory.name if self._segment else None
        self._segments_dir.mkdir(exist_ok=True)
        for entry in self._segments_dir.iterdir():
            if entry.is_dir() and entry.name != active and entry.name.startswith("seg_"):
                logger.info("Removing unreferenced segment %s", entry)
                shutil.rmtree(entry, ignore_errors=True)

    def _release_lock(self) -> None:
        if self._lock_fd is not None:
            os.close(self._lock_fd)
            self._lock_fd = None

    def close(self) -> None:
        """Finish any background compaction and release files. Safe to call twice."""
        compactor = self._compactor
        if compactor is not None and compactor is not threading.current_thread():
            compactor.join()
        with self._compact_lock, self._db.write_lock:
            self._closed = True
            with self._mem_lock:
                # Searches already running keep their own references to the mapped files.
                self._segment = None
                self._dead = np.empty(0, dtype=np.int64)
                self._delta = DeltaBuffer(1)
            self._db.close()
            self._release_lock()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # -- writes --------------------------------------------------------------------------------

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """Group several writes into one atomic, durable commit."""
        with self._db.write_lock:
            if self._db.in_transaction:
                yield
                return
            # Compaction swaps these only under the write lock, so they are stable in here.
            dead, roles = self._dead, self._roles
            try:
                with self._db.transaction():
                    yield
            except BaseException:
                with self._mem_lock:
                    self._delta.rollback()
                    self._dead, self._roles = dead, roles
                raise
            with self._mem_lock:
                self._delta.commit()
            self._maybe_autocompact()

    def upsert(
        self,
        concept_id: str,
        *,
        vectors: Mapping[str, npt.ArrayLike] | None = None,
        description: str | None = None,
        name: str | None = None,
        family: str | None = None,
        concept_type: str | None = None,
        is_novel: bool | None = None,
        facts: Mapping[str, str] | None = None,
        replace_facts: bool = False,
        aliases: Iterable[str] = (),
        extra: Mapping[str, Any] | None = None,
    ) -> None:
        """Create or update one concept. Arguments left as ``None`` keep their stored value."""
        if not concept_id:
            raise ValueError("concept_id must be non-empty.")
        dim = self.encoder.embedding_dim
        mats = {
            role: validate_matrix(np.asarray(v)[None, :], dim, name=f"vector '{role}'")
            for role, v in (vectors or {}).items()
        }
        facts = dict(facts or {})
        if "define" in facts:
            description = facts.pop("define")
        columns = {
            "description": description,
            "name": name,
            "family": family,
            "concept_type": concept_type,
            "is_novel": None if is_novel is None else int(is_novel),
            "extra": None if extra is None else json.dumps(dict(extra)),
        }
        changed = {k: v for k, v in columns.items() if v is not None}
        with self.transaction(), self._db.transaction() as conn:
            row = conn.execute("SELECT id FROM concepts WHERE cid=?", (concept_id,)).fetchone()
            if row is None:
                changed = {"name": concept_id, **changed}
                names = ["cid", "token_key", *changed]
                row_id = conn.execute(
                    f"INSERT INTO concepts ({','.join(names)})"
                    f" VALUES ({','.join('?' * len(names))})",
                    [concept_id, token_key(concept_id), *changed.values()],
                ).lastrowid
                assert row_id is not None
            else:
                row_id = row[0]
                if changed:
                    sets = ",".join(f"{k}=?" for k in changed)
                    conn.execute(
                        f"UPDATE concepts SET {sets} WHERE id=?", [*changed.values(), row_id]
                    )
            if replace_facts:
                conn.execute("DELETE FROM facts WHERE concept_id=?", (row_id,))
            conn.executemany(
                "INSERT OR REPLACE INTO facts VALUES (?,?,?)",
                [(row_id, role, text) for role, text in facts.items()],
            )
            conn.executemany(
                "INSERT OR IGNORE INTO aliases VALUES (?,?)", [(a, concept_id) for a in aliases]
            )
            for role, mat in mats.items():
                key = make_key(row_id, self._role_code(conn, role))
                rows = quantize(mat, self.encoder.quantization)
                self._stage(conn, np.array([key]), rows)
                self._apply(key, dequantize(rows.codes, rows.scales)[0], float(rows.norms[0]))

    def delete(self, concept_id: str) -> bool:
        """Remove a concept with its vectors, facts, aliases, and causal edges."""
        with self.transaction(), self._db.transaction() as conn:
            row = conn.execute("SELECT id FROM concepts WHERE cid=?", (concept_id,)).fetchone()
            if row is None:
                return False
            lo, hi = make_key(row[0], 0), make_key(row[0] + 1, 0)
            keys = {
                k for (k,) in conn.execute("SELECT key FROM delta WHERE key>=? AND key<?", (lo, hi))
            }
            if self._segment is not None:
                keys.update(self._segment.keys[self._segment.rows_for_concept(row[0])].tolist())
            for key in sorted(keys):
                self._seq += 1
                conn.execute(
                    "INSERT OR REPLACE INTO delta VALUES (?,?,NULL,NULL,NULL)", (key, self._seq)
                )
                self._apply(key, None, 0.0)
            conn.execute("DELETE FROM concepts WHERE id=?", (row[0],))
            conn.execute("DELETE FROM aliases WHERE cid=?", (concept_id,))
            conn.execute(
                "DELETE FROM edges WHERE source=? OR target=?", (concept_id, concept_id)
            )
            return True

    def stage_batch(
        self,
        records: Sequence[ConceptRecord],
        vectors: npt.ArrayLike,
        *,
        role: str = DEFAULT_ROLE,
        edges: Iterable[EdgeRecord] = (),
        pending_edges: Iterable[tuple[str, str, str, int, str]] = (),
        redirects: Iterable[tuple[str, str]] = (),
        progress: tuple[str, str] | None = None,
    ) -> None:
        """Durably add one bulk batch without holding its vectors in memory.

        Cards are visible after each batch; vectors become searchable at the next ``compact()``.
        ``pending_edges`` are ``(source_key, target_key, relation, polarity, doc_id)`` rows for
        :meth:`resolve_pending_edges`, ``redirects`` are ``(alias, concept_id)`` pairs whose
        concept may arrive later, and ``progress`` is a metadata pair committed atomically with
        the batch so an interrupted ingest can resume.
        """
        mat = validate_matrix(vectors, self.encoder.embedding_dim)
        if len(records) != mat.shape[0]:
            raise ValueError(f"{len(records)} records but {mat.shape[0]} vectors.")
        if len({r.concept_id for r in records}) != len(records):
            raise ValueError("Duplicate concept IDs in one batch.")
        with self.transaction(), self._db.transaction() as conn:
            conn.executemany(
                "INSERT INTO concepts (cid, name, description, family, concept_type, is_novel,"
                " token_key, source_key, extra) VALUES (?,?,?,?,?,?,?,?,?)"
                " ON CONFLICT (cid) DO UPDATE SET name=excluded.name,"
                " description=excluded.description, family=excluded.family,"
                " concept_type=excluded.concept_type, is_novel=excluded.is_novel,"
                " source_key=excluded.source_key, extra=excluded.extra",
                [
                    (
                        r.concept_id, r.name or r.concept_id,
                        r.facts.get("define") or r.description, r.family, r.concept_type,
                        int(r.is_novel), token_key(r.concept_id), r.source_key,
                        json.dumps(r.extra),
                    )
                    for r in records
                ],
            )
            ids = self._db.ids_of(r.concept_id for r in records)
            conn.executemany(
                "INSERT OR REPLACE INTO facts VALUES (?,?,?)",
                [
                    (ids[r.concept_id], k, v)
                    for r in records
                    for k, v in r.facts.items()
                    if k != "define"
                ],
            )
            conn.executemany(
                "INSERT OR IGNORE INTO aliases VALUES (?,?)",
                [*((a, r.concept_id) for r in records for a in r.aliases), *redirects],
            )
            self.stage_vectors([r.concept_id for r in records], mat, role=role)
            for edge in edges:
                self.merge_edge(edge)
            conn.executemany(
                "INSERT OR REPLACE INTO pending_edges VALUES (?,?,?,?,?)", list(pending_edges)
            )
            if progress is not None:
                self._db.set_meta(*progress)

    def stage_vectors(
        self, concept_ids: Sequence[str], vectors: npt.ArrayLike, *, role: str = DEFAULT_ROLE
    ) -> None:
        """Durably add vectors for existing concepts; searchable at the next ``compact()``."""
        mat = validate_matrix(vectors, self.encoder.embedding_dim)
        with self.transaction(), self._db.transaction() as conn:
            ids = self._db.ids_of(concept_ids)
            code = self._role_code(conn, role)
            keys = np.array([make_key(ids[c], code) for c in concept_ids], dtype=np.int64)
            self._stage(conn, keys, quantize(mat, self.encoder.quantization))

    def _role_code(self, conn: sqlite3.Connection, role: str) -> int:
        code = self._roles.get(role)
        if code is None:
            code = len(self._roles)
            if code >= MAX_ROLES:
                raise StorageError(f"A store supports at most {MAX_ROLES} roles.")
            conn.execute("INSERT INTO roles VALUES (?,?)", (code, role))
            # Replace rather than mutate: readers may be iterating over the old mapping.
            self._roles = {**self._roles, role: code}
        return code

    def _stage(
        self, conn: sqlite3.Connection, keys: npt.NDArray[np.int64], rows: QuantizedRows
    ) -> None:
        codes = np.ascontiguousarray(rows.codes, dtype=CODE_DTYPES[self.encoder.quantization])
        params = []
        for key, code_row, scale, norm in zip(
            keys.tolist(), codes, rows.scales.tolist(), rows.norms.tolist(), strict=True
        ):
            self._seq += 1
            params.append((key, self._seq, code_row.tobytes(), scale, norm))
        conn.executemany("INSERT OR REPLACE INTO delta VALUES (?,?,?,?,?)", params)

    def _apply(self, key: int, unit: npt.NDArray[np.float32] | None, norm: float) -> None:
        """Make one committed-or-pending vector change visible to searches."""
        with self._mem_lock:
            if unit is None:
                self._delta.delete(key)
            else:
                self._delta.put(key, unit, norm)
            if self._segment is not None:
                for row in self._segment.rows_for_keys(np.array([key])):
                    pos = int(np.searchsorted(self._dead, row))
                    if pos == self._dead.size or self._dead[pos] != row:
                        self._dead = np.insert(self._dead, pos, row)

    def merge_edge(self, edge: EdgeRecord) -> bool:
        """Add an edge, or reinforce a matching one. Returns ``False`` for a contradiction.

        Contradicting edges are quarantined instead of overwriting the stored polarity.
        Repeating a ``doc_id`` that already supports the edge changes nothing.
        """
        with self._db.transaction():
            old = self._db.get_edge(edge.source, edge.target)
            if old is None:
                self._db.put_edge(edge)
            elif old.polarity != edge.polarity:
                self._db.put_object(
                    "contradiction",
                    f"{edge.doc_id}:{edge.source}:{edge.target}:{edge.polarity:+d}",
                    {
                        "doc_id": edge.doc_id,
                        "source": edge.source,
                        "target": edge.target,
                        "existing_relation": old.relation,
                        "existing_polarity": old.polarity,
                        "incoming_relation": edge.relation,
                        "incoming_polarity": edge.polarity,
                        "incoming_text": edge.evidence_text,
                    },
                )
                return False
            elif edge.doc_id != old.doc_id and edge.doc_id not in old.episodes:
                old.support_count += edge.support_count
                old.episodes.append(edge.doc_id)
                self._db.put_edge(old)
            return True

    def resolve_pending_edges(self) -> tuple[int, int]:
        """Turn pending edges whose target now exists into real ones: ``(added, dropped)``."""
        added = 0
        with self.transaction(), self._db.transaction() as conn:
            rows = conn.execute(
                "SELECT s.cid, t.cid, p.relation, p.polarity, p.doc_id FROM pending_edges p"
                " JOIN concepts s ON s.source_key = p.source_key"
                " JOIN concepts t ON t.source_key = p.target_key WHERE s.id != t.id"
            ).fetchall()
            for source, target, relation, polarity, doc_id in rows:
                added += self.merge_edge(
                    EdgeRecord(source, target, relation, polarity, doc_id=doc_id)
                )
            total = conn.execute("SELECT COUNT(*) FROM pending_edges").fetchone()[0]
            conn.execute("DELETE FROM pending_edges")
        return added, total - added

    # -- reads ---------------------------------------------------------------------------------

    def _snapshot(self) -> _Snapshot:
        with self._mem_lock:
            if self._closed:
                raise StorageError("The cortical store is closed.")
            return _Snapshot(self._segment, self._dead, self._delta.view())

    @property
    def db(self) -> ConceptDB:
        """Concept cards, aliases, edges, and small JSON objects."""
        return self._db

    @property
    def roles(self) -> list[str]:
        return list(self._roles)

    def __len__(self) -> int:
        return self._db.count("concepts")

    def __contains__(self, concept_id: object) -> bool:
        return isinstance(concept_id, str) and bool(self._db.ids_of([concept_id]))

    def get(self, concept_id: str) -> ConceptRecord | None:
        return self._db.concepts([concept_id]).get(concept_id)

    def search(
        self,
        query: npt.ArrayLike,
        *,
        top_k: int = 10,
        role: str | None = None,
        mode: SearchMode = "auto",
        metric: SimilarityMetric = "cosine",
        candidates: int = _SDR_CANDIDATES,
        trust_top: int | None = None,
    ) -> list[SearchHit]:
        """Best concepts for ``query``, one hit per concept, best first.

        ``sdr`` shortlists with the inverted index and re-ranks the shortlist. ``exact`` scans
        every row. ``auto`` uses the index and falls back to a scan when results look weak:
        the first ``trust_top`` of them (default: all ``top_k``) must be close matches.
        """
        raw = validate_matrix(np.asarray(query)[None, :], self.encoder.embedding_dim, name="query")
        units, norms = normalize_rows(raw)
        unit = units[0]
        snap, roles = self._snapshot(), self._roles
        if top_k <= 0 or norms[0] == 0.0 or (role is not None and role not in roles):
            return []
        code = None if role is None or len(roles) == 1 else roles[role]
        # Several roles of one concept can match, so fetch enough rows to still fill top_k.
        want = top_k if code is not None else top_k * max(1, len(roles))
        keys, scores = self._search_delta(snap.delta, unit, want, code, metric)
        if snap.segment is not None:
            rows, base_scores = self._search_base(
                snap, unit, want, code, metric, mode, max(candidates, want),
                min(trust_top or want, want),
            )
            scores = np.concatenate([base_scores, scores])
            keys, scores = top_k_rows(
                scores, np.concatenate([snap.segment.keys[rows], keys]), want
            )
        if metric == "dot":
            scores = scores * norms[0]

        names = self._db.cids_of((keys >> ROLE_BITS).tolist())
        role_names = {c: r for r, c in roles.items()}
        hits: dict[str, SearchHit] = {}
        for key, score in zip(keys.tolist(), scores.tolist(), strict=True):
            cid = names.get(key >> ROLE_BITS)  # None if deleted since the snapshot
            if cid is not None and cid not in hits:
                hits[cid] = SearchHit(cid, role_names.get(key & (MAX_ROLES - 1), ""), score)
        return list(hits.values())[:top_k]

    @staticmethod
    def _search_delta(
        view: DeltaView,
        unit: npt.NDArray[np.float32],
        top_k: int,
        role_code: int | None,
        metric: SimilarityMetric,
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float32]]:
        keep = view.live
        if role_code is not None:
            keep = keep & ((view.keys & (MAX_ROLES - 1)) == role_code)
        slots = np.flatnonzero(keep)
        if slots.size == 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
        scores = np.clip(view.units @ unit, -1.0, 1.0)[slots]
        if metric == "dot":
            scores = scores * view.norms[slots]
        return top_k_rows(scores, view.keys[slots], top_k)

    def _search_base(
        self,
        snap: _Snapshot,
        unit: npt.NDArray[np.float32],
        top_k: int,
        role_code: int | None,
        metric: SimilarityMetric,
        mode: SearchMode,
        candidates: int,
        trust_top: int,
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float32]]:
        segment = snap.segment
        assert segment is not None
        row_filter = self._row_filter(segment, snap.dead, role_code)
        ladder: tuple[tuple[int, float], ...] = ()
        if mode == "sdr":
            ladder = ((_SDR_PROBES, -1.0),)
        elif mode == "auto" and metric == "cosine" and segment.num_rows > _EXACT_ROWS:
            # The index ranks by angle, so it cannot shortlist a magnitude-aware dot product.
            ladder = _SDR_LADDER
        for probes, min_cosine in ladder:
            bits = self._sdr.encode_query(unit, probes=probes)
            rows, _ = segment.sdrs.query(bits, top_k=candidates, row_filter=row_filter)
            rows, scores = top_k_rows(
                segment.vectors.score(unit, rows, metric=metric), rows, top_k
            )
            if mode == "sdr" or (
                scores.size >= trust_top and scores[trust_top - 1] >= min_cosine
            ):
                return rows, scores
        return segment.vectors.search(unit, top_k=top_k, metric=metric, row_filter=row_filter)

    @staticmethod
    def _row_filter(
        segment: Segment, dead: npt.NDArray[np.int64], role_code: int | None
    ) -> RowFilter | None:
        if dead.size == 0 and role_code is None:
            return None

        def keep(rows: npt.NDArray[np.int64]) -> npt.NDArray[np.bool_]:
            mask = np.ones(rows.size, dtype=np.bool_)
            if dead.size:
                pos = np.minimum(np.searchsorted(dead, rows), dead.size - 1)
                mask &= dead[pos] != rows
            if role_code is not None:
                mask &= (segment.keys[rows] & (MAX_ROLES - 1)) == role_code
            return mask

        return keep

    def vectors_of(
        self, concept_ids: Iterable[str]
    ) -> dict[str, dict[str, npt.NDArray[np.float32]]]:
        """Stored unit vectors per concept and role."""
        ids = self._db.ids_of(concept_ids)
        role_names = {c: r for r, c in self._roles.items()}
        out: dict[str, dict[str, npt.NDArray[np.float32]]] = {cid: {} for cid in ids}
        with self._mem_lock:
            if self._closed:
                raise StorageError("The cortical store is closed.")
            segment, dead, view = self._segment, self._dead, self._delta.view()
            slots = [
                (cid, role, slot)
                for cid, row_id in ids.items()
                for code, role in role_names.items()
                if (slot := self._delta.slot(make_key(row_id, code))) is not None
            ]
        if segment is not None and ids:
            names = list(ids)
            starts = np.array([make_key(i, 0) for i in ids.values()], dtype=np.int64)
            lows = np.searchsorted(segment.keys, starts)
            highs = np.searchsorted(segment.keys, starts + MAX_ROLES)
            owners = np.repeat(np.arange(len(names)), highs - lows)
            rows = np.concatenate(
                [np.arange(lo, hi, dtype=np.int64) for lo, hi in zip(lows, highs, strict=True)]
            )
            keep = ~np.isin(rows, dead)
            rows, owners = rows[keep], owners[keep]
            mat = segment.vectors.vectors(rows)
            codes = (segment.keys[rows] & (MAX_ROLES - 1)).tolist()
            for owner, code, vec in zip(owners.tolist(), codes, mat, strict=True):
                if code in role_names:
                    out[names[owner]][role_names[code]] = vec
        for cid, role, slot in slots:
            out[cid][role] = view.units[slot].copy()
        return out

    def concepts_without_vectors(self) -> list[str]:
        """Concepts that exist only as cards, for example after a symbolic-only merge."""
        with self._db.reader() as conn:
            ids = np.fromiter((r[0] for r in conn.execute("SELECT id FROM concepts")), np.int64)
        snap = self._snapshot()
        have = [snap.delta.keys[snap.delta.live] >> ROLE_BITS]
        if snap.segment is not None:
            have.append(np.delete(snap.segment.keys, snap.dead) >> ROLE_BITS)
        missing = np.setdiff1d(ids, np.concatenate(have)).tolist()
        names = self._db.cids_of(missing)
        return [names[i] for i in missing if i in names]

    # -- compaction ----------------------------------------------------------------------------

    def _maybe_autocompact(self) -> None:
        if self.compact_rows is None or self._delta.count < self.compact_rows:
            return
        if time.monotonic() >= self._retry_compaction_at:
            self.compact_async()

    def compact_async(self) -> threading.Thread:
        """Compact on a background thread; failures land in ``last_compaction_error``."""
        with self._db.write_lock:
            if self._closed:
                raise StorageError("The cortical store is closed.")
            if self._compactor is not None and self._compactor.is_alive():
                return self._compactor

            def run() -> None:
                try:
                    self.compact()
                    self.last_compaction_error = None
                except Exception as exc:  # noqa: BLE001 - reported through stats(), data is safe
                    self.last_compaction_error = exc
                    self._retry_compaction_at = time.monotonic() + 60.0
                    logger.warning("Background compaction failed: %s", exc)

            self._compactor = threading.Thread(target=run, name="cortical-compactor", daemon=True)
            self._compactor.start()
            return self._compactor

    def compact(self) -> CompactionReport | None:
        """Merge the delta into a new base segment. Returns ``None`` if there was nothing to do.

        Only the cut and the final publish hold the write lock; the merge itself runs alongside
        reads and writes. Changes made meanwhile stay in the delta.
        """
        if self.read_only:
            raise StorageError("The cortical store was opened read-only.")
        if self._db.in_transaction:
            raise StorageError("Cannot compact inside a transaction.")
        t0 = time.perf_counter()
        with self._compact_lock, self._db.reader() as conn:
            with self._db.write_lock:
                if self._closed:
                    raise StorageError("The cortical store is closed.")
                conn.execute("BEGIN")
                n_delta = conn.execute("SELECT COUNT(*) FROM delta").fetchone()[0]
                if n_delta == 0:
                    return None
                cut_seq, cut_slot = self._seq, self._delta.count
                base, generation = self._segment, self._generation + 1

            final = self._segments_dir / f"seg_{generation:08d}"
            tmp = final.with_suffix(".tmp")
            for leftover in (tmp, final):  # from an earlier failed attempt
                shutil.rmtree(leftover, ignore_errors=True)
            try:
                rows = self._build_segment(tmp, conn, base)
                conn.rollback()
                self._fault_hook("segment_built")
                os.rename(tmp, final)
                fsync_file(self._segments_dir)
                self._fault_hook("segment_renamed")
                segment = Segment(final, self.encoder) if rows else None
                self._publish(segment, generation, cut_seq, cut_slot)
            except BaseException:
                # An unpublished ``final`` is cleaned up by the next attempt or the next open.
                shutil.rmtree(tmp, ignore_errors=True)
                raise
        self._fault_hook("published")
        if base is not None:
            shutil.rmtree(base.directory, ignore_errors=True)
        if segment is None:
            shutil.rmtree(final, ignore_errors=True)
        self._db.reclaim_space()
        return CompactionReport(generation, rows, n_delta, round(time.perf_counter() - t0, 3))

    def _publish(
        self, segment: Segment | None, generation: int, cut_seq: int, cut_slot: int
    ) -> None:
        with self._db.write_lock:
            # Prepared before the commit, so nothing can fail between commit and swap.
            touched = self._delta.touched_since(cut_slot)
            tail = self._delta.tail(cut_slot)
            dead = segment.rows_for_keys(touched) if segment else np.empty(0, dtype=np.int64)
            with self._db.transaction() as conn:
                conn.executemany(
                    "INSERT OR REPLACE INTO meta VALUES (?,?)",
                    [
                        ("segment", segment.directory.name if segment else ""),
                        ("generation", str(generation)),
                    ],
                )
                if self._seq == cut_seq:
                    conn.execute("DELETE FROM delta")  # SQLite truncates, skipping the row scan
                else:
                    conn.execute("DELETE FROM delta WHERE seq <= ?", (cut_seq,))
            with self._mem_lock:
                self._segment, self._dead, self._delta = segment, dead, tail
                self._generation = generation

    def _build_segment(
        self, directory: Path, conn: sqlite3.Connection, base: Segment | None
    ) -> int:
        """Stream base rows and delta rows, merged by key, into ``directory``."""
        writer = SegmentWriter(directory, self.encoder)
        try:
            changed = np.fromiter(
                (r[0] for r in conn.execute("SELECT key FROM delta ORDER BY key")), dtype=np.int64
            )
            last = -1
            for start in range(0, base.num_rows if base else 0, _MERGE_ROWS):
                assert base is not None
                rows = np.arange(start, min(start + _MERGE_ROWS, base.num_rows))
                upper = int(base.keys[rows[-1]])
                rows = rows[~np.isin(base.keys[rows], changed)]
                old = (
                    base.keys[rows], base.vectors.take(rows),
                    base.sdrs.bits[rows], base.sdrs.valid[rows].astype(np.bool_),
                )
                new = self._encode_rows(
                    conn.execute(
                        "SELECT key, codes, scale, norm FROM delta WHERE key > ? AND key <= ?"
                        " AND codes IS NOT NULL ORDER BY key",
                        (last, upper),
                    ).fetchall()
                )
                keys = np.concatenate([old[0], new[0]])
                order = np.argsort(keys)
                writer.append(
                    keys[order],
                    QuantizedRows(
                        *(np.concatenate(p)[order] for p in zip(old[1], new[1], strict=True))
                    ),
                    np.concatenate([old[2], new[2]])[order],
                    np.concatenate([old[3], new[3]])[order],
                )
                last = upper
            cursor = conn.execute(
                "SELECT key, codes, scale, norm FROM delta WHERE key > ? AND codes IS NOT NULL"
                " ORDER BY key",
                (last,),
            )
            while batch := cursor.fetchmany(_MERGE_ROWS):
                writer.append(*self._encode_rows(batch))
            writer.finalize()
            return writer.num_rows
        finally:
            writer.close()

    def _encode_rows(
        self, rows: Sequence[tuple[int, bytes | None, float, float]]
    ) -> tuple[
        npt.NDArray[np.int64], QuantizedRows, npt.NDArray[np.uint16], npt.NDArray[np.bool_]
    ]:
        keys, data, _ = self._decode_delta(rows)
        bits, valid = self._sdr.encode(dequantize(data.codes, data.scales))
        return keys, data, bits, valid

    # -- maintenance ---------------------------------------------------------------------------

    def verify(self) -> None:
        """Check segment checksums, SQLite integrity, and that every vector has a concept.

        Reads everything, so run it on an idle store.
        """
        segment = self._snapshot().segment
        if segment is not None:
            segment.verify()
        with self._db.reader() as conn:
            result = conn.execute("PRAGMA integrity_check").fetchone()[0]
        if result != "ok":
            raise StorageCorruptionError(f"SQLite integrity check failed: {result}")
        snap = self._snapshot()
        if snap.segment is not None:
            for start in range(0, snap.segment.num_rows, 50_000):
                rows = np.arange(start, min(start + 50_000, snap.segment.num_rows))
                keep = self._row_filter(snap.segment, snap.dead, None)
                keys = snap.segment.keys[rows if keep is None else rows[keep(rows)]]
                ids = np.unique(keys >> ROLE_BITS).tolist()
                missing = len(ids) - len(self._db.cids_of(ids))
                if missing:
                    raise StorageCorruptionError(f"{missing} stored vectors have no concept card.")

    def stats(self) -> dict[str, Any]:
        snap = self._snapshot()
        return {
            "path": str(self.path),
            "concepts": len(self),
            "edges": self._db.count("edges"),
            "roles": self.roles,
            "generation": self._generation,
            "base_rows": snap.segment.num_rows if snap.segment else 0,
            "delta_rows": self._db.count("delta"),
            "disk_mb": round(self._disk_bytes() / 1e6, 2),
            "segment_mb": round(snap.segment.disk_bytes / 1e6, 2) if snap.segment else 0.0,
            "encoder": asdict(self.encoder),
            "last_compaction_error": (
                str(self.last_compaction_error) if self.last_compaction_error else None
            ),
        }

    def _disk_bytes(self) -> int:
        total = 0
        for entry in self.path.rglob("*"):
            try:
                total += entry.stat().st_size if entry.is_file() else 0
            except FileNotFoundError:  # removed by a concurrent compaction
                continue
        return total

    def snapshot_to(self, destination: str | Path) -> Path:
        """Write a consistent, independent copy of the store to a new directory."""
        dest = Path(destination)
        if dest.exists():
            raise FileExistsError(f"'{dest}' already exists.")
        tmp = dest.with_name(dest.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        (tmp / "segments").mkdir(parents=True)
        try:
            # Holding the compaction lock keeps the active segment from being replaced.
            with self._compact_lock, self._db.reader() as conn:
                target = sqlite3.connect(tmp / DB_NAME)
                try:
                    conn.backup(target)
                    row = target.execute("SELECT value FROM meta WHERE key='segment'").fetchone()
                finally:
                    target.close()
                if row and row[0]:
                    shutil.copytree(
                        self._segments_dir / row[0], tmp / "segments" / row[0]
                    )
            for entry in tmp.rglob("*"):
                fsync_file(entry)
            os.rename(tmp, dest)
            fsync_file(dest.parent)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        return dest


__all__ = [
    "DEFAULT_ROLE",
    "CompactionReport",
    "CorticalStore",
    "IncompatibleVectorSpaceError",
    "SearchHit",
]

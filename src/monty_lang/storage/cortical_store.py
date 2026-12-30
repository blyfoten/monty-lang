"""One brain directory: mapped prototypes and synapses, a flat symbol table, and a hot delta.

Write path: one transaction becomes one checksummed frame appended to the hot log, then becomes
visible in memory. Mapped base files are never modified.

Read path: base segment (memory-mapped) + hot overlay (in RAM), with superseded and deleted base
rows masked out.

Compaction (run by NREM sleep, or automatically): rolls to a fresh log, merges the frozen overlay
with the base into a new segment directory while reads and writes continue, then publishes it by
atomically replacing ``manifest.json``. The manifest is the only source of truth, so a crash at any
point leaves either the old state or the new one; leftovers are removed on the next open.

Sidecars (role permutations, event frames, object frames, action models, evidence) are published the same way:
each save writes a new immutable generation directory, and the manifest names the active one. See
:mod:`monty_lang.storage.sidecar`.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import shutil
import tempfile
import threading
import time
import weakref
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any, Literal, NamedTuple, Self

import numpy as np
import numpy.typing as npt

from monty_lang.storage.action_models import ActionModelStore
from monty_lang.storage.delta import DeltaBuffer, DeltaView
from monty_lang.storage.event_frames import (
    ClaimVerification,
    EventFrameStore,
    InstanceComparison,
    RoleQueryResult,
)
from monty_lang.storage.evidence import (
    EvidenceMention,
    EvidenceStore,
    FactEvidenceSummary,
)
from monty_lang.storage.hot_log import HotLog, Op, read_frames
from monty_lang.storage.metadata import (
    FORMAT_VERSION,
    EncoderMetadata,
    StorageCorruptionError,
    StorageError,
    StoreLockedError,
    fsync_file,
)
from monty_lang.storage.object_frames import (
    EmissionPrediction,
    HypothesisScore,
    ObjectFrameStore,
    PoseRecord,
    TransitionPrediction,
)
from monty_lang.storage.overlay import DEAD, LEVEL2, NOVEL, Node, Overlay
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
from monty_lang.storage.records import ConceptRecord, EdgeRecord
from monty_lang.storage.role_binding import RolePermutationTable
from monty_lang.storage.sdr_index import SDR65kEncoder
from monty_lang.storage.segment import (
    MAX_ROLES,
    NODE_FILES,
    ROLE_BITS,
    Cortex,
    Segment,
    SegmentWriter,
    make_key,
)
from monty_lang.storage.sidecar import (
    GenerationPin,
    Sidecar,
    SidecarGenerations,
    copy_flat_files,
)
from monty_lang.storage.synapses import Synapse, Synapses
from monty_lang.storage.typed_synapses import (
    MAX_RELATION_ID,
    ConfidenceLookup,
    TypedSynapses,
    check_relation_id,
)

logger = logging.getLogger(__name__)

SearchMode = Literal["auto", "sdr", "exact"]
# full: every commit survives power loss. normal: survives a process crash. none: scratch brains.
Durability = Literal["full", "normal", "none"]

MANIFEST = "manifest.json"
DEFAULT_ROLE = "define"
# Prototype roles of Level-2 schema columns. Level-1 searches never return them.
LEVEL2_ROLES = ("schema_components", "schema_topic")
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
_SOURCE = "\x1f"  # prefix of alias entries that hold a corpus source key
_NAME, _EXTRA, _TACTILE = "@name", "@extra", "@tactile"


_SIDECARS: dict[str, type[Sidecar]] = {
    "role_binding": RolePermutationTable,
    "event_frames": EventFrameStore,
    "object_frames": ObjectFrameStore,
    "action_models": ActionModelStore,
    "evidence": EvidenceStore,
}


class _Attached(NamedTuple):
    """A sidecar in use. ``saved`` is False while the object itself was never persisted."""

    handle: Any
    saved: bool
    sources: dict[str, str]  # generations of other sidecars it was compiled from

    @property
    def unsaved(self) -> bool:
        return not self.saved or getattr(self.handle, "has_unsaved", False)


class SearchHit(NamedTuple):
    concept_id: str
    role: str
    score: float


class _Snapshot(NamedTuple):
    segment: Segment | None
    dead: npt.NDArray[np.int64]  # sorted base rows replaced or deleted by the delta
    delta: DeltaView
    hot: Overlay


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


def _write_atomically(path: Path, text: str, *, sync: bool) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    if sync:
        fsync_file(tmp)
    os.replace(tmp, path)
    if sync:
        fsync_file(path.parent)


def _log_name(number: int) -> str:
    return f"hot_{number:08d}.log"


class CorticalStore:
    """Thread-safe brain memory for up to millions of concepts.

    One writer handle, any number of readers. A read-only handle is a consistent snapshot of the
    moment it was opened; :meth:`refresh` moves it forward.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        read_only: bool = False,
        durability: Durability = "full",
        compact_rows: int | None = DEFAULT_COMPACT_ROWS,
    ) -> None:
        self.path = Path(path)
        self.read_only = read_only
        self.compact_rows = compact_rows
        self.last_compaction_error: Exception | None = None
        self._sync = durability == "full"
        self._segments_dir = self.path / "segments"
        self._mem_lock = threading.Lock()
        self._write_lock = threading.RLock()
        self._compact_lock = threading.Lock()
        self._compactor: threading.Thread | None = None
        self._retry_compaction_at = 0.0
        self._closed = False
        self._owner: int | None = None  # thread of the open transaction
        # Counts changes per kind ("vec", "syn", "hier", ...), so that callers can cache.
        self.revisions: Counter[str] = Counter()
        self._ops: list[Op] = []
        self._blob = bytearray()
        self._log: HotLog | None = None
        self._generations = SidecarGenerations(self.path, sync=self._sync)
        self._attached: dict[str, _Attached] = {}  # sidecars opened or set so far
        self._pin: GenerationPin | None = None  # what a read-only snapshot still needs on disk
        # Tests set this to interrupt compaction or sidecar publication at a named step.
        self._fault_hook: Callable[[str], None] = lambda step: None

        self._lock_fd = None if read_only else _lock_file(self.path / "LOCK")
        try:
            self.encoder = self.read_encoder(self.path)
            self._row_bytes = (
                self.encoder.embedding_dim * CODE_DTYPES[self.encoder.quantization].itemsize + 8
            )
            self._sdr = SDR65kEncoder(
                dim=self.encoder.embedding_dim,
                sdr_bits=self.encoder.sdr_bits,
                sdr_k=self.encoder.sdr_k,
                seed=self.encoder.sdr_seed,
            )
            self.refresh()
            if not read_only:
                self._remove_orphans()
                if self._hot.staged:
                    self.compact()
        except BaseException:
            self.close()
            raise

    # -- opening and closing -------------------------------------------------------------------

    @staticmethod
    def is_store(path: str | Path) -> bool:
        return (Path(path) / MANIFEST).is_file()

    @classmethod
    def create(cls, path: str | Path, encoder: EncoderMetadata, **kwargs: Any) -> Self:
        """Create an empty brain. Refuses to touch a directory that already holds something."""
        root = Path(path)
        if root.exists() and (not root.is_dir() or any(root.iterdir())):
            raise FileExistsError(f"'{root}' already exists and is not an empty directory.")
        (root / "segments").mkdir(parents=True, exist_ok=True)
        manifest = {
            "format": "monty-cortical-brain", "version": FORMAT_VERSION, "generation": 0,
            "segment": "", "first_log": 1, "encoder": encoder.to_dict(),
        }
        _write_atomically(
            root / MANIFEST, json.dumps(manifest, indent=2),
            sync=kwargs.get("durability", "full") == "full",
        )
        return cls(root, **kwargs)

    @classmethod
    def ephemeral(cls, encoder: EncoderMetadata, **kwargs: Any) -> Self:
        """A scratch brain in a temporary directory that disappears with the object."""
        root = Path(tempfile.mkdtemp(prefix="monty_brain_"))
        return cls.create(root, encoder, durability="none", **kwargs)._temporary(root)

    def _temporary(self, root: Path) -> Self:
        weakref.finalize(self, shutil.rmtree, root, ignore_errors=True)
        return self

    def scratch_fork(self) -> CorticalStore:
        """A copy-on-write fork that disappears with the returned object."""
        try:  # hard links need the same filesystem
            root = Path(tempfile.mkdtemp(prefix=".monty_fork_", dir=self.path.absolute().parent))
        except OSError:
            root = Path(tempfile.mkdtemp(prefix="monty_fork_"))
        try:
            opened = CorticalStore(self.fork(root / "brain"), durability="none")
        except BaseException:
            shutil.rmtree(root, ignore_errors=True)
            raise
        return opened._temporary(root)

    @classmethod
    def open(
        cls, path: str | Path, *, encoder: EncoderMetadata | None = None, **kwargs: Any
    ) -> Self:
        """Open an existing brain, refusing an ``encoder`` from another vector space."""
        if not cls.is_store(path):
            raise FileNotFoundError(f"No cortical store at '{path}'.")
        if encoder is not None:
            # Checked first so that a refused open has no side effects.
            cls.read_encoder(path).require_same_space(encoder)
        return cls(path, **kwargs)

    @staticmethod
    def _read_manifest(path: Path) -> dict[str, Any]:
        try:
            manifest = json.loads((path / MANIFEST).read_text(encoding="utf-8"))
            version = manifest["version"]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise StorageCorruptionError(f"Unreadable manifest in '{path}': {exc}") from exc
        if version != FORMAT_VERSION:
            raise StorageCorruptionError(
                f"Unsupported brain format {version} in '{path}' (expected {FORMAT_VERSION})."
            )
        return dict(manifest)

    @classmethod
    def read_encoder(cls, path: str | Path) -> EncoderMetadata:
        """Read a brain's vector-space description without opening its vectors."""
        return EncoderMetadata.from_dict(cls._read_manifest(Path(path)).get("encoder", {}))

    def refresh(self) -> None:
        """Load the newest published state. Called on open; useful later on read-only handles."""
        for attempt in range(5):
            try:
                self._load()
                return
            except (StorageCorruptionError, FileNotFoundError):
                # A writer may have replaced the segment between our two reads.
                if not self.read_only or attempt == 4:
                    raise
                time.sleep(0.05)

    def _load(self) -> None:
        manifest = self._read_manifest(self.path)
        # Sidecars open lazily, so a snapshot reserves its generations now.
        pin = self._generations.pin(manifest.get("sidecars", {})) if self.read_only else None
        name = manifest["segment"]
        segment = Segment(self._segments_dir / name, self.encoder) if name else None
        first = int(manifest["first_log"])
        numbers = sorted(
            n for p in self.path.glob("hot_*.log") if (n := int(p.stem.removeprefix("hot_"))) >= first
        )
        hot = Overlay(segment.cortex if segment else Cortex.empty())
        end = 0
        for number in numbers:
            end = 0
            for ops, offset, data, end in read_frames(self.path / _log_name(number)):
                self._replay(hot, ops, data, number, offset)
        limit = 4 * (self.compact_rows or DEFAULT_COMPACT_ROWS)
        if self.read_only or len(hot.staged) <= limit:
            hot.staged.clear()  # few enough to search from RAM
        state = self._searchable(segment, hot)
        with self._write_lock:
            if not self.read_only:
                self._log_number = numbers[-1] if numbers else first
                self._log = HotLog(self.path / _log_name(self._log_number), sync=self._sync)
                if self._log.size > end:
                    self._log.truncate(end)  # a frame cut short by a crash
            for sidecar in list(self._attached):
                if self._sidecar_generation(sidecar) != manifest.get("sidecars", {}).get(sidecar):
                    del self._attached[sidecar]
            self._manifest = manifest
            self._swap(*state, hot)
            if self._pin is not None:
                self._pin.release()
            self._pin = pin

    @staticmethod
    def _replay(hot: Overlay, ops: list[Op], data: Any, number: int, offset: int) -> None:
        blob = memoryview(data)[offset:]
        for op in ops:
            hot.apply(op, blob, number, offset)
        hot.commit()

    def _searchable(
        self, segment: Segment | None, hot: Overlay
    ) -> tuple[Segment | None, npt.NDArray[np.int64], DeltaBuffer]:
        """Load the overlay's vectors into RAM and mask the base rows they replace."""
        keys = np.array(sorted(k for k in hot.vectors if k not in hot.staged), dtype=np.int64)
        live = np.array([hot.vectors[k] is not None for k in keys.tolist()], dtype=np.bool_)
        rows = self._read_rows(hot, keys)
        delta = DeltaBuffer.from_rows(keys, dequantize(rows.codes, rows.scales), rows.norms, live)
        dead = segment.rows_for_keys(keys) if segment else np.empty(0, dtype=np.int64)
        return segment, dead, delta

    def _swap(
        self, segment: Segment | None, dead: npt.NDArray[np.int64], delta: DeltaBuffer, hot: Overlay
    ) -> None:
        with self._mem_lock:
            self._segment, self._dead, self._delta, self._hot = segment, dead, delta, hot

    def _read_rows(self, hot: Overlay, keys: npt.NDArray[np.int64]) -> QuantizedRows:
        """Quantized rows from the hot logs; deleted keys come back as zeros."""
        dtype, dim = CODE_DTYPES[self.encoder.quantization], self.encoder.embedding_dim
        raw = np.zeros((keys.size, self._row_bytes), dtype=np.uint8)
        by_log: dict[int, list[tuple[int, int]]] = {}
        for i, key in enumerate(keys.tolist()):
            place = hot.vectors[key]
            if place is not None:
                by_log.setdefault(place[0], []).append((i, place[1]))
        for number, places in by_log.items():
            data = np.memmap(self.path / _log_name(number), dtype=np.uint8, mode="r")
            into, starts = np.array(places, dtype=np.int64).T
            raw[into] = data[starts[:, None] + np.arange(self._row_bytes)]
        tail = raw[:, -8:].copy().view("<f4")
        codes = raw[:, :-8].copy().view(dtype).reshape(keys.size, dim)
        return QuantizedRows(codes, tail[:, 0], tail[:, 1])

    def _remove_orphans(self) -> None:
        """Delete segments and logs that the manifest does not refer to."""
        self._segments_dir.mkdir(exist_ok=True)
        for entry in self._segments_dir.iterdir():
            if entry.is_dir() and entry.name != self._manifest["segment"] and entry.name.startswith("seg_"):
                logger.info("Removing unreferenced segment %s", entry)
                shutil.rmtree(entry, ignore_errors=True)
        for entry in self.path.glob("hot_*.log"):
            if int(entry.stem.removeprefix("hot_")) < self._manifest["first_log"]:
                entry.unlink(missing_ok=True)
        for name in _SIDECARS:
            self._generations.collect(name, self._sidecar_generation(name))

    def _release_lock(self) -> None:
        if self._lock_fd is not None:
            os.close(self._lock_fd)
            self._lock_fd = None

    def close(self) -> None:
        """Finish any background compaction and release files. Safe to call twice."""
        compactor = self._compactor
        if compactor is not None and compactor is not threading.current_thread():
            compactor.join()
        with self._compact_lock, self._write_lock:
            self._closed = True
            with self._mem_lock:
                # Searches already running keep their own references to the mapped files.
                self._segment = None
                self._dead = np.empty(0, dtype=np.int64)
                self._delta = DeltaBuffer(1)
            if self._log is not None:
                self._log.close()
            self._attached.clear()  # callers may still read handles they hold
            if self._pin is not None:
                self._pin.release()
                self._pin = None
            self._release_lock()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # -- transactions --------------------------------------------------------------------------

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """Group several writes into one atomic, durable commit. Nested calls join the outer one."""
        if self.read_only:
            raise StorageError("The cortical store was opened read-only.")
        with self._write_lock:
            if self._closed or self._log is None:
                raise StorageError("The cortical store is closed.")
            if self._owner is not None:
                yield
                return
            dead = self._dead
            self._owner = threading.get_ident()
            try:
                yield
                if self._ops:
                    offset = self._log.append(self._ops, bytes(self._blob))
                    for op in self._ops:
                        if op[0] == "vec":
                            self._hot.locate(op, self._log_number, offset)
            except BaseException:
                self._hot.rollback()
                self.revisions.update(op[0] for op in self._ops)
                self.revisions["hier"] += 1
                with self._mem_lock:
                    self._delta.rollback()
                    self._dead = dead
                raise
            finally:
                self._ops, self._blob = [], bytearray()
                self._owner = None
            self._hot.commit()
            with self._mem_lock:
                self._delta.commit()
            self._maybe_autocompact()

    def _do(self, *op: Any) -> None:
        """Apply one operation and queue it for the log. Must run inside a transaction."""
        assert self._log is not None
        entry = list(op)
        self._ops.append(entry)
        level2 = op[0] in ("syn", "unsyn") and op[1] == 1
        self.revisions["hier" if level2 else op[0]] += 1
        # Log offsets are relative to the frame's blob, whose place is known only at commit.
        self._hot.apply(entry, self._blob, self._log_number, 0)

    def _tag(self, text: str) -> int:
        found = self._hot.tag_id(text)
        if found is None:
            found = self._hot.next_tag
            self._do("tag", found, text)
        return found

    def _role_code(self, table: str, role: str) -> int:
        codes = self._hot.roles if table == "vector" else self._hot.trace_roles
        code = codes.get(role)
        if code is None:
            code = len(codes)
            if code >= MAX_ROLES:
                raise StorageError(f"A store supports at most {MAX_ROLES} roles.")
            self._do("role", table, code, role)
        return code

    # -- writing concepts ----------------------------------------------------------------------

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
        level2: bool = False,
    ) -> int:
        """Create or update one concept and return its ID. ``None`` keeps the stored value.

        ``description`` and ``facts`` are optional verbatim traces, kept only so they can be quoted.
        """
        if not concept_id:
            raise ValueError("concept_id must be non-empty.")
        dim = self.encoder.embedding_dim
        mats = {
            role: validate_matrix(np.asarray(v)[None, :], dim, name=f"vector '{role}'")
            for role, v in (vectors or {}).items()
        }
        texts = dict(facts or {})
        if description is not None:
            texts.setdefault(DEFAULT_ROLE, description)
        with self.transaction():
            concept = self._put_node(concept_id, family, concept_type, is_novel, level2=level2)
            if replace_facts:
                internal = {self._hot.trace_roles.get(r) for r in (_NAME, _EXTRA, _TACTILE)}
                for code in self._hot.traces_of(concept):
                    if code not in internal:
                        self._do("trace", make_key(concept, code), None, 0)
            if name is not None:
                texts[_NAME] = "" if name == concept_id else name
            if extra is not None:
                texts[_EXTRA] = json.dumps(dict(extra)) if extra else ""
            self._put_traces(concept, texts)
            for alias in aliases:
                self._do("alias", alias, concept)
            for role, mat in mats.items():
                key = make_key(concept, self._role_code("vector", role))
                rows = quantize(mat, self.encoder.quantization)
                self._stage(np.array([key]), rows, staged=False)
                self._apply_vector(key, dequantize(rows.codes, rows.scales)[0], float(rows.norms[0]))
        return concept

    def _put_node(
        self, label: str, family: str | None, kind: str | None, novel: bool | None, *, level2: bool = False
    ) -> int:
        concept = self._hot.id_of(label)
        if concept is None:
            concept = self._hot.next_id
            flags = NOVEL * bool(novel) | LEVEL2 * level2
            self._do(
                "new", concept, label, self._tag("custom" if family is None else family),
                self._tag(kind or ""), flags,
            )
            return concept
        old = self._hot.node(concept)
        assert old is not None
        new = Node(
            old.family if family is None else self._tag(family),
            old.kind if kind is None else self._tag(kind),
            old.flags if novel is None else (old.flags & ~NOVEL) | NOVEL * bool(novel),
        )
        if new != old:
            self._do("node", concept, *new)
        return concept

    def _put_traces(self, concept: int, texts: Mapping[str, str | bytes]) -> None:
        """Store verbatim traces; an empty one removes what was there."""
        for role, text in texts.items():
            data = text.encode() if isinstance(text, str) else text
            code = self._hot.trace_roles.get(role)
            if not data and (code is None or code not in self._hot.traces_of(concept)):
                continue
            key = make_key(concept, self._role_code("trace", role))
            start = len(self._blob)
            self._blob += data
            self._do("trace", key, start if data else None, len(data))

    def delete(self, concept_id: str) -> bool:
        """Remove a concept with its vectors, traces, aliases, and synapses."""
        with self.transaction():
            hot = self._hot
            concept = hot.id_of(concept_id)
            if concept is None:
                return False
            keys = self._segment.keys if self._segment is not None else np.empty(0, np.int64)
            gone = sorted(hot.vector_keys(keys, concept))
            if gone:
                self._do("vec", 0, gone, None, 0)
                for key in gone:
                    self._apply_vector(key, None, 0.0)
            for code in hot.traces_of(concept):
                self._do("trace", make_key(concept, code), None, 0)
            for matrix, view in enumerate((hot.synapses, hot.hierarchy)):
                for other, _ in view.neighbors(concept):
                    self._do("unsyn", matrix, concept, other)
                for other, _ in view.neighbors(concept, backward=True):
                    self._do("unsyn", matrix, other, concept)
            self._do("node", concept, 0, 0, DEAD)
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
        progress: tuple[str, Any] | None = None,
        keep_text: bool = True,
    ) -> None:
        """Durably add one bulk batch without holding its vectors in memory.

        Labels are visible after each batch; vectors become searchable at the next ``compact()``.
        ``pending_edges`` are ``(source_key, target_key, relation, polarity, doc_id)`` rows for
        :meth:`resolve_pending_edges`, ``redirects`` are ``(alias, concept_id)`` pairs, and
        ``progress`` is a metadata pair committed atomically with the batch so an interrupted
        ingest can resume. ``keep_text=False`` stores no verbatim text at all.
        """
        mat = validate_matrix(vectors, self.encoder.embedding_dim)
        if len(records) != mat.shape[0]:
            raise ValueError(f"{len(records)} records but {mat.shape[0]} vectors.")
        if len({r.concept_id for r in records}) != len(records):
            raise ValueError("Duplicate concept IDs in one batch.")
        with self.transaction():
            for r in records:
                concept = self._put_node(r.concept_id, r.family, r.concept_type, r.is_novel)
                for alias in r.aliases:
                    self._do("alias", alias, concept)
                if r.source_key and concept not in self._hot.alias_owners(_SOURCE + r.source_key):
                    self._do("alias", _SOURCE + r.source_key, concept)
                texts: dict[str, str] = {}
                if r.name and r.name not in (r.concept_id, r.concept_id.replace("_", " ")):
                    texts[_NAME] = r.name
                if keep_text:
                    texts.update({DEFAULT_ROLE: r.description, **r.facts})
                    texts[_EXTRA] = json.dumps(r.extra) if r.extra else ""
                self._put_traces(concept, texts)
            self.stage_vectors([r.concept_id for r in records], mat, role=role)
            for alias, cid in redirects:
                self.add_alias(alias, cid)
            for edge in edges:
                self.merge_edge(edge)
            rows = [list(row) for row in pending_edges]
            if rows:
                self._do("pend", rows)
            if progress is not None:
                self.set_meta(*progress)

    def stage_vectors(
        self, concept_ids: Sequence[str], vectors: npt.ArrayLike, *, role: str = DEFAULT_ROLE
    ) -> None:
        """Durably add vectors for existing concepts; searchable at the next ``compact()``."""
        mat = validate_matrix(vectors, self.encoder.embedding_dim)
        with self.transaction():
            ids = self.ids_of(concept_ids)
            code = self._role_code("vector", role)
            keys = np.array([make_key(ids[c], code) for c in concept_ids], dtype=np.int64)
            self._stage(keys, quantize(mat, self.encoder.quantization), staged=True)

    def _stage(self, keys: npt.NDArray[np.int64], rows: QuantizedRows, *, staged: bool) -> None:
        codes = np.ascontiguousarray(rows.codes, dtype=CODE_DTYPES[self.encoder.quantization])
        raw = np.concatenate(
            [
                codes.view(np.uint8).reshape(keys.size, self._row_bytes - 8),
                np.stack([rows.scales, rows.norms], axis=1).astype("<f4").view(np.uint8),
            ],
            axis=1,
        )
        start = len(self._blob)
        self._blob += raw.tobytes()
        self._do("vec", int(staged), keys.tolist(), start, self._row_bytes)

    def _apply_vector(self, key: int, unit: npt.NDArray[np.float32] | None, norm: float) -> None:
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

    def add_alias(self, alias: str, concept_id: str) -> None:
        with self.transaction():
            concept = self._hot.id_of(concept_id)
            if concept is None:
                # The target may arrive in a later batch, so remember it by name.
                self._do("pend", [["alias", alias, concept_id]])
            else:
                self._do("alias", alias, concept)

    # -- symbols -------------------------------------------------------------------------------

    def id_of(self, concept_id: str) -> int | None:
        return self._hot.id_of(concept_id)

    def label_of(self, concept: int) -> str | None:
        return self._hot.label_of(concept)

    def tag_text(self, tag: int) -> str:
        """Text of a relation or context ID found on a synapse."""
        return self._hot.tag(tag)

    def tag_id(self, text: str) -> int | None:
        """Read-only lookup of the integer tag ID for a synapse relation or context string."""
        return self._hot.tag_id(text)

    def ids_of(self, concept_ids: Iterable[str]) -> dict[str, int]:
        """Map each known concept label to its ID."""
        hot = self._hot
        return {c: i for c in concept_ids if (i := hot.id_of(c)) is not None}

    def resolve_alias(self, alias: str) -> str | None:
        """Concept for an alias, or ``None`` when it is unknown or ambiguous."""
        hot = self._hot
        owners = hot.alias_owners(alias)
        return hot.label_of(owners[0]) if len(owners) == 1 else None

    def by_source(self, source_keys: Iterable[str]) -> dict[str, str]:
        """Concept labels for corpus source keys."""
        found = {key: self.resolve_alias(_SOURCE + key) for key in source_keys}
        return {key: label for key, label in found.items() if label is not None}

    def aliases_of(self, concept_id: str) -> list[str]:
        hot = self._hot
        concept = hot.id_of(concept_id)
        if concept is None:
            return []
        entries = np.flatnonzero(np.asarray(hot.base.alias_owner) == concept)
        found = [hot.base.aliases.text(i) for i in entries.tolist()]
        found += [alias for alias, owners in list(hot.aliases.items()) if concept in owners]
        return [a for a in dict.fromkeys(found) if not a.startswith(_SOURCE)]

    def live_ids(self, *, novel_only: bool = False, level2: bool = False) -> npt.NDArray[np.int64]:
        """Concept IDs in insertion order."""
        flags = self._hot.flags()
        keep = (flags & (DEAD | LEVEL2)) == (LEVEL2 if level2 else 0)
        return np.flatnonzero(keep & (flags & NOVEL > 0) if novel_only else keep)

    def iter_labels(self, *, novel_only: bool = False, level2: bool = False) -> Iterator[str]:
        hot = self._hot
        for concept in self.live_ids(novel_only=novel_only, level2=level2).tolist():
            label = hot.label_of(concept)
            if label is not None:
                yield label

    def level2_labels(self, prefix: str) -> list[str]:
        """Level-2 labels starting with ``prefix``, found in the sorted label index."""
        hot = self._hot
        found = [i for i, label in list(hot.labels.items()) if label.startswith(prefix)]
        found += hot.base.labels.with_prefix(prefix.encode(), hot.base.nodes.family.size)
        nodes = ((i, hot.node(i)) for i in dict.fromkeys(found))
        return sorted(
            hot.label_of(i) or "" for i, n in nodes if n and n.flags & LEVEL2 and not n.flags & DEAD
        )

    def iter_concepts(self) -> Iterator[ConceptRecord]:
        for label in self.iter_labels():
            record = self.get(label)
            if record is not None:
                yield record

    def families(self) -> list[str]:
        hot = self._hot
        live = self.live_ids()
        base = live[live < hot.base.nodes.family.size]
        tags = set(np.unique(hot.base.nodes.family[base]).tolist())
        tags |= {n.family for n in list(hot.nodes.values()) if not n.flags & (DEAD | LEVEL2)}
        return sorted(hot.tag(t) for t in tags)

    def find_labels(
        self, text: str, *, family: str = "", novel_only: bool = False, limit: int = 80
    ) -> list[str]:
        """Labels that start with, then contain, the words of ``text``."""
        hot = self._hot
        slug = "_".join("".join(c if c.isalnum() else " " for c in text.lower()).split())

        def candidates() -> Iterator[int]:
            fresh = sorted((label, i) for i, label in list(hot.labels.items()))
            if not slug:
                yield from (i for _, i in fresh)
                yield from np.asarray(hot.base.labels.order).tolist()
                return
            yield from (i for label, i in fresh if label.startswith(slug))
            yield from hot.base.labels.with_prefix(slug.encode(), limit * 4)
            yield from (i for label, i in fresh if slug in label)
            yield from hot.base.labels.containing(slug.encode(), limit * 4)

        out: dict[str, None] = {}
        for concept in candidates():
            node = hot.node(concept)
            if (
                node is None or node.flags & LEVEL2 or (novel_only and not node.flags & NOVEL)
                or (family and hot.tag(node.family).lower() != family.lower())
            ):
                continue
            out[hot.label_of(concept) or ""] = None
            if len(out) >= limit:
                break
        return list(out)

    @property
    def roles(self) -> list[str]:
        return [r for r in self._hot.roles if r not in LEVEL2_ROLES]

    def __len__(self) -> int:
        return self._hot.counts["concepts"]

    def __contains__(self, concept_id: object) -> bool:
        return isinstance(concept_id, str) and self._hot.id_of(concept_id) is not None

    def count(
        self, what: Literal["concepts", "novel", "synapses", "hierarchy", "typed_synapses"]
    ) -> int:
        return self._hot.counts[what]

    def get(self, concept_id: str) -> ConceptRecord | None:
        """Everything known about one concept. Without a verbatim trace the texts are empty."""
        hot = self._hot
        concept = hot.id_of(concept_id)
        node = None if concept is None else hot.node(concept)
        if concept is None or node is None:
            return None
        names = {code: role for role, code in hot.trace_roles.items()}
        texts = {names[code]: data for code, data in hot.traces_of(concept).items()}
        texts.pop(_TACTILE, None)
        name = texts.pop(_NAME, b"").decode()
        extra = json.loads(texts.pop(_EXTRA, b"") or b"{}")
        facts = {role: data.decode() for role, data in texts.items()}
        return ConceptRecord(
            concept_id, facts.pop(DEFAULT_ROLE, ""), name or concept_id, hot.tag(node.family),
            hot.tag(node.kind), bool(node.flags & NOVEL), facts, extra=extra,
        )

    # -- synapses ------------------------------------------------------------------------------

    @property
    def synapses(self) -> Synapses:
        """The signed causal matrix ``W``, by concept ID."""
        return self._hot.synapses

    @property
    def hierarchy(self) -> Synapses:
        """The matrix that binds Level-2 schema columns to their slots and instances."""
        return self._hot.hierarchy

    # -- sidecars ------------------------------------------------------------------------------

    def _sidecar_generation(self, name: str) -> str | None:
        """Active generation in this handle's manifest; ``None`` if absent or legacy flat files."""
        found = self._manifest.get("sidecars", {}).get(name)
        return None if found is None else str(found)

    def _sidecar(self, name: str) -> Any:
        """The sidecar in use, opened on first access from this handle's own snapshot."""
        attached = self._attached.get(name)
        if attached is None:
            with self._write_lock:
                attached = self._attached.get(name)
                if attached is None:
                    if self._closed:
                        raise StorageError("The cortical store is closed.")
                    attached = self._attached[name] = self._open_sidecar(name)
        return attached.handle

    def _open_sidecar(self, name: str) -> _Attached:
        kind, active = _SIDECARS[name], self._sidecar_generation(name)
        directory = self._generations.locate(name, active, kind)
        if directory is not None:
            handle = kind.open(directory)
        elif kind is RolePermutationTable:
            handle = RolePermutationTable.in_memory(sdr_bits=self.encoder.sdr_bits)
            if not self.read_only:
                self._publish_sidecar(name, handle)
                return self._attached[name]
        else:
            handle = kind.empty()  # type: ignore[attr-defined]
        handle.read_only = self.read_only
        return _Attached(handle, True, self._manifest.get("sidecar_sources", {}).get(name, {}))

    def _require_writable(self, action: str) -> None:
        if self.read_only:
            raise PermissionError(f"Cannot {action} on a read-only CorticalStore")
        if self._closed:
            raise StorageError("The cortical store is closed.")

    def _set_sidecar(
        self, name: str, handle: Any, *, persist: bool, sources: dict[str, str] | None = None
    ) -> None:
        self._require_writable(f"set {name}")
        with self._write_lock:
            if sources is None:  # attaching the current object again does not change its origin
                current = self._attached.get(name)
                same = current is not None and current.handle is handle
                sources = current.sources if same and current is not None else {}
            if persist:
                self._publish_sidecar(name, handle, sources)
            else:
                current = self._attached.get(name)
                if current is None or current.handle is not handle:
                    self._attached[name] = _Attached(handle, False, sources)

    def _save_sidecar(self, name: str) -> Path:
        self._require_writable(f"save {name}")
        with self._write_lock:
            handle = self._sidecar(name)
            return self._publish_sidecar(name, handle, self._attached[name].sources)

    def _publish_sidecar(
        self, name: str, handle: Any, sources: dict[str, str] | None = None
    ) -> Path:
        """Make the contents of ``handle`` the active generation and return its directory.

        The current sidecar stays in use, on disk and in memory, until the new one is durable,
        verified, open, and named by the manifest. It is then released but never unmapped.
        """
        self._require_writable(f"save {name}")
        kind, sources = _SIDECARS[name], dict(sources or {})
        with self._write_lock:
            generation = self._generations.write(
                name, handle.save, kind,
                after=self._sidecar_generation(name), fault_hook=self._fault_hook,
            )
            directory = self.path / name / generation
            fresh = kind.open(directory)
            fresh.read_only = False
            manifest = _with_sidecar(self._manifest, name, generation, sources)
            _write_atomically(
                self.path / MANIFEST, json.dumps(manifest, indent=2), sync=self._sync
            )
            self._manifest = manifest
            retired = self._attached.get(name)
            self._attached[name] = _Attached(fresh, True, sources)
            if retired is not None:
                retired.handle.read_only = True  # a late write to it would be lost silently
            self._fault_hook("sidecar_published")
            self._generations.collect(name, generation)
        return directory

    def flush(self) -> None:
        """Persist sidecar state that lives only in memory, such as newly instantiated events.

        Everything else is already durable when its transaction returns.
        """
        with self._write_lock:
            for name, attached in list(self._attached.items()):
                if attached.unsaved:
                    self._publish_sidecar(name, attached.handle, attached.sources)

    # -- Stage 3: role binding & event frames --------------------------------------------------

    @property
    def role_binding(self) -> RolePermutationTable:
        """Stage 3 sparse permutation role-binding mmap tables matching this store SDR space."""
        return self._sidecar("role_binding")  # type: ignore[no-any-return]

    def set_role_binding(self, rb_table: RolePermutationTable, *, persist: bool = True) -> None:
        """Attach role permutation tables and optionally publish them as a new generation."""
        if rb_table.sdr_bits != self.encoder.sdr_bits:
            raise ValueError(
                f"Role binding has {rb_table.sdr_bits} SDR bits; the store has "
                f"{self.encoder.sdr_bits}."
            )
        self._set_sidecar("role_binding", rb_table, persist=persist)

    @property
    def event_frames(self) -> EventFrameStore:
        """Stage 3 native mmap event-frame, construction, alignment, and instance store."""
        return self._sidecar("event_frames")  # type: ignore[no-any-return]

    def set_event_frames(self, ef_store: EventFrameStore, *, persist: bool = True) -> None:
        """Replace all event frames and events, optionally publishing them as a new generation."""
        self._set_sidecar("event_frames", ef_store, persist=persist)

    def reconsolidate_event_frames(
        self, definitions: EventFrameStore, *, persist: bool = True
    ) -> None:
        """Replace the learned frames and constructions but keep every event, under the same ID."""
        self._require_writable("reconsolidate event frames")
        with self._write_lock:
            if self.event_frames.num_instances:
                definitions = definitions.with_events_of(self.event_frames)
            self.set_event_frames(definitions, persist=persist)

    def save_event_frames(self) -> Path:
        """Publish hot event-frame instances as a new generation and return its directory."""
        return self._save_sidecar("event_frames")

    def instantiate_event(
        self,
        pattern: str,
        slot_entities: Mapping[int, str] | Sequence[str],
        *,
        evidence_id: str = "",
        time_id: str = "",
        place_id: str = "",
    ) -> int:
        """Add one event. It is durable after :meth:`flush` or :meth:`save_event_frames`."""
        with self._write_lock:  # so that a concurrent save cannot retire the frames midway
            return self.event_frames.instantiate_event(
                pattern,
                slot_entities,
                evidence_id=evidence_id,
                time_id=time_id,
                place_id=place_id,
            )

    def query_event_role(
        self,
        instance_id: int,
        query_pattern: str,
        query_surface_slot: int,
        known_slot_entities: Mapping[int, str] | None = None,
    ) -> RoleQueryResult:
        return self.event_frames.query_event_role(
            instance_id, query_pattern, query_surface_slot, known_slot_entities
        )

    def verify_event_claim(
        self,
        instance_id: int,
        claim_pattern: str,
        claim_slot_entities: Mapping[int, str] | Sequence[str],
    ) -> ClaimVerification:
        return self.event_frames.verify_event_claim(
            instance_id, claim_pattern, claim_slot_entities
        )

    def compare_event_instances(
        self, instance_a: int, instance_b: int
    ) -> InstanceComparison:
        return self.event_frames.compare_event_instances(instance_a, instance_b)

    # -- Stages 4 and 5: object frames & action models -----------------------------------------

    @property
    def object_frames(self) -> ObjectFrameStore:
        """Stage 4 native mmap object-centric reference-frame store."""
        return self._sidecar("object_frames")  # type: ignore[no-any-return]

    def set_object_frames(self, of_store: ObjectFrameStore, *, persist: bool = True) -> None:
        """Attach consolidated object frames and optionally publish them as a new generation."""
        self._set_sidecar("object_frames", of_store, persist=persist)

    def save_object_frames(self) -> Path:
        """Publish object-centric reference frames and return the generation directory."""
        return self._save_sidecar("object_frames")

    @property
    def action_models(self) -> ActionModelStore:
        """Stage 5 native mmap compiled action-outcome statistics store."""
        return self._sidecar("action_models")  # type: ignore[no-any-return]

    def set_action_models(
        self,
        am_store: ActionModelStore,
        *,
        persist: bool = True,
        compiled_from: ObjectFrameStore | None = None,
    ) -> None:
        """Attach compiled action models and optionally publish them as a new generation.

        The manifest records the generation of ``compiled_from`` if it is the active one.
        """
        sources = None
        frames = self._attached.get("object_frames")
        generation = self._sidecar_generation("object_frames")
        if compiled_from is not None:
            active = frames is not None and frames.saved and frames.handle is compiled_from
            sources = {"object_frames": generation} if active and generation is not None else {}
        self._set_sidecar("action_models", am_store, persist=persist, sources=sources)

    def save_action_models(self) -> Path:
        """Publish Stage 5 action models and return the generation directory."""
        return self._save_sidecar("action_models")

    def lookup_object_pose(self, frame_id: int, pose_id: int) -> PoseRecord | None:
        return self.object_frames.lookup_pose(frame_id, pose_id)

    def move_object_pose(self, pose_id: int, action_id: int) -> tuple[TransitionPrediction, ...]:
        return self.object_frames.move(pose_id, action_id)

    def predict_object_emissions(
        self,
        pose_id: int,
        observed_pose_features: Mapping[int, int] | Sequence[tuple[int, int]] | None = None,
        *,
        use_dependencies: bool = True,
    ) -> tuple[EmissionPrediction, ...]:
        return self.object_frames.predict_emissions(
            pose_id,
            observed_pose_features,
            use_dependencies=use_dependencies,
        )

    def score_object_hypotheses(
        self,
        hypotheses: Sequence[tuple[int, int]],
        observations: int | Sequence[int] | Mapping[int, int],
        *,
        context_pose_features: Mapping[int, int] | None = None,
        use_dependencies: bool = True,
    ) -> list[HypothesisScore]:
        return self.object_frames.score_hypotheses(
            hypotheses,
            observations,
            context_pose_features=context_pose_features,
            use_dependencies=use_dependencies,
        )

    # -- typed graph and its evidence ----------------------------------------------------------

    @property
    def evidence_store(self) -> EvidenceStore:
        """Provenance and confidence of typed facts; empty in brains written without it."""
        return self._sidecar("evidence")  # type: ignore[no-any-return]

    def set_evidence_store(self, es: EvidenceStore, *, persist: bool = True) -> None:
        """Replace the evidence and optionally publish it as a new generation."""
        self._set_sidecar("evidence", es, persist=persist)

    def _fact_key(self, src: str, rel: str | int, dst: str) -> tuple[int, int, int] | None:
        a, b, rid = self.id_of(src), self.id_of(dst), self._resolve_typed_relation(rel)
        return None if a is None or b is None or rid is None else (a, rid, b)

    def evidence_of(
        self, src: str, rel: str | int, dst: str, *, limit: int | None = None
    ) -> tuple[FactEvidenceSummary, list[EvidenceMention]] | None:
        """What is known about one typed fact and where it was observed, most reliable first."""
        key = self._fact_key(src, rel, dst)
        evidence = self.evidence_store
        summary = None if key is None else evidence.fact_summary(*key)
        if key is None or summary is None:
            return None
        return summary, evidence.mentions_of(*key, limit=limit)

    def fact_confidence(self, src: str, rel: str | int, dst: str) -> float | None:
        """Calibrated confidence of one typed fact; ``None`` without evidence."""
        key = self._fact_key(src, rel, dst)
        return None if key is None else self.evidence_store.confidence_of(*key)

    def _confidences(self) -> ConfidenceLookup | None:
        """How typed queries look up confidences; ``None`` if this brain has no evidence."""
        if self._closed:
            return None
        evidence = self.evidence_store
        return evidence.confidences if evidence.num_facts else None

    def association_arrays(
        self, relation: str
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
        """Source and target IDs of all untyped synapses with one relation tag."""
        tag = self._hot.tag_id(relation)
        return self._hot.synapses.pairs(-1 if tag is None else tag)

    @property
    def typed_synapses(self) -> TypedSynapses:
        """Stage 2 relation-grouped typed synapses (forward and inverse)."""
        return self._hot.typed_synapses

    def typed_relations(self) -> dict[int, dict[str, Any]]:
        """Return {relation_id: metadata_dict} for all registered typed relations."""
        return {int(k): dict(v) for k, v in self._hot.typed_relations.items()}

    def typed_relation_id(self, label: str) -> int | None:
        return self._hot.typed_relation_ids.get(label)

    def typed_relation_label(self, rel_id: int) -> str | None:
        info = self._hot.typed_relations.get(str(rel_id))
        return None if info is None else str(info.get("label", f"rel_{rel_id}"))

    def _resolve_typed_relation(self, relation: str | int) -> int | None:
        if isinstance(relation, str):
            return self.typed_relation_id(relation)
        return check_relation_id(relation)

    def _next_typed_relation_id(self) -> int:
        """The ID after the highest registered one, else the lowest free one."""
        used = {int(k) for k in self._hot.typed_relations}
        following = max(used, default=-1) + 1
        if following > MAX_RELATION_ID:
            following = next(i for i in range(following + 1) if i not in used)
        return check_relation_id(following)

    def register_typed_relation(
        self,
        label: str,
        *,
        source: str = "infobox",
        support: int = 0,
        constructions: list[str] | None = None,
        inverse_constructions: list[str] | None = None,
        rel_id: int | None = None,
    ) -> int:
        """Register or update a typed relation and return its compact uint16 relation ID."""
        with self.transaction():
            existing = self._hot.typed_relation_ids.get(label)
            if existing is not None:
                rid = existing
            elif rel_id is not None:
                rid = check_relation_id(rel_id)
                if (owner := self._hot.typed_relations.get(str(rid))) is not None:
                    raise ValueError(
                        f"Typed relation ID {rid} already belongs to {owner.get('label')!r}."
                    )
            else:
                rid = self._next_typed_relation_id()
            info: dict[str, Any] = {
                "id": rid,
                "label": label,
                "source": source,
                "support": int(support),
                "constructions": list(constructions or []),
                "inverse_constructions": list(inverse_constructions or []),
            }
            self._do("trel", rid, info)
            return rid

    def add_typed_synapses(
        self,
        edges: Iterable[tuple[str, str | int, str, float, int]],
        *,
        chunk: int = 100_000,
        replace: bool = False,
    ) -> int:
        """Bulk-write typed synapses (source, relation, target, weight, support).

        An existing synapse keeps the larger weight and support, unless ``replace`` is set.

        Both endpoints must exist; unknown endpoints and self-loops are skipped. String relations
        not yet registered are registered automatically. An invalid numeric relation ID raises
        ``ValueError`` before anything is written.
        """
        written = 0
        ids: dict[str, int | None] = {}  # hubs occur in very many edges

        def id_of(label: str) -> int | None:
            if label not in ids:
                ids[label] = self._hot.id_of(label)
            return ids[label]

        rows = [
            (source, rel if isinstance(rel, str) else check_relation_id(rel), *rest)
            for source, rel, *rest in edges
        ]
        for start in range(0, len(rows), chunk):
            with self.transaction():
                hot = self._hot
                for source, rel, target, weight, support in rows[start : start + chunk]:
                    a, b = id_of(source), id_of(target)
                    if a is None or b is None or a == b:
                        continue
                    if isinstance(rel, int):
                        rid = rel
                    else:
                        rid_opt = hot.typed_relation_ids.get(rel)
                        if rid_opt is None:
                            rid = self._next_typed_relation_id()
                            self._do(
                                "trel",
                                rid,
                                {
                                    "id": rid,
                                    "label": rel,
                                    "source": "manual",
                                    "support": 0,
                                    "constructions": [],
                                    "inverse_constructions": [],
                                },
                            )
                        else:
                            rid = rid_opt
                    old = hot.typed_synapses.get(a, rid, b)
                    w = float(weight)
                    sup = max(1, int(support))
                    merged_w, merged_sup = w, sup
                    if old is not None and not replace:
                        if old.weight >= w and old.support >= sup:
                            continue
                        merged_w, merged_sup = max(w, old.weight), max(sup, old.support)
                    self._do("tsyn", a, rid, b, merged_w, merged_sup, old.flags if old else 0)
                    written += 1
        return written

    def step_typed(
        self,
        concept_id: str,
        relation: str | int,
        *,
        direction: Literal["out", "in"] = "out",
        top_k: int = 16,
        min_weight: float = 0.0,
        min_confidence: float = 0.0,
    ) -> list[tuple[str, float, int]]:
        """Single typed movement returning [(target_label, weight, support), ...].

        The weight of a fact with evidence is its confidence. Facts below ``min_confidence`` are
        left out; without evidence the stored synapse weight stands in for the confidence.
        """
        hot = self._hot
        node = hot.id_of(concept_id)
        rid = self._resolve_typed_relation(relation)
        if node is None or rid is None:
            return []
        move = hot.typed_synapses.move if direction == "out" else hot.typed_synapses.move_inv
        neighbors = move(
            node, rid, top_k=top_k, min_weight=min_weight,
            confidence=self._confidences(), min_confidence=min_confidence,
        )
        out: list[tuple[str, float, int]] = []
        for n in neighbors:
            lbl = hot.label_of(n.dst)
            if lbl is not None:
                out.append((lbl, n.weight, n.support))
        return out

    def typed_relations_of(
        self, concept_id: str, *, direction: Literal["out", "in"] = "out"
    ) -> list[tuple[str, int]]:
        """Return [(relation_label, edge_count), ...] for concept_id."""
        hot = self._hot
        node = hot.id_of(concept_id)
        if node is None:
            return []
        return [
            (self.typed_relation_label(rid) or f"rel_{rid}", cnt)
            for rid, cnt in hot.typed_synapses.relations_of(node, direction=direction)
        ]

    def beam_traverse_typed(
        self,
        concept_id: str,
        relations: Sequence[str | int],
        *,
        directions: Sequence[Literal["out", "in"]] | None = None,
        beam_width: int = 16,
        top_k_per_node: int = 32,
        min_confidence: float = 0.0,
    ) -> list[tuple[str, float, list[str]]]:
        """Multi-hop typed beam traversal returning [(label, score, path_labels), ...]."""
        hot = self._hot
        start = hot.id_of(concept_id)
        if start is None:
            return []
        rids: list[int] = []
        for r in relations:
            rid = self._resolve_typed_relation(r)
            if rid is None:
                return []
            rids.append(rid)
        hits = hot.typed_synapses.beam_traverse(
            start, rids, directions=directions, beam_width=beam_width, top_k_per_node=top_k_per_node,
            confidence=self._confidences(), min_confidence=min_confidence,
        )
        out: list[tuple[str, float, list[str]]] = []
        for node, score, path in hits:
            lbl = hot.label_of(node)
            if lbl is None:
                continue
            path_labels = [hot.label_of(p) or str(p) for p in path]
            out.append((lbl, score, path_labels))
        return out

    def score_typed_candidates(
        self,
        concept_id: str,
        relation: str | int,
        candidates: Iterable[str],
        *,
        direction: Literal["out", "in"] = "out",
        prior_weight: float = 0.05,
        min_confidence: float = 0.0,
    ) -> list[tuple[str, float]]:
        """Relation-conditioned scoring over explicit candidate labels."""
        hot = self._hot
        node = hot.id_of(concept_id)
        rid = self._resolve_typed_relation(relation)
        cand_list = list(candidates)
        if node is None or rid is None:
            return [(c, 0.0) for c in cand_list]
        id_to_label: dict[int, str] = {}
        missing: list[str] = []
        for c in cand_list:
            cid = hot.id_of(c)
            if cid is None:
                missing.append(c)
            else:
                id_to_label[cid] = c
        scored = hot.typed_synapses.score_candidates(
            node, rid, id_to_label.keys(), direction=direction, prior_weight=prior_weight,
            confidence=self._confidences(), min_confidence=min_confidence,
        )
        out = [(id_to_label[cid], sc) for cid, sc in scored]
        out.extend((c, 0.0) for c in missing)
        return out

    def _decode_edge(self, hot: Overlay, source: int, target: int, syn: Synapse) -> EdgeRecord:
        context = json.loads(hot.tag(syn.context)) if syn.context >= 0 else {}
        return EdgeRecord(
            hot.label_of(source) or "", hot.label_of(target) or "", hot.tag(syn.relation),
            syn.polarity, context.get("evidence", ""), context.get("doc", ""), round(syn.weight),
            list(context.get("episodes", [])), list(context.get("models", [])),
        )

    def get_edge(self, source: str, target: str) -> EdgeRecord | None:
        hot = self._hot
        a, b = hot.id_of(source), hot.id_of(target)
        syn = None if a is None or b is None else hot.synapses.get(a, b)
        return None if a is None or b is None or syn is None else self._decode_edge(hot, a, b, syn)

    def edges_from(self, source: str) -> list[EdgeRecord]:
        hot = self._hot
        a = hot.id_of(source)
        if a is None:
            return []
        return [self._decode_edge(hot, a, b, syn) for b, syn in hot.synapses.neighbors(a)]

    def edges_to(self, target: str) -> list[EdgeRecord]:
        hot = self._hot
        b = hot.id_of(target)
        if b is None:
            return []
        return [
            self._decode_edge(hot, a, b, syn) for a, syn in hot.synapses.neighbors(b, backward=True)
        ]

    def iter_edges(self) -> Iterator[EdgeRecord]:
        hot = self._hot
        for source, target, syn in hot.synapses:
            yield self._decode_edge(hot, source, target, syn)

    def strongest_edges(self, limit: int) -> list[EdgeRecord]:
        """The most reinforced synapses, in matrix order."""
        hot = self._hot
        weights = hot.base.synapses.out.weights
        fresh = [(s, t, syn) for (s, t), syn in list(hot.synapses.overlay.edges.items()) if syn]
        changed = hot.synapses.overlay.edges
        chosen = list(fresh)
        if weights.size:
            side = hot.base.synapses.out
            spare = min(weights.size, limit + len(changed))
            slots = np.sort(np.argpartition(-np.asarray(weights), spare - 1)[:spare])
            sources = np.searchsorted(side.indptr, slots, side="right") - 1
            for slot, source in zip(slots.tolist(), sources.tolist(), strict=True):
                target = int(side.indices[slot])
                if (source, target) not in changed:
                    chosen.append((source, target, side.synapse(slot)))
        chosen = sorted(chosen, key=lambda e: -e[2].weight)[:limit]
        return [self._decode_edge(hot, *e) for e in sorted(chosen, key=lambda e: e[:2])]

    def put_edge(self, edge: EdgeRecord) -> None:
        """Insert or fully replace one synapse, creating its endpoints if needed."""
        if edge.polarity not in (-1, 1):
            raise ValueError(f"polarity must be -1 or +1, got {edge.polarity}.")
        fields = {
            "evidence": edge.evidence_text, "doc": edge.doc_id,
            "episodes": edge.episodes, "models": edge.source_models,
        }
        context = {k: v for k, v in fields.items() if v}
        with self.transaction():
            source, target = (self._put_node(c, None, None, None) for c in (edge.source, edge.target))
            self._do(
                "syn", 0, source, target, edge.polarity, float(edge.support_count),
                self._tag(edge.relation),
                self._tag(json.dumps(context, sort_keys=True)) if context else -1,
            )

    def add_synapses(
        self, edges: Iterable[tuple[str, str, float, str]], *, chunk: int = 100_000
    ) -> int:
        """Write many associative synapses ``(source, target, weight, relation)`` in bulk.

        Both endpoints must already exist; unknown endpoints and self-loops are skipped, so no
        concepts are created. Polarity is ``+1``. An existing synapse of the same polarity keeps
        the larger weight; one of the opposite polarity is left untouched. Returns the number of
        synapses written or strengthened. The writes are logged, so they survive a crash, and the
        next ``compact()`` folds them into the memory-mapped CSR matrices.
        """
        written = 0
        rows = list(edges)
        for start in range(0, len(rows), chunk):
            with self.transaction():
                hot = self._hot
                relations: dict[str, int] = {}
                for source, target, weight, relation in rows[start : start + chunk]:
                    a, b = hot.id_of(source), hot.id_of(target)
                    if a is None or b is None or a == b:
                        continue
                    old = hot.synapses.get(a, b)
                    if old is not None and (old.polarity != 1 or old.weight >= weight):
                        continue
                    if relation not in relations:
                        relations[relation] = self._tag(relation)
                    context = old.context if old is not None else -1
                    self._do("syn", 0, a, b, 1, float(weight), relations[relation], context)
                    written += 1
        return written

    def delete_edge(self, source: str, target: str) -> bool:
        with self.transaction():
            a, b = self._hot.id_of(source), self._hot.id_of(target)
            if a is None or b is None or self._hot.synapses.get(a, b) is None:
                return False
            self._do("unsyn", 0, a, b)
            return True

    def bind(self, upper: str, lower: str, *, relation: str, order: int = 1, polarity: int = 1) -> None:
        """Add one synapse of the Level-2 hierarchy between existing columns."""
        with self.transaction():
            ids = self.ids_of((upper, lower))
            self._do("syn", 1, ids[upper], ids[lower], polarity, float(order), self._tag(relation), -1)

    def merge_edge(self, edge: EdgeRecord) -> bool:
        """Add a synapse, or reinforce a matching one. Returns ``False`` for a contradiction.

        A contradicting claim is quarantined instead of overwriting the stored polarity.
        Repeating a ``doc_id`` that already supports the synapse changes nothing.
        """
        with self.transaction():
            old = self.get_edge(edge.source, edge.target)
            if old is None:
                self.put_edge(edge)
            elif old.polarity != edge.polarity:
                self.put_object(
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
                self.put_edge(replace(
                    old, support_count=old.support_count + edge.support_count,
                    episodes=[*old.episodes, edge.doc_id],
                ))
            return True

    def resolve_pending_edges(self) -> tuple[int, int]:
        """Turn pending edges whose target now exists into synapses: ``(added, dropped)``."""
        added = dropped = 0
        with self.transaction():
            for row in list(self._hot.pending.values()):
                if len(row) == 3:  # an alias whose concept arrived later, or never
                    concept = self._hot.id_of(row[2])
                    if concept is not None:
                        self._do("alias", row[1], concept)
                    continue
                source_key, target_key, relation, polarity, doc_id = row
                found = self.by_source((source_key, target_key))
                source, target = found.get(source_key), found.get(target_key)
                if source and target and source != target and self.merge_edge(
                    EdgeRecord(source, target, relation, polarity, doc_id=doc_id)
                ):
                    added += 1
                else:
                    dropped += 1
            if self._hot.pending:
                self._do("unpend")
        return added, dropped

    # -- small state ---------------------------------------------------------------------------

    def get_meta(self, key: str, default: Any = None) -> Any:
        return self._hot.meta.get(key, default)

    def set_meta(self, key: str, value: Any) -> None:
        with self.transaction():
            self._do("meta", key, value)

    def get_array(self, name: str) -> npt.NDArray[np.float32] | None:
        raw = self.get_meta(f"array:{name}")
        if raw is None:
            return None
        return np.frombuffer(base64.b64decode(raw["data"]), dtype="<f4").reshape(raw["shape"])

    def set_array(self, name: str, array: npt.ArrayLike) -> None:
        """Keep one small float32 array, such as a column's role bias."""
        arr = np.ascontiguousarray(array, dtype="<f4")
        data = base64.b64encode(arr.tobytes()).decode()
        self.set_meta(f"array:{name}", {"shape": list(arr.shape), "data": data})

    def put_object(self, kind: str, key: str, payload: Mapping[str, Any]) -> None:
        with self.transaction():
            self._do("obj", kind, key, json.loads(json.dumps(payload)))

    def objects(self, kind: str) -> list[tuple[str, dict[str, Any]]]:
        return list(self._hot.objects.get(kind, {}).items())

    def set_tactile(self, concept_id: str, data: bytes) -> None:
        """Replace a concept's packed tactile corrections."""
        with self.transaction():
            self._put_traces(self.ids_of([concept_id])[concept_id], {_TACTILE: data})

    def tactile_of(self, concept_id: str) -> bytes:
        hot = self._hot
        concept, code = hot.id_of(concept_id), hot.trace_roles.get(_TACTILE)
        if concept is None or code is None:
            return b""
        return hot.traces_of(concept).get(code, b"")

    # -- searching -----------------------------------------------------------------------------

    def _snapshot(self) -> _Snapshot:
        with self._mem_lock:
            if self._closed:
                raise StorageError("The cortical store is closed.")
            return _Snapshot(self._segment, self._dead, self._delta.view(), self._hot)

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
        snap = self._snapshot()
        roles = snap.hot.roles
        if top_k <= 0 or norms[0] == 0.0 or (role is not None and role not in roles):
            return []
        wanted = [role] if role is not None else [r for r in list(roles) if r not in LEVEL2_ROLES]
        allowed = None
        if len(wanted) < len(roles):
            allowed = np.zeros(MAX_ROLES, dtype=np.bool_)
            allowed[[roles[r] for r in wanted]] = True
        # Several roles of one concept can match, so fetch enough rows to still fill top_k.
        want = top_k * max(1, len(wanted))
        keys, scores = self._search_delta(snap.delta, unit, want, allowed, metric)
        if snap.segment is not None and snap.segment.num_rows:
            rows, base_scores = self._search_base(
                snap, unit, want, allowed, metric, mode, max(candidates, want),
                min(trust_top or want, want),
            )
            scores = np.concatenate([base_scores, scores])
            keys, scores = top_k_rows(
                scores, np.concatenate([snap.segment.keys[rows], keys]), want
            )
        if metric == "dot":
            scores = scores * norms[0]

        role_names = {c: r for r, c in roles.items()}
        hits: dict[int, SearchHit] = {}
        for key, score in zip(keys.tolist(), scores.tolist(), strict=True):
            concept = key >> ROLE_BITS
            if concept not in hits:
                label = snap.hot.label_of(concept)
                if label is not None:  # None if deleted since the snapshot
                    hits[concept] = SearchHit(label, role_names.get(key & (MAX_ROLES - 1), ""), score)
                    if len(hits) == top_k:
                        break
        return list(hits.values())

    @staticmethod
    def _search_delta(
        view: DeltaView,
        unit: npt.NDArray[np.float32],
        top_k: int,
        allowed: npt.NDArray[np.bool_] | None,
        metric: SimilarityMetric,
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float32]]:
        keep = view.live
        if allowed is not None:
            keep = keep & allowed[view.keys & (MAX_ROLES - 1)]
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
        allowed: npt.NDArray[np.bool_] | None,
        metric: SimilarityMetric,
        mode: SearchMode,
        candidates: int,
        trust_top: int,
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float32]]:
        segment = snap.segment
        assert segment is not None
        row_filter = self._row_filter(segment, snap.dead, allowed)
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
        segment: Segment, dead: npt.NDArray[np.int64], allowed: npt.NDArray[np.bool_] | None
    ) -> RowFilter | None:
        if dead.size == 0 and allowed is None:
            return None

        def keep(rows: npt.NDArray[np.int64]) -> npt.NDArray[np.bool_]:
            mask = np.ones(rows.size, dtype=np.bool_)
            if dead.size:
                pos = np.minimum(np.searchsorted(dead, rows), dead.size - 1)
                mask &= dead[pos] != rows
            if allowed is not None:
                mask &= allowed[segment.keys[rows] & (MAX_ROLES - 1)]
            return mask

        return keep

    def vectors_of(
        self, concept_ids: Iterable[str]
    ) -> dict[str, dict[str, npt.NDArray[np.float32]]]:
        """Stored unit vectors per concept and role."""
        with self._mem_lock:
            if self._closed:
                raise StorageError("The cortical store is closed.")
            segment, dead, view, hot = self._segment, self._dead, self._delta.view(), self._hot
            role_names = {c: r for r, c in hot.roles.items()}
            ids = {c: i for c in concept_ids if (i := hot.id_of(c)) is not None}
            slots = [
                (cid, role, slot)
                for cid, row_id in ids.items()
                for code, role in role_names.items()
                if (slot := self._delta.slot(make_key(row_id, code))) is not None
            ]
        out: dict[str, dict[str, npt.NDArray[np.float32]]] = {cid: {} for cid in ids}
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
        """Concepts that exist only as symbols, for example after a symbolic-only merge."""
        snap = self._snapshot()
        have = [snap.delta.keys[snap.delta.live] >> ROLE_BITS]
        if snap.segment is not None:
            have.append(np.delete(snap.segment.keys, snap.dead) >> ROLE_BITS)
        missing = np.setdiff1d(self.live_ids(), np.concatenate(have)).tolist()
        return [label for i in missing if (label := snap.hot.label_of(i)) is not None]

    # -- compaction ----------------------------------------------------------------------------

    def _maybe_autocompact(self) -> None:
        if self.compact_rows is None or self._delta.count < self.compact_rows:
            return
        if time.monotonic() >= self._retry_compaction_at:
            self.compact_async()

    def compact_async(self) -> threading.Thread:
        """Compact on a background thread; failures land in ``last_compaction_error``."""
        with self._write_lock:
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
        """Merge the hot state into a new base segment. Returns ``None`` if nothing had changed.

        Only the cut and the final publish hold the write lock; the merge itself runs alongside
        reads and writes. Changes made meanwhile go to the next log and stay hot.
        """
        if self.read_only:
            raise StorageError("The cortical store was opened read-only.")
        if self._owner == threading.get_ident():
            raise StorageError("Cannot compact inside a transaction.")
        t0 = time.perf_counter()
        with self._compact_lock:
            with self._write_lock:
                if self._closed or self._log is None:
                    raise StorageError("The cortical store is closed.")
                if self._hot.changes == 0:
                    return None
                frozen, base = self._hot.frozen(), self._segment
                self._log.close()
                self._log_number += 1
                self._log = HotLog(self.path / _log_name(self._log_number), sync=self._sync)
                if self._sync:
                    fsync_file(self.path)
                cut, generation = self._log_number, self._manifest["generation"] + 1

            final = self._segments_dir / f"seg_{generation:08d}"
            tmp = final.with_suffix(".tmp")
            for leftover in (tmp, final):  # from an earlier failed attempt
                shutil.rmtree(leftover, ignore_errors=True)
            try:
                rows = self._build_segment(tmp, frozen, base)
                self._fault_hook("segment_built")
                os.rename(tmp, final)
                if self._sync:
                    fsync_file(self._segments_dir)
                self._fault_hook("segment_renamed")
                self._publish(Segment(final, self.encoder), generation, cut)
            except BaseException:
                # An unpublished ``final`` is cleaned up by the next attempt or the next open.
                shutil.rmtree(tmp, ignore_errors=True)
                raise
        self._fault_hook("published")
        if base is not None:
            shutil.rmtree(base.directory, ignore_errors=True)
        self._remove_old_logs(cut)
        return CompactionReport(
            generation, rows, len(frozen.vectors), round(time.perf_counter() - t0, 3)
        )

    def _remove_old_logs(self, first: int) -> None:
        for entry in self.path.glob("hot_*.log"):
            if int(entry.stem.removeprefix("hot_")) < first:
                entry.unlink(missing_ok=True)

    def _publish(self, segment: Segment, generation: int, first_log: int) -> None:
        with self._write_lock:
            # Everything written since the cut is in the new log; replay it over the new base.
            hot = Overlay(segment.cortex)
            for ops, offset, data, _ in read_frames(self.path / _log_name(first_log)):
                self._replay(hot, ops, data, first_log, offset)
            state = self._searchable(segment, hot)
            manifest = {
                **self._manifest,
                "generation": generation, "segment": segment.directory.name, "first_log": first_log,
            }
            _write_atomically(
                self.path / MANIFEST, json.dumps(manifest, indent=2), sync=self._sync
            )
            self._manifest = manifest
            self._swap(*state, hot)

    def _build_segment(self, directory: Path, hot: Overlay, base: Segment | None) -> int:
        """Write base and frozen overlay, merged, into ``directory``; returns the vector rows."""
        writer = SegmentWriter(directory, self.encoder)
        try:
            self._merge_vectors(writer, hot, base)
            sizes = self._merge_cortex(directory, hot)
            state = {
                "roles": hot.roles, "trace_roles": hot.trace_roles, "meta": hot.meta,
                "objects": hot.objects, "pending": hot.pending, "counts": hot.counts,
                "typed_relations": hot.typed_relations,
            }
            writer.finalize(sizes, state, sync=self._sync)
            return writer.num_rows
        finally:
            writer.close()

    @staticmethod
    def _merge_cortex(directory: Path, hot: Overlay) -> dict[str, int]:
        base, sizes = hot.base, {}
        flags = hot.flags()
        dead = np.flatnonzero(flags & DEAD)
        columns = []
        for column, field in ((base.nodes.family, 0), (base.nodes.kind, 1)):
            out = np.concatenate([column, np.zeros(hot.next_id - column.size, dtype=np.int32)])
            for concept, node in hot.nodes.items():
                out[concept] = node[field]
            columns.append(out)
        for (name, dtype), column in zip(NODE_FILES, [*columns, flags], strict=True):
            column.astype(dtype).tofile(directory / name)

        sizes["labels"], sizes["labels_live"] = base.labels.write_merged(
            directory, "labels", list(hot.new_labels()), dead
        )
        tags = [hot.tags[i].encode() for i in range(len(base.tags), hot.next_tag)]
        sizes["tags"], sizes["tags_live"] = base.tags.write_merged(
            directory, "tags", tags, np.empty(0, dtype=np.int64)
        )
        fresh = [(alias.encode(), owner) for alias, owners in hot.aliases.items() for owner in owners]
        owners = np.concatenate(
            [base.alias_owner, np.array([owner for _, owner in fresh], dtype=np.int32)]
        ).astype("<i4")
        owners.tofile(directory / "aliases_owner.i32.mmap")
        sizes["aliases"], sizes["aliases_live"] = base.aliases.write_merged(
            directory, "aliases", [alias for alias, _ in fresh], np.flatnonzero(np.isin(owners, dead))
        )
        sizes["synapses"] = hot.synapses.write_merged(directory, "synapses", hot.next_id)
        sizes["hierarchy"] = hot.hierarchy.write_merged(directory, "hierarchy", hot.next_id)
        (
            sizes["typed_synapses"],
            sizes["typed_groups_out"],
            sizes["typed_groups_in"],
        ) = hot.typed_synapses.write_merged(directory, "typed", hot.next_id)
        sizes["traces"] = base.traces.write_merged(directory, hot.traces)
        return sizes

    def _merge_vectors(self, writer: SegmentWriter, hot: Overlay, base: Segment | None) -> None:
        """Stream base rows and hot rows, merged by key."""
        changed = np.array(sorted(hot.vectors), dtype=np.int64)
        fresh = np.array(
            [k for k in changed.tolist() if hot.vectors[k] is not None], dtype=np.int64
        )
        done = 0
        for start in range(0, base.num_rows if base else 0, _MERGE_ROWS):
            assert base is not None
            rows = np.arange(start, min(start + _MERGE_ROWS, base.num_rows))
            upto = int(np.searchsorted(fresh, base.keys[rows[-1]], side="right"))
            rows = rows[~np.isin(base.keys[rows], changed)]
            old = (
                base.keys[rows], base.vectors.take(rows),
                base.sdrs.bits[rows], base.sdrs.valid[rows].astype(np.bool_),
            )
            new = self._encode_rows(hot, fresh[done:upto])
            done = upto
            keys = np.concatenate([old[0], new[0]])
            order = np.argsort(keys)
            writer.append(
                keys[order],
                QuantizedRows(*(np.concatenate(p)[order] for p in zip(old[1], new[1], strict=True))),
                np.concatenate([old[2], new[2]])[order],
                np.concatenate([old[3], new[3]])[order],
            )
        for start in range(done, fresh.size, _MERGE_ROWS):
            writer.append(*self._encode_rows(hot, fresh[start : start + _MERGE_ROWS]))

    def _encode_rows(self, hot: Overlay, keys: npt.NDArray[np.int64]) -> tuple[
        npt.NDArray[np.int64], QuantizedRows, npt.NDArray[np.uint16], npt.NDArray[np.bool_]
    ]:
        data = self._read_rows(hot, keys)
        bits, valid = self._sdr.encode(dequantize(data.codes, data.scales))
        return keys, data, bits, valid

    # -- maintenance ---------------------------------------------------------------------------

    def verify(self) -> None:
        """Check checksums and that every vector and synapse belongs to a live concept.

        Reads everything, so run it on an idle store.
        """
        snap = self._snapshot()
        flags = snap.hot.flags()
        if snap.segment is not None:
            snap.segment.verify()
            keys = np.delete(np.asarray(snap.segment.keys), snap.dead)
            if np.any(flags[keys >> ROLE_BITS] & DEAD):
                raise StorageCorruptionError("Stored vectors belong to a deleted concept.")
        for view in (snap.hot.synapses, snap.hot.hierarchy):
            for source, target, _ in view:
                if (flags[source] | flags[target]) & DEAD:
                    raise StorageCorruptionError(f"Synapse {source}->{target} has a dead endpoint.")

    def stats(self) -> dict[str, Any]:
        snap = self._snapshot()
        return {
            "path": str(self.path),
            "concepts": len(self),
            "edges": self.count("synapses"),
            "schema_synapses": self.count("hierarchy"),
            "typed_synapses": self.count("typed_synapses"),
            "typed_relations": len(snap.hot.typed_relations),
            "roles": self.roles,
            "generation": self._manifest["generation"],
            "base_rows": snap.segment.num_rows if snap.segment else 0,
            "delta_rows": len(snap.hot.vectors),
            "disk_mb": round(self._disk_bytes("*") / 1e6, 2),
            "symbol_table_mb": round(self._disk_bytes("labels*") / 1e6, 2),
            "synapses_mb": round(self._disk_bytes("synapses_*") / 1e6, 2),
            "typed_synapses_mb": round(self._disk_bytes("typed_*") / 1e6, 2),
            "traces_mb": round(self._disk_bytes("trace*") / 1e6, 2),
            "sidecars": dict(self._manifest.get("sidecars", {})),
            "sidecar_sources": dict(self._manifest.get("sidecar_sources", {})),
            "encoder": asdict(self.encoder),
            "last_compaction_error": (
                str(self.last_compaction_error) if self.last_compaction_error else None
            ),
        }

    def _disk_bytes(self, pattern: str) -> int:
        total = 0
        for entry in self.path.rglob(pattern):
            try:
                total += entry.stat().st_size if entry.is_file() else 0
            except FileNotFoundError:  # removed by a concurrent compaction
                continue
        return total

    def fork(self, destination: str | Path) -> Path:
        """Create an independent copy-on-write fork in a new directory.

        Segments and sidecar generations are immutable, so the fork hard-links them (or copies them
        across filesystems) and copies only the small manifest and hot log. Live sidecar state that
        was not saved yet, such as new events, is written into the fork.
        """
        dest = Path(destination)
        if dest.exists():
            raise FileExistsError(f"'{dest}' already exists.")
        tmp = dest.with_name(dest.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        (tmp / "segments").mkdir(parents=True)
        try:
            # The compaction lock keeps the active segment; the write lock keeps the log still.
            with self._compact_lock, self._write_lock:
                if self._owner is not None:
                    raise StorageError("Cannot fork inside a transaction.")
                name = self._manifest["segment"]
                if name:
                    shutil.copytree(
                        self._segments_dir / name, tmp / "segments" / name, copy_function=_link_or_copy
                    )
                for entry in self.path.glob("hot_*.log"):
                    if int(entry.stem.removeprefix("hot_")) >= self._manifest["first_log"]:
                        shutil.copyfile(entry, tmp / entry.name)
                # This handle's manifest, not the one on disk: a reader forks its own snapshot.
                manifest = self._fork_sidecars(SidecarGenerations(tmp, sync=self._sync))
                _write_atomically(tmp / MANIFEST, json.dumps(manifest, indent=2), sync=self._sync)
            if self._sync:
                for entry in tmp.rglob("*"):
                    fsync_file(entry)
            os.rename(tmp, dest)
            if self._sync:
                fsync_file(dest.parent)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        return dest

    def _fork_sidecars(self, target: SidecarGenerations) -> dict[str, Any]:
        """Give ``target`` every active sidecar and return the manifest that names them."""
        manifest = dict(self._manifest)
        for name, kind in _SIDECARS.items():
            attached = self._attached.get(name)
            active = self._sidecar_generation(name)
            source = self._generations.locate(name, active, kind)
            if attached is not None and attached.unsaved:
                generation = target.write(name, attached.handle.save, kind, after=active)
                manifest = _with_sidecar(manifest, name, generation, attached.sources)
            elif source is not None and active is not None:
                shutil.copytree(source, target.root / name / active, copy_function=_link_or_copy)
            elif source is not None:
                generation = target.write(name, partial(copy_flat_files, source), kind)
                manifest = _with_sidecar(manifest, name, generation, {})
        return manifest


def _with_sidecar(
    manifest: dict[str, Any], name: str, generation: str, sources: dict[str, str]
) -> dict[str, Any]:
    """``manifest`` with another active generation of one sidecar."""
    origins = {k: v for k, v in manifest.get("sidecar_sources", {}).items() if k != name}
    if sources:
        origins[name] = dict(sources)
    return {
        **manifest,
        "sidecars": {**manifest.get("sidecars", {}), name: generation},
        "sidecar_sources": origins,
    }


def _link_or_copy(source: str, target: str) -> None:
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)




__all__ = [
    "DEFAULT_ROLE",
    "LEVEL2_ROLES",
    "CompactionReport",
    "CorticalStore",
    "SearchHit",
]

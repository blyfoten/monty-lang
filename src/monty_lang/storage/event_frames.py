"""Stage 3 Component B: Native mmap Event Frames, Constructions, Alignments & Instances.

Implements Astra Section 9.4 fixed-width little-endian binary structs with 64-byte
CRC32 headers, zero-copy read-only mmap opening, O(1) construction/participant posting
lists, and a hot in-memory overlay for live event instantiation.

Binary layout (exact byte widths):
  - event_frame.bin      : 24 bytes/record (id, support, roles span, constructions span)
  - event_role.bin       :  4 bytes/record (uint32 role_id)
  - construction.bin     : 24 bytes/record (pattern, frame, alignment span, confidence, support)
  - alignment.bin        :  8 bytes/record (uint16 surface_slot, uint16 frame_slot, float32 prob)
  - event_instance.bin   : 24 bytes/record (frame, evidence_id, time_id, place_id, bindings span)
  - binding.bin          :  8 bytes/record (uint32 role, uint32 entity)
  - event_mention.bin    : 12 bytes/record (uint32 pattern, slots span): the source observation
  - mention_slot.bin     :  8 bytes/record (uint32 surface_slot, uint32 entity)
  - pattern_span.bin / pattern_postings.bin
  - entity_instance_span.bin / entity_instance_postings.bin
  - frame_instance_span.bin / frame_instance_postings.bin
  - event_frames.json    : compact symbol tables + format metadata

An instance's frame and roles are derived from what was observed, through the constructions known at
the time. The mention tables keep the observation itself, so that events can be derived again when
the constructions are relearned. Directories written without them open normally.
"""

from __future__ import annotations

import json
import struct
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

from monty_lang.storage.metadata import StorageCorruptionError, fsync_file
from monty_lang.storage.sidecar import MappedTables

EVENT_FRAMES_MAGIC = b"MNTYEF01"
EVENT_FRAMES_VERSION = 1
HEADER_BYTES = 64
_HEADER_STRUCT = struct.Struct("<8sIIQI36x")
assert _HEADER_STRUCT.size == HEADER_BYTES

SPAN_DTYPE = np.dtype([("offset", "<u4"), ("length", "<u4")])
EVENT_FRAME_DTYPE = np.dtype([
    ("id", "<u4"),
    ("support", "<u4"),
    ("roles_offset", "<u4"),
    ("roles_length", "<u4"),
    ("constructions_offset", "<u4"),
    ("constructions_length", "<u4"),
])
CONSTRUCTION_DTYPE = np.dtype([
    ("pattern", "<u4"),
    ("frame", "<u4"),
    ("alignment_offset", "<u4"),
    ("alignment_length", "<u4"),
    ("confidence", "<f4"),
    ("support", "<u4"),
])
ALIGNMENT_DTYPE = np.dtype([
    ("surface_slot", "<u2"),
    ("frame_slot", "<u2"),
    ("probability", "<f4"),
])
BINDING_DTYPE = np.dtype([
    ("role", "<u4"),
    ("entity", "<u4"),
])
EVENT_INSTANCE_DTYPE = np.dtype([
    ("frame", "<u4"),
    ("evidence_id", "<u4"),
    ("time_id", "<u4"),
    ("place_id", "<u4"),
    ("bindings_offset", "<u4"),
    ("bindings_length", "<u4"),
])
MENTION_DTYPE = np.dtype([
    ("pattern", "<u4"),  # 0 = the source construction is unknown
    ("slots_offset", "<u4"),
    ("slots_length", "<u4"),
])
MENTION_SLOT_DTYPE = np.dtype([
    ("surface_slot", "<u4"),
    ("entity", "<u4"),
])
U32_DTYPE = np.dtype("<u4")

_Pairs = tuple[tuple[int, int], ...]
_Fillers = dict[int, frozenset[int]]  # role -> every entity bound to it

assert SPAN_DTYPE.itemsize == 8
assert EVENT_FRAME_DTYPE.itemsize == 24
assert CONSTRUCTION_DTYPE.itemsize == 24
assert ALIGNMENT_DTYPE.itemsize == 8
assert BINDING_DTYPE.itemsize == 8
assert EVENT_INSTANCE_DTYPE.itemsize == 24
assert MENTION_DTYPE.itemsize == 12
assert MENTION_SLOT_DTYPE.itemsize == 8

_MANIFEST_FILE = "event_frames.json"

ComparisonRelation = Literal[
    "SAME_EVENT",
    "COMPATIBLE_UNRESOLVED",  # nothing conflicts, but nothing establishes identity either
    "DISTINCT_OCCURRENCE",
    "ROLE_REVERSAL",
    "ENTITY_MISMATCH",
    "FRAME_MISMATCH",
]

ClaimVerdict = Literal[
    "SUPPORTED",
    "UNVERIFIABLE",  # nothing conflicts, but not everything asserted could be checked
    "REVERSED_ROLES",
    "ENTITY_MISMATCH",
    "FRAME_MISMATCH",
    "UNKNOWN_CONSTRUCTION",
]


@dataclass(frozen=True, slots=True)
class AlignmentRecord:
    surface_slot: int
    frame_slot: int
    probability: float


@dataclass(frozen=True, slots=True)
class ConstructionRecord:
    index: int
    pattern_id: int
    pattern: str
    frame_id: int
    confidence: float
    support: int
    alignments: tuple[AlignmentRecord, ...]
    surface_to_frame: Mapping[int, tuple[int, float]]


@dataclass(frozen=True, slots=True)
class EventFrameRecord:
    id: int
    label: str
    support: int
    roles: tuple[int, ...]
    constructions: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class EventInstanceRecord:
    id: int
    frame_id: int
    evidence_id: int
    time_id: int
    place_id: int
    evidence: str
    time: str
    place: str
    bindings: tuple[tuple[int, int], ...]
    role_entities: Mapping[int, str]  # one filler per role; role_fillers has all of them
    role_fillers: Mapping[int, tuple[str, ...]]


@dataclass(frozen=True, slots=True)
class RoleQueryResult:
    matched: bool
    entity: str | None
    frame_id: int | None
    frame_slot: int | None
    confidence: float
    reason: str
    entities: tuple[str, ...] = ()  # every filler of the role; ``entity`` is the first


@dataclass(frozen=True, slots=True)
class ClaimVerification:
    verdict: ClaimVerdict
    supported: bool
    confidence: float
    matched_roles: int
    mismatched_roles: int
    frame_id: int | None
    unverified_slots: int = 0  # asserted, but unaligned or not recorded for this event


@dataclass(frozen=True, slots=True)
class InstanceComparison:
    instance_a: int
    instance_b: int
    relation: ComparisonRelation
    same_event: bool
    shared_roles: int
    reversed_roles: int


def _write_table(path: Path, arr: npt.NDArray[Any], dtype: np.dtype[Any]) -> None:
    data = np.ascontiguousarray(arr, dtype=dtype)
    payload = data.tobytes()
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    header = _HEADER_STRUCT.pack(
        EVENT_FRAMES_MAGIC,
        EVENT_FRAMES_VERSION,
        dtype.itemsize,
        int(data.shape[0]),
        crc,
    )
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as fh:
        fh.write(header)
        fh.write(payload)
    fsync_file(tmp)
    tmp.replace(path)


def _open_table(
    path: Path, dtype: np.dtype[Any], *, verify_crc: bool = False
) -> npt.NDArray[Any]:
    if not path.exists():
        raise StorageCorruptionError(f"Missing event-frame mmap file {path}")
    size = path.stat().st_size
    if size < HEADER_BYTES:
        raise StorageCorruptionError(f"Truncated event-frame mmap file {path}")
    with path.open("rb") as fh:
        raw_hdr = fh.read(HEADER_BYTES)
        magic, version, rec_size, count, expected_crc = _HEADER_STRUCT.unpack(raw_hdr)
        if magic != EVENT_FRAMES_MAGIC or version != EVENT_FRAMES_VERSION:
            raise StorageCorruptionError(f"Bad header magic/version in {path}")
        if rec_size != dtype.itemsize:
            raise StorageCorruptionError(
                f"Record size mismatch in {path}: got {rec_size}, expected {dtype.itemsize}"
            )
        expected_bytes = HEADER_BYTES + int(count) * dtype.itemsize
        if size != expected_bytes:
            raise StorageCorruptionError(
                f"Size mismatch in {path}: got {size}, expected {expected_bytes}"
            )
        if verify_crc:
            actual_crc = zlib.crc32(fh.read()) & 0xFFFFFFFF
            if actual_crc != expected_crc:
                raise StorageCorruptionError(f"CRC32 mismatch in {path}")
    if count == 0:
        return np.empty(0, dtype=dtype)
    return np.memmap(path, dtype=dtype, mode="r", offset=HEADER_BYTES, shape=(int(count),))


class _SymbolIndex:
    """Compact bidirectional string <-> uint32 symbol table (0 reserved for empty/unknown)."""

    def __init__(self, symbols: Sequence[str] | None = None) -> None:
        self.list: list[str] = [""] if not symbols else list(symbols)
        if not self.list or self.list[0] != "":
            self.list.insert(0, "")
        self.map: dict[str, int] = {s: i for i, s in enumerate(self.list) if s}

    def get_id(self, s: str) -> int:
        if not s:
            return 0
        return self.map.get(s, 0)

    def intern(self, s: str) -> int:
        if not s:
            return 0
        existing = self.map.get(s)
        if existing is not None:
            return existing
        idx = len(self.list)
        self.list.append(s)
        self.map[s] = idx
        return idx

    def label(self, idx: int) -> str:
        if 0 <= idx < len(self.list):
            return self.list[idx]
        return ""

    def __len__(self) -> int:
        return len(self.list)


class EventFrameStore(MappedTables):
    """Native mmap event-frame store with hot in-memory overlay for live instantiation."""

    _tables = (
        "_frames", "_event_roles", "_constructions", "_alignments", "_instances", "_bindings",
        "_pattern_span", "_pattern_postings", "_entity_span", "_entity_postings",
        "_frame_span", "_frame_postings", "_mentions", "_mention_slots",
    )

    def __init__(
        self,
        *,
        frames: npt.NDArray[Any],
        event_roles: npt.NDArray[Any],
        constructions: npt.NDArray[Any],
        alignments: npt.NDArray[Any],
        instances: npt.NDArray[Any],
        bindings: npt.NDArray[Any],
        pattern_span: npt.NDArray[Any],
        pattern_postings: npt.NDArray[Any],
        entity_span: npt.NDArray[Any],
        entity_postings: npt.NDArray[Any],
        frame_span: npt.NDArray[Any],
        frame_postings: npt.NDArray[Any],
        patterns: _SymbolIndex,
        roles: _SymbolIndex,
        entities: _SymbolIndex,
        evidence: _SymbolIndex,
        times: _SymbolIndex,
        places: _SymbolIndex,
        frame_labels: list[str],
        mentions: npt.NDArray[Any] | None = None,
        mention_slots: npt.NDArray[Any] | None = None,
        directory: Path | None = None,
        read_only: bool = False,
    ) -> None:
        if mentions is None or mention_slots is None:
            mentions = np.zeros(instances.shape[0], dtype=MENTION_DTYPE)
            mention_slots = np.empty(0, dtype=MENTION_SLOT_DTYPE)
        if mentions.shape[0] != instances.shape[0]:
            raise StorageCorruptionError("Event mentions and event instances differ in number.")
        self._mentions = mentions
        self._mention_slots = mention_slots
        self._frames = frames
        self._event_roles = event_roles
        self._constructions = constructions
        self._alignments = alignments
        self._instances = instances
        self._bindings = bindings
        self._pattern_span = pattern_span
        self._pattern_postings = pattern_postings
        self._entity_span = entity_span
        self._entity_postings = entity_postings
        self._frame_span = frame_span
        self._frame_postings = frame_postings
        self._patterns = patterns
        self._roles = roles
        self._entities = entities
        self._evidence = evidence
        self._times = times
        self._places = places
        self._frame_labels = list(frame_labels)
        self.directory = directory
        self.read_only = read_only

        # Hot overlay for newly instantiated events before save()
        # Tuple: (frame_id, evidence_id, time_id, place_id, tuple[(role, entity_id), ...])
        self._hot_instances: list[tuple[int, int, int, int, _Pairs]] = []
        # Parallel to _hot_instances: (pattern_id, ((surface_slot, entity_id), ...))
        self._hot_mentions: list[tuple[int, _Pairs]] = []
        self._hot_entity_idx: dict[int, list[int]] = {}
        self._hot_frame_idx: dict[int, list[int]] = {}

        # Fast O(1) lookup caches built lazily/eagerly for microsecond inference
        self._pattern_cache: dict[str, ConstructionRecord] = {}
        self._build_construction_cache()

    def _build_construction_cache(self) -> None:
        self._pattern_cache.clear()
        n_constr = int(self._constructions.shape[0])
        for idx in range(n_constr):
            row = self._constructions[idx]
            pid = int(row["pattern"])
            pat_str = self._patterns.label(pid)
            if not pat_str:
                continue
            a_off = int(row["alignment_offset"])
            a_len = int(row["alignment_length"])
            al_slice = self._alignments[a_off : a_off + a_len]
            al_recs: list[AlignmentRecord] = []
            best_map: dict[int, tuple[int, float]] = {}
            for a in al_slice:
                ss = int(a["surface_slot"])
                fs = int(a["frame_slot"])
                pr = float(a["probability"])
                al_recs.append(AlignmentRecord(ss, fs, pr))
                prev = best_map.get(ss)
                if prev is None or pr > prev[1]:
                    best_map[ss] = (fs, pr)
            rec = ConstructionRecord(
                index=idx,
                pattern_id=pid,
                pattern=pat_str,
                frame_id=int(row["frame"]),
                confidence=float(row["confidence"]),
                support=int(row["support"]),
                alignments=tuple(al_recs),
                surface_to_frame=best_map,
            )
            prev_rec = self._pattern_cache.get(pat_str)
            if prev_rec is None or (rec.confidence, rec.support) > (
                prev_rec.confidence,
                prev_rec.support,
            ):
                self._pattern_cache[pat_str] = rec

    @classmethod
    def empty(cls) -> EventFrameStore:
        return cls(
            frames=np.empty(0, dtype=EVENT_FRAME_DTYPE),
            event_roles=np.empty(0, dtype=U32_DTYPE),
            constructions=np.empty(0, dtype=CONSTRUCTION_DTYPE),
            alignments=np.empty(0, dtype=ALIGNMENT_DTYPE),
            instances=np.empty(0, dtype=EVENT_INSTANCE_DTYPE),
            bindings=np.empty(0, dtype=BINDING_DTYPE),
            pattern_span=np.empty(0, dtype=SPAN_DTYPE),
            pattern_postings=np.empty(0, dtype=U32_DTYPE),
            entity_span=np.empty(0, dtype=SPAN_DTYPE),
            entity_postings=np.empty(0, dtype=U32_DTYPE),
            frame_span=np.empty(0, dtype=SPAN_DTYPE),
            frame_postings=np.empty(0, dtype=U32_DTYPE),
            patterns=_SymbolIndex(),
            roles=_SymbolIndex(),
            entities=_SymbolIndex(),
            evidence=_SymbolIndex(),
            times=_SymbolIndex(),
            places=_SymbolIndex(),
            frame_labels=[],
            directory=None,
            read_only=False,
        )

    @classmethod
    def exists(cls, directory: str | Path) -> bool:
        root = Path(directory)
        return (root / _MANIFEST_FILE).exists() and (root / "event_frame.bin").exists()

    @classmethod
    def open(
        cls,
        directory: str | Path,
        *,
        read_only: bool = True,
        verify_crc: bool = False,
    ) -> EventFrameStore:
        root = Path(directory)
        manifest_path = root / _MANIFEST_FILE
        try:
            meta = json.loads(manifest_path.read_text(encoding="utf-8"))
            if int(meta["format_version"]) != EVENT_FRAMES_VERSION:
                raise StorageCorruptionError(
                    f"Unsupported event-frames version {meta['format_version']}"
                )
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise StorageCorruptionError(
                f"Unreadable event-frames manifest in {root}: {exc}"
            ) from exc
        mentions = mention_slots = None
        if (root / "event_mention.bin").exists():
            mentions = _open_table(root / "event_mention.bin", MENTION_DTYPE, verify_crc=verify_crc)
            mention_slots = _open_table(
                root / "mention_slot.bin", MENTION_SLOT_DTYPE, verify_crc=verify_crc
            )
        return cls(
            mentions=mentions,
            mention_slots=mention_slots,
            frames=_open_table(root / "event_frame.bin", EVENT_FRAME_DTYPE, verify_crc=verify_crc),
            event_roles=_open_table(root / "event_role.bin", U32_DTYPE, verify_crc=verify_crc),
            constructions=_open_table(
                root / "construction.bin", CONSTRUCTION_DTYPE, verify_crc=verify_crc
            ),
            alignments=_open_table(
                root / "alignment.bin", ALIGNMENT_DTYPE, verify_crc=verify_crc
            ),
            instances=_open_table(
                root / "event_instance.bin", EVENT_INSTANCE_DTYPE, verify_crc=verify_crc
            ),
            bindings=_open_table(root / "binding.bin", BINDING_DTYPE, verify_crc=verify_crc),
            pattern_span=_open_table(
                root / "pattern_span.bin", SPAN_DTYPE, verify_crc=verify_crc
            ),
            pattern_postings=_open_table(
                root / "pattern_postings.bin", U32_DTYPE, verify_crc=verify_crc
            ),
            entity_span=_open_table(
                root / "entity_instance_span.bin", SPAN_DTYPE, verify_crc=verify_crc
            ),
            entity_postings=_open_table(
                root / "entity_instance_postings.bin", U32_DTYPE, verify_crc=verify_crc
            ),
            frame_span=_open_table(
                root / "frame_instance_span.bin", SPAN_DTYPE, verify_crc=verify_crc
            ),
            frame_postings=_open_table(
                root / "frame_instance_postings.bin", U32_DTYPE, verify_crc=verify_crc
            ),
            patterns=_SymbolIndex(meta.get("patterns")),
            roles=_SymbolIndex(meta.get("roles")),
            entities=_SymbolIndex(meta.get("entities")),
            evidence=_SymbolIndex(meta.get("evidence")),
            times=_SymbolIndex(meta.get("times")),
            places=_SymbolIndex(meta.get("places")),
            frame_labels=list(meta.get("frame_labels", [])),
            directory=root,
            read_only=read_only,
        )

    @property
    def num_frames(self) -> int:
        return int(self._frames.shape[0])

    @property
    def num_constructions(self) -> int:
        return int(self._constructions.shape[0])

    @property
    def num_instances(self) -> int:
        return int(self._instances.shape[0]) + len(self._hot_instances)

    @property
    def has_unsaved(self) -> bool:
        """True while live events exist only in memory."""
        return bool(self._hot_instances)

    def frame_record(self, frame_id: int) -> EventFrameRecord | None:
        if not 0 <= frame_id < int(self._frames.shape[0]):
            return None
        row = self._frames[frame_id]
        r_off, r_len = int(row["roles_offset"]), int(row["roles_length"])
        c_off, c_len = int(row["constructions_offset"]), int(row["constructions_length"])
        label = self._frame_labels[frame_id] if frame_id < len(self._frame_labels) else f"frame_{frame_id}"
        return EventFrameRecord(
            id=int(row["id"]),
            label=label,
            support=int(row["support"]),
            roles=tuple(int(x) for x in self._event_roles[r_off : r_off + r_len]),
            constructions=tuple(range(c_off, c_off + c_len)),
        )

    def lookup_construction(self, pattern: str) -> ConstructionRecord | None:
        """O(1) construction lookup by normalized surface pattern."""
        return self._pattern_cache.get(pattern)

    def lookup_construction_id(self, pattern_id: int) -> int | None:
        """Direct mmap posting-list lookup by uint32 pattern_id."""
        if not 0 <= pattern_id < int(self._pattern_span.shape[0]):
            return None
        sp = self._pattern_span[pattern_id]
        if int(sp["length"]) == 0:
            return None
        return int(self._pattern_postings[int(sp["offset"])])

    def instantiate_event(
        self,
        pattern: str,
        slot_entities: Mapping[int, str] | Sequence[str],
        *,
        evidence_id: str = "",
        time_id: str = "",
        place_id: str = "",
    ) -> int:
        """Instantiate an EventInstance from a surface mention using learned slot alignments."""
        if self.read_only:
            raise PermissionError("Cannot instantiate event on a read-only EventFrameStore")
        constr = self._pattern_cache.get(pattern)
        if constr is None:
            raise KeyError(f"Unknown surface construction: {pattern!r}")
        ev_int = self._evidence.intern(evidence_id)
        tm_int = self._times.intern(time_id)
        pl_int = self._places.intern(place_id)
        items = (
            slot_entities.items() if isinstance(slot_entities, Mapping) else enumerate(slot_entities)
        )
        slots = tuple((int(slot), self._entities.intern(ent)) for slot, ent in items if ent)
        return self._append_instance(
            constr.frame_id, ev_int, tm_int, pl_int, _align(constr, slots), (constr.pattern_id, slots)
        )

    def _append_instance(
        self, frame: int, evidence: int, time: int, place: int, bindings: _Pairs,
        mention: tuple[int, _Pairs],
    ) -> int:
        inst_id = self.num_instances
        self._hot_instances.append((frame, evidence, time, place, bindings))
        self._hot_mentions.append(mention)
        self._hot_frame_idx.setdefault(frame, []).append(inst_id)
        for _, eid in bindings:
            self._hot_entity_idx.setdefault(eid, []).append(inst_id)
        return inst_id

    def _raw_mention(self, instance_id: int) -> tuple[int, _Pairs]:
        base_n = int(self._mentions.shape[0])
        if instance_id >= base_n:
            return self._hot_mentions[instance_id - base_n]
        row = self._mentions[instance_id]
        first = int(row["slots_offset"])
        slots = self._mention_slots[first : first + int(row["slots_length"])]
        return int(row["pattern"]), tuple((int(s["surface_slot"]), int(s["entity"])) for s in slots)

    def _raw_instance(self, instance_id: int) -> tuple[int, int, int, int, _Pairs]:
        base_n = int(self._instances.shape[0])
        if 0 <= instance_id < base_n:
            row = self._instances[instance_id]
            b_off = int(row["bindings_offset"])
            b_len = int(row["bindings_length"])
            bs = self._bindings[b_off : b_off + b_len]
            bt = tuple((int(b["role"]), int(b["entity"])) for b in bs)
            return (
                int(row["frame"]),
                int(row["evidence_id"]),
                int(row["time_id"]),
                int(row["place_id"]),
                bt,
            )
        hot_idx = instance_id - base_n
        if 0 <= hot_idx < len(self._hot_instances):
            return self._hot_instances[hot_idx]
        raise IndexError(f"EventInstance id {instance_id} out of range")

    def get_instance(self, instance_id: int) -> EventInstanceRecord:
        frame_id, ev_id, tm_id, pl_id, bt = self._raw_instance(instance_id)
        fillers: dict[int, tuple[str, ...]] = {}
        for role, eid in bt:
            fillers[role] = (*fillers.get(role, ()), self._entities.label(eid))
        return EventInstanceRecord(
            id=instance_id,
            frame_id=frame_id,
            evidence_id=ev_id,
            time_id=tm_id,
            place_id=pl_id,
            evidence=self._evidence.label(ev_id),
            time=self._times.label(tm_id),
            place=self._places.label(pl_id),
            bindings=bt,
            role_entities={role: names[0] for role, names in fillers.items()},
            role_fillers=fillers,
        )

    def instances_by_entity(self, entity: str) -> list[int]:
        eid = self._entities.get_id(entity)
        if eid == 0:
            return []
        out: list[int] = []
        if eid < int(self._entity_span.shape[0]):
            sp = self._entity_span[eid]
            off, length = int(sp["offset"]), int(sp["length"])
            if length > 0:
                out.extend(int(x) for x in self._entity_postings[off : off + length])
        hot = self._hot_entity_idx.get(eid)
        if hot:
            out.extend(hot)
        return out

    def instances_by_frame(self, frame_id: int) -> list[int]:
        out: list[int] = []
        if 0 <= frame_id < int(self._frame_span.shape[0]):
            sp = self._frame_span[frame_id]
            off, length = int(sp["offset"]), int(sp["length"])
            if length > 0:
                out.extend(int(x) for x in self._frame_postings[off : off + length])
        hot = self._hot_frame_idx.get(frame_id)
        if hot:
            out.extend(hot)
        return out

    def query_event_role(
        self,
        instance_id: int,
        query_pattern: str,
        query_surface_slot: int,
        known_slot_entities: Mapping[int, str] | None = None,
    ) -> RoleQueryResult:
        """Answer a role query from any viewpoint construction aligned to the instance frame."""
        constr = self._pattern_cache.get(query_pattern)
        if constr is None:
            return RoleQueryResult(False, None, None, None, 0.0, "unknown_construction")
        frame_id, _, _, _, bt = self._raw_instance(instance_id)
        if constr.frame_id != frame_id:
            return RoleQueryResult(False, None, constr.frame_id, None, 0.0, "frame_mismatch")
        fillers = _fillers(bt)
        known: set[tuple[int, int]] = set()
        if known_slot_entities:
            for s_slot, expected_ent in known_slot_entities.items():
                mapped = constr.surface_to_frame.get(int(s_slot))
                if mapped is None:
                    return RoleQueryResult(
                        False, None, frame_id, None, 0.0, "unaligned_known_slot"
                    )
                f_slot = mapped[0]
                expected_eid = self._entities.get_id(expected_ent)
                if expected_eid not in fillers.get(f_slot, ()):
                    return RoleQueryResult(
                        False, None, frame_id, f_slot, 0.0, "known_role_mismatch"
                    )
                known.add((f_slot, expected_eid))
        target = constr.surface_to_frame.get(int(query_surface_slot))
        if target is None:
            return RoleQueryResult(False, None, frame_id, None, 0.0, "unaligned_query_slot")
        target_f_slot, prob = target
        # When several slots share a role, a participant the question names is not its answer.
        names = tuple(
            self._entities.label(eid)
            for role, eid in bt
            if role == target_f_slot and (role, eid) not in known
        )
        if not names:
            return RoleQueryResult(False, None, frame_id, target_f_slot, 0.0, "unbound_role")
        return RoleQueryResult(
            matched=True,
            entity=names[0],
            frame_id=frame_id,
            frame_slot=target_f_slot,
            confidence=float(prob * constr.confidence),
            reason="ok",
            entities=names,
        )

    def verify_event_claim(
        self,
        instance_id: int,
        claim_pattern: str,
        claim_slot_entities: Mapping[int, str] | Sequence[str],
    ) -> ClaimVerification:
        """Verify a viewpoint claim against an authoritative EventInstance, detecting reversals.

        A claim is SUPPORTED only if every participant it asserts was checked and found. A slot
        without an alignment, or whose role the event leaves open, is neither support nor
        contradiction and makes an otherwise consistent claim UNVERIFIABLE.
        """
        constr = self._pattern_cache.get(claim_pattern)
        if constr is None:
            return ClaimVerification("UNKNOWN_CONSTRUCTION", False, 0.0, 0, 0, None)
        frame_id, _, _, _, bt = self._raw_instance(instance_id)
        if constr.frame_id != frame_id:
            return ClaimVerification("FRAME_MISMATCH", False, 0.0, 0, 0, constr.frame_id)
        items = (
            claim_slot_entities.items()
            if isinstance(claim_slot_entities, Mapping)
            else enumerate(claim_slot_entities)
        )
        stored = _fillers(bt)
        claimed: _Fillers = {}
        matched = mismatched = unverified = 0
        prob_sum = 0.0
        for s_slot, ent in items:
            if not ent:
                continue
            mapped = constr.surface_to_frame.get(int(s_slot))
            if mapped is None or mapped[0] not in stored:
                unverified += 1
                continue
            f_slot, prob = mapped
            claim_eid = self._entities.get_id(ent)
            claimed[f_slot] = claimed.get(f_slot, frozenset()) | {claim_eid}
            if claim_eid in stored[f_slot]:
                matched += 1
                prob_sum += prob
            else:
                mismatched += 1
        verdict: ClaimVerdict
        confidence = 0.0
        if mismatched:
            verdict = "REVERSED_ROLES" if _swapped_roles(stored, claimed) else "ENTITY_MISMATCH"
        elif unverified or not matched:
            verdict = "UNVERIFIABLE"
        else:
            verdict = "SUPPORTED"
            confidence = float(prob_sum / matched * constr.confidence)
        return ClaimVerification(
            verdict, verdict == "SUPPORTED", confidence, matched, mismatched, frame_id, unverified
        )

    def compare_event_instances(
        self, instance_a: int, instance_b: int
    ) -> InstanceComparison:
        """Decide whether two EventInstances describe one occurrence.

        Compatibility is not identity. SAME_EVENT requires that both name exactly the same
        participants and that either the time or the source document is shared, or that no source
        differs and every role of the frame is bound. Everything else that does not conflict is
        COMPATIBLE_UNRESOLVED.
        """
        return self.compare_candidates(instance_a, (instance_b,))[0]

    def compare_candidates(
        self, query_instance_id: int, candidate_ids: Sequence[int]
    ) -> list[InstanceComparison]:
        """Compare a query EventInstance against a batch of candidate instance IDs."""
        frame, evidence, time, place, bindings = self._raw_instance(query_instance_id)
        query = _fillers(bindings)
        out: list[InstanceComparison] = []
        for cid in candidate_ids:
            other_frame, other_evidence, other_time, other_place, bindings = self._raw_instance(cid)
            shared = reversed_cnt = 0
            relation: ComparisonRelation
            if other_frame != frame:
                relation = "FRAME_MISMATCH"
            else:
                other = _fillers(bindings)
                common = query.keys() & other.keys()
                shared = sum(1 for role in common if query[role] & other[role])
                if shared < len(common):
                    reversed_cnt = len(_swapped_roles(query, other))
                    relation = "ROLE_REVERSAL" if reversed_cnt else "ENTITY_MISMATCH"
                elif (time and other_time and time != other_time) or (
                    place and other_place and place != other_place
                ):
                    relation = "DISTINCT_OCCURRENCE"
                elif query and query == other and (
                    (time and time == other_time)
                    or (evidence and evidence == other_evidence)
                    or (not (evidence and other_evidence) and self._binds_every_role(frame, query))
                ):
                    relation = "SAME_EVENT"
                else:
                    relation = "COMPATIBLE_UNRESOLVED"
            out.append(InstanceComparison(
                query_instance_id, cid, relation, relation == "SAME_EVENT", shared, reversed_cnt
            ))
        return out

    def _binds_every_role(self, frame_id: int, fillers: _Fillers) -> bool:
        record = self.frame_record(frame_id)
        return record is not None and fillers.keys() >= set(record.roles)

    def ablate_alignments(self, *, seed: int = 42) -> EventFrameStore:
        """Return a copy with shuffled frame_slot alignments for Stage 3 ablation."""
        rng = np.random.default_rng(seed)
        al_copy = np.array(self._alignments, dtype=ALIGNMENT_DTYPE, copy=True)
        for idx in range(int(self._constructions.shape[0])):
            row = self._constructions[idx]
            off = int(row["alignment_offset"])
            length = int(row["alignment_length"])
            if length <= 1:
                continue
            slots = al_copy["frame_slot"][off : off + length].copy()
            # Ensure a genuine derangement when possible so ablation breaks learned mapping
            if np.unique(slots).size > 1:
                orig = slots.copy()
                for _ in range(16):
                    rng.shuffle(slots)
                    if not np.array_equal(slots, orig):
                        break
                if np.array_equal(slots, orig):
                    slots = np.roll(orig, 1)
                al_copy["frame_slot"][off : off + length] = slots
        return EventFrameStore(
            frames=np.array(self._frames, dtype=EVENT_FRAME_DTYPE, copy=True),
            event_roles=np.array(self._event_roles, dtype=U32_DTYPE, copy=True),
            constructions=np.array(self._constructions, dtype=CONSTRUCTION_DTYPE, copy=True),
            alignments=al_copy,
            instances=np.array(self._instances, dtype=EVENT_INSTANCE_DTYPE, copy=True),
            mentions=np.array(self._mentions, dtype=MENTION_DTYPE, copy=True),
            mention_slots=np.array(self._mention_slots, dtype=MENTION_SLOT_DTYPE, copy=True),
            bindings=np.array(self._bindings, dtype=BINDING_DTYPE, copy=True),
            pattern_span=np.array(self._pattern_span, dtype=SPAN_DTYPE, copy=True),
            pattern_postings=np.array(self._pattern_postings, dtype=U32_DTYPE, copy=True),
            entity_span=np.array(self._entity_span, dtype=SPAN_DTYPE, copy=True),
            entity_postings=np.array(self._entity_postings, dtype=U32_DTYPE, copy=True),
            frame_span=np.array(self._frame_span, dtype=SPAN_DTYPE, copy=True),
            frame_postings=np.array(self._frame_postings, dtype=U32_DTYPE, copy=True),
            patterns=_SymbolIndex(self._patterns.list),
            roles=_SymbolIndex(self._roles.list),
            entities=_SymbolIndex(self._entities.list),
            evidence=_SymbolIndex(self._evidence.list),
            times=_SymbolIndex(self._times.list),
            places=_SymbolIndex(self._places.list),
            frame_labels=list(self._frame_labels),
            directory=None,
            read_only=False,
        )

    def with_events_of(self, previous: EventFrameStore) -> EventFrameStore:
        """These definitions together with every event of ``previous``, under the same event IDs.

        Frame and role numbers belong to one consolidation, so each event is derived again:

        1. from its recorded source mention, if that construction is still known;
        2. otherwise through the constructions that could have produced it, if those are still
           known and all agree on the new frame and roles;
        3. otherwise its old frame is carried over next to the new ones, with those of its
           constructions that were not relearned.

        No participant that was bound before may be lost by 1 or 2.
        """
        if self.num_instances:
            raise ValueError("Events can only be carried into definitions that have none yet.")
        plans = [self._rederive(previous, i) for i in range(previous.num_instances)]
        orphaned = {
            previous._raw_instance(i)[0] for i, plan in enumerate(plans) if plan is None
        }
        out, moved = self._with_frames_of(previous, sorted(orphaned))
        for i, plan in enumerate(plans):
            frame, evidence, time, place, bindings = previous._raw_instance(i)
            pattern, slots = previous._raw_mention(i)
            frame, bindings = plan if plan is not None else (moved[frame], bindings)
            out._append_instance(
                frame,
                out._evidence.intern(previous._evidence.label(evidence)),
                out._times.intern(previous._times.label(time)),
                out._places.intern(previous._places.label(place)),
                out._intern_entities(previous, bindings),
                (
                    out._patterns.intern(previous._patterns.label(pattern)),
                    out._intern_entities(previous, slots),
                ),
            )
        return out

    def _intern_entities(self, previous: EventFrameStore, pairs: _Pairs) -> _Pairs:
        return tuple((key, self._entities.intern(previous._entities.label(e))) for key, e in pairs)

    def _rederive(self, previous: EventFrameStore, instance_id: int) -> tuple[int, _Pairs] | None:
        """``(frame, bindings)`` of an old event under these definitions, if they are certain.

        Entity IDs in the result are still those of ``previous``.
        """
        old_frame, _, _, _, bindings = previous._raw_instance(instance_id)
        pattern, slots = previous._raw_mention(instance_id)
        source = self._pattern_cache.get(previous._patterns.label(pattern))
        if source is not None:
            aligned = _align(source, slots)
            if {e for _, e in bindings} <= {e for _, e in aligned} and (
                _distinct_roles(aligned) >= _distinct_roles(bindings)
            ):
                return source.frame_id, aligned
        found: set[tuple[int, _Pairs]] = set()
        for old in previous._pattern_cache.values():
            new = self._pattern_cache.get(old.pattern)
            if old.frame_id != old_frame or new is None:
                continue
            moves = {
                role: new.surface_to_frame[slot][0]
                for slot, (role, _) in old.surface_to_frame.items()
                if slot in new.surface_to_frame
            }
            if not all(role in moves for role, _ in bindings):
                continue
            moved = tuple(sorted((moves[role], entity) for role, entity in bindings))
            if _distinct_roles(moved) == _distinct_roles(bindings):
                found.add((new.frame_id, moved))
        return found.pop() if len(found) == 1 else None

    def _with_frames_of(
        self, previous: EventFrameStore, frame_ids: Sequence[int]
    ) -> tuple[EventFrameStore, dict[int, int]]:
        """A copy of these definitions plus some old frames, and the new IDs of those."""
        patterns, roles = _SymbolIndex(self._patterns.list), _SymbolIndex(self._roles.list)
        labels = list(self._frame_labels)
        frames, frame_roles = self._frames.tolist(), self._event_roles.tolist()
        constructions, alignments = self._constructions.tolist(), self._alignments.tolist()
        moved: dict[int, int] = {}
        for old_id in frame_ids:
            record = previous.frame_record(old_id)
            if record is None:
                raise StorageCorruptionError(f"An event refers to unknown frame {old_id}.")
            moved[old_id] = len(frames)
            roles_at, constructions_at = len(frame_roles), len(constructions)
            frame_roles.extend(record.roles)
            for role in record.roles:
                roles.intern(f"role_{role}")
            for index in record.constructions:
                row = previous._constructions[index]
                pattern = previous._patterns.label(int(row["pattern"]))
                if pattern in self._pattern_cache:
                    continue
                first, count = int(row["alignment_offset"]), int(row["alignment_length"])
                constructions.append((
                    patterns.intern(pattern), moved[old_id], len(alignments), count,
                    float(row["confidence"]), int(row["support"]),
                ))
                alignments.extend(previous._alignments[first : first + count].tolist())
            frames.append((
                moved[old_id], record.support, roles_at, len(record.roles),
                constructions_at, len(constructions) - constructions_at,
            ))
            labels.append(record.label)
        buckets: list[list[int]] = [[] for _ in range(len(patterns))]
        for index, construction in enumerate(constructions):
            buckets[construction[0]].append(index)
        pattern_span, pattern_postings = _pack_postings(buckets)
        empty = EventFrameStore.empty()
        return EventFrameStore(
            frames=np.array(frames, dtype=EVENT_FRAME_DTYPE),
            event_roles=np.array(frame_roles, dtype=U32_DTYPE),
            constructions=np.array(constructions, dtype=CONSTRUCTION_DTYPE),
            alignments=np.array(alignments, dtype=ALIGNMENT_DTYPE),
            instances=empty._instances,
            bindings=empty._bindings,
            pattern_span=pattern_span,
            pattern_postings=pattern_postings,
            entity_span=empty._entity_span,
            entity_postings=empty._entity_postings,
            frame_span=empty._frame_span,
            frame_postings=empty._frame_postings,
            patterns=patterns,
            roles=roles,
            entities=_SymbolIndex(self._entities.list),
            evidence=_SymbolIndex(self._evidence.list),
            times=_SymbolIndex(self._times.list),
            places=_SymbolIndex(self._places.list),
            frame_labels=labels,
        ), moved

    def save(self, directory: str | Path) -> Path:
        """Write all base tables + hot overlay instances to mmap files."""
        self._require_open()
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)

        # Merge base instances and hot overlay instances
        base_n = int(self._instances.shape[0])
        total_inst = base_n + len(self._hot_instances)
        inst_arr = np.empty(total_inst, dtype=EVENT_INSTANCE_DTYPE)
        if base_n > 0:
            inst_arr[:base_n] = self._instances
        bind_chunks: list[npt.NDArray[Any]] = []
        if int(self._bindings.shape[0]) > 0:
            bind_chunks.append(np.asarray(self._bindings, dtype=BINDING_DTYPE))
        b_cursor = int(self._bindings.shape[0])
        for i, (fid, ev, tm, pl, bt) in enumerate(self._hot_instances):
            inst_arr[base_n + i] = (fid, ev, tm, pl, b_cursor, len(bt))
            if bt:
                chunk = np.array(list(bt), dtype=BINDING_DTYPE)
                bind_chunks.append(chunk)
                b_cursor += len(bt)
        bind_arr = (
            np.concatenate(bind_chunks) if bind_chunks else np.empty(0, dtype=BINDING_DTYPE)
        )

        mentions = np.empty(total_inst, dtype=MENTION_DTYPE)
        mentions[:base_n] = self._mentions
        slot_rows = [pair for _, slots in self._hot_mentions for pair in slots]
        cursor = int(self._mention_slots.shape[0])
        for i, (pattern, slots) in enumerate(self._hot_mentions):
            mentions[base_n + i] = (pattern, cursor, len(slots))
            cursor += len(slots)
        mention_slots = np.concatenate(
            [self._mention_slots, np.array(slot_rows, dtype=MENTION_SLOT_DTYPE)]
        )

        # Rebuild pattern, entity, and frame posting lists
        pat_buckets: list[list[int]] = [[] for _ in range(len(self._patterns))]
        for cidx in range(int(self._constructions.shape[0])):
            pid = int(self._constructions[cidx]["pattern"])
            if pid < len(pat_buckets):
                pat_buckets[pid].append(cidx)
        pat_span, pat_post = _pack_postings(pat_buckets)

        ent_buckets: list[list[int]] = [[] for _ in range(len(self._entities))]
        frm_buckets: list[list[int]] = [[] for _ in range(int(self._frames.shape[0]))]
        for iid in range(total_inst):
            row = inst_arr[iid]
            fid = int(row["frame"])
            if fid < len(frm_buckets):
                frm_buckets[fid].append(iid)
            off, length = int(row["bindings_offset"]), int(row["bindings_length"])
            for b in bind_arr[off : off + length]:
                eid = int(b["entity"])
                if eid < len(ent_buckets):
                    ent_buckets[eid].append(iid)
        ent_span, ent_post = _pack_postings(ent_buckets)
        frm_span, frm_post = _pack_postings(frm_buckets)

        _write_table(root / "event_frame.bin", self._frames, EVENT_FRAME_DTYPE)
        _write_table(root / "event_role.bin", self._event_roles, U32_DTYPE)
        _write_table(root / "construction.bin", self._constructions, CONSTRUCTION_DTYPE)
        _write_table(root / "alignment.bin", self._alignments, ALIGNMENT_DTYPE)
        _write_table(root / "event_instance.bin", inst_arr, EVENT_INSTANCE_DTYPE)
        _write_table(root / "binding.bin", bind_arr, BINDING_DTYPE)
        _write_table(root / "event_mention.bin", mentions, MENTION_DTYPE)
        _write_table(root / "mention_slot.bin", mention_slots, MENTION_SLOT_DTYPE)
        _write_table(root / "pattern_span.bin", pat_span, SPAN_DTYPE)
        _write_table(root / "pattern_postings.bin", pat_post, U32_DTYPE)
        _write_table(root / "entity_instance_span.bin", ent_span, SPAN_DTYPE)
        _write_table(root / "entity_instance_postings.bin", ent_post, U32_DTYPE)
        _write_table(root / "frame_instance_span.bin", frm_span, SPAN_DTYPE)
        _write_table(root / "frame_instance_postings.bin", frm_post, U32_DTYPE)

        manifest = {
            "format_version": EVENT_FRAMES_VERSION,
            "num_frames": int(self._frames.shape[0]),
            "num_constructions": int(self._constructions.shape[0]),
            "num_instances": int(total_inst),
            "patterns": self._patterns.list,
            "roles": self._roles.list,
            "entities": self._entities.list,
            "evidence": self._evidence.list,
            "times": self._times.list,
            "places": self._places.list,
            "frame_labels": self._frame_labels,
        }
        mpath = root / _MANIFEST_FILE
        mtmp = mpath.with_suffix(".json.tmp")
        mtmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        fsync_file(mtmp)
        mtmp.replace(mpath)
        return root


def _align(construction: ConstructionRecord, slots: _Pairs) -> _Pairs:
    """Turn ``(surface slot, entity)`` pairs into sorted ``(frame role, entity)`` bindings."""
    mapping = construction.surface_to_frame
    return tuple(sorted((mapping[slot][0], entity) for slot, entity in slots if slot in mapping))


def _fillers(bindings: _Pairs) -> _Fillers:
    out: _Fillers = {}
    for role, entity in bindings:
        out[role] = out.get(role, frozenset()) | {entity}
    return out


def _swapped_roles(a: _Fillers, b: _Fillers) -> set[int]:
    """Roles in a reciprocal exchange: what ``a`` has in one role ``b`` has in the other, both ways."""
    # (from, to): an entity that ``a`` puts in role ``from`` and ``b`` moves to role ``to``.
    moved = {
        (source, target)
        for target in a.keys() & b.keys()
        for entity in b[target] - a[target]
        for source in a.keys() & b.keys()
        if entity in a[source] - b[source]
    }
    return {source for source, target in moved if (target, source) in moved}


def _distinct_roles(bindings: _Pairs) -> int:
    return len({role for role, _ in bindings})


def _pack_postings(
    buckets: Sequence[Sequence[int]],
) -> tuple[npt.NDArray[Any], npt.NDArray[Any]]:
    spans = np.empty(len(buckets), dtype=SPAN_DTYPE)
    total = sum(len(b) for b in buckets)
    postings = np.empty(total, dtype=U32_DTYPE)
    cursor = 0
    for i, b in enumerate(buckets):
        length = len(b)
        spans[i] = (cursor, length)
        if length:
            postings[cursor : cursor + length] = b
            cursor += length
    return spans, postings

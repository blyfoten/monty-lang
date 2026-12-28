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
  - pattern_span.bin / pattern_postings.bin
  - entity_instance_span.bin / entity_instance_postings.bin
  - frame_instance_span.bin / frame_instance_postings.bin
  - event_frames.json    : compact symbol tables + format metadata
"""

from __future__ import annotations

import json
import struct
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Self

import numpy as np
import numpy.typing as npt

from monty_lang.storage.metadata import StorageCorruptionError, fsync_file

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
U32_DTYPE = np.dtype("<u4")

assert SPAN_DTYPE.itemsize == 8
assert EVENT_FRAME_DTYPE.itemsize == 24
assert CONSTRUCTION_DTYPE.itemsize == 24
assert ALIGNMENT_DTYPE.itemsize == 8
assert BINDING_DTYPE.itemsize == 8
assert EVENT_INSTANCE_DTYPE.itemsize == 24

_MANIFEST_FILE = "event_frames.json"

ComparisonRelation = Literal[
    "SAME_EVENT",
    "DISTINCT_OCCURRENCE",
    "ROLE_REVERSAL",
    "ENTITY_MISMATCH",
    "FRAME_MISMATCH",
]

ClaimVerdict = Literal[
    "SUPPORTED",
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
    role_entities: Mapping[int, str]


@dataclass(frozen=True, slots=True)
class RoleQueryResult:
    matched: bool
    entity: str | None
    frame_id: int | None
    frame_slot: int | None
    confidence: float
    reason: str


@dataclass(frozen=True, slots=True)
class ClaimVerification:
    verdict: ClaimVerdict
    supported: bool
    confidence: float
    matched_roles: int
    mismatched_roles: int
    frame_id: int | None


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


class EventFrameStore:
    """Native mmap event-frame store with hot in-memory overlay for live instantiation."""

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
        directory: Path | None = None,
        read_only: bool = False,
    ) -> None:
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
        self._hot_instances: list[tuple[int, int, int, int, tuple[tuple[int, int], ...]]] = []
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
        return cls(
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

    def close(self) -> None:
        for arr in (
            self._frames,
            self._event_roles,
            self._constructions,
            self._alignments,
            self._instances,
            self._bindings,
            self._pattern_span,
            self._pattern_postings,
            self._entity_span,
            self._entity_postings,
            self._frame_span,
            self._frame_postings,
        ):
            mm = getattr(arr, "_mmap", None)
            if mm is not None:
                mm.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    @property
    def num_frames(self) -> int:
        return int(self._frames.shape[0])

    @property
    def num_constructions(self) -> int:
        return int(self._constructions.shape[0])

    @property
    def num_instances(self) -> int:
        return int(self._instances.shape[0]) + len(self._hot_instances)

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
        s2f = constr.surface_to_frame
        pairs: list[tuple[int, int]] = []
        if isinstance(slot_entities, Mapping):
            for s_slot, ent in slot_entities.items():
                mapped = s2f.get(int(s_slot))
                if mapped is not None and ent:
                    pairs.append((mapped[0], self._entities.intern(ent)))
        else:
            for s_slot, ent in enumerate(slot_entities):
                mapped = s2f.get(s_slot)
                if mapped is not None and ent:
                    pairs.append((mapped[0], self._entities.intern(ent)))
        pairs.sort()
        binding_tuple = tuple(pairs)
        inst_id = int(self._instances.shape[0]) + len(self._hot_instances)
        self._hot_instances.append((constr.frame_id, ev_int, tm_int, pl_int, binding_tuple))
        self._hot_frame_idx.setdefault(constr.frame_id, []).append(inst_id)
        for _, eid in binding_tuple:
            self._hot_entity_idx.setdefault(eid, []).append(inst_id)
        return inst_id

    def _raw_instance(self, instance_id: int) -> tuple[int, int, int, int, tuple[tuple[int, int], ...]]:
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
        role_ents = {role: self._entities.label(eid) for role, eid in bt}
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
            role_entities=role_ents,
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
        role_to_eid = dict(bt)
        if known_slot_entities:
            for s_slot, expected_ent in known_slot_entities.items():
                mapped = constr.surface_to_frame.get(int(s_slot))
                if mapped is None:
                    return RoleQueryResult(
                        False, None, frame_id, None, 0.0, "unaligned_known_slot"
                    )
                f_slot = mapped[0]
                actual_eid = role_to_eid.get(f_slot)
                expected_eid = self._entities.get_id(expected_ent)
                if actual_eid is None or expected_eid == 0 or actual_eid != expected_eid:
                    return RoleQueryResult(
                        False, None, frame_id, f_slot, 0.0, "known_role_mismatch"
                    )
        target = constr.surface_to_frame.get(int(query_surface_slot))
        if target is None:
            return RoleQueryResult(False, None, frame_id, None, 0.0, "unaligned_query_slot")
        target_f_slot, prob = target
        eid = role_to_eid.get(target_f_slot)
        if eid is None or eid == 0:
            return RoleQueryResult(False, None, frame_id, target_f_slot, 0.0, "unbound_role")
        return RoleQueryResult(
            matched=True,
            entity=self._entities.label(eid),
            frame_id=frame_id,
            frame_slot=target_f_slot,
            confidence=float(prob * constr.confidence),
            reason="ok",
        )

    def verify_event_claim(
        self,
        instance_id: int,
        claim_pattern: str,
        claim_slot_entities: Mapping[int, str] | Sequence[str],
    ) -> ClaimVerification:
        """Verify a viewpoint claim against an authoritative EventInstance, detecting reversals."""
        constr = self._pattern_cache.get(claim_pattern)
        if constr is None:
            return ClaimVerification("UNKNOWN_CONSTRUCTION", False, 0.0, 0, 0, None)
        frame_id, _, _, _, bt = self._raw_instance(instance_id)
        if constr.frame_id != frame_id:
            return ClaimVerification("FRAME_MISMATCH", False, 0.0, 0, 0, constr.frame_id)
        role_to_eid = dict(bt)
        present_eids = set(role_to_eid.values())
        items = (
            claim_slot_entities.items()
            if isinstance(claim_slot_entities, Mapping)
            else enumerate(claim_slot_entities)
        )
        matched = 0
        mismatched = 0
        swapped = 0
        prob_sum = 0.0
        for s_slot, ent in items:
            if not ent:
                continue
            mapped = constr.surface_to_frame.get(int(s_slot))
            if mapped is None:
                continue
            f_slot, prob = mapped
            actual_eid = role_to_eid.get(f_slot)
            claim_eid = self._entities.get_id(ent)
            if actual_eid is not None and claim_eid != 0 and actual_eid == claim_eid:
                matched += 1
                prob_sum += prob
            else:
                mismatched += 1
                if claim_eid != 0 and claim_eid in present_eids:
                    swapped += 1
        if mismatched == 0 and matched > 0:
            conf = (prob_sum / matched) * constr.confidence
            return ClaimVerification("SUPPORTED", True, float(conf), matched, 0, frame_id)
        if swapped > 0:
            return ClaimVerification("REVERSED_ROLES", False, 0.0, matched, mismatched, frame_id)
        return ClaimVerification("ENTITY_MISMATCH", False, 0.0, matched, mismatched, frame_id)

    def compare_event_instances(
        self, instance_a: int, instance_b: int
    ) -> InstanceComparison:
        """Compare two EventInstances while enforcing time/place/evidence identity separation."""
        fa, eva, tma, pla, bta = self._raw_instance(instance_a)
        fb, evb, tmb, plb, btb = self._raw_instance(instance_b)
        if fa != fb:
            return InstanceComparison(instance_a, instance_b, "FRAME_MISMATCH", False, 0, 0)
        map_a = dict(bta)
        map_b = dict(btb)
        ents_a = set(map_a.values())
        shared = 0
        mismatched = 0
        reversed_cnt = 0
        for role, eid_b in map_b.items():
            eid_a = map_a.get(role)
            if eid_a is None:
                continue
            if eid_a == eid_b:
                shared += 1
            else:
                mismatched += 1
                if eid_b in ents_a:
                    reversed_cnt += 1
        if mismatched > 0:
            rel: ComparisonRelation = "ROLE_REVERSAL" if reversed_cnt > 0 else "ENTITY_MISMATCH"
            return InstanceComparison(instance_a, instance_b, rel, False, shared, reversed_cnt)
        if shared == 0:
            return InstanceComparison(instance_a, instance_b, "ENTITY_MISMATCH", False, 0, 0)
        # Identity separation: distinct time or place means distinct repeated occurrence!
        if tma != 0 and tmb != 0 and tma != tmb:
            return InstanceComparison(
                instance_a, instance_b, "DISTINCT_OCCURRENCE", False, shared, 0
            )
        if pla != 0 and plb != 0 and pla != plb:
            return InstanceComparison(
                instance_a, instance_b, "DISTINCT_OCCURRENCE", False, shared, 0
            )
        # If neither time nor place is shared (both 0), different evidence_id stays distinct
        if tma == 0 and tmb == 0 and pla == 0 and plb == 0 and eva != 0 and evb != 0 and eva != evb:
            return InstanceComparison(
                instance_a, instance_b, "DISTINCT_OCCURRENCE", False, shared, 0
            )
        return InstanceComparison(instance_a, instance_b, "SAME_EVENT", True, shared, 0)

    def compare_candidates(
        self, query_instance_id: int, candidate_ids: Sequence[int]
    ) -> list[InstanceComparison]:
        """Compare a query EventInstance against a batch of candidate instance IDs."""
        fa, eva, tma, pla, bta = self._raw_instance(query_instance_id)
        map_a = dict(bta)
        ents_a = set(map_a.values())
        base_n = int(self._instances.shape[0])
        inst_frames = self._instances["frame"] if base_n else None
        inst_ev = self._instances["evidence_id"] if base_n else None
        inst_tm = self._instances["time_id"] if base_n else None
        inst_pl = self._instances["place_id"] if base_n else None
        inst_boff = self._instances["bindings_offset"] if base_n else None
        inst_blen = self._instances["bindings_length"] if base_n else None
        b_roles = self._bindings["role"] if base_n else None
        b_ents = self._bindings["entity"] if base_n else None
        hot = self._hot_instances
        out: list[InstanceComparison] = []
        for cid in candidate_ids:
            if 0 <= cid < base_n:
                assert inst_frames is not None and inst_ev is not None and inst_tm is not None
                assert inst_pl is not None and inst_boff is not None and inst_blen is not None
                assert b_roles is not None and b_ents is not None
                if int(inst_frames[cid]) != fa:
                    out.append(InstanceComparison(query_instance_id, cid, "FRAME_MISMATCH", False, 0, 0))
                    continue
                evb = int(inst_ev[cid])
                tmb = int(inst_tm[cid])
                plb = int(inst_pl[cid])
                off = int(inst_boff[cid])
                end = off + int(inst_blen[cid])
                shared = 0
                mismatched = 0
                rev = 0
                for bi in range(off, end):
                    eid_a = map_a.get(int(b_roles[bi]))
                    if eid_a is None:
                        continue
                    eid_b = int(b_ents[bi])
                    if eid_a == eid_b:
                        shared += 1
                    else:
                        mismatched += 1
                        if eid_b in ents_a:
                            rev += 1
            else:
                fb, evb, tmb, plb, btb = hot[cid - base_n]
                if fb != fa:
                    out.append(InstanceComparison(query_instance_id, cid, "FRAME_MISMATCH", False, 0, 0))
                    continue
                shared = 0
                mismatched = 0
                rev = 0
                for role, eid_b in btb:
                    eid_a = map_a.get(role)
                    if eid_a is None:
                        continue
                    if eid_a == eid_b:
                        shared += 1
                    else:
                        mismatched += 1
                        if eid_b in ents_a:
                            rev += 1
            if mismatched > 0:
                rel: ComparisonRelation = "ROLE_REVERSAL" if rev > 0 else "ENTITY_MISMATCH"
                out.append(InstanceComparison(query_instance_id, cid, rel, False, shared, rev))
            elif shared == 0:
                out.append(InstanceComparison(query_instance_id, cid, "ENTITY_MISMATCH", False, 0, 0))
            elif (tma != 0 and tmb != 0 and tma != tmb) or (pla != 0 and plb != 0 and pla != plb) or (
                tma == 0 and tmb == 0 and pla == 0 and plb == 0 and eva != 0 and evb != 0 and eva != evb
            ):
                out.append(
                    InstanceComparison(query_instance_id, cid, "DISTINCT_OCCURRENCE", False, shared, 0)
                )
            else:
                out.append(InstanceComparison(query_instance_id, cid, "SAME_EVENT", True, shared, 0))
        return out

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

    def save(self, directory: str | Path) -> Path:
        """Atomically persist all base tables + hot overlay instances to mmap files."""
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

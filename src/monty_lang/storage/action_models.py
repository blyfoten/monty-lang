"""Stage 5 Component A: Native mmap Action Model Store & Double-Buffered Hypothesis Beam.

Implements Astra Section 9.6 fixed-width little-endian binary structs with 64-byte
CRC32 headers, zero-copy read-only mmap opening, compiled per-(frame, action)
outcome statistics, and fixed-capacity double-buffered NumPy working memory for
active hypothesis testing.

Binary layout (exact byte widths):
  - action_model.bin   : 24 bytes/record (action, flags, cost, reliability, outcomes Span)
  - action_outcome.bin : 16 bytes/record (id, count, probability, flags) [Outcome]
  - action_models.json : symbol tables, frame->action lookup spans & metadata

Working memory (mutable, outside immutable mmap snapshot):
  - HYPOTHESIS_DTYPE   : 16 bytes/record (frame, pose, log_weight, history_id)
"""

from __future__ import annotations

import json
import math
import struct
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

import numpy as np
import numpy.typing as npt

from monty_lang.storage.metadata import StorageCorruptionError, fsync_file
from monty_lang.storage.object_frames import ObjectFrameStore

ACTION_MODELS_MAGIC = b"MNTYAM01"
ACTION_MODELS_VERSION = 1
HEADER_BYTES = 64
_HEADER_STRUCT = struct.Struct("<8sIIQI36x")
assert _HEADER_STRUCT.size == HEADER_BYTES

# Exact Astra Section 9.6 struct dtypes
SPAN_DTYPE = np.dtype([("first", "<u4"), ("count", "<u4")])
ACTION_MODEL_DTYPE = np.dtype([
    ("action", "<u4"),
    ("flags", "<u4"),
    ("cost", "<f4"),
    ("reliability", "<f4"),
    ("outcomes_first", "<u4"),
    ("outcomes_count", "<u4"),
])
OUTCOME_DTYPE = np.dtype([
    ("id", "<u4"),
    ("count", "<u4"),
    ("probability", "<f4"),
    ("flags", "<u4"),
])
HYPOTHESIS_DTYPE = np.dtype([
    ("frame", "<u4"),
    ("pose", "<u4"),
    ("log_weight", "<f4"),
    ("history_id", "<u4"),
])

assert SPAN_DTYPE.itemsize == 8
assert ACTION_MODEL_DTYPE.itemsize == 24
assert OUTCOME_DTYPE.itemsize == 16
assert HYPOTHESIS_DTYPE.itemsize == 16

ACTION_FLAG_SENSORY = 1 << 0
ACTION_FLAG_INTERNAL = 1 << 1
ACTION_FLAG_INTERACTIVE = 1 << 2
ACTION_FLAG_FRAME_SCOPED = 1 << 3

OUTCOME_FLAG_OTHER = 1 << 0
OUTCOME_FLAG_ABSENT = 1 << 1

_FILES = (
    "action_model.bin",
    "action_outcome.bin",
    "action_models.json",
)


@dataclass(frozen=True, slots=True)
class ActionOutcomeRecord:
    outcome_id: int
    outcome_name: str
    count: int
    probability: float
    flags: int = 0


@dataclass(frozen=True, slots=True)
class ActionModelRecord:
    model_id: int
    frame_id: int
    frame_name: str
    action_id: int
    action_name: str
    flags: int
    cost: float
    reliability: float
    outcomes: tuple[ActionOutcomeRecord, ...]


def _write_table(path: Path, arr: npt.NDArray[Any], *, record_kind: int) -> int:
    payload = np.ascontiguousarray(arr).tobytes()
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    header = _HEADER_STRUCT.pack(
        ACTION_MODELS_MAGIC,
        ACTION_MODELS_VERSION,
        record_kind,
        len(arr),
        crc,
    )
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        f.write(header)
        f.write(payload)
        f.flush()
    fsync_file(tmp)
    tmp.replace(path)
    return len(header) + len(payload)


def _mmap_table(
    path: Path,
    dtype: np.dtype[Any],
    *,
    expected_kind: int,
    read_only: bool,
    verify_crc: bool,
) -> npt.NDArray[Any]:
    if not path.exists():
        raise StorageCorruptionError(f"Missing action-model table: {path}")
    raw_size = path.stat().st_size
    if raw_size < HEADER_BYTES:
        raise StorageCorruptionError(f"Truncated action-model table: {path}")
    with open(path, "rb") as f:
        header = f.read(HEADER_BYTES)
        magic, version, kind, count, expected_crc = _HEADER_STRUCT.unpack(header)
        if magic != ACTION_MODELS_MAGIC:
            raise StorageCorruptionError(f"Bad action-model magic in {path}: {magic!r}")
        if version != ACTION_MODELS_VERSION:
            raise StorageCorruptionError(f"Unsupported action-model version {version} in {path}")
        if kind != expected_kind:
            raise StorageCorruptionError(f"Unexpected record kind {kind} != {expected_kind} in {path}")
        expected_bytes = HEADER_BYTES + count * dtype.itemsize
        if raw_size != expected_bytes:
            raise StorageCorruptionError(
                f"Size mismatch in {path}: got {raw_size}, expected {expected_bytes}"
            )
        if verify_crc:
            crc = 0
            while chunk := f.read(1 << 20):
                crc = zlib.crc32(chunk, crc)
            if (crc & 0xFFFFFFFF) != expected_crc:
                raise StorageCorruptionError(f"CRC32 mismatch in {path}")
    if count == 0:
        return np.zeros(0, dtype=dtype)
    mode = "r" if read_only else "r+"
    return np.memmap(path, dtype=dtype, mode=mode, offset=HEADER_BYTES, shape=(count,))


class HypothesisBeam:
    """Fixed-capacity double-buffered working memory for active hypothesis testing.

    Lives strictly outside the immutable mmap snapshot. Each hypothesis is a 16-byte
    HYPOTHESIS_DTYPE record (frame, pose, log_weight, history_id).
    """

    def __init__(self, capacity: int = 64) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = int(capacity)
        self._bufs: tuple[npt.NDArray[Any], npt.NDArray[Any]] = (
            np.zeros(self.capacity, dtype=HYPOTHESIS_DTYPE),
            np.zeros(self.capacity, dtype=HYPOTHESIS_DTYPE),
        )
        self._active_idx = 0
        self._count = 0

    @property
    def active(self) -> npt.NDArray[Any]:
        return self._bufs[self._active_idx][: self._count]

    @property
    def scratch(self) -> npt.NDArray[Any]:
        return self._bufs[1 - self._active_idx]

    @property
    def count(self) -> int:
        return self._count

    def clear(self) -> None:
        self._count = 0

    def load(
        self,
        frames: npt.ArrayLike,
        poses: npt.ArrayLike,
        log_weights: npt.ArrayLike,
        history_ids: npt.ArrayLike | None = None,
    ) -> None:
        f_arr = np.asarray(frames, dtype=np.uint32)
        p_arr = np.asarray(poses, dtype=np.uint32)
        lw_arr = np.asarray(log_weights, dtype=np.float32)
        n = min(len(f_arr), self.capacity)
        dst = self.scratch
        dst["frame"][:n] = f_arr[:n]
        dst["pose"][:n] = p_arr[:n]
        dst["log_weight"][:n] = lw_arr[:n]
        if history_ids is None:
            dst["history_id"][:n] = np.arange(n, dtype=np.uint32)
        else:
            dst["history_id"][:n] = np.asarray(history_ids, dtype=np.uint32)[:n]
        self._active_idx = 1 - self._active_idx
        self._count = n

    def commit_scratch(self, count: int) -> None:
        if count < 0 or count > self.capacity:
            raise ValueError(f"count {count} out of range [0, {self.capacity}]")
        self._active_idx = 1 - self._active_idx
        self._count = count

    def posterior(self) -> npt.NDArray[np.float64]:
        if self._count == 0:
            return np.zeros(0, dtype=np.float64)
        lw = self.active["log_weight"].astype(np.float64, copy=False)
        m = float(np.max(lw))
        ex = np.exp(lw - m)
        total = float(np.sum(ex))
        if total <= 0.0 or not math.isfinite(total):
            return np.full(self._count, 1.0 / self._count, dtype=np.float64)
        return ex / total

    def entropy(self) -> float:
        p = self.posterior()
        if len(p) == 0:
            return 0.0
        nz = p[p > 1e-15]
        return float(-np.sum(nz * np.log2(nz)))

    def frame_posterior(self, num_frames: int) -> npt.NDArray[np.float64]:
        fp = np.zeros(num_frames, dtype=np.float64)
        if self._count == 0:
            return fp
        p = self.posterior()
        frames = self.active["frame"]
        np.add.at(fp, frames, p)
        return fp

    def frame_entropy(self, num_frames: int) -> float:
        fp = self.frame_posterior(num_frames)
        nz = fp[fp > 1e-15]
        if len(nz) == 0:
            return 0.0
        return float(-np.sum(nz * np.log2(nz)))

    def prune_with_diversity(self, max_keep: int, max_per_frame: int) -> None:
        """Prune active beam into scratch buffer while enforcing per-frame diversity."""
        n = self._count
        if n <= max_keep:
            return
        cur = self.active
        order = np.argsort(-cur["log_weight"], kind="stable")
        dst = self.scratch
        frame_counts: dict[int, int] = {}
        kept = 0
        for idx in order:
            fid = int(cur["frame"][idx])
            cnt = frame_counts.get(fid, 0)
            if cnt >= max_per_frame:
                continue
            dst[kept] = cur[idx]
            frame_counts[fid] = cnt + 1
            kept += 1
            if kept >= max_keep:
                break
        self.commit_scratch(kept)


class ActionModelStore:
    """Native mmap Stage 5 compiled action-outcome statistics store."""

    def __init__(
        self,
        models: npt.NDArray[Any],
        outcomes: npt.NDArray[Any],
        *,
        frame_names: Sequence[str],
        action_names: Sequence[str],
        outcome_names: Sequence[str],
        model_frame_ids: Sequence[int],
        read_only: bool = True,
        directory: Path | None = None,
    ) -> None:
        self.models = models
        self.outcomes = outcomes
        self.frame_names = list(frame_names)
        self.action_names = list(action_names)
        self.outcome_names = list(outcome_names)
        self.model_frame_ids = [int(x) for x in model_frame_ids]
        self.read_only = read_only
        self.directory = directory

        self.frame_to_id = {name: i for i, name in enumerate(self.frame_names)}
        self.action_to_id = {name: i for i, name in enumerate(self.action_names)}
        self.outcome_to_id = {name: i for i, name in enumerate(self.outcome_names)}

        self._mmaps: list[np.memmap[Any, Any]] = []
        for arr in (models, outcomes):
            if isinstance(arr, np.memmap):
                self._mmaps.append(arr)

        # Precompiled dense tensors for sub-100us vectorized EIG & hypothesis updates
        self._model_lookup: dict[tuple[int, int], int] = {}
        self.prob_matrix: npt.NDArray[np.float32] = np.zeros((0, 0, 0), dtype=np.float32)
        self.log_prob_matrix: npt.NDArray[np.float32] = np.zeros((0, 0, 0), dtype=np.float32)
        self.cond_entropy_bits: npt.NDArray[np.float32] = np.zeros((0, 0), dtype=np.float32)
        self.action_costs: npt.NDArray[np.float32] = np.zeros(0, dtype=np.float32)
        self.action_reliabilities: npt.NDArray[np.float32] = np.zeros(0, dtype=np.float32)
        self._build_fast_indices()

    def _build_fast_indices(self) -> None:
        nf = len(self.frame_names)
        na = len(self.action_names)
        no = len(self.outcome_names)
        self._model_lookup.clear()

        if nf == 0 or na == 0 or no == 0:
            self.prob_matrix = np.zeros((nf, na, no), dtype=np.float32)
            self.log_prob_matrix = np.zeros((nf, na, no), dtype=np.float32)
            self.cond_entropy_bits = np.zeros((nf, na), dtype=np.float32)
            self.action_costs = np.ones(na, dtype=np.float32)
            self.action_reliabilities = np.full(na, 0.95, dtype=np.float32)
            return

        # Default uniform fallback for unseen (frame, action) pairs
        eps = 1e-4
        probs = np.full((nf, na, no), eps, dtype=np.float32)
        costs = np.ones(na, dtype=np.float32)
        rels = np.full(na, 0.95, dtype=np.float32)
        cost_seen = np.zeros(na, dtype=np.bool_)

        for idx in range(len(self.models)):
            rec = self.models[idx]
            aid = int(rec["action"])
            fid = self.model_frame_ids[idx]
            if fid < 0 or fid >= nf or aid < 0 or aid >= na:
                continue
            self._model_lookup[(fid, aid)] = idx
            if not cost_seen[aid]:
                costs[aid] = max(1e-3, float(rec["cost"]))
                rels[aid] = float(np.clip(rec["reliability"], 1e-3, 1.0))
                cost_seen[aid] = True
            start = int(rec["outcomes_first"])
            cnt = int(rec["outcomes_count"])
            if cnt > 0:
                probs[fid, aid, :] = eps
                sl = self.outcomes[start : start + cnt]
                oids = sl["id"].astype(np.intp)
                valid = (oids >= 0) & (oids < no)
                probs[fid, aid, oids[valid]] = np.maximum(sl["probability"][valid], eps)

        # Normalize rows so every (frame, action) is a proper distribution
        row_sums = np.sum(probs, axis=2, keepdims=True)
        row_sums = np.where(row_sums > 0.0, row_sums, 1.0)
        probs /= row_sums

        self.prob_matrix = probs
        clipped = np.clip(probs, 1e-7, 1.0)
        self.log_prob_matrix = np.log(clipped).astype(np.float32)
        self.cond_entropy_bits = (-np.sum(probs * np.log2(clipped), axis=2)).astype(np.float32)
        self.action_costs = costs
        self.action_reliabilities = rels

    @classmethod
    def empty(cls) -> Self:
        return cls(
            models=np.zeros(0, dtype=ACTION_MODEL_DTYPE),
            outcomes=np.zeros(0, dtype=OUTCOME_DTYPE),
            frame_names=[],
            action_names=[],
            outcome_names=[],
            model_frame_ids=[],
            read_only=False,
        )

    @classmethod
    def exists(cls, directory: str | Path) -> bool:
        d = Path(directory)
        return all((d / name).exists() for name in _FILES)

    @classmethod
    def open(
        cls,
        directory: str | Path,
        *,
        read_only: bool = True,
        verify_crc: bool = True,
    ) -> Self:
        d = Path(directory)
        meta_path = d / "action_models.json"
        if not meta_path.exists():
            raise StorageCorruptionError(f"Missing action_models.json in {d}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("version") != ACTION_MODELS_VERSION:
            raise StorageCorruptionError(f"Unsupported action_models.json version: {meta.get('version')}")

        models = _mmap_table(
            d / "action_model.bin",
            ACTION_MODEL_DTYPE,
            expected_kind=1,
            read_only=read_only,
            verify_crc=verify_crc,
        )
        outcomes = _mmap_table(
            d / "action_outcome.bin",
            OUTCOME_DTYPE,
            expected_kind=2,
            read_only=read_only,
            verify_crc=verify_crc,
        )
        return cls(
            models=models,
            outcomes=outcomes,
            frame_names=meta["frame_names"],
            action_names=meta["action_names"],
            outcome_names=meta["outcome_names"],
            model_frame_ids=meta["model_frame_ids"],
            read_only=read_only,
            directory=d,
        )

    def save(self, directory: str | Path) -> dict[str, int]:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        sizes: dict[str, int] = {}
        sizes["action_model.bin"] = _write_table(d / "action_model.bin", self.models, record_kind=1)
        sizes["action_outcome.bin"] = _write_table(d / "action_outcome.bin", self.outcomes, record_kind=2)
        meta = {
            "version": ACTION_MODELS_VERSION,
            "num_models": len(self.models),
            "num_outcomes": len(self.outcomes),
            "frame_names": self.frame_names,
            "action_names": self.action_names,
            "outcome_names": self.outcome_names,
            "model_frame_ids": self.model_frame_ids,
        }
        meta_path = d / "action_models.json"
        tmp = meta_path.with_suffix(".json.tmp")
        data = json.dumps(meta, separators=(",", ":")).encode("utf-8")
        tmp.write_bytes(data)
        fsync_file(tmp)
        tmp.replace(meta_path)
        sizes["action_models.json"] = len(data)
        self.directory = d
        return sizes

    def close(self) -> None:
        for mm in self._mmaps:
            if mm._mmap is not None:
                mm._mmap.close()
        self._mmaps.clear()

    @property
    def num_frames(self) -> int:
        return len(self.frame_names)

    @property
    def num_actions(self) -> int:
        return len(self.action_names)

    @property
    def num_outcomes(self) -> int:
        return len(self.outcome_names)

    @property
    def num_models(self) -> int:
        return len(self.models)

    def get_model(self, frame_id: int, action_id: int) -> ActionModelRecord | None:
        idx = self._model_lookup.get((frame_id, action_id))
        if idx is None:
            return None
        rec = self.models[idx]
        start = int(rec["outcomes_first"])
        cnt = int(rec["outcomes_count"])
        outs: list[ActionOutcomeRecord] = []
        for k in range(cnt):
            o = self.outcomes[start + k]
            oid = int(o["id"])
            outs.append(
                ActionOutcomeRecord(
                    outcome_id=oid,
                    outcome_name=self.outcome_names[oid] if 0 <= oid < len(self.outcome_names) else f"outcome_{oid}",
                    count=int(o["count"]),
                    probability=float(o["probability"]),
                    flags=int(o["flags"]),
                )
            )
        return ActionModelRecord(
            model_id=idx,
            frame_id=frame_id,
            frame_name=self.frame_names[frame_id],
            action_id=action_id,
            action_name=self.action_names[action_id],
            flags=int(rec["flags"]),
            cost=float(rec["cost"]),
            reliability=float(rec["reliability"]),
            outcomes=tuple(outs),
        )

    @classmethod
    def compile_from_counts(
        cls,
        *,
        frame_names: Sequence[str],
        action_names: Sequence[str],
        outcome_names: Sequence[str],
        counts: Mapping[tuple[int, int], Mapping[int, int]],
        action_costs: Mapping[int, float] | None = None,
        action_reliabilities: Mapping[int, float] | None = None,
        action_flags: Mapping[int, int] | None = None,
        max_outcomes_per_action: int = 16,
        smoothing: float = 0.05,
    ) -> Self:
        """Compile empirical (frame, action) -> {outcome: count} tables into mmap ActionModelStore."""
        o_names = list(outcome_names)
        if "__OTHER__" not in o_names:
            o_names.append("__OTHER__")
        other_id = o_names.index("__OTHER__")

        model_rows: list[tuple[int, int, float, float, int, int]] = []
        outcome_rows: list[tuple[int, int, float, int]] = []
        model_frame_ids: list[int] = []

        for fid in range(len(frame_names)):
            for aid in range(len(action_names)):
                dist = counts.get((fid, aid))
                if not dist:
                    continue
                total = sum(dist.values())
                if total <= 0:
                    continue
                items = sorted(dist.items(), key=lambda kv: (-kv[1], kv[0]))
                # Keep top (max_outcomes_per_action - 1) and fold residual into __OTHER__
                keep_limit = max(1, max_outcomes_per_action - 1)
                kept = items[:keep_limit]
                residual_count = sum(c for _, c in items[keep_limit:])

                denom = total + smoothing * (len(kept) + (1 if residual_count > 0 else 0))
                first_idx = len(outcome_rows)
                for oid, cnt in kept:
                    prob = (cnt + smoothing) / denom
                    o_flag = OUTCOME_FLAG_ABSENT if o_names[oid] == "none" else 0
                    outcome_rows.append((oid, int(cnt), float(prob), o_flag))
                if residual_count > 0:
                    prob = (residual_count + smoothing) / denom
                    outcome_rows.append((other_id, int(residual_count), float(prob), OUTCOME_FLAG_OTHER))
                span_cnt = len(outcome_rows) - first_idx

                cost = float((action_costs or {}).get(aid, 1.0))
                rel = float((action_reliabilities or {}).get(aid, 0.95))
                flg = int((action_flags or {}).get(aid, ACTION_FLAG_SENSORY | ACTION_FLAG_FRAME_SCOPED))
                model_rows.append((aid, flg, cost, rel, first_idx, span_cnt))
                model_frame_ids.append(fid)

        models_arr = np.array(model_rows, dtype=ACTION_MODEL_DTYPE)
        outcomes_arr = np.array(outcome_rows, dtype=OUTCOME_DTYPE)
        return cls(
            models=models_arr,
            outcomes=outcomes_arr,
            frame_names=list(frame_names),
            action_names=list(action_names),
            outcome_names=o_names,
            model_frame_ids=model_frame_ids,
            read_only=False,
        )

    @classmethod
    def from_object_frames(
        cls,
        object_frames: ObjectFrameStore,
        *,
        action_costs: Mapping[str, float] | None = None,
        default_cost: float = 1.0,
        default_reliability: float = 0.95,
        max_outcomes_per_action: int = 16,
    ) -> Self:
        """Compile an ActionModelStore directly from a Stage 4 ObjectFrameStore."""
        frame_names: list[str] = []
        action_names: list[str] = []
        action_to_id: dict[str, int] = {}
        outcome_names: list[str] = ["none", "__OTHER__"]
        outcome_to_id: dict[str, int] = {"none": 0, "__OTHER__": 1}

        def intern_action(name: str) -> int:
            aid = action_to_id.get(name)
            if aid is None:
                aid = len(action_names)
                action_names.append(name)
                action_to_id[name] = aid
            return aid

        def intern_outcome(name: str) -> int:
            oid = outcome_to_id.get(name)
            if oid is None:
                oid = len(outcome_names)
                outcome_names.append(name)
                outcome_to_id[name] = oid
            return oid

        counts: dict[tuple[int, int], dict[int, int]] = {}
        for fid in range(object_frames.num_frames):
            frec = object_frames.get_frame(fid)
            frame_names.append(frec.concept)
            for pose in object_frames.frame_poses(fid):
                action_name = f"inspect:{pose.canonical_path}"
                aid = intern_action(action_name)
                emits = object_frames.predict_emissions(pose.pose_id, use_dependencies=False)
                if not emits:
                    continue
                bucket = counts.setdefault((fid, aid), {})
                for em in emits:
                    feat_name = object_frames.features[em.feature_id] if 0 <= em.feature_id < len(object_frames.features) else f'feat_{em.feature_id}'
                    oid = intern_outcome(feat_name)
                    bucket[oid] = bucket.get(oid, 0) + max(1, int(em.count))

        # For frames that do not have a given pose action, mark "none" as observed
        for fid in range(len(frame_names)):
            for aid in range(len(action_names)):
                if (fid, aid) not in counts:
                    counts[(fid, aid)] = {0: 5}

        cost_map = {
            aid: float((action_costs or {}).get(aname, default_cost))
            for aid, aname in enumerate(action_names)
        }
        rel_map = {aid: float(default_reliability) for aid in range(len(action_names))}
        return cls.compile_from_counts(
            frame_names=frame_names,
            action_names=action_names,
            outcome_names=outcome_names,
            counts=counts,
            action_costs=cost_map,
            action_reliabilities=rel_map,
            max_outcomes_per_action=max_outcomes_per_action,
        )

"""Stage 4 Component A: Native mmap Object-Centric Reference Frames.

Implements Astra Section 9.5 fixed-width little-endian binary structs with 64-byte
CRC32 headers, zero-copy read-only mmap opening, pose-conditioned transition and
emission prediction, and frame-local cross-pose dependency modulation.

Binary layout (exact byte widths):
  - object_frame.bin : 24 bytes/record (concept, support, poses Span, root_pose, flags)
  - pose.bin         : 32 bytes/record (frame, canonical_path, transitions Span, emissions Span, dependencies Span)
  - transition.bin   : 16 bytes/record (action, destination, support, probability)
  - emission.bin     : 16 bytes/record (id, count, probability, flags)  [Outcome]
  - dependency.bin   : 16 bytes/record (condition_pose, condition_feature, predicted_feature, log_likelihood_ratio)
  - object_frames.json : compact symbol tables, frame-relative path aliases & metadata
"""

from __future__ import annotations

import json
import math
import random
import struct
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

import numpy as np
import numpy.typing as npt

from monty_lang.storage.metadata import StorageCorruptionError, fsync_file

OBJECT_FRAMES_MAGIC = b"MNTYOF01"
OBJECT_FRAMES_VERSION = 1
HEADER_BYTES = 64
_HEADER_STRUCT = struct.Struct("<8sIIQI36x")
assert _HEADER_STRUCT.size == HEADER_BYTES

SPAN_DTYPE = np.dtype([("first", "<u4"), ("count", "<u4")])
OBJECT_FRAME_DTYPE = np.dtype([
    ("concept", "<u4"),
    ("support", "<u4"),
    ("poses_first", "<u4"),
    ("poses_count", "<u4"),
    ("root_pose", "<u4"),
    ("flags", "<u4"),
])
POSE_DTYPE = np.dtype([
    ("frame", "<u4"),
    ("canonical_path", "<u4"),
    ("transitions_first", "<u4"),
    ("transitions_count", "<u4"),
    ("emissions_first", "<u4"),
    ("emissions_count", "<u4"),
    ("dependencies_first", "<u4"),
    ("dependencies_count", "<u4"),
])
TRANSITION_DTYPE = np.dtype([
    ("action", "<u4"),
    ("destination", "<u4"),
    ("support", "<u4"),
    ("probability", "<f4"),
])
OUTCOME_DTYPE = np.dtype([
    ("id", "<u4"),
    ("count", "<u4"),
    ("probability", "<f4"),
    ("flags", "<u4"),
])
DEPENDENCY_DTYPE = np.dtype([
    ("condition_pose", "<u4"),
    ("condition_feature", "<u4"),
    ("predicted_feature", "<u4"),
    ("log_likelihood_ratio", "<f4"),
])

assert SPAN_DTYPE.itemsize == 8
assert OBJECT_FRAME_DTYPE.itemsize == 24
assert POSE_DTYPE.itemsize == 32
assert TRANSITION_DTYPE.itemsize == 16
assert OUTCOME_DTYPE.itemsize == 16
assert DEPENDENCY_DTYPE.itemsize == 16

_MANIFEST_FILE = "object_frames.json"
_BIN_FILES = (
    ("object_frame.bin", OBJECT_FRAME_DTYPE),
    ("pose.bin", POSE_DTYPE),
    ("transition.bin", TRANSITION_DTYPE),
    ("emission.bin", OUTCOME_DTYPE),
    ("dependency.bin", DEPENDENCY_DTYPE),
)


@dataclass(frozen=True, slots=True)
class ObjectFrameRecord:
    frame_id: int
    concept_id: int
    concept: str
    support: int
    poses_first: int
    poses_count: int
    root_pose: int
    flags: int


@dataclass(frozen=True, slots=True)
class PoseRecord:
    pose_id: int
    frame_id: int
    canonical_path_id: int
    canonical_path: str
    transitions_first: int
    transitions_count: int
    emissions_first: int
    emissions_count: int
    dependencies_first: int
    dependencies_count: int


@dataclass(frozen=True, slots=True)
class TransitionPrediction:
    action_id: int
    destination_pose_id: int
    probability: float
    support: int


@dataclass(frozen=True, slots=True)
class EmissionPrediction:
    feature_id: int
    probability: float
    count: int


@dataclass(frozen=True, slots=True)
class HypothesisScore:
    frame_id: int
    pose_id: int
    log_likelihood: float


def _write_array_file(path: Path, arr: npt.NDArray[Any]) -> int:
    raw = np.ascontiguousarray(arr).tobytes()
    crc = zlib.crc32(raw) & 0xFFFFFFFF
    header = _HEADER_STRUCT.pack(
        OBJECT_FRAMES_MAGIC,
        OBJECT_FRAMES_VERSION,
        arr.dtype.itemsize,
        len(arr),
        crc,
    )
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        f.write(header)
        f.write(raw)
        f.flush()
    fsync_file(tmp)
    tmp.replace(path)
    return HEADER_BYTES + len(raw)


def _open_array_file(path: Path, dtype: np.dtype[Any], *, verify_crc: bool = True) -> np.memmap[Any, Any] | npt.NDArray[Any]:
    if not path.exists():
        raise StorageCorruptionError(f"Missing object_frames binary file: {path}")
    file_size = path.stat().st_size
    if file_size < HEADER_BYTES:
        raise StorageCorruptionError(f"Truncated object_frames file header: {path}")
    with open(path, "rb") as f:
        header = f.read(HEADER_BYTES)
        magic, version, itemsize, count, expected_crc = _HEADER_STRUCT.unpack(header)
        if magic != OBJECT_FRAMES_MAGIC:
            raise StorageCorruptionError(f"Bad magic in {path}: {magic!r}")
        if version != OBJECT_FRAMES_VERSION:
            raise StorageCorruptionError(f"Unsupported version {version} in {path}")
        if itemsize != dtype.itemsize:
            raise StorageCorruptionError(
                f"Itemsize mismatch in {path}: got {itemsize}, expected {dtype.itemsize}"
            )
        expected_size = HEADER_BYTES + count * dtype.itemsize
        if file_size != expected_size:
            raise StorageCorruptionError(
                f"Size mismatch in {path}: got {file_size}, expected {expected_size}"
            )
        if verify_crc:
            crc = 0
            while chunk := f.read(1 << 20):
                crc = zlib.crc32(chunk, crc)
            if (crc & 0xFFFFFFFF) != expected_crc:
                raise StorageCorruptionError(f"CRC32 mismatch in {path}")
    if count == 0:
        return np.empty(0, dtype=dtype)
    return np.memmap(path, dtype=dtype, mode="r", offset=HEADER_BYTES, shape=(count,))


class ObjectFrameStore:
    """Native mmap store for Stage 4 Object-Centric Reference Frames."""

    def __init__(
        self,
        *,
        frames: npt.NDArray[Any],
        poses: npt.NDArray[Any],
        transitions: npt.NDArray[Any],
        emissions: npt.NDArray[Any],
        dependencies: npt.NDArray[Any],
        concepts: Sequence[str],
        paths: Sequence[str],
        actions: Sequence[str],
        features: Sequence[str],
        path_aliases: Mapping[str, Mapping[str, int]] | None = None,
        merged_pose_groups: Mapping[str, Sequence[Sequence[str]]] | None = None,
        read_only: bool = True,
        path: Path | None = None,
    ) -> None:
        self._frames = frames
        self._poses = poses
        self._transitions = transitions
        self._emissions = emissions
        self._dependencies = dependencies
        self.concepts: list[str] = list(concepts)
        self.paths: list[str] = list(paths)
        self.actions: list[str] = list(actions)
        self.features: list[str] = list(features)
        self.concept_to_id: dict[str, int] = {c: i for i, c in enumerate(self.concepts)}
        self.path_to_id: dict[str, int] = {p: i for i, p in enumerate(self.paths)}
        self.action_to_id: dict[str, int] = {a: i for i, a in enumerate(self.actions)}
        self.feature_to_id: dict[str, int] = {f: i for i, f in enumerate(self.features)}
        self.path_aliases: dict[str, dict[str, int]] = {
            k: dict(v) for k, v in (path_aliases or {}).items()
        }
        self.merged_pose_groups: dict[str, list[list[str]]] = {
            k: [list(g) for g in v] for k, v in (merged_pose_groups or {}).items()
        }
        self.read_only = read_only
        self.path = path

        # Build fast O(1) read-only index tables from the mmap arrays to meet sub-µs CPU budgets.
        self._frame_records: tuple[ObjectFrameRecord, ...] = ()
        self._concept_id_to_frame_id: dict[int, int] = {}
        self._pose_records: tuple[PoseRecord, ...] = ()
        self._frame_pose_set: set[tuple[int, int]] = set()
        # pose_id -> {action_id -> tuple[TransitionPrediction, ...]}
        self._pose_transitions: tuple[dict[int, tuple[TransitionPrediction, ...]], ...] = ()
        # pose_id -> tuple[EmissionPrediction, ...]
        self._pose_emissions: tuple[tuple[EmissionPrediction, ...], ...] = ()
        # pose_id -> dict[feature_id, float] (base probabilities)
        self._pose_emission_prob_map: tuple[dict[int, float], ...] = ()
        # pose_id -> dict[feature_id, float] (base log probabilities)
        self._pose_emission_logp_map: tuple[dict[int, float], ...] = ()
        # pose_id -> dict[(cond_pose_id, cond_feat_id), tuple[tuple[pred_feat_id, llr], ...]]
        self._pose_dep_index: tuple[dict[tuple[int, int], tuple[tuple[int, float], ...]], ...] = ()

        self._build_fast_indices()

    def _build_fast_indices(self) -> None:
        n_frames = len(self._frames)
        n_poses = len(self._poses)

        frame_recs: list[ObjectFrameRecord] = []
        concept_to_frame: dict[int, int] = {}
        for fid in range(n_frames):
            row = self._frames[fid]
            cid = int(row["concept"])
            rec = ObjectFrameRecord(
                frame_id=fid,
                concept_id=cid,
                concept=self.concepts[cid] if cid < len(self.concepts) else f"concept_{cid}",
                support=int(row["support"]),
                poses_first=int(row["poses_first"]),
                poses_count=int(row["poses_count"]),
                root_pose=int(row["root_pose"]),
                flags=int(row["flags"]),
            )
            frame_recs.append(rec)
            concept_to_frame[cid] = fid
        self._frame_records = tuple(frame_recs)
        self._concept_id_to_frame_id = concept_to_frame

        pose_recs: list[PoseRecord] = []
        frame_pose_set: set[tuple[int, int]] = set()
        pose_trans_list: list[dict[int, tuple[TransitionPrediction, ...]]] = []
        pose_em_list: list[tuple[EmissionPrediction, ...]] = []
        pose_em_prob_list: list[dict[int, float]] = []
        pose_em_logp_list: list[dict[int, float]] = []
        pose_dep_list: list[dict[tuple[int, int], tuple[tuple[int, float], ...]]] = []

        t_arr = self._transitions
        e_arr = self._emissions
        d_arr = self._dependencies

        for pid in range(n_poses):
            row = self._poses[pid]
            fid = int(row["frame"])
            cpid = int(row["canonical_path"])
            tf = int(row["transitions_first"])
            tc = int(row["transitions_count"])
            ef = int(row["emissions_first"])
            ec = int(row["emissions_count"])
            df = int(row["dependencies_first"])
            dc = int(row["dependencies_count"])

            pose_recs.append(
                PoseRecord(
                    pose_id=pid,
                    frame_id=fid,
                    canonical_path_id=cpid,
                    canonical_path=self.paths[cpid] if cpid < len(self.paths) else f"path_{cpid}",
                    transitions_first=tf,
                    transitions_count=tc,
                    emissions_first=ef,
                    emissions_count=ec,
                    dependencies_first=df,
                    dependencies_count=dc,
                )
            )
            frame_pose_set.add((fid, pid))

            # Transitions grouped by action_id, sorted by descending probability.
            by_action: dict[int, list[TransitionPrediction]] = {}
            if tc > 0:
                sub_t = t_arr[tf : tf + tc]
                for trow in sub_t:
                    aid = int(trow["action"])
                    by_action.setdefault(aid, []).append(
                        TransitionPrediction(
                            action_id=aid,
                            destination_pose_id=int(trow["destination"]),
                            probability=float(trow["probability"]),
                            support=int(trow["support"]),
                        )
                    )
            pose_trans_list.append(
                {
                    aid: tuple(sorted(preds, key=lambda x: (-x.probability, -x.support, x.destination_pose_id)))
                    for aid, preds in by_action.items()
                }
            )

            # Emissions sorted by descending probability.
            ems: list[EmissionPrediction] = []
            prob_map: dict[int, float] = {}
            logp_map: dict[int, float] = {}
            if ec > 0:
                sub_e = e_arr[ef : ef + ec]
                for erow in sub_e:
                    feat_id = int(erow["id"])
                    prob = float(erow["probability"])
                    cnt = int(erow["count"])
                    ems.append(EmissionPrediction(feature_id=feat_id, probability=prob, count=cnt))
                    prob_map[feat_id] = prob
                    logp_map[feat_id] = math.log(max(prob, 1e-12))
                ems.sort(key=lambda x: (-x.probability, -x.count, x.feature_id))
            pose_em_list.append(tuple(ems))
            pose_em_prob_list.append(prob_map)
            pose_em_logp_list.append(logp_map)

            # Dependencies grouped by (condition_pose, condition_feature).
            dep_map: dict[tuple[int, int], list[tuple[int, float]]] = {}
            if dc > 0:
                sub_d = d_arr[df : df + dc]
                for drow in sub_d:
                    key = (int(drow["condition_pose"]), int(drow["condition_feature"]))
                    dep_map.setdefault(key, []).append(
                        (int(drow["predicted_feature"]), float(drow["log_likelihood_ratio"]))
                    )
            pose_dep_list.append({k: tuple(v) for k, v in dep_map.items()})

        self._pose_records = tuple(pose_recs)
        self._frame_pose_set = frame_pose_set
        self._pose_transitions = tuple(pose_trans_list)
        self._pose_emissions = tuple(pose_em_list)
        self._pose_emission_prob_map = tuple(pose_em_prob_list)
        self._pose_emission_logp_map = tuple(pose_em_logp_list)
        self._pose_dep_index = tuple(pose_dep_list)

    @classmethod
    def empty(cls) -> Self:
        return cls(
            frames=np.empty(0, dtype=OBJECT_FRAME_DTYPE),
            poses=np.empty(0, dtype=POSE_DTYPE),
            transitions=np.empty(0, dtype=TRANSITION_DTYPE),
            emissions=np.empty(0, dtype=OUTCOME_DTYPE),
            dependencies=np.empty(0, dtype=DEPENDENCY_DTYPE),
            concepts=[],
            paths=[],
            actions=[],
            features=[],
            read_only=False,
        )

    @classmethod
    def exists(cls, directory: str | Path) -> bool:
        d = Path(directory)
        return (d / _MANIFEST_FILE).exists() and (d / "object_frame.bin").exists()

    @classmethod
    def open(cls, directory: str | Path, *, read_only: bool = True, verify_crc: bool = True) -> Self:
        d = Path(directory)
        manifest_path = d / _MANIFEST_FILE
        if not manifest_path.exists():
            raise StorageCorruptionError(f"Missing object_frames manifest: {manifest_path}")
        meta = json.loads(manifest_path.read_text(encoding="utf-8"))
        if meta.get("version") != OBJECT_FRAMES_VERSION:
            raise StorageCorruptionError(f"Unsupported object_frames version: {meta.get('version')}")
        frames = _open_array_file(d / "object_frame.bin", OBJECT_FRAME_DTYPE, verify_crc=verify_crc)
        poses = _open_array_file(d / "pose.bin", POSE_DTYPE, verify_crc=verify_crc)
        transitions = _open_array_file(d / "transition.bin", TRANSITION_DTYPE, verify_crc=verify_crc)
        emissions = _open_array_file(d / "emission.bin", OUTCOME_DTYPE, verify_crc=verify_crc)
        dependencies = _open_array_file(d / "dependency.bin", DEPENDENCY_DTYPE, verify_crc=verify_crc)
        return cls(
            frames=frames,
            poses=poses,
            transitions=transitions,
            emissions=emissions,
            dependencies=dependencies,
            concepts=meta.get("concepts", []),
            paths=meta.get("paths", []),
            actions=meta.get("actions", []),
            features=meta.get("features", []),
            path_aliases=meta.get("path_aliases", {}),
            merged_pose_groups=meta.get("merged_pose_groups", {}),
            read_only=read_only,
            path=d,
        )

    def save(self, directory: str | Path) -> dict[str, int]:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        sizes: dict[str, int] = {}
        sizes["object_frame.bin"] = _write_array_file(d / "object_frame.bin", self._frames)
        sizes["pose.bin"] = _write_array_file(d / "pose.bin", self._poses)
        sizes["transition.bin"] = _write_array_file(d / "transition.bin", self._transitions)
        sizes["emission.bin"] = _write_array_file(d / "emission.bin", self._emissions)
        sizes["dependency.bin"] = _write_array_file(d / "dependency.bin", self._dependencies)

        manifest = {
            "version": OBJECT_FRAMES_VERSION,
            "num_frames": len(self._frames),
            "num_poses": len(self._poses),
            "num_transitions": len(self._transitions),
            "num_emissions": len(self._emissions),
            "num_dependencies": len(self._dependencies),
            "concepts": self.concepts,
            "paths": self.paths,
            "actions": self.actions,
            "features": self.features,
            "path_aliases": self.path_aliases,
            "merged_pose_groups": self.merged_pose_groups,
        }
        manifest_bytes = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
        tmp = d / (_MANIFEST_FILE + ".tmp")
        tmp.write_bytes(manifest_bytes)
        fsync_file(tmp)
        tmp.replace(d / _MANIFEST_FILE)
        sizes[_MANIFEST_FILE] = len(manifest_bytes)
        self.path = d
        return sizes

    def close(self) -> None:
        for arr in (self._frames, self._poses, self._transitions, self._emissions, self._dependencies):
            if isinstance(arr, np.memmap) and arr._mmap is not None:
                arr._mmap.close()

    # ── Counts & lookup helpers ─────────────────────────────────────────

    @property
    def num_frames(self) -> int:
        return len(self._frame_records)

    @property
    def num_poses(self) -> int:
        return len(self._pose_records)

    @property
    def num_transitions(self) -> int:
        return len(self._transitions)

    @property
    def num_emissions(self) -> int:
        return len(self._emissions)

    @property
    def num_dependencies(self) -> int:
        return len(self._dependencies)

    def frame_by_concept(self, concept: str) -> ObjectFrameRecord | None:
        cid = self.concept_to_id.get(concept)
        if cid is None:
            return None
        fid = self._concept_id_to_frame_id.get(cid)
        return self._frame_records[fid] if fid is not None else None

    def get_frame(self, frame_id: int) -> ObjectFrameRecord:
        return self._frame_records[frame_id]

    def frame_poses(self, frame_id: int) -> tuple[PoseRecord, ...]:
        fr = self._frame_records[frame_id]
        return self._pose_records[fr.poses_first : fr.poses_first + fr.poses_count]

    def resolve_pose_id(self, frame_concept: str, surface_path: str) -> int | None:
        """Resolve a surface path to its frame-relative canonical pose_id."""
        aliases = self.path_aliases.get(frame_concept)
        if aliases is not None and surface_path in aliases:
            return aliases[surface_path]
        fr = self.frame_by_concept(frame_concept)
        if fr is None:
            return None
        for pose in self.frame_poses(fr.frame_id):
            if pose.canonical_path == surface_path:
                return pose.pose_id
        return None

    # ── Core Stage 4 inference operations (Astra Section 9.5) ───────────

    def lookup_pose(self, frame_id: int, pose_id: int) -> PoseRecord | None:
        """O(1) pose lookup validating frame membership."""
        if (frame_id, pose_id) in self._frame_pose_set:
            return self._pose_records[pose_id]
        return None

    def move(self, pose_id: int, action_id: int) -> tuple[TransitionPrediction, ...]:
        """Apply movement operator action_id at pose_id -> ranked destination poses."""
        if 0 <= pose_id < len(self._pose_transitions):
            return self._pose_transitions[pose_id].get(action_id, ())
        return ()

    def move_by_name(self, pose_id: int, action: str) -> tuple[TransitionPrediction, ...]:
        aid = self.action_to_id.get(action)
        if aid is None:
            return ()
        return self.move(pose_id, aid)

    def predict_emissions(
        self,
        pose_id: int,
        observed_pose_features: Mapping[int, int] | Sequence[tuple[int, int]] | None = None,
        *,
        use_dependencies: bool = True,
    ) -> tuple[EmissionPrediction, ...]:
        """Retrieve pose-conditioned emission distribution, optionally modulated by
        frame-local Dependency log-likelihood ratios given other observed poses."""
        if not (0 <= pose_id < len(self._pose_emissions)):
            return ()
        base = self._pose_emissions[pose_id]
        if not base or not use_dependencies or not observed_pose_features:
            return base
        dep_idx = self._pose_dep_index[pose_id]
        if not dep_idx:
            return base

        # Accumulate calibrated LLR shifts across matched condition poses (geometric-mean
        # pooling avoids overcounting correlated poses in the same frame).
        llr_shifts: dict[int, float] = {}
        n_matched = 0
        items = (
            observed_pose_features.items()
            if isinstance(observed_pose_features, Mapping)
            else observed_pose_features
        )
        for key in items:
            matched = dep_idx.get(key)
            if matched is not None:
                n_matched += 1
                for pred_feat, llr in matched:
                    llr_shifts[pred_feat] = llr_shifts.get(pred_feat, 0.0) + llr

        if n_matched == 0:
            return base

        inv_n = 1.0 / n_matched
        logp_map = self._pose_emission_logp_map[pose_id]
        scores: list[tuple[int, float, int]] = []
        max_score = -math.inf
        for em in base:
            fid = em.feature_id
            shift = llr_shifts.get(fid, 0.0) * inv_n
            s = logp_map[fid] + shift
            max_score = max(max_score, s)
            scores.append((fid, s, em.count))

        exp = math.exp
        weights = [exp(s - max_score) for _, s, _ in scores]
        total = sum(weights)
        if total <= 0.0:
            return base
        inv_total = 1.0 / total
        out = [
            EmissionPrediction(feature_id=fid, probability=w * inv_total, count=cnt)
            for (fid, _, cnt), w in zip(scores, weights, strict=True)
        ]
        out.sort(key=lambda x: (-x.probability, -x.count, x.feature_id))
        return tuple(out)

    def emission_probability(
        self,
        pose_id: int,
        feature_id: int,
        observed_pose_features: Mapping[int, int] | Sequence[tuple[int, int]] | None = None,
        *,
        use_dependencies: bool = True,
        smoothing_floor: float = 1e-6,
    ) -> float:
        """Return P(feature_id | pose_id, observed_pose_features) with floor."""
        if not (0 <= pose_id < len(self._pose_emission_prob_map)):
            return smoothing_floor
        if not use_dependencies or not observed_pose_features or not self._pose_dep_index[pose_id]:
            return max(self._pose_emission_prob_map[pose_id].get(feature_id, 0.0), smoothing_floor)
        preds = self.predict_emissions(pose_id, observed_pose_features, use_dependencies=True)
        for em in preds:
            if em.feature_id == feature_id:
                return max(em.probability, smoothing_floor)
        return smoothing_floor

    def score_hypotheses(
        self,
        hypotheses: Sequence[tuple[int, int]],
        observations: int | Sequence[int] | Mapping[int, int],
        *,
        context_pose_features: Mapping[int, int] | None = None,
        use_dependencies: bool = True,
        smoothing_floor: float = 1e-6,
    ) -> list[HypothesisScore]:
        """Score a batch of (frame_id, pose_id) hypotheses against observations.

        Supports:
          - observations as int: single feature_id observed at each hypothesis's pose_id.
          - observations as Sequence[int]: multiple feature_ids observed at hypothesis's pose_id.
          - observations as Mapping[int, int]: {pose_id: feature_id} observations evaluated
            at the hypothesis's pose_id (or across all observed poses in the hypothesis's frame).
        """
        log_floor = math.log(smoothing_floor)
        frame_pose_set = self._frame_pose_set
        prob_maps = self._pose_emission_prob_map
        dep_indices = self._pose_dep_index
        results: list[HypothesisScore] = []

        if isinstance(observations, int):
            feat_id = observations
            has_ctx = bool(use_dependencies and context_pose_features)
            for fid, pid in hypotheses:
                if (fid, pid) not in frame_pose_set:
                    results.append(HypothesisScore(fid, pid, log_floor))
                    continue
                if not has_ctx or not dep_indices[pid]:
                    p = prob_maps[pid].get(feat_id, 0.0)
                    results.append(HypothesisScore(fid, pid, math.log(p) if p > smoothing_floor else log_floor))
                else:
                    p = self.emission_probability(
                        pid,
                        feat_id,
                        context_pose_features,
                        use_dependencies=True,
                        smoothing_floor=smoothing_floor,
                    )
                    results.append(HypothesisScore(fid, pid, math.log(p)))
            return results

        if isinstance(observations, Mapping):
            for fid, pid in hypotheses:
                if (fid, pid) not in frame_pose_set:
                    results.append(HypothesisScore(fid, pid, log_floor))
                    continue
                feat_id = observations.get(pid)
                if feat_id is None:
                    results.append(HypothesisScore(fid, pid, log_floor))
                    continue
                if not use_dependencies or not dep_indices[pid]:
                    p = prob_maps[pid].get(feat_id, 0.0)
                    ll = math.log(p) if p > smoothing_floor else log_floor
                else:
                    ctx = {k: v for k, v in observations.items() if k != pid}
                    p = self.emission_probability(
                        pid,
                        feat_id,
                        ctx,
                        use_dependencies=True,
                        smoothing_floor=smoothing_floor,
                    )
                    ll = math.log(p)
                results.append(HypothesisScore(fid, pid, ll))
            return results

        # Sequence[int] of features at each hypothesis pose
        feat_seq = tuple(observations)
        has_ctx = bool(use_dependencies and context_pose_features)
        for fid, pid in hypotheses:
            if (fid, pid) not in frame_pose_set:
                results.append(HypothesisScore(fid, pid, log_floor * max(1, len(feat_seq))))
                continue
            ll = 0.0
            if not has_ctx or not dep_indices[pid]:
                pm = prob_maps[pid]
                for feat_id in feat_seq:
                    p = pm.get(feat_id, 0.0)
                    ll += math.log(p) if p > smoothing_floor else log_floor
            else:
                preds = {
                    em.feature_id: em.probability
                    for em in self.predict_emissions(pid, context_pose_features, use_dependencies=True)
                }
                for feat_id in feat_seq:
                    p = preds.get(feat_id, 0.0)
                    ll += math.log(p) if p > smoothing_floor else log_floor
            results.append(HypothesisScore(fid, pid, ll))
        return results

    # ── Ablation constructors (exact same underlying store) ─────────────

    def with_shuffled_poses(self, *, seed: int = 42) -> ObjectFrameStore:
        """Return an ablated ObjectFrameStore with pose identities randomly permuted
        within each frame (testing whether pose identity carries predictive value)."""
        rng = random.Random(seed)
        new_poses = np.array(self._poses, copy=True)
        new_aliases: dict[str, dict[str, int]] = {}

        for fr in self._frame_records:
            first = fr.poses_first
            count = fr.poses_count
            if count <= 1:
                if fr.concept in self.path_aliases:
                    new_aliases[fr.concept] = dict(self.path_aliases[fr.concept])
                continue
            orig_ids = list(range(first, first + count))
            perm_ids = list(orig_ids)
            rng.shuffle(perm_ids)
            # Ensure a genuine derangement when possible so poses actually move.
            if perm_ids == orig_ids and count > 1:
                perm_ids = orig_ids[1:] + orig_ids[:1]
            mapping = dict(zip(orig_ids, perm_ids, strict=True))
            # Permute the pose rows' spans (emissions/transitions/dependencies) across poses.
            for src_pid, dst_pid in mapping.items():
                new_poses[src_pid]["transitions_first"] = self._poses[dst_pid]["transitions_first"]
                new_poses[src_pid]["transitions_count"] = self._poses[dst_pid]["transitions_count"]
                new_poses[src_pid]["emissions_first"] = self._poses[dst_pid]["emissions_first"]
                new_poses[src_pid]["emissions_count"] = self._poses[dst_pid]["emissions_count"]
                new_poses[src_pid]["dependencies_first"] = self._poses[dst_pid]["dependencies_first"]
                new_poses[src_pid]["dependencies_count"] = self._poses[dst_pid]["dependencies_count"]
            if fr.concept in self.path_aliases:
                new_aliases[fr.concept] = dict(self.path_aliases[fr.concept])

        return ObjectFrameStore(
            frames=np.array(self._frames, copy=True),
            poses=new_poses,
            transitions=np.array(self._transitions, copy=True),
            emissions=np.array(self._emissions, copy=True),
            dependencies=np.array(self._dependencies, copy=True),
            concepts=self.concepts,
            paths=self.paths,
            actions=self.actions,
            features=self.features,
            path_aliases=new_aliases,
            merged_pose_groups=self.merged_pose_groups,
            read_only=True,
        )

    def without_dependencies(self) -> ObjectFrameStore:
        """Return an ablated ObjectFrameStore with all frame-local dependencies removed."""
        new_poses = np.array(self._poses, copy=True)
        new_poses["dependencies_first"] = 0
        new_poses["dependencies_count"] = 0
        return ObjectFrameStore(
            frames=np.array(self._frames, copy=True),
            poses=new_poses,
            transitions=np.array(self._transitions, copy=True),
            emissions=np.array(self._emissions, copy=True),
            dependencies=np.empty(0, dtype=DEPENDENCY_DTYPE),
            concepts=self.concepts,
            paths=self.paths,
            actions=self.actions,
            features=self.features,
            path_aliases=self.path_aliases,
            merged_pose_groups=self.merged_pose_groups,
            read_only=True,
        )

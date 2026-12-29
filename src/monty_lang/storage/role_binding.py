"""Stage 3 Component A: Native mmap sparse permutation role binding.

Implements deterministic, versioned forward and inverse role permutation tables
(role_permutations.u16.mmap and role_inverse_permutations.u16.mmap) for
vector-symbolic compositional binding over binary SDRs:

- Within-role semantic similarity is preserved exactly:
  overlap(bind(r, x), bind(r, y)) == overlap(x, y)
- Cross-role overlap is decorrelated:
  E[overlap(bind(r, x), bind(q, y))] = |x| * |y| / D for r != q
- Unbinding recovers the full target filler plus sparse cross-talk, cleaned up
  via containment |x & u| / |x| rather than Jaccard.

Per Astra Section 5.5, SDR binding is a fast retrieval/index mechanism; exact
authoritative entity bindings live in monty_lang.storage.event_frames.
"""

from __future__ import annotations

import json
import zlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TypeVar

import numpy as np
import numpy.typing as npt

from monty_lang.storage.metadata import StorageCorruptionError, fsync_file
from monty_lang.storage.sidecar import MappedTables

ROLE_BINDING_VERSION = 1
DEFAULT_SDR_BITS = 65_536
DEFAULT_N_ROLES = 256
DEFAULT_SEED = 20260301

_FWD_FILE = "role_permutations.u16.mmap"
_INV_FILE = "role_inverse_permutations.u16.mmap"
_META_FILE = "role_binding.json"
_U16 = np.dtype("<u2")

K = TypeVar("K")


def _generate_permutations(
    sdr_bits: int, n_roles: int, seed: int
) -> tuple[npt.NDArray[np.uint16], npt.NDArray[np.uint16]]:
    if not 64 <= sdr_bits <= 65_536:
        raise ValueError(f"sdr_bits must be in [64, 65536], got {sdr_bits}")
    if not 1 <= n_roles <= 1024:
        raise ValueError(f"n_roles must be in [1, 1024], got {n_roles}")
    rng = np.random.default_rng(seed)
    fwd = np.empty((n_roles, sdr_bits), dtype=_U16)
    inv = np.empty((n_roles, sdr_bits), dtype=_U16)
    base = np.arange(sdr_bits, dtype=_U16)
    for r in range(n_roles):
        p = rng.permutation(base)
        fwd[r] = p
        inv[r, p] = base
    return fwd, inv


def _as_bits(active_bits: npt.ArrayLike, sdr_bits: int) -> npt.NDArray[np.uint16]:
    arr = np.asarray(active_bits, dtype=np.int64).ravel()
    if arr.size == 0:
        return np.empty(0, dtype=_U16)
    if arr.min() < 0 or arr.max() >= sdr_bits:
        raise ValueError(f"SDR bit indices must lie in [0, {sdr_bits - 1}]")
    return arr.astype(_U16, copy=False)


class RolePermutationTable(MappedTables):
    """Memory-mapped forward and inverse sparse permutation tables for SDR role binding."""

    _tables = ("permutations", "inverse_permutations")

    def __init__(
        self,
        permutations: npt.NDArray[np.uint16],
        inverse_permutations: npt.NDArray[np.uint16],
        *,
        seed: int = DEFAULT_SEED,
        directory: Path | None = None,
    ) -> None:
        if permutations.ndim != 2 or permutations.shape != inverse_permutations.shape:
            raise ValueError("Forward and inverse permutation tables must share 2D shape")
        self.permutations = permutations
        self.inverse_permutations = inverse_permutations
        self.n_roles, self.sdr_bits = int(permutations.shape[0]), int(permutations.shape[1])
        self.seed = int(seed)
        self.directory = directory
        self._mask_buf = np.zeros(self.sdr_bits, dtype=np.bool_)

    @classmethod
    def in_memory(
        cls,
        *,
        sdr_bits: int = DEFAULT_SDR_BITS,
        n_roles: int = DEFAULT_N_ROLES,
        seed: int = DEFAULT_SEED,
    ) -> RolePermutationTable:
        fwd, inv = _generate_permutations(sdr_bits, n_roles, seed)
        return cls(fwd, inv, seed=seed, directory=None)

    @classmethod
    def create(
        cls,
        directory: str | Path,
        *,
        sdr_bits: int = DEFAULT_SDR_BITS,
        n_roles: int = DEFAULT_N_ROLES,
        seed: int = DEFAULT_SEED,
    ) -> RolePermutationTable:
        """Deterministically generate and persist mmap permutation tables in directory."""
        cls.in_memory(sdr_bits=sdr_bits, n_roles=n_roles, seed=seed).save(directory)
        return cls.open(directory)

    def save(self, directory: str | Path) -> Path:
        """Write both tables and their manifest into directory."""
        self._require_open()
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)

        fwd_path = root / _FWD_FILE
        inv_path = root / _INV_FILE
        meta_path = root / _META_FILE

        fwd_bytes = np.ascontiguousarray(self.permutations, dtype=_U16).tobytes()
        inv_bytes = np.ascontiguousarray(self.inverse_permutations, dtype=_U16).tobytes()

        fwd_tmp = fwd_path.with_suffix(".tmp")
        inv_tmp = inv_path.with_suffix(".tmp")
        meta_tmp = meta_path.with_suffix(".tmp")

        fwd_tmp.write_bytes(fwd_bytes)
        fsync_file(fwd_tmp)
        inv_tmp.write_bytes(inv_bytes)
        fsync_file(inv_tmp)

        meta = {
            "format_version": ROLE_BINDING_VERSION,
            "sdr_bits": self.sdr_bits,
            "n_roles": self.n_roles,
            "seed": self.seed,
            "crc32_fwd": zlib.crc32(fwd_bytes) & 0xFFFFFFFF,
            "crc32_inv": zlib.crc32(inv_bytes) & 0xFFFFFFFF,
        }
        meta_tmp.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        fsync_file(meta_tmp)

        fwd_tmp.replace(fwd_path)
        inv_tmp.replace(inv_path)
        meta_tmp.replace(meta_path)
        return root

    @classmethod
    def open(cls, directory: str | Path, *, verify_crc: bool = False) -> RolePermutationTable:
        """Zero-copy read-only mmap open of persisted role permutation tables."""
        root = Path(directory)
        meta_path = root / _META_FILE
        fwd_path = root / _FWD_FILE
        inv_path = root / _INV_FILE
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            version = int(meta["format_version"])
            sdr_bits = int(meta["sdr_bits"])
            n_roles = int(meta["n_roles"])
            seed = int(meta["seed"])
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise StorageCorruptionError(
                f"Unreadable role binding manifest in {root}: {exc}"
            ) from exc
        if version != ROLE_BINDING_VERSION:
            raise StorageCorruptionError(f"Unsupported role binding version {version}")
        expected_bytes = n_roles * sdr_bits * _U16.itemsize
        for p, crc_key in ((fwd_path, "crc32_fwd"), (inv_path, "crc32_inv")):
            if not p.exists() or p.stat().st_size != expected_bytes:
                raise StorageCorruptionError(
                    f"Corrupt or missing permutation mmap {p} (expected {expected_bytes} bytes)"
                )
            if verify_crc and crc_key in meta:
                actual_crc = zlib.crc32(p.read_bytes()) & 0xFFFFFFFF
                if actual_crc != int(meta[crc_key]):
                    raise StorageCorruptionError(f"CRC32 mismatch on {p}")
        fwd = np.memmap(fwd_path, dtype=_U16, mode="r", shape=(n_roles, sdr_bits))
        inv = np.memmap(inv_path, dtype=_U16, mode="r", shape=(n_roles, sdr_bits))
        return cls(fwd, inv, seed=seed, directory=root)

    @classmethod
    def exists(cls, directory: str | Path) -> bool:
        root = Path(directory)
        return (
            (root / _META_FILE).exists()
            and (root / _FWD_FILE).exists()
            and (root / _INV_FILE).exists()
        )

    def _check_role(self, role_id: int) -> int:
        rid = int(role_id)
        if not 0 <= rid < self.n_roles:
            raise ValueError(f"role_id {rid} out of range [0, {self.n_roles - 1}]")
        return rid

    def bind(self, role_id: int, active_bits: npt.ArrayLike) -> npt.NDArray[np.uint16]:
        """Bind a sparse SDR to role_id and return sorted active bit indices."""
        rid = self._check_role(role_id)
        bits = _as_bits(active_bits, self.sdr_bits)
        if bits.size == 0:
            return bits
        out = np.asarray(self.permutations[rid, bits], dtype=_U16)
        out.sort()
        return out

    def unbind(self, role_id: int, bound_bits: npt.ArrayLike) -> npt.NDArray[np.uint16]:
        """Apply the inverse permutation for role_id and return sorted active bit indices."""
        rid = self._check_role(role_id)
        bits = _as_bits(bound_bits, self.sdr_bits)
        if bits.size == 0:
            return bits
        out = np.asarray(self.inverse_permutations[rid, bits], dtype=_U16)
        out.sort()
        return out

    def compose_event_sdr(
        self,
        role_fillers: Mapping[int, npt.ArrayLike] | Sequence[tuple[int, npt.ArrayLike]],
    ) -> npt.NDArray[np.uint16]:
        """Bind each role filler before taking the sparse SDR union."""
        items = role_fillers.items() if isinstance(role_fillers, Mapping) else role_fillers
        parts: list[npt.NDArray[np.uint16]] = []
        for role_id, bits in items:
            rid = self._check_role(role_id)
            arr = _as_bits(bits, self.sdr_bits)
            if arr.size > 0:
                parts.append(np.asarray(self.permutations[rid, arr], dtype=_U16))
        if not parts:
            return np.empty(0, dtype=_U16)
        return np.unique(np.concatenate(parts))

    @staticmethod
    def overlap(bits_a: npt.ArrayLike, bits_b: npt.ArrayLike) -> int:
        """Exact bit intersection count between two sparse SDRs."""
        a = np.asarray(bits_a, dtype=_U16).ravel()
        b = np.asarray(bits_b, dtype=_U16).ravel()
        if a.size == 0 or b.size == 0:
            return 0
        return int(np.intersect1d(a, b, assume_unique=False).size)

    @staticmethod
    def containment(candidate_bits: npt.ArrayLike, unbound_bits: npt.ArrayLike) -> float:
        """Containment similarity |candidate & unbound| / |candidate|."""
        cand = np.asarray(candidate_bits, dtype=_U16).ravel()
        if cand.size == 0:
            return 0.0
        ub = np.asarray(unbound_bits, dtype=_U16).ravel()
        if ub.size == 0:
            return 0.0
        return float(np.intersect1d(cand, ub, assume_unique=False).size) / float(cand.size)

    def retrieve_role(
        self,
        event_bits: npt.ArrayLike,
        role_id: int,
        candidates: Mapping[K, npt.ArrayLike],
        *,
        top_k: int = 5,
        min_containment: float = 0.0,
    ) -> list[tuple[K, float]]:
        """Unbind role_id from event_bits and rank candidates by containment."""
        if not candidates or top_k <= 0:
            return []
        unbound = self.unbind(role_id, event_bits)
        if unbound.size == 0:
            return []
        mask = self._mask_buf
        mask[unbound] = True
        scored: list[tuple[K, float]] = []
        try:
            for key, cand in candidates.items():
                c_arr = np.asarray(cand, dtype=_U16).ravel()
                if c_arr.size == 0:
                    continue
                score = float(np.count_nonzero(mask[c_arr])) / float(c_arr.size)
                if score >= min_containment:
                    scored.append((key, score))
        finally:
            mask[unbound] = False
        scored.sort(key=lambda pair: (-pair[1], str(pair[0])))
        return scored[:top_k]

    def retrieve_role_matrix(
        self,
        event_bits: npt.ArrayLike,
        role_id: int,
        candidate_ids: Sequence[K],
        candidate_matrix: npt.NDArray[np.uint16],
        *,
        top_k: int = 5,
        min_containment: float = 0.0,
    ) -> list[tuple[K, float]]:
        """Vectorized containment cleanup over a 2D (N, k) uint16 SDR matrix."""
        n = int(candidate_matrix.shape[0])
        if n == 0 or top_k <= 0:
            return []
        k_bits = int(candidate_matrix.shape[1])
        if k_bits == 0:
            return []
        unbound = self.unbind(role_id, event_bits)
        if unbound.size == 0:
            return []
        mask = self._mask_buf
        mask[unbound] = True
        try:
            hits = mask[candidate_matrix].sum(axis=1)
        finally:
            mask[unbound] = False
        scores = hits.astype(np.float64) / float(k_bits)
        k_pick = min(top_k, n)
        if k_pick < n:
            idx = np.argpartition(scores, -k_pick)[-k_pick:]
            idx = idx[np.argsort(-scores[idx])]
        else:
            idx = np.argsort(-scores)
        out: list[tuple[K, float]] = []
        for i in idx:
            sc = float(scores[int(i)])
            if sc >= min_containment:
                out.append((candidate_ids[int(i)], sc))
        return out

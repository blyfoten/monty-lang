"""Memory-mapped quantized embeddings (float16 and symmetric per-row int8).

Rows are L2-normalized before quantization. Each row keeps a ``scale`` that puts the stored
codes back on the unit sphere, and its original ``norm`` for dot products. Files are written
sequentially in bounded memory and opened read-only through ``np.memmap``.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, NamedTuple

import numpy as np
import numpy.typing as npt

from monty_lang.storage.metadata import (
    QuantizationMode,
    StorageCorruptionError,
    fsync_file,
)

SimilarityMetric = Literal["cosine", "dot"]
RowFilter = Callable[[npt.NDArray[np.int64]], npt.NDArray[np.bool_]]

CODE_DTYPES: dict[str, np.dtype[Any]] = {"int8": np.dtype("<i1"), "float16": np.dtype("<f2")}
_NORM_EPS = 1e-12


class QuantizedRows(NamedTuple):
    """``codes * scales[:, None]`` are unit vectors; zero vectors have scale and norm 0."""

    codes: npt.NDArray[Any]
    scales: npt.NDArray[np.float32]
    norms: npt.NDArray[np.float32]


def validate_vector(
    vec: npt.ArrayLike, expected_dim: int, *, name: str = "vector"
) -> npt.NDArray[np.float32]:
    """Return ``vec`` as finite float32 of shape ``(expected_dim,)`` or raise ``ValueError``."""
    arr = np.asarray(vec)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape {arr.shape}.")
    return validate_matrix(arr[None, :], expected_dim, name=name)[0]


def validate_matrix(
    mat: npt.ArrayLike, expected_dim: int, *, name: str = "vectors"
) -> npt.NDArray[np.float32]:
    """Return ``mat`` as finite float32 of shape ``(N, expected_dim)`` or raise ``ValueError``."""
    with np.errstate(over="ignore"):  # float64 values beyond float32 become inf, rejected below
        arr = np.ascontiguousarray(mat, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2D (N, D), got shape {arr.shape}.")
    if arr.shape[1] != expected_dim:
        raise ValueError(f"{name} dimension mismatch: expected {expected_dim}, got {arr.shape[1]}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or Inf values.")
    return arr


def normalize_rows(
    mat: npt.NDArray[np.float32],
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """Return ``(unit_rows, norms)``; zero rows stay zero."""
    wide = mat.astype(np.float64)
    norms = np.linalg.norm(wide, axis=1)
    norms[norms <= _NORM_EPS] = 0.0
    unit = wide / np.where(norms > 0.0, norms, 1.0)[:, None]
    unit[norms == 0.0] = 0.0
    return unit.astype(np.float32), norms.astype(np.float32)


def quantize(mat: npt.NDArray[np.float32], mode: QuantizationMode) -> QuantizedRows:
    """Quantize raw float32 rows to int8 (symmetric, per-row scale) or float16."""
    unit, norms = normalize_rows(mat)
    codes: npt.NDArray[Any]
    if mode == "int8":
        peak = np.max(np.abs(unit), axis=1, initial=0.0)
        steps = np.where(peak > 0.0, 127.0 / np.where(peak > 0.0, peak, 1.0), 0.0)
        codes = np.rint(unit * steps[:, None]).astype(np.int8)
    else:
        codes = unit.astype(np.float16)
    lengths = np.linalg.norm(codes.astype(np.float64), axis=1)
    scales = np.where(lengths > 0.0, 1.0 / np.where(lengths > 0.0, lengths, 1.0), 0.0)
    return QuantizedRows(codes, scales.astype(np.float32), norms)


def dequantize(codes: npt.NDArray[Any], scales: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """Return float32 unit rows from quantized codes."""
    return codes.astype(np.float32) * scales[:, None]


def top_k_rows(
    scores: npt.NDArray[np.float32], rows: npt.NDArray[np.int64], k: int
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float32]]:
    """Best ``k`` rows, ordered by score descending then row ascending."""
    if k < scores.size:
        part = np.argpartition(scores, -k)[-k:]
        scores, rows = scores[part], rows[part]
    order = np.lexsort((rows, -scores))
    return rows[order], scores[order]


def open_readonly_array(
    path: Path, dtype: np.dtype[Any], shape: tuple[int, ...]
) -> npt.NDArray[Any]:
    """Memory-map ``path``, failing loudly if its size does not match ``shape``.

    The mapping lives exactly as long as arrays that view it. It is never closed explicitly:
    unmapping while another thread still holds a view would crash the interpreter.
    """
    expected = int(np.prod(shape)) * dtype.itemsize
    try:
        actual = path.stat().st_size
    except OSError as exc:
        raise StorageCorruptionError(f"Missing segment file: '{path}'") from exc
    if actual != expected:
        raise StorageCorruptionError(
            f"Corrupt segment file '{path}': expected {expected} bytes, found {actual}."
        )
    if expected == 0:
        return np.empty(shape, dtype=dtype)
    return np.asarray(np.memmap(path, dtype=dtype, mode="r", shape=shape))


class QuantizedMemmapWriter:
    """Sequential writer for one set of quantized embedding files."""

    def __init__(self, directory: Path, *, dim: int, quantization: QuantizationMode) -> None:
        self.dim = dim
        self.quantization = quantization
        self.num_rows = 0
        self._paths = [
            directory / name for name in ("vectors.mmap", "scales.f32.mmap", "norms.f32.mmap")
        ]
        self._files = [p.open("wb") for p in self._paths]

    def append(self, rows: QuantizedRows) -> None:
        """Append already-quantized rows, so compaction never re-quantizes old data."""
        if rows.codes.shape != (rows.norms.size, self.dim) or rows.scales.shape != rows.norms.shape:
            raise ValueError(f"Inconsistent quantized batch: {rows.codes.shape}")
        dtypes = (CODE_DTYPES[self.quantization], np.dtype("<f4"), np.dtype("<f4"))
        for fh, arr, dtype in zip(self._files, rows, dtypes, strict=True):
            fh.write(np.ascontiguousarray(arr, dtype=dtype).tobytes())
        self.num_rows += int(rows.norms.size)

    def finalize(self) -> None:
        self.close()
        for path in self._paths:
            fsync_file(path)

    def close(self) -> None:
        for fh in self._files:
            fh.close()


class QuantizedEmbeddingMemmap:
    """Read-only quantized embeddings with exact and candidate-only scoring."""

    def __init__(
        self, directory: Path, *, num_rows: int, dim: int, quantization: QuantizationMode
    ) -> None:
        self.num_rows = num_rows
        self.dim = dim
        f32 = np.dtype("<f4")
        self.codes = open_readonly_array(
            directory / "vectors.mmap", CODE_DTYPES[quantization], (num_rows, dim)
        )
        self.scales = open_readonly_array(directory / "scales.f32.mmap", f32, (num_rows,))
        self.norms = open_readonly_array(directory / "norms.f32.mmap", f32, (num_rows,))

    def take(self, rows: npt.NDArray[np.int64] | slice) -> QuantizedRows:
        return QuantizedRows(self.codes[rows], self.scales[rows], self.norms[rows])

    def vectors(self, rows: npt.NDArray[np.int64]) -> npt.NDArray[np.float32]:
        """Dequantized unit vectors for ``rows``."""
        return dequantize(self.codes[rows], self.scales[rows])

    def score(
        self,
        unit_query: npt.NDArray[np.float32],
        rows: npt.NDArray[np.int64] | slice,
        *,
        metric: SimilarityMetric = "cosine",
    ) -> npt.NDArray[np.float32]:
        """Similarity of a unit query to ``rows``; ``dot`` restores the stored row norms."""
        scores = (self.codes[rows].astype(np.float32) @ unit_query) * self.scales[rows]
        if metric == "dot":
            return scores * self.norms[rows]
        return np.clip(scores, -1.0, 1.0)

    def search(
        self,
        unit_query: npt.NDArray[np.float32],
        *,
        top_k: int,
        metric: SimilarityMetric = "cosine",
        row_filter: RowFilter | None = None,
        chunk_rows: int = 16384,
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float32]]:
        """Exact top-k over every row, dequantizing one bounded chunk at a time."""
        best_rows = np.empty(0, dtype=np.int64)
        best_scores = np.empty(0, dtype=np.float32)
        for start in range(0, self.num_rows, chunk_rows):
            end = min(self.num_rows, start + chunk_rows)
            scores = self.score(unit_query, slice(start, end), metric=metric)
            rows = np.arange(start, end, dtype=np.int64)
            if row_filter is not None:
                keep = row_filter(rows)
                rows, scores = rows[keep], scores[keep]
            best_rows, best_scores = top_k_rows(
                np.concatenate([best_scores, scores]), np.concatenate([best_rows, rows]), top_k
            )
        return best_rows, best_scores

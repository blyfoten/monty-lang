"""65,536-bit sparse SDRs with a memory-mapped inverted index.

An SDR has ``k = 64`` active bits, one per band. Each band is a SimHash bucket: ten orthonormal
hyperplanes pick one of 1,024 bits, so 64 bands x 1,024 bits = 65,536 bits, which fits ``uint16``.
Similar vectors share many bits, and a posting list holds only about ``N / 1024`` rows.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import numpy.typing as npt
from scipy import sparse

from monty_lang.storage.quantized_memmap import RowFilter, open_readonly_array

_ROWS_DTYPE = np.dtype("<i4")
_BITS_DTYPE = np.dtype("<u2")
_OFFSETS_DTYPE = np.dtype("<i8")


class SDR65kEncoder:
    """Deterministic banded-SimHash encoder from dense unit vectors to sparse SDRs."""

    def __init__(
        self, *, dim: int, sdr_bits: int = 65536, sdr_k: int = 64, seed: int = 42
    ) -> None:
        buckets = sdr_bits // sdr_k if sdr_k > 0 else 0
        if (
            not 64 <= sdr_bits <= 65536
            or buckets < 2
            or buckets * sdr_k != sdr_bits
            or buckets & (buckets - 1)
        ):
            raise ValueError(
                f"sdr_bits ({sdr_bits}) must be <= 65536 and sdr_k ({sdr_k}) times a power of two."
            )
        self.dim = dim
        self.sdr_bits = sdr_bits
        self.sdr_k = sdr_k
        self.planes_per_band = buckets.bit_length() - 1

        digest = hashlib.blake2b(
            f"sdr_simhash:{seed}:{dim}:{sdr_bits}:{sdr_k}".encode(), digest_size=8
        ).digest()
        rng = np.random.default_rng(int.from_bytes(digest, "little"))
        bands = []
        for _ in range(sdr_k):
            raw = rng.standard_normal((dim, self.planes_per_band))
            bands.append(np.linalg.qr(raw)[0] if dim >= self.planes_per_band else raw)
        self._planes = np.concatenate(bands, axis=1).astype(np.float32)
        self._weights = 1 << np.arange(self.planes_per_band, dtype=np.int32)
        self._offsets = np.arange(sdr_k, dtype=np.int32) * buckets

    def _project(self, unit: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
        return (unit @ self._planes).reshape(-1, self.sdr_k, self.planes_per_band)

    def encode(
        self, unit: npt.NDArray[np.float32]
    ) -> tuple[npt.NDArray[np.uint16], npt.NDArray[np.bool_]]:
        """Encode rows as ``(bits (N, k), valid (N,))``. Zero vectors are not valid."""
        codes = (self._project(unit) >= 0.0) @ self._weights
        return (codes + self._offsets).astype(np.uint16), np.any(unit != 0.0, axis=1)

    def encode_query(
        self, unit: npt.NDArray[np.float32], *, probes: int = 1
    ) -> npt.NDArray[np.int64]:
        """Bits to look up for one query.

        ``probes > 1`` also visits, in every band, the buckets reached by flipping the
        hyperplanes the query is closest to. That raises recall without changing stored SDRs.
        """
        if not np.any(unit):
            return np.empty(0, dtype=np.int64)
        proj = self._project(unit[None, :])[0]
        base = (proj >= 0.0) @ self._weights
        codes = [base]
        weakest = np.argsort(np.abs(proj), axis=1)
        for i in range(min(probes - 1, self.planes_per_band)):
            codes.append(base ^ self._weights[weakest[:, i]])
        return np.concatenate([c + self._offsets for c in codes]).astype(np.int64)


class SDRIndexBuilder:
    """Two-pass, bounded-memory builder: stream the bits, then scatter the posting lists."""

    def __init__(self, directory: Path, *, sdr_bits: int, sdr_k: int) -> None:
        self.directory = directory
        self.sdr_bits = sdr_bits
        self.sdr_k = sdr_k
        self.num_rows = 0
        self._counts = np.zeros(sdr_bits, dtype=np.int64)
        self._bits_f = (directory / "sdr_bits.u16.mmap").open("wb")
        self._valid_f = (directory / "sdr_valid.u8.mmap").open("wb")

    def append(self, bits: npt.NDArray[np.uint16], valid: npt.NDArray[np.bool_]) -> None:
        if bits.shape != (valid.size, self.sdr_k):
            raise ValueError(f"Expected SDR batch (N, {self.sdr_k}), got {bits.shape}.")
        self._bits_f.write(np.ascontiguousarray(bits, dtype=_BITS_DTYPE).tobytes())
        self._valid_f.write(np.ascontiguousarray(valid, dtype=np.uint8).tobytes())
        self._counts += np.bincount(bits[valid].reshape(-1), minlength=self.sdr_bits)
        self.num_rows += int(valid.size)

    def finalize(self, *, chunk_rows: int = 16384) -> int:
        """Write the CSR posting lists and return the total number of postings."""
        self.close()
        offsets = np.zeros(self.sdr_bits + 1, dtype=_OFFSETS_DTYPE)
        np.cumsum(self._counts, out=offsets[1:])
        total = int(offsets[-1])
        offsets.tofile(self.directory / "inv_offsets.i64.mmap")

        rows_path = self.directory / "inv_rows.i32.mmap"
        if total == 0:
            rows_path.touch()
        else:
            shape = (self.num_rows, self.sdr_k)
            bits = open_readonly_array(self.directory / "sdr_bits.u16.mmap", _BITS_DTYPE, shape)
            valid = open_readonly_array(
                self.directory / "sdr_valid.u8.mmap", np.dtype("u1"), (self.num_rows,)
            )
            inv_rows = np.memmap(rows_path, dtype=_ROWS_DTYPE, mode="w+", shape=(total,))
            cursors = offsets[:-1].copy()
            for start in range(0, self.num_rows, chunk_rows):
                keep = np.flatnonzero(valid[start : start + chunk_rows])
                flat_bits = bits[start : start + chunk_rows][keep].reshape(-1)
                flat_rows = np.repeat((keep + start).astype(np.int32), self.sdr_k)
                # A stable sort keeps rows ascending inside every posting list.
                order = np.argsort(flat_bits, kind="stable")
                sorted_bits = flat_bits[order]
                counts = np.bincount(sorted_bits, minlength=self.sdr_bits)
                run_starts = np.cumsum(counts) - counts
                rank_in_run = np.arange(sorted_bits.size) - run_starts[sorted_bits]
                inv_rows[cursors[sorted_bits] + rank_in_run] = flat_rows[order]
                cursors += counts
            inv_rows.flush()
            del inv_rows, bits, valid
        return total

    def close(self) -> None:
        self._bits_f.close()
        self._valid_f.close()


class MmapSDRIndex:
    """Read-only inverted index returning the rows that share the most bits with a query."""

    def __init__(
        self, directory: Path, *, num_rows: int, total_postings: int, sdr_bits: int, sdr_k: int
    ) -> None:
        self.num_rows = num_rows
        self.total_postings = total_postings
        self.bits = open_readonly_array(
            directory / "sdr_bits.u16.mmap", _BITS_DTYPE, (num_rows, sdr_k)
        )
        self.valid = open_readonly_array(
            directory / "sdr_valid.u8.mmap", np.dtype("u1"), (num_rows,)
        )
        self._offsets = open_readonly_array(
            directory / "inv_offsets.i64.mmap", _OFFSETS_DTYPE, (sdr_bits + 1,)
        )
        self._rows = open_readonly_array(
            directory / "inv_rows.i32.mmap", _ROWS_DTYPE, (total_postings,)
        )

    def posting_list(self, bit: int) -> npt.NDArray[np.int32]:
        """Ascending row IDs whose SDR has ``bit`` active."""
        return self._rows[self._offsets[bit] : self._offsets[bit + 1]]

    def query(
        self,
        query_bits: npt.NDArray[np.int64],
        *,
        top_k: int,
        row_filter: RowFilter | None = None,
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
        """Return up to ``top_k`` ``(rows, shared_bit_counts)``, best overlap first."""
        if top_k <= 0 or self.num_rows == 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
        # The hit counts are a sparse matrix-vector product: one column per looked-up bit, holding
        # its posting list. A row has one bit per band, so a count never exceeds sdr_k (64) and
        # fits a byte, and scanning a million bytes costs far less than sorting the hits.
        starts, ends = self._offsets[query_bits], self._offsets[query_bits + 1]
        hits = np.concatenate(
            [self._rows[lo:hi] for lo, hi in zip(starts.tolist(), ends.tolist(), strict=True)]
            or [np.empty(0, dtype=np.int32)]
        )
        columns = np.concatenate([[0], np.cumsum(ends - starts)]).astype(np.int32)
        lookup = sparse.csc_array(
            (np.ones(hits.size, dtype=np.uint8), hits, columns),
            shape=(self.num_rows, query_bits.size),
        )
        counter = lookup @ np.ones(query_bits.size, dtype=np.uint8)
        rows, counts = self._best(counter, top_k, row_filter)
        if top_k < rows.size:
            # Everything above the cutoff count, then the lowest row IDs at the cutoff itself.
            part = np.argpartition(counts, -top_k)[-top_k:]
            cutoff = counts[part].min()
            above, ties = np.flatnonzero(counts > cutoff), np.flatnonzero(counts == cutoff)
            part = np.concatenate([above, ties[: top_k - above.size]])
            rows, counts = rows[part], counts[part]
        order = np.lexsort((rows, -counts))
        return rows[order], counts[order]

    @staticmethod
    def _best(
        counter: npt.NDArray[np.uint8], top_k: int, row_filter: RowFilter | None
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
        """Rows with the highest counts: at least ``top_k`` of them unless fewer match at all.

        Most hits share a bit or two by chance, so start high and lower the bar only as needed.
        """
        for least in (12, 6, 4, 3, 2, 1):
            enough = counter >= least
            if least > 1 and np.count_nonzero(enough) < top_k:
                continue
            rows = np.flatnonzero(enough)
            if row_filter is not None:
                rows = rows[row_filter(rows)]
            if rows.size >= top_k:
                break
        return rows, counter[rows].astype(np.int64)

"""Immutable base segments: vectors, SDR index, symbols, signed synapses, and traces.

A row key packs ``concept_id << 8 | role_code``. Rows are stored in ascending key order, so
finding a concept's rows is a binary search over a memory-mapped array. Everything else is indexed
directly by the dense ``int32`` concept ID.
"""

from __future__ import annotations

import json
import zlib
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from monty_lang.storage.metadata import (
    EncoderMetadata,
    StorageCorruptionError,
    fsync_file,
)
from monty_lang.storage.quantized_memmap import (
    QuantizedEmbeddingMemmap,
    QuantizedMemmapWriter,
    QuantizedRows,
    open_readonly_array,
)
from monty_lang.storage.sdr_index import MmapSDRIndex, SDRIndexBuilder
from monty_lang.storage.symbols import SymbolTable
from monty_lang.storage.synapses import SynapseBase
from monty_lang.storage.traces import TraceTable
from monty_lang.storage.typed_synapses import TypedSynapseBase

ROLE_BITS = 8
MAX_ROLES = 1 << ROLE_BITS
_KEYS_FILE = "keys.i64.mmap"
_META_FILE = "segment.json"


def make_key(concept_id: int, role_code: int) -> int:
    return (concept_id << ROLE_BITS) | role_code


class NodeColumns(NamedTuple):
    """Per-concept scalars, indexed by concept ID. ``family`` and ``kind`` are tag IDs."""

    family: npt.NDArray[np.int32]
    kind: npt.NDArray[np.int32]
    flags: npt.NDArray[np.uint8]

    @classmethod
    def empty(cls) -> NodeColumns:
        return cls(np.empty(0, "<i4"), np.empty(0, "<i4"), np.empty(0, "u1"))


NODE_FILES = (("family.i32.mmap", "<i4"), ("kind.i32.mmap", "<i4"), ("flags.u8.mmap", "u1"))


class Cortex(NamedTuple):
    """Everything of a segment that is not a vector."""

    labels: SymbolTable
    tags: SymbolTable
    aliases: SymbolTable
    alias_owner: npt.NDArray[np.int32]
    nodes: NodeColumns
    synapses: SynapseBase
    hierarchy: SynapseBase
    traces: TraceTable
    state: dict[str, Any]
    typed_synapses: TypedSynapseBase = TypedSynapseBase.empty()

    @classmethod
    def empty(cls) -> Cortex:
        return cls(
            SymbolTable.empty(), SymbolTable.empty(), SymbolTable.empty(), np.empty(0, "<i4"),
            NodeColumns.empty(), SynapseBase.empty(), SynapseBase.empty(), TraceTable.empty(), {},
            TypedSynapseBase.empty(),
        )


def file_crc32(path: Path) -> int:
    crc = 0
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            crc = zlib.crc32(chunk, crc)
    return crc


class SegmentWriter:
    """Streams rows in ascending key order into a new segment directory."""

    def __init__(self, directory: Path, encoder: EncoderMetadata) -> None:
        directory.mkdir(parents=True)
        self.directory = directory
        self.encoder = encoder
        self.num_rows = 0
        self._last_key = -1
        self._keys_f = (directory / _KEYS_FILE).open("wb")
        self._vectors = QuantizedMemmapWriter(
            directory, dim=encoder.embedding_dim, quantization=encoder.quantization
        )
        self._sdrs = SDRIndexBuilder(directory, sdr_bits=encoder.sdr_bits, sdr_k=encoder.sdr_k)

    def append(
        self,
        keys: npt.NDArray[np.int64],
        rows: QuantizedRows,
        bits: npt.NDArray[np.uint16],
        valid: npt.NDArray[np.bool_],
    ) -> None:
        if keys.size == 0:
            return
        if int(keys[0]) <= self._last_key or np.any(np.diff(keys) <= 0):
            raise ValueError("Segment keys must be strictly ascending.")
        self._keys_f.write(np.ascontiguousarray(keys, dtype="<i8").tobytes())
        self._vectors.append(rows)
        self._sdrs.append(bits, valid)
        self._last_key = int(keys[-1])
        self.num_rows += int(keys.size)

    def finalize(self, sizes: dict[str, int], state: dict[str, Any], *, sync: bool) -> None:
        """Build the index and describe the segment. The other tables must already be written."""
        self._keys_f.close()
        self._vectors.close()
        postings = self._sdrs.finalize()
        meta = {
            "num_rows": self.num_rows,
            "sizes": sizes,
            "state": state,
            "total_postings": postings,
            "encoder": self.encoder.to_dict(),
            "crc32": {p.name: file_crc32(p) for p in sorted(self.directory.glob("*.mmap"))},
        }
        meta_path = self.directory / _META_FILE
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
        if sync:
            for path in (*self.directory.iterdir(), self.directory):
                fsync_file(path)

    def close(self) -> None:
        self._keys_f.close()
        self._vectors.close()
        self._sdrs.close()


class Segment:
    """One open immutable segment. Opening maps files without reading their contents."""

    def __init__(self, directory: Path, encoder: EncoderMetadata) -> None:
        self.directory = directory
        try:
            self._meta = json.loads((directory / _META_FILE).read_text(encoding="utf-8"))
            self.num_rows = int(self._meta["num_rows"])
            postings = int(self._meta["total_postings"])
            stored = EncoderMetadata.from_dict(self._meta["encoder"])
            sizes = {k: int(v) for k, v in self._meta["sizes"].items()}
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise StorageCorruptionError(f"Unreadable segment '{directory}': {exc}") from exc
        if stored != encoder:
            raise StorageCorruptionError(f"Segment '{directory}' belongs to a different store.")
        self.keys = open_readonly_array(
            directory / _KEYS_FILE, np.dtype("<i8"), (self.num_rows,)
        )
        self.vectors = QuantizedEmbeddingMemmap(
            directory,
            num_rows=self.num_rows,
            dim=encoder.embedding_dim,
            quantization=encoder.quantization,
        )
        self.sdrs = MmapSDRIndex(
            directory,
            num_rows=self.num_rows,
            total_postings=postings,
            sdr_bits=encoder.sdr_bits,
            sdr_k=encoder.sdr_k,
        )
        self.cortex = self._open_cortex(directory, sizes)

    def _open_cortex(self, directory: Path, sizes: dict[str, int]) -> Cortex:
        nodes = sizes["labels"]
        tables = {
            stem: SymbolTable.open(directory, stem, sizes[stem], sizes[f"{stem}_live"])
            for stem in ("labels", "tags", "aliases")
        }
        return Cortex(
            **tables,
            alias_owner=open_readonly_array(
                directory / "aliases_owner.i32.mmap", np.dtype("<i4"), (sizes["aliases"],)
            ),
            nodes=NodeColumns(*(
                open_readonly_array(directory / name, np.dtype(dtype), (nodes,))
                for name, dtype in NODE_FILES
            )),
            synapses=SynapseBase.open(directory, "synapses", nodes, sizes["synapses"]),
            hierarchy=SynapseBase.open(directory, "hierarchy", nodes, sizes["hierarchy"]),
            traces=TraceTable.open(directory, sizes["traces"]),
            state=self._meta["state"],
            typed_synapses=(
                TypedSynapseBase.open(
                    directory,
                    "typed",
                    nodes,
                    sizes["typed_groups_out"],
                    sizes["typed_groups_in"],
                    sizes["typed_synapses"],
                )
                if "typed_synapses" in sizes
                else TypedSynapseBase.empty()
            ),
        )

    def rows_for_keys(self, keys: npt.NDArray[np.int64]) -> npt.NDArray[np.int64]:
        """Row of each key, omitting keys this segment does not contain."""
        pos = np.searchsorted(self.keys, keys)
        inside = pos < self.num_rows
        pos, keys = pos[inside], keys[inside]
        return pos[self.keys[pos] == keys]

    def rows_for_concept(self, concept_id: int) -> npt.NDArray[np.int64]:
        lo, hi = np.searchsorted(
            self.keys, [make_key(concept_id, 0), make_key(concept_id + 1, 0)]
        )
        return np.arange(lo, hi, dtype=np.int64)

    def verify(self) -> None:
        """Re-read every file and compare checksums (slow; not done on open)."""
        for name, expected in self._meta["crc32"].items():
            if file_crc32(self.directory / name) != expected:
                raise StorageCorruptionError(f"Checksum mismatch in '{self.directory / name}'.")

    @property
    def disk_bytes(self) -> int:
        return sum(p.stat().st_size for p in self.directory.iterdir())

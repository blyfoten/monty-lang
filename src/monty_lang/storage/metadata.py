"""Vector-space identity and exceptions for the scalable cortical store."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from monty_lang.llm_bridge.config import LLMBridgeConfig

QuantizationMode = Literal["int8", "float16"]

SCHEMA_VERSION = 1

# Vertex AI and the Gemini API serve the same embedding models, so their vectors are comparable.
_BACKEND_SPACES = {"vertex": "genai", "gemini": "genai", "local_sdr": "local"}


class StorageError(RuntimeError):
    """Base error for scalable cortical storage failures."""


class StoreLockedError(StorageError):
    """Raised when another handle already has the store open for writing."""


class StorageCorruptionError(StorageError):
    """Raised when on-disk metadata or segment files are structurally corrupt."""


class IncompatibleVectorSpaceError(ValueError):
    """Raised when vectors from a different encoder would be mixed into a store."""


def fsync_file(path: Path) -> None:
    """Flush ``path`` (file or directory) to stable storage."""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@dataclass(frozen=True)
class EncoderMetadata:
    """Immutable description of the embedding and SDR coordinate space of one store."""

    backend: str = "local"
    embedding_model: str = "word_sdr_semantic_folding"
    embedding_dim: int = 256
    encoder_seed: int = 42
    quantization: QuantizationMode = "int8"
    sdr_bits: int = 65536
    sdr_k: int = 64
    sdr_seed: int = 42

    def __post_init__(self) -> None:
        if not self.backend.strip() or not self.embedding_model.strip():
            raise ValueError("backend and embedding_model must be non-empty.")
        if self.embedding_dim <= 0:
            raise ValueError(f"embedding_dim must be > 0, got {self.embedding_dim}")
        if self.quantization not in ("int8", "float16"):
            raise ValueError(
                f"Unsupported quantization {self.quantization!r}; use 'int8' or 'float16'."
            )

    @classmethod
    def from_bridge_config(
        cls, cfg: LLMBridgeConfig, *, quantization: QuantizationMode = "int8"
    ) -> EncoderMetadata:
        """Describe the space that ``cfg``'s encoder embeds into."""
        return cls(
            backend=cfg.backend,
            embedding_model=cfg.embedding_model,
            embedding_dim=cfg.embedding_dim,
            encoder_seed=cfg.seed,
            quantization=quantization,
        )

    def _space(self) -> dict[str, Any]:
        backend = _BACKEND_SPACES.get(self.backend, self.backend)
        space: dict[str, Any] = {
            "backend": backend,
            "embedding_model": self.embedding_model,
            "embedding_dim": self.embedding_dim,
        }
        # Only the in-process encoders derive their feature hashes from the seed.
        if backend in ("local", "mock"):
            space["encoder_seed"] = self.encoder_seed
        return space

    def require_same_space(self, other: EncoderMetadata) -> None:
        """Raise unless vectors embedded under ``other`` are comparable with this store's."""
        mine, theirs = self._space(), other._space()
        diffs = [
            f"{k}: store={mine.get(k)!r} vs active={theirs.get(k)!r}"
            for k in sorted(mine.keys() | theirs.keys())
            if mine.get(k) != theirs.get(k)
        ]
        if diffs:
            raise IncompatibleVectorSpaceError(
                "Store vectors are not comparable with the active encoder ("
                + "; ".join(diffs)
                + "). Use the encoder that built the store, or re-ingest the corpus."
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EncoderMetadata:
        try:
            return cls(**data)
        except (TypeError, ValueError) as exc:
            raise StorageCorruptionError(f"Invalid encoder metadata: {exc}") from exc

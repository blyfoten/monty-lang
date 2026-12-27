"""Language Sensor Modules translating linguistic observations into Monty CMP Messages."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from tbp.monty.cmp import Message
from tbp.monty.geometry import SurfacePoseVectors

from monty_lang.llm_bridge.client import LLMBridge
from monty_lang.llm_bridge.projection import (
    SemanticPoint,
    SemanticReferenceFrameProjector,
)


@dataclass
class LanguageObservation:
    """Raw linguistic observation emitted by a language environment."""

    text: str
    action_taken: str = "init"
    relation_tag: str = "root"
    explicit_location: npt.NDArray[np.float64] | None = None
    confidence: float = 1.0


def _relation_to_scalar(tag: str) -> float:
    """Deterministic compact scalar encoding for a discourse/semantic relation tag."""
    digest = hashlib.blake2b(tag.encode("utf-8"), digest_size=4).digest()
    val = int.from_bytes(digest, "little") / float(2**32)
    return float(val)


def _sdr_to_band_summary(sdr: npt.NDArray[np.float64], n_bands: int = 4) -> npt.NDArray[np.float64]:
    """Compress a binary SDR into ``n_bands`` density channels for EvidenceGraphLM."""
    chunks = np.array_split(sdr, n_bands)
    return np.array([float(np.mean(c)) for c in chunks], dtype=np.float64)


class LanguageSensorModule:
    """Converts text observations into ``tbp.monty.cmp.Message`` packets.

    Maintains episode-local semantic trajectory state so successive steps produce
    meaningful relative 3D displacements and right-handed ``pose_vectors`` for
    Monty's ``EvidenceGraphLM``.
    """

    def __init__(
        self,
        sensor_module_id: str,
        bridge: LLMBridge,
        projector: SemanticReferenceFrameProjector | None = None,
        *,
        feature_dim: int = 12,
        sdr_bands: int = 4,
    ) -> None:
        self.sensor_module_id = sensor_module_id
        self.bridge = bridge
        self.feature_dim = feature_dim
        self.sdr_bands = sdr_bands
        self.projector = projector or SemanticReferenceFrameProjector(
            input_dim=bridge.config.embedding_dim,
            feature_dim=feature_dim,
            seed=bridge.config.seed,
        )
        self._prev_location: npt.NDArray[np.float64] | None = None
        self._last_point: SemanticPoint | None = None

    def reset(self) -> None:
        """Reset episode-local sensory state."""
        self._prev_location = None
        self._last_point = None

    @property
    def last_point(self) -> SemanticPoint | None:
        return self._last_point

    def default_tolerances(
        self,
        *,
        semantic_tol: float = 0.38,
        sdr_tol: float = 0.35,
        relation_tol: float = 0.15,
    ) -> dict[str, object]:
        """Feature tolerances matching the exact non-morphological features emitted."""
        return {
            "semantic_vec": np.full(self.feature_dim, semantic_tol, dtype=np.float64),
            "sdr_bands": np.full(self.sdr_bands, sdr_tol, dtype=np.float64),
            "relation_code": float(relation_tol),
        }

    def default_feature_weights(
        self,
        *,
        semantic_weight: float = 4.0,
        sdr_weight: float = 1.5,
        relation_weight: float = 0.5,
    ) -> dict[str, object]:
        """Feature weights matching the emitted non-morphological features."""
        return {
            "semantic_vec": np.full(self.feature_dim, semantic_weight, dtype=np.float64),
            "sdr_bands": np.full(self.sdr_bands, sdr_weight, dtype=np.float64),
            "relation_code": float(relation_weight),
        }

    def step(self, observation: LanguageObservation) -> Message:
        """Embed, project, and package a linguistic observation into a Monty CMP Message."""
        emb = self.bridge.embed([observation.text])[0]
        point = self.projector.project(
            emb,
            prev_location=self._prev_location,
            explicit_location=observation.explicit_location,
        )
        self._prev_location = point.location.copy()
        self._last_point = point

        morphological_features = {
            "pose_vectors": SurfacePoseVectors(point.pose_vectors),
            "pose_fully_defined": True,
            "on_object": 1,
        }
        non_morphological_features = {
            "semantic_vec": point.semantic_features,
            "sdr_bands": _sdr_to_band_summary(point.sdr, n_bands=self.sdr_bands),
            "relation_code": _relation_to_scalar(observation.relation_tag),
        }

        return Message(
            location=point.location,
            morphological_features=morphological_features,
            non_morphological_features=non_morphological_features,
            confidence=float(np.clip(observation.confidence, 0.0, 1.0)),
            pass_message=True,
            sender_id=self.sensor_module_id,
            sender_type="SM",
            process_features_in_lm=True,
        )

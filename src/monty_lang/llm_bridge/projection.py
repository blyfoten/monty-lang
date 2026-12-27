"""Projects high-dimensional LLM embeddings into Monty 3D reference frames and features.

Monty's Cortical Messaging Protocol (CMP) expects:
  - ``location``: 3D float64 coordinate in a reference frame
  - ``morphological_features``: ``pose_vectors`` of shape (3, 3) (right-handed SO(3)
    basis) + ``pose_fully_defined`` (bool) + ``on_object`` (int)
  - ``non_morphological_features``: dict of pose-invariant feature arrays/scalars

This projector turns text embeddings into:
  1. A stable 3D semantic coordinate (using either anchored conceptual axes or an
     orthonormal random projection).
  2. A right-handed 3x3 orientation frame derived from semantic movement / discourse
     direction (so Monty can match rotated/translated structural trajectories).
  3. Compact semantic feature channels + a sparse k-Winner-Take-All (k-WTA) SDR
     summary for Monty's ``EvidenceGraphLM`` feature tolerances.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt


def _safe_normalize(vec: npt.NDArray[np.float64], fallback: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    norm = float(np.linalg.norm(vec))
    if norm < 1e-8:
        return fallback.copy()
    return vec / norm


def build_pose_vectors(
    displacement: npt.NDArray[np.float64] | None,
    secondary_hint: npt.NDArray[np.float64] | None = None,
) -> npt.NDArray[np.float64]:
    """Build a right-handed 3x3 orthonormal pose matrix (rows = basis vectors).

    Monty's CMP expects ``pose_vectors`` of shape ``(3, 3)`` where row 0 is the
    primary direction (analogous to surface normal) and rows 1-2 are orthogonal
    curvature / tangent directions.
    """
    if displacement is None or float(np.linalg.norm(displacement)) < 1e-8:
        return np.eye(3, dtype=np.float64)

    e1 = _safe_normalize(displacement, np.array([1.0, 0.0, 0.0], dtype=np.float64))

    if secondary_hint is not None and float(np.linalg.norm(secondary_hint)) >= 1e-8:
        ref = _safe_normalize(secondary_hint, np.array([0.0, 1.0, 0.0], dtype=np.float64))
    else:
        ref = (
            np.array([0.0, 1.0, 0.0], dtype=np.float64)
            if abs(float(e1[1])) < 0.9
            else np.array([0.0, 0.0, 1.0], dtype=np.float64)
        )

    # Gram-Schmidt orthogonalization
    e2 = ref - float(np.dot(ref, e1)) * e1
    if float(np.linalg.norm(e2)) < 1e-6:
        alt = (
            np.array([0.0, 0.0, 1.0], dtype=np.float64)
            if abs(float(e1[2])) < 0.9
            else np.array([1.0, 0.0, 0.0], dtype=np.float64)
        )
        e2 = alt - float(np.dot(alt, e1)) * e1
    e2 = _safe_normalize(e2, np.array([0.0, 1.0, 0.0], dtype=np.float64))

    e3 = np.cross(e1, e2)
    e3 = _safe_normalize(e3, np.array([0.0, 0.0, 1.0], dtype=np.float64))

    return np.vstack([e1, e2, e3]).astype(np.float64)


def compute_kwta_sdr(
    embedding: npt.NDArray[np.float64],
    sdr_size: int = 32,
    k_active: int = 6,
    projection: npt.NDArray[np.float64] | None = None,
) -> npt.NDArray[np.float64]:
    """Compute a binary k-Winner-Take-All Sparse Distributed Representation (SDR)."""
    if projection is not None:
        scores = embedding @ projection
    else:
        scores = embedding[:sdr_size]
    sdr = np.zeros(len(scores), dtype=np.float64)
    k = min(k_active, len(scores))
    top_idx = np.argpartition(scores, -k)[-k:]
    sdr[top_idx] = 1.0
    return sdr


@dataclass
class SemanticPoint:
    """Projected linguistic observation ready for Monty's SensorModule."""

    location: npt.NDArray[np.float64]  # (3,)
    pose_vectors: npt.NDArray[np.float64]  # (3, 3)
    semantic_features: npt.NDArray[np.float64]  # (feature_dim,)
    sdr: npt.NDArray[np.float64]  # (sdr_size,)


class SemanticReferenceFrameProjector:
    """Maps LLM embeddings into Monty-compatible 3D locations, poses, and features.

    Supports either:
      - Fixed orthonormal random projection (default, fast, preserves distances via JL).
      - Interpretable conceptual anchor axes fitted via ``fit_anchor_axes``.
    """

    def __init__(
        self,
        input_dim: int = 64,
        feature_dim: int = 6,
        sdr_size: int = 32,
        sdr_k: int = 6,
        spatial_scale: float = 0.05,
        seed: int = 42,
    ) -> None:
        self.input_dim = input_dim
        self.feature_dim = feature_dim
        self.sdr_size = sdr_size
        self.sdr_k = sdr_k
        self.spatial_scale = spatial_scale

        rng = np.random.default_rng(seed)
        # Orthonormal basis for 3D location + 3D secondary pose + feature_dim semantic signature
        total_out = 6 + feature_dim
        raw = rng.standard_normal((input_dim, max(total_out, input_dim)))
        q, _ = np.linalg.qr(raw)
        self._loc_basis: npt.NDArray[np.float64] = q[:, :3].astype(np.float64)
        self._pose_aux_basis: npt.NDArray[np.float64] = q[:, 3:6].astype(np.float64)
        self._feat_basis: npt.NDArray[np.float64] = q[:, 6 : 6 + feature_dim].astype(
            np.float64
        )
        self._sdr_basis: npt.NDArray[np.float64] = rng.standard_normal(
            (input_dim, sdr_size)
        ).astype(np.float64)

    def fit_anchor_axes(
        self,
        positive_poles: npt.NDArray[np.float64],
        negative_poles: npt.NDArray[np.float64],
    ) -> None:
        """Align the 3D coordinate frame with 3 interpretable conceptual pole pairs.

        Example pole pairs:
          - Axis 0: concrete/physical <-> abstract/theoretical
          - Axis 1: cause/origin      <-> effect/outcome
          - Axis 2: agent/actor       <-> object/target
        """
        if positive_poles.shape != (3, self.input_dim) or negative_poles.shape != (
            3,
            self.input_dim,
        ):
            raise ValueError(
                f"Expected pole arrays of shape (3, {self.input_dim}), "
                f"got {positive_poles.shape} and {negative_poles.shape}"
            )
        diffs = (positive_poles - negative_poles).T  # (input_dim, 3)
        q, _ = np.linalg.qr(diffs)
        self._loc_basis = q[:, :3].astype(np.float64)

    def project(
        self,
        embedding: npt.NDArray[np.float64],
        prev_location: npt.NDArray[np.float64] | None = None,
        explicit_location: npt.NDArray[np.float64] | None = None,
    ) -> SemanticPoint:
        """Project a single L2-normalized embedding to a Monty ``SemanticPoint``."""
        emb = np.asarray(embedding, dtype=np.float64).reshape(-1)
        if emb.shape[0] != self.input_dim:
            if emb.shape[0] > self.input_dim:
                emb = emb[: self.input_dim]
            else:
                emb = np.pad(emb, (0, self.input_dim - emb.shape[0]))
        norm = float(np.linalg.norm(emb))
        if norm > 1e-8:
            emb = emb / norm

        if explicit_location is not None:
            location = np.asarray(explicit_location, dtype=np.float64).reshape(3)
            # Align pose_vectors with the conceptual reference frame's axes so
            # Monty's path integration maps relative semantic displacements
            # accurately across paraphrases (semantic content lives in features).
            pose_vectors = np.eye(3, dtype=np.float64)
        else:
            location = (emb @ self._loc_basis) * self.spatial_scale
            primary_dir = emb @ self._loc_basis
            secondary_dir = emb @ self._pose_aux_basis
            pose_vectors = build_pose_vectors(primary_dir, secondary_hint=secondary_dir)
        del prev_location

        semantic_features = emb @ self._feat_basis
        # Normalize feature vector to unit sphere for stable Monty tolerance matching
        f_norm = float(np.linalg.norm(semantic_features))
        if f_norm > 1e-8:
            semantic_features = semantic_features / f_norm

        sdr = compute_kwta_sdr(
            emb, sdr_size=self.sdr_size, k_active=self.sdr_k, projection=self._sdr_basis
        )

        return SemanticPoint(
            location=location.astype(np.float64),
            pose_vectors=pose_vectors,
            semantic_features=semantic_features.astype(np.float64),
            sdr=sdr,
        )

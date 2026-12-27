"""Generalized N-Dimensional Relational Graph Learning Module (Monty-inspired).

Preserves every core Thousand Brains / Monty operating principle while removing
the rigid 3D millimeter voxel + SO(3) constraint that bottlenecks abstract language:

  1. **Typed Relational Reference Frames:** Each learned concept or proposition is
     stored as a graph of role-indexed nodes ``(role -> semantic_vec, sdr)`` plus
     directed relational displacement edges ``(prev_role -> curr_role -> delta_vec)``.
  2. **Orthogonal Role-Filler Binding (VSA):** Each semantic/grammatical role gets
     a fixed orthonormal transformation matrix ``R_role`` so ``R_agent @ v_wolf``
     is geometrically orthogonal to ``R_patient @ v_wolf`` — cleanly separating
     role-swapped propositions like "wolf chased rabbit" vs. "rabbit chased wolf".
  3. **Multi-Column Lateral Voting:** Multiple ``RelationalGraphLM`` columns view
     distinct orthogonal subspaces of the embedding/SDR space and exchange scaled
     ``[-1, 1]`` hypothesis votes at every step.
  4. **Active Goal-Directed Disambiguation:** Inspects the top-2 competing graphs
     and proposes the unvisited role/question maximizing expected feature divergence.
  5. **1-Shot Continual Learning:** Commits new concepts online into Long-Term
     Memory with zero backpropagation and zero retraining of existing concepts.
"""

from __future__ import annotations

import hashlib
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from monty_lang.learning.cognitive_roles import resolve_role_for_ltm
from monty_lang.learning.language_agent import HypothesisSnapshot, _softmax_entropy
from monty_lang.llm_bridge.client import LLMBridge
from monty_lang.llm_bridge.projection import compute_kwta_sdr


def _unit(v: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    n = float(np.linalg.norm(v))
    return (v / n) if n > 1e-8 else v


def _role_orthogonal_matrix(role: str, dim: int, seed: int) -> npt.NDArray[np.float64]:
    """Deterministic orthonormal role-binding matrix R_role (shape: dim x dim)."""
    digest = hashlib.blake2b(f"{seed}:role:{role}".encode(), digest_size=16).digest()
    role_seed = int.from_bytes(digest[:8], "little")
    rng = np.random.default_rng(role_seed)
    mat = rng.standard_normal((dim, dim))
    q, _ = np.linalg.qr(mat)
    return q.astype(np.float64)


@dataclass
class RelationalObservation:
    """One linguistic step inside a conceptual or compositional reference frame."""

    role: str
    text: str
    embedding: npt.NDArray[np.float64]


@dataclass
class ConceptRelationalGraph:
    """Stored Long-Term Memory graph for one concept or proposition."""

    concept_id: str
    # role -> observed bound unit vector prototype
    node_vecs: dict[str, npt.NDArray[np.float64]] = field(default_factory=dict)
    node_sdrs: dict[str, npt.NDArray[np.float64]] = field(default_factory=dict)
    node_counts: dict[str, int] = field(default_factory=dict)
    # role -> list of rejected / negative boundary bound unit vectors ("where concept breaks")
    boundary_vecs: dict[str, list[npt.NDArray[np.float64]]] = field(default_factory=dict)
    # role -> list of tactile surface planes (midpoint, outward_unit_normal = unit(v_corr - v_rej))
    # Cancels shared topic overlap so directional polarity (e.g. "halves" vs "doubles") stands out!
    tactile_planes: dict[str, list[tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]]] = field(
        default_factory=dict
    )
    # (prev_role, curr_role) -> unit displacement vector between raw column features
    edge_deltas: dict[tuple[str, str], npt.NDArray[np.float64]] = field(
        default_factory=dict
    )


class RelationalGraphLM:
    """One N-dimensional relational cortical column (generalized Monty LM)."""

    def __init__(
        self,
        lm_id: str,
        *,
        input_dim: int = 64,
        subspace_dim: int = 48,
        sdr_size: int = 64,
        sdr_k: int = 10,
        node_weight: float = 2.5,
        sdr_weight: float = 1.0,
        edge_weight: float = 1.25,
        vote_weight: float = 0.6,
        seed: int = 42,
    ) -> None:
        self.lm_id = lm_id
        self.input_dim = input_dim
        self.subspace_dim = min(subspace_dim, input_dim)
        self.sdr_size = sdr_size
        self.sdr_k = sdr_k
        self.node_weight = node_weight
        self.sdr_weight = sdr_weight
        self.edge_weight = edge_weight
        self.vote_weight = vote_weight
        self.seed = seed

        rng = np.random.default_rng(seed)
        raw = rng.standard_normal((input_dim, input_dim))
        q, _ = np.linalg.qr(raw)
        # Each column gets its own orthogonal view of the high-D embedding space
        self._proj: npt.NDArray[np.float64] = q[:, : self.subspace_dim].astype(np.float64)
        self._sdr_proj: npt.NDArray[np.float64] = rng.standard_normal(
            (self.subspace_dim, sdr_size)
        ).astype(np.float64)
        self._role_mats: dict[str, npt.NDArray[np.float64]] = {}

        # Long-Term Memory (LTM): concept_id -> ConceptRelationalGraph
        self.ltm: dict[str, ConceptRelationalGraph] = {}
        # Optional per-role global mean bias learned during NREM synaptic downscaling
        # (removes anisotropic background drift across all stored concepts!)
        self.role_mean_bias: dict[str, npt.NDArray[np.float64]] = {}
        # Optional NREM inter-sibling contrastive axes: concept_id -> role -> list[(neighbor_id, midpoint, unit_normal)]
        self.sibling_planes: dict[
            str, dict[str, list[tuple[str, npt.NDArray[np.float64], npt.NDArray[np.float64]]]]
        ] = {}
        # Vectorized BLAS cache: role -> (concept_ids, node_matrix (N, d), sdr_matrix (N, sdr_size))
        self._blas_cache: dict[
            str, tuple[list[str], npt.NDArray[np.float64], npt.NDArray[np.float64]]
        ] = {}
        self._blas_dirty: bool = True

        # Short-Term Memory (STM) for current episode
        self._mode: str = "eval"
        self._target: str | None = None
        self._stm_steps: list[
            tuple[str, npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]
        ] = []
        self._evidence: dict[str, float] = {}
        self._prev_role: str | None = None
        self._prev_raw_vec: npt.NDArray[np.float64] | None = None

    def invalidate_blas_cache(self) -> None:
        self._blas_dirty = True
        self._blas_cache.clear()

    def _get_role_blas(
        self, role: str
    ) -> tuple[list[str], npt.NDArray[np.float64], npt.NDArray[np.float64]] | None:
        if self._blas_dirty:
            self._blas_cache.clear()
            self._blas_dirty = False
        cached = self._blas_cache.get(role)
        if cached is not None:
            return cached
        cids: list[str] = []
        vecs: list[npt.NDArray[np.float64]] = []
        sdrs: list[npt.NDArray[np.float64]] = []
        for cid, g in self.ltm.items():
            v = g.node_vecs.get(role)
            if v is not None:
                cids.append(cid)
                vecs.append(v)
                s = g.node_sdrs.get(role)
                sdrs.append(s if s is not None else np.zeros(self.sdr_size, dtype=np.float64))
        if not cids:
            return None
        packed = (cids, np.vstack(vecs), np.vstack(sdrs))
        self._blas_cache[role] = packed
        return packed

    def _get_role_mat(self, role: str) -> npt.NDArray[np.float64]:
        mat = self._role_mats.get(role)
        if mat is None:
            mat = _role_orthogonal_matrix(role, self.subspace_dim, self.seed)
            self._role_mats[role] = mat
        return mat

    def _encode(
        self,
        embedding: npt.NDArray[np.float64],
        role: str,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        emb = np.asarray(embedding, dtype=np.float64).reshape(-1)
        if emb.shape[0] > self.input_dim:
            emb = emb[: self.input_dim]
        elif emb.shape[0] < self.input_dim:
            emb = np.pad(emb, (0, self.input_dim - emb.shape[0]))
        raw_sub = _unit(emb @ self._proj)
        # Role-bound vector (VSA orthogonal binding): separates swapped roles cleanly
        bound_vec = _unit(self._get_role_mat(role) @ raw_sub)
        # Apply NREM synaptic downscaling bias subtraction if sleep has run
        bias = self.role_mean_bias.get(role)
        if bias is not None:
            centered = bound_vec - 0.65 * bias
            if float(np.linalg.norm(centered)) > 1e-6:
                bound_vec = _unit(centered)
        sdr = compute_kwta_sdr(
            bound_vec, sdr_size=self.sdr_size, k_active=self.sdr_k, projection=self._sdr_proj
        )
        return raw_sub, bound_vec, sdr

    def reset_stm(self, *, mode: str = "eval", target_name: str | None = None) -> None:
        self._mode = mode
        self._target = target_name
        self._stm_steps = []
        self._evidence = {cid: 0.0 for cid in self.ltm}
        self._prev_role = None
        self._prev_raw_vec = None

    def receive(self, obs: RelationalObservation) -> dict[str, float]:
        """Process one relational observation and update evidence across all LTM graphs."""
        raw_sub, bound_vec, sdr = self._encode(obs.embedding, obs.role)
        self._stm_steps.append((obs.role, raw_sub, bound_vec, sdr))

        delta_vec: npt.NDArray[np.float64] | None = None
        edge_key: tuple[str, str] | None = None
        if self._prev_role is not None and self._prev_raw_vec is not None:
            edge_key = (self._prev_role, obs.role)
            delta_vec = _unit(raw_sub - self._prev_raw_vec)

        # Accumulate evidence across all stored concepts via vectorized NumPy BLAS (O(1) train skip)
        if self.ltm and self._mode != "train":
            blas = self._get_role_blas(obs.role)
            matched_cids: set[str] = set()
            if blas is not None:
                cids, node_mat, sdr_mat = blas
                # Vectorized cosine similarity & SDR overlap across all N concepts in 1 BLAS call!
                cos_scores = node_mat @ bound_vec
                sdr_overlaps = (sdr_mat @ sdr) / max(float(self.sdr_k), 1.0)
                base_ev = (self.node_weight * cos_scores) + (
                    self.sdr_weight * (2.0 * sdr_overlaps - 0.35)
                )
                for idx, cid in enumerate(cids):
                    matched_cids.add(cid)
                    step_ev = float(base_ev[idx])
                    graph = self.ltm[cid]

                    # Repulsive tactile boundary check
                    for b_vec in graph.boundary_vecs.get(obs.role, []):
                        b_sim = float(np.dot(bound_vec, b_vec))
                        if b_sim > 0.50:
                            step_ev -= 2.2 * (b_sim - 0.50)

                    # NREM inter-sibling contrastive sharpening
                    for _nbr_id, midpoint, normal in self.sibling_planes.get(cid, {}).get(
                        obs.role, []
                    ):
                        signed = float(np.dot(bound_vec - midpoint, normal))
                        step_ev += 0.45 * signed

                    # Directed relational displacement match
                    if edge_key is not None and delta_vec is not None:
                        stored_delta = graph.edge_deltas.get(edge_key)
                        if stored_delta is not None:
                            step_ev += self.edge_weight * float(np.dot(delta_vec, stored_delta))

                    self._evidence[cid] = self._evidence.get(cid, 0.0) + step_ev

            # Slight missing-role penalty for concepts that lack obs.role
            if len(matched_cids) < len(self.ltm):
                for cid, graph in self.ltm.items():
                    if cid in matched_cids:
                        continue
                    step_ev = -0.25
                    if edge_key is not None and delta_vec is not None:
                        stored_delta = graph.edge_deltas.get(edge_key)
                        if stored_delta is not None:
                            step_ev += self.edge_weight * float(np.dot(delta_vec, stored_delta))
                    self._evidence[cid] = self._evidence.get(cid, 0.0) + step_ev

        self._prev_role = obs.role
        self._prev_raw_vec = raw_sub
        return dict(self._evidence)

    def send_out_vote(self) -> dict[str, float]:
        """Broadcast scaled [-1, 1] hypothesis confidence votes to peer columns."""
        if not self._evidence:
            return {}
        vals = np.array(list(self._evidence.values()), dtype=np.float64)
        vmin, vmax = float(np.min(vals)), float(np.max(vals))
        span = vmax - vmin
        if span < 1e-8:
            return {cid: 0.0 for cid in self._evidence}
        return {
            cid: 2.0 * ((ev - vmin) / span) - 1.0
            for cid, ev in self._evidence.items()
        }

    def receive_votes(self, peer_votes: list[dict[str, float]]) -> None:
        """Integrate lateral votes from sibling cortical columns."""
        if not peer_votes or not self._evidence:
            return
        for cid in list(self._evidence.keys()):
            scores = [v[cid] for v in peer_votes if cid in v]
            if scores:
                self._evidence[cid] += self.vote_weight * float(np.mean(scores))

    def update_ltm_from_stm(self) -> None:
        """Commit STM trajectory into Long-Term Memory in 1 shot (online continual update)."""
        if self._mode != "train" or not self._target or not self._stm_steps:
            return

        graph = self.ltm.setdefault(
            self._target, ConceptRelationalGraph(concept_id=self._target)
        )
        prev_role: str | None = None
        prev_raw: npt.NDArray[np.float64] | None = None

        for role, raw_sub, bound_vec, sdr in self._stm_steps:
            n = graph.node_counts.get(role, 0)
            if n == 0:
                graph.node_vecs[role] = bound_vec.copy()
                graph.node_sdrs[role] = sdr.copy()
            else:
                # Online running mean prototype update (continual refinement)
                avg = (graph.node_vecs[role] * n + bound_vec) / float(n + 1)
                graph.node_vecs[role] = _unit(avg)
                graph.node_sdrs[role] = compute_kwta_sdr(
                    graph.node_vecs[role],
                    sdr_size=self.sdr_size,
                    k_active=self.sdr_k,
                    projection=self._sdr_proj,
                )
            graph.node_counts[role] = n + 1

            if prev_role is not None and prev_raw is not None:
                delta = _unit(raw_sub - prev_raw)
                key = (prev_role, role)
                if key in graph.edge_deltas:
                    graph.edge_deltas[key] = _unit(0.5 * (graph.edge_deltas[key] + delta))
                else:
                    graph.edge_deltas[key] = delta
                # Also store reverse transition so eval order invariance works cleanly!
                rev_key = (role, prev_role)
                if rev_key not in graph.edge_deltas:
                    graph.edge_deltas[rev_key] = -delta

            prev_role = role
            prev_raw = raw_sub

        # Also connect every pair of roles observed in the episode so arbitrary active
        # exploration orders receive valid relational displacement evidence!
        for i in range(len(self._stm_steps)):
            r_i, raw_i, _, _ = self._stm_steps[i]
            for j in range(len(self._stm_steps)):
                if i == j:
                    continue
                r_j, raw_j, _, _ = self._stm_steps[j]
                if (r_i, r_j) not in graph.edge_deltas:
                    graph.edge_deltas[(r_i, r_j)] = _unit(raw_j - raw_i)
        self.invalidate_blas_cache()

    def evidence_map(self) -> dict[str, float]:
        return dict(self._evidence)

    def role_divergence(self, cid_a: str, cid_b: str, role: str) -> float:
        """Expected feature divergence between two concepts at ``role`` (for active policy)."""
        ga = self.ltm.get(cid_a)
        gb = self.ltm.get(cid_b)
        if ga is None or gb is None:
            return 0.0
        va = ga.node_vecs.get(role)
        vb = gb.node_vecs.get(role)
        if va is not None and vb is not None:
            return float(1.0 - np.dot(va, vb))
        if (va is not None) ^ (vb is not None):
            return 1.5
        return 0.0

    def prediction_error(
        self,
        concept_id: str,
        role: str,
        actual_embedding: npt.NDArray[np.float64],
    ) -> float:
        """Measure surprise (1 - cosine) between Monty's stored belief and actual feedback."""
        graph = self.ltm.get(concept_id)
        if graph is None or role not in graph.node_vecs:
            return 1.0
        _, bound_actual, _ = self._encode(actual_embedding, role)
        cos_sim = float(np.dot(graph.node_vecs[role], bound_actual))
        return float(np.clip(1.0 - cos_sim, 0.0, 2.0))

    def score_claim_against_concept(
        self,
        concept_id: str,
        role: str,
        claim_embedding: npt.NDArray[np.float64],
    ) -> float:
        """Score how consistent a single claim is with ``concept_id``'s node & tactile planes."""
        graph = self.ltm.get(concept_id)
        if graph is None or role not in graph.node_vecs:
            return 0.0
        _, bound_vec, sdr = self._encode(claim_embedding, role)
        score = self.node_weight * float(np.dot(bound_vec, graph.node_vecs[role]))
        stored_sdr = graph.node_sdrs.get(role)
        if stored_sdr is not None:
            overlap = float(np.dot(sdr, stored_sdr)) / max(float(self.sdr_k), 1.0)
            score += self.sdr_weight * (2.0 * overlap - 0.35)

        # Signed tactile surface normal check: cancels shared topic overlap and
        # rewards claims on the verified side of every learned correction plane!
        planes = graph.tactile_planes.get(role, [])
        if planes:
            for midpoint, normal in planes:
                signed_dist = float(np.dot(bound_vec - midpoint, normal))
                score += 6.0 * signed_dist
        else:
            for b_vec in graph.boundary_vecs.get(role, []):
                b_sim = float(np.dot(bound_vec, b_vec))
                if b_sim > 0.45:
                    score -= 2.5 * (b_sim - 0.45)
        return float(score)

    def refine_from_feedback(
        self,
        concept_id: str,
        role: str,
        correction_embedding: npt.NDArray[np.float64],
        *,
        accepted: bool,
        rejected_embedding: npt.NDArray[np.float64] | None = None,
    ) -> float:
        """Closed-loop error-driven LTM update from conversational / verifier feedback.

        Returns the pre-update prediction error so callers can plot learning curves.
        """
        err = self.prediction_error(concept_id, role, correction_embedding)
        graph = self.ltm.setdefault(
            concept_id, ConceptRelationalGraph(concept_id=concept_id)
        )
        _, bound_corr, sdr_corr = self._encode(correction_embedding, role)

        # Record rejected misconception + learned tactile surface normal pointing
        # outward from the wall (v_rej) toward verified reality (v_corr).
        if not accepted:
            bound_rej: npt.NDArray[np.float64] | None = None
            if rejected_embedding is not None:
                _, bound_rej, _ = self._encode(rejected_embedding, role)
            elif role in graph.node_vecs:
                bound_rej = graph.node_vecs[role].copy()

            if bound_rej is not None:
                graph.boundary_vecs.setdefault(role, []).append(bound_rej)
                diff = bound_corr - bound_rej
                if float(np.linalg.norm(diff)) > 1e-6:
                    normal = _unit(diff)
                    midpoint = 0.5 * (bound_corr + bound_rej)
                    graph.tactile_planes.setdefault(role, []).append((midpoint, normal))

        if role not in graph.node_vecs:
            graph.node_vecs[role] = bound_corr
            graph.node_sdrs[role] = sdr_corr
            graph.node_counts[role] = 1
        elif accepted:
            # Gentle consolidation toward confirmed observation
            n = graph.node_counts.get(role, 1)
            lr = 1.0 / float(n + 2)
            updated = _unit((1.0 - lr) * graph.node_vecs[role] + lr * bound_corr)
            graph.node_vecs[role] = updated
            graph.node_sdrs[role] = compute_kwta_sdr(
                updated, sdr_size=self.sdr_size, k_active=self.sdr_k, projection=self._sdr_proj
            )
            graph.node_counts[role] = n + 1
        else:
            # Hit a hard wall / contradiction -> decisive error-driven belief revision!
            updated = _unit(0.15 * graph.node_vecs[role] + 0.85 * bound_corr)
            graph.node_vecs[role] = updated
            graph.node_sdrs[role] = compute_kwta_sdr(
                updated, sdr_size=self.sdr_size, k_active=self.sdr_k, projection=self._sdr_proj
            )
            graph.node_counts[role] = max(1, graph.node_counts.get(role, 1))

        self.invalidate_blas_cache()
        return err

    def record_tactile_wall(
        self,
        concept_id: str,
        role: str,
        wall_embedding: npt.NDArray[np.float64],
    ) -> None:
        """Record a state where ``concept_id`` hit a hard tactile wall without shifting its prototype."""
        graph = self.ltm.get(concept_id)
        if graph is None:
            return
        _, bound_wall, _ = self._encode(wall_embedding, role)
        graph.boundary_vecs.setdefault(role, []).append(bound_wall)
        self.invalidate_blas_cache()


class RelationalMontyAgent:
    """Multi-column agent orchestrating N-D ``RelationalGraphLM`` cortical columns."""

    def __init__(
        self,
        bridge: LLMBridge,
        *,
        num_lms: int = 3,
        subspace_dim: int = 48,
        seed: int = 42,
    ) -> None:
        self.bridge = bridge
        self.lms: list[RelationalGraphLM] = [
            RelationalGraphLM(
                lm_id=f"rel_lm_{i}",
                input_dim=bridge.config.embedding_dim,
                subspace_dim=subspace_dim,
                seed=seed + i * 131,
            )
            for i in range(num_lms)
        ]
        self._mode = "eval"

    @property
    def known_concepts(self) -> list[str]:
        return list(self.lms[0].ltm.keys())

    def start_episode(self, *, mode: str = "eval", target_name: str | None = None) -> None:
        self._mode = mode
        for lm in self.lms:
            lm.reset_stm(mode=mode, target_name=target_name)

    def step_text(
        self,
        role: str,
        text: str,
        *,
        embedding: npt.NDArray[np.float64] | None = None,
    ) -> HypothesisSnapshot:
        vec = (
            embedding
            if embedding is not None
            else self.bridge.embed([text])[0]
        )
        eff_role = role
        if self.lms and self.lms[0].ltm:
            avail = {r for m in self.lms[0].ltm.values() for r in m.node_vecs}
            if avail:
                eff_role = resolve_role_for_ltm(role, avail)
        obs = RelationalObservation(role=eff_role, text=text, embedding=vec)
        for lm in self.lms:
            lm.receive(obs)

        # Lateral voting across columns (only during eval)
        if len(self.lms) > 1 and self.known_concepts and self._mode != "train":
            votes = [lm.send_out_vote() for lm in self.lms]
            for i, lm in enumerate(self.lms):
                peers = [v for j, v in enumerate(votes) if j != i and v]
                lm.receive_votes(peers)

        return self.inspect_hypotheses()

    def prediction_error(
        self,
        concept_id: str,
        role: str,
        text: str,
        *,
        embedding: npt.NDArray[np.float64] | None = None,
    ) -> float:
        """Mean prediction error across all cortical columns for a feedback observation."""
        vec = embedding if embedding is not None else self.bridge.embed([text])[0]
        eff_role = role
        if self.lms and concept_id in self.lms[0].ltm:
            avail = set(self.lms[0].ltm[concept_id].node_vecs.keys())
            eff_role = resolve_role_for_ltm(role, avail)
        return float(
            np.mean([lm.prediction_error(concept_id, eff_role, vec) for lm in self.lms])
        )

    def score_claim(
        self,
        concept_id: str,
        role: str,
        claim_text: str,
        *,
        embedding: npt.NDArray[np.float64] | None = None,
    ) -> float:
        """Aggregate claim consistency score across all columns (including negative boundaries)."""
        vec = embedding if embedding is not None else self.bridge.embed([claim_text])[0]
        return float(
            sum(lm.score_claim_against_concept(concept_id, role, vec) for lm in self.lms)
        )

    def refine_from_feedback(
        self,
        concept_id: str,
        role: str,
        correction_text: str,
        *,
        accepted: bool,
        rejected_text: str | None = None,
    ) -> float:
        """Update all columns online from tactile linguistic / verifier feedback."""
        corr_vec = self.bridge.embed([correction_text])[0]
        rej_vec = (
            self.bridge.embed([rejected_text])[0]
            if rejected_text is not None
            else None
        )
        errs = [
            lm.refine_from_feedback(
                concept_id,
                role,
                corr_vec,
                accepted=accepted,
                rejected_embedding=rej_vec,
            )
            for lm in self.lms
        ]
        return float(np.mean(errs))

    def record_tactile_wall(
        self,
        concept_id: str,
        role: str,
        wall_text: str,
        *,
        embedding: npt.NDArray[np.float64] | None = None,
    ) -> None:
        """Record repulsive wall boundary for ``concept_id`` across all cortical columns."""
        vec = embedding if embedding is not None else self.bridge.embed([wall_text])[0]
        for lm in self.lms:
            lm.record_tactile_wall(concept_id, role, vec)

    def end_episode(self) -> None:
        if self._mode == "train":
            for lm in self.lms:
                lm.update_ltm_from_stm()

    def inspect_hypotheses(self) -> HypothesisSnapshot:
        combined: dict[str, float] = {}
        for lm in self.lms:
            for cid, ev in lm.evidence_map().items():
                combined[cid] = combined.get(cid, 0.0) + float(ev)

        if not combined:
            return HypothesisSnapshot(
                top_concept=None,
                top_evidence=0.0,
                second_concept=None,
                second_evidence=0.0,
                margin=0.0,
                entropy=0.0,
                possible_matches=[],
                all_evidences={},
            )

        ranked = sorted(combined.items(), key=lambda kv: kv[1], reverse=True)
        top_c, top_e = ranked[0]
        sec_c, sec_e = ranked[1] if len(ranked) > 1 else (None, 0.0)
        margin = top_e - sec_e if sec_c is not None else top_e
        threshold = top_e - 0.15 * abs(top_e)
        possible = [c for c, e in ranked if e >= threshold]

        return HypothesisSnapshot(
            top_concept=top_c,
            top_evidence=top_e,
            second_concept=sec_c,
            second_evidence=sec_e,
            margin=margin,
            entropy=_softmax_entropy(combined),
            possible_matches=possible,
            all_evidences=combined,
        )

    def propose_next_role(
        self,
        available_roles: list[str],
        visited_roles: set[str],
    ) -> str:
        """Pick the unvisited role that maximally separates the top-2 competing graphs."""
        candidates = [r for r in available_roles if r not in visited_roles]
        if not candidates:
            return available_roles[0]
        snap = self.inspect_hypotheses()
        if snap.top_concept is None or snap.second_concept is None:
            return candidates[0]

        best_role = candidates[0]
        best_div = -1.0
        for role in candidates:
            div = sum(
                lm.role_divergence(snap.top_concept, snap.second_concept, role)
                for lm in self.lms
            )
            if div > best_div:
                best_div = div
                best_role = role
        return best_role

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "ltms": [lm.ltm for lm in self.lms],
            "role_mean_biases": [lm.role_mean_bias for lm in self.lms],
            "sibling_planes": [lm.sibling_planes for lm in self.lms],
        }
        with out.open("wb") as f:
            pickle.dump(payload, f)
        return out

    def load(self, path: str | Path) -> None:
        with Path(path).open("rb") as f:
            payload = pickle.load(f)
        biases = payload.get("role_mean_biases")
        planes = payload.get("sibling_planes")
        for idx, (lm, ltm) in enumerate(zip(self.lms, payload["ltms"], strict=True)):
            lm.ltm = ltm
            lm.role_mean_bias = biases[idx] if biases and idx < len(biases) else {}
            lm.sibling_planes = planes[idx] if planes and idx < len(planes) else {}
            lm.invalidate_blas_cache()

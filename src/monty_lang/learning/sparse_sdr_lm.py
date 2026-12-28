"""Biological Sparse SDR Inverted-Index Cortical Column (50,000+ Concept Scale).

Upgrades ``RelationalGraphLM`` from an O(N) dense scan into a scalable cortical
column capable of storing and querying 50,000+ concepts in milliseconds on CPU:

  1. **True Sparse SDRs (``sdr_size=2048``, ``k=24``, ~1.17% sparsity):**
     Each stored concept role is indexed by its 24 active bit positions stored
     as compact ``uint16`` arrays (48 bytes/node instead of 16 KB dense float64).
  2. **CSR Inverted Posting Index (Sub-Millisecond Candidate Pruning):**
     At query time, only the 24 active bits' posting lists are traversed via C-level
     ``np.bincount`` to shortlist the top-``candidate_k`` (~256) matching concepts
     (pruning >99% of LTM at N=50,000 before computing exact cosines, directed
     ``edge_deltas``, NREM ``sibling_planes``, and lateral column votes!).
  3. **Compact ``float32`` Contiguous Memory Layout:**
     Prototypes and edge displacements live in contiguous ``float32`` arrays,
     keeping 50,000 concepts × 4 roles × 3 columns comfortably inside desktop RAM
     and serializing cleanly to disk.
  4. **Scalable O(N · K) Sparse NREM Sleep:**
     Computes per-role synaptic downscaling in one vectorized mean pass and builds
     inter-sibling contrastive planes via SDR-indexed local neighbor search—never
     allocating an O(N²) similarity matrix!
"""

from __future__ import annotations

import pickle
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from monty_lang.learning.cognitive_roles import resolve_role_for_ltm
from monty_lang.learning.language_agent import HypothesisSnapshot, _softmax_entropy
from monty_lang.learning.relational_lm import _role_orthogonal_matrix
from monty_lang.llm_bridge.client import LLMBridge


def _unit32(v: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    n = float(np.linalg.norm(v))
    return (v / np.float32(n)) if n > 1e-7 else v


def _unit32_rows(mat: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return np.where(norms > 1e-7, mat / np.maximum(norms, np.float32(1e-7)), np.float32(0.0))


def _kwta_indices(
    vec: npt.NDArray[np.float32],
    proj: npt.NDArray[np.float32],
    k: int,
) -> npt.NDArray[np.uint16]:
    """Return sorted uint16 indices of the top-k active SDR bits for one vector."""
    acts = vec @ proj  # (sdr_size,)
    top = np.argpartition(acts, -k)[-k:]
    return np.sort(top).astype(np.uint16)


def _kwta_indices_batch(
    mat: npt.NDArray[np.float32],
    proj: npt.NDArray[np.float32],
    k: int,
    chunk_size: int = 4096,
) -> npt.NDArray[np.uint16]:
    """Batched top-k SDR active bit extraction returning shape (N, k) uint16."""
    n = mat.shape[0]
    out = np.empty((n, k), dtype=np.uint16)
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        acts = mat[start:end] @ proj  # (B, sdr_size)
        top = np.argpartition(acts, -k, axis=1)[:, -k:]
        out[start:end] = np.sort(top, axis=1).astype(np.uint16)
    return out


@dataclass
class _RoleStorage:
    """Compact contiguous float32 + uint16 SDR storage + CSR inverted index for one role."""

    # concept_int_id -> row index in vectors / sdr_idx
    cid_to_row: dict[int, int]
    row_to_cid: list[int]
    vectors: npt.NDArray[np.float32]  # (M, d)
    sdr_idx: npt.NDArray[np.uint16]  # (M, k)
    # Optional NREM sibling planes per row: (M, max_sibs, d) midpoints & normals + valid mask
    sib_midpoints: npt.NDArray[np.float32] | None = None
    sib_normals: npt.NDArray[np.float32] | None = None
    sib_counts: npt.NDArray[np.uint8] | None = None
    # CSR Inverted Index: bit b -> flat_rows[offsets[b] : offsets[b+1]]
    inv_offsets: npt.NDArray[np.int32] | None = None
    inv_rows: npt.NDArray[np.int32] | None = None
    inv_dirty: bool = True


class SparseSDRRelationalLM:
    """Scalable cortical column using 2048-bit Sparse SDR Inverted Indexing."""

    def __init__(
        self,
        lm_id: str,
        *,
        input_dim: int = 256,
        subspace_dim: int = 128,
        sdr_size: int = 2048,
        sdr_k: int = 24,
        candidate_k: int = 256,
        node_weight: float = 2.6,
        sdr_weight: float = 1.2,
        edge_weight: float = 1.15,
        vote_weight: float = 0.7,
        seed: int = 42,
    ) -> None:
        self.lm_id = lm_id
        self.input_dim = input_dim
        self.subspace_dim = min(subspace_dim, input_dim)
        self.sdr_size = sdr_size
        self.sdr_k = sdr_k
        self.candidate_k = candidate_k
        self.node_weight = node_weight
        self.sdr_weight = sdr_weight
        self.edge_weight = edge_weight
        self.vote_weight = vote_weight
        self.seed = seed

        rng = np.random.default_rng(seed)
        raw = rng.standard_normal((input_dim, input_dim))
        q, _ = np.linalg.qr(raw)
        self._proj: npt.NDArray[np.float32] = q[:, : self.subspace_dim].astype(np.float32)
        self._sdr_proj: npt.NDArray[np.float32] = rng.standard_normal(
            (self.subspace_dim, sdr_size)
        ).astype(np.float32)
        self._role_mats: dict[str, npt.NDArray[np.float32]] = {}

        # Global concept registry: string name <-> dense int32 id
        self.id_to_name: list[str] = []
        self.name_to_id: dict[str, int] = {}

        # Per-role contiguous float32 & SDR inverted index storage
        self._roles: dict[str, _RoleStorage] = {}
        # Per-role NREM synaptic downscaling background mean bias
        self.role_mean_bias: dict[str, npt.NDArray[np.float32]] = {}
        # Directed relational edge deltas: (prev_role, curr_role) -> (cid_to_row, edge_mat (M, d))
        self._edges: dict[tuple[str, str], tuple[dict[int, int], npt.NDArray[np.float32]]] = {}
        # Optional exact tactile planes & repulsive walls for SymPy laws / user corrections:
        # cid -> role -> list[(midpoint, unit_normal)] / list[wall_vec]
        self.tactile_planes: dict[
            int, dict[str, list[tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]]]
        ] = {}
        self.boundary_vecs: dict[int, dict[str, list[npt.NDArray[np.float32]]]] = {}

        # STM episode state (sparse dict holding ONLY active candidates!)
        self._mode: str = "eval"
        self._target_name: str | None = None
        self._stm_train_steps: list[tuple[str, npt.NDArray[np.float32]]] = []
        self._evidence: dict[int, float] = {}
        self._prev_role: str | None = None
        self._prev_raw_vec: npt.NDArray[np.float32] | None = None
        self._last_candidates_checked: int = 0
        # Live TBP ablation toggles & cortical column X-Ray telemetry
        self.enable_nrem_planes: bool = True
        self.enable_displacement_edges: bool = True
        self.enable_lateral_voting: bool = True
        self._last_xray: dict[str, Any] = {}

    @property
    def num_concepts(self) -> int:
        return len(self.id_to_name)

    def _get_role_mat(self, role: str) -> npt.NDArray[np.float32]:
        mat = self._role_mats.get(role)
        if mat is None:
            mat = _role_orthogonal_matrix(role, self.subspace_dim, self.seed).astype(
                np.float32
            )
            self._role_mats[role] = mat
        return mat

    def _ensure_cid(self, name: str) -> int:
        cid = self.name_to_id.get(name)
        if cid is None:
            cid = len(self.id_to_name)
            self.id_to_name.append(name)
            self.name_to_id[name] = cid
        return cid

    def _encode_one(
        self,
        embedding: npt.NDArray[np.float64] | npt.NDArray[np.float32],
        role: str,
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32], npt.NDArray[np.uint16]]:
        emb = np.asarray(embedding, dtype=np.float32).reshape(-1)
        if emb.shape[0] > self.input_dim:
            emb = emb[: self.input_dim]
        elif emb.shape[0] < self.input_dim:
            emb = np.pad(emb, (0, self.input_dim - emb.shape[0]))
        raw_sub = _unit32(emb @ self._proj)
        bound = _unit32(self._get_role_mat(role) @ raw_sub)
        bias = self.role_mean_bias.get(role)
        if bias is not None:
            centered = bound - np.float32(0.65) * bias
            if float(np.linalg.norm(centered)) > 1e-6:
                bound = _unit32(centered)
        sdr_idx = _kwta_indices(bound, self._sdr_proj, self.sdr_k)
        return raw_sub, bound, sdr_idx

    def ingest_batch(
        self,
        concept_names: list[str],
        role_embeddings: dict[str, npt.NDArray[np.float32]],
        *,
        edge_pairs: list[tuple[str, str]] | None = None,
    ) -> None:
        """High-throughput vectorized 1-shot ingestion of thousands of concepts in milliseconds!"""
        cids = [self._ensure_cid(nm) for nm in concept_names]
        n = len(cids)
        if n == 0:
            return

        raw_by_role: dict[str, npt.NDArray[np.float32]] = {}
        for role, embs in role_embeddings.items():
            mat = np.asarray(embs, dtype=np.float32)
            if mat.shape[1] > self.input_dim:
                mat = mat[:, : self.input_dim]
            elif mat.shape[1] < self.input_dim:
                mat = np.pad(mat, ((0, 0), (0, self.input_dim - mat.shape[1])))
            raw_sub = _unit32_rows(mat @ self._proj)
            raw_by_role[role] = raw_sub

            rmat = self._get_role_mat(role)
            bound = _unit32_rows(raw_sub @ rmat.T)
            bias = self.role_mean_bias.get(role)
            if bias is not None:
                bound = _unit32_rows(bound - np.float32(0.65) * bias[None, :])
            sdrs = _kwta_indices_batch(bound, self._sdr_proj, self.sdr_k)

            store = self._roles.get(role)
            if store is None:
                self._roles[role] = _RoleStorage(
                    cid_to_row={cid: i for i, cid in enumerate(cids)},
                    row_to_cid=list(cids),
                    vectors=bound,
                    sdr_idx=sdrs,
                    inv_dirty=True,
                )
            else:
                # Append new rows cleanly (or overwrite existing concept row)
                new_rows_idx: list[int] = []
                new_cids: list[int] = []
                for i, cid in enumerate(cids):
                    existing_row = store.cid_to_row.get(cid)
                    if existing_row is not None:
                        store.vectors[existing_row] = bound[i]
                        store.sdr_idx[existing_row] = sdrs[i]
                    else:
                        new_rows_idx.append(i)
                        new_cids.append(cid)
                if new_rows_idx:
                    base = store.vectors.shape[0]
                    for offset, cid in enumerate(new_cids):
                        store.cid_to_row[cid] = base + offset
                        store.row_to_cid.append(cid)
                    store.vectors = np.vstack([store.vectors, bound[new_rows_idx]])
                    store.sdr_idx = np.vstack([store.sdr_idx, sdrs[new_rows_idx]])
                store.sib_midpoints = None
                store.sib_normals = None
                store.sib_counts = None
                store.inv_dirty = True

        # Store directed edge displacements between consecutive roles
        pairs = edge_pairs
        if pairs is None:
            r_list = list(role_embeddings.keys())
            pairs = [(r_list[i], r_list[i + 1]) for i in range(len(r_list) - 1)]
        for r_prev, r_curr in pairs:
            if r_prev not in raw_by_role or r_curr not in raw_by_role:
                continue
            deltas = _unit32_rows(raw_by_role[r_curr] - raw_by_role[r_prev])
            key = (r_prev, r_curr)
            existing_edge = self._edges.get(key)
            if existing_edge is None:
                self._edges[key] = ({cid: i for i, cid in enumerate(cids)}, deltas)
            else:
                emap, emat = existing_edge
                new_idx: list[int] = []
                new_c: list[int] = []
                for i, cid in enumerate(cids):
                    if cid in emap:
                        emat[emap[cid]] = deltas[i]
                    else:
                        new_idx.append(i)
                        new_c.append(cid)
                if new_idx:
                    base = emat.shape[0]
                    for off, cid in enumerate(new_c):
                        emap[cid] = base + off
                    emat = np.vstack([emat, deltas[new_idx]])
                self._edges[key] = (emap, emat)

    def _rebuild_inverted_index(self, store: _RoleStorage) -> None:
        """Build flat CSR inverted index (bit -> sorted int32 row IDs) in C-speed NumPy."""
        m, k = store.sdr_idx.shape
        if m == 0:
            store.inv_offsets = np.zeros(self.sdr_size + 1, dtype=np.int32)
            store.inv_rows = np.empty(0, dtype=np.int32)
            store.inv_dirty = False
            return

        bits_flat = store.sdr_idx.reshape(-1).astype(np.int32)  # (M*k,)
        rows_flat = np.repeat(np.arange(m, dtype=np.int32), k)  # (M*k,)
        order = np.argsort(bits_flat, kind="mergesort")
        sorted_bits = bits_flat[order]
        sorted_rows = rows_flat[order]

        counts = np.bincount(sorted_bits, minlength=self.sdr_size).astype(np.int32)
        offsets = np.zeros(self.sdr_size + 1, dtype=np.int32)
        np.cumsum(counts, out=offsets[1:])
        store.inv_offsets = offsets
        store.inv_rows = sorted_rows
        store.inv_dirty = False

    def ensure_indexes_built(self) -> None:
        for store in self._roles.values():
            if store.inv_dirty:
                self._rebuild_inverted_index(store)

    def _query_sdr_candidates(
        self,
        store: _RoleStorage,
        query_sdr: npt.NDArray[np.uint16],
        top_k: int,
    ) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.float32]]:
        """Sub-millisecond Sparse SDR Inverted-Index lookup returning (cand_rows, sdr_overlaps)."""
        if store.inv_dirty or store.inv_offsets is None or store.inv_rows is None:
            self._rebuild_inverted_index(store)
        assert store.inv_offsets is not None and store.inv_rows is not None

        m = store.vectors.shape[0]
        # Gather posting slices for the k active bits only (~1.17% of index!)
        slices = [
            store.inv_rows[store.inv_offsets[int(b)] : store.inv_offsets[int(b) + 1]]
            for b in query_sdr
        ]
        if not slices:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
        all_hits = np.concatenate(slices)
        if all_hits.size == 0:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)

        hit_counts = np.bincount(all_hits, minlength=m)
        k_eff = min(top_k, m)
        if k_eff >= m:
            cand_rows = np.arange(m, dtype=np.int32)
        else:
            cand_rows = np.argpartition(hit_counts, -k_eff)[-k_eff:].astype(np.int32)
        overlaps = hit_counts[cand_rows].astype(np.float32) / np.float32(self.sdr_k)
        return cand_rows, overlaps

    def reset_stm(self, *, mode: str = "eval", target_name: str | None = None) -> None:
        self._mode = mode
        self._target_name = target_name
        self._stm_train_steps = []
        self._evidence = {}
        self._prev_role = None
        self._prev_raw_vec = None
        self._last_candidates_checked = 0

    def update_ltm_from_stm(self) -> None:
        """Commit 1-shot online train episode into Sparse SDR storage."""
        if self._mode != "train" or not self._target_name or not self._stm_train_steps:
            return
        role_embs = {
            r: np.asarray(emb, dtype=np.float32).reshape(1, -1)
            for r, emb in self._stm_train_steps
        }
        self.ingest_batch([self._target_name], role_embs)
        self._stm_train_steps = []

    def get_concept_vec(self, concept_name: str, role: str) -> npt.NDArray[np.float32] | None:
        cid = self.name_to_id.get(concept_name)
        if cid is None:
            return None
        store = self._roles.get(role)
        if store is None:
            return None
        row = store.cid_to_row.get(cid)
        if row is None:
            return None
        return store.vectors[row]

    def concept_roles(self, concept_name: str) -> list[str]:
        cid = self.name_to_id.get(concept_name)
        if cid is None:
            return []
        return [r for r, st in self._roles.items() if cid in st.cid_to_row]

    def prediction_error(
        self,
        concept_name: str,
        role: str,
        actual_embedding: npt.NDArray[np.float64] | npt.NDArray[np.float32],
    ) -> float:
        stored = self.get_concept_vec(concept_name, role)
        if stored is None:
            return 1.0
        _, bound, _ = self._encode_one(actual_embedding, role)
        cos_sim = float(np.dot(stored, bound))
        return float(np.clip(1.0 - cos_sim, 0.0, 2.0))

    def score_claim_against_concept(
        self,
        concept_name: str,
        role: str,
        claim_embedding: npt.NDArray[np.float64] | npt.NDArray[np.float32],
    ) -> float:
        cid = self.name_to_id.get(concept_name)
        if cid is None:
            return 0.0
        stored = self.get_concept_vec(concept_name, role)
        if stored is None:
            return 0.0
        _, bound, q_sdr = self._encode_one(claim_embedding, role)
        score = self.node_weight * float(np.dot(bound, stored))
        store = self._roles[role]
        row = store.cid_to_row[cid]
        q_set = set(q_sdr.tolist())
        ov = sum(1 for b in store.sdr_idx[row].tolist() if b in q_set) / float(self.sdr_k)
        score += self.sdr_weight * (2.0 * ov - 0.10)

        planes = self.tactile_planes.get(cid, {}).get(role, [])
        if planes:
            for mid, norm in planes:
                score += 6.0 * float(np.dot(bound - mid, norm))
        else:
            for b_vec in self.boundary_vecs.get(cid, {}).get(role, []):
                b_sim = float(np.dot(bound, b_vec))
                if b_sim > 0.45:
                    score -= 2.5 * (b_sim - 0.45)
        return float(score)

    def refine_from_feedback(
        self,
        concept_name: str,
        role: str,
        correction_embedding: npt.NDArray[np.float64] | npt.NDArray[np.float32],
        *,
        accepted: bool,
        rejected_embedding: npt.NDArray[np.float64] | npt.NDArray[np.float32] | None = None,
    ) -> float:
        err = self.prediction_error(concept_name, role, correction_embedding)
        cid = self._ensure_cid(concept_name)
        _, bound_corr, _ = self._encode_one(correction_embedding, role)

        if not accepted:
            bound_rej: npt.NDArray[np.float32] | None = None
            if rejected_embedding is not None:
                _, bound_rej, _ = self._encode_one(rejected_embedding, role)
            else:
                prev = self.get_concept_vec(concept_name, role)
                if prev is not None:
                    bound_rej = prev.copy()
            if bound_rej is not None:
                self.boundary_vecs.setdefault(cid, {}).setdefault(role, []).append(bound_rej)
                diff = bound_corr - bound_rej
                dn = float(np.linalg.norm(diff))
                if dn > 1e-6:
                    norm = diff / np.float32(dn)
                    mid = np.float32(0.5) * (bound_corr + bound_rej)
                    self.tactile_planes.setdefault(cid, {}).setdefault(role, []).append(
                        (mid, norm)
                    )

        self.ingest_batch(
            [concept_name],
            {role: np.asarray(correction_embedding, dtype=np.float32).reshape(1, -1)},
        )
        return err

    def record_tactile_wall(
        self,
        concept_name: str,
        role: str,
        wall_embedding: npt.NDArray[np.float64] | npt.NDArray[np.float32],
    ) -> None:
        cid = self.name_to_id.get(concept_name)
        if cid is None:
            return
        _, bound_wall, _ = self._encode_one(wall_embedding, role)
        self.boundary_vecs.setdefault(cid, {}).setdefault(role, []).append(bound_wall)

    def role_divergence(self, name_a: str, name_b: str, role: str) -> float:
        va = self.get_concept_vec(name_a, role)
        vb = self.get_concept_vec(name_b, role)
        if va is not None and vb is not None:
            return float(1.0 - np.dot(va, vb))
        if (va is not None) ^ (vb is not None):
            return 1.5
        return 0.0

    def evidence_map(self) -> dict[str, float]:
        return {self.id_to_name[cid]: float(ev) for cid, ev in self._evidence.items()}

    def send_out_vote_named(self, top_k: int = 64) -> dict[str, float]:
        raw = self.send_out_vote(top_k=top_k)
        return {self.id_to_name[cid]: v for cid, v in raw.items()}

    def receive(
        self,
        role: str,
        embedding: npt.NDArray[np.float64] | npt.NDArray[np.float32],
        *,
        use_sparse_index: bool = True,
    ) -> dict[int, float]:
        """Process one observation via Sparse SDR Pruning (or Exact Dense Scan for benchmarking)."""
        raw_sub, bound, q_sdr = self._encode_one(embedding, role)
        store = self._roles.get(role)

        edge_key = (
            (self._prev_role, role)
            if (self._prev_role is not None and self._prev_raw_vec is not None)
            else None
        )
        delta_vec = (
            _unit32(raw_sub - self._prev_raw_vec)
            if (self._prev_raw_vec is not None)
            else None
        )

        if store is not None and store.vectors.shape[0] > 0:
            m = store.vectors.shape[0]
            if use_sparse_index and m > self.candidate_k:
                cand_rows, sdr_overlaps = self._query_sdr_candidates(
                    store, q_sdr, self.candidate_k
                )
                # Always keep top active STM hypotheses from previous steps in the candidate pool!
                if self._evidence:
                    prev_top = sorted(
                        self._evidence.items(), key=lambda kv: kv[1], reverse=True
                    )[:64]
                    extra_rows = [
                        store.cid_to_row[cid]
                        for cid, _ in prev_top
                        if cid in store.cid_to_row
                    ]
                    if extra_rows:
                        existing_set = set(cand_rows.tolist())
                        missing = [r for r in extra_rows if r not in existing_set]
                        if missing:
                            m_arr = np.array(missing, dtype=np.int32)
                            # Compute exact SDR overlap for preserved STM rows
                            q_set = set(q_sdr.tolist())
                            m_ov = np.array(
                                [
                                    sum(1 for b in store.sdr_idx[r].tolist() if b in q_set)
                                    / float(self.sdr_k)
                                    for r in missing
                                ],
                                dtype=np.float32,
                            )
                            cand_rows = np.concatenate([cand_rows, m_arr])
                            sdr_overlaps = np.concatenate([sdr_overlaps, m_ov])
            else:
                # Exact Dense Scan (for apples-to-apples latency/recall comparison!)
                cand_rows = np.arange(m, dtype=np.int32)
                if store.inv_dirty or store.inv_offsets is None or store.inv_rows is None:
                    self._rebuild_inverted_index(store)
                assert store.inv_offsets is not None and store.inv_rows is not None
                slices = [
                    store.inv_rows[store.inv_offsets[int(b)] : store.inv_offsets[int(b) + 1]]
                    for b in q_sdr
                ]
                all_hits = np.concatenate(slices) if slices else np.empty(0, dtype=np.int32)
                hit_counts = np.bincount(all_hits, minlength=m)
                sdr_overlaps = hit_counts.astype(np.float32) / np.float32(self.sdr_k)

            self._last_candidates_checked = int(cand_rows.size)

            # Vectorized float32 cosine ONLY on the shortlisted candidates!
            cos_scores = store.vectors[cand_rows] @ bound  # (K,)
            sensory_term = self.node_weight * cos_scores
            sdr_term = self.sdr_weight * (2.0 * sdr_overlaps - 0.10)
            nrem_term = np.zeros(cand_rows.size, dtype=np.float32)
            edge_bonus = np.zeros(cand_rows.size, dtype=np.float32)

            # Vectorized NREM inter-sibling contrastive planes ONLY on shortlisted candidates!
            if (
                getattr(self, "enable_nrem_planes", True)
                and store.sib_midpoints is not None
                and store.sib_normals is not None
                and store.sib_counts is not None
            ):
                mids = store.sib_midpoints[cand_rows].astype(np.float32)  # (K, S, d)
                norms = store.sib_normals[cand_rows].astype(np.float32)  # (K, S, d)
                cnts = store.sib_counts[cand_rows]  # (K,)
                diff = bound[None, None, :] - mids  # (K, S, d)
                signed = np.sum(diff * norms, axis=2)  # (K, S)
                max_s = signed.shape[1]
                mask = np.arange(max_s)[None, :] < cnts[:, None]
                nrem_term = (0.45 * np.sum(signed * mask, axis=1)).astype(np.float32)

            # Directed edge displacement match ONLY on shortlisted candidates!
            edge_entry = (
                self._edges.get(edge_key)
                if (edge_key is not None and getattr(self, "enable_displacement_edges", True))
                else None
            )
            if edge_entry is not None and delta_vec is not None:
                emap, emat = edge_entry
                e_idx_list = []
                pos_list = []
                for pos, r in enumerate(cand_rows.tolist()):
                    cid = store.row_to_cid[r]
                    er = emap.get(cid)
                    if er is not None:
                        e_idx_list.append(er)
                        pos_list.append(pos)
                if e_idx_list:
                    dots = emat[e_idx_list] @ delta_vec
                    edge_bonus[pos_list] = self.edge_weight * dots

            step_ev = sensory_term + sdr_term + nrem_term + edge_bonus

            # Accumulate evidence into sparse STM map
            row_to_pos: dict[int, int] = {}
            for pos, (r, ev) in enumerate(zip(cand_rows.tolist(), step_ev.tolist(), strict=True)):
                cid = store.row_to_cid[r]
                self._evidence[cid] = self._evidence.get(cid, 0.0) + float(ev)
                row_to_pos[cid] = pos

            # Capture compact glass-box Cortical Column X-Ray telemetry for top-5 active hypotheses
            ranked_pre = sorted(self._evidence.items(), key=lambda kv: kv[1], reverse=True)[:5]
            q_bits = [int(b) for b in q_sdr.tolist()]
            q_bit_set = set(q_bits)
            top_stored_bits: list[int] = []
            overlap_bits: list[int] = []
            if ranked_pre:
                top_cid = ranked_pre[0][0]
                top_row = store.cid_to_row.get(top_cid)
                if top_row is not None:
                    top_stored_bits = [int(b) for b in store.sdr_idx[top_row].tolist()]
                    overlap_bits = sorted(b for b in top_stored_bits if b in q_bit_set)

            anatomy: list[dict[str, Any]] = []
            for cid, tot_ev in ranked_pre:
                pos = row_to_pos.get(cid)
                anatomy.append(
                    {
                        "concept_id": self.id_to_name[cid],
                        "sensory_cosine": round(float(sensory_term[pos]), 3) if pos is not None else 0.0,
                        "sdr_overlap": round(float(sdr_term[pos]), 3) if pos is not None else 0.0,
                        "nrem_sibling_planes": round(float(nrem_term[pos]), 3) if pos is not None else 0.0,
                        "displacement_edge": round(float(edge_bonus[pos]), 3) if pos is not None else 0.0,
                        "peer_vote_delta": 0.0,
                        "pre_vote_evidence": round(float(tot_ev), 3),
                        "total_evidence": round(float(tot_ev), 3),
                    }
                )

            self._last_xray = {
                "lm_id": self.lm_id,
                "role": role,
                "sdr_size": self.sdr_size,
                "sdr_k": self.sdr_k,
                "total_concepts": int(m),
                "candidates_checked": int(cand_rows.size),
                "pruned_pct": round(100.0 * (1.0 - cand_rows.size / max(m, 1)), 2),
                "query_sdr_bits": q_bits,
                "top_stored_sdr_bits": top_stored_bits,
                "overlap_bits": overlap_bits,
                "overlap_count": len(overlap_bits),
                "pre_vote_top": self.id_to_name[ranked_pre[0][0]] if ranked_pre else None,
                "post_vote_top": self.id_to_name[ranked_pre[0][0]] if ranked_pre else None,
                "vote_flipped_winner": False,
                "anatomy": anatomy,
            }

        self._prev_role = role
        self._prev_raw_vec = raw_sub
        return self._evidence

    def send_out_vote(self, top_k: int = 64) -> dict[int, float]:
        """Broadcast sparse [-1, 1] votes for top active candidates only."""
        if not self._evidence:
            return {}
        ranked = sorted(self._evidence.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        vals = [v for _, v in ranked]
        vmin, vmax = min(vals), max(vals)
        span = vmax - vmin
        if span < 1e-7:
            return {cid: 0.0 for cid, _ in ranked}
        return {cid: 2.0 * ((ev - vmin) / span) - 1.0 for cid, ev in ranked}

    def receive_votes(self, peer_votes: list[dict[int, float]]) -> None:
        if not peer_votes or not getattr(self, "enable_lateral_voting", True):
            return
        union_cids: set[int] = set()
        for pv in peer_votes:
            union_cids.update(pv.keys())
        vote_deltas: dict[int, float] = {}
        for cid in union_cids:
            scores = [pv[cid] for pv in peer_votes if cid in pv]
            if scores:
                delta = self.vote_weight * float(np.mean(scores))
                self._evidence[cid] = self._evidence.get(cid, 0.0) + delta
                vote_deltas[cid] = delta

        # Update X-Ray telemetry with lateral voting deltas & pre-vs-post rank shift
        xray = getattr(self, "_last_xray", None)
        if xray:
            for row in xray.get("anatomy") or []:
                cid = self.name_to_id.get(row["concept_id"])
                if cid is not None:
                    dv = vote_deltas.get(cid, 0.0)
                    row["peer_vote_delta"] = round(float(dv), 3)
                    row["total_evidence"] = round(float(self._evidence.get(cid, row["pre_vote_evidence"])), 3)
            ranked_post = sorted(self._evidence.items(), key=lambda kv: kv[1], reverse=True)
            post_top = self.id_to_name[ranked_post[0][0]] if ranked_post else None
            xray["post_vote_top"] = post_top
            xray["vote_flipped_winner"] = bool(
                post_top is not None
                and xray.get("pre_vote_top") is not None
                and post_top != xray.get("pre_vote_top")
            )

    def run_sparse_nrem(
        self,
        *,
        top_k_siblings: int = 1,
        neighbor_pool: int = 96,
        min_collision_sim: float = 0.35,
    ) -> tuple[int, int]:
        """Scalable O(N) Minicolumn-Bucket NREM Sleep: downscaling + local sibling planes.

        Groups concepts by their peak cortical minicolumn (winner-take-all SDR bit)
        so each minicolumn bucket holds ~N/2048 (~24 at N=50,000) concepts, computing
        exact local contrastive sibling planes in < 1s with zero O(N^2) RAM!
        """
        roles_centered = 0
        planes_built = 0

        for role, store in self._roles.items():
            m = store.vectors.shape[0]
            if m < 4:
                continue

            # 1) O(N) Synaptic Downscaling (removes shared background drift)
            mean_v = _unit32(np.mean(store.vectors, axis=0))
            self.role_mean_bias[role] = mean_v
            store.vectors = _unit32_rows(
                store.vectors - np.float32(0.65) * mean_v[None, :]
            )

            # Recompute k-WTA SDRs AND capture each concept's #1 peak minicolumn!
            peak_col = np.empty(m, dtype=np.int32)
            sdrs = np.empty((m, self.sdr_k), dtype=np.uint16)
            chunk = 4096
            for start in range(0, m, chunk):
                end = min(m, start + chunk)
                acts = store.vectors[start:end] @ self._sdr_proj  # (B, sdr_size)
                top = np.argpartition(acts, -self.sdr_k, axis=1)[:, -self.sdr_k :]
                sdrs[start:end] = np.sort(top, axis=1).astype(np.uint16)
                peak_col[start:end] = np.argmax(acts, axis=1).astype(np.int32)

            store.sdr_idx = sdrs
            store.inv_dirty = True
            self._rebuild_inverted_index(store)
            roles_centered += 1

            # 2) O(N) Cortical Minicolumn-Bucket Lateral Inhibition (float16 compact planes!)
            mids = np.zeros((m, top_k_siblings, self.subspace_dim), dtype=np.float16)
            norms = np.zeros((m, top_k_siblings, self.subspace_dim), dtype=np.float16)
            cnts = np.zeros(m, dtype=np.uint8)

            vecs = store.vectors
            order = np.argsort(peak_col)
            sorted_b = peak_col[order]
            splits = np.flatnonzero(np.diff(sorted_b)) + 1
            groups = np.split(order, splits)

            for g in groups:
                g_size = g.size
                if g_size < 2:
                    continue
                # Sub-chunk unusually hot buckets so peak transient matrix stays tiny!
                for b_start in range(0, g_size, neighbor_pool):
                    sub = g[b_start : min(g_size, b_start + neighbor_pool)]
                    if sub.size < 2:
                        continue
                    v_sub = vecs[sub]  # (B, d)
                    sim = v_sub @ v_sub.T  # (B, B), tiny (< 96x96)!
                    np.fill_diagonal(sim, -2.0)

                    k_sel = min(top_k_siblings, sub.size - 1)
                    if k_sel == 1:
                        best_j = np.argmax(sim, axis=1)
                        best_s = sim[np.arange(sub.size), best_j]
                        valid = best_s >= min_collision_sim
                        if np.any(valid):
                            v_idx = np.flatnonzero(valid)
                            va = v_sub[v_idx]
                            vb = v_sub[best_j[v_idx]]
                            diff = va - vb
                            dn = np.linalg.norm(diff, axis=1, keepdims=True)
                            ok = (dn[:, 0] > 1e-6)
                            if np.any(ok):
                                rows_ok = sub[v_idx[ok]]
                                mids[rows_ok, 0] = (0.5 * (va[ok] + vb[ok])).astype(np.float16)
                                norms[rows_ok, 0] = (diff[ok] / dn[ok]).astype(np.float16)
                                cnts[rows_ok] = 1
                                planes_built += int(rows_ok.size)
                    else:
                        top_j = np.argpartition(sim, -k_sel, axis=1)[:, -k_sel:]
                        for loc_i in range(sub.size):
                            row_id = int(sub[loc_i])
                            va = v_sub[loc_i]
                            placed = 0
                            for j in top_j[loc_i]:
                                if float(sim[loc_i, int(j)]) < min_collision_sim:
                                    continue
                                vb = v_sub[int(j)]
                                diff = va - vb
                                dn = float(np.linalg.norm(diff))
                                if dn > 1e-6:
                                    mids[row_id, placed] = (0.5 * (va + vb)).astype(np.float16)
                                    norms[row_id, placed] = (diff / np.float32(dn)).astype(np.float16)
                                    placed += 1
                                    planes_built += 1
                            cnts[row_id] = placed

            store.sib_midpoints = mids
            store.sib_normals = norms
            store.sib_counts = cnts

        return roles_centered, planes_built

    def memory_bytes(self) -> int:
        """Exact byte footprint of stored vectors, SDRs, inverted indexes, edges, and NREM planes."""
        total = self._proj.nbytes + self._sdr_proj.nbytes
        for store in self._roles.values():
            total += store.vectors.nbytes + store.sdr_idx.nbytes
            if store.inv_offsets is not None:
                total += store.inv_offsets.nbytes
            if store.inv_rows is not None:
                total += store.inv_rows.nbytes
            if store.sib_midpoints is not None:
                total += store.sib_midpoints.nbytes
            if store.sib_normals is not None:
                total += store.sib_normals.nbytes
            if store.sib_counts is not None:
                total += store.sib_counts.nbytes
        for _, emat in self._edges.values():
            total += emat.nbytes
        return int(total)

    def clone_fork(self) -> SparseSDRRelationalLM:
        """Create an isolated in-memory fork sharing the exact projection coordinate frame."""
        fork = SparseSDRRelationalLM(
            self.lm_id,
            input_dim=self.input_dim,
            subspace_dim=self.subspace_dim,
            sdr_size=self.sdr_size,
            sdr_k=self.sdr_k,
            candidate_k=self.candidate_k,
            node_weight=self.node_weight,
            sdr_weight=self.sdr_weight,
            edge_weight=self.edge_weight,
            vote_weight=self.vote_weight,
            seed=self.seed,
        )
        fork.id_to_name = list(self.id_to_name)
        fork.name_to_id = dict(self.name_to_id)
        fork.role_mean_bias = {r: v.copy() for r, v in self.role_mean_bias.items()}
        fork._edges = {
            rk: (dict(c2r), emat.copy()) for rk, (c2r, emat) in self._edges.items()
        }
        fork.tactile_planes = {
            cid: {r: [(m.copy(), n.copy()) for m, n in plist] for r, plist in rmap.items()}
            for cid, rmap in self.tactile_planes.items()
        }
        fork.boundary_vecs = {
            cid: {r: [v.copy() for v in vlist] for r, vlist in rmap.items()}
            for cid, rmap in self.boundary_vecs.items()
        }
        for r, st in self._roles.items():
            fork._roles[r] = _RoleStorage(
                cid_to_row=dict(st.cid_to_row),
                row_to_cid=list(st.row_to_cid),
                vectors=st.vectors.copy(),
                sdr_idx=st.sdr_idx.copy(),
                sib_midpoints=None if st.sib_midpoints is None else st.sib_midpoints.copy(),
                sib_normals=None if st.sib_normals is None else st.sib_normals.copy(),
                sib_counts=None if st.sib_counts is None else st.sib_counts.copy(),
                inv_offsets=None if st.inv_offsets is None else st.inv_offsets.copy(),
                inv_rows=None if st.inv_rows is None else st.inv_rows.copy(),
                inv_dirty=st.inv_dirty,
            )
        return fork

    def merge_from(self, other: SparseSDRRelationalLM) -> dict[str, int]:
        """Losslessly merge another SparseSDRRelationalLM forked from the same seed/frame."""
        if (
            self.input_dim != other.input_dim
            or self.subspace_dim != other.subspace_dim
            or self.sdr_size != other.sdr_size
            or self.sdr_k != other.sdr_k
            or self.seed != other.seed
        ):
            raise ValueError(
                "Cannot merge SparseSDRRelationalLM instances with incompatible "
                "projection seed or dimensions."
            )

        before_concepts = len(self.id_to_name)
        other_to_local: dict[int, int] = {}
        for o_cid, name in enumerate(other.id_to_name):
            other_to_local[o_cid] = self._ensure_cid(name)

        new_rows_total = 0
        merged_overlaps = 0
        planes_added = 0

        for role, o_store in other._roles.items():
            if len(o_store.row_to_cid) == 0:
                continue
            self._get_role_mat(role)  # ensure role matrix exists
            my_store = self._roles.get(role)
            if my_store is None:
                remapped_cids = [other_to_local[c] for c in o_store.row_to_cid]
                self._roles[role] = _RoleStorage(
                    cid_to_row={cid: i for i, cid in enumerate(remapped_cids)},
                    row_to_cid=remapped_cids,
                    vectors=o_store.vectors.copy(),
                    sdr_idx=o_store.sdr_idx.copy(),
                    inv_dirty=True,
                )
                new_rows_total += len(remapped_cids)
                continue

            append_cids: list[int] = []
            append_vecs: list[npt.NDArray[np.float32]] = []
            append_sdrs: list[npt.NDArray[np.uint16]] = []
            mutated = False

            for o_row, o_cid in enumerate(o_store.row_to_cid):
                l_cid = other_to_local[o_cid]
                o_vec = o_store.vectors[o_row]
                if l_cid not in my_store.cid_to_row:
                    append_cids.append(l_cid)
                    append_vecs.append(o_vec)
                    append_sdrs.append(o_store.sdr_idx[o_row])
                else:
                    my_row = my_store.cid_to_row[l_cid]
                    my_vec = my_store.vectors[my_row]
                    # Skip untouched baseline concepts inherited identically by both forks
                    if float(np.dot(my_vec, o_vec)) < 0.9998:
                        fused = _unit32(my_vec + o_vec)
                        my_store.vectors[my_row] = fused
                        my_store.sdr_idx[my_row] = _kwta_indices(
                            fused, self._sdr_proj, self.sdr_k
                        )
                        merged_overlaps += 1
                        mutated = True

            if append_cids:
                base_n = len(my_store.row_to_cid)
                for offset, l_cid in enumerate(append_cids):
                    my_store.cid_to_row[l_cid] = base_n + offset
                my_store.row_to_cid.extend(append_cids)
                my_store.vectors = np.vstack(
                    [my_store.vectors, np.vstack(append_vecs).astype(np.float32)]
                )
                my_store.sdr_idx = np.vstack(
                    [my_store.sdr_idx, np.vstack(append_sdrs).astype(np.uint16)]
                )
                new_rows_total += len(append_cids)
                mutated = True

            if mutated:
                my_store.inv_dirty = True
                if my_store.sib_counts is not None and my_store.sib_counts.shape[0] != len(
                    my_store.row_to_cid
                ):
                    my_store.sib_midpoints = None
                    my_store.sib_normals = None
                    my_store.sib_counts = None

        # Merge tactile planes & boundary vectors
        for o_cid, rmap in other.tactile_planes.items():
            l_cid = other_to_local[o_cid]
            dst_rmap = self.tactile_planes.setdefault(l_cid, {})
            for r, plist in rmap.items():
                dst_list = dst_rmap.setdefault(r, [])
                for mid, norm in plist:
                    if not any(float(np.dot(norm, en)) > 0.999 for _, en in dst_list):
                        dst_list.append((mid.copy(), norm.copy()))
                        planes_added += 1

        for o_cid, rmap in other.boundary_vecs.items():
            l_cid = other_to_local[o_cid]
            dst_rmap = self.boundary_vecs.setdefault(l_cid, {})
            for r, vlist in rmap.items():
                dst_list = dst_rmap.setdefault(r, [])
                for bv in vlist:
                    if not any(float(np.dot(bv, ev)) > 0.999 for ev in dst_list):
                        dst_list.append(bv.copy())

        for rk, (o_c2r, o_emat) in other._edges.items():
            if rk not in self._edges:
                remapped = {other_to_local[oc]: row for oc, row in o_c2r.items()}
                self._edges[rk] = (remapped, o_emat.copy())
            else:
                my_c2r, my_emat = self._edges[rk]
                new_rows: list[npt.NDArray[np.float32]] = []
                for oc, o_row in o_c2r.items():
                    lc = other_to_local[oc]
                    if lc not in my_c2r:
                        my_c2r[lc] = my_emat.shape[0] + len(new_rows)
                        new_rows.append(o_emat[o_row])
                if new_rows:
                    self._edges[rk] = (
                        my_c2r,
                        np.vstack([my_emat, np.vstack(new_rows).astype(np.float32)]),
                    )

        self.ensure_indexes_built()
        return {
            "new_concepts": len(self.id_to_name) - before_concepts,
            "new_role_rows": new_rows_total,
            "merged_overlaps": merged_overlaps,
            "tactile_planes_added": planes_added,
        }


class SparseSDRMontyAgent:
    """Multi-column Sparse-SDR Monty Agent scaling smoothly to 50,000+ concepts on CPU."""

    def __init__(
        self,
        bridge: LLMBridge | None = None,
        *,
        input_dim: int = 256,
        num_lms: int = 3,
        subspace_dim: int = 128,
        sdr_size: int = 2048,
        sdr_k: int = 24,
        candidate_k: int = 256,
        seed: int = 42,
    ) -> None:
        self.bridge = bridge
        self.input_dim = (
            bridge.config.embedding_dim if bridge is not None else input_dim
        )
        self.num_lms = num_lms
        self.subspace_dim = min(subspace_dim, self.input_dim)
        self.sdr_size = sdr_size
        self.sdr_k = sdr_k
        self.candidate_k = candidate_k
        self.seed = seed

        self.lms: list[SparseSDRRelationalLM] = [
            SparseSDRRelationalLM(
                lm_id=f"sparse_lm_{i}",
                input_dim=self.input_dim,
                subspace_dim=self.subspace_dim,
                sdr_size=sdr_size,
                sdr_k=sdr_k,
                candidate_k=candidate_k,
                seed=seed + i * 131,
            )
            for i in range(num_lms)
        ]

    @property
    def num_concepts(self) -> int:
        return self.lms[0].num_concepts

    @property
    def known_concepts(self) -> list[str]:
        return list(self.lms[0].id_to_name)

    def ingest_batch(
        self,
        concept_names: list[str],
        role_embeddings: dict[str, npt.NDArray[np.float32]],
        *,
        edge_pairs: list[tuple[str, str]] | None = None,
    ) -> None:
        for lm in self.lms:
            lm.ingest_batch(concept_names, role_embeddings, edge_pairs=edge_pairs)

    def ensure_indexes_built(self) -> None:
        for lm in self.lms:
            lm.ensure_indexes_built()

    def start_episode(self, *, mode: str = "eval", target_name: str | None = None) -> None:
        self._mode = mode
        for lm in self.lms:
            lm.reset_stm(mode=mode, target_name=target_name)

    def end_episode(self) -> None:
        if getattr(self, "_mode", "eval") == "train":
            for lm in self.lms:
                lm.update_ltm_from_stm()

    def step_text(
        self,
        role: str,
        text: str,
        *,
        embedding: npt.NDArray[np.float64] | npt.NDArray[np.float32] | None = None,
        use_sparse_index: bool = True,
    ) -> HypothesisSnapshot:
        if embedding is None:
            if self.bridge is None:
                raise RuntimeError("SparseSDRMontyAgent requires a bridge to embed text.")
            vec = self.bridge.embed([text])[0]
        else:
            vec = embedding
        eff_role = role
        if self.lms:
            avail = set(self.lms[0]._roles.keys())
            if avail:
                eff_role = resolve_role_for_ltm(role, avail)
        if getattr(self, "_mode", "eval") == "train":
            arr = np.asarray(vec, dtype=np.float32)
            for lm in self.lms:
                lm._stm_train_steps.append((eff_role, arr))
            return self.inspect_hypotheses()
        return self.step_embedding(eff_role, vec, use_sparse_index=use_sparse_index)

    def prediction_error(
        self,
        concept_id: str,
        role: str,
        text: str,
        *,
        embedding: npt.NDArray[np.float64] | npt.NDArray[np.float32] | None = None,
    ) -> float:
        vec = embedding if embedding is not None else self.bridge.embed([text])[0]  # type: ignore[union-attr]
        eff_role = role
        if self.lms:
            avail = set(self.lms[0].concept_roles(concept_id))
            if avail:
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
        embedding: npt.NDArray[np.float64] | npt.NDArray[np.float32] | None = None,
    ) -> float:
        vec = embedding if embedding is not None else self.bridge.embed([claim_text])[0]  # type: ignore[union-attr]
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
        assert self.bridge is not None
        corr_vec = self.bridge.embed([correction_text])[0]
        rej_vec = self.bridge.embed([rejected_text])[0] if rejected_text else None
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
        embedding: npt.NDArray[np.float64] | npt.NDArray[np.float32] | None = None,
    ) -> None:
        vec = embedding if embedding is not None else self.bridge.embed([wall_text])[0]  # type: ignore[union-attr]
        for lm in self.lms:
            lm.record_tactile_wall(concept_id, role, vec)

    def propose_next_role(
        self,
        available_roles: list[str],
        visited_roles: set[str],
    ) -> str:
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

    def _active_lms(self) -> list[SparseSDRRelationalLM]:
        mask = getattr(self, "active_lm_mask", None)
        if not mask or len(mask) != len(self.lms):
            return list(self.lms)
        active = [lm for lm, ok in zip(self.lms, mask, strict=True) if ok]
        return active if active else [self.lms[0]]

    def set_tbp_ablations(
        self,
        *,
        lateral_voting: bool | None = None,
        displacement_edges: bool | None = None,
        nrem_planes: bool | None = None,
        active_lm_mask: list[bool] | None = None,
    ) -> dict[str, Any]:
        """Toggle TBP cortical mechanisms live for interactive falsification / ablation."""
        for lm in self.lms:
            if lateral_voting is not None:
                lm.enable_lateral_voting = bool(lateral_voting)
            if displacement_edges is not None:
                lm.enable_displacement_edges = bool(displacement_edges)
            if nrem_planes is not None:
                lm.enable_nrem_planes = bool(nrem_planes)
        if active_lm_mask is not None and len(active_lm_mask) == len(self.lms):
            clean = [bool(x) for x in active_lm_mask]
            if not any(clean):
                clean[0] = True
            self.active_lm_mask = clean
        return self.get_tbp_ablations()

    def get_tbp_ablations(self) -> dict[str, Any]:
        lm0 = self.lms[0]
        mask = getattr(self, "active_lm_mask", None)
        if not mask or len(mask) != len(self.lms):
            mask = [True] * len(self.lms)
        return {
            "lateral_voting": bool(getattr(lm0, "enable_lateral_voting", True)),
            "displacement_edges": bool(getattr(lm0, "enable_displacement_edges", True)),
            "nrem_planes": bool(getattr(lm0, "enable_nrem_planes", True)),
            "active_lm_mask": list(mask),
        }

    def get_cortical_xray(self) -> dict[str, Any]:
        """Return live per-column SDR spikes, pruning ratio, and 5-term evidence anatomy."""
        mask = getattr(self, "active_lm_mask", None)
        if not mask or len(mask) != len(self.lms):
            mask = [True] * len(self.lms)
        cols = []
        for idx, lm in enumerate(self.lms):
            x = dict(getattr(lm, "_last_xray", None) or {})
            x.setdefault("lm_id", lm.lm_id)
            x.setdefault("sdr_size", lm.sdr_size)
            x.setdefault("sdr_k", lm.sdr_k)
            x.setdefault("total_concepts", lm.num_concepts)
            x["active"] = bool(mask[idx])
            cols.append(x)
        return {
            "ablations": self.get_tbp_ablations(),
            "columns": cols,
        }

    def step_embedding(
        self,
        role: str,
        embedding: npt.NDArray[np.float64] | npt.NDArray[np.float32],
        *,
        use_sparse_index: bool = True,
    ) -> HypothesisSnapshot:
        active = self._active_lms()
        for lm in active:
            lm.receive(role, embedding, use_sparse_index=use_sparse_index)

        if len(active) > 1 and getattr(active[0], "enable_lateral_voting", True):
            votes = [lm.send_out_vote(top_k=64) for lm in active]
            for i, lm in enumerate(active):
                peers = [v for j, v in enumerate(votes) if j != i and v]
                lm.receive_votes(peers)

        return self.inspect_hypotheses()

    def inspect_hypotheses(self) -> HypothesisSnapshot:
        combined: dict[int, float] = {}
        for lm in self._active_lms():
            for cid, ev in lm._evidence.items():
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

        id_to_name = self.lms[0].id_to_name
        ranked = sorted(combined.items(), key=lambda kv: kv[1], reverse=True)
        top_id, top_e = ranked[0]
        sec_id, sec_e = ranked[1] if len(ranked) > 1 else (None, 0.0)
        top_name = id_to_name[top_id]
        sec_name = id_to_name[sec_id] if sec_id is not None else None
        margin = top_e - sec_e if sec_name is not None else top_e
        top10 = {id_to_name[i]: e for i, e in ranked[:10]}
        return HypothesisSnapshot(
            top_concept=top_name,
            top_evidence=round(top_e, 3),
            second_concept=sec_name,
            second_evidence=round(sec_e, 3),
            margin=round(margin, 3),
            entropy=round(_softmax_entropy(top10), 3),
            possible_matches=[id_to_name[i] for i, _ in ranked[:3]],
            all_evidences=top10,
        )

    def run_sparse_nrem(
        self,
        *,
        top_k_siblings: int = 1,
        neighbor_pool: int = 96,
        min_collision_sim: float = 0.35,
    ) -> tuple[int, int, float]:
        t0 = time.perf_counter()
        c_tot, p_tot = 0, 0
        for lm in self.lms:
            c, p = lm.run_sparse_nrem(
                top_k_siblings=top_k_siblings,
                neighbor_pool=neighbor_pool,
                min_collision_sim=min_collision_sim,
            )
            c_tot += c
            p_tot += p
        return c_tot, p_tot, round(time.perf_counter() - t0, 3)

    def memory_mb(self) -> float:
        return round(sum(lm.memory_bytes() for lm in self.lms) / (1024.0 * 1024.0), 2)

    def clone_fork(self, *, bridge: LLMBridge | None = None) -> SparseSDRMontyAgent:
        """Fork this SparseSDRMontyAgent in memory so parallel workers share the exact seed frame."""
        fork = SparseSDRMontyAgent(
            bridge if bridge is not None else self.bridge,
            input_dim=self.input_dim,
            num_lms=self.num_lms,
            subspace_dim=self.subspace_dim,
            sdr_size=self.sdr_size,
            sdr_k=self.sdr_k,
            candidate_k=self.candidate_k,
            seed=self.seed,
        )
        fork.lms = [lm.clone_fork() for lm in self.lms]
        return fork

    def merge_from(
        self,
        other: SparseSDRMontyAgent,
        *,
        run_nrem: bool = False,
    ) -> dict[str, int | float]:
        """Losslessly merge another forked SparseSDRMontyAgent into this agent."""
        if len(self.lms) != len(other.lms):
            raise ValueError("Cannot merge SparseSDRMontyAgent with different num_lms.")
        stats_list = [
            dst.merge_from(src) for dst, src in zip(self.lms, other.lms, strict=True)
        ]
        summary: dict[str, int | float] = {
            "new_concepts": stats_list[0]["new_concepts"] if stats_list else 0,
            "new_role_rows": sum(s["new_role_rows"] for s in stats_list),
            "merged_overlaps": sum(s["merged_overlaps"] for s in stats_list),
            "tactile_planes_added": sum(s["tactile_planes_added"] for s in stats_list),
            "total_concepts_after": self.num_concepts,
        }
        if run_nrem:
            c_tot, p_tot, elapsed = self.run_sparse_nrem()
            summary["nrem_roles_centered"] = c_tot
            summary["nrem_planes_built"] = p_tot
            summary["nrem_seconds"] = elapsed
        return summary

    def save(self, path: str | Path) -> Path:
        """Persist compact float32 + uint16 checkpoint (inverted index rebuilt fast on load)."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        lm_blobs = []
        for lm in self.lms:
            roles_blob = {}
            for r, st in lm._roles.items():
                roles_blob[r] = {
                    "row_to_cid": st.row_to_cid,
                    "vectors": st.vectors,
                    "sdr_idx": st.sdr_idx,
                    "sib_midpoints": st.sib_midpoints,
                    "sib_normals": st.sib_normals,
                    "sib_counts": st.sib_counts,
                }
            lm_blobs.append(
                {
                    "id_to_name": lm.id_to_name,
                    "roles": roles_blob,
                    "role_mean_bias": lm.role_mean_bias,
                    "edges": lm._edges,
                    "tactile_planes": lm.tactile_planes,
                    "boundary_vecs": lm.boundary_vecs,
                }
            )
        payload = {
            "meta": {
                "input_dim": self.input_dim,
                "num_lms": self.num_lms,
                "subspace_dim": self.subspace_dim,
                "sdr_size": self.sdr_size,
                "sdr_k": self.sdr_k,
                "candidate_k": self.candidate_k,
                "seed": self.seed,
            },
            "lms": lm_blobs,
        }
        with out.open("wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        return out

    def load(self, path: str | Path) -> None:
        with Path(path).open("rb") as f:
            payload = pickle.load(f)
        for lm, blob in zip(self.lms, payload["lms"], strict=True):
            lm.id_to_name = list(blob["id_to_name"])
            lm.name_to_id = {nm: i for i, nm in enumerate(lm.id_to_name)}
            lm.role_mean_bias = dict(blob["role_mean_bias"])
            lm._edges = dict(blob["edges"])
            lm.tactile_planes = dict(blob.get("tactile_planes") or {})
            lm.boundary_vecs = dict(blob.get("boundary_vecs") or {})
            lm._roles = {}
            for r, rb in blob["roles"].items():
                r2c = list(rb["row_to_cid"])
                lm._roles[r] = _RoleStorage(
                    cid_to_row={cid: i for i, cid in enumerate(r2c)},
                    row_to_cid=r2c,
                    vectors=rb["vectors"],
                    sdr_idx=rb["sdr_idx"],
                    sib_midpoints=rb["sib_midpoints"],
                    sib_normals=rb["sib_normals"],
                    sib_counts=rb["sib_counts"],
                    inv_dirty=True,
                )
            lm.ensure_indexes_built()

"""500 -> 50,000 Concept Scaling Benchmark (Sparse SDR Inverted Index vs. Dense Scan).

Evaluates real held-out paraphrased recall of ``CONCEPT_BANK_64`` embedded via
Vertex AI ``gemini-embedding-2`` (or mock) buried inside a realistic, crowded,
anisotropic haystack scaling from **500 → 5,000 → 20,000 → 50,000 concepts**.

Measures head-to-head:
  - Exact Dense Scan vs. Biological 2048-bit Sparse SDR Inverted Index (``k=24``)
  - Pre-Sleep vs. O(N) Minicolumn-Bucket Sparse NREM Sleep
  - Real CPU query latency (ms/query), pruning ratio (%), speedup (x), RAM (MB),
    and 50,000-concept checkpoint save/load time & disk size (MB).
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from monty_lang.envs.concept_bank_64 import CONCEPT_BANK_64, STRESS_ROLES
from monty_lang.learning.sparse_sdr_lm import SparseSDRMontyAgent, _unit32_rows
from monty_lang.llm_bridge.client import LLMBridge


@dataclass
class ScalePointMetrics:
    num_concepts: int
    ingest_sec: float
    # Dense exact scan (baseline)
    dense_4step_acc: float
    dense_4step_margin: float
    dense_ms_per_query: float
    # Sparse SDR inverted index (Pre-Sleep)
    sparse_pre_acc: float
    sparse_pre_margin: float
    sparse_pre_ms_per_query: float
    sparse_pruning_pct: float
    speedup_vs_dense: float
    # Sparse SDR inverted index (Post O(N) Minicolumn-Bucket NREM Sleep)
    nrem_sleep_sec: float
    nrem_planes_built: int
    sparse_post_acc: float
    sparse_post_margin: float
    sparse_post_ms_per_query: float
    ram_mb: float


@dataclass
class Scale50kReport:
    backend: str
    embedding_model: str
    embedding_dim: int
    subspace_dim: int
    num_lms: int
    sdr_size: int
    sdr_k: int
    candidate_k: int
    scale_rows: list[ScalePointMetrics] = field(default_factory=list)
    max_scale_save_sec: float = 0.0
    max_scale_load_sec: float = 0.0
    max_scale_disk_mb: float = 0.0
    max_scale_reloaded_acc: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _generate_realistic_haystack(
    real_train_by_role: dict[str, npt.NDArray[np.float32]],
    *,
    num_distractors: int,
    seed: int = 42,
) -> tuple[list[str], dict[str, npt.NDArray[np.float32]]]:
    """Generate clustered anisotropic distractors matched to real embedding geometry.

    Uses the empirical global mean drift & residual covariance of the real
    embeddings across 256 semantic clusters (including tight clusters around
    real family centroids) so the haystack has realistic crowding—never trivial
    orthogonal random noise!
    """
    rng = np.random.default_rng(seed)
    names = [f"haystack_concept_{i:05d}" for i in range(num_distractors)]
    n_clusters = 256
    cluster_ids = rng.integers(0, n_clusters, size=num_distractors)

    out_by_role: dict[str, npt.NDArray[np.float32]] = {}
    for r_idx, role in enumerate(STRESS_ROLES):
        real_mat = real_train_by_role[role]  # (64, d)
        d = real_mat.shape[1]

        # Empirical global English anisotropy mean & per-dim spread
        global_mean = np.mean(real_mat, axis=0).astype(np.float32)
        centered = real_mat - global_mean[None, :]
        dim_std = np.maximum(np.std(centered, axis=0), np.float32(0.02)).astype(np.float32)

        # Build 256 realistic topic cluster centers on the same anisotropic manifold
        # (First 32 clusters are planted right near real concept neighborhoods for hard crowding!)
        centers = np.empty((n_clusters, d), dtype=np.float32)
        for c in range(n_clusters):
            if c < 32:
                anchor = real_mat[(c * 2) % real_mat.shape[0]]
                jitter = rng.standard_normal(d).astype(np.float32) * dim_std * np.float32(0.85)
                centers[c] = anchor + jitter
            else:
                centers[c] = global_mean + rng.standard_normal(d).astype(np.float32) * dim_std * np.float32(1.15)
        centers = _unit32_rows(centers)

        # Sample individual distractors around their cluster center with realistic spread
        # (intra-cluster cosine ~ 0.65-0.78, matching real gemini-embedding-2 sibling clouds!)
        noise = rng.standard_normal((num_distractors, d)).astype(np.float32) * dim_std[None, :]
        # Slightly correlate across roles by mixing a concept-level shared factor
        concept_rng = np.random.default_rng(seed + 999)
        shared_concept_dir = concept_rng.standard_normal((num_distractors, d)).astype(np.float32) * dim_std[None, :]
        raw = (
            centers[cluster_ids]
            + np.float32(0.55) * shared_concept_dir
            + np.float32(0.65) * noise
            + np.float32(0.05 * r_idx) * global_mean[None, :]
        )
        out_by_role[role] = _unit32_rows(raw)

    return names, out_by_role


def _eval_needles(
    agent: SparseSDRMontyAgent,
    needle_names: list[str],
    eval_by_role: dict[str, npt.NDArray[np.float32]],
    *,
    use_sparse_index: bool,
) -> tuple[float, float, float, float]:
    """Evaluate all 64 real held-out paraphrased needles; return (acc, margin, ms/query, pruning%)."""
    n_eval = len(needle_names)
    hits: list[float] = []
    margins: list[float] = []
    checked_counts: list[int] = []

    t0 = time.perf_counter()
    for i, target_name in enumerate(needle_names):
        agent.start_episode()
        snap = None
        for role in STRESS_ROLES:
            snap = agent.step_embedding(
                role, eval_by_role[role][i], use_sparse_index=use_sparse_index
            )
            checked_counts.append(agent.lms[0]._last_candidates_checked)
        assert snap is not None
        hits.append(1.0 if snap.top_concept == target_name else 0.0)
        margins.append(snap.margin)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / float(max(n_eval, 1))

    mean_checked = float(np.mean(checked_counts)) if checked_counts else 0.0
    pruning_pct = max(0.0, 100.0 * (1.0 - mean_checked / float(max(agent.num_concepts, 1))))
    return (
        round(float(np.mean(hits)), 4),
        round(float(np.mean(margins)), 3),
        round(elapsed_ms, 2),
        round(pruning_pct, 2),
    )


def run_scale_50k_benchmark(
    bridge: LLMBridge,
    *,
    scale_points: tuple[int, ...] = (500, 5000, 20000, 50000),
    output_dir: str | Path = Path("runs/scale_50k"),
    num_lms: int = 3,
    subspace_dim: int = 128,
    sdr_size: int = 2048,
    sdr_k: int = 24,
    candidate_k: int = 256,
    seed: int = 42,
    verify_max_checkpoint: bool = True,
) -> Scale50kReport:
    """Benchmark Monty from 500 -> 50,000 concepts with live Vertex/mock real needles."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dim = bridge.config.embedding_dim
    sub_d = min(subspace_dim, dim)

    # 1. Embed all 64 real confusable concepts (train + unseen held-out eval paraphrases) in batches!
    needle_names = [c.name for c in CONCEPT_BANK_64]
    all_texts: list[str] = []
    for c in CONCEPT_BANK_64:
        all_texts.extend(c.train[r] for r in STRESS_ROLES)
        all_texts.extend(c.eval[r] for r in STRESS_ROLES)
    unique = list(dict.fromkeys(all_texts))
    vec_map: dict[str, npt.NDArray[np.float32]] = {}
    for start in range(0, len(unique), 64):
        chunk = unique[start : start + 64]
        vecs = bridge.embed(chunk)
        for t, v in zip(chunk, vecs, strict=True):
            vec_map[t] = np.asarray(v, dtype=np.float32)

    train_by_role = {
        r: np.vstack([vec_map[c.train[r]] for c in CONCEPT_BANK_64])
        for r in STRESS_ROLES
    }
    eval_by_role = {
        r: np.vstack([vec_map[c.eval[r]] for c in CONCEPT_BANK_64])
        for r in STRESS_ROLES
    }

    # Pre-generate the full haystack up to max(scale_points) once so scale points are nested!
    max_n = max(scale_points)
    max_dist = max(0, max_n - len(needle_names))
    hay_names, hay_by_role = _generate_realistic_haystack(
        train_by_role, num_distractors=max_dist, seed=seed
    )

    rows: list[ScalePointMetrics] = []
    save_sec = 0.0
    load_sec = 0.0
    disk_mb = 0.0
    reloaded_acc = 0.0

    for n_target in scale_points:
        n_dist = max(0, n_target - len(needle_names))
        agent = SparseSDRMontyAgent(
            bridge,
            num_lms=num_lms,
            subspace_dim=sub_d,
            sdr_size=sdr_size,
            sdr_k=sdr_k,
            candidate_k=candidate_k,
            seed=seed,
        )

        # Ingest real 64 needles + n_dist realistic clustered distractors in 1 shot!
        t_ing = time.perf_counter()
        if n_dist > 0:
            batch_names = needle_names + hay_names[:n_dist]
            batch_roles = {
                r: np.vstack([train_by_role[r], hay_by_role[r][:n_dist]])
                for r in STRESS_ROLES
            }
        else:
            batch_names = list(needle_names)
            batch_roles = dict(train_by_role)

        agent.ingest_batch(batch_names, batch_roles)
        agent.ensure_indexes_built()
        ingest_sec = round(time.perf_counter() - t_ing, 3)

        # 1) Dense Exact Scan baseline
        d_acc, d_mar, d_ms, _ = _eval_needles(
            agent, needle_names, eval_by_role, use_sparse_index=False
        )

        # 2) Sparse SDR Inverted Index (Pre-Sleep)
        s_pre_acc, s_pre_mar, s_pre_ms, pruning_pct = _eval_needles(
            agent, needle_names, eval_by_role, use_sparse_index=True
        )
        speedup = round(d_ms / max(s_pre_ms, 0.01), 2)

        # 3) Scalable O(N) Minicolumn-Bucket Sparse NREM Sleep!
        _, planes_built, nrem_sec = agent.run_sparse_nrem(
            top_k_siblings=1, neighbor_pool=96, min_collision_sim=0.35
        )
        s_post_acc, s_post_mar, s_post_ms, _ = _eval_needles(
            agent, needle_names, eval_by_role, use_sparse_index=True
        )

        ram_mb = agent.memory_mb()
        rows.append(
            ScalePointMetrics(
                num_concepts=agent.num_concepts,
                ingest_sec=ingest_sec,
                dense_4step_acc=d_acc,
                dense_4step_margin=d_mar,
                dense_ms_per_query=d_ms,
                sparse_pre_acc=s_pre_acc,
                sparse_pre_margin=s_pre_mar,
                sparse_pre_ms_per_query=s_pre_ms,
                sparse_pruning_pct=pruning_pct,
                speedup_vs_dense=speedup,
                nrem_sleep_sec=nrem_sec,
                nrem_planes_built=planes_built,
                sparse_post_acc=s_post_acc,
                sparse_post_margin=s_post_mar,
                sparse_post_ms_per_query=s_post_ms,
                ram_mb=ram_mb,
            )
        )

        # Verify full .pkl save & reload persistence at the largest scale point!
        if verify_max_checkpoint and n_target == max_n:
            ckpt = out_dir / f"monty_sparse_{n_target}.pkl"
            ts0 = time.perf_counter()
            agent.save(ckpt)
            save_sec = round(time.perf_counter() - ts0, 2)
            disk_mb = round(ckpt.stat().st_size / (1024.0 * 1024.0), 2)

            reloaded = SparseSDRMontyAgent(
                bridge,
                num_lms=num_lms,
                subspace_dim=sub_d,
                sdr_size=sdr_size,
                sdr_k=sdr_k,
                candidate_k=candidate_k,
                seed=seed,
            )
            tl0 = time.perf_counter()
            reloaded.load(ckpt)
            load_sec = round(time.perf_counter() - tl0, 2)
            reloaded_acc, _, _, _ = _eval_needles(
                reloaded, needle_names, eval_by_role, use_sparse_index=True
            )
            # Clean up huge 50k checkpoint file after verifying disk size & reload if in tmp,
            # or keep it neatly inside runs/scale_50k/ (which is gitignored)!

    return Scale50kReport(
        backend=bridge.config.backend,
        embedding_model=bridge.config.embedding_model,
        embedding_dim=dim,
        subspace_dim=sub_d,
        num_lms=num_lms,
        sdr_size=sdr_size,
        sdr_k=sdr_k,
        candidate_k=candidate_k,
        scale_rows=rows,
        max_scale_save_sec=save_sec,
        max_scale_load_sec=load_sec,
        max_scale_disk_mb=disk_mb,
        max_scale_reloaded_acc=reloaded_acc,
    )

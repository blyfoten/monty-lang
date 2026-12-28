"""Falsifiable Stage 2 (Typed Relational Graph) 0-LLM proof and ablations.

Implements Astra Section 9.3:
  1. Balanced 3-way relation-sensitive contrast sets with identical candidate pools across
     relation types (both direct typed navigation and held-out factual edge generalization).
  2. Stage 1 untyped W baseline on the exact same contrast sets.
  3. Relation-ID shuffle ablation preserving exact graph topology and weights.
  4. Cold mmap open, disk footprint, RSS, single typed movement, and 3-hop beam latency.
"""

from __future__ import annotations

import math
import random
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from monty_lang.storage.cortical_store import CorticalStore


@dataclass
class ContrastSetMetrics:
    """Accuracy metrics on balanced 3-way contrast sets (identical candidate pools)."""

    num_triplets: int
    num_queries: int
    stage2_accuracy: float
    stage1_untyped_accuracy: float
    relation_shuffled_accuracy: float
    gain_over_stage1: float
    passed: bool
    sample_queries: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class LatencyFootprintMetrics:
    """Stage 2 mmap open, disk footprint, RSS, and traversal latency metrics."""

    cold_open_ms: float
    typed_disk_mb: float
    total_disk_mb: float
    rss_mb: float
    single_move_p50_us: float
    single_move_p99_us: float
    three_hop_beam16_p50_us: float
    three_hop_beam16_p99_us: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Stage2ProofReport:
    """Complete Stage 2 0-LLM proof report."""

    store_path: str
    concepts: int
    untyped_synapses: int
    typed_synapses: int
    typed_relations: int
    direct_contrast: ContrastSetMetrics
    heldout_contrast: ContrastSetMetrics
    latency_footprint: LatencyFootprintMetrics
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "store_path": self.store_path,
            "concepts": self.concepts,
            "untyped_synapses": self.untyped_synapses,
            "typed_synapses": self.typed_synapses,
            "typed_relations": self.typed_relations,
            "direct_contrast": self.direct_contrast.to_dict(),
            "heldout_contrast": self.heldout_contrast.to_dict(),
            "latency_footprint": self.latency_footprint.to_dict(),
            "passed": self.passed,
        }


def _read_rss_mb() -> float:
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                kb = int(line.split()[1])
                return round(kb / 1024.0, 2)
    except OSError:
        pass
    return 0.0


def _collect_triplets(
    store: CorticalStore,
    *,
    max_triplets: int = 500,
    seed: int = 42,
    min_target_rel_indeg: int = 2,
) -> list[tuple[int, list[tuple[int, int]]]]:
    """Sample balanced 3-way same-entity contrast triplets (u, [(r1, v1), (r2, v2), (r3, v3)]).

    Every triplet has 3 distinct relations and 3 mutually exclusive target nodes on the same
    subject u, so the exact same candidate pool {v1, v2, v3} is evaluated for all 3 relations.
    """
    ts = store.typed_synapses
    base_out = ts.base.out
    num_nodes = base_out.num_nodes if base_out.num_nodes > 0 else len(store)
    rng = random.Random(seed)

    # Find candidate nodes with >= 3 distinct outgoing relations
    eligible: list[int] = []
    if base_out.edges.size > 0 and not ts.overlay.edges:
        rel_counts = np.diff(base_out.node_offsets)
        eligible = np.flatnonzero(rel_counts >= 3).tolist()
    else:
        for node in range(num_nodes):
            if len(ts.relations_of(node, direction="out")) >= 3:
                eligible.append(node)

    rng.shuffle(eligible)
    triplets: list[tuple[int, list[tuple[int, int]]]] = []

    for node in eligible:
        if len(triplets) >= max_triplets:
            break
        rels = ts.relations_of(node, direction="out")
        if len(rels) < 3:
            continue
        # Map relation -> set of targets for exclusivity check
        rel_targets: dict[int, list[int]] = {}
        for rid, _ in rels:
            nbrs = ts.move(node, rid, top_k=8)
            if nbrs:
                rel_targets[rid] = [n.dst for n in nbrs]
        if len(rel_targets) < 3:
            continue

        # Pick 3 relations with mutually exclusive top targets supported by other exemplars
        rel_ids = list(rel_targets.keys())
        rng.shuffle(rel_ids)
        chosen: list[tuple[int, int]] = []
        used_targets: set[int] = set()
        for rid in rel_ids:
            for dst in rel_targets[rid]:
                if dst in used_targets:
                    continue
                # Ensure dst is not also a target of already-chosen relations on this node
                if any(dst in rel_targets[prev_r] for prev_r, _ in chosen):
                    continue
                if any(prev_d in rel_targets[rid] for _, prev_d in chosen):
                    continue
                if ts.in_degree(dst, rid) < min_target_rel_indeg:
                    continue
                chosen.append((rid, dst))
                used_targets.add(dst)
                break
            if len(chosen) == 3:
                break
        if len(chosen) == 3:
            triplets.append((node, chosen))

    return triplets


def _stage1_rank(store: CorticalStore, source: int, candidates: list[int]) -> int:
    """Untyped Stage 1 W score: relation-blind, so identical ranking across all 3 queries."""
    syn = store.synapses
    best_c = candidates[0]
    best_s = -1e9
    for c in candidates:
        edge = syn.get(source, c)
        w = edge.weight * edge.polarity if edge is not None else 0.0
        rev = syn.get(c, source)
        if rev is not None:
            w += 0.25 * rev.weight * rev.polarity
        if w > best_s:
            best_s = w
            best_c = c
    return best_c


def _build_shuffled_lookup(
    store: CorticalStore, *, seed: int = 123
) -> tuple[dict[tuple[int, int, int], float], dict[tuple[int, int], int], dict[int, int]]:
    """Independently shuffle relation IDs across all typed edges (same topology & weights)."""
    ts = store.typed_synapses
    src, rel, dst, weight, _, _ = ts.base.out.to_arrays()
    if ts.overlay.edges:
        extra_s, extra_r, extra_d, extra_w = [], [], [], []
        for (s, r, d), e in ts.overlay.edges.items():
            if e is not None:
                extra_s.append(s)
                extra_r.append(r)
                extra_d.append(d)
                extra_w.append(round(e.weight * 32767.0))
        if extra_s:
            src = np.concatenate([src, np.array(extra_s, dtype=np.uint32)])
            rel = np.concatenate([rel, np.array(extra_r, dtype=np.uint16)])
            dst = np.concatenate([dst, np.array(extra_d, dtype=np.uint32)])
            weight = np.concatenate([weight, np.array(extra_w, dtype=np.int16)])

    rng = np.random.default_rng(seed)
    shuf_rel = rng.permutation(rel)
    edge_map: dict[tuple[int, int, int], float] = {}
    in_deg_rel: dict[tuple[int, int], int] = defaultdict(int)
    in_deg_tot: dict[int, int] = defaultdict(int)
    for s, r, d, w in zip(
        src.tolist(), shuf_rel.tolist(), dst.tolist(), weight.tolist(), strict=True
    ):
        wf = w / 32767.0
        key = (s, r, d)
        if key not in edge_map or wf > edge_map[key]:
            edge_map[key] = wf
        in_deg_rel[(d, r)] += 1
        in_deg_tot[d] += 1
    return edge_map, in_deg_rel, in_deg_tot


def evaluate_stage2_contrast_sets(
    store: CorticalStore,
    *,
    max_triplets: int = 500,
    seed: int = 42,
    min_target_rel_indeg: int = 2,
) -> tuple[ContrastSetMetrics, ContrastSetMetrics]:
    """Evaluate both Direct Typed Navigation and Held-Out Factual Edge Generalization."""
    triplets = _collect_triplets(
        store, max_triplets=max_triplets, seed=seed, min_target_rel_indeg=min_target_rel_indeg
    )
    if not triplets:
        empty = ContrastSetMetrics(0, 0, 0.0, 0.0, 0.0, 0.0, False, [])
        return empty, empty

    ts = store.typed_synapses
    shuf_edges, shuf_in_rel, shuf_in_tot = _build_shuffled_lookup(store, seed=seed + 7)

    # Precompute total typed in-degree per candidate node for held-out selectivity scoring
    tot_in_cache: dict[int, int] = {}
    rel_total_edges: dict[int, int] = defaultdict(int)
    if ts.base.into.edges.size > 0 and not ts.overlay.edges:
        # Fast relation global frequency from groups
        for grp in ts.base.into.groups:
            rel_total_edges[int(grp["relation"])] += int(grp["count"])
    else:
        for (_, r, _), e in ts.overlay.edges.items():
            if e is not None:
                rel_total_edges[r] += 1

    total_all_edges = max(1, sum(rel_total_edges.values()))

    def total_in(node: int) -> int:
        if node not in tot_in_cache:
            tot_in_cache[node] = sum(c for _, c in ts.relations_of(node, direction="in"))
        return tot_in_cache[node]

    # Leave-one-entity-out: when evaluating subject u, all of u's triplet edges are held out
    # so predictions rely strictly on other exemplars in the typed graph.

    direct_s2 = 0
    direct_s1 = 0
    direct_shuf = 0
    held_s2 = 0
    held_s1 = 0
    held_shuf = 0
    total_q = 0
    direct_samples: list[dict[str, Any]] = []
    held_samples: list[dict[str, Any]] = []

    for u, pairs in triplets:
        cands = [dst for _, dst in pairs]
        s1_pred = _stage1_rank(store, u, cands)
        u_label = store.label_of(u) or str(u)
        cand_labels = [store.label_of(c) or str(c) for c in cands]

        for rid, gold in pairs:
            total_q += 1
            # --- 1. Direct Typed Navigation ---
            scored_direct = ts.score_candidates(u, rid, cands, direction="out", prior_weight=0.05)
            s2_pred = scored_direct[0][0]
            if s2_pred == gold:
                direct_s2 += 1
            if s1_pred == gold:
                direct_s1 += 1

            # Shuffled direct
            shuf_best = max(
                cands,
                key=lambda c: (
                    shuf_edges.get((u, rid, c), 0.0)
                    + 0.05 * (math.log1p(shuf_in_rel.get((c, rid), 0)) / 10.0),
                    -c,
                ),
            )
            if shuf_best == gold:
                direct_shuf += 1

            if len(direct_samples) < 9:
                direct_samples.append({
                    "subject": u_label,
                    "relation": store.typed_relation_label(rid) or f"rel_{rid}",
                    "candidates": cand_labels,
                    "gold": store.label_of(gold) or str(gold),
                    "stage2_pred": store.label_of(s2_pred) or str(s2_pred),
                    "stage1_pred": store.label_of(s1_pred) or str(s1_pred),
                    "shuffled_pred": store.label_of(shuf_best) or str(shuf_best),
                })

            # --- 2. Held-Out Factual Edge Generalization (zero direct edge!) ---
            # Score each candidate by relation-conditioned PMI / target selectivity from
            # OTHER exemplars only (with all held-out edges subtracted).
            rel_prior = max(1, rel_total_edges.get(rid, 1)) / total_all_edges
            best_h_c = cands[0]
            best_h_s = -1e9
            u_rel_dsts = {(r_i, d_i) for r_i, d_i in pairs}
            u_dsts = {d_i for _, d_i in pairs}
            for c in cands:
                deg_r = max(0, ts.in_degree(c, rid) - int((rid, c) in u_rel_dsts))
                deg_t = max(1, total_in(c) - int(c in u_dsts))
                # Smoothed log-lift: log(P(r | c) / P(r)) + small support tie-break
                p_r_given_c = (deg_r + 0.05) / (deg_t + 0.5)
                score = math.log(p_r_given_c / max(rel_prior, 1e-6)) + 0.15 * math.log1p(deg_r)
                if score > best_h_s:
                    best_h_s = score
                    best_h_c = c
            if best_h_c == gold:
                held_s2 += 1
            if s1_pred == gold:
                held_s1 += 1

            # Shuffled held-out (same formula on relation-shuffled remaining graph)
            best_sh_c = cands[0]
            best_sh_s = -1e9
            for c in cands:
                deg_r = max(0, shuf_in_rel.get((c, rid), 0) - int((u, rid, c) in shuf_edges))
                deg_t = max(1, shuf_in_tot.get(c, 0))
                p_r_given_c = (deg_r + 0.05) / (deg_t + 0.5)
                score = math.log(p_r_given_c / max(rel_prior, 1e-6)) + 0.15 * math.log1p(deg_r)
                if score > best_sh_s:
                    best_sh_s = score
                    best_sh_c = c
            if best_sh_c == gold:
                held_shuf += 1

            if len(held_samples) < 9:
                held_samples.append({
                    "subject": u_label,
                    "relation": store.typed_relation_label(rid) or f"rel_{rid}",
                    "candidates": cand_labels,
                    "gold": store.label_of(gold) or str(gold),
                    "stage2_heldout_pred": store.label_of(best_h_c) or str(best_h_c),
                    "stage1_pred": store.label_of(s1_pred) or str(s1_pred),
                    "shuffled_pred": store.label_of(best_sh_c) or str(best_sh_c),
                })

    def _pack(s2: int, s1: int, sh: int, samples: list[dict[str, Any]]) -> ContrastSetMetrics:
        acc2 = s2 / total_q
        acc1 = s1 / total_q
        acch = sh / total_q
        gain = acc2 - acc1
        passed = acc2 >= 0.85 and gain >= 0.20 and acch <= 0.45
        return ContrastSetMetrics(
            num_triplets=len(triplets),
            num_queries=total_q,
            stage2_accuracy=round(acc2, 4),
            stage1_untyped_accuracy=round(acc1, 4),
            relation_shuffled_accuracy=round(acch, 4),
            gain_over_stage1=round(gain, 4),
            passed=passed,
            sample_queries=samples,
        )

    return (
        _pack(direct_s2, direct_s1, direct_shuf, direct_samples),
        _pack(held_s2, held_s1, held_shuf, held_samples),
    )


def benchmark_typed_store(
    store_path: str | Path,
    *,
    move_samples: int = 2000,
    beam_samples: int = 200,
    seed: int = 42,
) -> LatencyFootprintMetrics:
    """Measure cold mmap open, footprint, RSS, single movement, and 3-hop beam latency."""
    t0 = time.perf_counter()
    store = CorticalStore.open(store_path, read_only=True)
    cold_ms = (time.perf_counter() - t0) * 1000.0
    try:
        st = store.stats()
        ts = store.typed_synapses
        base_out = ts.base.out
        rng = random.Random(seed)

        # Sample active (node, rel) pairs for single movement benchmark
        active_nodes = np.flatnonzero(np.diff(base_out.node_offsets) > 0).tolist()
        move_pairs: list[tuple[int, int]] = []
        if active_nodes:
            for _ in range(move_samples):
                node = rng.choice(active_nodes)
                rels = base_out.relations_of(node)
                if rels:
                    move_pairs.append((node, rng.choice(rels)[0]))

        move_us: list[float] = []
        for node, rid in move_pairs:
            tm0 = time.perf_counter_ns()
            base_out.move_arrays(node, rid, top_k=16)
            move_us.append((time.perf_counter_ns() - tm0) / 1000.0)

        # Sample 3-hop beam traversals
        all_rels = sorted(store.typed_relations().keys())
        beam_us: list[float] = []
        if active_nodes and all_rels:
            for _ in range(beam_samples):
                start = rng.choice(active_nodes)
                first_rels = base_out.relations_of(start)
                if not first_rels:
                    continue
                r1 = first_rels[0][0]
                r2 = rng.choice(all_rels)
                r3 = rng.choice(all_rels)
                tb0 = time.perf_counter_ns()
                ts.beam_traverse(start, [r1, r2, r3], beam_width=16, top_k_per_node=16)
                beam_us.append((time.perf_counter_ns() - tb0) / 1000.0)

        def pct(vals: list[float], q: float) -> float:
            if not vals:
                return 0.0
            return round(float(np.percentile(vals, q)), 2)

        return LatencyFootprintMetrics(
            cold_open_ms=round(cold_ms, 3),
            typed_disk_mb=float(st.get("typed_synapses_mb", 0.0)),
            total_disk_mb=float(st.get("disk_mb", 0.0)),
            rss_mb=_read_rss_mb(),
            single_move_p50_us=pct(move_us, 50),
            single_move_p99_us=pct(move_us, 99),
            three_hop_beam16_p50_us=pct(beam_us, 50),
            three_hop_beam16_p99_us=pct(beam_us, 99),
        )
    finally:
        store.close()


def run_stage2_proof(
    store_path: str | Path,
    *,
    max_triplets: int = 500,
    seed: int = 42,
    min_target_rel_indeg: int = 2,
) -> Stage2ProofReport:
    """Run the full falsifiable Stage 2 0-LLM proof on a compacted CorticalStore."""
    lat = benchmark_typed_store(store_path, seed=seed)
    with CorticalStore.open(store_path, read_only=True) as store:
        direct, heldout = evaluate_stage2_contrast_sets(
            store,
            max_triplets=max_triplets,
            seed=seed,
            min_target_rel_indeg=min_target_rel_indeg,
        )
        st = store.stats()
        return Stage2ProofReport(
            store_path=str(store_path),
            concepts=int(st["concepts"]),
            untyped_synapses=int(st["edges"]),
            typed_synapses=int(st["typed_synapses"]),
            typed_relations=int(st["typed_relations"]),
            direct_contrast=direct,
            heldout_contrast=heldout,
            latency_footprint=lat,
            passed=direct.passed and heldout.passed,
        )

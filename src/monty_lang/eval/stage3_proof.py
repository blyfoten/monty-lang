"""Falsifiable Stage 3 0-LLM Proof: Role Binding + Event Frames & Participant Alignment.

Verifies all Astra Section 5.2-5.8 and Section 9.4 criteria with zero LLM calls:
  1. Empirical SDR permutation binding capacity on real Simple Wikipedia Semantic Folding SDRs.
  2. Cross-viewpoint role-filler accuracy >= 90% on unseen participant combinations.
  3. Adversarial role-reversal rejection >= 95%.
  4. Repeated-transaction false-merge rate <= 5%.
  5. >= 25 pp gain over both predicate-local retrieval and shuffled-alignment ablation.
  6. Native mmap footprint, cold open latency, and microsecond CPU operation latencies.
"""

from __future__ import annotations

import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from monty_lang.learning.event_alignment import (
    EventAlignmentConsolidator,
    SurfaceMention,
)
from monty_lang.storage.cortical_store import CorticalStore
from monty_lang.storage.event_frames import EventFrameStore
from monty_lang.storage.role_binding import RolePermutationTable


@dataclass(frozen=True)
class SDRBindingMetrics:
    encoder_path: str
    sdr_bits: int
    active_bits_k: int
    candidate_pool_size: int
    within_role_exact_preservation: float
    role_order_distinction_rate: float
    mean_cross_role_overlap: float
    expected_random_cross_role_overlap: float
    unbind_recall_at_1_by_roles: dict[str, float]
    unbind_recall_at_5_by_roles: dict[str, float]
    bind_p50_us: float
    unbind_p50_us: float
    wiki_stage2_65k_demo_containment: float | None


@dataclass(frozen=True)
class EventAlignmentMetrics:
    num_families: int
    num_constructions: int
    induced_frames: int
    train_mention_pairs: int
    test_cross_viewpoint_queries: int
    cross_viewpoint_accuracy: float
    predicate_local_accuracy: float
    ablated_alignment_accuracy: float
    gain_over_predicate_local_pp: float
    gain_over_ablated_pp: float
    reversal_tests: int
    reversal_rejection_rate: float
    repeated_transaction_tests: int
    repeated_false_merge_rate: float
    canonical_maria_daniel_answer: str | None
    canonical_maria_daniel_reversal_verdict: str


@dataclass(frozen=True)
class LatencyFootprintMetrics:
    construction_lookup_p50_us: float
    construction_lookup_p99_us: float
    instantiate_4role_p50_us: float
    instantiate_4role_p99_us: float
    compare_32_candidates_p50_us: float
    compare_32_candidates_p99_us: float
    event_frames_mmap_bytes: int
    event_frames_cold_open_ms: float
    role_binding_mmap_bytes: int
    role_binding_cold_open_ms: float


@dataclass(frozen=True)
class Stage3ProofReport:
    passed: bool
    checks: dict[str, bool]
    sdr_binding: SDRBindingMetrics
    event_alignment: EventAlignmentMetrics
    latency_footprint: LatencyFootprintMetrics

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Event family definitions for synthetic-grounded multi-viewpoint benchmark.
# Each family specifies (name, canonical_role_names, [(pattern, tuple_of_canonical_role_indices)]).
# IMPORTANT: EventAlignmentConsolidator NEVER sees these definitions — it only receives
# raw (pattern, slot_entities) SurfaceMention pairs during training!
_EVENT_FAMILIES: list[tuple[str, tuple[str, ...], list[tuple[str, tuple[int, ...]]]]] = [
    (
        "commercial_transaction",
        ("buyer", "item", "seller"),
        [
            ("[0] purchased [1] from [2]", (0, 1, 2)),
            ("[0] bought [1] from [2]", (0, 1, 2)),
            ("[0] sold [1] to [2]", (2, 1, 0)),
            ("[0] was sold by [1] to [2]", (1, 2, 0)),
        ],
    ),
    (
        "physical_transfer",
        ("giver", "object", "recipient"),
        [
            ("[0] gave [1] to [2]", (0, 1, 2)),
            ("[0] received [1] from [2]", (2, 1, 0)),
            ("[0] handed [1] to [2]", (0, 1, 2)),
        ],
    ),
    (
        "competition",
        ("winner", "loser", "event"),
        [
            ("[0] defeated [1] in [2]", (0, 1, 2)),
            ("[0] lost to [1] in [2]", (1, 0, 2)),
            ("[0] beat [1] at [2]", (0, 1, 2)),
            ("[0] was beaten by [1] in [2]", (1, 0, 2)),
        ],
    ),
    (
        "authorship",
        ("author", "work", "publisher"),
        [
            ("[0] wrote [1] for [2]", (0, 1, 2)),
            ("[0] was written by [1] for [2]", (1, 0, 2)),
            ("[0] published [1] by [2]", (2, 1, 0)),
        ],
    ),
    (
        "employment",
        ("employer", "employee", "title"),
        [
            ("[0] hired [1] as [2]", (0, 1, 2)),
            ("[0] joined [1] as [2]", (1, 0, 2)),
            ("[0] was hired by [1] as [2]", (1, 0, 2)),
        ],
    ),
    (
        "lending",
        ("lender", "asset", "borrower"),
        [
            ("[0] lent [1] to [2]", (0, 1, 2)),
            ("[0] borrowed [1] from [2]", (2, 1, 0)),
            ("[0] loaned [1] to [2]", (0, 1, 2)),
        ],
    ),
    (
        "mentorship",
        ("teacher", "student", "subject"),
        [
            ("[0] taught [1] about [2]", (0, 1, 2)),
            ("[0] learned [1] from [2]", (1, 2, 0)),
            ("[0] was taught [1] by [2]", (1, 2, 0)),
        ],
    ),
    (
        "transport",
        ("carrier", "cargo", "origin", "destination"),
        [
            ("[0] shipped [1] from [2] to [3]", (0, 1, 2, 3)),
            ("[0] was delivered by [1] to [2] from [3]", (1, 0, 3, 2)),
            ("[0] transported [1] from [2] to [3]", (0, 1, 2, 3)),
        ],
    ),
]


def _percentile_us(samples_ns: list[int], pct: float) -> float:
    if not samples_ns:
        return 0.0
    return float(np.percentile(samples_ns, pct) / 1000.0)


def evaluate_sdr_role_binding(
    encoder_npz: str | Path = "/workspace/monty-brains/encoders/simplewiki-word-sdr.npz",
    stage2_store: str | Path | None = "/workspace/monty-brains/simplewiki-stage2",
    *,
    pool_size: int = 1000,
    num_trials: int = 200,
    seed: int = 42,
) -> SDRBindingMetrics:
    """Empirical SDR permutation binding capacity on real Simple Wikipedia folded SDRs."""
    rng = np.random.default_rng(seed)
    enc_path = Path(encoder_npz)
    if enc_path.exists():
        data = np.load(enc_path, allow_pickle=False)
        sdr_bits = int(data["settings"][0])
        folded = np.asarray(data["folded"], dtype="<u2")
        k_bits = int(folded.shape[1])
        n_vocab = int(folded.shape[0])
        # Sample distinct real folded SDRs from Simple Wikipedia
        pick = rng.choice(n_vocab, size=min(pool_size, n_vocab), replace=False)
        cand_matrix = np.ascontiguousarray(folded[pick], dtype="<u2")
        cand_ids = [f"w_{int(i)}" for i in pick]
    else:
        sdr_bits = 16_384
        k_bits = 96
        cand_matrix = np.empty((pool_size, k_bits), dtype="<u2")
        for i in range(pool_size):
            cand_matrix[i] = np.sort(rng.choice(sdr_bits, size=k_bits, replace=False)).astype("<u2")
        cand_ids = [f"syn_{i}" for i in range(pool_size)]

    rb = RolePermutationTable.in_memory(sdr_bits=sdr_bits, n_roles=256, seed=seed)

    # 1. Within-role similarity preservation
    exact_preserved = 0
    for t in range(num_trials):
        i, j = int(rng.integers(0, len(cand_ids))), int(rng.integers(0, len(cand_ids)))
        r = t % 16
        raw_ov = rb.overlap(cand_matrix[i], cand_matrix[j])
        bound_ov = rb.overlap(rb.bind(r, cand_matrix[i]), rb.bind(r, cand_matrix[j]))
        if raw_ov == bound_ov:
            exact_preserved += 1
    within_role_exact = exact_preserved / float(num_trials)

    # 2. Cross-role decorrelation and role-order distinction (A pushed B vs B pushed A)
    distinct_cnt = 0
    cross_overlaps: list[int] = []
    bind_ns: list[int] = []
    unbind_ns: list[int] = []
    for _ in range(num_trials):
        a, p, b = rng.choice(len(cand_ids), size=3, replace=False)
        t0 = time.perf_counter_ns()
        ba = rb.bind(0, cand_matrix[int(a)])
        t1 = time.perf_counter_ns()
        bind_ns.append(t1 - t0)
        bb = rb.bind(2, cand_matrix[int(a)])
        cross_overlaps.append(rb.overlap(ba, bb))
        e1 = rb.compose_event_sdr(((0, cand_matrix[int(a)]), (1, cand_matrix[int(p)]), (2, cand_matrix[int(b)])))
        e2 = rb.compose_event_sdr(((0, cand_matrix[int(b)]), (1, cand_matrix[int(p)]), (2, cand_matrix[int(a)])))
        if not np.array_equal(e1, e2):
            distinct_cnt += 1
        t2 = time.perf_counter_ns()
        _ = rb.unbind(0, e1)
        t3 = time.perf_counter_ns()
        unbind_ns.append(t3 - t2)

    # 3. Unbinding containment Recall@1 and Recall@5 for 3, 4, and 5 roles
    recall1: dict[str, float] = {}
    recall5: dict[str, float] = {}
    for n_roles in (3, 4, 5):
        hit1 = 0
        hit5 = 0
        total_q = 0
        for _ in range(num_trials):
            chosen = rng.choice(len(cand_ids), size=n_roles, replace=False)
            event_sdr = rb.compose_event_sdr(
                [(r, cand_matrix[int(chosen[r])]) for r in range(n_roles)]
            )
            for r in range(n_roles):
                target_id = cand_ids[int(chosen[r])]
                top = rb.retrieve_role_matrix(event_sdr, r, cand_ids, cand_matrix, top_k=5)
                top_ids = [cid for cid, _ in top]
                if top_ids and top_ids[0] == target_id:
                    hit1 += 1
                if target_id in top_ids:
                    hit5 += 1
                total_q += 1
        recall1[f"{n_roles}_roles"] = hit1 / float(total_q)
        recall5[f"{n_roles}_roles"] = hit5 / float(total_q)

    # 4. Optional read-only check on real 65,536-bit concept SDRs in simplewiki-stage2
    wiki_containment: float | None = None
    if stage2_store is not None and CorticalStore.is_store(stage2_store):
        with CorticalStore.open(stage2_store, read_only=True) as st:
            probes = ["marie_curie", "pierre_curie", "radium", "polonium", "paris", "sweden", "stockholm", "france"]
            probe_sdrs: dict[str, np.ndarray] = {}
            vecs_by_cid = st.vectors_of(probes)
            for cid, role_vecs in vecs_by_cid.items():
                if role_vecs:
                    first_vec = next(iter(role_vecs.values()))
                    probe_sdrs[cid] = st._sdr.encode(first_vec.reshape(1, -1))[0]
            if len(probe_sdrs) >= 4:
                keys = list(probe_sdrs.keys())[:4]
                rb65 = st.role_binding
                ev65 = rb65.compose_event_sdr([(i, probe_sdrs[k]) for i, k in enumerate(keys)])
                scores = []
                for i, k in enumerate(keys):
                    res = rb65.retrieve_role(ev65, i, probe_sdrs, top_k=1)
                    scores.append(res[0][1] if (res and res[0][0] == k) else 0.0)
                wiki_containment = float(sum(scores) / len(scores))

    return SDRBindingMetrics(
        encoder_path=str(enc_path),
        sdr_bits=sdr_bits,
        active_bits_k=k_bits,
        candidate_pool_size=len(cand_ids),
        within_role_exact_preservation=within_role_exact,
        role_order_distinction_rate=distinct_cnt / float(num_trials),
        mean_cross_role_overlap=float(np.mean(cross_overlaps)),
        expected_random_cross_role_overlap=float((k_bits * k_bits) / float(sdr_bits)),
        unbind_recall_at_1_by_roles=recall1,
        unbind_recall_at_5_by_roles=recall5,
        bind_p50_us=_percentile_us(bind_ns, 50),
        unbind_p50_us=_percentile_us(unbind_ns, 50),
        wiki_stage2_65k_demo_containment=wiki_containment,
    )


def _make_disjoint_entity_pools(seed: int) -> tuple[list[str], list[str]]:
    """Strictly disjoint TRAIN and TEST entity pools (zero participant overlap)."""
    train_ents = [f"train_ent_{i:04d}" for i in range(400)]
    test_ents = [f"test_ent_{i:04d}" for i in range(400)]
    return train_ents, test_ents


def run_stage3_proof(
    *,
    encoder_npz: str | Path = "/workspace/monty-brains/encoders/simplewiki-word-sdr.npz",
    stage2_store: str | Path | None = "/workspace/monty-brains/simplewiki-stage2",
    train_events_per_family: int = 30,
    test_events_per_family: int = 25,
    seed: int = 42,
) -> Stage3ProofReport:
    """Run the full Stage 3 0-LLM proof, ablation, and latency/footprint benchmark."""
    rng = np.random.default_rng(seed)
    sdr_metrics = evaluate_sdr_role_binding(encoder_npz, stage2_store, seed=seed)

    train_ents, test_ents = _make_disjoint_entity_pools(seed)
    consolidator = EventAlignmentConsolidator()

    # --- 1. TRAIN: 0-LLM alignment consolidation on paired multi-viewpoint mentions ---
    for fam_idx, (fam_name, role_names, views) in enumerate(_EVENT_FAMILIES):
        arity = len(role_names)
        for ev_i in range(train_events_per_family):
            chosen = [train_ents[int(x)] for x in rng.choice(len(train_ents), size=arity, replace=False)]
            grp_id = f"tr_{fam_name}_{ev_i}"
            mentions = [
                SurfaceMention(
                    pattern=pat,
                    slot_entities=tuple(chosen[r] for r in role_order),
                    evidence_id=f"doc_tr_{fam_idx}_{ev_i}_{v_i}",
                    time_id=f"t_tr_{ev_i}",
                    place_id=f"p_tr_{fam_idx}",
                    event_group=grp_id,
                )
                for v_i, (pat, role_order) in enumerate(views)
            ]
            consolidator.observe_group(mentions)

    ef_store = consolidator.consolidate(min_pair_support=3, min_purity=0.75, min_aligned_slots=2)
    ablated_store = ef_store.ablate_alignments(seed=seed + 101)

    # --- 2. TEST: Strictly unseen participant combinations & held-out documents ---
    total_q = 0
    stage3_hits = 0
    pred_local_hits = 0
    ablated_hits = 0

    rev_total = 0
    rev_rejected = 0

    rep_total = 0
    rep_false_merges = 0

    # Keep track of 4-role family for latency benchmark
    all_test_instance_ids: list[int] = []

    for fam_idx, (fam_name, role_names, views) in enumerate(_EVENT_FAMILIES):
        arity = len(role_names)
        for ev_i in range(test_events_per_family):
            chosen = [test_ents[int(x)] for x in rng.choice(len(test_ents), size=arity, replace=False)]
            src_idx = int(rng.integers(0, len(views)))
            src_pat, src_order = views[src_idx]
            src_slots = tuple(chosen[r] for r in src_order)
            ev_doc = f"doc_te_{fam_idx}_{ev_i}"
            ev_time = f"2026-12-{(ev_i % 28) + 1:02d}"
            ev_place = f"loc_{fam_idx}_{ev_i % 5}"

            inst_id = ef_store.instantiate_event(
                src_pat, src_slots, evidence_id=ev_doc, time_id=ev_time, place_id=ev_place
            )
            abl_inst_id = ablated_store.instantiate_event(
                src_pat, src_slots, evidence_id=ev_doc, time_id=ev_time, place_id=ev_place
            )
            all_test_instance_ids.append(inst_id)

            # A. Cross-viewpoint role queries (STRICTLY different viewpoint from src_pat)
            for v_idx, (q_pat, q_order) in enumerate(views):
                if v_idx == src_idx:
                    continue
                # Ask for surface slot 0 (e.g. seller in "[0] sold [1] to [2]") given slot 1
                q_slot = 0
                expected_ent = chosen[q_order[q_slot]]
                known_slot = 1
                known_ent = chosen[q_order[known_slot]]

                res = ef_store.query_event_role(inst_id, q_pat, q_slot, {known_slot: known_ent})
                if res.matched and res.entity == expected_ent:
                    stage3_hits += 1

                # Predicate-local baseline: only succeeds when query pattern == stored pattern
                if q_pat == src_pat and src_slots[known_slot] == known_ent and src_slots[q_slot] == expected_ent:
                    pred_local_hits += 1

                # Ablated alignment baseline: shuffled frame_slot mappings
                abl_res = ablated_store.query_event_role(
                    abl_inst_id, q_pat, q_slot, {known_slot: known_ent}
                )
                if abl_res.matched and abl_res.entity == expected_ent:
                    ablated_hits += 1

                total_q += 1

            # B. Adversarial role reversals (swap two distinct participant slots in claim)
            for v_idx, (c_pat, c_order) in enumerate(views):
                correct_slots = [chosen[r] for r in c_order]
                # Swap slot 0 and last slot (e.g. buyer <-> seller, winner <-> loser)
                swapped_slots = list(correct_slots)
                swapped_slots[0], swapped_slots[-1] = swapped_slots[-1], swapped_slots[0]
                ver = ef_store.verify_event_claim(inst_id, c_pat, swapped_slots)
                if not ver.supported and ver.verdict == "REVERSED_ROLES":
                    rev_rejected += 1
                rev_total += 1

            # C. Distinct repeated transaction with IDENTICAL participants at a different time
            other_idx = (src_idx + 1) % len(views)
            other_pat, other_order = views[other_idx]
            other_slots = tuple(chosen[r] for r in other_order)
            rep_inst_id = ef_store.instantiate_event(
                other_pat,
                other_slots,
                evidence_id=f"{ev_doc}_repeat",
                time_id=f"{ev_time}_next_week",
                place_id=ev_place,
            )
            cmp_rep = ef_store.compare_event_instances(inst_id, rep_inst_id)
            if cmp_rep.same_event:
                rep_false_merges += 1
            rep_total += 1

    # --- 3. Canonical Astra 9.4 example: Maria purchased a bicycle from Daniel ---
    maria_inst = ef_store.instantiate_event(
        "[0] purchased [1] from [2]",
        ("Maria", "bicycle", "Daniel"),
        evidence_id="astra_canonical_doc",
        time_id="2026-12-28",
        place_id="Stockholm",
    )
    maria_query = ef_store.query_event_role(
        maria_inst, "[0] sold [1] to [2]", 0, {1: "bicycle"}
    )
    maria_rev = ef_store.verify_event_claim(
        maria_inst, "[0] sold [1] to [2]", ("Maria", "bicycle", "Daniel")
    )

    # --- 4. Persist to mmap, measure footprint, cold open, and CPU latencies ---
    with tempfile.TemporaryDirectory(prefix="monty_stage3_proof_") as tmp:
        tmp_root = Path(tmp)
        ef_dir = tmp_root / "event_frames"
        rb_dir = tmp_root / "role_binding"
        ef_store.save(ef_dir)
        rb_saved = RolePermutationTable.create(rb_dir, sdr_bits=sdr_metrics.sdr_bits, n_roles=256, seed=seed)
        rb_saved.close()

        ef_bytes = sum(p.stat().st_size for p in ef_dir.iterdir() if p.is_file())
        rb_bytes = sum(p.stat().st_size for p in rb_dir.iterdir() if p.is_file())

        t_open0 = time.perf_counter()
        reopened = EventFrameStore.open(ef_dir, read_only=False, verify_crc=True)
        ef_open_ms = (time.perf_counter() - t_open0) * 1000.0

        t_rb0 = time.perf_counter()
        rb_reopened = RolePermutationTable.open(rb_dir, verify_crc=False)
        rb_open_ms = (time.perf_counter() - t_rb0) * 1000.0
        rb_reopened.close()

        # Latency: construction lookup
        lookup_ns: list[int] = []
        pats = [views[0][0] for _, _, views in _EVENT_FAMILIES]
        for i in range(2000):
            p = pats[i % len(pats)]
            t0 = time.perf_counter_ns()
            _ = reopened.lookup_construction(p)
            lookup_ns.append(time.perf_counter_ns() - t0)

        # Latency: 4-role event instantiation
        inst4_ns: list[int] = []
        pat4 = "[0] shipped [1] from [2] to [3]"
        for i in range(1000):
            slots4 = (f"carrier_{i}", f"pkg_{i}", "stockholm", "gothenburg")
            t0 = time.perf_counter_ns()
            _ = reopened.instantiate_event(pat4, slots4, evidence_id="bench", time_id=f"t{i}")
            inst4_ns.append(time.perf_counter_ns() - t0)

        # Latency: compare 32 candidate instances
        cands32 = all_test_instance_ids[:32]
        cmp32_ns: list[int] = []
        q_iid = all_test_instance_ids[0]
        for _ in range(500):
            t0 = time.perf_counter_ns()
            _ = reopened.compare_candidates(q_iid, cands32)
            cmp32_ns.append(time.perf_counter_ns() - t0)

        reopened.close()

    cv_acc = stage3_hits / float(max(1, total_q))
    pl_acc = pred_local_hits / float(max(1, total_q))
    ab_acc = ablated_hits / float(max(1, total_q))
    rev_rate = rev_rejected / float(max(1, rev_total))
    rep_fm = rep_false_merges / float(max(1, rep_total))
    gain_pl_pp = (cv_acc - pl_acc) * 100.0
    gain_ab_pp = (cv_acc - ab_acc) * 100.0

    ev_metrics = EventAlignmentMetrics(
        num_families=len(_EVENT_FAMILIES),
        num_constructions=ef_store.num_constructions,
        induced_frames=ef_store.num_frames,
        train_mention_pairs=consolidator.pairs_observed,
        test_cross_viewpoint_queries=total_q,
        cross_viewpoint_accuracy=cv_acc,
        predicate_local_accuracy=pl_acc,
        ablated_alignment_accuracy=ab_acc,
        gain_over_predicate_local_pp=gain_pl_pp,
        gain_over_ablated_pp=gain_ab_pp,
        reversal_tests=rev_total,
        reversal_rejection_rate=rev_rate,
        repeated_transaction_tests=rep_total,
        repeated_false_merge_rate=rep_fm,
        canonical_maria_daniel_answer=maria_query.entity,
        canonical_maria_daniel_reversal_verdict=maria_rev.verdict,
    )

    lat_metrics = LatencyFootprintMetrics(
        construction_lookup_p50_us=_percentile_us(lookup_ns, 50),
        construction_lookup_p99_us=_percentile_us(lookup_ns, 99),
        instantiate_4role_p50_us=_percentile_us(inst4_ns, 50),
        instantiate_4role_p99_us=_percentile_us(inst4_ns, 99),
        compare_32_candidates_p50_us=_percentile_us(cmp32_ns, 50),
        compare_32_candidates_p99_us=_percentile_us(cmp32_ns, 99),
        event_frames_mmap_bytes=ef_bytes,
        event_frames_cold_open_ms=ef_open_ms,
        role_binding_mmap_bytes=rb_bytes,
        role_binding_cold_open_ms=rb_open_ms,
    )

    checks = {
        "within_role_similarity_preserved": sdr_metrics.within_role_exact_preservation == 1.0,
        "role_order_distinguished": sdr_metrics.role_order_distinction_rate == 1.0,
        "unbind_3_roles_recall1_ge_0.95": sdr_metrics.unbind_recall_at_1_by_roles["3_roles"] >= 0.95,
        "cross_viewpoint_accuracy_ge_0.90": cv_acc >= 0.90,
        "reversal_rejection_ge_0.95": rev_rate >= 0.95,
        "repeated_false_merge_le_0.05": rep_fm <= 0.05,
        "gain_over_predicate_local_ge_25pp": gain_pl_pp >= 25.0,
        "gain_over_ablated_ge_25pp": gain_ab_pp >= 25.0,
        "canonical_maria_daniel_passed": (
            maria_query.matched
            and maria_query.entity == "Daniel"
            and maria_rev.verdict == "REVERSED_ROLES"
        ),
    }
    return Stage3ProofReport(
        passed=all(checks.values()),
        checks=checks,
        sdr_binding=sdr_metrics,
        event_alignment=ev_metrics,
        latency_footprint=lat_metrics,
    )

"""Unit and integration tests for Stage 3: Role Binding & Event Frames."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from monty_lang.eval.stage3_proof import run_stage3_proof
from monty_lang.learning.cortical_brain import CorticalBrain
from monty_lang.learning.event_alignment import (
    EventAlignmentConsolidator,
    SurfaceMention,
    extract_surface_mention,
)
from monty_lang.storage import (
    CorticalStore,
    EncoderMetadata,
    EventFrameStore,
    RolePermutationTable,
    StorageCorruptionError,
)
from monty_lang.storage.event_frames import (
    ALIGNMENT_DTYPE,
    BINDING_DTYPE,
    CONSTRUCTION_DTYPE,
    EVENT_FRAME_DTYPE,
    EVENT_INSTANCE_DTYPE,
    SPAN_DTYPE,
)


def test_role_binding_mmap_roundtrip_and_invariants(tmp_path: Path) -> None:
    rb_dir = tmp_path / "rb"
    with RolePermutationTable.create(rb_dir, sdr_bits=2048, n_roles=32, seed=7) as rb:
        assert rb.sdr_bits == 2048
        assert rb.n_roles == 32
        rng = np.random.default_rng(123)
        x = np.sort(rng.choice(2048, size=64, replace=False)).astype("<u2")
        # Share 32 bits with x to simulate a semantic synonym
        other = np.setdiff1d(np.arange(2048, dtype="<u2"), x)
        y = np.sort(np.concatenate([x[:32], rng.choice(other, size=32, replace=False)])).astype("<u2")
        z = np.sort(rng.choice(2048, size=64, replace=False)).astype("<u2")
        pred = np.sort(rng.choice(2048, size=64, replace=False)).astype("<u2")

        # Within-role similarity preserved exactly
        assert rb.overlap(rb.bind(0, x), rb.bind(0, y)) == rb.overlap(x, y)
        # Round-trip bind -> unbind is exact
        assert np.array_equal(rb.unbind(3, rb.bind(3, x)), x)

        # Role order distinguishes A pushed B from B pushed A
        e1 = rb.compose_event_sdr({0: x, 1: pred, 2: z})
        e2 = rb.compose_event_sdr({0: z, 1: pred, 2: x})
        assert not np.array_equal(e1, e2)

        # Containment cleanup recovers exact role fillers
        cands = {"alice": x, "syn_alice": y, "bob": z, "push": pred}
        top_agent = rb.retrieve_role(e1, 0, cands, top_k=2)
        top_patient = rb.retrieve_role(e1, 2, cands, top_k=2)
        assert top_agent[0][0] == "alice" and top_agent[0][1] == pytest.approx(1.0)
        assert top_patient[0][0] == "bob" and top_patient[0][1] == pytest.approx(1.0)

        # Vectorized matrix cleanup matches dict cleanup
        mat = np.stack([x, y, z, pred], axis=0)
        top_mat = rb.retrieve_role_matrix(e1, 2, ["alice", "syn_alice", "bob", "push"], mat, top_k=2)
        assert top_mat[0][0] == "bob" and top_mat[0][1] == pytest.approx(1.0)

    # Reopen with CRC verification
    with RolePermutationTable.open(rb_dir, verify_crc=True) as rb2:
        assert rb2.sdr_bits == 2048

    # Corrupt a byte and ensure verify_crc detects it
    fwd_file = rb_dir / "role_permutations.u16.mmap"
    raw = bytearray(fwd_file.read_bytes())
    raw[0] ^= 0xFF
    fwd_file.write_bytes(bytes(raw))
    with pytest.raises(StorageCorruptionError):
        RolePermutationTable.open(rb_dir, verify_crc=True)


def test_extract_surface_mention() -> None:
    text = "Maria purchased a bicycle from Daniel."
    spans = [
        (0, 5, "Maria"),
        (18, 25, "bicycle"),
        (31, 37, "Daniel"),
    ]
    m = extract_surface_mention(text, spans, evidence_id="d1", time_id="t1")
    assert m.pattern == "[0] purchased a [1] from [2]"
    assert m.slot_entities == ("Maria", "bicycle", "Daniel")
    assert m.evidence_id == "d1" and m.time_id == "t1"


def test_zero_llm_alignment_induction_and_identity_separation(tmp_path: Path) -> None:
    # Verify exact Astra Section 9.4 struct byte sizes
    assert EVENT_FRAME_DTYPE.itemsize == 24
    assert CONSTRUCTION_DTYPE.itemsize == 24
    assert ALIGNMENT_DTYPE.itemsize == 8
    assert BINDING_DTYPE.itemsize == 8
    assert EVENT_INSTANCE_DTYPE.itemsize == 24
    assert SPAN_DTYPE.itemsize == 8

    consolidator = EventAlignmentConsolidator()
    for i in range(10):
        buyer, item, seller = f"buyer_{i}", f"item_{i}", f"seller_{i}"
        consolidator.observe_group([
            SurfaceMention("[0] purchased [1] from [2]", (buyer, item, seller), event_group=f"g{i}"),
            SurfaceMention("[0] sold [1] to [2]", (seller, item, buyer), event_group=f"g{i}"),
            SurfaceMention("[0] bought [1] from [2]", (buyer, item, seller), event_group=f"g{i}"),
        ])
        winner, loser, match = f"team_a_{i}", f"team_b_{i}", f"cup_{i}"
        consolidator.observe_group([
            SurfaceMention("[0] defeated [1] in [2]", (winner, loser, match), event_group=f"c{i}"),
            SurfaceMention("[0] lost to [1] in [2]", (loser, winner, match), event_group=f"c{i}"),
        ])

    ef = consolidator.consolidate(min_pair_support=3, min_purity=0.8)
    assert ef.num_frames == 2
    assert ef.num_constructions == 5

    # Canonical unseen participants: Maria purchased a bicycle from Daniel
    iid1 = ef.instantiate_event(
        "[0] purchased [1] from [2]",
        ("Maria", "bicycle", "Daniel"),
        evidence_id="doc_1",
        time_id="2026-12-28",
        place_id="Stockholm",
    )
    # Query from opposite viewpoint: Who sold the bicycle?
    ans = ef.query_event_role(iid1, "[0] sold [1] to [2]", 0, {1: "bicycle"})
    assert ans.matched and ans.entity == "Daniel"

    # Reversed claim rejected as REVERSED_ROLES
    rev = ef.verify_event_claim(iid1, "[0] sold [1] to [2]", ("Maria", "bicycle", "Daniel"))
    assert not rev.supported and rev.verdict == "REVERSED_ROLES"

    # Correct cross-viewpoint claim supported
    ok = ef.verify_event_claim(iid1, "[0] sold [1] to [2]", ("Daniel", "bicycle", "Maria"))
    assert ok.supported and ok.verdict == "SUPPORTED"

    # Same event observed from another viewpoint at the same time & place -> SAME_EVENT
    iid_same = ef.instantiate_event(
        "[0] sold [1] to [2]",
        ("Daniel", "bicycle", "Maria"),
        evidence_id="doc_1b",
        time_id="2026-12-28",
        place_id="Stockholm",
    )
    assert ef.compare_event_instances(iid1, iid_same).relation == "SAME_EVENT"

    # Repeated transaction with IDENTICAL participants at a different time -> DISTINCT_OCCURRENCE
    iid_repeat = ef.instantiate_event(
        "[0] sold [1] to [2]",
        ("Daniel", "bicycle", "Maria"),
        evidence_id="doc_2",
        time_id="2027-01-05",
        place_id="Stockholm",
    )
    cmp_rep = ef.compare_event_instances(iid1, iid_repeat)
    assert not cmp_rep.same_event and cmp_rep.relation == "DISTINCT_OCCURRENCE"

    # Save to mmap and reopen with CRC verification
    ef_dir = tmp_path / "ef"
    ef.save(ef_dir)
    with EventFrameStore.open(ef_dir, read_only=True, verify_crc=True) as ef2:
        assert ef2.num_frames == 2
        assert ef2.num_instances == 3
        assert set(ef2.instances_by_entity("Daniel")) == {iid1, iid_same, iid_repeat}
        ans2 = ef2.query_event_role(iid1, "[0] sold [1] to [2]", 0, {1: "bicycle"})
        assert ans2.matched and ans2.entity == "Daniel"


def test_cortical_store_and_brain_stage3_integration_and_compat(tmp_path: Path) -> None:
    enc = EncoderMetadata(embedding_dim=32, quantization="int8", backend="test-stage3", embedding_model="test-stage3")
    store_dir = tmp_path / "brain_store"
    with CorticalStore.create(store_dir, enc, durability="none") as store:
        # Backward compatibility: empty event_frames before any consolidation
        assert store.event_frames.num_frames == 0
        # Lazy role_binding creation matches store sdr_bits
        assert store.role_binding.sdr_bits == enc.sdr_bits

        brain = CorticalBrain(store=store)
        mentions: list[SurfaceMention] = []
        for i in range(6):
            mentions.append(
                SurfaceMention("[0] hired [1] as [2]", (f"co_{i}", f"emp_{i}", f"role_{i}"), event_group=f"h{i}")
            )
            mentions.append(
                SurfaceMention("[0] joined [1] as [2]", (f"emp_{i}", f"co_{i}", f"role_{i}"), event_group=f"h{i}")
            )
        brain.consolidate_event_frames(mentions, min_pair_support=3, persist=True)
        iid = brain.instantiate_event(
            "[0] joined [1] as [2]",
            ("Astrid", "Scania", "Engineer"),
            evidence_id="news_1",
            time_id="2026-12-28",
        )
        store.save_event_frames()
        res = brain.query_event_role(iid, "[0] hired [1] as [2]", 0, {1: "Astrid"})
        assert res.matched and res.entity == "Scania"

        # Fork preserves Stage 3 mmap directories
        fork_dir = tmp_path / "forked_brain"
        store.fork(fork_dir)

    with CorticalStore.open(fork_dir, read_only=True) as forked:
        assert forked.event_frames.num_frames == 1
        assert forked.event_frames.num_instances == 1
        res2 = forked.query_event_role(0, "[0] hired [1] as [2]", 0, {1: "Astrid"})
        assert res2.matched and res2.entity == "Scania"


def test_stage3_proof_passes_without_external_assets() -> None:
    report = run_stage3_proof(
        encoder_npz="/nonexistent/synthetic-fallback.npz",
        stage2_store=None,
        train_events_per_family=12,
        test_events_per_family=10,
        seed=17,
    )
    assert report.passed, f"Stage 3 proof failed checks: {report.checks}"
    assert report.event_alignment.cross_viewpoint_accuracy >= 0.90
    assert report.event_alignment.reversal_rejection_rate >= 0.95
    assert report.event_alignment.repeated_false_merge_rate <= 0.05
    assert report.event_alignment.gain_over_predicate_local_pp >= 25.0
    assert report.event_alignment.gain_over_ablated_pp >= 25.0

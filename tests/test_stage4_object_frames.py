"""Tests for Stage 4: Native mmap Object-Centric Reference Frames & 0-LLM Induction."""

from __future__ import annotations

from pathlib import Path

import pytest

from monty_lang.eval.stage4_proof import generate_object_corpus, run_stage4_proof
from monty_lang.learning.cortical_brain import CorticalBrain
from monty_lang.learning.object_frame_inducer import ObjectFrameInducer
from monty_lang.storage import CorticalStore, EncoderMetadata, StorageCorruptionError
from monty_lang.storage.object_frames import (
    DEPENDENCY_DTYPE,
    HEADER_BYTES,
    OBJECT_FRAME_DTYPE,
    OUTCOME_DTYPE,
    POSE_DTYPE,
    SPAN_DTYPE,
    TRANSITION_DTYPE,
    ObjectFrameStore,
)


def test_stage4_binary_struct_widths() -> None:
    assert HEADER_BYTES == 64
    assert SPAN_DTYPE.itemsize == 8
    assert OBJECT_FRAME_DTYPE.itemsize == 24
    assert POSE_DTYPE.itemsize == 32
    assert TRANSITION_DTYPE.itemsize == 16
    assert OUTCOME_DTYPE.itemsize == 16
    assert DEPENDENCY_DTYPE.itemsize == 16


def test_object_frame_mmap_roundtrip_and_crc(tmp_path: Path) -> None:
    train_ex, _, _ = generate_object_corpus(train_per_family=90, test_per_family=10, seed=7)
    inducer = ObjectFrameInducer()
    inducer.observe_corpus(train_ex)
    store = inducer.consolidate()

    out_dir = tmp_path / "object_frames"
    sizes = store.save(out_dir)
    for fname in (
        "object_frame.bin",
        "pose.bin",
        "transition.bin",
        "emission.bin",
        "dependency.bin",
        "object_frames.json",
    ):
        assert (out_dir / fname).exists()
        assert sizes[fname] > 0

    reopened = ObjectFrameStore.open(out_dir, read_only=True, verify_crc=True)
    try:
        assert reopened.num_frames == store.num_frames == 10
        assert reopened.num_poses == store.num_poses
        assert reopened.num_transitions == store.num_transitions
        assert reopened.num_emissions == store.num_emissions
        assert reopened.num_dependencies == store.num_dependencies

        cup_fr = reopened.frame_by_concept("cup")
        assert cup_fr is not None
        h_pid = reopened.resolve_pose_id("cup", "ROOT/PART/HANDLE")
        g_pid = reopened.resolve_pose_id("cup", "ROOT/PART/GRIPPING_COMPONENT")
        assert h_pid is not None and h_pid == g_pid

        pose = reopened.lookup_pose(cup_fr.frame_id, h_pid)
        assert pose is not None and pose.frame_id == cup_fr.frame_id

        # Movement operator HANDLE --[ATTACHED_TO]--> BODY
        att = reopened.move_by_name(h_pid, "ATTACHED_TO")
        assert att
        dst_pose = reopened.lookup_pose(cup_fr.frame_id, att[0].destination_pose_id)
        assert dst_pose is not None and dst_pose.canonical_path == "ROOT/PART/BODY"

        # Dependency modulation: material=paper shifts handle toward handle_absent
        mat_pid = reopened.resolve_pose_id("cup", "ROOT/ATTRIBUTE/MATERIAL")
        assert mat_pid is not None
        paper_fid = reopened.feature_to_id["paper"]
        preds_paper = reopened.predict_emissions(h_pid, {mat_pid: paper_fid}, use_dependencies=True)
        assert preds_paper
        assert reopened.features[preds_paper[0].feature_id] == "handle_absent"

        # Hypothesis scoring
        hyps = [(cup_fr.frame_id, p.pose_id) for p in reopened.frame_poses(cup_fr.frame_id)]
        scores = reopened.score_hypotheses(hyps, reopened.feature_to_id["curved_loop"])
        assert len(scores) == len(hyps)
        best = max(scores, key=lambda s: s.log_likelihood)
        assert best.pose_id == h_pid
    finally:
        reopened.close()

    # Corrupt one byte in dependency.bin and verify CRC32 rejection
    dep_path = out_dir / "dependency.bin"
    raw = bytearray(dep_path.read_bytes())
    raw[-1] ^= 0xFF
    dep_path.write_bytes(bytes(raw))
    with pytest.raises(StorageCorruptionError, match="CRC32"):
        ObjectFrameStore.open(out_dir, read_only=True, verify_crc=True)


def test_frame_relative_pose_merging() -> None:
    train_ex, _, _ = generate_object_corpus(train_per_family=60, test_per_family=10, seed=11)
    inducer = ObjectFrameInducer()
    inducer.observe_corpus(train_ex)
    store = inducer.consolidate()

    cup_h = store.resolve_pose_id("cup", "ROOT/PART/HANDLE")
    cup_g = store.resolve_pose_id("cup", "ROOT/PART/GRIPPING_COMPONENT")
    assert cup_h is not None and cup_h == cup_g

    mach_h = store.resolve_pose_id("machine", "ROOT/PART/HANDLE")
    mach_g = store.resolve_pose_id("machine", "ROOT/PART/GRIPPING_COMPONENT")
    assert mach_h is not None and mach_g is not None and mach_h != mach_g


def test_cortical_store_and_brain_object_frame_integration(tmp_path: Path) -> None:
    brain_dir = tmp_path / "brain"
    enc = EncoderMetadata(embedding_dim=32, quantization="int8", backend="test-stage3", embedding_model="test-stage3")
    store = CorticalStore.create(brain_dir, enc, durability="none")
    try:
        # Backward compatibility: empty object frames when directory doesn't exist
        assert store.object_frames.num_frames == 0

        brain = CorticalBrain(store=store)
        train_ex, _, _ = generate_object_corpus(train_per_family=30, test_per_family=5, seed=19)
        of_store = brain.consolidate_object_frames(train_ex, persist=True)
        assert of_store.num_frames == 10
        assert (brain_dir / "object_frames" / "object_frame.bin").exists()

        # Fork must copy object_frames/
        fork_dir = tmp_path / "brain_fork"
        store.fork(fork_dir)
    finally:
        store.close()

    reopened = CorticalStore.open(fork_dir, read_only=True)
    try:
        assert reopened.object_frames.num_frames == 10
        cup_fr = reopened.object_frames.frame_by_concept("cup")
        assert cup_fr is not None
        h_pid = reopened.object_frames.resolve_pose_id("cup", "ROOT/PART/HANDLE")
        assert h_pid is not None
        assert reopened.lookup_object_pose(cup_fr.frame_id, h_pid) is not None
    finally:
        reopened.close()


def test_stage4_falsifiable_proof_passes() -> None:
    report = run_stage4_proof(stage2_store=None, seed=42)
    assert report.passed
    assert report.nll_relative_reduction >= 0.20
    assert report.recall_at_5_gain_pp >= 15.0
    assert report.shuffled_pose_degrades
    assert report.no_dependency_degrades
    assert report.frame_relative_merge["passed"]
    assert report.stage4_unseen.transition_top1_acc >= 0.90
    assert report.stage4_unseen_combinations.mean_nll < report.stage2_unseen_combinations.mean_nll
    assert report.stage4_unseen_combinations.recall_at_5 > report.stage2_unseen_combinations.recall_at_5

"""Stage 5 unit & integration tests: ActionModelStore, ActiveInferenceEngine, ColumnVoting & Proof."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from monty_lang.eval.stage5_proof import (
    HiddenObjectEnv,
    HiddenObjectInstance,
    run_column_voting_proof,
    run_stage5_proof,
)
from monty_lang.learning.active_inference import (
    ActiveInferenceConfig,
    ActiveInferenceEngine,
)
from monty_lang.learning.column_voting import (
    CalibratedColumnVoter,
    MultiModalObservation,
    VotingEpisode,
)
from monty_lang.learning.cortical_brain import CorticalBrain
from monty_lang.learning.object_frame_inducer import (
    ObjectExemplar,
    PathObservation,
    TransitionObservation,
)
from monty_lang.storage.action_models import (
    ACTION_MODEL_DTYPE,
    HYPOTHESIS_DTYPE,
    OUTCOME_DTYPE,
    SPAN_DTYPE,
    ActionModelStore,
    HypothesisBeam,
)
from monty_lang.storage.cortical_store import CorticalStore
from monty_lang.storage.metadata import EncoderMetadata, StorageCorruptionError


def test_action_model_struct_sizes_and_mmap_roundtrip(tmp_path: Path) -> None:
    assert SPAN_DTYPE.itemsize == 8
    assert ACTION_MODEL_DTYPE.itemsize == 24
    assert OUTCOME_DTYPE.itemsize == 16
    assert HYPOTHESIS_DTYPE.itemsize == 16

    am = ActionModelStore.compile_from_counts(
        frame_names=["cup", "door"],
        action_names=["inspect_interior", "inspect_hinges"],
        outcome_names=["none", "hollow", "solid", "metal_hinges"],
        counts={
            (0, 0): {1: 95, 2: 5},
            (1, 0): {1: 5, 2: 95},
            (0, 1): {0: 99, 3: 1},
            (1, 1): {0: 4, 3: 96},
        },
        action_costs={0: 1.0, 1: 1.5},
    )
    am_dir = tmp_path / "action_models"
    sizes = am.save(am_dir)
    assert sizes["action_model.bin"] == 64 + 4 * 24
    assert ActionModelStore.exists(am_dir)

    reopened = ActionModelStore.open(am_dir, read_only=True, verify_crc=True)
    try:
        assert reopened.num_frames == 2
        assert reopened.num_actions == 2
        rec = reopened.get_model(0, 0)
        assert rec is not None
        assert rec.frame_name == "cup"
        assert rec.action_name == "inspect_interior"
        assert abs(rec.cost - 1.0) < 1e-6
        assert reopened.prob_matrix[0, 0, 1] > 0.90
        assert reopened.prob_matrix[1, 1, 3] > 0.90
    finally:
        reopened.close()

    # Corrupt 1 byte and verify CRC32 catches it
    bin_path = am_dir / "action_model.bin"
    raw = bytearray(bin_path.read_bytes())
    raw[-1] ^= 0xFF
    bin_path.write_bytes(bytes(raw))
    with pytest.raises(StorageCorruptionError):
        ActionModelStore.open(am_dir, read_only=True, verify_crc=True)


def test_double_buffered_hypothesis_beam_and_diversity_quota() -> None:
    beam = HypothesisBeam(capacity=16)
    frames = np.array([0, 0, 0, 0, 1, 1, 2, 2], dtype=np.uint32)
    poses = np.arange(8, dtype=np.uint32)
    lws = np.array([10.0, 9.5, 9.0, 8.5, 5.0, 4.5, 3.0, 2.5], dtype=np.float32)
    beam.load(frames, poses, lws)
    assert beam.count == 8

    # With max_per_frame=2 and max_keep=5, frame 0 cannot take more than 2 slots
    beam.prune_with_diversity(max_keep=5, max_per_frame=2)
    assert beam.count == 5
    kept_frames = list(beam.active["frame"])
    assert kept_frames.count(0) == 2
    assert kept_frames.count(1) == 2
    assert kept_frames.count(2) == 1


def test_eig_prefers_discriminative_action_and_handles_open_world_unmentioned() -> None:
    # Astra Section 6.6 worked example: CUP vs DOOR, color vs hollow interior
    am = ActionModelStore.compile_from_counts(
        frame_names=["cup", "door"],
        action_names=["inspect_color", "inspect_interior"],
        outcome_names=["yes", "no"],
        counts={
            (0, 0): {0: 80, 1: 20},
            (1, 0): {0: 75, 1: 25},
            (0, 1): {0: 95, 1: 5},
            (1, 1): {0: 5, 1: 95},
        },
        smoothing=0.0,
    )
    engine = ActiveInferenceEngine(am)
    engine.reset()
    ent_before = engine.beam.frame_entropy(2)
    assert abs(ent_before - 1.0) < 1e-4

    # Open-world unmentioned must NOT penalize hypotheses or collapse entropy
    ent_after_unmentioned = engine.assimilate(0, 0, status="unmentioned", mark_seen=False)
    assert abs(ent_after_unmentioned - ent_before) < 1e-5

    # EIG must pick inspect_interior (~0.71 bits) over inspect_color (~0.003 bits)
    a_ids, eigs, _ = engine.evaluate_actions_eig()
    assert int(a_ids[int(np.argmax(eigs))]) == 1
    assert eigs[1] > 0.65
    assert eigs[0] < 0.02


def test_calibrated_column_voting_neutral_unevaluated_and_prior_subtraction() -> None:
    episodes = [
        VotingEpisode(
            observation=MultiModalObservation(
                lexical_tokens=("bank", "money", "vault"),
                construction_roles=(("verb", "deposit"), ("obj", "money")),
                entity_poses=(("loc_type", "institution"),),
            ),
            candidates=("bank_financial", "bank_river"),
            gold_hypothesis="bank_financial",
        ),
        VotingEpisode(
            observation=MultiModalObservation(
                lexical_tokens=("bank", "river", "water"),
                construction_roles=(("verb", "deposit"), ("obj", "equipment")),
                entity_poses=(("loc_type", "landform"),),
            ),
            candidates=("bank_financial", "bank_river"),
            gold_hypothesis="bank_river",
        ),
    ] * 10

    voter = CalibratedColumnVoter()
    voter.fit_columns(episodes)
    voter.fit_weights(episodes)

    # Silent construction column (no roles) must be neutral, not penalized
    obs_no_roles = MultiModalObservation(
        lexical_tokens=("bank", "money"),
        construction_roles=(),
        entity_poses=(("loc_type", "institution"),),
    )
    res = voter.vote(obs_no_roles, ("bank_financial", "bank_river"))
    assert res.predicted_hypothesis == "bank_financial"
    assert res.column_votes["construction_event"].evaluated == frozenset()
    assert res.confidence > 0.9

    # Column voting proof passes
    voting_report = run_column_voting_proof()
    assert voting_report["passed"] is True
    assert voting_report["calibrated_3col"]["accuracy"] > max(
        r["accuracy"] for r in voting_report["single_columns"].values()
    )


def test_cortical_store_and_brain_stage5_integration_and_fork(tmp_path: Path) -> None:
    brain_dir = tmp_path / "brain"
    enc = EncoderMetadata(embedding_dim=32, quantization="int8", backend="test-stage5", embedding_model="test-stage5")
    store = CorticalStore.create(brain_dir, enc, durability="none")
    try:
        # Backward compatibility: empty action_models when directory doesn't exist
        assert store.action_models.num_frames == 0

        brain = CorticalBrain(store=store)
        exemplars = [
            ObjectExemplar(
                exemplar_id=f"cup_{i}",
                frame_concept="cup",
                observations=(
                    PathObservation("ROOT", "cylindrical"),
                    PathObservation("ROOT/PART/HANDLE", "ear_loop"),
                    PathObservation("ROOT/PART/INTERIOR", "hollow"),
                ),
                transitions=(TransitionObservation("ROOT", "TO_HANDLE", "ROOT/PART/HANDLE"),),
            )
            for i in range(5)
        ] + [
            ObjectExemplar(
                exemplar_id=f"door_{i}",
                frame_concept="door",
                observations=(
                    PathObservation("ROOT", "flat_panel"),
                    PathObservation("ROOT/PART/HANDLE", "lever"),
                    PathObservation("ROOT/PART/HINGE", "metal_hinge"),
                ),
                transitions=(TransitionObservation("ROOT", "TO_HANDLE", "ROOT/PART/HANDLE"),),
            )
            for i in range(5)
        ]
        brain.consolidate_object_frames(exemplars, persist=True)
        am = brain.compile_action_models(persist=True)
        assert am.num_frames == 2
        assert ActionModelStore.exists(brain_dir / "action_models" / "gen-000001")

        # Fork must preserve action_models
        fork_dir = tmp_path / "brain_fork"
        store.fork(fork_dir)
        assert ActionModelStore.exists(fork_dir / "action_models" / "gen-000001")

        # Closed-loop recognition through CorticalBrain.recognize_active
        env = HiddenObjectEnv()
        env.reset(
            HiddenObjectInstance(
                instance_id="test_cup_1",
                true_frame="cup",
                features={
                    "inspect:ROOT": "cylindrical",
                    "inspect:ROOT/PART/HANDLE": "ear_loop",
                    "inspect:ROOT/PART/INTERIOR": "hollow",
                    "inspect:ROOT/PART/HINGE": "none",
                },
            )
        )
        res = brain.recognize_active(
            env,
            initial_pose="inspect:ROOT",
            policy="eig",
            max_steps=5,
            config=ActiveInferenceConfig(confidence_threshold=0.85, margin_threshold=0.4),
        )
        assert res.status == "RECOGNIZED"
        assert res.predicted_frame == "cup"
    finally:
        store.close()

    with CorticalStore.open(fork_dir, read_only=True) as forked:
        assert forked.action_models.num_frames == 2


def test_stage5_falsifiable_0llm_proof_passes() -> None:
    report = run_stage5_proof()
    assert report["all_passed"] is True
    ar = report["active_recognition"]
    assert ar["eig"]["accuracy"] >= 0.90
    assert ar["reduction_vs_random"] >= 0.30
    assert ar["reduction_vs_best_fixed"] >= 0.15
    assert ar["indistinguishable_twins_eig"]["abstain_rate"] >= 0.90
    assert ar["eig"]["abstain_rate"] <= 0.10
    assert report["column_voting"]["passed"] is True
    lat = report["latency_and_footprint"]
    assert lat["update_64_hypotheses_us"]["p50"] <= 100.0
    assert lat["evaluate_16_actions_us"]["p50"] <= 500.0
    assert lat["complete_step_us"]["p50"] <= 1000.0
    assert lat["ten_step_episode_ms"]["p50"] <= 10.0
    assert math.isfinite(lat["cold_open_ms"])

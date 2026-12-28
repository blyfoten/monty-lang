"""Unit and end-to-end integration tests verifying Monty + LLM language learning."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from tbp.monty.cmp import Message

from monty_lang.eval.benchmarks import (
    run_active_disambiguation_benchmark,
    run_context_wipe_benchmark,
    run_contradiction_benchmark,
)
from monty_lang.llm_bridge.client import LLMBridge
from monty_lang.llm_bridge.config import LLMBridgeConfig
from monty_lang.llm_bridge.projection import (
    SemanticReferenceFrameProjector,
    build_pose_vectors,
)
from monty_lang.sensors.language_sm import LanguageObservation, LanguageSensorModule


def _mock_bridge() -> LLMBridge:
    return LLMBridge(LLMBridgeConfig(backend="mock", embedding_dim=64, seed=42))


def test_pose_vectors_form_right_handed_so3_basis() -> None:
    pose = build_pose_vectors(np.array([0.04, 0.02, -0.01]))
    assert pose.shape == (3, 3)
    # Orthonormal rows: P @ P.T == I
    np.testing.assert_allclose(pose @ pose.T, np.eye(3), atol=1e-6)
    # Right-handed frame: det == +1
    np.testing.assert_allclose(np.linalg.det(pose), 1.0, atol=1e-6)


def test_projector_and_sensor_module_emit_valid_cmp_message() -> None:
    bridge = _mock_bridge()
    sm = LanguageSensorModule(sensor_module_id="lang_sm_0", bridge=bridge)
    msg1 = sm.step(
        LanguageObservation(
            text="A ceramic bowl with twin handles that chills hot broth.",
            relation_tag="define",
            explicit_location=np.array([0.0, 0.0, 0.0]),
        )
    )
    msg2 = sm.step(
        LanguageObservation(
            text="Glazed wall and phase change salt chamber.",
            relation_tag="parts",
            explicit_location=np.array([0.04, 0.0, 0.0]),
        )
    )
    assert isinstance(msg1, Message)
    assert isinstance(msg2, Message)
    assert msg2.location is not None
    assert msg2.location.shape == (3,)
    assert msg2.morphological_features["pose_vectors"].value.shape == (3, 3)
    assert msg2.morphological_features["pose_fully_defined"] is True
    assert msg2.non_morphological_features["semantic_vec"].shape == (12,)
    assert msg2.non_morphological_features["sdr_bands"].shape == (4,)


def test_projector_anchor_axes_alignment() -> None:
    proj = SemanticReferenceFrameProjector(input_dim=16, feature_dim=4, seed=7)
    pos = np.eye(3, 16, dtype=np.float64)
    neg = np.zeros((3, 16), dtype=np.float64)
    proj.fit_anchor_axes(pos, neg)
    pt = proj.project(pos[0])
    assert pt.location.shape == (3,)
    assert np.linalg.norm(pt.location) > 0.0


def test_context_wipe_novel_concept_benchmark_with_checkpoint_reload(tmp_path: Path) -> None:
    bridge = _mock_bridge()
    report = run_context_wipe_benchmark(
        bridge,
        checkpoint_dir=tmp_path,
        use_llm_paraphrasing=False,
        num_lms=2,
        seed=42,
    )
    assert report.checkpoint_path is not None
    assert Path(report.checkpoint_path).exists()
    assert set(report.known_concepts) == {"blicket", "dax", "zorf", "immune_response"}
    assert report.accuracy >= 0.75, f"Expected >=75% accuracy, got {report}"
    assert report.mean_margin > 0.0


def test_active_disambiguation_benchmark() -> None:
    bridge = _mock_bridge()
    report = run_active_disambiguation_benchmark(
        bridge,
        use_llm_responses=False,
        num_lms=2,
        seed=42,
    )
    assert report.active_accuracy >= 0.75, f"Active policy accuracy too low: {report}"
    assert report.active_mean_turns <= report.random_mean_turns + 1.0


def test_contradiction_detection_benchmark() -> None:
    bridge = _mock_bridge()
    report = run_contradiction_benchmark(bridge, num_lms=2, seed=42)
    assert report.separation_gap > 0.0, f"Expected positive evidence gap, got {report}"
    assert report.detection_accuracy >= 0.75


def test_htm_temporal_memory_learns_sequence_and_detects_anomaly() -> None:
    from monty_lang.learning.htm_sequence import HTMTemporalMemory

    tm = HTMTemporalMemory(num_columns=32, cells_per_column=4, activation_threshold=3)
    seq = [np.zeros(32) for _ in range(4)]
    for i, bits in enumerate([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9], [10, 11, 12, 13, 14], [15, 16, 17, 18, 19]]):
        seq[i][bits] = 1.0

    # First pass: high anomaly on unseen transitions
    first_pass_anomalies = []
    tm.reset()
    for sdr in seq:
        first_pass_anomalies.append(tm.compute(sdr, learn=True).anomaly_score)
    assert first_pass_anomalies[-1] == 1.0

    # Train a few passes -> anomaly on predictable transitions drops to 0.0
    for _ in range(3):
        tm.reset()
        for sdr in seq:
            tm.compute(sdr, learn=True)

    tm.reset()
    tm.compute(seq[0], learn=False)
    learned_step = tm.compute(seq[1], learn=False)
    assert learned_step.anomaly_score == 0.0

    # Unexpected jump triggers anomaly spike
    unexpected = np.zeros(32)
    unexpected[[25, 26, 27, 28, 29]] = 1.0
    surprise_step = tm.compute(unexpected, learn=False)
    assert surprise_step.anomaly_score == 1.0


def test_cross_domain_analogy_transfer_dual_stream_beats_content_only() -> None:
    from monty_lang.eval.analogy import run_analogy_transfer_benchmark

    bridge = _mock_bridge()
    report = run_analogy_transfer_benchmark(bridge, seed=42)
    assert report.dual_stream_accuracy >= 0.75, f"Dual-stream analogy too low: {report}"
    assert report.dual_stream_accuracy >= report.content_only_accuracy


def test_htm_monty_hybrid_pipeline_reduces_steps_and_learns_boilerplate() -> None:
    from monty_lang.pipelines.htm_monty import run_htm_monty_hybrid_benchmark

    bridge = _mock_bridge()
    report = run_htm_monty_hybrid_benchmark(bridge, num_lms=2, seed=42)
    assert report.boilerplate_learned_anomaly < report.boilerplate_initial_anomaly
    assert report.step_reduction_pct > 25.0
    assert report.gated_accuracy >= 0.75


def test_broca_wernicke_continual_learning_and_contradiction_rejection(tmp_path: Path) -> None:
    from monty_lang.pipelines.broca_wernicke import run_broca_wernicke_benchmark

    bridge = _mock_bridge()
    report = run_broca_wernicke_benchmark(
        bridge, checkpoint_dir=tmp_path, num_lms=2, seed=42
    )
    assert set(report.taught_concepts) == {"krell", "vellumite", "thrum"}
    assert report.identify_accuracy >= 0.66
    assert report.contradiction_reject_rate >= 0.66
    assert report.consistent_accept_rate >= 0.66


def test_parallel_architecture_sweep() -> None:
    from monty_lang.eval.sweep import run_parallel_sweep

    bridge = _mock_bridge()
    rows = run_parallel_sweep(
        bridge, lm_counts=[1, 2], translations=[False, True], seeds=[42], max_workers=2
    )
    assert len(rows) == 4
    assert all(r.context_wipe_acc >= 0.75 for r in rows)


def test_relational_lm_scale_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    from monty_lang.envs.concept_bank_64 import CONCEPT_BANK_64, STRESS_ROLES
    from monty_lang.eval.scale_stress import run_scale_shootout
    from monty_lang.learning.relational_lm import RelationalMontyAgent

    bridge = _mock_bridge()
    rows = run_scale_shootout(bridge, scale_points=[8, 16, 32], seed=42)
    assert len(rows) == 3
    # Even on lexical-only mock embeddings (no synonym knowledge), N-D RelationalGraphLM
    # must strongly outperform stock 3D Monty in both accuracy and inference latency.
    assert rows[-1].relational_acc > rows[-1].monty3d_acc
    assert rows[-1].relational_acc >= 0.25
    assert rows[-1].relational_ms_per_eval < rows[-1].monty3d_ms_per_eval

    # Verify save/load persistence
    agent = RelationalMontyAgent(bridge, num_lms=2, seed=42)
    for entry in CONCEPT_BANK_64[:4]:
        agent.start_episode(mode="train", target_name=entry.name)
        for role in STRESS_ROLES:
            agent.step_text(role, entry.train[role])
        agent.end_episode()
    ckpt = agent.save(tmp_path / "rel_ltm.pkl")
    fresh = RelationalMontyAgent(bridge, num_lms=2, seed=42)
    fresh.load(ckpt)
    assert len(fresh.known_concepts) == 4


def test_role_reversal_and_continual_retention() -> None:
    from monty_lang.eval.scale_stress import (
        run_continual_retention_test,
        run_role_reversal_shootout,
    )

    bridge = _mock_bridge()
    rr = run_role_reversal_shootout(bridge, seed=42)
    assert rr.relational_acc >= 0.75
    assert rr.relational_acc >= rr.flat_rag_acc

    ret = run_continual_retention_test(bridge, batch_size=16, seed=42)
    assert len(ret) == 4
    assert ret[-1].total_concepts == 64
    # Retain strong accuracy relative to initial Batch-1 score (1/64 = 1.6% chance)
    assert ret[-1].batch1_retention_acc >= 0.5 * ret[0].batch1_retention_acc
    assert ret[-1].batch1_retention_acc >= 0.20


def test_two_level_hierarchical_monty_composition_and_top_down_prediction(tmp_path: Path) -> None:
    from monty_lang.eval.hierarchy_eval import (
        ATOMIC_EVENTS,
        CAUSAL_SLOTS,
        CAUSAL_STORIES,
        run_hierarchy_benchmark,
    )
    from monty_lang.learning.hierarchical_lm import HierarchicalMontyStack

    bridge = _mock_bridge()

    # 1. Verify exact Level-1 -> Level-2 composition, order sensitivity, top-down
    #    outcome prediction, and persistent checkpoint reload.
    stack = HierarchicalMontyStack(bridge, l1_num_lms=3, l2_num_lms=3, seed=42)
    for ev_id, spec in ATOMIC_EVENTS.items():
        stack.train_atomic_event(ev_id, {"clause": spec.train_clause})
    for st in CAUSAL_STORIES:
        stack.train_story(st.story_id, list(zip(CAUSAL_SLOTS, st.events, strict=True)))

    ckpt = stack.save(tmp_path / "hier.pkl")
    reloaded = HierarchicalMontyStack(bridge, l1_num_lms=3, l2_num_lms=3, seed=42)
    reloaded.load(ckpt)

    l2_ok = 0
    td_ok = 0
    for st in CAUSAL_STORIES:
        clauses = [
            (slot, {"clause": ATOMIC_EVENTS[ev].train_clause})
            for slot, ev in zip(CAUSAL_SLOTS, st.events, strict=True)
        ]
        snap, traces = reloaded.infer_story_from_clauses(clauses)
        if snap.top_concept == st.story_id:
            l2_ok += 1
        if traces[2].l2_predicted_next_event == st.events[3]:
            td_ok += 1

    assert l2_ok == len(CAUSAL_STORIES)
    assert td_ok == len(CAUSAL_STORIES)

    # 2. Smoke-test full blind-paraphrase benchmark pipeline offline
    rep = run_hierarchy_benchmark(bridge, checkpoint_dir=tmp_path, seed=42)
    assert rep.checkpoint_verified is True
    assert len(rep.per_story) == len(CAUSAL_STORIES)


def test_broca_wernicke_relational_backend(tmp_path: Path) -> None:
    from monty_lang.pipelines.broca_wernicke import run_broca_wernicke_benchmark

    bridge = _mock_bridge()
    report = run_broca_wernicke_benchmark(
        bridge, checkpoint_dir=tmp_path, lm_backend="relational", num_lms=3, seed=42
    )
    assert set(report.taught_concepts) == {"krell", "vellumite", "thrum"}
    assert report.identify_accuracy == 1.0
    assert report.consistent_accept_rate == 1.0
    assert report.contradiction_reject_rate == 1.0


def test_sympy_exact_verifier_refutes_misconceptions_and_accepts_truth() -> None:
    from monty_lang.envs.sympy_verifier import (
        MECHANICAL_MATH_LAWS,
        verify_law_with_sympy,
    )

    expected_pass_dirs = {
        "lever_torque_balance": "decrease",
        "gear_ratio_kinematics": "decrease",
        "hooke_spring_energy": "4x",
        "ohm_power_law": "decrease",
        "power_rule_derivative": "drop",
        "bernoulli_venturi": "decrease",
    }
    for law_id, law in MECHANICAL_MATH_LAWS.items():
        bad = verify_law_with_sympy(law_id, law.probe_direction_claimed)
        assert bad.passed is False, f"Misconception should be refuted for {law_id}"
        good = verify_law_with_sympy(law_id, expected_pass_dirs[law_id])
        assert good.passed is True, f"True direction should pass for {law_id}"


def test_closed_loop_conversational_touch_improves_accuracy_and_cuts_surprise(tmp_path: Path) -> None:
    from monty_lang.pipelines.interactive_tutor import InteractiveTutorLoop

    bridge = _mock_bridge()
    loop = InteractiveTutorLoop(bridge, num_lms=3, seed=42)
    rep = loop.run(checkpoint_dir=tmp_path)
    assert rep.checkpoint_verified is True
    assert rep.rejections_corrected == 6
    assert rep.sympy_checks_run == 12
    assert rep.final_round_mean_pred_error < 0.2 * rep.round1_mean_pred_error
    assert rep.post_touch_mean_margin > rep.pre_touch_mean_margin + 1.0
    assert rep.post_touch_accuracy >= 0.66


def test_brain_fork_study_persists_and_compares_cohorts(tmp_path: Path) -> None:
    from monty_lang.eval.brain_forking import run_brain_fork_study

    bridge = _mock_bridge()
    rep = run_brain_fork_study(
        bridge, output_dir=tmp_path, num_lms=2, max_workers=2, seed=42
    )
    assert Path(rep.base_checkpoint).exists()
    assert len(rep.brains) == 8
    assert {"control", "similar", "different", "mixed"} == set(rep.cohort_summary.keys())
    for b in rep.brains:
        assert Path(b.checkpoint_path).exists()
    assert rep.federated_vote_early_acc >= 0.25


def test_sleep_consolidation_nrem_and_rem_persists_morning_brain(tmp_path: Path) -> None:
    from monty_lang.learning.sleep import run_sleep_experiment

    bridge = _mock_bridge()
    rep = run_sleep_experiment(bridge, output_dir=tmp_path, num_lms=2, seed=42)
    assert Path(rep.morning_brain).exists()
    assert rep.sleep_stats.nrem_roles_centered > 0
    assert rep.sleep_stats.nrem_sibling_planes_built > 0
    # 5 invertible laws dream both scale_up + scale_down (10) + power_rule scale_up (1) = 11
    assert rep.sleep_stats.rem_tactile_planes_stabilized == 11
    assert len(rep.sleep_stats.dream_links) > 0
    assert rep.after_full_sleep.sympy_law_margin >= rep.before_sleep.sympy_law_margin


def test_sympy_motor_environment_solvable_and_leak_free() -> None:
    from monty_lang.envs.sympy_solver_env import (
        ALL_MOTOR_ACTIONS,
        SymPyMotorEnvironment,
        build_training_problems,
        build_unseen_test_problems,
    )

    all_probs = build_training_problems() + build_unseen_test_problems()
    assert len(all_probs) == 24
    for prob in all_probs:
        env = SymPyMotorEnvironment(prob)
        s_txt, _ = env.reset()
        # Strict check: no motor action name leaked into sensory description!
        low = s_txt.lower()
        for act in ALL_MOTOR_ACTIONS:
            assert act not in low
        steps = 0
        while not env.is_goal() and steps < 6:
            for act in ALL_MOTOR_ACTIONS:
                probe = SymPyMotorEnvironment(prob)
                probe.lhs, probe.rhs = env.lhs, env.rhs
                if probe.step(act).contact != "wall":
                    env.step(act)
                    steps += 1
                    break
        assert env.is_goal(), f"Problem {prob.problem_id} did not reach exact SymPy goal"


def test_motor_solve_learns_from_sympy_walls_and_solves_unseen_zero_llm(
    tmp_path: Path,
) -> None:
    from monty_lang.pipelines.motor_math_agent import run_motor_solve_experiment

    bridge = _mock_bridge()
    rep = run_motor_solve_experiment(bridge, output_dir=tmp_path, num_lms=2, seed=42)
    assert rep.llm_chat_calls_at_test == 0
    assert rep.checkpoint_verified is True
    assert Path(rep.checkpoint_path).exists()
    # Epoch 2 hits strictly fewer tactile walls than Epoch 1 (online learning curve!)
    assert rep.epoch2_train_walls < rep.epoch1_train_walls
    # Trained morning Monty massively outperforms random motor policy on unseen equations!
    assert rep.trained_morning_monty.strict_solve_rate > rep.random_baseline.strict_solve_rate + 0.5
    assert rep.trained_morning_monty.tactile_solve_rate >= 0.75


def test_relational_lm_blas_cache_invalidates_cleanly_after_nrem() -> None:
    from monty_lang.learning.relational_lm import RelationalMontyAgent
    from monty_lang.learning.sleep import SleepConsolidator

    bridge = _mock_bridge()
    agent = RelationalMontyAgent(bridge, num_lms=2, subspace_dim=32, seed=42)
    samples = [
        ("c0", "volcano erupting molten basaltic lava from tectonic vents"),
        ("c1", "glacier carving alpine valleys through slow frozen ice shear"),
        ("c2", "turbine spinning electromagnetic copper coils inside hydro dam"),
        ("c3", "compass aligning magnetized steel needle toward arctic north"),
        ("c4", "prism splitting white sunlight into rainbow wavelength spectrum"),
        ("c5", "pendulum oscillating smoothly under gravitational restoring torque"),
    ]
    for cid, text in samples:
        agent.start_episode(mode="train", target_name=cid)
        agent.step_text("define", text)
        agent.end_episode()

    # Warm BLAS cache
    agent.start_episode(mode="eval")
    snap_before = agent.step_text("define", samples[2][1])
    assert snap_before.top_concept == "c2"

    # Run NREM downscaling (mutates node_vecs and must invalidate BLAS cache!)
    centered, _ = SleepConsolidator().run_nrem(agent)
    assert centered > 0
    assert all(lm._blas_dirty for lm in agent.lms)

    agent.start_episode(mode="eval")
    snap_after = agent.step_text("define", samples[2][1])
    assert snap_after.top_concept == "c2"


def test_scaled_brain_builder_and_glass_box_playground_session(tmp_path: Path) -> None:
    from monty_lang.envs.curriculum_500 import build_scaled_monty_brain
    from monty_lang.llm_bridge.config import LLMBridgeConfig
    from monty_lang.web.server import PlaygroundSession

    bridge = _mock_bridge()
    brain_pkl = tmp_path / "brains" / "monty_test_120.pkl"
    rep = build_scaled_monty_brain(
        bridge,
        target_count=120,
        output_path=brain_pkl,
        num_lms=2,
        max_workers=2,
        run_sleep=True,
        bundle_motor_solver=True,
    )
    assert brain_pkl.exists()
    assert rep.total_concepts >= 115
    assert rep.novel_concepts >= 30
    assert rep.motor_solver_bundled is True

    # Load into Glass-Box PlaygroundSession & test every interactive workflow (0 LLM calls!)
    cfg = LLMBridgeConfig(backend="mock", embedding_dim=64)
    session = PlaygroundSession(cfg, initial_brain=brain_pkl, runs_root=tmp_path)
    st = session.get_state()
    assert st["concepts_count"] == rep.total_concepts
    assert st["raw_mode"] is True
    assert st["llm_chat_calls"] == 0

    # 1) Feed clue on invented Truth-Serum concept
    clue_res = session.step_clue(
        "A hollow ceramic collar mounted around glacial drill pipes that harvests vibration into warm brine.",
        role="define",
    )
    assert clue_res["entry"]["top_concept"] == "vortel_ring"
    assert clue_res["state"]["llm_chat_calls"] == 0

    # 2) Teach brand-new 1-shot concept & search it
    teach_res = session.teach_concept(
        name="ember_valve",
        family="novel",
        facts={
            "define": "Self-closing graphite damper mounted inside wood-stove flues.",
            "cause": "Melts its tin-bismuth latch when flue gas overheats.",
        },
    )
    assert teach_res["concept_id"] == "ember_valve"
    search_res = session.search_concepts(query="ember_valve", novel_only=True)
    assert any(c["concept_id"] == "ember_valve" for c in search_res["concepts"])

    # 3) Poke a SymPy law & inspect concept neighbors
    poke_res = session.poke_claim(
        concept_id="lever_torque_balance",
        role="perturbation:scale_up",
        claim="Doubling effort lever arm distance halves the required effort force.",
    )
    assert poke_res["has_tactile_planes"] is True
    insp = session.inspect_concept("vortel_ring")
    assert insp["is_novel"] is True
    assert len(insp["nearest_neighbors"]) > 0

    # 4) Run Zero-LLM SymPy Motor Solver on an unseen user equation!
    solve_res = session.solve_equation(equation="E = m*v^2/2", target="v")
    assert solve_res["llm_chat_calls"] == 0
    assert solve_res["solved"] is True

    # 5) Fork/save brain & run live NREM sleep
    sleep_res = session.run_nrem_sleep()
    assert sleep_res["roles_centered"] > 0
    fork_res = session.save_fork("my_fork")
    assert Path(fork_res["saved_path"]).exists()


def test_level1_cochlear_audio_htm_speed_invariance_and_multisensory_voting() -> None:
    from monty_lang.pipelines.audio_htm_monty import run_audio_benchmark
    from monty_lang.sensors.audio_cochlea import (
        CochlearAudioEncoder,
        float_to_wav_bytes,
        synthesize_spoken_text,
    )

    # Verify WAV roundtrip + cochlear SDR sparsity
    wav = synthesize_spoken_text("vortel ring", speed=1.0, pitch_hz=135.0)
    enc = CochlearAudioEncoder()
    stream = enc.encode_wav_bytes(float_to_wav_bytes(wav))
    assert stream.frame_vecs.shape[1] == 48
    assert stream.frame_sdrs.shape[1] == 256
    assert int(stream.frame_sdrs[0].sum()) == 16

    # Run full 4-part Level 1 Audio + HTM + Dual Audio/Text benchmark
    bridge = _mock_bridge()
    rep = run_audio_benchmark(bridge)
    # 1. HTM learns spoken sequence online & flags mid-phrase unexpected splice
    assert rep.htm_pass3_anomaly < rep.htm_pass1_anomaly * 0.5
    assert rep.htm_splice_unexpected_half_anomaly > rep.htm_splice_familiar_half_anomaly * 2.0
    # 2. Change-gated HTM beats Fixed-Clock dramatically on slow (0.70x) & fast (1.35x) speech!
    assert rep.change_gated_slow_acc > rep.fixed_clock_slow_acc + 0.5
    assert rep.change_gated_fast_acc > rep.fixed_clock_fast_acc + 0.5
    # 3. Multisensory Audio + Text lateral voting beats BOTH noisy audio & partial text alone!
    assert rep.multisensory_voting_acc >= rep.noisy_audio_only_acc
    assert rep.multisensory_voting_acc > rep.partial_text_only_acc
    # 4. Cross-modal 2-voice training improves extreme unseen speaker over 1-voice!
    assert rep.multi_voice_unseen_speaker_acc > rep.single_voice_unseen_speaker_acc


def test_autonomous_reading_contradiction_quarantine_and_multihop_reasoning(
    tmp_path: Path,
) -> None:
    from monty_lang.eval.multihop_eval import run_multihop_benchmark
    from monty_lang.learning.knowledge_graph_lm import ConnectedMontyBrain

    bridge = _mock_bridge()
    rep = run_multihop_benchmark(bridge, output_dir=tmp_path, num_lms=2, seed=42)
    assert rep.checkpoint_verified is True
    assert Path(rep.checkpoint_path).exists()
    # All 4 planted opposite-polarity rumors must be caught & quarantined!
    assert rep.contradictions_quarantined == 4
    assert rep.contradiction_catch_rate == 1.0
    assert rep.monty_llm_chat_calls_at_test == 0
    # Zero-LLM signed graph walk solves 2-hop, 3-hop, and 4-hop causal questions!
    assert rep.monty_2hop_acc >= 0.83
    assert rep.monty_3plus_hop_acc >= 0.83
    assert rep.monty_overall_acc > rep.flat_rag_overall_acc + 0.5

    # Verify spreading activation & custom raw-text ingestion after reload
    reloaded = ConnectedMontyBrain(bridge, num_lms=2, subspace_dim=64, seed=42)
    reloaded.load(rep.checkpoint_path)
    spread = reloaded.predict_downstream("kestrel_vane", max_hops=4)
    assert spread["start_concept"] == "kestrel_vane"
    found_map = {e["concept"]: e["net_polarity"] for e in spread["effects"]}
    assert found_map["marrow_lens"] == -1  # (+1)*(-1)*(-1)*(-1) = -1!
    assert found_map["amber_moss"] == 1  # (+1)*(-1)*(-1) = +1!


def test_sparse_sdr_inverted_index_scales_prunes_sleeps_and_persists(
    tmp_path: Path,
) -> None:
    from monty_lang.eval.scale_50k import run_scale_50k_benchmark

    bridge = _mock_bridge()
    rep = run_scale_50k_benchmark(
        bridge,
        scale_points=(500, 3000),
        output_dir=tmp_path,
        num_lms=2,
        subspace_dim=48,
        sdr_size=1024,
        sdr_k=20,
        candidate_k=128,
        seed=42,
    )
    assert len(rep.scale_rows) == 2
    r_3k = rep.scale_rows[-1]
    assert r_3k.num_concepts == 3000
    # Sparse SDR inverted index prunes > 90% of LTM and runs faster than dense scan!
    assert r_3k.sparse_pruning_pct > 90.0
    assert r_3k.speedup_vs_dense > 1.2
    # O(N) Minicolumn-Bucket Sparse NREM runs cleanly and builds sibling planes
    assert r_3k.nrem_planes_built > 0
    assert r_3k.ram_mb > 0.0
    # Checkpoint round-trip at max scale matches pre-save accuracy
    assert rep.max_scale_disk_mb > 0.0
    assert abs(rep.max_scale_reloaded_acc - r_3k.sparse_post_acc) < 1e-6


def test_unified_monty_chat_routes_all_organs_and_refuses_unknowns(tmp_path: Path) -> None:
    from monty_lang.envs.curriculum_500 import build_scaled_monty_brain
    from monty_lang.llm_bridge.config import LLMBridgeConfig
    from monty_lang.web.server import PlaygroundSession

    bridge = _mock_bridge()
    brain_pkl = tmp_path / "brains" / "chat_test.pkl"
    build_scaled_monty_brain(
        bridge,
        target_count=100,
        output_path=brain_pkl,
        num_lms=2,
        max_workers=2,
        run_sleep=True,
        bundle_motor_solver=True,
    )

    session = PlaygroundSession(
        LLMBridgeConfig(backend="mock", embedding_dim=64),
        initial_brain=brain_pkl,
        runs_root=tmp_path,
    )
    assert session.raw_mode is True

    # 1) Lookup invented concept
    t1 = session.chat_turn("What is a vortel_ring?")["turn"]
    assert t1["organ"] == "ltm_lookup"
    assert t1["active_concept"] == "vortel_ring"
    assert t1["llm_chat_calls_this_turn"] == 0

    # 2) 1-Shot Teach brand-new concept & recall immediately
    t2 = session.chat_turn(
        "Remember that ember_valve is a self-closing graphite stove flue damper."
    )["turn"]
    assert t2["organ"] == "one_shot_teach"
    t3 = session.chat_turn("Tell me about ember_valve")["turn"]
    assert t3["organ"] == "ltm_lookup"
    assert "graphite" in t3["reply"].lower()

    # 3) Zero-LLM 4-Hop Causal Reasoning
    t4 = session.chat_turn(
        "What happens to marrow_lens if kestrel_vane increases?"
    )["turn"]
    assert t4["organ"] == "multihop_reason"
    assert "decreases" in t4["reply"].lower()
    assert t4["llm_chat_calls_this_turn"] == 0

    # 4) Contradiction quarantine during natural chat
    t5 = session.chat_turn(
        "Remember that silt_pulse raises kelp_salinity in the tanks."
    )["turn"]
    assert t5["organ"] == "contradiction_blocked"

    # 5) Zero-LLM SymPy Equation Solver
    t6 = session.chat_turn("Can you solve E = m*v^2/2 for v?")["turn"]
    assert t6["organ"] == "sympy_solver"
    assert "sqrt" in t6["reply"].lower()

    # 6) Physics tactile claim check
    t7 = session.chat_turn(
        "Wait, wouldn't tripling a lever handle require more force?"
    )["turn"]
    assert t7["organ"] == "tactile_check"

    # 7) Explicit offline NREM sleep via natural chat
    t8 = session.chat_turn("Please run sleep consolidation now.")["turn"]
    assert t8["organ"] == "sleep_consolidate"

    # 8a) Unknown topic with auto_learn_unknowns=False refuses honestly (no hallucination)
    t8b = session.chat_turn(
        "How does an electric motor work?",
        auto_learn_unknowns=False,
    )["turn"]
    assert t8b["organ"] == "honest_unknown"

    # 8b) Unknown topic with auto_learn_unknowns=True triggers 10-step curiosity loop inline!
    t9 = session.chat_turn(
        "How does an electric motor work?",
        auto_learn_unknowns=True,
        auto_learn_turns=10,
    )["turn"]
    assert t9["organ"] == "auto_curiosity_learn"
    assert len(t9["brain_trace"]["turns"]) == 10
    assert t9["brain_trace"]["verified_edges_added"] >= 2

    # 8c) Immediately after auto-learning, Monty remembers 'electric_motor' from LTM (0 LLM calls)!
    t10 = session.chat_turn("What is an electric motor?", auto_learn_unknowns=True)["turn"]
    assert t10["organ"] == "ltm_lookup"
    assert t10["active_concept"] == "electric_motor"
    assert t10["llm_chat_calls_this_turn"] == 0


def test_real_wordnet_sparse_brain_builds_and_loads_in_playground(tmp_path: Path) -> None:
    from monty_lang.envs.wordnet_10k import build_real_10k_monty_brain
    from monty_lang.llm_bridge.config import LLMBridgeConfig
    from monty_lang.web.server import PlaygroundSession

    bridge = _mock_bridge()
    out_pkl = tmp_path / "brains" / "monty_sparse_test.pkl"
    rep = build_real_10k_monty_brain(
        bridge,
        wordnet_xml_gz=tmp_path / "missing_wordnet.xml.gz",  # offline fallback test
        curriculum_json=tmp_path / "missing_curr.json",
        target_total=120,
        output_path=out_pkl,
        num_lms=2,
        subspace_dim=48,
        sdr_size=512,
        sdr_k=16,
        candidate_k=64,
    )
    assert out_pkl.exists()
    assert rep.total_concepts >= 90

    # Load Sparse SDR bundle directly into PlaygroundSession & test Chat + Poke + Sleep!
    session = PlaygroundSession(
        LLMBridgeConfig(backend="mock", embedding_dim=64),
        initial_brain=out_pkl,
        runs_root=tmp_path,
    )
    st = session.get_state()
    assert st["concepts_count"] == rep.total_concepts
    t1 = session.chat_turn("What is a vortel_ring?")["turn"]
    assert t1["organ"] == "ltm_lookup"
    poke = session.poke_claim(
        concept_id="lever_torque_balance",
        role="perturbation:scale_up",
        claim="Doubling effort lever arm distance halves the required effort force.",
    )
    assert poke["has_tactile_planes"] is True
    slp = session.run_nrem_sleep()
    assert slp["roles_centered"] > 0


def test_curiosity_explorer_learns_verifies_and_discovers_multihop_chains(
    tmp_path: Path,
) -> None:
    from monty_lang.pipelines.curiosity_explorer import CuriosityExplorer

    bridge = _mock_bridge()
    explorer = CuriosityExplorer(bridge, seed=42)
    ckpt = tmp_path / "explored.pkl"
    rep = explorer.explore("electric motor", max_turns=10, save_path=ckpt)
    assert ckpt.exists()
    assert rep.turns_executed == 10
    assert len(rep.new_concepts_learned) >= 3
    # Counterfactual verification promoted verified signed causal edges!
    assert rep.verified_edges_added >= 2
    assert rep.nrem_naps_taken >= 1
    # Must discover genuine 2+ hop causal chains purely from its own questions!
    assert len(rep.discovered_multihop_chains) >= 1
    # Verify anti-drift guardrail rejects off-topic rabbit holes
    assert explorer._topic_relevance("astrology_chart", "horoscope gossip") < explorer.relevance_threshold


def test_level2_schema_induction_and_hands_to_feet_transfer(tmp_path: Path) -> None:
    from monty_lang.learning.knowledge_graph_lm import CausalEdge, ConnectedMontyBrain
    from monty_lang.pipelines.curiosity_explorer import CuriosityExplorer

    bridge = _mock_bridge()
    kg = ConnectedMontyBrain(bridge, num_lms=2, subspace_dim=48, seed=42)

    # Teach two distinct concrete motor pathways (vocal cords + hands)
    pathways = [
        ("motor_cortex", "corticobulbar_tract", "signals", "doc_vocal"),
        ("corticobulbar_tract", "laryngeal_nerve", "drives", "doc_vocal"),
        ("laryngeal_nerve", "laryngeal_muscles", "activates", "doc_vocal"),
        ("motor_cortex", "corticospinal_tract", "signals", "doc_hand"),
        ("corticospinal_tract", "ulnar_nerve", "drives", "doc_hand"),
        ("ulnar_nerve", "hand_muscles", "activates", "doc_hand"),
    ]
    for src, tgt, rel, doc in pathways:
        for cid in (src, tgt):
            kg.concept_descs.setdefault(cid, f"{cid.replace('_', ' ')} in nervous system")
            kg.register_concept_type(cid)
        kg.edges[(src, tgt)] = CausalEdge(
            source=src,
            target=tgt,
            relation=rel,
            polarity=1,
            evidence_text=f"{src} {rel} {tgt}",
            doc_id=doc,
        )

    # 1) 0-LLM REM Sleep Schema Mining must induce a 3-hop schema purely via morphology (0 domain hacks!)
    mined = kg.run_rem_schema_mining()
    assert len(mined) >= 1
    top_schema = mined[0]
    assert top_schema["support"] >= 2
    assert top_schema["slot_types"] == ["cortex", "tract", "nerve", "muscle"]
    assert top_schema["invariant_anchors"]["0"] == "motor_cortex"

    # 2) 0-LLM Pre-Query Hypothesis for unseen "brain motor control of human feet"
    hyp = kg.propose_schema_hypothesis("brain motor control of human feet")
    assert hyp is not None
    assert hyp.matched is True
    assert hyp.llm_chat_calls == 0
    assert hyp.predicted_slots[0]["status"] == "invariant"
    assert hyp.predicted_slots[0]["value"] == "motor_cortex"
    assert [s["status"] for s in hyp.predicted_slots[1:]] == ["missing", "missing", "missing"]

    # 3) CuriosityExplorer uses schema_slot_fill and converges early (<= 5 turns vs 10!)
    explorer = CuriosityExplorer(bridge, kg_brain=kg, seed=42)
    ckpt = tmp_path / "schema_brain.pkl"
    rep = explorer.explore("brain motor control of human feet", max_turns=10, save_path=ckpt)
    assert rep.schema_transfer_used is True
    assert rep.pre_llm_hypothesis is not None
    assert rep.turns[0].drive == "schema_slot_fill"
    assert rep.turns_executed <= 5
    assert rep.turns_saved_estimate >= 5
    assert rep.verified_edges_added >= 2
    # Support of induced schema grows from 2 -> 3+ after REM!
    assert rep.schemas_mined_after[0]["support"] >= 3

    # 4) Checkpoint round-trip preserves induced Level-2 schemas & concept types
    kg_reloaded = ConnectedMontyBrain(bridge, num_lms=2, subspace_dim=48, seed=42)
    kg_reloaded.load(ckpt)
    assert len(kg_reloaded.schemas) >= 1
    assert "motor_cortex" in kg_reloaded.concept_types

    # 5) Regression test: shared hub edge across 2 episodes (e.g. motor_cortex -> corticospinal_tract
    # confirmed by both hands & feet) bridges cleanly, while single-episode edges never bleed!
    kg_shared = ConnectedMontyBrain(bridge, num_lms=2, subspace_dim=48, seed=42)
    for cid in (
        "motor_cortex",
        "corticospinal_tract",
        "spinal_alpha_motor_neurons",
        "lower_motor_neurons",
    ):
        kg_shared.concept_descs[cid] = cid.replace("_", " ")
        kg_shared.register_concept_type(cid)
    kg_shared.edges[("motor_cortex", "corticospinal_tract")] = CausalEdge(
        source="motor_cortex",
        target="corticospinal_tract",
        relation="drives",
        polarity=1,
        evidence_text="shared descending hub",
        doc_id="explore:hands:t2",
        episodes=["explore:hands", "explore:feet"],
    )
    kg_shared.edges[("corticospinal_tract", "spinal_alpha_motor_neurons")] = CausalEdge(
        source="corticospinal_tract",
        target="spinal_alpha_motor_neurons",
        relation="excites",
        polarity=1,
        evidence_text="hands lower motor neuron",
        doc_id="explore:hands:t3",
        episodes=["explore:hands"],
    )
    kg_shared.edges[("corticospinal_tract", "lower_motor_neurons")] = CausalEdge(
        source="corticospinal_tract",
        target="lower_motor_neurons",
        relation="increases",
        polarity=1,
        evidence_text="feet lower motor neuron",
        doc_id="explore:feet:t10",
        episodes=["explore:feet"],
    )
    shared_mined = kg_shared.run_rem_schema_mining()
    assert len(shared_mined) >= 1
    assert shared_mined[0]["support"] == 2
    assert shared_mined[0]["slot_types"] == ["cortex", "tract", "neuron"]
    assert shared_mined[0]["invariant_anchors"]["0"] == "motor_cortex"
    assert shared_mined[0]["invariant_anchors"]["1"] == "corticospinal_tract"

    # 6) Regression test: single-episode synonyms MUST NOT self-induce a Level-2 schema!
    kg_single = ConnectedMontyBrain(bridge, num_lms=2, subspace_dim=48, seed=42)
    for src, tgt in [
        ("excitation_system", "rotor"),
        ("rotor", "stator_voltage"),
        ("rotor", "internal_emf"),
    ]:
        for cid in (src, tgt):
            kg_single.concept_descs[cid] = cid.replace("_", " ")
            kg_single.register_concept_type(cid, "voltage" if cid in ("stator_voltage", "internal_emf") else "")
        kg_single.edges[(src, tgt)] = CausalEdge(
            source=src,
            target=tgt,
            relation="induces",
            polarity=1,
            evidence_text="single episode",
            doc_id="explore:sync_generator:t2",
            episodes=["explore:sync_generator"],
        )
    assert kg_single.run_rem_schema_mining() == []

    # 7) Domain-agnostic generality check: brand-new SOFTWARE CACHING domain (mixed signs [-1, +1])
    # Zero software keywords exist in schema_induction.py!
    kg_sw = ConnectedMontyBrain(bridge, num_lms=2, subspace_dim=48, seed=42)
    for src, tgt, rel, pol, ep in [
        ("redis_cache_hits", "origin_database_load", "reduces", -1, "explore:redis_application_cache"),
        ("origin_database_load", "api_response_latency", "increases", 1, "explore:redis_application_cache"),
        ("cdn_cache_hits", "origin_server_load", "reduces", -1, "explore:cdn_edge_cache"),
        ("origin_server_load", "page_load_latency", "increases", 1, "explore:cdn_edge_cache"),
    ]:
        for cid in (src, tgt):
            kg_sw.concept_descs[cid] = cid.replace("_", " ")
            kg_sw.register_concept_type(cid)
        kg_sw.edges[(src, tgt)] = CausalEdge(
            source=src,
            target=tgt,
            relation=rel,
            polarity=pol,
            evidence_text=f"{src} {rel} {tgt}",
            doc_id=f"{ep}:t2",
            episodes=[ep],
        )
    sw_mined = kg_sw.run_rem_schema_mining()
    assert len(sw_mined) >= 1
    assert sw_mined[0]["support"] == 2
    assert sw_mined[0]["edge_polarities"] == [-1, 1]
    sw_hyp = kg_sw.propose_schema_hypothesis("database query cache latency")
    assert sw_hyp is not None and sw_hyp.llm_chat_calls == 0


def test_six_universal_cognitive_coordinates_and_legacy_compat() -> None:
    from monty_lang.learning.cognitive_roles import (
        UNIVERSAL_ROLES,
        resolve_role_for_ltm,
    )
    from monty_lang.learning.relational_lm import RelationalMontyAgent
    from monty_lang.learning.sparse_sdr_lm import SparseSDRMontyAgent

    bridge = _mock_bridge()
    assert UNIVERSAL_ROLES == (
        "identity",
        "structure",
        "antecedent",
        "consequence",
        "context",
        "contrast",
    )
    assert resolve_role_for_ltm("identity", {"define", "parts"}) == "define"
    assert resolve_role_for_ltm("define", {"identity", "context"}) == "identity"

    # 1) Teach non-engineering concepts across all 6 Universal Cognitive Coordinates
    agent = SparseSDRMontyAgent(bridge, num_lms=2, subspace_dim=48, sdr_size=256, sdr_k=12, seed=42)
    concepts = {
        "french_revolution": {
            "identity": "Radical 1789 political upheaval overthrowing the Bourbon monarchy in France.",
            "structure": "Monarchy, Estates-General, National Assembly, Jacobins, and sans-culottes.",
            "antecedent": "Sovereign debt crisis, bread famine, and feudal tax inequality.",
            "consequence": "Abolition of feudalism, Declaration of Rights, and rise of Napoleon.",
            "context": "Late 18th-century Enlightenment Europe under fiscal collapse.",
            "contrast": "Unlike gradual British parliamentary reform, it violently abolished the crown.",
        },
        "betrayal": {
            "identity": "Deliberate violation of presumed loyalty, confidence, or fiduciary trust.",
            "structure": "Betrayer, trusting party, shared expectation or pact, and hidden breach.",
            "antecedent": "Self-interest, fear, resentment, or external coercion.",
            "consequence": "Collapse of social trust, alienation, and retaliatory conflict.",
            "context": "Close personal alliances, diplomatic treaties, or fiduciary relationships.",
            "contrast": "Unlike an honest mistake or open disagreement, it involves deceptive breach.",
        },
    }
    for cid, role_map in concepts.items():
        agent.start_episode(mode="train", target_name=cid)
        for r, txt in role_map.items():
            agent.step_text(r, txt)
        agent.end_episode()

    # Recall purely via the new 'context' and 'contrast' coordinates (0 LLM)!
    agent.start_episode(mode="eval")
    snap = agent.step_text("context", "Late 18th-century Enlightenment Europe under fiscal collapse.")
    assert snap.top_concept == "french_revolution"

    agent.start_episode(mode="eval")
    snap2 = agent.step_text("contrast", "Unlike an honest mistake, it involves deceptive breach of loyalty.")
    assert snap2.top_concept == "betrayal"

    # 2) Legacy compatibility: brain trained with 'define' answers 'identity' seamlessly!
    legacy = RelationalMontyAgent(bridge, num_lms=2, subspace_dim=48, seed=42)
    legacy.start_episode(mode="train", target_name="vortel_ring")
    legacy.step_text("define", "Hollow ceramic collar converting glacier drill vibration to heat.")
    legacy.end_episode()

    legacy.start_episode(mode="eval")
    snap3 = legacy.step_text("identity", "Hollow ceramic collar converting glacier drill vibration to heat.")
    assert snap3.top_concept == "vortel_ring"
    assert legacy.prediction_error("vortel_ring", "identity", "Hollow ceramic collar converting glacier drill vibration to heat.") < 0.15


def test_sparse_sdr_hive_mind_multi_llm_fork_and_merge(tmp_path: Path) -> None:
    import pytest

    from monty_lang.learning.knowledge_graph_lm import CausalEdge, ConnectedMontyBrain
    from monty_lang.learning.sparse_sdr_lm import SparseSDRMontyAgent
    from monty_lang.pipelines.hive_mind_merge import (
        ForkAssignment,
        run_sparse_hive_mind_merge,
    )

    bridge = _mock_bridge()
    base = SparseSDRMontyAgent(
        bridge, num_lms=2, subspace_dim=48, sdr_size=256, sdr_k=12, seed=42
    )
    cards: dict[str, dict[str, object]] = {}
    baseline_items = {
        "vortel_ring": "Hollow ceramic collar converting glacier drill vibration into warm brine.",
        "dax": "Bioluminescent tide-pool signal stone that flashes amber when salt drops.",
        "calyx_gate": "Counterweighted salt-ballast sluice gate protecting kelp chambers.",
        "marrow_lens": "Amber-oil subterranean optical prism channeling rooftop daylight.",
    }
    for cid, txt in baseline_items.items():
        base.start_episode(mode="train", target_name=cid)
        base.step_text("identity", txt)
        base.end_episode()
        cards[cid] = {"family": "novel", "is_novel": True, "facts": {"identity": txt}}

    kg = ConnectedMontyBrain(bridge, num_lms=2, subspace_dim=48, seed=42)
    out_pkl = tmp_path / "hive_merged.pkl"

    # Fork 4 parallel Sparse SDR workers against 4 distinct model labels & topics!
    assignments = [
        ForkAssignment("fork_1", "electric motor", chat_model="model_alpha", max_turns=6),
        ForkAssignment("fork_2", "steam turbine", chat_model="model_beta", max_turns=6),
        ForkAssignment("fork_3", "solar inverter", chat_model="model_gamma", max_turns=6),
        ForkAssignment("fork_4", "wind generator", chat_model="model_delta", max_turns=6),
    ]
    rep = run_sparse_hive_mind_merge(
        embed_bridge=bridge,
        base_agent=base,
        base_kg=kg,
        concept_cards=cards,
        assignments=assignments,
        max_workers=4,
        run_post_merge_nrem=True,
        save_merged_agent_path=out_pkl,
    )
    assert out_pkl.exists()
    assert rep.num_forks == 4
    assert rep.baseline_retention_before == 1.0
    assert rep.baseline_retention_after == 1.0
    assert rep.concepts_after > rep.concepts_before
    assert rep.edges_added >= 4

    # Verify cross-LLM consensus & cross-LLM conflict quarantine directly on KG merge!
    kg_a = ConnectedMontyBrain(bridge, num_lms=2, subspace_dim=48, seed=42)
    kg_b = ConnectedMontyBrain(bridge, num_lms=2, subspace_dim=48, seed=42)
    for k_i, m_name, pol_conflict in ((kg_a, "llm_alpha", 1), (kg_b, "llm_beta", -1)):
        for n in ("rate_hike", "inflation", "housing_price"):
            k_i.concept_descs[n] = n.replace("_", " ")
        # Agreed edge across both LLMs -> Cross-LLM Consensus!
        k_i.edges[("rate_hike", "inflation")] = CausalEdge(
            "rate_hike", "inflation", "lowers", -1, "agreed", "ep1", episodes=["ep1"], source_models=[m_name]
        )
        # Opposite polarity between LLM alpha & LLM beta -> Quarantined!
        k_i.edges[("rate_hike", "housing_price")] = CausalEdge(
            "rate_hike", "housing_price", "shifts", pol_conflict, "disputed", "ep2", episodes=["ep2"], source_models=[m_name]
        )
    merge_stats = kg_a.merge_from(kg_b)
    assert len(merge_stats["cross_model_consensus"]) == 1
    assert set(merge_stats["cross_model_consensus"][0]["source_models"]) == {"llm_alpha", "llm_beta"}
    assert len(merge_stats["cross_model_conflicts"]) == 1
    assert len(kg_a.quarantined_contradictions) == 1

    # Verify incompatible seed merge raises ValueError cleanly
    wrong_seed = SparseSDRMontyAgent(
        bridge, num_lms=2, subspace_dim=48, sdr_size=256, sdr_k=12, seed=999
    )
    with pytest.raises(ValueError, match="incompatible"):
        base.merge_from(wrong_seed)


def test_continuous_curiosity_forager_picks_internal_gaps_and_respects_budget(tmp_path) -> None:
    from monty_lang.learning.knowledge_graph_lm import CausalEdge, ConnectedMontyBrain
    from monty_lang.learning.sparse_sdr_lm import SparseSDRMontyAgent
    from monty_lang.llm_bridge.client import LLMBridge, LLMBridgeConfig
    from monty_lang.pipelines.curiosity_forager import (
        ContinuousCuriosityForager,
        ForagerConfig,
    )
    from monty_lang.web.server import PlaygroundSession

    cfg = LLMBridgeConfig(backend="mock", embedding_dim=128)
    bridge = LLMBridge(cfg)
    agent = SparseSDRMontyAgent(
        bridge, num_lms=2, subspace_dim=48, sdr_size=256, sdr_k=12, seed=42
    )
    kg = ConnectedMontyBrain(bridge, num_lms=2, subspace_dim=48, seed=42)
    kg.concept_descs["solar_panel"] = "A photovoltaic panel converting sunlight to DC power."
    kg.concept_descs["battery_bank"] = "An energy storage bank of rechargeable cells."
    kg.edges[("solar_panel", "battery_bank")] = CausalEdge(
        "solar_panel",
        "battery_bank",
        "charges",
        1,
        "Sunlight drives solar panel current into battery bank.",
        "seed_ep",
        episodes=["seed_ep"],
    )
    cards = {
        "microgrid": {"family": "energy", "facts": {"define": "A localized power grid."}},
        "inverter": {"family": "energy", "facts": {"define": "Converts DC electricity to AC."}},
    }

    autosave_path = tmp_path / "forager_kg.pkl"
    forager = ContinuousCuriosityForager(
        bridge=bridge,
        kg_brain=kg,
        main_agent=agent,
        concept_cards=cards,
    )
    st = forager.run_sync(
        ForagerConfig(
            max_cycles=3,
            max_total_llm_calls=12,
            max_turns_per_cycle=5,
            min_turns_per_cycle=3,
            cooldown_seconds=0.0,
            tutor_models=["mock-alpha", "mock-beta"],
            autosave_kg_path=str(autosave_path),
        )
    )
    assert not st.running
    assert st.cycles_completed >= 2
    assert st.llm_calls_used <= 12
    assert st.cycles[0].gap_source == "dangling_causal_node"
    assert st.cycles[0].chosen_topic == "battery bank"
    assert "solar panel" in st.cycles[0].context_hint
    assert autosave_path.exists()

    # Verify analogy_sibling mode + multi-instance Parallel Swarm Forager merge!
    from monty_lang.pipelines.curiosity_forager import (
        SwarmForagerSpec,
        run_parallel_swarm_forager,
    )

    swarm_agent = SparseSDRMontyAgent(
        bridge, num_lms=2, subspace_dim=48, sdr_size=256, sdr_k=12, seed=42
    )
    swarm_cards: dict[str, dict[str, object]] = {}
    for cid, txt in {
        "electric_generator": "Converts mechanical rotation into alternating electrical current.",
        "steam_turbine": "Extracts thermal energy from pressurized steam into shaft rotation.",
        "solar_inverter": "Converts direct current from photovoltaic arrays into grid AC power.",
        "wind_alternator": "Converts aerodynamic rotor torque into electrical voltage.",
        "water_pump": "Uses a rotating impeller to raise fluid pressure and flow rate.",
        "heat_exchanger": "Transfers thermal energy across a conducting barrier between two fluids.",
    }.items():
        swarm_agent.start_episode(mode="train", target_name=cid)
        swarm_agent.step_text("identity", f"{cid.replace('_', ' ')}: {txt}")
        swarm_agent.end_episode()
        swarm_cards[cid] = {"family": "energy", "is_novel": False, "facts": {"identity": txt}}

    swarm_kg = ConnectedMontyBrain(bridge, num_lms=2, subspace_dim=48, seed=42)
    swarm_rep = run_parallel_swarm_forager(
        embed_bridge=bridge,
        base_agent=swarm_agent,
        base_kg=swarm_kg,
        concept_cards=swarm_cards,
        specs=[
            SwarmForagerSpec("inst_1", "electrical generation", ["mock-a", "mock-b"], max_cycles=2, max_total_llm_calls=8, max_turns_per_cycle=4, min_turns_per_cycle=3, forage_mode="balanced"),
            SwarmForagerSpec("inst_2", "thermal turbines", ["mock-b", "mock-a"], max_cycles=2, max_total_llm_calls=8, max_turns_per_cycle=4, min_turns_per_cycle=3, forage_mode="analogy"),
            SwarmForagerSpec("inst_3", "power conversion", ["mock-a"], max_cycles=2, max_total_llm_calls=8, max_turns_per_cycle=4, min_turns_per_cycle=3, forage_mode="balanced"),
            SwarmForagerSpec("inst_4", "fluid flow", ["mock-b"], max_cycles=2, max_total_llm_calls=8, max_turns_per_cycle=4, min_turns_per_cycle=3, forage_mode="frontier"),
        ],
        max_workers=4,
        baseline_sample_size=6,
    )
    assert swarm_rep.num_instances == 4
    assert swarm_rep.total_cycles == 8
    assert swarm_rep.baseline_retention_before == 1.0
    assert swarm_rep.baseline_retention_after == 1.0
    assert swarm_rep.concepts_after >= swarm_rep.concepts_before
    assert any("analogy_sibling" in inst.gap_sources for inst in swarm_rep.instances)

    # Verify PlaygroundSession background Start / Status / Stop wiring
    session = PlaygroundSession(cfg, runs_root=tmp_path)
    started = session.start_forager(
        max_cycles=1,
        max_total_llm_calls=5,
        max_turns_per_cycle=4,
        cooldown_seconds=0.0,
        focus_topic="electric circuit",
    )
    assert "forager" in started
    assert session.forager is not None
    if session.forager._thread is not None:
        session.forager._thread.join(timeout=10.0)
    final_status = session.get_forager_status()["forager"]
    assert not final_status["running"]
    assert final_status["cycles_completed"] == 1
    assert final_status["llm_calls_used"] <= 5
    stopped = session.stop_forager()
    assert "forager" in stopped


def test_understanding_proof_semantic_fusion_and_cortical_xray(tmp_path) -> None:
    from monty_lang.eval.understanding_proof import run_understanding_proof
    from monty_lang.learning.knowledge_graph_lm import CausalEdge, ConnectedMontyBrain
    from monty_lang.learning.sparse_sdr_lm import SparseSDRMontyAgent
    from monty_lang.llm_bridge.client import LLMBridge, LLMBridgeConfig
    from monty_lang.web.server import PlaygroundSession

    cfg = LLMBridgeConfig(backend="mock", embedding_dim=128)
    bridge = LLMBridge(cfg)

    # 1. Cross-fork semantic entity fusion (rotor_assembly_rotation -> rotor_rotation)
    kg_a = ConnectedMontyBrain(bridge, num_lms=2, subspace_dim=48, seed=42)
    kg_b = ConnectedMontyBrain(bridge, num_lms=2, subspace_dim=48, seed=42)
    kg_a.concept_descs["rotor_rotation"] = "Spinning motion of the generator rotor shaft."
    kg_a.concept_descs["alternating_current"] = "Oscillating electrical current induced in stator coils."
    kg_a.edges[("rotor_rotation", "alternating_current")] = CausalEdge(
        "rotor_rotation",
        "alternating_current",
        "induces",
        1,
        "Rotor rotation induces alternating current.",
        "ep_a",
        episodes=["ep_a"],
        source_models=["model_a"],
    )
    kg_b.concept_descs["rotor_assembly_rotation"] = "Spinning motion of the turbine rotor assembly shaft."
    kg_b.concept_descs["alternating_current"] = "Alternating electrical current generated in windings."
    kg_b.edges[("rotor_assembly_rotation", "alternating_current")] = CausalEdge(
        "rotor_assembly_rotation",
        "alternating_current",
        "induces",
        1,
        "Rotor assembly rotation induces alternating current.",
        "ep_b",
        episodes=["ep_b"],
        source_models=["model_b"],
    )
    m_stats = kg_a.merge_from(kg_b, semantic_fusion=True)
    assert any(
        f["incoming"] == "rotor_assembly_rotation" and f["canonical"] == "rotor_rotation"
        for f in m_stats["fused_entities"]
    )
    assert len(m_stats["cross_model_consensus"]) == 1

    # 2. Full 5-part 0-LLM Understanding Proof benchmark
    rep = run_understanding_proof(bridge)
    assert rep.llm_chat_calls_at_test_time == 0
    assert len(rep.tests) == 5
    assert rep.overall_full_monty_acc > rep.overall_flat_vector_acc
    assert rep.overall_full_monty_acc >= 0.85
    # Test 2 (backward diagnosis + competing causes), Test 3 (structural analogy), Test 4 (lie detection)
    by_id = {t.test_id: t for t in rep.tests}
    assert by_id["test_2_causal_counterfactuals"].full_monty_acc == 1.0
    assert by_id["test_3_structural_analogy"].full_monty_acc == 1.0
    assert by_id["test_4_lie_detection"].full_monty_acc == 1.0

    # 3. Cortical Column X-Ray & Live TBP Ablations
    sdr = SparseSDRMontyAgent(
        bridge, num_lms=3, subspace_dim=48, sdr_size=256, sdr_k=12, seed=42
    )
    for cid, txt in {
        "electric_motor": "Converts electrical current into mechanical shaft rotation.",
        "water_pump": "Uses a spinning impeller to raise fluid pressure and flow.",
        "solar_panel": "Converts sunlight photons directly into direct electric current.",
    }.items():
        sdr.start_episode(mode="train", target_name=cid)
        sdr.step_text("identity", txt)
        sdr.end_episode()
    sdr.run_sparse_nrem()
    sdr.start_episode(mode="eval")
    sdr.step_text("identity", "Converts electrical current into mechanical shaft rotation.")
    xray = sdr.get_cortical_xray()
    assert len(xray["columns"]) == 3
    assert len(xray["columns"][0]["query_sdr_bits"]) == 12
    assert len(xray["columns"][0]["anatomy"]) >= 1

    # Verify live ablation toggling works
    ab = sdr.set_tbp_ablations(
        lateral_voting=False,
        displacement_edges=False,
        nrem_planes=False,
        active_lm_mask=[True, False, False],
    )
    assert ab["lateral_voting"] is False
    assert ab["active_lm_mask"] == [True, False, False]

    # 4. PlaygroundSession X-Ray & Proof wiring
    session = PlaygroundSession(cfg, runs_root=tmp_path)
    x_res = session.get_cortical_xray()
    assert "xray" in x_res
    p_res = session.run_understanding_proof_live()
    assert p_res["proof"]["llm_chat_calls_at_test_time"] == 0

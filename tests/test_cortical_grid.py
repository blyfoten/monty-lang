"""Tests for Domain-Agnostic Cortical Grid-Cell Reference Frames (0 LLM, 0 SymPy)."""

from __future__ import annotations

import itertools
from pathlib import Path

from monty_lang.eval.grid_abstraction_proof import run_grid_abstraction_proof
from monty_lang.learning.cortical_brain import CorticalBrain
from monty_lang.learning.cortical_grid import CorticalGridMemory
from monty_lang.llm_bridge.client import LLMBridge
from monty_lang.llm_bridge.config import LLMBridgeConfig
from monty_lang.pipelines.unified_chat import UnifiedMontyChat


def test_full_multi_domain_grid_abstraction_proof() -> None:
    """All 8 sections of the 0-LLM, 0-SymPy Multi-Domain Grid-Cell Proof must PASS."""
    rep = run_grid_abstraction_proof(use_default_grammar=True)
    assert rep.zero_sympy_in_brain is True
    assert rep.llm_calls == 0
    assert rep.arithmetic_l1_unseen_sums["passed"] is True
    assert rep.arithmetic_l2_emergent_axioms["passed"] is True
    assert rep.arithmetic_l3_zero_shot_inverse["passed"] is True
    assert rep.arithmetic_l4_hierarchical_multiply["passed"] is True
    assert rep.calendar_cyclic_frame["passed"] is True
    assert rep.calendar_cyclic_frame["auto_detected_cycle_period"] == 7
    assert rep.musical_scale_frame["passed"] is True
    assert rep.spatial_2d_navigation["passed"] is True
    assert rep.passed is True


def test_grid_memory_persistence_and_zero_sympy_chat_teaching(tmp_path: Path) -> None:
    """Teach ordered spaces & rules in plain English via Chat (0 LLM, 0 SymPy) and reload cleanly."""
    cfg = LLMBridgeConfig(backend="mock", embedding_dim=64)
    bridge = LLMBridge(cfg)
    brain_dir = tmp_path / "grid_chat_brain"
    brain = CorticalBrain(bridge, path=brain_dir)
    try:
        chat = UnifiedMontyChat(
            brain,
            solve_fn=None,  # Explicitly 0 SymPy inside Chat!
            sleep_fn=dict,
            use_default_grammar=False,
        )

        # 1. Teach cyclic calendar in plain English -> auto-detect period 7
        t_cal = chat.handle_message(
            "Remember that Tuesday comes after Monday. Wednesday comes after Tuesday. "
            "Thursday comes after Wednesday. Friday comes after Thursday. "
            "Saturday comes after Friday. Sunday comes after Saturday. "
            "Monday comes after Sunday.",
            raw_mode=True,
        )
        assert t_cal.organ == "grid_reference_frame"
        assert t_cal.llm_chat_calls_this_turn == 0
        assert "period=7" in t_cal.reply

        q_fri = chat.handle_message("What is 3 days after Friday?", raw_mode=True)
        assert q_fri.organ == "grid_reference_frame"
        assert "monday" in q_fri.reply.lower()

        q_dist = chat.handle_message("How many days from Tuesday to Saturday?", raw_mode=True)
        assert q_dist.organ == "grid_reference_frame"
        assert "4" in q_dist.reply

        # 2. Teach number ordering + addition + multiplication rules (0 SymPy, 0 LLM)
        order_sent = " ".join(f"{i + 1} comes after {i}." for i in range(25))
        t_num = chat.handle_message(
            f"Remember that {order_sent} "
            "To add B to A, step A forward and step B backward until B is 0. "
            "To multiply A by B, repeat add A starting from 0 B times.",
            raw_mode=True,
        )
        assert t_num.organ == "grid_reference_frame"
        assert "add" in t_num.reply and "multiply" in t_num.reply

        q_add = chat.handle_message("What is 7 + 6?", raw_mode=True)
        assert q_add.organ == "grid_reference_frame"
        assert "= 13" in q_add.reply

        # Zero-shot inverse (subtraction never taught!)
        q_sub = chat.handle_message("What is 14 - 5?", raw_mode=True)
        assert q_sub.organ == "grid_reference_frame"
        assert "= 9" in q_sub.reply

        # Hierarchical Level-2 multiplication calling Level-1 add!
        q_mul = chat.handle_message("What is 4 * 5?", raw_mode=True)
        assert q_mul.organ == "grid_reference_frame"
        assert "= 20" in q_mul.reply
    finally:
        brain.close()

    # Reload from disk and verify Grid-Cell Frames persisted natively in CorticalStore meta
    brain2 = CorticalBrain(bridge, path=brain_dir)
    try:
        reloaded = CorticalGridMemory.from_store(brain2.store)
        assert len(reloaded.frames) == 2
        fr_cal = reloaded.find_frame_for_concepts("friday")
        assert fr_cal is not None and fr_cal.walk_steps("friday", 3).output == "monday"
        fr_num = reloaded.find_frame_with_operator("multiply", "4", "5")
        assert fr_num is not None and fr_num.execute("multiply", "4", "5").output == "20"
    finally:
        brain2.close()


def test_rem_mine_grid_frames_and_multiword_chat_queries(tmp_path: Path) -> None:
    """REM auto-mines clean linear & cyclic Grid-Cell Frames from typed_synapses (0 LLM, 0 SymPy)."""
    from monty_lang.learning.cortical_grid import mine_grid_frames_from_store

    cfg = LLMBridgeConfig(backend="mock", embedding_dim=64)
    bridge = LLMBridge(cfg)
    brain = CorticalBrain(bridge, path=tmp_path / "rem_grid_brain")
    try:
        store = brain.store
        pres = ["bill_clinton", "george_w_bush", "barack_obama", "donald_trump", "joe_biden"]
        seasons = ["spring", "summer", "autumn", "winter"]
        with store.transaction():
            for cid in [*pres, *seasons]:
                store.upsert(cid, description=f"{cid.replace('_', ' ')} entity", family="wikipedia")
            edges = []
            for a, b in itertools.pairwise(pres):
                edges.append((a, "successor", b, 0.98, 1))
                edges.append((b, "predecessor", a, 0.98, 1))
            for i in range(len(seasons)):
                a, b = seasons[i], seasons[(i + 1) % len(seasons)]
                edges.append((a, "next", b, 0.98, 1))
                edges.append((b, "previous", a, 0.98, 1))
            store.add_typed_synapses(edges)

        _, stats = mine_grid_frames_from_store(store, min_chain_len=4, max_frames=20)
        assert stats.frames_mined == 2
        assert stats.cyclic_frames_mined == 1
        assert stats.concepts_anchored == 9

        # Multi-word natural queries over REM-mined Wikipedia chain in Chat (0 LLM, 0 SymPy)
        chat = UnifiedMontyChat(brain, solve_fn=None, sleep_fn=dict, use_default_grammar=False)
        q1 = chat.handle_message("Who came 2 presidents before Barack Obama?", raw_mode=True)
        assert q1.organ == "grid_reference_frame"
        assert "bill clinton" in q1.reply.lower()

        q2 = chat.handle_message("How many presidents from Bill Clinton to Joe Biden?", raw_mode=True)
        assert q2.organ == "grid_reference_frame"
        assert "4 forward step" in q2.reply

        q3 = chat.handle_message("What is 2 seasons after autumn?", raw_mode=True)
        assert q3.organ == "grid_reference_frame"
        assert "spring" in q3.reply.lower()
    finally:
        brain.close()


def test_grid_cell_lateral_voting_into_sensory_lms(tmp_path: Path) -> None:
    """Active Grid-Cell Reference Frames cast lateral neighborhood votes into the 3 sensory LMs."""
    cfg = LLMBridgeConfig(backend="local", embedding_dim=64)
    bridge = LLMBridge(cfg)
    brain = CorticalBrain(bridge, path=tmp_path / "grid_vote_brain")
    try:
        # Two concepts with identical sensory descriptions -> indistinguishable by text alone!
        shared_desc = "An elected political leader who served as head of state."
        with brain.store.transaction():
            for cid, desc in (
                ("leader_alpha", "First leader in the chronological succession."),
                ("leader_beta", shared_desc),
                ("distractor_gamma", shared_desc),
            ):
                brain.start_episode(mode="train", target_name=cid)
                brain.step_text("define", desc)
                brain.end_episode()
                brain.store.upsert(cid, description=desc, facts={"define": desc}, family="test")

        # Anchor leader_alpha -> leader_beta on a Grid-Cell Reference Frame (distractor_gamma is NOT on it)
        gmem = CorticalGridMemory()
        fr = gmem.get_or_create_frame("rem_leaders")
        fr.observe_chain(["leader_alpha", "leader_beta", "leader_delta", "leader_omega"])
        gmem.save_to_store(brain.store)
        brain.reload_grid_memory()

        # Baseline without grid context: identical evidence for leader_beta and distractor_gamma
        brain.start_episode(mode="eval")
        base_snap = brain.step_text("define", shared_desc)
        ev_beta_0 = base_snap.all_evidences.get("leader_beta", 0.0)
        ev_dist_0 = base_snap.all_evidences.get("distractor_gamma", 0.0)
        assert abs(ev_beta_0 - ev_dist_0) < 1e-4

        # With grid context anchored at leader_alpha: Grid-Cell lateral vote boosts leader_beta!
        brain.start_episode(mode="eval")
        brain.set_grid_context("leader_alpha")
        grid_snap = brain.step_text("define", shared_desc)
        ev_beta_1 = grid_snap.all_evidences.get("leader_beta", 0.0)
        ev_dist_1 = grid_snap.all_evidences.get("distractor_gamma", 0.0)
        assert ev_beta_1 > ev_dist_1
        assert grid_snap.top_concept == "leader_beta"
    finally:
        brain.close()

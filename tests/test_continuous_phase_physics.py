"""Tests for Continuous/Log-Scale Cortical Phase Frames & Blind Virtual-Touch Physics Discovery."""

from __future__ import annotations

import math
from pathlib import Path

from monty_lang.eval.continuous_physics_proof import run_continuous_physics_proof
from monty_lang.learning.continuous_grid import (
    ContinuousManifoldMemory,
    ContinuousPhaseAxis,
)
from monty_lang.learning.cortical_brain import CorticalBrain
from monty_lang.llm_bridge.client import LLMBridge
from monty_lang.llm_bridge.config import LLMBridgeConfig
from monty_lang.pipelines.unified_chat import UnifiedMontyChat


def test_continuous_phase_axis_log_and_linear_precision() -> None:
    """Multi-scale continuous phase ring attractors unwrap accurately across 6+ orders of magnitude."""
    log_ax = ContinuousPhaseAxis(scale="log")
    for val in (0.005, 0.25, 1.0, 7.5, 420.0, 125_000.0):
        z = log_ax.encode(val)
        dec = log_ax.decode(z)
        assert abs(dec - val) / val < 1e-5

    # Pure phase shift multiplies by exact ratio without symbolic multiplication
    z3 = log_ax.encode(3.5)
    z_shifted = log_ax.shift_ratio(z3, 9.0)
    assert abs(log_ax.decode(z_shifted) - 31.5) < 1e-4
    assert abs(log_ax.measure_ratio(z3, z_shifted) - 9.0) < 1e-4

    lin_ax = ContinuousPhaseAxis(scale="linear")
    for val in (-120.5, -1.25, 0.0, 3.14159, 450.25):
        z = lin_ax.encode(val)
        assert abs(lin_ax.decode(z) - val) < 1e-4


def test_blind_virtual_touch_continuous_physics_proof(tmp_path: Path) -> None:
    """All 7 mystery physical systems + anonymized gravity + isomorphisms + oscillator rollout PASS (0 LLM, 0 SymPy)."""
    cfg = LLMBridgeConfig(backend="mock", embedding_dim=64)
    bridge = LLMBridge(cfg)
    brain = CorticalBrain(bridge, path=tmp_path / "physics_brain")
    try:
        rep = run_continuous_physics_proof(brain.store, persist_to_store=True)
        assert rep.llm_calls == 0
        assert rep.sympy_calls == 0
        assert rep.passed is True
        assert all(s["passed"] for s in rep.systems_discovered)
        assert rep.blind_anonymized_check["passed"] is True
        assert rep.compositional_chains["passed"] is True
        assert rep.dimensional_checks["passed"] is True
        assert rep.oscillator_rollout["passed"] is True
        assert len(rep.isomorphic_pairs) >= 2

        # Verify persistence across reload
        reloaded = ContinuousManifoldMemory.from_store(brain.store)
        assert len(reloaded.manifolds) == 9
    finally:
        brain.close()


def test_continuous_log_manifolds_in_live_0llm_chat_and_compare(tmp_path: Path) -> None:
    """Natural English scaling teach, forward/inverse counterfactual queries & manifold isomorphism in 0-LLM Chat."""
    cfg = LLMBridgeConfig(backend="mock", embedding_dim=64)
    bridge = LLMBridge(cfg)
    brain = CorticalBrain(bridge, path=tmp_path / "physics_chat_brain")
    try:
        # Discover & persist all 7 mystery systems into brain via Virtual Touch
        rep = run_continuous_physics_proof(brain.store, persist_to_store=True)
        assert rep.passed is True

        chat = UnifiedMontyChat(brain, solve_fn=None, sleep_fn=dict, use_default_grammar=False)

        # 1. Forward unseen scaling query (velocity triples -> kinetic energy 9x)
        r_fwd = chat.handle_message("What happens to kinetic energy if velocity triples?", raw_mode=True)
        assert r_fwd.organ == "continuous_phase_manifold"
        assert r_fwd.llm_chat_calls_this_turn == 0
        assert abs(r_fwd.brain_trace["predicted_ratio"] - 9.0) < 1e-3

        # 2. Bidirectional INVERSE scaling query (kinetic energy quadruples -> velocity 2x!)
        r_inv = chat.handle_message("What happens to velocity if kinetic energy quadruples?", raw_mode=True)
        assert r_inv.organ == "continuous_phase_manifold"
        assert r_inv.brain_trace["mode"] == "bidirectional inverse"
        assert abs(r_inv.brain_trace["predicted_ratio"] - 2.0) < 1e-3

        # 3. Multi-variable joint intervention (volume halves AND temperature doubles -> pressure 4x!)
        r_joint = chat.handle_message(
            "What happens to pressure if volume halves and temperature doubles?", raw_mode=True
        )
        assert r_joint.organ == "continuous_phase_manifold"
        assert abs(r_joint.brain_trace["predicted_ratio"] - 4.0) < 1e-3

        # 4. Inverse-square law (distance triples -> gravity 1/9x!)
        r_grav = chat.handle_message("What happens to gravity if distance triples?", raw_mode=True)
        assert r_grav.organ == "continuous_phase_manifold"
        assert abs(r_grav.brain_trace["predicted_ratio"] - (1.0 / 9.0)) < 1e-3
        assert "1/9×" in r_grav.reply

        # 5. Teach a brand-new scaling law in English & query its inverse!
        r_teach = chat.handle_message(
            "Remember that doubling distance reduces radiation by 4x.", raw_mode=True
        )
        assert r_teach.organ == "continuous_phase_manifold"
        assert math.isclose(r_teach.brain_trace["manifold"]["coeffs"][1], 2.0, abs_tol=1e-2)

        r_rad = chat.handle_message("What happens to distance if radiation quadruples?", raw_mode=True)
        assert r_rad.organ == "continuous_phase_manifold"
        assert abs(r_rad.brain_trace["predicted_ratio"] - 0.5) < 1e-3

        # 6. Multi-manifold compositional chaining (3-hop drop: double height -> velocity x sqrt(2)!)
        r_drop = chat.handle_message("What happens to velocity if height doubles?", raw_mode=True)
        assert r_drop.organ == "continuous_phase_manifold"
        assert r_drop.brain_trace["hops"] == 3
        assert abs(r_drop.brain_trace["predicted_ratio"] - math.sqrt(2.0)) < 1e-3

        # 7. Multi-manifold coupled propagation (2-hop circuit: double voltage -> power x 4!)
        r_pow = chat.handle_message(
            "What happens to power if voltage doubles and resistance stays constant?", raw_mode=True
        )
        assert r_pow.organ == "continuous_phase_manifold"
        assert r_pow.brain_trace["hops"] == 2
        assert abs(r_pow.brain_trace["predicted_ratio"] - 4.0) < 1e-3

        # 8. Orthogonal Dimensional Reference Frame checks (reject meters + seconds, accept kinetic + potential)
        r_bad_dim = chat.handle_message("Can you add meters and seconds?", raw_mode=True)
        assert r_bad_dim.organ == "continuous_phase_manifold"
        assert r_bad_dim.brain_trace["dimensional_check"]["compatible"] is False
        assert "DIMENSION_MISMATCH" in r_bad_dim.reply

        r_good_dim = chat.handle_message("Can you add kinetic energy and potential energy?", raw_mode=True)
        assert r_good_dim.organ == "continuous_phase_manifold"
        assert r_good_dim.brain_trace["dimensional_check"]["compatible"] is True

        # 9. Cross-domain manifold isomorphism in Compare organ!
        r_cmp = chat.handle_message("Compare kinetic energy and spring energy.", raw_mode=True)
        assert r_cmp.organ == "cross_domain_compare"
        assert r_cmp.llm_chat_calls_this_turn == 0
        assert "L4:ContinuousPhaseManifold" in r_cmp.brain_trace["comparison"]["active_layers"]
        assert r_cmp.brain_trace["comparison"]["isomorphic_manifold"]["signature"] == [1.0, 2.0]
    finally:
        brain.close()

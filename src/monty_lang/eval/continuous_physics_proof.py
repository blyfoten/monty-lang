"""Falsifiable Proof: Continuous/Log-Scale Phase Frames & Blind Virtual-Touch Physics Discovery (0 LLM, 0 SymPy).

Proves three capabilities strictly without hardcoded physics equations inside Monty's brain:
1. **Blind Active Discovery + Bidirectional Inverse Generalization:**
   Monty pokes 7 opaque external physical systems (including fully anonymized ``ch_0..ch_k``
   channels!) using minimal control-of-variables perturbations, discovers each invariant
   manifold on continuous/log-scale phase rings, and achieves ``< 1%`` error on BOTH strictly
   held-out forward interventions AND bidirectional inverse queries (solving for any input var).
2. **Cross-Domain Manifold Isomorphism (Unification Without Domain Labels):**
   Automatically discovers that ``kinetic_energy`` ↔ ``spring_energy`` share identical
   ``[1.0, 2.0]`` log-phase geometry, and ``newton_second_law`` ↔ ``ohms_law`` share identical
   ``[1.0, 1.0]`` log-phase geometry.
3. **Continuous Time-Stepped Dynamics Rollout (Harmonic Oscillator):**
   Learns ``ẍ`` purely from 4 local virtual-touch probes and mentally simulates an unseen initial
   condition across 40 time steps via phase-ring integration with ``r >= 0.99``.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from monty_lang.envs.virtual_physics_world import (
    ExternalHarmonicOscillator,
    MysteryPhysicalSystem,
    build_virtual_physics_suite,
)
from monty_lang.learning.continuous_grid import (
    ContinuousManifoldMemory,
    CoupledPhaseManifold,
    TemporalPhaseRollout,
    discover_coupled_manifold,
)


def active_discover_system(system: MysteryPhysicalSystem) -> tuple[CoupledPhaseManifold, int]:
    """Active control-of-variables + joint-interaction experimentation (0 LLM, 0 SymPy).

    Performs single-axis perturbations to isolate each variable's exponent/slope, plus one
    joint multi-variable interaction probe that maximally disambiguates additive conservation
    (``a + b``) from multiplicative scaling (``a · b``).
    """
    base = dict(system.baseline_inputs)
    obs: list[dict[str, float]] = [system.observe(base)]
    # 1. Orthogonal single-axis probes (isolate each variable's partial effect)
    for var in system.input_vars:
        p1 = dict(base)
        p1[var] = base[var] * 2.0 if base[var] > 0 else base[var] + 5.0
        obs.append(system.observe(p1))
    # 2. Joint interaction probe (disambiguates multiplicative log-manifold vs additive linear-manifold!)
    p_joint = {
        var: (base[var] * 2.0 if base[var] > 0 else base[var] + 5.0)
        for var in system.input_vars
    }
    obs.append(system.observe(p_joint))
    # 3. Asymmetric joint probe (distinguishes non-linear power exponents cleanly)
    p_asym = {
        var: (base[var] * (3.0 if idx % 2 == 0 else 1.5) if base[var] > 0 else base[var] + 7.0)
        for idx, var in enumerate(system.input_vars)
    }
    obs.append(system.observe(p_asym))

    mf = discover_coupled_manifold(
        name=system.name,
        observations=obs,
        variables=[system.output_var, *system.input_vars],
        primary_var=system.output_var,
        domain_hint=system.domain,
    )
    return mf, len(obs)


@dataclass
class ContinuousPhysicsProofReport:
    elapsed_seconds: float
    llm_calls: int
    sympy_calls: int
    systems_discovered: list[dict[str, Any]]
    blind_anonymized_check: dict[str, Any]
    isomorphic_pairs: list[dict[str, Any]]
    oscillator_rollout: dict[str, Any]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_continuous_physics_proof(
    store: Any | None = None,
    *,
    persist_to_store: bool = False,
) -> ContinuousPhysicsProofReport:
    """Run all 3 falsifiable continuous/log-scale phase-frame proofs (0 LLM, 0 SymPy)."""
    t0 = time.perf_counter()
    suite = build_virtual_physics_suite()
    memory = ContinuousManifoldMemory.from_store(store) if store is not None else ContinuousManifoldMemory()

    systems_out: list[dict[str, Any]] = []
    all_systems_ok = True

    for sys_env in suite:
        mf, probes = active_discover_system(sys_env)
        memory.add(mf)

        # Evaluate strictly held-out forward AND bidirectional inverse predictions!
        fwd_errs: list[float] = []
        inv_errs: list[float] = []
        for hp in sys_env.heldout_inputs:
            truth = sys_env.observe(hp)
            # Forward prediction: predict output_var from held-out input_vars
            pred_out = mf.predict_value(sys_env.output_var, hp)
            denom = max(1e-6, abs(truth[sys_env.output_var]))
            fwd_errs.append(abs(pred_out - truth[sys_env.output_var]) / denom)

            # Bidirectional inverse prediction: solve for LAST input_var given output_var + other inputs!
            inv_var = sys_env.input_vars[-1]
            known_for_inv = {k: v for k, v in truth.items() if k != inv_var}
            pred_inv = mf.predict_value(inv_var, known_for_inv)
            inv_denom = max(1e-6, abs(truth[inv_var]))
            inv_errs.append(abs(pred_inv - truth[inv_var]) / inv_denom)

        max_fwd = max(fwd_errs)
        max_inv = max(inv_errs)
        kind_ok = mf.kind == sys_env.expected_kind
        sys_ok = kind_ok and max_fwd < 0.01 and max_inv < 0.01
        if not sys_ok:
            all_systems_ok = False

        systems_out.append(
            {
                "name": sys_env.name,
                "domain": sys_env.domain,
                "probes_used": probes,
                "discovered_kind": mf.kind,
                "expected_kind": sys_env.expected_kind,
                "discovered_law": mf.render_law(),
                "signature": list(mf.dimensionless_signature()),
                "max_heldout_forward_rel_err": round(max_fwd, 6),
                "max_heldout_inverse_rel_err": round(max_inv, 6),
                "passed": sys_ok,
            }
        )

    # 2. Blind Anonymized Channel Proof (ch_0, ch_1, ch_2, ch_3 for universal gravitation!)
    grav_blind = next(s for s in suite if s.name == "universal_gravitation").anonymized()
    mf_blind, blind_probes = active_discover_system(grav_blind)
    blind_ratio = mf_blind.predict_scaling_ratio("ch_0", {"ch_3": 3.0})  # tripling distance -> 1/9!
    blind_err = abs(blind_ratio - (1.0 / 9.0)) / (1.0 / 9.0)
    blind_ok = mf_blind.kind == "log_power_law" and blind_err < 0.01
    blind_check = {
        "probes_used": blind_probes,
        "discovered_law": mf_blind.render_law(),
        "triple_ch3_predicted_ratio": round(blind_ratio, 6),
        "expected_ratio": round(1.0 / 9.0, 6),
        "rel_err": round(blind_err, 6),
        "passed": blind_ok,
    }

    # 3. Cross-Domain Manifold Isomorphism Discovery (0 domain labels!)
    iso_pairs = memory.find_isomorphic_pairs()
    pair_names = {frozenset((p["manifold_a"], p["manifold_b"])) for p in iso_pairs}
    iso_ok = (
        frozenset(("kinetic_energy", "spring_energy")) in pair_names
        and frozenset(("newton_second_law", "ohms_law")) in pair_names
    )

    # 4. Continuous Time-Stepped Dynamics Rollout (Harmonic Oscillator)
    osc = ExternalHarmonicOscillator(stiffness=4.0, mass=1.0, damping=0.0)
    # 4 tiny local sensor probes -> learn TemporalPhaseRollout
    probe_pts = [(1.0, 0.0), (-0.5, 1.0), (0.0, -1.5), (2.0, 0.5)]
    samples = [(x, v, osc.probe_acceleration(x, v)) for x, v in probe_pts]
    rollout_col = TemporalPhaseRollout.learn_from_samples("harmonic_oscillator", samples, dt=0.02)
    # Unseen initial condition simulated across 80 steps (1.6s, > half full oscillation!)
    dt, steps = 0.02, 80
    pred_traj = rollout_col.rollout(x0=2.5, v0=-1.0, dt=dt, steps=steps)
    true_traj = osc.true_trajectory(x0=2.5, v0=-1.0, dt=dt, steps=steps)
    px = np.array([p[0] for p in pred_traj], dtype=np.float64)
    tx = np.array([t[0] for t in true_traj], dtype=np.float64)
    corr = float(np.corrcoef(px, tx)[0, 1])
    rmse = float(math.sqrt(float(np.mean((px - tx) ** 2))))
    osc_ok = corr >= 0.995 and rmse < 0.08
    osc_out = {
        "probes_used": len(samples),
        "learned_k_x": rollout_col.k_x,
        "learned_k_v": rollout_col.k_v,
        "steps_simulated": steps,
        "trajectory_correlation": round(corr, 6),
        "position_rmse": round(rmse, 5),
        "passed": osc_ok,
    }

    if persist_to_store and store is not None:
        memory.save_to_store(store)

    passed = all_systems_ok and blind_ok and iso_ok and osc_ok
    return ContinuousPhysicsProofReport(
        elapsed_seconds=round(time.perf_counter() - t0, 3),
        llm_calls=0,
        sympy_calls=0,
        systems_discovered=systems_out,
        blind_anonymized_check=blind_check,
        isomorphic_pairs=iso_pairs,
        oscillator_rollout=osc_out,
        passed=passed,
    )

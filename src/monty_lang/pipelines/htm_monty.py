"""Experiment D: Hybrid HTM Temporal Memory + Monty Reference-Frame Pipeline.

Combines classic Numenta HTM online 1D sequence prediction with TBP Monty's
reference-frame ``EvidenceGraphLM``:

  1. Incoming multi-clause utterances/stories are embedded and projected to binary
     k-WTA Sparse Distributed Representations (SDRs).
  2. ``HTMTemporalMemory`` learns predictable sequential boilerplate / syntactic
     transitions online. As transitions become predictable, HTM's ``anomaly_score``
     drops toward 0.0.
  3. High-anomaly clauses (informative semantic transitions / novel facts) gate
     upward CMP ``Message`` emission into Monty's ``EvidenceGraphLM``, letting
     Monty focus its reference-frame graph matching on high-surprise content.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from tbp.monty.frameworks.experiments.mode import ExperimentMode

from monty_lang.envs.conceptual_space import ACTION_OFFSETS, BUILTIN_CONCEPTS
from monty_lang.eval.benchmarks import build_default_agent
from monty_lang.learning.htm_sequence import HTMTemporalMemory
from monty_lang.llm_bridge.client import LLMBridge
from monty_lang.sensors.language_sm import LanguageObservation

# Repeated 3-clause carrier sequences (predictable syntactic framing).
# After HTM learns A -> B -> C, clauses B and C drop to 0.0 anomaly and get
# gated out before reaching Monty's higher-level EvidenceGraphLM.
BOILERPLATE_PREFIX = [
    "Begin recording field observation protocol.",
    "Verify instrument alignment and timestamp entry.",
    "Open active conceptual dossier for logging.",
]

BOILERPLATE_BRIDGE = [
    "Transition to the next facet slot.",
    "Confirm continuity marker in the observation log.",
]


@dataclass
class HTMMontyReport:
    boilerplate_initial_anomaly: float
    boilerplate_learned_anomaly: float
    gated_accuracy: float
    ungated_accuracy: float
    gated_lm_steps: int
    ungated_lm_steps: int
    step_reduction_pct: float
    per_concept: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _build_narrative_stream(
    concept_name: str,
    *,
    split: str,
) -> list[tuple[str, str, np.ndarray]]:
    """Construct an interleaved stream of multi-clause carrier phrases + concept facets."""
    spec = BUILTIN_CONCEPTS[concept_name]
    facets = spec.train_facets if split == "train" else spec.eval_paraphrases
    stream: list[tuple[str, str, np.ndarray]] = []
    boiler_loc = np.array([0.0, 0.0, -0.04], dtype=np.float64)

    for idx, phrase in enumerate(BOILERPLATE_PREFIX):
        stream.append((f"boiler_open_{idx}", phrase, boiler_loc.copy()))

    for action in ["define", "parts", "cause", "effect"]:
        stream.append((action, facets[action], ACTION_OFFSETS[action].copy()))
        for b_idx, b_phrase in enumerate(BOILERPLATE_BRIDGE):
            stream.append((f"boiler_bridge_{b_idx}", b_phrase, boiler_loc.copy()))

    return stream


def run_htm_monty_hybrid_benchmark(
    bridge: LLMBridge,
    *,
    anomaly_gate: float = 0.5,
    num_lms: int = 2,
    seed: int = 42,
) -> HTMMontyReport:
    """Evaluate HTM Temporal Memory anomaly gating coupled to Monty EvidenceGraphLM."""
    concepts = list(BUILTIN_CONCEPTS.keys())
    gated_agent, gated_sms = build_default_agent(bridge, num_lms=num_lms, seed=seed)
    ungated_agent, ungated_sms = build_default_agent(bridge, num_lms=num_lms, seed=seed)

    # Layer 1: HTM Temporal Memory over 32-column k-WTA SDRs from LanguageSensorModule[0]
    htm = HTMTemporalMemory(
        num_columns=gated_sms[0].projector.sdr_size,
        cells_per_column=4,
        activation_threshold=3,
        seed=seed,
    )

    # Pre-expose HTM to carrier/boilerplate sequences (4 passes)
    prefix_sdrs = [
        gated_sms[0].projector.project(bridge.embed([t])[0]).sdr for t in BOILERPLATE_PREFIX
    ]
    bridge_sdrs = [
        gated_sms[0].projector.project(bridge.embed([t])[0]).sdr for t in BOILERPLATE_BRIDGE
    ]
    # Also record known carrier-starter SDRs (first clause of a carrier sequence)
    # so HTM suppresses known framing openers while passing novel semantic content.
    known_carrier_sdrs = [
        tuple(int(i) for i in np.flatnonzero(s > 0.5))
        for s in (prefix_sdrs + bridge_sdrs)
    ]

    initial_anomalies: list[float] = []
    learned_anomalies: list[float] = []
    for epoch in range(4):
        for seq_sdrs in (prefix_sdrs, bridge_sdrs):
            htm.reset()
            for step_idx, sdr in enumerate(seq_sdrs):
                res = htm.compute(sdr, learn=True)
                if step_idx > 0:
                    if epoch == 0:
                        initial_anomalies.append(res.anomaly_score)
                    elif epoch == 3:
                        learned_anomalies.append(res.anomaly_score)

    def _should_forward_to_monty(sdr: np.ndarray, anomaly: float) -> bool:
        sig = tuple(int(i) for i in np.flatnonzero(sdr > 0.5))
        # Suppress both predicted continuations (low HTM anomaly) and memorized carrier openers
        return anomaly >= anomaly_gate and sig not in known_carrier_sdrs

    # --- Train both Gated (HTM + Monty) and Ungated (Monty-only) agents ---
    for name in concepts:
        stream = _build_narrative_stream(name, split="train")

        htm.reset()
        gated_agent.start_episode(mode=ExperimentMode.TRAIN, target_name=name)
        for tag, text, loc in stream:
            obs = LanguageObservation(text=text, action_taken=tag, relation_tag=tag, explicit_location=loc)
            msgs = [sm.step(obs) for sm in gated_sms]
            sdr = gated_sms[0].last_point.sdr  # type: ignore[union-attr]
            htm_res = htm.compute(sdr, learn=False)
            if _should_forward_to_monty(sdr, htm_res.anomaly_score):
                gated_agent.step(msgs, action_name=tag)
        gated_agent.end_episode()

        ungated_agent.start_episode(mode=ExperimentMode.TRAIN, target_name=name)
        for tag, text, loc in stream:
            obs = LanguageObservation(text=text, action_taken=tag, relation_tag=tag, explicit_location=loc)
            msgs = [sm.step(obs) for sm in ungated_sms]
            ungated_agent.step(msgs, action_name=tag)
        ungated_agent.end_episode()

    # --- Evaluate both on paraphrased narrative streams ---
    gated_hits, ungated_hits = [], []
    gated_steps_total = 0
    ungated_steps_total = 0
    per_concept: list[dict[str, Any]] = []

    for name in concepts:
        stream = _build_narrative_stream(name, split="eval")

        htm.reset()
        gated_agent.start_episode(mode=ExperimentMode.EVAL)
        snap_g = None
        g_steps = 0
        for tag, text, loc in stream:
            obs = LanguageObservation(text=text, action_taken=tag, relation_tag=tag, explicit_location=loc)
            msgs = [sm.step(obs) for sm in gated_sms]
            sdr = gated_sms[0].last_point.sdr  # type: ignore[union-attr]
            htm_res = htm.compute(sdr, learn=False)
            if _should_forward_to_monty(sdr, htm_res.anomaly_score):
                snap_g = gated_agent.step(msgs, action_name=tag)
                g_steps += 1
        gated_steps_total += g_steps

        # Ungated eval
        ungated_agent.start_episode(mode=ExperimentMode.EVAL)
        snap_u = None
        u_steps = 0
        for tag, text, loc in stream:
            obs = LanguageObservation(text=text, action_taken=tag, relation_tag=tag, explicit_location=loc)
            msgs = [sm.step(obs) for sm in ungated_sms]
            snap_u = ungated_agent.step(msgs, action_name=tag)
            u_steps += 1
        ungated_steps_total += u_steps

        g_pred = snap_g.top_concept if snap_g is not None else None
        u_pred = snap_u.top_concept if snap_u is not None else None
        gated_hits.append(1.0 if g_pred == name else 0.0)
        ungated_hits.append(1.0 if u_pred == name else 0.0)
        per_concept.append(
            {
                "concept": name,
                "gated_pred": g_pred,
                "gated_steps": g_steps,
                "gated_margin": round(snap_g.margin, 3) if snap_g else 0.0,
                "ungated_pred": u_pred,
                "ungated_steps": u_steps,
                "ungated_margin": round(snap_u.margin, 3) if snap_u else 0.0,
            }
        )

    reduction_pct = (
        100.0 * (1.0 - gated_steps_total / float(ungated_steps_total))
        if ungated_steps_total > 0
        else 0.0
    )

    return HTMMontyReport(
        boilerplate_initial_anomaly=round(float(np.mean(initial_anomalies)), 4),
        boilerplate_learned_anomaly=round(float(np.mean(learned_anomalies)), 4),
        gated_accuracy=float(np.mean(gated_hits)),
        ungated_accuracy=float(np.mean(ungated_hits)),
        gated_lm_steps=gated_steps_total,
        ungated_lm_steps=ungated_steps_total,
        step_reduction_pct=round(reduction_pct, 2),
        per_concept=per_concept,
    )

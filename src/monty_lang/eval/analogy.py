"""Experiment B2: Cross-Domain Structural Analogy Transfer.

Tests whether Monty can recognize the SAME relational/causal schema across
completely different surface vocabularies (e.g. learning "negative feedback loop"
in biology and recognizing it zero-shot in software engineering or heating systems).

Compares two architectures:
  1. ``content_only``: Monty LM receives only surface-text embeddings.
  2. ``dual_stream`` (Content LM + Structure LM): A second cortical column receives
     domain-stripped relational abstractions (e.g. "ENTITY_A rises -> triggers
     REGULATOR -> suppresses ENTITY_A"), allowing Monty's reference-frame graph
     to transfer across unseen domains.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from tbp.monty.frameworks.experiments.mode import ExperimentMode

from monty_lang.envs.conceptual_space import ACTION_OFFSETS
from monty_lang.learning.language_agent import MontyLanguageAgent
from monty_lang.llm_bridge.client import LLMBridge
from monty_lang.llm_bridge.projection import SemanticReferenceFrameProjector
from monty_lang.sensors.language_sm import LanguageObservation, LanguageSensorModule

ANALOGY_ACTIONS = ["define", "cause", "effect", "contrast"]


@dataclass(frozen=True)
class AnalogySchemaSpec:
    """One abstract relational schema instantiated in two disjoint domains."""

    schema_name: str
    source_domain: str
    target_domain: str
    source_facets: dict[str, str]
    target_facets: dict[str, str]
    # Canonical domain-stripped structural templates (used offline in mock mode;
    # in live LLM mode, the Wernicke structure-extractor abstracts raw text on the fly!)
    source_structure_hint: dict[str, str]
    target_structure_hint: dict[str, str]


ANALOGY_SCHEMAS: dict[str, AnalogySchemaSpec] = {
    "negative_feedback": AnalogySchemaSpec(
        schema_name="negative_feedback",
        source_domain="biology",
        target_domain="networking",
        source_facets={
            "define": "Blood sugar regulation keeps glucose levels steady around a biological setpoint.",
            "cause": "Eating carbohydrates raises blood glucose above normal levels and signals the pancreas.",
            "effect": "Released insulin causes muscle and liver cells to absorb glucose, bringing levels back down.",
            "contrast": "Unlike runaway fever amplification, rising output triggers an opposing brake.",
        },
        target_facets={
            "define": "TCP congestion control stabilizes network packet throughput around link capacity.",
            "cause": "Sending too many packets overflows router queues and triggers dropped packet signals.",
            "effect": "The sender halves its transmission window rate, draining queue backlog back to equilibrium.",
            "contrast": "Rather than escalating traffic uncontrollably, excess load activates a counteracting throttle.",
        },
        source_structure_hint={
            "define": "REGULATOR stabilizes QUANTITY near SETPOINT via opposing correction.",
            "cause": "QUANTITY rises above SETPOINT and triggers SENSOR signal.",
            "effect": "CONTROLLER reduces QUANTITY back toward equilibrium SETPOINT.",
            "contrast": "Excess output activates opposing brake instead of runaway amplification.",
        },
        target_structure_hint={
            "define": "REGULATOR stabilizes QUANTITY near SETPOINT through opposing correction.",
            "cause": "QUANTITY exceeds SETPOINT and triggers SENSOR alert signal.",
            "effect": "CONTROLLER lowers QUANTITY back down toward stable SETPOINT.",
            "contrast": "Overload activates counteracting brake rather than escalating amplification.",
        },
    ),
    "bottleneck_cascade": AnalogySchemaSpec(
        schema_name="bottleneck_cascade",
        source_domain="traffic",
        target_domain="manufacturing",
        source_facets={
            "define": "A highway lane closure chokes vehicle flow and causes miles-long upstream gridlock.",
            "cause": "Three fast freeway lanes narrow suddenly into one single bridge tollbooth.",
            "effect": "Arriving cars queue backward through earlier exits and starve downstream roads.",
            "contrast": "Adding faster engines upstream only worsens congestion before the narrow choke point.",
        },
        target_facets={
            "define": "A slow microchip lithography oven stalls the entire electronics factory assembly line.",
            "cause": "High-speed circuit printers feed boards into one single slow curing chamber.",
            "effect": "Half-built boards pile up on upstream belts while final packaging stations sit idle.",
            "contrast": "Speeding up earlier assembly robots merely increases inventory backlog before the slow stage.",
        },
        source_structure_hint={
            "define": "Narrow CONSTRAINED_STAGE chokes FLOW and creates upstream QUEUE backlog.",
            "cause": "High-capacity UPSTREAM feeds into single low-capacity BOTTLENECK stage.",
            "effect": "Items accumulate in UPSTREAM_QUEUE while DOWNSTREAM starves idle.",
            "contrast": "Increasing UPSTREAM speed worsens QUEUE before BOTTLENECK.",
        },
        target_structure_hint={
            "define": "Slow CONSTRAINED_STAGE chokes FLOW and builds upstream QUEUE backlog.",
            "cause": "Fast UPSTREAM stages feed into one low-capacity BOTTLENECK unit.",
            "effect": "Work piles up in UPSTREAM_QUEUE while DOWNSTREAM sits starved and idle.",
            "contrast": "Speeding UPSTREAM stages merely increases QUEUE backlog before BOTTLENECK.",
        },
    ),
    "catalyst_threshold": AnalogySchemaSpec(
        schema_name="catalyst_threshold",
        source_domain="chemistry",
        target_domain="economics",
        source_facets={
            "define": "Platinum catalyst powder accelerates a slow gas reaction without being consumed itself.",
            "cause": "Reactant molecules bind briefly to the metal surface, lowering the activation energy barrier.",
            "effect": "Product gas forms thousands of times faster while the platinum stays intact for reuse.",
            "contrast": "Unlike raw fuel that burns away permanently, the facilitator remains unchanged afterward.",
        },
        target_facets={
            "define": "A standardized payment clearinghouse accelerates merchant trade without buying the goods itself.",
            "cause": "Buyers and sellers rely on trusted instant settlement, slashing transaction friction barriers.",
            "effect": "Commerce volume surges dramatically while the clearing platform operates repeatedly intact.",
            "contrast": "Unlike consumable raw materials spent in trade, the settlement broker is not used up.",
        },
        source_structure_hint={
            "define": "FACILITATOR accelerates TRANSFORMATION rate without being consumed.",
            "cause": "INPUTS interact via FACILITATOR which lowers BARRIER threshold.",
            "effect": "OUTPUT forms rapidly while FACILITATOR remains intact for reuse.",
            "contrast": "Unlike consumed RESOURCE, FACILITATOR stays unchanged after cycle.",
        },
        target_structure_hint={
            "define": "FACILITATOR speeds up TRANSFORMATION without being consumed itself.",
            "cause": "INPUTS connect through FACILITATOR lowering activation BARRIER friction.",
            "effect": "OUTPUT volume surges while FACILITATOR remains intact for repeated reuse.",
            "contrast": "Unlike consumed RESOURCE spent in process, FACILITATOR stays unchanged.",
        },
    ),
    "arms_race_escalation": AnalogySchemaSpec(
        schema_name="arms_race_escalation",
        source_domain="ecology",
        target_domain="cybersecurity",
        source_facets={
            "define": "Cheetahs and gazelles coevolve faster sprinting speeds across generations of pursuit.",
            "cause": "Faster predators catch slower prey, leaving only the swiftest prey to reproduce.",
            "effect": "Both hunter and hunted spend ever more energy simply to maintain the same survival odds.",
            "contrast": "Unlike peaceful symbiosis where both gain ease, adversarial adaptation escalates cost.",
        },
        target_facets={
            "define": "Malware authors and antivirus defenders continuously escalate code obfuscation and detection.",
            "cause": "New signature scanners block old viruses, pushing attackers to invent polymorphic evasion.",
            "effect": "Both attackers and defenders invest growing engineering effort just to keep parity.",
            "contrast": "Unlike cooperative standards reducing effort, adversarial competition drives rising cost.",
        },
        source_structure_hint={
            "define": "Two ADVERSARIES coevolve escalating CAPABILITY in competitive cycle.",
            "cause": "Stronger AGENT_A defeats weak AGENT_B, selecting for stronger counter-adaptation.",
            "effect": "Both ADVERSARIES spend rising COST merely to preserve relative parity.",
            "contrast": "Unlike cooperative SYMBIOSIS, adversarial escalation increases ongoing cost.",
        },
        target_structure_hint={
            "define": "Opposing ADVERSARIES continuously escalate CAPABILITY in competitive adaptation cycle.",
            "cause": "Upgraded AGENT_A blocks old AGENT_B, forcing counter-adaptation upgrades.",
            "effect": "Both ADVERSARIES invest growing COST just to maintain relative parity.",
            "contrast": "Unlike cooperative SYMBIOSIS, adversarial competition escalates continuous cost.",
        },
    ),
}


@dataclass
class AnalogyTransferReport:
    content_only_accuracy: float
    dual_stream_accuracy: float
    content_only_margin: float
    dual_stream_margin: float
    per_schema: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_structural_abstraction(
    bridge: LLMBridge,
    text: str,
    *,
    fallback_hint: str,
) -> str:
    """Use the LLM (Wernicke structural parser) to strip domain nouns into abstract roles."""
    if bridge.config.backend == "mock":
        return fallback_hint
    out = bridge.generate_text(
        prompt=(
            "Rewrite the sentence below as a domain-independent causal/structural pattern "
            "(<= 16 words) by replacing concrete domain nouns with abstract roles like "
            "QUANTITY, SETPOINT, REGULATOR, UPSTREAM, BOTTLENECK, QUEUE, FACILITATOR, "
            "BARRIER, ADVERSARY, COST, CAPABILITY. Keep zero domain-specific words.\n"
            f"Sentence: {text}"
        ),
        system_instruction="You extract pure domain-independent relational structure.",
        temperature=0.1,
    )
    return out.strip() or fallback_hint


def _run_analogy_condition(
    bridge: LLMBridge,
    *,
    include_structure_lm: bool,
    seed: int,
) -> tuple[float, float, dict[str, dict[str, Any]]]:
    sm_content = LanguageSensorModule(
        sensor_module_id="lang_sm_content",
        bridge=bridge,
        feature_dim=12,
        sdr_bands=4,
    )
    sms = [sm_content]
    if include_structure_lm:
        sm_struct = LanguageSensorModule(
            sensor_module_id="lang_sm_structure",
            bridge=bridge,
            projector=SemanticReferenceFrameProjector(
                input_dim=bridge.config.embedding_dim,
                feature_dim=12,
                seed=seed + 313,
            ),
            feature_dim=12,
            sdr_bands=4,
        )
        sms.append(sm_struct)

    agent = MontyLanguageAgent(sensor_modules=sms, seed=seed)

    # Train exclusively on SOURCE domains (e.g., biology, traffic, chemistry, ecology)
    for schema_name, spec in ANALOGY_SCHEMAS.items():
        agent.start_episode(mode=ExperimentMode.TRAIN, target_name=schema_name)
        for action in ANALOGY_ACTIONS:
            loc = ACTION_OFFSETS[action].copy()
            obs_c = LanguageObservation(
                text=spec.source_facets[action],
                action_taken=action,
                relation_tag=action,
                explicit_location=loc,
            )
            msgs = [sm_content.step(obs_c)]
            if include_structure_lm:
                struct_txt = extract_structural_abstraction(
                    bridge,
                    spec.source_facets[action],
                    fallback_hint=spec.source_structure_hint[action],
                )
                obs_s = LanguageObservation(
                    text=struct_txt,
                    action_taken=action,
                    relation_tag=action,
                    explicit_location=loc,
                )
                msgs.append(sms[1].step(obs_s))
            agent.step(msgs, action_name=action)
        agent.end_episode()

    # Evaluate ZERO-SHOT on completely unseen TARGET domains (networking, manufacturing, economics, cybersecurity)
    hits: list[float] = []
    margins: list[float] = []
    results: dict[str, dict[str, Any]] = {}
    for schema_name, spec in ANALOGY_SCHEMAS.items():
        agent.start_episode(mode=ExperimentMode.EVAL)
        snap = None
        for action in ANALOGY_ACTIONS:
            loc = ACTION_OFFSETS[action].copy()
            obs_c = LanguageObservation(
                text=spec.target_facets[action],
                action_taken=action,
                relation_tag=action,
                explicit_location=loc,
            )
            msgs = [sm_content.step(obs_c)]
            if include_structure_lm:
                struct_txt = extract_structural_abstraction(
                    bridge,
                    spec.target_facets[action],
                    fallback_hint=spec.target_structure_hint[action],
                )
                obs_s = LanguageObservation(
                    text=struct_txt,
                    action_taken=action,
                    relation_tag=action,
                    explicit_location=loc,
                )
                msgs.append(sms[1].step(obs_s))
            snap = agent.step(msgs, action_name=action)

        assert snap is not None
        ok = snap.top_concept == schema_name
        hits.append(1.0 if ok else 0.0)
        margins.append(snap.margin)
        results[schema_name] = {
            "predicted": snap.top_concept,
            "correct": ok,
            "margin": round(snap.margin, 4),
            "top_evidence": round(snap.top_evidence, 4),
        }

    return float(np.mean(hits)), float(np.mean(margins)), results


def run_analogy_transfer_benchmark(
    bridge: LLMBridge,
    *,
    seed: int = 42,
) -> AnalogyTransferReport:
    """Compare Content-Only Monty vs. Dual-Stream (Content + Structure) Monty on cross-domain analogies."""
    c_acc, c_margin, c_res = _run_analogy_condition(
        bridge, include_structure_lm=False, seed=seed
    )
    d_acc, d_margin, d_res = _run_analogy_condition(
        bridge, include_structure_lm=True, seed=seed
    )
    per_schema = [
        {
            "schema": name,
            "transfer": f"{spec.source_domain} -> {spec.target_domain}",
            "content_only_pred": c_res[name]["predicted"],
            "content_only_ok": c_res[name]["correct"],
            "dual_stream_pred": d_res[name]["predicted"],
            "dual_stream_ok": d_res[name]["correct"],
            "dual_stream_margin": d_res[name]["margin"],
        }
        for name, spec in ANALOGY_SCHEMAS.items()
    ]
    return AnalogyTransferReport(
        content_only_accuracy=c_acc,
        dual_stream_accuracy=d_acc,
        content_only_margin=round(c_margin, 4),
        dual_stream_margin=round(d_margin, 4),
        per_schema=per_schema,
    )

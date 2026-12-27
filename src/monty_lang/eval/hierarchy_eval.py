"""2-Level Hierarchical Compositional Story & Top-Down Causal Prediction Benchmark.

Tests whether a 2-level Monty stack (Level-1 atomic clauses -> Level-2 multi-hop
causal narratives) beats Flat Story-Embedding RAG on:
  1. **Order-Sensitive Multi-Hop Composition:** Stories share overlapping atomic
     events in different causal orders (e.g. ``hard_crash`` vs. ``contagion_bailout``).
  2. **Top-Down Causal Anticipation:** After reading only clauses 0..2, Level 2
     predicts the unseen final outcome event (clause 3) before seeing it!
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from monty_lang.eval.scale_stress import _pre_embed_batched
from monty_lang.learning.hierarchical_lm import HierarchicalMontyStack
from monty_lang.llm_bridge.client import LLMBridge

CAUSAL_SLOTS = ["step_0", "step_1", "step_2", "step_3"]


@dataclass(frozen=True)
class AtomicEventSpec:
    event_id: str
    train_clause: str
    eval_clause: str


@dataclass(frozen=True)
class CausalStorySpec:
    story_id: str
    domain: str
    events: tuple[str, str, str, str]  # step_0 -> step_1 -> step_2 -> step_3


# 18 Atomic Level-1 Events across Finance, Distributed Systems, and Immunology
ATOMIC_EVENTS: dict[str, AtomicEventSpec] = {
    # Finance (8 events)
    "rate_hike": AtomicEventSpec(
        "rate_hike",
        "The central bank raises benchmark borrowing interest rates sharply.",
        "Monetary policymakers lift short-term credit rates aggressively.",
    ),
    "demand_cools": AtomicEventSpec(
        "demand_cools",
        "Higher borrowing costs cool speculative consumer spending gradually.",
        "Expensive loans slow household purchases and hiring moderately.",
    ),
    "inflation_eases": AtomicEventSpec(
        "inflation_eases",
        "Consumer price inflation declines steadily back toward target levels.",
        "Annual price growth subsides calmly toward the central bank target.",
    ),
    "steady_growth": AtomicEventSpec(
        "steady_growth",
        "The broader economy sustains stable employment and steady output growth.",
        "Businesses keep expanding smoothly with healthy jobs and calm markets.",
    ),
    "collateral_call": AtomicEventSpec(
        "collateral_call",
        "Falling bond values trigger urgent margin calls on leveraged trading desks.",
        "Sliding asset prices force immediate collateral top-up demands on borrowers.",
    ),
    "liquidity_crunch": AtomicEventSpec(
        "liquidity_crunch",
        "Interbank cash markets freeze as lenders refuse short-term overnight funding.",
        "Wholesale cash funding dries up completely across nervous lending desks.",
    ),
    "bank_run": AtomicEventSpec(
        "bank_run",
        "Panicked depositors rush simultaneously to withdraw cash from regional banks.",
        "Frightened account holders pull deposits en masse out of commercial lenders.",
    ),
    "emergency_bailout": AtomicEventSpec(
        "emergency_bailout",
        "Treasury officials inject emergency backstop loans to rescue failing institutions.",
        "Government regulators extend crisis rescue funds to stabilize insolvent banks.",
    ),
    "moral_hazard": AtomicEventSpec(
        "moral_hazard",
        "Insulated executives take reckless leveraged bets expecting future rescues.",
        "Protected financiers gamble aggressively knowing losses will be socialized.",
    ),
    "asset_bubble": AtomicEventSpec(
        "asset_bubble",
        "Speculative mania inflates real estate and equity prices far above fundamentals.",
        "Excessive optimism drives market valuations way beyond underlying earnings.",
    ),
    # Distributed Systems (7 events)
    "traffic_spike": AtomicEventSpec(
        "traffic_spike",
        "A sudden viral event multiplies incoming API user requests tenfold.",
        "Unexpected flash crowd surges flood the gateway with massive request volume.",
    ),
    "rate_limiter_drop": AtomicEventSpec(
        "rate_limiter_drop",
        "Edge token-bucket throttles shed excess calls cleanly with HTTP 429 statuses.",
        "Gateway quota filters reject surplus client traffic early to protect capacity.",
    ),
    "backpressure_signal": AtomicEventSpec(
        "backpressure_signal",
        "Downstream workers send flow-control credits slowing upstream event producers.",
        "Saturated consumers signal upstream queues to throttle emission pace safely.",
    ),
    "steady_latency": AtomicEventSpec(
        "steady_latency",
        "Core backend services maintain fast predictable tail latency for active users.",
        "Production endpoints remain responsive with low p99 response times.",
    ),
    "queue_overflow": AtomicEventSpec(
        "queue_overflow",
        "Unbounded memory buffers fill completely and stall worker threads.",
        "Request queues saturate RAM and exhaust application thread pools.",
    ),
    "retry_storm": AtomicEventSpec(
        "retry_storm",
        "Timed-out clients resend failing requests simultaneously without backoff.",
        "Impatient callers hammer struggling servers with synchronized immediate retries.",
    ),
    "cluster_collapse": AtomicEventSpec(
        "cluster_collapse",
        "Cascading out-of-memory crashes bring the entire service cluster offline.",
        "Every replica crashes in domino fashion causing a total production outage.",
    ),
    "node_crash": AtomicEventSpec(
        "node_crash",
        "A faulty power supply abruptly kills the primary database shard server.",
        "Hardware failure drops the active leader machine off the datacenter network.",
    ),
    "circuit_breaker_trip": AtomicEventSpec(
        "circuit_breaker_trip",
        "Upstream callers trip their circuit breaker open to stop hitting the dead host.",
        "Resilience wrappers isolate the unresponsive node and fail fast locally.",
    ),
    "leader_election": AtomicEventSpec(
        "leader_election",
        "Remaining Raft replicas hold a quorum vote and promote a healthy new leader.",
        "Cluster peers reach majority consensus to elect a replacement primary node.",
    ),
    # Immunology (7 events)
    "pathogen_entry": AtomicEventSpec(
        "pathogen_entry",
        "Airborne viral particles breach mucosal barriers and enter respiratory tissue.",
        "Inhaled infectious microbes invade epithelial cells lining the airways.",
    ),
    "sentinel_alarm": AtomicEventSpec(
        "sentinel_alarm",
        "Dendritic guard cells detect foreign antigens and release chemical warning signals.",
        "Patrolling immune sentinels bind microbial proteins and broadcast alarm cytokines.",
    ),
    "antibody_surge": AtomicEventSpec(
        "antibody_surge",
        "Activated B lymphocytes multiply rapidly and secrete targeted neutralizing antibodies.",
        "Plasma cells flood the bloodstream with custom proteins locking onto the invader.",
    ),
    "pathogen_cleared": AtomicEventSpec(
        "pathogen_cleared",
        "Neutralized microbes are engulfed and cleared while memory cells persist.",
        "The infection resolves cleanly and durable immune memory remains for future exposure.",
    ),
    "cytokine_storm": AtomicEventSpec(
        "cytokine_storm",
        "Runaway inflammatory signaling loops recruit excessive aggressive immune cells.",
        "Uncontrolled hyper-inflammatory cascade floods healthy organs with toxic mediators.",
    ),
    "tissue_damage": AtomicEventSpec(
        "tissue_damage",
        "Severe collateral inflammation injures delicate lung alveoli and blood vessels.",
        "Excessive immune attack scars and damages the host's own vital organ tissue.",
    ),
    "stealth_mutation": AtomicEventSpec(
        "stealth_mutation",
        "The rapidly mutating pathogen alters its outer surface coat to disguise antigens.",
        "Genetic drift reshapes microbial surface proteins to evade receptor binding.",
    ),
    "sentinel_blind": AtomicEventSpec(
        "sentinel_blind",
        "Patrolling guard cells fail to recognize the disguised foreign invader.",
        "Host immune detectors overlook the masked microbe without sounding an alarm.",
    ),
    "chronic_infection": AtomicEventSpec(
        "chronic_infection",
        "Unchecked pathogens establish a persistent long-term reservoir inside host tissue.",
        "The lingering microbe continues replicating quietly for months without clearance.",
    ),
}

# 12 Compositional Multi-Hop Stories (heavily overlapping / reordered Level-1 events!)
CAUSAL_STORIES: list[CausalStorySpec] = [
    # Finance (4 confusable causal chains)
    CausalStorySpec(
        "soft_landing", "finance",
        ("rate_hike", "demand_cools", "inflation_eases", "steady_growth"),
    ),
    CausalStorySpec(
        "hard_crash", "finance",
        ("rate_hike", "collateral_call", "liquidity_crunch", "bank_run"),
    ),
    CausalStorySpec(
        "contagion_bailout", "finance",
        ("bank_run", "liquidity_crunch", "collateral_call", "emergency_bailout"),
    ),
    CausalStorySpec(
        "moral_hazard_bubble", "finance",
        ("liquidity_crunch", "emergency_bailout", "moral_hazard", "asset_bubble"),
    ),
    # Distributed Systems (4 confusable causal chains)
    CausalStorySpec(
        "graceful_degradation", "distributed",
        ("traffic_spike", "rate_limiter_drop", "backpressure_signal", "steady_latency"),
    ),
    CausalStorySpec(
        "cascading_outage", "distributed",
        ("traffic_spike", "queue_overflow", "retry_storm", "cluster_collapse"),
    ),
    CausalStorySpec(
        "self_healing_failover", "distributed",
        ("node_crash", "circuit_breaker_trip", "leader_election", "steady_latency"),
    ),
    CausalStorySpec(
        "retry_meltdown", "distributed",
        ("node_crash", "retry_storm", "queue_overflow", "cluster_collapse"),
    ),
    # Immunology (4 confusable causal chains)
    CausalStorySpec(
        "adaptive_clearance", "immunology",
        ("pathogen_entry", "sentinel_alarm", "antibody_surge", "pathogen_cleared"),
    ),
    CausalStorySpec(
        "cytokine_overreaction", "immunology",
        ("pathogen_entry", "sentinel_alarm", "cytokine_storm", "tissue_damage"),
    ),
    CausalStorySpec(
        "immune_evasion", "immunology",
        ("pathogen_entry", "stealth_mutation", "sentinel_blind", "chronic_infection"),
    ),
    CausalStorySpec(
        "autoimmune_flare", "immunology",
        ("sentinel_alarm", "antibody_surge", "cytokine_storm", "tissue_damage"),
    ),
]


@dataclass
class HierarchyEvalReport:
    l1_atomic_accuracy: float
    l2_story_accuracy: float
    l2_mean_margin: float
    top_down_outcome_prediction_accuracy: float
    flat_story_rag_accuracy: float
    flat_story_rag_margin: float
    checkpoint_verified: bool
    per_story: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_hierarchy_benchmark(
    bridge: LLMBridge,
    *,
    checkpoint_dir: str | Path | None = None,
    seed: int = 42,
) -> HierarchyEvalReport:
    """Train Level-1 events + Level-2 causal stories, then evaluate blind paraphrased stories."""
    # Pre-embed all atomic clauses and full stories in batched RPCs
    all_texts: list[str] = []
    for ev in ATOMIC_EVENTS.values():
        all_texts.append(ev.train_clause)
        all_texts.append(ev.eval_clause)
    for st in CAUSAL_STORIES:
        all_texts.append(" ".join(ATOMIC_EVENTS[e].train_clause for e in st.events))
        all_texts.append(" ".join(ATOMIC_EVENTS[e].eval_clause for e in st.events))
    _pre_embed_batched(bridge, all_texts)

    stack = HierarchicalMontyStack(bridge, l1_num_lms=3, l2_num_lms=3, seed=seed)

    # Phase 1: Train Level-1 atomic events (1-shot each)
    for ev_id, spec in ATOMIC_EVENTS.items():
        stack.train_atomic_event(ev_id, {"clause": spec.train_clause})

    # Phase 2: Train Level-2 multi-hop causal stories over Level-1 event IDs
    for st in CAUSAL_STORIES:
        ordered = list(zip(CAUSAL_SLOTS, st.events, strict=True))
        stack.train_story(st.story_id, ordered)

    # Optional save/reload round-trip to verify persistent hierarchical LTM
    ckpt_ok = False
    if checkpoint_dir is not None:
        ckpt_path = Path(checkpoint_dir) / "hierarchical_monty.pkl"
        stack.save(ckpt_path)
        fresh = HierarchicalMontyStack(bridge, l1_num_lms=3, l2_num_lms=3, seed=seed)
        fresh.load(ckpt_path)
        stack = fresh
        ckpt_ok = len(stack.level1.known_concepts) == len(ATOMIC_EVENTS) and len(
            stack.level2.known_concepts
        ) == len(CAUSAL_STORIES)

    # Flat Story-Embedding RAG Baseline
    flat_train_vecs = {
        st.story_id: bridge.embed(
            [" ".join(ATOMIC_EVENTS[e].train_clause for e in st.events)]
        )[0]
        for st in CAUSAL_STORIES
    }

    l1_hits: list[float] = []
    l2_hits: list[float] = []
    l2_margins: list[float] = []
    pred_outcome_hits: list[float] = []
    flat_hits: list[float] = []
    flat_margins: list[float] = []
    per_story: list[dict[str, Any]] = []

    for st in CAUSAL_STORIES:
        eval_clauses = [
            (slot, {"clause": ATOMIC_EVENTS[ev_id].eval_clause})
            for slot, ev_id in zip(CAUSAL_SLOTS, st.events, strict=True)
        ]
        l2_snap, traces = stack.infer_story_from_clauses(eval_clauses)

        # Level-1 accuracy across all 4 clauses
        story_l1_ok = [
            tr.l1_predicted_event == true_ev
            for tr, true_ev in zip(traces, st.events, strict=True)
        ]
        l1_hits.extend(1.0 if ok else 0.0 for ok in story_l1_ok)

        # Level-2 final story accuracy
        l2_ok = l2_snap.top_concept == st.story_id
        l2_hits.append(1.0 if l2_ok else 0.0)
        l2_margins.append(l2_snap.margin)

        # Top-down causal prediction: after step_2 (first 3 clauses), did Level 2
        # correctly anticipate the unseen 4th event (step_3)?
        predicted_final_event = traces[2].l2_predicted_next_event
        true_final_event = st.events[3]
        outcome_ok = predicted_final_event == true_final_event
        pred_outcome_hits.append(1.0 if outcome_ok else 0.0)

        # Flat Story RAG Baseline
        q_vec = bridge.embed(
            [" ".join(ATOMIC_EVENTS[e].eval_clause for e in st.events)]
        )[0]
        f_scores = {
            sid: float(np.dot(q_vec, v)) for sid, v in flat_train_vecs.items()
        }
        ranked_f = sorted(f_scores.items(), key=lambda kv: kv[1], reverse=True)
        flat_pred = ranked_f[0][0]
        flat_ok = flat_pred == st.story_id
        flat_hits.append(1.0 if flat_ok else 0.0)
        flat_margins.append(ranked_f[0][1] - ranked_f[1][1])

        per_story.append(
            {
                "story_id": st.story_id,
                "domain": st.domain,
                "l1_clause_hits": f"{sum(story_l1_ok)}/4",
                "l2_pred": l2_snap.top_concept,
                "l2_ok": l2_ok,
                "l2_margin": round(l2_snap.margin, 3),
                "predicted_step3": predicted_final_event,
                "true_step3": true_final_event,
                "outcome_pred_ok": outcome_ok,
                "flat_rag_pred": flat_pred,
                "flat_rag_ok": flat_ok,
            }
        )

    return HierarchyEvalReport(
        l1_atomic_accuracy=float(np.mean(l1_hits)),
        l2_story_accuracy=float(np.mean(l2_hits)),
        l2_mean_margin=round(float(np.mean(l2_margins)), 3),
        top_down_outcome_prediction_accuracy=float(np.mean(pred_outcome_hits)),
        flat_story_rag_accuracy=float(np.mean(flat_hits)),
        flat_story_rag_margin=round(float(np.mean(flat_margins)), 4),
        checkpoint_verified=ckpt_ok,
        per_story=per_story,
    )

"""Deterministic Swarm-Fused "Understanding" Brain for the Playground (0 LLM chat calls).

Splits the multi-domain Understanding Proof curriculum across several forked
``ConnectedMontyBrain`` instances, as if parallel swarm members had each studied a
few domains. One extra fork re-observes two domains under its own entity names
("storage_tank_temperature" for "tank_temperature"). The forks are merged with
cross-fork semantic entity fusion, then slept on (NREM + REM) so the result carries
Level-2 causal schemas.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from typing import Any

from monty_lang.eval.understanding_proof import _seed_understanding_kg
from monty_lang.learning.knowledge_graph_lm import ConnectedMontyBrain
from monty_lang.llm_bridge.client import LLMBridge


@dataclass(frozen=True)
class SwarmForkSpec:
    """One swarm member: the curriculum episodes it studies and the names it uses for them."""

    fork_id: str
    episodes: tuple[str, ...]
    aliases: dict[str, str] = field(default_factory=dict)


UNDERSTANDING_SWARM_FORKS: tuple[SwarmForkSpec, ...] = (
    SwarmForkSpec("glacier_and_kiln", ("ep_drill", "ep_kiln")),
    SwarmForkSpec("fluid_and_optics", ("ep_zorblax", "ep_optics")),
    SwarmForkSpec("thermal_and_caching", ("ep_tank", "ep_cpu_cache", "ep_web_cache")),
    SwarmForkSpec("neuromuscular", ("ep_hand_ctrl", "ep_foot_ctrl")),
    SwarmForkSpec(
        "independent_field_notes",
        ("ep_drill", "ep_tank"),
        aliases={
            "vortel_ring": "vortel_heating_ring",
            "auger_speed": "auger_rotation_speed",
            "solar_heater": "solar_roof_heater",
            "tank_temperature": "storage_tank_temperature",
        },
    ),
)


@dataclass
class SwarmFusionSummary:
    """JSON-friendly record of how the swarm-fused brain was built."""

    forks: list[dict[str, Any]]
    fused_entities: list[dict[str, Any]]
    consensus_edges: int
    conflicts: int
    nodes: int
    edges: int
    nrem_roles_centered: int
    nrem_sibling_planes: int
    schemas_mined: list[dict[str, Any]]
    llm_chat_calls: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _new_brain(bridge: LLMBridge) -> ConnectedMontyBrain:
    return ConnectedMontyBrain(
        bridge, num_lms=2, subspace_dim=min(96, bridge.config.embedding_dim), seed=42
    )


def _build_fork(curriculum: ConnectedMontyBrain, spec: SwarmForkSpec) -> ConnectedMontyBrain:
    """Teach one fork its share of ``curriculum``, renaming entities to the fork's aliases."""
    fork = _new_brain(curriculum.bridge)
    for edge in curriculum.edges.values():
        studied = [ep for ep in edge.episodes if ep in spec.episodes]
        if not studied:
            continue
        if spec.aliases:
            # An independent re-observation is its own episode, not a copy of the original.
            studied = [f"{ep}_{spec.fork_id}" for ep in studied]
        source = spec.aliases.get(edge.source, edge.source)
        target = spec.aliases.get(edge.target, edge.target)
        for original, name in ((edge.source, source), (edge.target, target)):
            if name not in fork.concept_descs:
                fork.concept_descs[name] = curriculum.concept_descs[original]
                fork.concept_types[name] = curriculum.concept_types[original]
        fork.edges[(source, target)] = replace(
            edge,
            source=source,
            target=target,
            doc_id=studied[0],
            support_count=len(studied),
            episodes=studied,
            source_models=[spec.fork_id],
        )
    fork.imprint_missing_concepts()
    return fork


def build_swarm_fused_understanding_brain(
    bridge: LLMBridge,
) -> tuple[ConnectedMontyBrain, SwarmFusionSummary]:
    """Build, fuse, and consolidate the swarm forks; fully offline with a ``mock`` bridge."""
    chat_calls_before = bridge.stats.chat_calls
    curriculum = _new_brain(bridge)
    _seed_understanding_kg(curriculum)

    fused = _new_brain(bridge)
    forks: list[dict[str, Any]] = []
    fused_entities: list[dict[str, Any]] = []
    consensus_edges = 0
    conflicts = 0
    for spec in UNDERSTANDING_SWARM_FORKS:
        fork = _build_fork(curriculum, spec)
        stats = fused.merge_from(fork, semantic_fusion=True)
        fused_entities.extend({"fork_id": spec.fork_id, **f} for f in stats["fused_entities"])
        consensus_edges += len(stats["cross_model_consensus"])
        conflicts += len(stats["cross_model_conflicts"])
        forks.append(
            {
                "fork_id": spec.fork_id,
                "episodes": list(spec.episodes),
                "nodes": len(fork.concept_descs),
                "edges": len(fork.edges),
                "aliases": dict(spec.aliases),
            }
        )

    roles_centered, sibling_planes = fused.run_nrem_sleep()
    schemas = fused.run_rem_schema_mining()
    return fused, SwarmFusionSummary(
        forks=forks,
        fused_entities=fused_entities,
        consensus_edges=consensus_edges,
        conflicts=conflicts,
        nodes=len(fused.concept_descs),
        edges=len(fused.edges),
        nrem_roles_centered=roles_centered,
        nrem_sibling_planes=sibling_planes,
        schemas_mined=schemas,
        llm_chat_calls=bridge.stats.chat_calls - chat_calls_before,
    )

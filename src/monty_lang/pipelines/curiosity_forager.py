"""Continuous / Scheduled Autonomous Curiosity Forager & Multi-Instance Swarm for Monty.

Continuously scans Monty's own Long-Term Memory to find genuine structural gaps
(with 0 LLM chat calls used to pick what to learn next!):
  1. **Dangling Causal Nodes:** Nodes that appear as targets of verified edges
     (in-degree >= 1) but have zero outgoing edges and no ``context`` yet —
     grounded with their parent causal edge + LTM description so tutors never
     sense-hop to unrelated homonyms.
  2. **Analogy Siblings (Level-2 Schema Fuel):** Queries Monty's own 10k Sparse
     SDR inverted index around recently explored root concepts to find parallel
     sibling mechanisms (e.g. ``generator`` -> ``dynamo`` / ``turbine`` /
     ``electric motor``) so Level-2 REM Schema Induction can mine domain-agnostic
     structural schemas automatically across ``>= 2`` episodes.
  3. **Interest Horizon (10k SDR LTM Neighbors):** Shallow concepts in LTM near
     the user's focus theme (0 causal edges yet), grounded with their stored
     LTM sense definition.
  4. **Shallow LTM Concepts:** Under-connected fallback concepts in LTM.

Supports both single-brain budgeted background foraging (``ContinuousCuriosityForager``)
and **Multi-Instance Parallel Swarm Foraging** (``run_parallel_swarm_forager``),
which forks a 10k Sparse SDR brain into ``N`` parallel autonomous instances,
runs bounded multi-cycle foraging across rotating LLMs simultaneously, and
losslessly merges all instances back into one unified Hive-Mind brain + REM schemas.
"""

from __future__ import annotations

import copy
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from monty_lang.learning.cognitive_roles import lead_fact_from_card
from monty_lang.learning.knowledge_graph_lm import ConnectedMontyBrain
from monty_lang.learning.relational_lm import RelationalMontyAgent
from monty_lang.learning.sparse_sdr_lm import SparseSDRMontyAgent
from monty_lang.llm_bridge.client import LLMBridge
from monty_lang.llm_bridge.config import LLMBridgeConfig
from monty_lang.pipelines.curiosity_explorer import CuriosityExplorer

GapSource = Literal[
    "dangling_causal_node",
    "analogy_sibling",
    "interest_horizon",
    "shallow_ltm_concept",
]
ForageMode = Literal["balanced", "frontier", "analogy"]


@dataclass
class GapPick:
    """Internal 0-LLM curiosity gap selection with sense-grounding context."""

    gap_source: GapSource
    topic: str
    reason: str
    context_hint: str = ""


@dataclass
class ForagerConfig:
    """Hard safety & budget configuration for Continuous Auto-Curiosity."""

    max_cycles: int = 3
    max_total_llm_calls: int = 24
    max_turns_per_cycle: int = 6
    min_turns_per_cycle: int = 4
    cooldown_seconds: float = 3.0
    dynamic_stop: bool = True
    forage_mode: ForageMode = "balanced"
    focus_topic: str = ""  # Optional anchor topic keeping foraging on-theme
    tutor_models: list[str] = field(default_factory=lambda: ["gemini-helium"])
    autosave_kg_path: str | None = None


@dataclass
class ForagerCycleLog:
    cycle: int
    gap_source: GapSource
    chosen_topic: str
    reason: str
    context_hint: str
    tutor_model: str
    turns_executed: int
    stop_reason: str
    new_concepts_count: int
    verified_edges_added: int
    self_contradictions_caught: int
    schema_transfer_used: bool
    schemas_total_after: int
    elapsed_seconds: float


@dataclass
class ForagerStatus:
    running: bool
    stop_requested: bool
    cycles_completed: int
    max_cycles: int
    llm_calls_used: int
    max_total_llm_calls: int
    current_topic: str
    last_message: str
    cycles: list[ForagerCycleLog] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _build_card_context_hint(
    cid: str,
    concept_cards: dict[str, dict[str, Any]],
    focus_topic: str,
    extra: str = "",
) -> str:
    """Build a crisp, 0-LLM sense-grounding string from LTM so the tutor never sense-hops."""
    parts: list[str] = []
    if focus_topic.strip():
        parts.append(f"domain theme: {focus_topic.strip()}")
    if extra.strip():
        parts.append(extra.strip())
    card = concept_cards.get(cid) or {}
    facts = card.get("facts") or {}
    if facts:
        lead = lead_fact_from_card(facts).strip()
        if lead and lead != "(stored in LTM)":
            parts.append(f"LTM sense: {lead[:160]}")
    return "; ".join(parts)


def _pick_dangling_causal_node(
    *,
    bridge: LLMBridge,
    kg_brain: ConnectedMontyBrain,
    concept_cards: dict[str, dict[str, Any]],
    visited_topics: set[str],
    focus_topic: str,
    focus_vec: np.ndarray | None,
    in_deg: dict[str, int],
    out_deg: dict[str, int],
) -> GapPick | None:
    """Find the strongest dangling causal endpoint (in_deg >= 1, out_deg == 0) with parent grounding."""
    incoming_edges: dict[str, list[tuple[str, str, int]]] = defaultdict(list)
    for (src, tgt), edge in kg_brain.edges.items():
        incoming_edges[tgt].append((src, edge.relation, edge.polarity))

    dangling: list[tuple[float, str, str, str]] = []
    for node, ind in in_deg.items():
        if out_deg.get(node, 0) != 0:
            continue
        pretty = node.replace("_", " ").strip()
        if node in visited_topics or pretty.lower() in visited_topics or len(pretty) < 4:
            continue
        card = concept_cards.get(node, {})
        if "context" in (card.get("facts") or {}):
            continue

        parents = incoming_edges.get(node, [])
        parent_desc = ", ".join(
            f"'{s.replace('_', ' ')}' {r.replace('_', ' ')} '{pretty}'"
            for s, r, _ in parents[:2]
        )
        node_desc = kg_brain.concept_descs.get(node, "").strip()
        score = float(ind) + (0.5 if len(node.split("_")) >= 2 else 0.0)

        if focus_vec is not None and bridge.config.backend != "mock":
            probe_txt = f"{pretty} ({parent_desc}): {node_desc[:120]}"
            nv = bridge.embed([probe_txt])[0]
            nn = float(np.linalg.norm(nv))
            sim = float(np.dot(focus_vec, nv / nn)) if nn > 1e-8 else 0.0
            # Strict theme gate prevents chasing off-sense nodes (e.g. Python/crypto drift)
            if sim < 0.54:
                continue
            score += 2.0 * sim

        extra_bits: list[str] = []
        if parent_desc:
            extra_bits.append(f"causal parent link: {parent_desc}")
        if node_desc:
            extra_bits.append(f"known description: {node_desc[:140]}")
        ctx_hint = _build_card_context_hint(
            node, concept_cards, focus_topic, extra="; ".join(extra_bits)
        )
        reason = (
            f"Dangling causal endpoint (in_deg={ind}, out_deg=0, missing context) — "
            f"grounded via {parent_desc or 'LTM'}!"
        )
        dangling.append((score, pretty, reason, ctx_hint))

    if not dangling:
        return None
    dangling.sort(key=lambda x: x[0], reverse=True)
    _, chosen, why, ctx_hint = dangling[0]
    return GapPick(
        gap_source="dangling_causal_node",
        topic=chosen,
        reason=why,
        context_hint=ctx_hint,
    )


def _pick_analogy_sibling(
    *,
    bridge: LLMBridge,
    kg_brain: ConnectedMontyBrain,
    concept_cards: dict[str, dict[str, Any]],
    visited_topics: set[str],
    explored_roots: list[str],
    focus_topic: str,
    main_agent: RelationalMontyAgent | SparseSDRMontyAgent | None,
    in_deg: dict[str, int],
    out_deg: dict[str, int],
) -> GapPick | None:
    """Query Monty's 10k SDR LTM for a parallel sibling mechanism to fuel Level-2 REM schemas."""
    if not explored_roots:
        return None
    root_topic = explored_roots[-1]
    root_slug = root_topic.replace(" ", "_").lower()
    root_desc = (
        kg_brain.concept_descs.get(root_slug)
        or lead_fact_from_card((concept_cards.get(root_slug) or {}).get("facts"))
        or root_topic
    )
    query_txt = f"{root_topic}: {root_desc[:140]}"
    if focus_topic.strip():
        query_txt = f"{focus_topic.strip()} — parallel mechanism to {query_txt}"

    # Exclude direct causal neighbors of root_slug so we pick a PARALLEL sibling, not a child!
    direct_neighbors = {root_slug}
    for src, tgt in kg_brain.edges:
        if src == root_slug:
            direct_neighbors.add(tgt)
        elif tgt == root_slug:
            direct_neighbors.add(src)

    # Fast path: query Monty's 10k Sparse SDR inverted index across ALL concepts!
    if main_agent is not None and bridge.config.backend != "mock":
        try:
            main_agent.start_episode(mode="eval")
            snap = main_agent.step_text("identity", query_txt)
            main_agent.end_episode()
            ranked = sorted(
                (snap.all_evidences or {}).items(),
                key=lambda kv: kv[1],
                reverse=True,
            )
            for cid, ev in ranked[:80]:
                pretty = cid.replace("_", " ").strip()
                if (
                    cid in visited_topics
                    or pretty.lower() in visited_topics
                    or cid in direct_neighbors
                    or cid in out_deg
                    or cid in in_deg
                    or len(pretty) < 4
                ):
                    continue
                card = concept_cards.get(cid, {})
                if card.get("is_novel"):
                    continue
                if "context" in (card.get("facts") or {}):
                    continue
                ctx_hint = _build_card_context_hint(
                    cid,
                    concept_cards,
                    focus_topic,
                    extra=f"parallel sibling mechanism to '{root_topic}'",
                )
                return GapPick(
                    gap_source="analogy_sibling",
                    topic=pretty,
                    reason=(
                        f"Parallel 10k SDR sibling near '{root_topic}' "
                        f"(evidence={ev:.2f}) to fuel Level-2 REM schema induction"
                    ),
                    context_hint=ctx_hint,
                )
        except (ValueError, RuntimeError, KeyError, IndexError):
            pass

    # Fallback (also covers offline mock mode cleanly): pick an unvisited shallow sibling card!
    for cid, card in concept_cards.items():
        pretty = cid.replace("_", " ").strip()
        if (
            cid in visited_topics
            or pretty.lower() in visited_topics
            or cid in direct_neighbors
            or cid in out_deg
            or cid in in_deg
            or card.get("is_novel")
            or len(pretty) < 4
        ):
            continue
        if "context" in (card.get("facts") or {}):
            continue
        ctx_hint = _build_card_context_hint(
            cid,
            concept_cards,
            focus_topic,
            extra=f"parallel sibling mechanism to '{root_topic}'",
        )
        return GapPick(
            gap_source="analogy_sibling",
            topic=pretty,
            reason=f"Parallel LTM sibling near '{root_topic}' to fuel Level-2 REM schema induction",
            context_hint=ctx_hint,
        )
    return None


def pick_next_internal_gap(
    *,
    bridge: LLMBridge,
    kg_brain: ConnectedMontyBrain,
    concept_cards: dict[str, dict[str, Any]],
    visited_topics: set[str],
    focus_topic: str = "",
    main_agent: RelationalMontyAgent | SparseSDRMontyAgent | None = None,
    forage_mode: ForageMode = "balanced",
    cycle_index: int = 1,
    explored_roots: list[str] | None = None,
) -> GapPick | None:
    """0-LLM Internal Curiosity Gap Selector: inspect Monty's own LTM to pick what to learn next."""
    in_deg: dict[str, int] = defaultdict(int)
    out_deg: dict[str, int] = defaultdict(int)
    for src, tgt in kg_brain.edges:
        out_deg[src] += 1
        in_deg[tgt] += 1

    focus_vec: np.ndarray | None = None
    if focus_topic.strip():
        v = bridge.embed([focus_topic.strip()])[0]
        n = float(np.linalg.norm(v))
        focus_vec = (v / n) if n > 1e-8 else v

    roots = list(explored_roots or [])
    prefer_analogy = (
        bool(roots)
        and (
            forage_mode == "analogy"
            or (forage_mode == "balanced" and cycle_index % 2 == 0)
        )
    )

    # --- PRIORITY A (Analogy cycle): Seek parallel sibling to fuel Level-2 REM schemas ---
    if prefer_analogy:
        sib = _pick_analogy_sibling(
            bridge=bridge,
            kg_brain=kg_brain,
            concept_cards=concept_cards,
            visited_topics=visited_topics,
            explored_roots=roots,
            focus_topic=focus_topic,
            main_agent=main_agent,
            in_deg=in_deg,
            out_deg=out_deg,
        )
        if sib is not None:
            return sib

    # --- PRIORITY B: Dangling Causal Frontier Nodes (in_deg >= 1, out_deg == 0) ---
    dangling_pick = _pick_dangling_causal_node(
        bridge=bridge,
        kg_brain=kg_brain,
        concept_cards=concept_cards,
        visited_topics=visited_topics,
        focus_topic=focus_topic,
        focus_vec=focus_vec,
        in_deg=in_deg,
        out_deg=out_deg,
    )
    if dangling_pick is not None:
        return dangling_pick

    # --- PRIORITY C: Interest Horizon (Monty's 10k SDR LTM neighbors near focus_topic) ---
    anchor = focus_topic.strip()
    if not anchor and kg_brain.concept_descs:
        recent_nodes = list(kg_brain.concept_descs.keys())[-4:]
        anchor = ", ".join(n.replace("_", " ") for n in recent_nodes)

    if anchor and main_agent is not None and bridge.config.backend != "mock":
        try:
            main_agent.start_episode(mode="eval")
            snap = main_agent.step_text("identity", anchor)
            main_agent.end_episode()
            ranked = sorted(
                (snap.all_evidences or {}).items(),
                key=lambda kv: kv[1],
                reverse=True,
            )
            for cid, ev in ranked[:60]:
                pretty = cid.replace("_", " ").strip()
                if (
                    cid in visited_topics
                    or pretty.lower() in visited_topics
                    or cid in out_deg
                    or cid in in_deg
                    or len(pretty) < 4
                ):
                    continue
                card = concept_cards.get(cid, {})
                if card.get("is_novel"):
                    continue
                if "context" in (card.get("facts") or {}):
                    continue
                ctx_hint = _build_card_context_hint(cid, concept_cards, focus_topic)
                return GapPick(
                    gap_source="interest_horizon",
                    topic=pretty,
                    reason=(
                        f"Monty 10k SDR LTM neighbor near '{anchor[:45]}' "
                        f"(evidence={ev:.2f}, 0 causal edges yet)"
                    ),
                    context_hint=ctx_hint,
                )
        except (ValueError, RuntimeError, KeyError, IndexError):
            pass  # Fall back to card scan if SDR index is empty or unavailable

    shallow_candidates: list[str] = []
    for cid, card in concept_cards.items():
        if cid in visited_topics or cid in out_deg or cid in in_deg:
            continue
        if card.get("is_novel"):
            continue
        facts = card.get("facts") or {}
        if "context" in facts:
            continue
        if len(cid) >= 5 and "_" in cid:
            shallow_candidates.append(cid)
        if len(shallow_candidates) >= 80:
            break

    if not shallow_candidates:
        for cid, card in concept_cards.items():
            if (
                cid not in visited_topics
                and cid not in out_deg
                and not card.get("is_novel")
                and len(cid) >= 5
            ):
                shallow_candidates.append(cid)
            if len(shallow_candidates) >= 60:
                break

    if shallow_candidates:
        if anchor and bridge.config.backend != "mock":
            a_vec = bridge.embed([anchor])[0]
            a_norm = float(np.linalg.norm(a_vec))
            if a_norm > 1e-8:
                a_vec = a_vec / a_norm
                c_texts = [
                    f"{c.replace('_', ' ')}: {lead_fact_from_card(concept_cards[c].get('facts'))}"[:140]
                    for c in shallow_candidates[:40]
                ]
                c_vecs = bridge.embed(c_texts)
                norms = np.linalg.norm(c_vecs, axis=1, keepdims=True)
                norms = np.where(norms > 1e-8, norms, 1.0)
                sims = (c_vecs / norms) @ a_vec
                best_idx = int(np.argmax(sims))
                best_cid = shallow_candidates[best_idx]
                return GapPick(
                    gap_source="interest_horizon",
                    topic=best_cid.replace("_", " "),
                    reason=(
                        f"Shallow 10k LTM neighbor near '{anchor[:45]}' "
                        f"(sim={float(sims[best_idx]):.2f}, 0 causal edges yet)"
                    ),
                    context_hint=_build_card_context_hint(best_cid, concept_cards, focus_topic),
                )
        best_cid = shallow_candidates[0]
        return GapPick(
            gap_source="shallow_ltm_concept",
            topic=best_cid.replace("_", " "),
            reason=f"Shallow LTM concept '{best_cid}' has 0 causal edges and no context coordinate yet",
            context_hint=_build_card_context_hint(best_cid, concept_cards, focus_topic),
        )

    return None


class ContinuousCuriosityForager:
    """Runs bounded autonomous background curiosity cycles with strict call & cycle caps."""

    def __init__(
        self,
        *,
        bridge: LLMBridge,
        kg_brain: ConnectedMontyBrain,
        main_agent: RelationalMontyAgent | SparseSDRMontyAgent | None,
        concept_cards: dict[str, dict[str, Any]],
        lock: threading.Lock | None = None,
    ) -> None:
        self.bridge = bridge
        self.kg_brain = kg_brain
        self.main_agent = main_agent
        self.concept_cards = concept_cards
        self._lock = lock

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._visited: set[str] = set()
        self._explored_roots: list[str] = []
        self.status = ForagerStatus(
            running=False,
            stop_requested=False,
            cycles_completed=0,
            max_cycles=0,
            llm_calls_used=0,
            max_total_llm_calls=0,
            current_topic="",
            last_message="Idle",
            cycles=[],
        )

    def _build_tutor_for_model(self, model_name: str) -> LLMBridge:
        if self.bridge.config.backend == "mock" or model_name == self.bridge.config.chat_model:
            return self.bridge
        return LLMBridge(
            LLMBridgeConfig(
                backend=self.bridge.config.backend,
                project=self.bridge.config.project,
                location=self.bridge.config.location,
                chat_model=model_name,
                embedding_model=self.bridge.config.embedding_model,
                embedding_dim=self.bridge.config.embedding_dim,
                base_url=self.bridge.config.base_url,
                seed=self.bridge.config.seed,
            )
        )

    def run_sync(self, config: ForagerConfig) -> ForagerStatus:
        """Execute bounded continuous foraging cycles synchronously (ideal for CLI & tests)."""
        self._stop_event.clear()
        models = [m.strip() for m in (config.tutor_models or []) if m.strip()] or [
            self.bridge.config.chat_model
        ]
        self.status = ForagerStatus(
            running=True,
            stop_requested=False,
            cycles_completed=0,
            max_cycles=max(1, int(config.max_cycles)),
            llm_calls_used=0,
            max_total_llm_calls=max(1, int(config.max_total_llm_calls)),
            current_topic="",
            last_message="Scanning LTM for structural knowledge gaps...",
            cycles=[],
        )

        try:
            for c_idx in range(1, self.status.max_cycles + 1):
                if self._stop_event.is_set():
                    self.status.last_message = "Stopped by user."
                    break
                remaining_calls = self.status.max_total_llm_calls - self.status.llm_calls_used
                if remaining_calls <= 0:
                    self.status.last_message = "Hard LLM call budget reached."
                    break

                # Step 1: 0-LLM internal gap selection with sense grounding!
                if self._lock is not None:
                    with self._lock:
                        pick = pick_next_internal_gap(
                            bridge=self.bridge,
                            kg_brain=self.kg_brain,
                            concept_cards=self.concept_cards,
                            visited_topics=self._visited,
                            focus_topic=config.focus_topic,
                            main_agent=self.main_agent,
                            forage_mode=config.forage_mode,
                            cycle_index=c_idx,
                            explored_roots=self._explored_roots,
                        )
                else:
                    pick = pick_next_internal_gap(
                        bridge=self.bridge,
                        kg_brain=self.kg_brain,
                        concept_cards=self.concept_cards,
                        visited_topics=self._visited,
                        focus_topic=config.focus_topic,
                        main_agent=self.main_agent,
                        forage_mode=config.forage_mode,
                        cycle_index=c_idx,
                        explored_roots=self._explored_roots,
                    )

                if pick is None:
                    self.status.last_message = "No more unvisited structural gaps in LTM."
                    break

                gap_src = pick.gap_source
                topic = pick.topic
                reason = pick.reason
                ctx_hint = pick.context_hint
                self._visited.add(topic.replace(" ", "_").lower())
                self._visited.add(topic.lower())
                if gap_src in ("interest_horizon", "analogy_sibling", "shallow_ltm_concept"):
                    self._explored_roots.append(topic)

                tutor_model = models[(c_idx - 1) % len(models)]
                tutor_bridge = self._build_tutor_for_model(tutor_model)
                turn_cap = min(int(config.max_turns_per_cycle), remaining_calls)

                self.status.current_topic = topic
                self.status.last_message = (
                    f"Cycle {c_idx}/{self.status.max_cycles}: Exploring '{topic}' "
                    f"via {tutor_model} ({gap_src})..."
                )

                t0 = time.perf_counter()
                explorer = CuriosityExplorer(
                    self.bridge,
                    tutor_bridge=tutor_bridge,
                    kg_brain=self.kg_brain,
                    main_agent=self.main_agent,
                    concept_cards=self.concept_cards,
                    seed=42,
                )
                rep = explorer.explore(
                    topic,
                    max_turns=turn_cap,
                    dynamic_stop=config.dynamic_stop,
                    min_turns=min(int(config.min_turns_per_cycle), turn_cap),
                    context_hint=ctx_hint,
                )
                dt = round(time.perf_counter() - t0, 2)

                if config.autosave_kg_path:
                    self.kg_brain.save(Path(config.autosave_kg_path))

                self.status.llm_calls_used += rep.turns_executed
                self.status.cycles_completed = c_idx
                self.status.cycles.append(
                    ForagerCycleLog(
                        cycle=c_idx,
                        gap_source=gap_src,
                        chosen_topic=topic,
                        reason=reason,
                        context_hint=ctx_hint,
                        tutor_model=rep.tutor_model or tutor_model,
                        turns_executed=rep.turns_executed,
                        stop_reason=rep.stop_reason,
                        new_concepts_count=len(rep.new_concepts_learned),
                        verified_edges_added=rep.verified_edges_added,
                        self_contradictions_caught=rep.self_contradictions_caught,
                        schema_transfer_used=rep.schema_transfer_used,
                        schemas_total_after=len(rep.schemas_mined_after),
                        elapsed_seconds=dt,
                    )
                )
                self.status.last_message = (
                    f"Completed cycle {c_idx}: '{topic}' ({rep.turns_executed} turns, "
                    f"{rep.stop_reason}, +{rep.verified_edges_added} verified edges)"
                )

                # Interruptible cooldown between cycles
                if (
                    c_idx < self.status.max_cycles
                    and config.cooldown_seconds > 0
                    and self.status.llm_calls_used < self.status.max_total_llm_calls
                    and self._stop_event.wait(timeout=float(config.cooldown_seconds))
                ):
                    self.status.last_message = "Stopped by user during cooldown."
                    break
        finally:
            self.status.running = False
            self.status.current_topic = ""
        return self.status

    def start_background(self, config: ForagerConfig) -> ForagerStatus:
        """Launch bounded continuous curiosity foraging in a background daemon thread."""
        if self._thread is not None and self._thread.is_alive():
            return self.status
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self.run_sync,
            args=(config,),
            name="monty-curiosity-forager",
            daemon=True,
        )
        self._thread.start()
        time.sleep(0.05)
        return self.status

    def stop(self) -> ForagerStatus:
        """Signal the background forager to halt cleanly after its active step."""
        self._stop_event.set()
        self.status.stop_requested = True
        self.status.last_message = "Stop requested — halting cleanly after current step..."
        return self.status


# ---------------------------------------------------------------------------
# Multi-Instance Parallel Autonomous Swarm Forager + Lossless Sparse SDR Merge
# ---------------------------------------------------------------------------


@dataclass
class SwarmForagerSpec:
    """Configuration for one autonomous foraging instance in a parallel Hive-Mind Swarm."""

    instance_id: str
    focus_topic: str
    tutor_models: list[str] = field(default_factory=lambda: ["gemini-helium"])
    max_cycles: int = 2
    max_total_llm_calls: int = 12
    max_turns_per_cycle: int = 5
    min_turns_per_cycle: int = 4
    forage_mode: ForageMode = "balanced"
    dynamic_stop: bool = True


@dataclass
class SwarmInstanceResult:
    instance_id: str
    focus_topic: str
    forage_mode: str
    cycles_completed: int
    llm_calls_used: int
    topics_explored: list[str]
    gap_sources: list[str]
    edges_learned: int
    self_contradictions_caught: int
    elapsed_seconds: float
    cycles: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class SwarmForagerReport:
    num_instances: int
    total_cycles: int
    total_llm_calls: int
    wall_seconds: float
    concepts_before: int
    concepts_after: int
    edges_before: int
    edges_after: int
    baseline_retention_before: float
    baseline_retention_after: float
    cross_model_consensus: list[dict[str, Any]]
    cross_model_conflicts: list[dict[str, Any]]
    schemas_mined: list[dict[str, Any]]
    instances: list[SwarmInstanceResult]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _eval_baseline_retention(
    agent: SparseSDRMontyAgent,
    concept_cards: dict[str, dict[str, Any]],
    sample_cids: list[str],
) -> float:
    if not sample_cids:
        return 1.0
    hits = 0
    for cid in sample_cids:
        facts = (concept_cards.get(cid) or {}).get("facts") or {}
        text = lead_fact_from_card(facts)
        if not text or text == "(stored in LTM)":
            continue
        agent.start_episode(mode="eval")
        snap = agent.step_text("identity", f"{cid.replace('_', ' ')}: {text}")
        agent.end_episode()
        if snap.top_concept == cid:
            hits += 1
    return round(hits / max(len(sample_cids), 1), 4)


def run_parallel_swarm_forager(
    *,
    embed_bridge: LLMBridge,
    base_agent: SparseSDRMontyAgent,
    base_kg: ConnectedMontyBrain,
    concept_cards: dict[str, dict[str, Any]],
    specs: list[SwarmForagerSpec],
    max_workers: int = 6,
    baseline_sample_size: int = 20,
    run_post_merge_nrem: bool = True,
    save_merged_kg_path: str | Path | None = None,
) -> SwarmForagerReport:
    """Fork a Sparse SDR brain into N autonomous foraging instances, run in parallel, and merge."""
    if not specs:
        raise ValueError("Provide at least one SwarmForagerSpec.")

    t_start = time.perf_counter()
    concepts_before = len(base_agent.known_concepts)
    edges_before = len(base_kg.edges)

    # Sample baseline concepts evenly across LTM before foraging to verify 0 forgetting!
    known_list = [
        cid for cid in base_agent.known_concepts if (concept_cards.get(cid) or {}).get("facts")
    ]
    step = max(1, len(known_list) // max(baseline_sample_size, 1))
    sample_cids = known_list[::step][:baseline_sample_size]
    ret_before = _eval_baseline_retention(embed_bridge_agent := base_agent, concept_cards, sample_cids)
    _ = embed_bridge_agent

    # Pre-clone N independent forks cleanly on the main thread
    fork_bundles: list[
        tuple[SwarmForagerSpec, SparseSDRMontyAgent, ConnectedMontyBrain, dict[str, dict[str, Any]]]
    ] = []
    for sp in specs:
        f_agent = base_agent.clone_fork(bridge=embed_bridge)
        f_kg = ConnectedMontyBrain(
            embed_bridge,
            num_lms=base_kg.num_lms,
            subspace_dim=base_kg.subspace_dim,
            seed=base_kg.seed,
        )
        f_kg.concept_descs = dict(base_kg.concept_descs)
        f_kg.concept_types = dict(base_kg.concept_types)
        f_kg.edges = {k: copy.deepcopy(v) for k, v in base_kg.edges.items()}
        f_kg.schemas = {k: copy.deepcopy(v) for k, v in base_kg.schemas.items()}
        f_cards = {k: {"family": v.get("family", ""), "is_novel": v.get("is_novel", False), "facts": dict(v.get("facts") or {})} for k, v in concept_cards.items()}
        fork_bundles.append((sp, f_agent, f_kg, f_cards))

    def _run_one(
        bundle: tuple[
            SwarmForagerSpec,
            SparseSDRMontyAgent,
            ConnectedMontyBrain,
            dict[str, dict[str, Any]],
        ],
    ) -> tuple[
        SwarmInstanceResult,
        SparseSDRMontyAgent,
        ConnectedMontyBrain,
        dict[str, dict[str, Any]],
    ]:
        sp, f_agent, f_kg, f_cards = bundle
        t0 = time.perf_counter()
        forager = ContinuousCuriosityForager(
            bridge=embed_bridge,
            kg_brain=f_kg,
            main_agent=f_agent,
            concept_cards=f_cards,
        )
        st = forager.run_sync(
            ForagerConfig(
                max_cycles=sp.max_cycles,
                max_total_llm_calls=sp.max_total_llm_calls,
                max_turns_per_cycle=sp.max_turns_per_cycle,
                min_turns_per_cycle=sp.min_turns_per_cycle,
                cooldown_seconds=0.0,
                dynamic_stop=sp.dynamic_stop,
                forage_mode=sp.forage_mode,
                focus_topic=sp.focus_topic,
                tutor_models=sp.tutor_models,
            )
        )
        dt = round(time.perf_counter() - t0, 2)
        res = SwarmInstanceResult(
            instance_id=sp.instance_id,
            focus_topic=sp.focus_topic,
            forage_mode=sp.forage_mode,
            cycles_completed=st.cycles_completed,
            llm_calls_used=st.llm_calls_used,
            topics_explored=[c.chosen_topic for c in st.cycles],
            gap_sources=[c.gap_source for c in st.cycles],
            edges_learned=sum(c.verified_edges_added for c in st.cycles),
            self_contradictions_caught=sum(c.self_contradictions_caught for c in st.cycles),
            elapsed_seconds=dt,
            cycles=[asdict(c) for c in st.cycles],
        )
        return res, f_agent, f_kg, f_cards

    completed: list[
        tuple[
            SwarmInstanceResult,
            SparseSDRMontyAgent,
            ConnectedMontyBrain,
            dict[str, dict[str, Any]],
        ]
    ] = []
    with ThreadPoolExecutor(max_workers=min(max_workers, len(fork_bundles))) as pool:
        futs = [pool.submit(_run_one, b) for b in fork_bundles]
        for fut in as_completed(futs):
            completed.append(fut.result())

    # Deterministic order matching input specs
    order = {sp.instance_id: i for i, sp in enumerate(specs)}
    completed.sort(key=lambda item: order.get(item[0].instance_id, 999))

    # Losslessly merge ALL N forks back into base_agent + base_kg + concept_cards!
    all_consensus: list[dict[str, Any]] = []
    all_conflicts: list[dict[str, Any]] = []
    for _res, f_agent, f_kg, f_cards in completed:
        base_agent.merge_from(f_agent, run_nrem=False)
        kg_stats = base_kg.merge_from(f_kg)
        all_consensus.extend(kg_stats.get("cross_model_consensus") or [])
        all_conflicts.extend(kg_stats.get("cross_model_conflicts") or [])
        for cid, card in f_cards.items():
            if cid not in concept_cards:
                concept_cards[cid] = card
            else:
                dst_facts = concept_cards[cid].setdefault("facts", {})
                for rk, rv in (card.get("facts") or {}).items():
                    dst_facts.setdefault(rk, rv)

    if run_post_merge_nrem:
        base_agent.run_sparse_nrem()

    # Run Level-2 Unsupervised REM Schema Induction across the merged multi-instance graph!
    mined_schemas = base_kg.run_rem_schema_mining()

    if save_merged_kg_path is not None:
        base_kg.save(Path(save_merged_kg_path))

    ret_after = _eval_baseline_retention(base_agent, concept_cards, sample_cids)
    wall = round(time.perf_counter() - t_start, 2)

    return SwarmForagerReport(
        num_instances=len(completed),
        total_cycles=sum(r.cycles_completed for r, _, _, _ in completed),
        total_llm_calls=sum(r.llm_calls_used for r, _, _, _ in completed),
        wall_seconds=wall,
        concepts_before=concepts_before,
        concepts_after=len(base_agent.known_concepts),
        edges_before=edges_before,
        edges_after=len(base_kg.edges),
        baseline_retention_before=ret_before,
        baseline_retention_after=ret_after,
        cross_model_consensus=all_consensus,
        cross_model_conflicts=all_conflicts,
        schemas_mined=mined_schemas,
        instances=[r for r, _, _, _ in completed],
    )

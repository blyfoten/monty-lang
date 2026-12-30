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

import itertools
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from monty_lang.learning.cognitive_roles import lead_fact_from_card as lead_fact
from monty_lang.learning.cortical_brain import CorticalBrain
from monty_lang.learning.lexicon import NON_CAUSAL_GRAPH_RELATIONS
from monty_lang.llm_bridge.client import LLMBridge
from monty_lang.llm_bridge.config import LLMBridgeConfig, default_chat_model
from monty_lang.pipelines.curiosity_explorer import CuriosityExplorer, ExplorationReport

GapSource = Literal[
    "self_reflection_gap",
    "dangling_causal_node",
    "analogy_sibling",
    "interest_horizon",
    "shallow_ltm_concept",
]
ForageMode = Literal["balanced", "frontier", "analogy"]

_MAX_FRONTIER_EDGES = 5_000  # the most reinforced synapses are searched for open ends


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
    tutor_models: list[str] = field(default_factory=lambda: [default_chat_model()])
    autosave_path: str | None = None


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


def _facts(brain: CorticalBrain, cid: str) -> dict[str, str]:
    record = brain.store.get(cid)
    return dict(record.facts) if record is not None else {}


def _is_open(brain: CorticalBrain, cid: str, visited: set[str]) -> bool:
    """An unvisited, isolated concept whose context is still unknown."""
    record = brain.store.get(cid)
    pretty = cid.replace("_", " ").strip()
    return (
        record is not None and not record.is_novel and "context" not in record.facts
        and len(pretty) >= 4 and cid not in visited and pretty.lower() not in visited
        and not brain.is_causal(cid)
    )


def _near(brain: CorticalBrain, text: str, limit: int) -> list[tuple[str, float]]:
    """Concepts ranked by the evidence their columns gather for ``text``."""
    if not brain.num_concepts:
        return []
    brain.start_episode(mode="eval")
    snap = brain.step_text("identity", text)
    brain.end_episode()
    return sorted((snap.all_evidences or {}).items(), key=lambda kv: -kv[1])[:limit]


def _context_hint(
    cid: str,
    brain: CorticalBrain,
    focus_topic: str,
    extra: str = "",
) -> str:
    """Build a crisp, 0-LLM sense-grounding string from LTM so the tutor never sense-hops."""
    parts: list[str] = []
    if focus_topic.strip():
        parts.append(f"domain theme: {focus_topic.strip()}")
    if extra.strip():
        parts.append(extra.strip())
    facts = _facts(brain, cid)
    if facts:
        lead = lead_fact(facts).strip()
        if lead and lead != "(stored in LTM)":
            parts.append(f"LTM sense: {lead[:160]}")
    return "; ".join(parts)


def _pick_dangling_causal_node(
    brain: CorticalBrain, visited_topics: set[str], focus_topic: str, focus_vec: np.ndarray | None
) -> GapPick | None:
    """Find the strongest effect that causes nothing itself, with its causes as grounding."""
    dangling: list[tuple[float, str, str, str]] = []
    for node in dict.fromkeys(
        e.target
        for e in brain.store.strongest_edges(_MAX_FRONTIER_EDGES)
        if e.relation not in NON_CAUSAL_GRAPH_RELATIONS
    ):
        pretty = node.replace("_", " ").strip()
        if node in visited_topics or pretty.lower() in visited_topics or len(pretty) < 4:
            continue
        if brain.edges_from(node) or "context" in _facts(brain, node):
            continue

        parents = brain.edges_to(node)
        parent_desc = ", ".join(
            f"'{e.source.replace('_', ' ')}' {e.relation.replace('_', ' ')} '{pretty}'"
            for e in parents[:2]
        )
        node_desc = brain.concept_descs.get(node, "").strip()
        score = float(len(parents)) + (0.5 if len(node.split("_")) >= 2 else 0.0)

        if focus_vec is not None and brain.bridge is not None and not brain.bridge.config.is_offline:
            nv = brain.bridge.embed([f"{pretty} ({parent_desc}): {node_desc[:120]}"])[0]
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
        reason = (
            f"Dangling causal endpoint (in_deg={len(parents)}, out_deg=0, missing context) — "
            f"grounded via {parent_desc or 'LTM'}!"
        )
        hint = _context_hint(node, brain, focus_topic, extra="; ".join(extra_bits))
        dangling.append((score, pretty, reason, hint))

    if not dangling:
        return None
    _, chosen, why, hint = max(dangling, key=lambda x: x[0])
    return GapPick(gap_source="dangling_causal_node", topic=chosen, reason=why, context_hint=hint)


def _pick_analogy_sibling(
    bridge: LLMBridge, brain: CorticalBrain, visited_topics: set[str], root_topic: str, focus_topic: str
) -> GapPick | None:
    """Find an isolated concept parallel to the last explored root, to fuel Level-2 REM schemas."""
    root_slug = root_topic.replace(" ", "_").lower()
    root_desc = brain.concept_descs.get(root_slug) or lead_fact(_facts(brain, root_slug))
    query_txt = f"{root_topic}: {root_desc[:140]}"
    if focus_topic.strip():
        query_txt = f"{focus_topic.strip()} — parallel mechanism to {query_txt}"

    ranked = [] if bridge.config.is_offline else _near(brain, query_txt, 80)
    # Fallback (also covers offline mock mode cleanly): any unvisited shallow concept.
    candidates = itertools.chain(ranked, ((cid, None) for cid in brain.known_concepts))
    for cid, evidence in candidates:
        if cid == root_slug or not _is_open(brain, cid, visited_topics):
            continue
        near = f"near '{root_topic}'" + (f" (evidence={evidence:.2f})" if evidence is not None else "")
        return GapPick(
            gap_source="analogy_sibling",
            topic=cid.replace("_", " ").strip(),
            reason=f"Parallel LTM sibling {near} to fuel Level-2 REM schema induction",
            context_hint=_context_hint(
                cid, brain, focus_topic, extra=f"parallel sibling mechanism to '{root_topic}'"
            ),
        )
    return None


def pick_next_internal_gap(
    *,
    bridge: LLMBridge,
    brain: CorticalBrain,
    visited_topics: set[str],
    focus_topic: str = "",
    forage_mode: ForageMode = "balanced",
    cycle_index: int = 1,
    explored_roots: list[str] | None = None,
) -> GapPick | None:
    """0-LLM Internal Curiosity Gap Selector: inspect Monty's own LTM to pick what to learn next."""
    focus_vec: np.ndarray | None = None
    if focus_topic.strip():
        v = bridge.embed([focus_topic.strip()])[0]
        n = float(np.linalg.norm(v))
        focus_vec = (v / n) if n > 1e-8 else v

    roots = list(explored_roots or [])
    prefer_analogy = bool(roots) and (
        forage_mode == "analogy" or (forage_mode == "balanced" and cycle_index % 2 == 0)
    )

    # --- PRIORITY 0: Unified 4-Organ Self-Reflection Gaps (Schema / PredSleep / Conflict / Nested) ---
    if forage_mode == "balanced":
        from monty_lang.learning.self_reflection import SelfReflectionEngine

        refl = SelfReflectionEngine(brain)
        gaps, _ = refl.propose_gaps(focus_topic=focus_topic, max_gaps=8)
        for g in gaps:
            pretty = g.subject.replace("_", " ").strip()
            if (
                g.subject in visited_topics
                or pretty.lower() in visited_topics
                or len(pretty) < 3
            ):
                continue
            if g.kind in ("coherence_conflict", "missing_schema_slot", "high_prediction_error", "unlinked_nested_concept"):
                return GapPick(
                    gap_source="self_reflection_gap",
                    topic=pretty,
                    reason=f"[{g.source_organ}] {g.rationale}",
                    context_hint=_context_hint(
                        g.subject,
                        brain,
                        focus_topic,
                        extra=f"target gap: {g.kind} ({g.relation or 'general'})",
                    ),
                )

    # --- PRIORITY A (Analogy cycle): Seek parallel sibling to fuel Level-2 REM schemas ---
    if prefer_analogy:
        sib = _pick_analogy_sibling(bridge, brain, visited_topics, roots[-1], focus_topic)
        if sib is not None:
            return sib

    # --- PRIORITY B: Dangling Causal Frontier Nodes (in_deg >= 1, out_deg == 0) ---
    dangling = _pick_dangling_causal_node(brain, visited_topics, focus_topic, focus_vec)
    if dangling is not None:
        return dangling

    # --- PRIORITY C: Interest Horizon (LTM neighbors near focus_topic) ---
    anchor = focus_topic.strip()
    if not anchor:
        recent = [brain.store.label_of(int(i)) for i in brain.store.live_ids()[-4:]]
        anchor = ", ".join(n.replace("_", " ") for n in recent if n)

    if anchor and not bridge.config.is_offline:
        for cid, ev in _near(brain, anchor, 60):
            if _is_open(brain, cid, visited_topics):
                return GapPick(
                    gap_source="interest_horizon",
                    topic=cid.replace("_", " ").strip(),
                    reason=(
                        f"LTM neighbor near '{anchor[:45]}' (evidence={ev:.2f}, 0 causal edges yet)"
                    ),
                    context_hint=_context_hint(cid, brain, focus_topic),
                )

    isolated = (cid for cid in brain.known_concepts if _is_open(brain, cid, visited_topics))
    shallow = next((c for c in isolated if len(c) >= 5 and "_" in c), None)
    if shallow is None:
        isolated = (cid for cid in brain.known_concepts if _is_open(brain, cid, visited_topics))
        shallow = next((c for c in isolated if len(c) >= 5), None)
    if shallow is None:
        return None
    return GapPick(
        gap_source="shallow_ltm_concept",
        topic=shallow.replace("_", " "),
        reason=f"Shallow LTM concept '{shallow}' has 0 causal edges and no context coordinate yet",
        context_hint=_context_hint(shallow, brain, focus_topic),
    )


class ContinuousCuriosityForager:
    """Runs bounded autonomous background curiosity cycles with strict call & cycle caps."""

    def __init__(
        self,
        *,
        bridge: LLMBridge,
        brain: CorticalBrain,
        tutor_bridge: LLMBridge | None = None,
        lock: threading.Lock | None = None,
    ) -> None:
        self.bridge = bridge
        self.tutor_bridge = tutor_bridge
        self.brain = brain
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
        base = self.tutor_bridge or self.bridge
        if base.config.is_offline or model_name == base.config.chat_model:
            return base
        return LLMBridge(
            LLMBridgeConfig(
                backend=base.config.backend,
                project=base.config.project,
                location=base.config.location,
                chat_model=model_name,
                embedding_model=base.config.embedding_model,
                embedding_dim=base.config.embedding_dim,
                base_url=base.config.base_url,
                seed=base.config.seed,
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
                with self._lock or nullcontext():
                    pick = pick_next_internal_gap(
                        bridge=self.bridge,
                        brain=self.brain,
                        visited_topics=self._visited,
                        focus_topic=config.focus_topic,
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
                rep = self._explore(
                    topic,
                    tutor_bridge,
                    max_turns=turn_cap,
                    dynamic_stop=config.dynamic_stop,
                    min_turns=min(int(config.min_turns_per_cycle), turn_cap),
                    context_hint=ctx_hint,
                )
                dt = round(time.perf_counter() - t0, 2)

                if config.autosave_path:
                    with self._lock or nullcontext():
                        self.brain.save(Path(config.autosave_path))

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

    def _explore(self, topic: str, tutor: LLMBridge, **kwargs: Any) -> ExplorationReport:
        """Explore in place, or on a fork while other threads keep using the shared brain."""
        if self._lock is None:
            return CuriosityExplorer(self.bridge, tutor_bridge=tutor, brain=self.brain).explore(topic, **kwargs)
        with self._lock:
            fork = self.brain.clone_fork()
        try:
            explorer = CuriosityExplorer(self.bridge, tutor_bridge=tutor, brain=fork)
            report = explorer.explore(topic, **kwargs)
            with self._lock:
                self.brain.merge_from(fork, semantic_fusion=False, concepts=explorer.touched)
        finally:
            fork.close()
        return report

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
    tutor_models: list[str] = field(default_factory=lambda: [default_chat_model()])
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


def recall_accuracy(brain: CorticalBrain, probe_ids: list[str]) -> float:
    """1-step cortical recall (0 LLM) of the stored lead facts of ``probe_ids``."""
    hits = total = 0
    for cid in probe_ids:
        facts = _facts(brain, cid)
        if not facts:
            continue
        total += 1
        brain.start_episode(mode="eval")
        snap = brain.step_text("identity", f"{cid.replace('_', ' ')}: {lead_fact(facts)}")
        brain.end_episode()
        hits += snap.top_concept == cid
    return round(hits / total, 4) if total else 1.0


def run_parallel_swarm_forager(
    *,
    embed_bridge: LLMBridge,
    brain: CorticalBrain,
    specs: list[SwarmForagerSpec],
    max_workers: int = 6,
    baseline_sample_size: int = 20,
    run_post_merge_nrem: bool = True,
    save_merged_path: str | Path | None = None,
) -> SwarmForagerReport:
    """Fork a brain into N autonomous foraging instances, run them in parallel, and merge."""
    if not specs:
        raise ValueError("Provide at least one SwarmForagerSpec.")

    t_start = time.perf_counter()
    concepts_before = brain.num_concepts
    edges_before = len(brain.edges)

    # Sample baseline concepts evenly across LTM before foraging to verify 0 forgetting!
    labels = list(brain.known_concepts)
    step = max(1, len(labels) // max(baseline_sample_size * 4, 1))
    sample_cids = [c for c in labels[::step] if _facts(brain, c)][:baseline_sample_size]
    ret_before = recall_accuracy(brain, sample_cids)

    # Fork on the main thread; mapped base files are shared copy-on-write.
    forks = [(sp, brain.clone_fork(bridge=embed_bridge)) for sp in specs]

    def _run_one(
        bundle: tuple[SwarmForagerSpec, CorticalBrain],
    ) -> tuple[SwarmInstanceResult, CorticalBrain]:
        sp, fork = bundle
        t0 = time.perf_counter()
        st = ContinuousCuriosityForager(bridge=embed_bridge, brain=fork).run_sync(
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
            elapsed_seconds=round(time.perf_counter() - t0, 2),
            cycles=[asdict(c) for c in st.cycles],
        )
        return res, fork

    with ThreadPoolExecutor(max_workers=min(max_workers, len(forks))) as pool:
        completed = list(pool.map(_run_one, forks))  # in the order of the specs

    all_consensus: list[dict[str, Any]] = []
    all_conflicts: list[dict[str, Any]] = []
    for _, fork in completed:
        stats = brain.merge_from(fork, run_nrem=False)
        all_consensus.extend(stats["cross_model_consensus"])
        all_conflicts.extend(stats["cross_model_conflicts"])
        fork.close()

    if run_post_merge_nrem:
        brain.run_sparse_nrem()

    # Run Level-2 Unsupervised REM Schema Induction across the merged multi-instance graph!
    mined_schemas = brain.run_rem_schema_mining()

    if save_merged_path is not None:
        brain.save(Path(save_merged_path))

    results = [result for result, _ in completed]
    return SwarmForagerReport(
        num_instances=len(results),
        total_cycles=sum(r.cycles_completed for r in results),
        total_llm_calls=sum(r.llm_calls_used for r in results),
        wall_seconds=round(time.perf_counter() - t_start, 2),
        concepts_before=concepts_before,
        concepts_after=brain.num_concepts,
        edges_before=edges_before,
        edges_after=len(brain.edges),
        baseline_retention_before=ret_before,
        baseline_retention_after=recall_accuracy(brain, sample_cids),
        cross_model_consensus=all_consensus,
        cross_model_conflicts=all_conflicts,
        schemas_mined=mined_schemas,
        instances=results,
    )

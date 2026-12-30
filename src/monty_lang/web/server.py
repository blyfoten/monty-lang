"""Monty Glass-Box Playground Backend & Local HTTP Server.

Provides a zero-dependency ``ThreadingHTTPServer`` + thread-safe
``PlaygroundSession`` controller so users can interact with scaled Monty brains
(500-1,000+ concepts, SymPy laws, invented truth-serum concepts, and the
zero-LLM SymPy motor solver) while inspecting every cortical column vote live.
"""

from __future__ import annotations

import base64
import json
import logging
import re
import threading
import time
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

from monty_lang.envs.multihop_world import (
    VESPERA_CONTRADICTION_RUMORS,
    VESPERA_RAW_DOCUMENTS,
)
from monty_lang.envs.sympy_solver_env import (
    ALL_MOTOR_ACTIONS,
    SymPyMotorEnvironment,
    SymPyProblem,
)
from monty_lang.learning.cognitive_roles import (
    UNIVERSAL_ROLES,
    UNIVERSAL_SOCRATIC_QUESTIONS,
    lead_fact_from_card,
)
from monty_lang.learning.continuous_grid import ContinuousManifoldMemory
from monty_lang.learning.cortical_brain import CorticalBrain, canonical_role
from monty_lang.learning.cortical_grid import CorticalGridMemory
from monty_lang.learning.cortical_reader import (
    CorticalGrammarModel,
    CorticalReadingSession,
)
from monty_lang.learning.entity_schemas import EntitySchemaIndex
from monty_lang.learning.knowledge_graph_lm import verbalize_proof_with_broca
from monty_lang.learning.nested_frames import NestedPropositionStore
from monty_lang.learning.predictive_sleep import PredictiveSleepModel
from monty_lang.learning.self_reflection import (
    AutonomousLifeLoop,
    LifeLoopConfig,
    SelfReflectionEngine,
)
from monty_lang.learning.sleep import SleepConsolidator
from monty_lang.llm_bridge.client import LLMBridge, LocalGenerationUnavailableError
from monty_lang.llm_bridge.config import LLMBridgeConfig
from monty_lang.naming import slugify as _slugify
from monty_lang.pipelines.audio_htm_monty import (
    AUDIO_BENCHMARK_CONCEPTS,
    AuditoryHTMFrontEnd,
    DualModalityAudioTextAgent,
)
from monty_lang.pipelines.curiosity_explorer import CuriosityExplorer
from monty_lang.pipelines.curiosity_forager import (
    ContinuousCuriosityForager,
    ForagerConfig,
)
from monty_lang.pipelines.hive_mind_merge import (
    ForkAssignment,
    run_sparse_hive_mind_merge,
)
from monty_lang.pipelines.motor_math_agent import (
    MotorMathAgent,
    build_training_problems,
)
from monty_lang.pipelines.swarm_understanding import (
    SwarmFusionSummary,
    build_swarm_fused_understanding_brain,
)
from monty_lang.pipelines.unified_chat import UnifiedMontyChat
from monty_lang.sensors.audio_cochlea import (
    SAMPLE_RATE,
    float_to_wav_bytes,
    synthesize_spoken_text,
    wav_bytes_to_float,
)
from monty_lang.storage import CorticalStore, IncompatibleVectorSpaceError, StorageError

logger = logging.getLogger(__name__)

_SYMPY_TRANSFORMS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
)


def parse_user_equation(equation_str: str, target_str: str = "") -> SymPyProblem:
    """Safely parse a user-typed equation or derivative into a ``SymPyProblem``."""
    raw = equation_str.strip()
    if not raw:
        raise ValueError("Equation cannot be empty.")

    # Derivative syntax: d/dx(7*x^4) or d/dz(5*z^3 - 6*z^2)
    m_deriv = re.match(r"^d/d([a-zA-Z]\w*)\s*\((.+)\)$", raw)
    if m_deriv:
        var_name, inner_str = m_deriv.group(1), m_deriv.group(2)
        sym_names = set(re.findall(r"[a-zA-Z][a-zA-Z0-9_]*", inner_str)) | {var_name}
        local_dict = {nm: sp.Symbol(nm, positive=True) for nm in sym_names}
        var_sym = local_dict[var_name]
        expr = parse_expr(inner_str, local_dict=local_dict, transformations=_SYMPY_TRANSFORMS)
        dy = sp.Symbol("dy", positive=True)
        expected = sp.simplify(sp.diff(expr, var_sym))
        return SymPyProblem(
            problem_id="user_derivative",
            domain="calculus",
            description=f"Differentiate {inner_str} with respect to {var_name}",
            lhs=dy,
            rhs=sp.Derivative(expr, var_sym),
            target=dy,
            expected_rhs=expected,
            min_steps=1,
        )

    if "=" not in raw:
        raise ValueError("Equation must contain '=' (e.g. '4*(y - 3) + 8 = 20' or 'E = m*v^2/2') or 'd/dx(...)'.")

    lhs_str, rhs_str = raw.split("=", 1)
    sym_names = set(re.findall(r"[a-zA-Z][a-zA-Z0-9_]*", raw))
    if target_str.strip():
        sym_names.add(target_str.strip())
    # Exclude math function names if accidentally matched
    sym_names -= {"sqrt", "sin", "cos", "tan", "exp", "log"}
    local_dict = {nm: sp.Symbol(nm, positive=True) for nm in sym_names}

    lhs = parse_expr(
        lhs_str.strip(),
        local_dict=local_dict,
        transformations=_SYMPY_TRANSFORMS,
        evaluate=False,
    )
    rhs = parse_expr(
        rhs_str.strip(),
        local_dict=local_dict,
        transformations=_SYMPY_TRANSFORMS,
        evaluate=False,
    )

    free_syms = sorted(lhs.free_symbols | rhs.free_symbols, key=lambda s: s.name)
    if not free_syms:
        raise ValueError("No symbolic variable found to solve for.")

    t_name = target_str.strip()
    if t_name:
        if t_name not in local_dict:
            raise ValueError(f"Target variable '{t_name}' does not appear in the equation.")
        target_sym = local_dict[t_name]
    else:
        target_sym = free_syms[0]

    sols = sp.solve(sp.Eq(lhs, rhs), target_sym)
    if not sols:
        raise ValueError(f"SymPy could not find a symbolic solution for '{target_sym}'.")
    # Prefer positive real branch when solving quadratic square roots
    expected = sp.simplify(sols[-1])
    for s in sols:
        if s.is_positive is True:
            expected = sp.simplify(s)
            break

    return SymPyProblem(
        problem_id="user_equation",
        domain="interactive",
        description=f"Solve {raw} for {target_sym}",
        lhs=lhs,
        rhs=rhs,
        target=target_sym,
        expected_rhs=expected,
        min_steps=1,
    )


def _discover_brain_files(search_root: Path) -> list[str]:
    """Saved brain directories, newest first, with ``runs/brains/`` ahead of the rest."""
    if not search_root.exists():
        return []
    found = [
        p.parent for p in search_root.rglob("manifest.json")
        # Hidden siblings are unfinished copies and scratch forks.
        if CorticalStore.is_store(p.parent) and not p.parent.name.startswith(".")
    ]
    found.sort(key=lambda p: (0 if "brains" in p.parts else 1, -p.stat().st_mtime))
    return [str(p) for p in found]


class IncompatibleBrainError(ValueError):
    """Raised when a saved brain's vectors live in a different embedding space."""


class PlaygroundSession:
    """Thread-safe Glass-Box controller around one :class:`CorticalBrain` and the motor solver."""

    def __init__(
        self,
        bridge_cfg: LLMBridgeConfig,
        *,
        teacher_cfg: LLMBridgeConfig | None = None,
        initial_brain: str | Path | None = None,
        runs_root: str | Path = Path("runs"),
        auto_load_understanding: bool = True,
        enable_sympy_chat: bool = True,
        reader_model_path: str | Path | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self.base_cfg = bridge_cfg
        self.teacher_cfg = teacher_cfg
        self.enable_sympy_chat = enable_sympy_chat
        self.runs_root = Path(runs_root)
        self.bridge = LLMBridge(bridge_cfg)
        self.teacher_bridge: LLMBridge | None = (
            LLMBridge(teacher_cfg)
            if teacher_cfg is not None and not teacher_cfg.is_local
            else None
        )
        self.raw_mode: bool = True  # Honest default: 0 LLM chat calls!
        self.llm_chat_calls: int = 0

        self.brain_path: str | None = None  # ``None`` while a scratch brain is in use
        self.brain = CorticalBrain(self.bridge, subspace_dim=192, seed=42)
        self.demo_loaded = False
        self.motor_agent: MotorMathAgent | None = None
        self.audio_agent: DualModalityAudioTextAgent | None = None
        self.audio_concepts_meta: list[dict[str, str]] = [
            dict(c) for c in AUDIO_BENCHMARK_CONCEPTS
        ]
        self.auto_load_understanding = auto_load_understanding
        self.understanding_summary: SwarmFusionSummary | None = None
        self.unified_chat: UnifiedMontyChat | None = None
        self.forager: ContinuousCuriosityForager | None = None
        self.life_loop: AutonomousLifeLoop | None = None
        self.reader_model_path: Path | None = Path(reader_model_path) if reader_model_path else None
        self.cortical_grammar: CorticalGrammarModel | None = None
        self.reading_session: CorticalReadingSession | None = None

        # Active STM clue episode state
        self.visited_roles: list[str] = []
        self.clue_history: list[dict[str, Any]] = []
        self._agent_started: bool = False

        if initial_brain is not None and Path(initial_brain).exists():
            self.load_brain(initial_brain)
        else:
            for candidate in _discover_brain_files(self.runs_root):
                try:
                    self.load_brain(candidate)
                    break
                except (IncompatibleBrainError, StorageError) as exc:
                    logger.warning("Skipping auto-discovered brain: %s", exc)
            else:
                self.reset_episode()

    @property
    def voice_available(self) -> bool:
        """False on embedding-only local backends, where Broca has no LLM to speak through."""
        return not self.bridge.config.is_local

    @property
    def teacher_available(self) -> bool:
        """True when a Teacher LLM is configured for Tab 7 Curious Explorer (Chat stays 0-LLM)."""
        return (
            self.teacher_bridge is not None and not self.teacher_bridge.config.is_local
        ) or (not self.bridge.config.is_local)

    @property
    def teacher_model(self) -> str:
        """Active Teacher LLM descriptor (e.g. ``vertex:gemini-3.1-flash-lite``) or empty."""
        active = (
            self.teacher_bridge
            if (self.teacher_bridge is not None and not self.teacher_bridge.config.is_local)
            else (self.bridge if not self.bridge.config.is_local else None)
        )
        if active is None:
            return ""
        return f"{active.config.backend}:{active.config.chat_model}"

    def set_raw_mode(self, raw_mode: bool) -> dict[str, Any]:
        self.raw_mode = raw_mode or not self.voice_available
        return self.get_state()

    def _require_teacher_llm(self) -> LLMBridge:
        if self.teacher_bridge is not None and not self.teacher_bridge.config.is_local:
            return self.teacher_bridge
        if not self.bridge.config.is_local:
            return self.bridge
        raise LocalGenerationUnavailableError(
            "Curiosity learning needs a teacher LLM, and the "
            f"'{self.bridge.config.backend}' backend is 100% offline with no teacher configured. "
            "Launch with `--teacher-backend vertex --teacher-model gemini-3.1-flash-lite`, "
            "or teach Monty directly ('Remember that <concept> is ...')."
        )

    def _ensure_motor_agent(self) -> MotorMathAgent:
        if self.motor_agent is not None:
            return self.motor_agent
        motor = MotorMathAgent(self.bridge, num_lms=3, seed=42)
        # Train quickly in memory via trial-and-error SymPy walls!
        train_probs = build_training_problems()
        for _ in range(2):
            for prob in train_probs:
                motor.learn_from_episode(prob)
        SleepConsolidator().run_nrem(motor.agent, top_k_siblings=3, min_collision_sim=0.10)
        self.motor_agent = motor
        return motor

    def load_brain(self, path: str | Path) -> dict[str, Any]:
        """Continue with a saved brain. It is opened in place, so everything learned is durable."""
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Brain not found: {p}")
        if not CorticalStore.is_store(p):
            raise ValueError(
                f"'{p}' is not a brain directory. Convert old .pkl brains with 'monty-lang migrate-brain'."
            )
        if p.resolve() != self.brain.store.path.resolve():
            try:
                dim = CorticalStore.read_encoder(p).embedding_dim
                bridge = self.bridge
                if bridge.config.embedding_dim != dim:
                    bridge = LLMBridge(self.base_cfg.model_copy(update={"embedding_dim": dim}))
                brain = CorticalBrain(bridge, path=p)
            except IncompatibleVectorSpaceError as exc:
                raise IncompatibleBrainError(f"Brain '{p}': {exc}") from exc
            self.brain.close()
            self.brain, self.bridge = brain, bridge
        self.brain_path = str(p)
        # Demo knowledge is never written into a saved brain.
        self.demo_loaded, self.understanding_summary = True, None
        self.motor_agent = None
        self.unified_chat = None
        return self.reset_episode()

    def close(self) -> None:
        """Release the brain so that other processes can open it."""
        self.brain.close()

    def reset_episode(self) -> dict[str, Any]:
        self.brain.start_episode(mode="eval")
        self.visited_roles = []
        self.clue_history = []
        self._agent_started = True
        return self.get_state()

    def _snapshot_telemetry(self) -> dict[str, Any]:
        snap = self.brain.inspect_hypotheses()
        ranked = sorted(snap.all_evidences.items(), key=lambda kv: kv[1], reverse=True)
        top_hypotheses = []
        for cid, ev in ranked[:8]:
            card = self.brain.memories.get(cid, {})
            top_hypotheses.append(
                {
                    "concept_id": cid,
                    "evidence": round(float(ev), 3),
                    "family": card.get("family", "unknown"),
                    "is_novel": bool(card.get("is_novel", False)),
                    "define": (card.get("facts") or {}).get("define", ""),
                }
            )

        # Per-column breakdown for the top 4 concepts
        top4_ids = [h["concept_id"] for h in top_hypotheses[:4]]
        per_lm_votes = []
        for lm in self.brain.lms:
            ev_map = lm.evidence_map()
            votes = lm.send_out_vote_named()
            per_lm_votes.append(
                {
                    "lm_id": lm.lm_id,
                    "top_scores": {
                        cid: {
                            "evidence": round(float(ev_map.get(cid, 0.0)), 3),
                            "vote": round(float(votes.get(cid, 0.0)), 3),
                        }
                        for cid in top4_ids
                    },
                }
            )

        # Active Socratic suggestion across all 6 Universal Cognitive Coordinates
        next_role = self.brain.propose_next_role(
            list(UNIVERSAL_ROLES), set(self.visited_roles)
        )
        top_card = self.brain.memories.get(snap.top_concept, {}) if snap.top_concept else {}
        return {
            "top_concept": snap.top_concept,
            "top_evidence": round(float(snap.top_evidence), 3),
            "second_concept": snap.second_concept,
            "second_evidence": round(float(snap.second_evidence), 3),
            "margin": round(float(snap.margin), 3),
            "entropy": round(float(snap.entropy), 3),
            "top_hypotheses": top_hypotheses,
            "per_lm_votes": per_lm_votes,
            "top_card": top_card,
            "suggested_role": next_role,
            "suggested_question": UNIVERSAL_SOCRATIC_QUESTIONS.get(
                next_role, f"Can you describe its '{next_role}' aspect?"
            ),
        }

    def get_state(self) -> dict[str, Any]:
        store = self.brain.store
        total_planes = sum(
            int(st.sib_counts.sum())
            for lm in self.brain.lms
            for st in lm._roles.values()
            if st.sib_counts is not None
        )
        domains = store.families()
        schemas = [s.to_summary_dict() for s in self.brain.schemas.values()]
        ent_idx = EntitySchemaIndex.from_store(store)
        ent_schemas = ent_idx.schemas if ent_idx is not None else []
        super_schemas = ent_idx.super_schemas if ent_idx is not None else []
        grid_mem = CorticalGridMemory.from_store(store)
        nested_st = NestedPropositionStore.from_store(store)
        pred_sleep = PredictiveSleepModel.from_store(store)
        return {
            "brain_path": self.brain_path,
            "available_brains": _discover_brain_files(self.runs_root),
            "backend": self.bridge.config.backend,
            "embedding_model": self.bridge.config.embedding_model,
            "embedding_dim": self.bridge.config.embedding_dim,
            "subspace_dim": self.brain.lms[0].subspace_dim,
            "num_lms": len(self.brain.lms),
            "concepts_count": self.brain.num_concepts,
            "novel_count": store.count("novel"),
            "domains": domains,
            "domains_count": len(domains),
            "sibling_planes": total_planes,
            "raw_mode": self.raw_mode,
            "voice_available": self.voice_available,
            "teacher_available": self.teacher_available,
            "teacher_model": self.teacher_model,
            "local_encoder": self._local_encoder_status(),
            "llm_chat_calls": self.llm_chat_calls,
            "clue_history": self.clue_history,
            "visited_roles": self.visited_roles,
            "telemetry": self._snapshot_telemetry(),
            "dream_links": store.get_meta("dream_links", [])[:16],
            "understanding_brain": {
                "enabled": self.auto_load_understanding,
                "loaded": self.understanding_summary is not None,
                "summary": (
                    self.understanding_summary.to_dict() if self.understanding_summary else None
                ),
            },
            "schemas_count": len(schemas),
            "schemas": schemas,
            "entity_schemas_count": len(ent_schemas),
            "super_schemas_count": len(super_schemas),
            "nested_propositions_count": len(nested_st.propositions),
            "predictive_sleep": pred_sleep.metadata if pred_sleep is not None else None,
            "entity_schemas": [
                {
                    "schema_id": s.schema_id,
                    "name": s.name,
                    "member_count": s.member_count,
                    "expected_relations": [r for r, _ in s.expected_relations[:6]],
                }
                for s in ent_schemas[:16]
            ],
            "grid_frames_count": len(grid_mem.frames),
            "grid_anchored_concepts": grid_mem.total_anchored_concepts(),
            "grid_frames": [
                {
                    "name": fr.name,
                    "locations": len(fr.label_to_state),
                    "periods": list(fr.axis_periods),
                    "operators": list(fr.operators.keys()),
                }
                for fr in list(grid_mem.frames.values())[:20]
            ],
            "synapses_count": store.count("synapses"),
            "typed_synapses_count": store.count("typed_synapses"),
            "sympy_chat_enabled": self.enable_sympy_chat,
        }

    def _local_encoder_status(self) -> dict[str, Any] | None:
        """Encoder name, measured latency and remote-call count; ``None`` unless local."""
        encoder = self.bridge.local_encoder
        if encoder is None:
            return None
        stats = self.bridge.stats
        texts = stats.embedded_texts
        return {
            "name": encoder.name,
            "embedded_texts": texts,
            "mean_encode_ms": round(stats.total_embed_seconds * 1000.0 / texts, 3) if texts else 0.0,
            "remote_calls": stats.remote_calls,
        }

    def step_clue(self, text: str, role: str = "auto") -> dict[str, Any]:
        clean = text.strip()
        if not clean:
            raise ValueError("Clue text cannot be empty.")
        if not self._agent_started:
            self.reset_episode()

        chosen_role = role.strip()
        if chosen_role == "auto" or not chosen_role:
            remaining = [r for r in UNIVERSAL_ROLES if r not in self.visited_roles]
            chosen_role = remaining[0] if remaining else "identity"

        t0 = time.perf_counter()
        self.brain.step_text(chosen_role, clean)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        if chosen_role not in self.visited_roles:
            self.visited_roles.append(chosen_role)
        tele = self._snapshot_telemetry()

        # Generate response: Raw Monty (0 LLM chat calls!) vs. Broca Voice
        reply = ""
        if tele["top_concept"] is None:
            reply = "My Long-Term Memory is currently empty. Teach me a concept first!"
        elif self.raw_mode or not self.voice_available:
            cid = tele["top_concept"]
            card = tele["top_card"]
            facts = card.get("facts") or {}
            lead_def = lead_fact_from_card(facts)
            runner_up = (
                f" Runner-up: {tele['second_concept']} ({tele['second_evidence']:+.2f})."
                if tele["second_concept"]
                else ""
            )
            reply = (
                f"[RAW MONTY — 0 LLM calls] Best match: {cid} [{card.get('family', '?')}] "
                f"(ev={tele['top_evidence']:+.2f}, margin={tele['margin']:+.2f}, entropy={tele['entropy']:.2f}). "
                f"Stored memory: {lead_def}{runner_up}"
            )
        else:
            cid = tele["top_concept"]
            card = tele["top_card"]
            facts = card.get("facts") or {}
            self.llm_chat_calls += 1
            reply = self.bridge.generate_text(
                prompt=(
                    f"Monty's cortical columns identified '{cid}' (margin={tele['margin']:+.2f}, "
                    f"runner-up='{tele['second_concept']}').\n"
                    f"Monty's stored LTM facts ONLY:\n{json.dumps(facts, indent=2)}\n"
                    f"User clue ({chosen_role}): {clean}\n"
                    "Answer strictly from Monty's stored facts in 2 concise sentences without inventing outside facts."
                ),
                system_instruction="You are Broca, a stateless verbalizer speaking ONLY from Monty's retrieved LTM.",
                temperature=0.2,
            ).strip()

        entry = {
            "step": len(self.clue_history) + 1,
            "role": chosen_role,
            "text": clean,
            "top_concept": tele["top_concept"],
            "margin": tele["margin"],
            "entropy": tele["entropy"],
            "latency_ms": elapsed_ms,
            "reply": reply,
            "raw_mode": self.raw_mode,
        }
        self.clue_history.append(entry)
        return {"entry": entry, "state": self.get_state()}

    def teach_concept(
        self,
        *,
        name: str,
        family: str,
        facts: dict[str, str],
        is_novel: bool = True,
    ) -> dict[str, Any]:
        cid = _slugify(name)
        if not cid:
            raise ValueError("Concept name cannot be empty.")
        clean_facts = {k: v.strip() for k, v in facts.items() if v and v.strip()}
        if not clean_facts:
            raise ValueError("Provide at least one fact (e.g., define) to teach Monty.")

        brain = self.brain
        with brain.store.transaction():
            brain.start_episode(mode="train", target_name=cid)
            for role, fact_text in clean_facts.items():
                brain.step_text(role, fact_text)
            brain.end_episode()
            brain.store.upsert(
                cid,
                family=_slugify(family) or "custom",
                is_novel=bool(is_novel),
                facts=clean_facts,
                replace_facts=True,
                description=lead_fact_from_card(clean_facts),
            )
        self.reset_episode()
        return {"concept_id": cid, "facts_learned": len(clean_facts), "state": self.get_state()}

    def poke_claim(self, *, concept_id: str, role: str, claim: str) -> dict[str, Any]:
        if not claim.strip():
            raise ValueError("Claim cannot be empty.")
        return self.brain.check_claim(concept_id.strip(), role, claim.strip())

    def teach_correction_wall(
        self,
        *,
        concept_id: str,
        role: str,
        true_claim: str,
        false_claim: str,
    ) -> dict[str, Any]:
        cid = concept_id.strip()
        if cid not in self.brain.known_concepts:
            raise ValueError(f"Concept '{cid}' is not in LTM.")
        slot = canonical_role(role) or "define"
        err = self.brain.refine_from_feedback(
            cid,
            slot,
            true_claim.strip(),
            accepted=False,
            rejected_text=false_claim.strip(),
        )
        self.brain.store.upsert(cid, facts={slot: true_claim.strip()})
        return {
            "concept_id": cid,
            "role": slot,
            "pre_update_error": round(float(err), 4),
            "message": f"Recorded tactile surface normal separating true vs. rejected claim on '{cid}.{slot}'.",
        }

    def run_nrem_sleep(self) -> dict[str, Any]:
        t0 = time.perf_counter()
        n_centered, n_planes, _ = self.brain.run_sparse_nrem(
            top_k_siblings=1, neighbor_pool=96, min_collision_sim=0.35
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        self.reset_episode()
        return {
            "roles_centered": n_centered,
            "sibling_planes_built": n_planes,
            "dream_links_found": len(self.brain.store.get_meta("dream_links", [])),
            "elapsed_ms": elapsed_ms,
            "state": self.get_state(),
        }

    def save_fork(self, fork_name: str) -> dict[str, Any]:
        slug = _slugify(fork_name)
        if not slug:
            raise ValueError("Fork name cannot be empty.")
        saved = self.brain.save(self.runs_root / "brains" / slug)
        return {"saved_path": str(saved), "state": self.get_state()}

    def search_concepts(
        self, *, query: str = "", family: str = "", novel_only: bool = False, limit: int = 80
    ) -> dict[str, Any]:
        fam = family.strip().lower()
        store = self.brain.store
        names = store.find_labels(
            query.strip().lower(), family="" if fam == "all" else fam, novel_only=novel_only, limit=limit
        )
        if query.strip() and len(names) < limit and self.bridge.config.is_offline:
            # Then concepts whose stored meaning is close to the query, by SDR overlap.
            hits = store.search(self.bridge.embed([query])[0], top_k=limit, mode="sdr")
            floor = max(0.25, 0.5 * hits[0].score) if hits else 0.0
            for hit in hits:
                record = store.get(hit.concept_id) if hit.score >= floor else None
                if (
                    record is not None and hit.concept_id not in names
                    and (fam in ("", "all") or record.family.lower() == fam)
                    and (record.is_novel or not novel_only)
                ):
                    names.append(hit.concept_id)
            names = names[:limit]
        vectors = store.vectors_of(names)
        self.brain.page_in(names)
        results = []
        for cid in names:
            record = store.get(cid)
            if record is None:
                continue
            results.append(
                {
                    "concept_id": cid,
                    "family": record.family or "unknown",
                    "is_novel": record.is_novel,
                    "define": record.facts.get("define") or record.description,
                    "roles": list(vectors.get(cid, {})),
                    "tactile_planes": sum(self._tactile_counts(cid)[0].values()),
                }
            )
        return {"total_matching": len(results), "concepts": results}

    def _tactile_counts(self, cid: str) -> tuple[dict[str, int], dict[str, int]]:
        """Corrections per role, as ``(separating planes, boundary walls)``, felt by column 0."""
        lm0 = self.brain.lms[0]
        node = lm0.name_to_id.get(cid, -1)
        planes, walls = lm0.tactile_planes.get(node, {}), lm0.boundary_vecs.get(node, {})
        return {r: len(v) for r, v in planes.items() if v}, {r: len(v) for r, v in walls.items() if v}

    def inspect_concept(self, concept_id: str) -> dict[str, Any]:
        cid = concept_id.strip()
        store = self.brain.store
        record = store.get(cid)
        if record is None:
            raise KeyError(f"Unknown concept '{cid}'")
        self.brain.page_in([cid])
        planes, walls = self._tactile_counts(cid)
        vectors = store.vectors_of([cid]).get(cid, {})
        hits = store.search(vectors["define"], top_k=6) if "define" in vectors else []
        neighbors = []
        for hit in hits:
            other = store.get(hit.concept_id)
            if other is not None and hit.concept_id != cid:
                neighbors.append(
                    {
                        "concept_id": hit.concept_id,
                        "family": other.family or "unknown",
                        "similarity": round(hit.score, 3),
                    }
                )
        typed_facts: list[dict[str, Any]] = []
        if store.typed_relations():
            for rel_label, _cnt in store.typed_relations_of(cid, direction="out")[:10]:
                thits = store.step_typed(cid, rel_label, top_k=4)
                targets = []
                for dst, score, _sup in thits:
                    ev = store.evidence_of(cid, rel_label, dst, limit=1)
                    if ev is not None:
                        summary, mentions = ev
                        m0 = mentions[0] if mentions else None
                        targets.append(
                            {
                                "concept": dst,
                                "confidence": round(float(summary.confidence), 3),
                                "independent_pages": int(summary.independent_pages),
                                "channels": list(summary.channels),
                                "low_confidence": bool(summary.low_confidence),
                                "snippet": m0.snippet if m0 else "",
                            }
                        )
                    else:
                        targets.append(
                            {
                                "concept": dst,
                                "confidence": round(float(score), 3),
                                "independent_pages": 1,
                                "channels": [],
                                "low_confidence": False,
                                "snippet": "",
                            }
                        )
                if targets:
                    typed_facts.append({"relation": rel_label, "targets": targets})

        return {
            "concept_id": cid,
            "family": record.family or "unknown",
            "is_novel": record.is_novel,
            "equation": record.extra.get("equation"),
            "facts": dict(record.facts) or ({"define": record.description} if record.description else {}),
            "typed_facts": typed_facts,
            "roles": list(vectors),
            "tactile_planes": planes,
            "boundary_walls": walls,
            "nearest_neighbors": neighbors[:5],
        }

    def get_fact_evidence(
        self, *, src: str, rel: str, dst: str, limit: int = 5
    ) -> dict[str, Any]:
        """Return calibrated confidence & source mentions for one typed fact (0 LLM)."""
        ev = self.brain.evidence_of(src.strip(), rel.strip(), dst.strip(), limit=limit)
        if ev is None:
            return {"found": False, "src": src, "rel": rel, "dst": dst, "mentions": []}
        summary, mentions = ev
        return {
            "found": True,
            "src": src,
            "rel": rel,
            "dst": dst,
            "confidence": round(float(summary.confidence), 4),
            "type_consistency": round(float(summary.type_consistency), 4),
            "independent_pages": int(summary.independent_pages),
            "mention_count": int(summary.mention_count),
            "channels": list(summary.channels),
            "low_confidence": bool(summary.low_confidence),
            "mentions": [
                {
                    "page_id": int(m.page_id),
                    "channel": m.channel,
                    "extraction_confidence": round(float(m.extraction_confidence), 4),
                    "template_type": m.template_type,
                    "field_or_pattern": m.field_or_pattern,
                    "snippet": m.snippet,
                }
                for m in mentions
            ],
        }

    def _ensure_cortical_grammar(self) -> CorticalGrammarModel:
        if self.cortical_grammar is not None:
            return self.cortical_grammar
        cand = self.reader_model_path or CorticalGrammarModel.discover_default()
        if cand is None or not cand.exists():
            raise FileNotFoundError(
                "No trained CorticalGrammarModel (.npz) found. "
                "Run `monty-lang train-reader` to train on UD_English-EWT."
            )
        self.reader_model_path = cand
        self.cortical_grammar = CorticalGrammarModel.load(cand)
        return self.cortical_grammar

    def reader_read_passage(self, *, text: str, reset: bool = True) -> dict[str, Any]:
        """Read multi-paragraph text into Stage 3 SDR EventFrames (0 LLM calls)."""
        clean = text.strip()
        if not clean:
            raise ValueError("Passage text cannot be empty.")
        grammar = self._ensure_cortical_grammar()
        if reset or self.reading_session is None:
            self.reading_session = CorticalReadingSession(grammar)
        new_events = self.reading_session.read_passage(clean)
        stm_snapshot = [
            {
                "entity": ent.canonical,
                "upos": ent.upos,
                "salience": round(ent.salience, 3),
                "last_role": ent.last_role,
                "gender_hint": ent.gender_hint,
            }
            for ent in sorted(
                self.reading_session.stm.entities.values(),
                key=lambda e: -e.salience,
            )[:12]
        ]
        return {
            "llm_calls": 0,
            "model_path": str(self.reader_model_path or ""),
            "new_events_count": len(new_events),
            "total_events_count": len(self.reading_session.events),
            "events": [ev.to_dict() for ev in self.reading_session.events],
            "stm_entities": stm_snapshot,
        }

    def reader_ask_question(self, *, question: str) -> dict[str, Any]:
        """Answer a comprehension question strictly from Stage 3 EventFrames (0 LLM)."""
        q = question.strip()
        if not q:
            raise ValueError("Question cannot be empty.")
        if self.reading_session is None or not self.reading_session.events:
            raise ValueError("Read a passage first before asking a comprehension question.")
        ans = self.reading_session.answer_question(q)
        return {"llm_calls": 0, **ans.to_dict()}

    def solve_equation(self, *, equation: str, target: str = "") -> dict[str, Any]:
        """Run Monty's Zero-LLM SymPy Motor Solver live on any user equation!"""
        prob = parse_user_equation(equation, target)
        motor = self._ensure_motor_agent()
        env = SymPyMotorEnvironment(prob)
        s_txt, c_eq = env.reset()

        steps_log: list[dict[str, Any]] = []
        max_steps = 8

        while not env.is_goal() and env.steps_taken < max_steps:
            # Capture exact cortical column scores for all 7 discrete motor actions!
            s_vec = motor._embed_cached(s_txt)
            c_vec = motor._embed_cached(c_eq)
            motor.agent.start_episode(mode="eval")
            motor.agent.step_text("structure", s_txt, embedding=s_vec)
            snap = motor.agent.step_text("canonical_eq", c_eq, embedding=c_vec)
            ev = snap.all_evidences
            ranked = sorted(
                ALL_MOTOR_ACTIONS, key=lambda a: ev.get(a, -999.0), reverse=True
            )

            progressed = False
            for action in ranked:
                if env.steps_taken >= max_steps:
                    break
                before_eq = f"{env.lhs} = {env.rhs}"
                res = env.step(action)
                steps_log.append(
                    {
                        "step": env.steps_taken,
                        "equation_before": before_eq,
                        "sensory_view": s_txt,
                        "canonical_eq": c_eq,
                        "action_chosen": action,
                        "contact": res.contact,
                        "reason": res.reason,
                        "equation_after": f"{res.lhs} = {res.rhs}",
                        "action_scores": [
                            {"action": a, "score": round(float(ev.get(a, 0.0)), 2)}
                            for a in ranked
                        ],
                    }
                )
                if res.contact != "wall":
                    s_txt, c_eq = res.structure_text, res.canonical_eq
                    progressed = True
                    break
            if not progressed:
                break

        return {
            "description": prob.description,
            "target": str(prob.target),
            "solved": env.is_goal(),
            "steps_taken": env.steps_taken,
            "walls_hit": env.walls_hit,
            "final_equation": f"{env.lhs} = {env.rhs}",
            "expected_solution": f"{prob.target} = {prob.expected_rhs}",
            "llm_chat_calls": 0,
            "steps": steps_log,
        }

    def _ensure_audio_agent(self) -> DualModalityAudioTextAgent:
        if self.audio_agent is not None:
            return self.audio_agent
        agent = DualModalityAudioTextAgent(
            self.bridge, policy="change_gated", seed=42
        )
        # Pre-embed text definitions cleanly in 1 batch
        self.bridge.embed([c["define"] for c in self.audio_concepts_meta])
        for idx, c in enumerate(self.audio_concepts_meta):
            w_m = synthesize_spoken_text(
                c["spoken"], speed=1.0, pitch_hz=118.0, vocal_tract_scale=0.94, seed=10 + idx
            )
            w_f = synthesize_spoken_text(
                c["spoken"], speed=1.04, pitch_hz=210.0, vocal_tract_scale=1.10, seed=100 + idx
            )
            agent.train_concept(
                c["id"],
                audio_waveforms=[w_m, w_f],
                text_clues={"define": c["define"]},
            )
        agent.run_nrem_consolidation()
        self.audio_agent = agent
        return agent

    def get_audio_presets(self) -> dict[str, Any]:
        return {"concepts": self.audio_concepts_meta}

    def recognize_audio(
        self,
        *,
        spoken_text: str = "",
        speed: float = 1.0,
        pitch_hz: float = 145.0,
        vocal_tract_scale: float = 1.0,
        noise_snr_db: float | None = None,
        text_clue: str = "",
        policy: str = "change_gated",
        wav_base64: str | None = None,
    ) -> dict[str, Any]:
        agent = self._ensure_audio_agent()
        agent.policy = "fixed_clock" if policy == "fixed_clock" else "change_gated"

        if wav_base64:
            raw_bytes = base64.b64decode(wav_base64)
            wav, sr = wav_bytes_to_float(raw_bytes)
            out_wav_b64 = wav_base64
        else:
            clean_spoken = spoken_text.strip()
            if not clean_spoken:
                raise ValueError("Provide spoken_text or a recorded WAV clip.")
            sr = SAMPLE_RATE
            wav = synthesize_spoken_text(
                clean_spoken,
                speed=float(speed),
                pitch_hz=float(pitch_hz),
                vocal_tract_scale=float(vocal_tract_scale),
                noise_snr_db=float(noise_snr_db) if noise_snr_db is not None else None,
                sample_rate=sr,
                seed=int(abs(hash((clean_spoken, round(speed, 2), round(pitch_hz, 0)))) % 100000),
            )
            out_wav_b64 = base64.b64encode(float_to_wav_bytes(wav, sample_rate=sr)).decode("ascii")

        snap_audio, trace = agent.recognize(waveform=wav, sample_rate=sr)
        assert trace is not None

        clue_clean = text_clue.strip()
        snap_text = None
        snap_combined = snap_audio
        if clue_clean:
            snap_text, _ = agent.recognize(text_clues={"define": clue_clean})
            snap_combined, _ = agent.recognize(
                waveform=wav, sample_rate=sr, text_clues={"define": clue_clean}
            )

        def _top5(snap: Any) -> list[dict[str, Any]]:
            ranked = sorted(snap.all_evidences.items(), key=lambda kv: kv[1], reverse=True)
            return [{"concept_id": c, "score": round(float(s), 3)} for c, s in ranked[:5]]

        return {
            "policy": agent.policy,
            "audio_only": {
                "top_concept": snap_audio.top_concept,
                "margin": snap_audio.margin,
                "top5": _top5(snap_audio),
            },
            "text_only": (
                {
                    "top_concept": snap_text.top_concept,
                    "margin": snap_text.margin,
                    "top5": _top5(snap_text),
                }
                if snap_text is not None
                else None
            ),
            "multisensory": {
                "top_concept": snap_combined.top_concept,
                "margin": snap_combined.margin,
                "entropy": snap_combined.entropy,
                "top5": _top5(snap_combined),
            },
            "trace": {
                "duration_sec": trace.duration_sec,
                "total_frames": trace.total_frames,
                "raw_event_count": trace.raw_event_count,
                "mean_htm_anomaly": trace.mean_htm_anomaly,
                "frame_times_sec": trace.frame_times_sec,
                "frame_energy": trace.frame_energy,
                "frame_spectral_flux": trace.frame_spectral_flux,
                "event_boundary_times_sec": trace.event_boundary_times_sec,
            },
            "wav_base64": out_wav_b64,
            "llm_chat_calls": 0,
        }

    def teach_audio_concept(
        self,
        *,
        concept_id: str,
        spoken_text: str,
        define: str,
        wav_base64: str | None = None,
    ) -> dict[str, Any]:
        cid = _slugify(concept_id)
        if not cid:
            raise ValueError("Concept ID cannot be empty.")
        agent = self._ensure_audio_agent()
        if wav_base64:
            wav, sr = wav_bytes_to_float(base64.b64decode(wav_base64))
            wavs = [wav]
        else:
            sr = SAMPLE_RATE
            sp_txt = spoken_text.strip() or cid.replace("_", " ")
            wavs = [
                synthesize_spoken_text(sp_txt, speed=1.0, pitch_hz=118.0, vocal_tract_scale=0.94, seed=71),
                synthesize_spoken_text(sp_txt, speed=1.04, pitch_hz=210.0, vocal_tract_scale=1.10, seed=72),
            ]
        clean_def = define.strip() or f"Spoken concept {cid}"
        agent.train_concept(cid, audio_waveforms=wavs, text_clues={"define": clean_def}, sample_rate=sr)
        if not any(c["id"] == cid for c in self.audio_concepts_meta):
            self.audio_concepts_meta.append(
                {
                    "id": cid,
                    "spoken": spoken_text.strip() or cid.replace("_", " "),
                    "define": clean_def,
                    "ambiguous_clue": clean_def,
                }
            )
        return {
            "concept_id": cid,
            "total_audio_concepts": len(agent.known_concepts),
            "concepts": self.audio_concepts_meta,
        }

    def run_htm_time_demo(
        self,
        *,
        familiar_phrase: str,
        test_phrase: str,
    ) -> dict[str, Any]:
        fam = familiar_phrase.strip() or "vortel ring keeps ice warm"
        tst = test_phrase.strip() or "vortel ring sudden thunder"
        ear = AuditoryHTMFrontEnd(seed=42)
        w_fam = synthesize_spoken_text(fam, speed=1.0, pitch_hz=135.0, seed=1)
        w_tst = synthesize_spoken_text(tst, speed=1.0, pitch_hz=135.0, seed=1)
        p1 = ear.process_waveform(w_fam, learn_htm=True, reset_htm=True, run_htm=True)
        ear.process_waveform(w_fam, learn_htm=True, reset_htm=True, run_htm=True)
        p3 = ear.process_waveform(w_fam, learn_htm=True, reset_htm=True, run_htm=True)
        tr_test = ear.process_waveform(w_tst, learn_htm=False, reset_htm=True, run_htm=True)
        wav_b64 = base64.b64encode(float_to_wav_bytes(w_tst, sample_rate=SAMPLE_RATE)).decode("ascii")
        return {
            "familiar_phrase": fam,
            "test_phrase": tst,
            "pass1_anomaly": p1.mean_htm_anomaly,
            "pass3_anomaly": p3.mean_htm_anomaly,
            "test_mean_anomaly": tr_test.mean_htm_anomaly,
            "frame_times_sec": tr_test.frame_times_sec,
            "frame_htm_anomalies": tr_test.frame_htm_anomalies,
            "event_boundary_times_sec": tr_test.event_boundary_times_sec,
            "duration_sec": tr_test.duration_sec,
            "wav_base64": wav_b64,
        }

    # -----------------------------------------------------------------------
    # Tab 6: Autonomous Raw-Text Reader & Multi-Hop Reasoning (Connected LTM)
    # -----------------------------------------------------------------------
    def _ensure_demo(self) -> CorticalBrain:
        """Teach a scratch brain the demo worlds the first time something needs a causal graph."""
        if not self.demo_loaded:
            self.demo_loaded = True
            self._read_vespera()
            if self.auto_load_understanding:
                self._merge_understanding_brain()
            self.brain.run_nrem_sleep()
            self.reset_episode()
        return self.brain

    def _read_vespera(self) -> None:
        """Vespera's 13 raw documents, with their gold causal triples (0 LLM chat calls)."""
        for doc in VESPERA_RAW_DOCUMENTS:
            hint = [
                {
                    "source": doc.gold_source,
                    "source_desc": doc.gold_source_desc,
                    "relation": doc.gold_relation,
                    "target": doc.gold_target,
                    "target_desc": doc.gold_target_desc,
                    "polarity": doc.gold_polarity,
                    "evidence": doc.text,
                }
            ]
            self.brain.read_paragraph(doc.text, doc_id=doc.doc_id, hint_triples=hint, trust_hints=True)

    def _merge_understanding_brain(self) -> None:
        """Merge the swarm-fused understanding brain without any network calls."""
        # Offline backends must share the session bridge: queries are embedded by it, so stored
        # vectors from any other encoder would be incomparable.
        is_offline = self.bridge.config.is_offline
        dim = self.bridge.config.embedding_dim
        offline = self.bridge if is_offline else LLMBridge(LLMBridgeConfig(backend="mock", embedding_dim=dim))
        understanding, self.understanding_summary = build_swarm_fused_understanding_brain(offline)
        # Entity names are already canonical, so exact IDs suffice. Only symbols, synapses, and
        # schemas are merged; the prototypes are imprinted here, or on a live backend at the next
        # explicit sleep.
        self.brain.merge_from(understanding, semantic_fusion=False, imprint_cortex=False)
        understanding.close()
        if is_offline:
            self.brain.imprint_missing_concepts()

    def get_kg_state(self) -> dict[str, Any]:
        brain = self._ensure_demo()
        summary = brain.graph_summary()
        summary["sample_rumor"] = VESPERA_CONTRADICTION_RUMORS[0].text
        return summary

    def kg_read_paragraph(self, *, text: str, doc_id: str = "user_doc") -> dict[str, Any]:
        clean = text.strip()
        if not clean:
            raise ValueError("Paragraph text cannot be empty.")
        brain = self._ensure_demo()
        out = brain.read_paragraph(clean, doc_id=doc_id.strip() or "user_doc")
        return {
            "outcome": asdict(out),
            "graph": brain.graph_summary(),
        }

    def kg_reason(
        self,
        *,
        start_clue: str,
        target_clue: str = "",
        use_broca: bool = False,
    ) -> dict[str, Any]:
        brain = self._ensure_demo()
        if not target_clue.strip():
            # Open-ended forward spreading activation from start_clue!
            spread = brain.predict_downstream(start_clue.strip(), max_hops=5)
            return {"mode": "spreading_activation", "llm_chat_calls": 0, **spread}

        proof = brain.reason_multihop(
            start_clue=start_clue.strip(),
            target_clue=target_clue.strip(),
        )
        broca_text = ""
        if use_broca and not self.raw_mode and self.voice_available:
            self.llm_chat_calls += 1
            broca_text = verbalize_proof_with_broca(
                self.bridge,
                f"If {start_clue} increases, what happens to {target_clue}?",
                proof,
            )
        return {
            "mode": "targeted_multihop",
            "proof": proof.to_dict(),
            "broca_explanation": broca_text,
            "llm_chat_calls": 1 if broca_text else 0,
        }

    # -----------------------------------------------------------------------
    # Unified Natural Chat ("Executive Prefrontal Loop")
    # -----------------------------------------------------------------------
    def _sync_chat_organs(self, brain: CorticalBrain) -> None:
        """Keep UnifiedMontyChat's cached cortical organs synchronized after exploration/reflection."""
        if self.unified_chat is None:
            return
        self.unified_chat.entity_schemas = EntitySchemaIndex.from_store(brain.store)
        self.unified_chat.nested_store = NestedPropositionStore.from_store(brain.store)
        self.unified_chat.grid_memory = CorticalGridMemory.from_store(brain.store)
        self.unified_chat.continuous_manifolds = ContinuousManifoldMemory.from_store(brain.store)
        brain.reload_grid_memory()

    def _explore_for_chat(self, *, topic: str, max_turns: int = 10) -> dict[str, Any]:
        """Run CuriosityExplorer directly into the live brain without resetting chat history."""
        brain = self._ensure_demo()
        explorer = CuriosityExplorer(self.bridge, brain=brain, grammar=self.cortical_grammar, seed=42)
        rep = explorer.explore(topic, max_turns=max_turns)
        self._sync_chat_organs(brain)
        return rep.to_dict()

    def _ensure_unified_chat(self) -> UnifiedMontyChat:
        if self.unified_chat is not None:
            return self.unified_chat
        brain = self._ensure_demo()
        self.unified_chat = UnifiedMontyChat(
            brain,
            solve_fn=self.solve_equation if self.enable_sympy_chat else None,
            sleep_fn=self.run_nrem_sleep,
            explore_fn=self._explore_for_chat,
        )
        return self.unified_chat

    def chat_turn(
        self,
        message: str,
        *,
        auto_learn_unknowns: bool = True,
        auto_learn_turns: int = 10,
    ) -> dict[str, Any]:
        chat = self._ensure_unified_chat()
        res = chat.handle_message(
            message,
            raw_mode=self.raw_mode,
            auto_learn_unknowns=auto_learn_unknowns,
            auto_learn_turns=auto_learn_turns,
        )
        self.llm_chat_calls += res.llm_chat_calls_this_turn
        return {
            "turn": res.to_dict(),
            "history": [h.to_dict() for h in chat.history],
            "state": self.get_state(),
        }

    def reset_chat(self) -> dict[str, Any]:
        chat = self._ensure_unified_chat()
        chat.reset_conversation()
        return {"history": [], "state": self.get_state()}

    # -----------------------------------------------------------------------
    # Tab 7: Bounded Autonomous Curious Explorer (Monty <-> LLM Self-Learning)
    # -----------------------------------------------------------------------
    def run_curiosity_explore(
        self,
        *,
        topic: str,
        max_turns: int = 8,
    ) -> dict[str, Any]:
        teacher = self._require_teacher_llm()
        brain = self._ensure_demo()
        explorer = CuriosityExplorer(
            self.bridge,
            tutor_bridge=teacher,
            brain=brain,
            grammar=self.cortical_grammar,
            seed=42,
        )
        rep = explorer.explore(topic, max_turns=max_turns)
        self._sync_chat_organs(brain)
        return {
            "report": rep.to_dict(),
            "state": self.get_state(),
        }

    def run_self_reflection(
        self,
        *,
        focus_topic: str = "",
        ask_tutor: bool = False,
        max_gaps: int = 2,
        max_turns_per_gap: int = 4,
    ) -> dict[str, Any]:
        """Run Monty's 4-organ Self-Reflection cycle (0-LLM introspection or budgeted Tutor asking)."""
        brain = self._ensure_demo()
        teacher = self._require_teacher_llm() if ask_tutor else None
        engine = SelfReflectionEngine(brain, grammar=self.cortical_grammar)
        rep = engine.run_cycle(
            focus_topic=focus_topic,
            tutor_bridge=teacher,
            max_gaps_to_address=max(1, min(int(max_gaps), 5)),
            max_turns_per_gap=max(1, min(int(max_turns_per_gap), 8)),
            allow_sleep=ask_tutor,
        )
        self._sync_chat_organs(brain)
        return {
            "reflection": rep.to_dict(),
            "state": self.get_state(),
        }

    def start_life_loop(
        self,
        *,
        focus_topic: str = "",
        max_cycles: int = 3,
        max_total_tutor_calls: int = 10,
        max_gaps_per_cycle: int = 1,
        interval_seconds: float = 2.0,
        allow_tutor: bool = True,
        allow_virtual_experiments: bool = True,
        allow_sleep: bool = True,
    ) -> dict[str, Any]:
        """Start Monty's budgeted continuous Autonomous Life Loop (4 actions + Canary Rollback)."""
        from monty_lang.envs.virtual_physics_world import build_virtual_physics_suite

        brain = self._ensure_demo()
        teacher = self._require_teacher_llm() if allow_tutor else None
        if self.life_loop is None:
            self.life_loop = AutonomousLifeLoop(
                brain,
                tutor_bridge=teacher,
                grammar=self.cortical_grammar,
                virtual_systems=build_virtual_physics_suite(),
                lock=self._lock,
                on_cycle_complete=lambda _rep: self._sync_chat_organs(brain),
            )
        else:
            self.life_loop.tutor_bridge = teacher
            self.life_loop.virtual_systems = build_virtual_physics_suite()
        cfg = LifeLoopConfig(
            max_cycles=max(1, min(int(max_cycles), 20)),
            max_total_tutor_calls=max(0, min(int(max_total_tutor_calls), 60)),
            max_gaps_per_cycle=max(1, min(int(max_gaps_per_cycle), 3)),
            interval_seconds=max(0.0, min(float(interval_seconds), 60.0)),
            focus_topic=focus_topic,
            allow_tutor=allow_tutor,
            allow_virtual_experiments=allow_virtual_experiments,
            allow_sleep=allow_sleep,
        )
        st = self.life_loop.start_background(cfg)
        return {"life_loop": st.to_dict(), "state": self.get_state()}

    def stop_life_loop(self) -> dict[str, Any]:
        if self.life_loop is None:
            return {"life_loop": {"running": False, "last_message": "Idle"}}
        return {"life_loop": self.life_loop.stop().to_dict()}

    def get_life_loop_status(self) -> dict[str, Any]:
        if self.life_loop is None:
            return {"life_loop": {"running": False, "last_message": "Idle"}}
        return {"life_loop": self.life_loop.status.to_dict(), "state": self.get_state()}

    def run_hive_mind_merge(
        self,
        *,
        forks: list[dict[str, Any]],
        max_turns: int = 8,
        dynamic_stop: bool = True,
    ) -> dict[str, Any]:
        """Fork the live Sparse SDR brain against multiple LLMs in parallel and merge losslessly."""
        brain = self._ensure_demo()
        assignments = [
            ForkAssignment(
                fork_id=str(item.get("fork_id") or f"fork_{i + 1}"),
                topic=str(item.get("topic") or "").strip(),
                chat_model=str(item.get("chat_model") or self.bridge.config.chat_model),
                backend=item.get("backend") or self.bridge.config.backend,
                location=item.get("location") or self.bridge.config.location,
                base_url=item.get("base_url") or self.bridge.config.base_url,
                max_turns=int(item.get("max_turns") or max_turns),
                dynamic_stop=bool(item.get("dynamic_stop", dynamic_stop)),
            )
            for i, item in enumerate(forks)
            if str(item.get("topic") or "").strip()
        ]
        if not assignments:
            raise ValueError("Provide at least one fork with a non-empty topic.")
        rep = run_sparse_hive_mind_merge(
            embed_bridge=self.bridge,
            brain=brain,
            assignments=assignments,
            max_workers=min(4, len(assignments)),
            run_post_merge_nrem=True,
        )
        return {
            "report": rep.to_dict(),
            "state": self.get_state(),
        }

    def start_forager(
        self,
        *,
        max_cycles: int = 3,
        max_total_llm_calls: int = 20,
        max_turns_per_cycle: int = 6,
        cooldown_seconds: float = 3.0,
        forage_mode: str = "balanced",
        focus_topic: str = "",
        tutor_models: list[str] | None = None,
    ) -> dict[str, Any]:
        teacher = self._require_teacher_llm()
        brain = self._ensure_demo()
        if self.forager is None or not self.forager.status.running:
            self.forager = ContinuousCuriosityForager(
                bridge=self.bridge,
                tutor_bridge=teacher,
                brain=brain,
                lock=self._lock,
            )
        mode_clean = forage_mode if forage_mode in ("balanced", "frontier", "analogy") else "balanced"
        cfg = ForagerConfig(
            max_cycles=max(1, min(int(max_cycles), 20)),
            max_total_llm_calls=max(4, min(int(max_total_llm_calls), 120)),
            max_turns_per_cycle=max(3, min(int(max_turns_per_cycle), 12)),
            cooldown_seconds=max(0.0, min(float(cooldown_seconds), 60.0)),
            forage_mode=mode_clean,  # type: ignore[arg-type]
            focus_topic=focus_topic.strip(),
            tutor_models=tutor_models or [teacher.config.chat_model],
            # A saved brain is durable already; only a scratch brain needs copies.
            autosave_path=(
                str(self.runs_root / "brains" / "forager_autosave") if self.brain_path is None else None
            ),
        )
        st = self.forager.start_background(cfg)
        return {"forager": st.to_dict(), "state": self.get_state()}

    def stop_forager(self) -> dict[str, Any]:
        if self.forager is None:
            return {"forager": {"running": False, "last_message": "Idle", "cycles": []}, "state": self.get_state()}
        st = self.forager.stop()
        return {"forager": st.to_dict(), "state": self.get_state()}

    def get_forager_status(self) -> dict[str, Any]:
        if self.forager is None:
            return {
                "forager": {
                    "running": False,
                    "stop_requested": False,
                    "cycles_completed": 0,
                    "max_cycles": 0,
                    "llm_calls_used": 0,
                    "max_total_llm_calls": 0,
                    "current_topic": "",
                    "last_message": "Idle",
                    "cycles": [],
                },
                "state": self.get_state(),
            }
        return {"forager": self.forager.status.to_dict(), "state": self.get_state()}

    def get_cortical_xray(self) -> dict[str, Any]:
        """Return live per-column 2048-bit SDR spikes, pruning ratio, and 5-term evidence anatomy."""
        return {
            "is_sparse_sdr": True,
            "xray": self.brain.get_cortical_xray(),
            "telemetry": self._snapshot_telemetry(),
        }

    def set_tbp_ablations(
        self,
        *,
        lateral_voting: bool | None = None,
        displacement_edges: bool | None = None,
        nrem_planes: bool | None = None,
        active_lm_mask: list[bool] | None = None,
    ) -> dict[str, Any]:
        self.brain.set_tbp_ablations(
            lateral_voting=lateral_voting,
            displacement_edges=displacement_edges,
            nrem_planes=nrem_planes,
            active_lm_mask=active_lm_mask,
        )
        return self.get_cortical_xray()

    def run_understanding_proof_live(self) -> dict[str, Any]:
        """Run the 5-part 0-LLM Understanding Proof benchmark live against this session's bridge."""
        from monty_lang.eval.understanding_proof import run_understanding_proof

        rep = run_understanding_proof(self.bridge)
        return {"proof": rep.to_dict(), "state": self.get_state()}


def make_playground_handler(session: PlaygroundSession) -> type[BaseHTTPRequestHandler]:
    html_path = Path(__file__).parent / "index.html"

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            # Keep terminal output quiet and clean
            return

        def _send_json(self, data: dict[str, Any], status: int = HTTPStatus.OK) -> None:
            body = json.dumps(data).encode("utf-8")
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                return

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            try:
                if parsed.path in {"/", "/index.html"}:
                    body = html_path.read_bytes()
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                if parsed.path in {"/architecture", "/architecture.html"}:
                    arch_path = html_path.parent / "architecture.html"
                    body = arch_path.read_bytes()
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                with session._lock:
                    if parsed.path == "/api/state":
                        self._send_json(session.get_state())
                        return
                    if parsed.path == "/api/concepts":
                        qs = parse_qs(parsed.query)
                        res = session.search_concepts(
                            query=(qs.get("q") or [""])[0],
                            family=(qs.get("family") or [""])[0],
                            novel_only=(qs.get("novel_only") or ["false"])[0].lower() == "true",
                        )
                        self._send_json(res)
                        return
                    if parsed.path.startswith("/api/concept/"):
                        cid = parsed.path.split("/api/concept/", 1)[1]
                        self._send_json(session.inspect_concept(cid))
                        return
                    if parsed.path == "/api/audio/presets":
                        self._send_json(session.get_audio_presets())
                        return
                    if parsed.path == "/api/kg/state":
                        self._send_json(session.get_kg_state())
                        return
                    if parsed.path == "/api/chat/history":
                        chat = session.unified_chat
                        self._send_json(
                            {"history": [t.to_dict() for t in chat.history] if chat else []}
                        )
                        return
                    if parsed.path == "/api/forager/status":
                        self._send_json(session.get_forager_status())
                        return
                    if parsed.path == "/api/life-loop/status":
                        self._send_json(session.get_life_loop_status())
                        return
                    if parsed.path == "/api/xray":
                        self._send_json(session.get_cortical_xray())
                        return
                    if parsed.path == "/api/evidence":
                        qs = parse_qs(parsed.query)
                        self._send_json(
                            session.get_fact_evidence(
                                src=(qs.get("src") or [""])[0],
                                rel=(qs.get("rel") or [""])[0],
                                dst=(qs.get("dst") or [""])[0],
                                limit=int((qs.get("limit") or ["5"])[0]),
                            )
                        )
                        return

                self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
            except KeyError as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.NOT_FOUND)
            except Exception as exc:  # noqa: BLE001
                self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            try:
                payload = self._read_json()
                with session._lock:
                    if parsed.path == "/api/load-brain":
                        self._send_json(session.load_brain(payload["path"]))
                        return
                    if parsed.path == "/api/mode":
                        self._send_json(
                            session.set_raw_mode(bool(payload.get("raw_mode", True)))
                        )
                        return
                    if parsed.path == "/api/episode/reset":
                        self._send_json(session.reset_episode())
                        return
                    if parsed.path == "/api/episode/clue":
                        self._send_json(
                            session.step_clue(
                                text=str(payload.get("text", "")),
                                role=str(payload.get("role", "auto")),
                            )
                        )
                        return
                    if parsed.path == "/api/teach":
                        self._send_json(
                            session.teach_concept(
                                name=str(payload.get("name", "")),
                                family=str(payload.get("family", "custom")),
                                facts=dict(payload.get("facts") or {}),
                                is_novel=bool(payload.get("is_novel", True)),
                            )
                        )
                        return
                    if parsed.path == "/api/poke":
                        self._send_json(
                            session.poke_claim(
                                concept_id=str(payload.get("concept_id", "")),
                                role=str(payload.get("role", "auto")),
                                claim=str(payload.get("claim", "")),
                            )
                        )
                        return
                    if parsed.path == "/api/correct":
                        self._send_json(
                            session.teach_correction_wall(
                                concept_id=str(payload.get("concept_id", "")),
                                role=str(payload.get("role", "define")),
                                true_claim=str(payload.get("true_claim", "")),
                                false_claim=str(payload.get("false_claim", "")),
                            )
                        )
                        return
                    if parsed.path == "/api/sleep":
                        self._send_json(session.run_nrem_sleep())
                        return
                    if parsed.path == "/api/save-fork":
                        self._send_json(session.save_fork(str(payload.get("name", ""))))
                        return
                    if parsed.path == "/api/solve":
                        self._send_json(
                            session.solve_equation(
                                equation=str(payload.get("equation", "")),
                                target=str(payload.get("target", "")),
                            )
                        )
                        return
                    if parsed.path == "/api/audio/recognize":
                        snr_raw = payload.get("noise_snr_db")
                        self._send_json(
                            session.recognize_audio(
                                spoken_text=str(payload.get("spoken_text", "")),
                                speed=float(payload.get("speed", 1.0)),
                                pitch_hz=float(payload.get("pitch_hz", 145.0)),
                                vocal_tract_scale=float(payload.get("vocal_tract_scale", 1.0)),
                                noise_snr_db=float(snr_raw) if snr_raw not in (None, "") else None,
                                text_clue=str(payload.get("text_clue", "")),
                                policy=str(payload.get("policy", "change_gated")),
                                wav_base64=payload.get("wav_base64"),
                            )
                        )
                        return
                    if parsed.path == "/api/audio/teach":
                        self._send_json(
                            session.teach_audio_concept(
                                concept_id=str(payload.get("concept_id", "")),
                                spoken_text=str(payload.get("spoken_text", "")),
                                define=str(payload.get("define", "")),
                                wav_base64=payload.get("wav_base64"),
                            )
                        )
                        return
                    if parsed.path == "/api/audio/htm-demo":
                        self._send_json(
                            session.run_htm_time_demo(
                                familiar_phrase=str(payload.get("familiar_phrase", "")),
                                test_phrase=str(payload.get("test_phrase", "")),
                            )
                        )
                        return
                    if parsed.path == "/api/kg/read":
                        self._send_json(
                            session.kg_read_paragraph(
                                text=str(payload.get("text", "")),
                                doc_id=str(payload.get("doc_id", "user_doc")),
                            )
                        )
                        return
                    if parsed.path == "/api/reader/read":
                        self._send_json(
                            session.reader_read_passage(
                                text=str(payload.get("text", "")),
                                reset=bool(payload.get("reset", True)),
                            )
                        )
                        return
                    if parsed.path == "/api/reader/ask":
                        self._send_json(
                            session.reader_ask_question(
                                question=str(payload.get("question", "")),
                            )
                        )
                        return
                    if parsed.path == "/api/kg/reason":
                        self._send_json(
                            session.kg_reason(
                                start_clue=str(payload.get("start_clue", "")),
                                target_clue=str(payload.get("target_clue", "")),
                                use_broca=bool(payload.get("use_broca", False)),
                            )
                        )
                        return
                    if parsed.path == "/api/chat":
                        self._send_json(
                            session.chat_turn(
                                str(payload.get("message", "")),
                                auto_learn_unknowns=bool(payload.get("auto_learn", True)),
                                auto_learn_turns=int(payload.get("auto_learn_turns", 10)),
                            )
                        )
                        return
                    if parsed.path == "/api/chat/reset":
                        self._send_json(session.reset_chat())
                        return
                    if parsed.path == "/api/explore":
                        self._send_json(
                            session.run_curiosity_explore(
                                topic=str(payload.get("topic", "")),
                                max_turns=int(payload.get("max_turns", 8)),
                            )
                        )
                        return
                    if parsed.path == "/api/reflect":
                        self._send_json(
                            session.run_self_reflection(
                                focus_topic=str(payload.get("focus_topic", "")),
                                ask_tutor=bool(payload.get("ask_tutor", False)),
                                max_gaps=int(payload.get("max_gaps", 2)),
                                max_turns_per_gap=int(payload.get("max_turns_per_gap", 4)),
                            )
                        )
                        return
                    if parsed.path == "/api/life-loop/start":
                        self._send_json(
                            session.start_life_loop(
                                focus_topic=str(payload.get("focus_topic", "")),
                                max_cycles=int(payload.get("max_cycles", 3)),
                                max_total_tutor_calls=int(payload.get("max_total_tutor_calls", 10)),
                                max_gaps_per_cycle=int(payload.get("max_gaps_per_cycle", 1)),
                                interval_seconds=float(payload.get("interval_seconds", 2.0)),
                                allow_tutor=bool(payload.get("allow_tutor", True)),
                                allow_virtual_experiments=bool(payload.get("allow_virtual_experiments", True)),
                                allow_sleep=bool(payload.get("allow_sleep", True)),
                            )
                        )
                        return
                    if parsed.path == "/api/life-loop/stop":
                        self._send_json(session.stop_life_loop())
                        return
                    if parsed.path == "/api/hive/merge":
                        self._send_json(
                            session.run_hive_mind_merge(
                                forks=list(payload.get("forks") or []),
                                max_turns=int(payload.get("max_turns", 8)),
                                dynamic_stop=bool(payload.get("dynamic_stop", True)),
                            )
                        )
                        return
                    if parsed.path == "/api/forager/start":
                        self._send_json(
                            session.start_forager(
                                max_cycles=int(payload.get("max_cycles", 3)),
                                max_total_llm_calls=int(payload.get("max_total_llm_calls", 20)),
                                max_turns_per_cycle=int(payload.get("max_turns_per_cycle", 6)),
                                cooldown_seconds=float(payload.get("cooldown_seconds", 3.0)),
                                forage_mode=str(payload.get("forage_mode", "balanced")),
                                focus_topic=str(payload.get("focus_topic", "")),
                                tutor_models=list(payload.get("tutor_models") or []),
                            )
                        )
                        return
                    if parsed.path == "/api/forager/stop":
                        self._send_json(session.stop_forager())
                        return
                    if parsed.path == "/api/xray/ablations":
                        self._send_json(
                            session.set_tbp_ablations(
                                lateral_voting=payload.get("lateral_voting"),
                                displacement_edges=payload.get("displacement_edges"),
                                nrem_planes=payload.get("nrem_planes"),
                                active_lm_mask=payload.get("active_lm_mask"),
                            )
                        )
                        return
                    if parsed.path == "/api/proof/run":
                        self._send_json(session.run_understanding_proof_live())
                        return

                self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
            except (
                ValueError,
                TypeError,
                KeyError,
                FileNotFoundError,
                LocalGenerationUnavailableError,
            ) as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            except Exception as exc:  # noqa: BLE001
                self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)

    return Handler


def start_playground_server(
    session: PlaygroundSession,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> ThreadingHTTPServer:
    """Create and return a bound ``ThreadingHTTPServer`` ready to ``serve_forever()``."""
    handler_cls = make_playground_handler(session)
    return ThreadingHTTPServer((host, port), handler_cls)

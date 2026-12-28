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
import pickle
import re
import threading
import time
from collections import Counter
from collections.abc import MutableMapping
from contextlib import nullcontext
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np
import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

from monty_lang.envs.concept_bank_64 import CONCEPT_BANK_64
from monty_lang.envs.curriculum_500 import (
    _discover_cross_domain_links,
    _slugify,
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
from monty_lang.envs.sympy_verifier import (
    MECHANICAL_MATH_LAWS,
    PERTURBATION_DOWN_ROLE,
    PERTURBATION_UP_ROLE,
)
from monty_lang.learning.cognitive_roles import (
    UNIVERSAL_ROLES,
    UNIVERSAL_SOCRATIC_QUESTIONS,
    lead_fact_from_card,
    resolve_role_for_ltm,
)
from monty_lang.learning.knowledge_graph_lm import (
    ConnectedMontyBrain,
    verbalize_proof_with_broca,
)
from monty_lang.learning.relational_lm import RelationalMontyAgent
from monty_lang.learning.scalable_brain import (
    ScalableMontyAgent,
    ScalableMontyBrain,
    StoreCards,
    open_store_for,
)
from monty_lang.learning.sleep import SleepConsolidator
from monty_lang.learning.sparse_sdr_lm import (
    SparseSDRMontyAgent,
    SparseSDRRelationalLM,
)
from monty_lang.llm_bridge.client import LLMBridge, LocalGenerationUnavailableError
from monty_lang.llm_bridge.config import LLMBridgeConfig, is_local_backend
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
from monty_lang.storage.cortical_store import DB_NAME as STORE_DB_NAME

logger = logging.getLogger(__name__)

_ROLE_QUESTIONS: dict[str, str] = {
    "define": "What kind of object, mechanism, or concept is it fundamentally?",
    "parts": "What key components, parts, or internal structure make it up?",
    "cause": "What triggers, drives, or causes it to happen?",
    "effect": "What measurable effect, outcome, or function does it produce?",
    PERTURBATION_UP_ROLE: "What happens if you increase or scale up its key input?",
    PERTURBATION_DOWN_ROLE: "What happens if you reduce or halve its key input?",
    "boundary": "What physical or logical invariant strictly limits it?",
}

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
    if not search_root.exists():
        return []
    found: list[Path] = []
    for p in sorted(search_root.rglob("*.pkl")):
        name = p.name.lower()
        # Skip non-RelationalMontyAgent 3D stock checkpoints or motor-only checkpoints
        if "motor_solver" in name or "world_model" in name:
            continue
        found.append(p)
    found.extend(
        db.parent
        for db in search_root.rglob(STORE_DB_NAME)
        if db.parent.suffix not in (".partial", ".tmp")  # unfinished migrations and copies
    )
    # Prioritize scaled brains in runs/brains/ first
    found.sort(key=lambda p: (0 if "brains" in p.parts else 1, -p.stat().st_mtime))
    return [str(p) for p in found]


class IncompatibleBrainError(ValueError):
    """Raised when a saved brain's vectors live in a different embedding space."""


def _check_embedding_space(meta: dict[str, Any], cfg: LLMBridgeConfig, path: Path) -> None:
    """Refuse to mix local-encoder vectors with vectors from any other encoder."""
    saved = str(meta.get("backend") or "unknown")
    if not (cfg.is_local or is_local_backend(saved)):
        return
    saved_space = (saved, meta.get("embedding_model"))
    if saved_space != (cfg.backend, cfg.embedding_model):
        raise IncompatibleBrainError(
            f"Brain '{path}' was embedded with {saved_space[0]} ({saved_space[1]}), which is not "
            f"comparable with the active {cfg.backend} ({cfg.embedding_model}) encoder. "
            "Rebuild it with this backend or start fresh."
        )


class PlaygroundSession:
    """Thread-safe Glass-Box controller wrapping Monty's LTM, Sleep, and Motor Solver."""

    def __init__(
        self,
        bridge_cfg: LLMBridgeConfig,
        *,
        initial_brain: str | Path | None = None,
        runs_root: str | Path = Path("runs"),
        auto_load_understanding: bool = True,
    ) -> None:
        self._lock = threading.Lock()
        self.base_cfg = bridge_cfg
        self.runs_root = Path(runs_root)
        self.bridge = LLMBridge(bridge_cfg)
        self.raw_mode: bool = True  # Honest default: 0 LLM chat calls!
        self.llm_chat_calls: int = 0

        self.brain_path: str | None = None
        self.store: CorticalStore | None = None  # set while a store-backed brain is loaded
        self.agent: RelationalMontyAgent | SparseSDRMontyAgent = RelationalMontyAgent(
            self.bridge,
            num_lms=3,
            subspace_dim=min(192, bridge_cfg.embedding_dim),
            seed=42,
        )
        self.concept_cards: MutableMapping[str, dict[str, Any]] = {}
        self.dream_links: list[dict[str, Any]] = []
        self.motor_agent: MotorMathAgent | None = None
        self.audio_agent: DualModalityAudioTextAgent | None = None
        self.audio_concepts_meta: list[dict[str, str]] = [
            dict(c) for c in AUDIO_BENCHMARK_CONCEPTS
        ]
        self.kg_brain: ConnectedMontyBrain | None = None
        self.auto_load_understanding = auto_load_understanding
        self.understanding_summary: SwarmFusionSummary | None = None
        self.unified_chat: UnifiedMontyChat | None = None
        self.forager: ContinuousCuriosityForager | None = None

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

    def set_raw_mode(self, raw_mode: bool) -> dict[str, Any]:
        self.raw_mode = raw_mode or not self.voice_available
        return self.get_state()

    def _require_teacher_llm(self) -> None:
        if self.bridge.config.is_local:
            raise LocalGenerationUnavailableError(
                "Curiosity learning needs a teacher LLM, and the "
                f"'{self.bridge.config.backend}' backend is 100% offline. "
                "Teach Monty directly instead ('Remember that <concept> is ...')."
            )

    def _rebuild_bridge_for_dim(self, embedding_dim: int) -> None:
        if self.bridge.config.embedding_dim == embedding_dim:
            return
        self.bridge = LLMBridge(self.base_cfg.model_copy(update={"embedding_dim": embedding_dim}))

    def _hydrate_missing_cards(self) -> None:
        bank_by_name = {c.name: c for c in CONCEPT_BANK_64}
        for cid in self.agent.known_concepts:
            if cid in self.concept_cards:
                continue
            if cid in bank_by_name:
                c = bank_by_name[cid]
                self.concept_cards[cid] = {
                    "family": c.family,
                    "is_novel": c.family == "novel",
                    "facts": dict(c.train),
                }
            elif cid in MECHANICAL_MATH_LAWS:
                law = MECHANICAL_MATH_LAWS[cid]
                self.concept_cards[cid] = {
                    "family": f"sympy_{law.domain}",
                    "is_novel": False,
                    "equation": law.equation_str,
                    "facts": {
                        "define": law.initial_define,
                        PERTURBATION_UP_ROLE: law.true_perturbation,
                        "boundary": law.true_boundary,
                    },
                }
            else:
                if isinstance(self.agent, SparseSDRMontyAgent):
                    roles = self.agent.lms[0].concept_roles(cid)
                else:
                    g = self.agent.lms[0].ltm.get(cid)
                    roles = list(g.node_vecs.keys()) if g else []
                self.concept_cards[cid] = {
                    "family": "custom",
                    "is_novel": True,
                    "facts": {r: f"(Stored vector prototype for role '{r}')" for r in roles},
                }

    def _ensure_motor_agent(self) -> MotorMathAgent:
        if self.motor_agent is not None:
            return self.motor_agent
        # Try loading pre-saved vertex motor solver checkpoint if dim matches
        default_motor = self.runs_root / "vertex_motor_solve" / "motor_solver_brain.pkl"
        motor = MotorMathAgent(self.bridge, num_lms=3, seed=42)
        # Cached Vertex vectors are not comparable with a local encoder's.
        if default_motor.exists() and not self.bridge.config.is_local:
            try:
                with default_motor.open("rb") as f:
                    p = pickle.load(f)
                ltm0 = p["ltms"][0]
                first_g = next(iter(ltm0.values()))
                first_v = next(iter(first_g.node_vecs.values()))
                if first_v.shape[0] == motor.subspace_dim and len(p["ltms"]) == len(motor.agent.lms):
                    motor.agent.load(default_motor)
                    self.motor_agent = motor
                    return motor
            except (OSError, pickle.UnpicklingError, KeyError, StopIteration, ValueError) as exc:
                logger.warning("Could not load cached motor solver checkpoint: %s", exc)
        # Otherwise train quickly in-memory via trial-and-error SymPy walls!
        train_probs = build_training_problems()
        for _ in range(2):
            for prob in train_probs:
                motor.learn_from_episode(prob)
        SleepConsolidator().run_nrem(motor.agent, top_k_siblings=3, min_collision_sim=0.10)
        self.motor_agent = motor
        return motor

    def load_brain(self, path: str | Path) -> dict[str, Any]:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Brain checkpoint not found: {p}")
        if CorticalStore.is_store(p):
            return self._load_store(p)

        with p.open("rb") as f:
            payload = pickle.load(f)

        is_sparse = payload.get("format") == "sparse_sdr_v1"
        meta = payload.get("meta") or {}
        _check_embedding_space(meta, self.bridge.config, p)

        if is_sparse:
            embedding_dim = int(meta.get("embedding_dim", 256))
            subspace_dim = int(meta.get("subspace_dim", 128))
            num_lms = int(meta.get("num_lms", len(payload.get("lms") or [])))
            sdr_size = int(meta.get("sdr_size", 2048))
            sdr_k = int(meta.get("sdr_k", 24))
            candidate_k = int(meta.get("candidate_k", 256))
            seed = int(meta.get("seed", 42))

            self._rebuild_bridge_for_dim(embedding_dim)
            agent: RelationalMontyAgent | SparseSDRMontyAgent = SparseSDRMontyAgent(
                self.bridge,
                num_lms=num_lms,
                subspace_dim=subspace_dim,
                sdr_size=sdr_size,
                sdr_k=sdr_k,
                candidate_k=candidate_k,
                seed=seed,
            )
            agent.load(p)
        else:
            ltms = payload.get("ltms")
            if not isinstance(ltms, list) or not ltms:
                raise ValueError(
                    f"Unsupported checkpoint format (missing RelationalGraphLM 'ltms'): {p}"
                )

            num_lms = int(meta.get("num_lms", len(ltms)))
            seed = int(meta.get("seed", 42))

            # Infer subspace_dim & embedding_dim cleanly from stored vectors if meta absent
            inferred_sub = 48
            for g in ltms[0].values():
                if getattr(g, "node_vecs", None):
                    inferred_sub = int(next(iter(g.node_vecs.values())).shape[0])
                    break
            subspace_dim = int(meta.get("subspace_dim", inferred_sub))
            inferred_emb = 256 if subspace_dim > 64 else max(64, subspace_dim)
            embedding_dim = int(meta.get("embedding_dim", inferred_emb))

            self._rebuild_bridge_for_dim(embedding_dim)
            agent = RelationalMontyAgent(
                self.bridge, num_lms=num_lms, subspace_dim=subspace_dim, seed=seed
            )
            agent.load(p)

        self._close_store()
        self.agent = agent
        self.brain_path = str(p)
        self.concept_cards = dict(payload.get("concept_cards") or {})
        self._hydrate_missing_cards()

        # Load bundled dream links or discover them fast via BLAS (only for dense RelationalGraphLM)
        saved_links = payload.get("dream_links")
        if isinstance(saved_links, list) and saved_links:
            self.dream_links = saved_links
        elif isinstance(self.agent, RelationalMontyAgent):
            fam_map = {cid: m["family"] for cid, m in self.concept_cards.items()}
            self.dream_links = [
                asdict(d) for d in _discover_cross_domain_links(self.agent, fam_map, top_k=20)
            ]
        else:
            self.dream_links = []

        # Load bundled SymPy motor solver if present
        motor_payload = payload.get("motor_solver")
        if isinstance(motor_payload, dict) and motor_payload.get("ltms"):
            m_lms = int(motor_payload.get("num_lms", num_lms))
            m_seed = int(motor_payload.get("seed", seed))
            motor = MotorMathAgent(self.bridge, num_lms=m_lms, seed=m_seed)
            biases = motor_payload.get("role_mean_biases") or []
            planes = motor_payload.get("sibling_planes") or []
            for idx, (lm, ltm) in enumerate(zip(motor.agent.lms, motor_payload["ltms"], strict=True)):
                lm.ltm = ltm
                lm.role_mean_bias = biases[idx] if idx < len(biases) else {}
                lm.sibling_planes = planes[idx] if idx < len(planes) else {}
                lm.invalidate_blas_cache()
            self.motor_agent = motor
        else:
            self.motor_agent = None
        self.unified_chat = None

        self.reset_episode()
        return self.get_state()

    def _load_store(self, path: Path) -> dict[str, Any]:
        """Attach a store-backed brain. Its cards, graph, and vectors stay on disk."""
        if self.store is None or self.store.path.resolve() != path.resolve():
            try:
                dim = CorticalStore.read_encoder(path).embedding_dim
                cfg = self.base_cfg.model_copy(update={"embedding_dim": dim})
                store = open_store_for(cfg, path)
            except IncompatibleVectorSpaceError as exc:
                raise IncompatibleBrainError(f"Brain '{path}': {exc}") from exc
            self._close_store()
            self._rebuild_bridge_for_dim(dim)
            self.store = store
        self.agent = ScalableMontyAgent(self.store, self.bridge)
        self.brain_path = str(path)
        self.concept_cards = StoreCards(self.store)
        self.dream_links = json.loads(self.store.db.get_meta("dream_links", "[]") or "[]")
        self.motor_agent = None
        # The store holds this brain's own graph; demo knowledge is never written into it.
        self.kg_brain = ScalableMontyBrain(self.store, self.bridge)
        self.understanding_summary = None
        self.unified_chat = None
        return self.reset_episode()

    def _close_store(self) -> None:
        if self.store is not None:
            self.store.close()
            self.store = None
            self.kg_brain = None

    def close(self) -> None:
        """Release a store-backed brain so that other processes can open it."""
        self._close_store()

    def _require_in_memory_brain(self, feature: str) -> None:
        if self.store is not None:
            raise TypeError(
                f"{feature} copies the whole brain per worker and needs an in-memory .pkl brain, "
                "not a cortical store."
            )

    def reset_episode(self) -> dict[str, Any]:
        self.agent.start_episode(mode="eval")
        self.visited_roles = []
        self.clue_history = []
        self._agent_started = True
        return self.get_state()

    def _snapshot_telemetry(self) -> dict[str, Any]:
        snap = self.agent.inspect_hypotheses()
        ranked = sorted(snap.all_evidences.items(), key=lambda kv: kv[1], reverse=True)
        top_hypotheses = []
        for cid, ev in ranked[:8]:
            card = self.concept_cards.get(cid, {})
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
        for lm in self.agent.lms:
            ev_map = lm.evidence_map()
            votes = (
                lm.send_out_vote_named()
                if isinstance(lm, SparseSDRRelationalLM)
                else lm.send_out_vote()
            )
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
        next_role = self.agent.propose_next_role(
            list(UNIVERSAL_ROLES), set(self.visited_roles)
        )
        top_card = self.concept_cards.get(snap.top_concept, {}) if snap.top_concept else {}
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
        if isinstance(self.agent, SparseSDRMontyAgent):
            total_planes = sum(
                int(st.sib_counts.sum())
                for lm in self.agent.lms
                for st in lm._roles.values()
                if st.sib_counts is not None
            )
        else:
            total_planes = sum(
                len(planes)
                for lm in self.agent.lms
                for role_map in lm.sibling_planes.values()
                for planes in role_map.values()
            )
        if self.store is not None:
            novel_count = self.store.db.count("novel")
            domains = self.store.db.families()
        else:
            novel_count = sum(1 for m in self.concept_cards.values() if m.get("is_novel"))
            domains = sorted({m.get("family", "unknown") for m in self.concept_cards.values()})
        return {
            "brain_path": self.brain_path,
            "available_brains": _discover_brain_files(self.runs_root),
            "backend": self.bridge.config.backend,
            "embedding_model": self.bridge.config.embedding_model,
            "embedding_dim": self.bridge.config.embedding_dim,
            "subspace_dim": self.agent.lms[0].subspace_dim,
            "num_lms": len(self.agent.lms),
            "concepts_count": len(self.agent.known_concepts),
            "novel_count": novel_count,
            "domains": domains,
            "domains_count": len(domains),
            "sibling_planes": total_planes,
            "raw_mode": self.raw_mode,
            "voice_available": self.voice_available,
            "local_encoder": self._local_encoder_status(),
            "llm_chat_calls": self.llm_chat_calls,
            "clue_history": self.clue_history,
            "visited_roles": self.visited_roles,
            "telemetry": self._snapshot_telemetry(),
            "dream_links": self.dream_links[:16],
            "understanding_brain": {
                "enabled": self.auto_load_understanding,
                "loaded": self.understanding_summary is not None,
                "summary": (
                    self.understanding_summary.to_dict() if self.understanding_summary else None
                ),
            },
            "schemas_count": len(self.kg_brain.schemas) if self.kg_brain is not None else 0,
            "schemas": (
                [s.to_summary_dict() for s in self.kg_brain.schemas.values()]
                if self.kg_brain is not None
                else []
            ),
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
        self.agent.step_text(chosen_role, clean)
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

        self.agent.start_episode(mode="train", target_name=cid)
        for role, fact_text in clean_facts.items():
            self.agent.step_text(role, fact_text)
        # On a store-backed brain, the vectors and the card commit together or not at all.
        with self.store.transaction() if self.store is not None else nullcontext():
            self.agent.end_episode()
            self.concept_cards[cid] = {
                "family": _slugify(family) or "custom",
                "is_novel": bool(is_novel),
                "facts": clean_facts,
            }
        self.reset_episode()
        return {"concept_id": cid, "facts_learned": len(clean_facts), "state": self.get_state()}

    def poke_claim(self, *, concept_id: str, role: str, claim: str) -> dict[str, Any]:
        cid = concept_id.strip()
        if cid not in self.agent.known_concepts:
            raise ValueError(f"Concept '{cid}' is not in Monty's Long-Term Memory.")
        clean_claim = claim.strip()
        if not clean_claim:
            raise ValueError("Claim cannot be empty.")

        if isinstance(self.agent, SparseSDRMontyAgent):
            if isinstance(self.agent, ScalableMontyAgent):
                self.agent.page_in([cid])
            lm0 = self.agent.lms[0]
            avail_roles = lm0.concept_roles(cid)
            slot = role.strip()
            if self.store is not None and slot and slot != "auto":
                slot = resolve_role_for_ltm(slot, set(avail_roles))
            if not slot or slot == "auto":
                if PERTURBATION_UP_ROLE in avail_roles:
                    slot = PERTURBATION_UP_ROLE
                elif "define" in avail_roles:
                    slot = "define"
                elif avail_roles:
                    slot = avail_roles[0]
            if slot not in avail_roles:
                raise ValueError(
                    f"Concept '{cid}' has no stored memory in slot '{slot}'. Available slots: {avail_roles}"
                )
            vec = self.bridge.embed([clean_claim])[0]
            score = self.agent.score_claim(cid, slot, clean_claim, embedding=vec)
            pred_err = self.agent.prediction_error(cid, slot, clean_claim, embedding=vec)
            cid_int = lm0.name_to_id[cid]
            has_tactile_planes = bool(lm0.tactile_planes.get(cid_int, {}).get(slot))
            plane_margin: float | None = None
            if has_tactile_planes:
                signed_vals = []
                for lm in self.agent.lms:
                    _, bv, _ = lm._encode_one(vec, slot)
                    c_i = lm.name_to_id[cid]
                    for mid, normal in lm.tactile_planes.get(c_i, {}).get(slot, []):
                        signed_vals.append(float(np.dot(bv - mid, normal)))
                plane_margin = round(float(np.mean(signed_vals)), 4) if signed_vals else None
        else:
            g0 = self.agent.lms[0].ltm[cid]
            # Resolve smart default slot for SymPy laws vs standard concepts
            slot = role.strip()
            if not slot or slot == "auto":
                if PERTURBATION_UP_ROLE in g0.node_vecs:
                    slot = PERTURBATION_UP_ROLE
                elif "define" in g0.node_vecs:
                    slot = "define"
                else:
                    slot = next(iter(g0.node_vecs.keys()))

            if slot not in g0.node_vecs:
                raise ValueError(
                    f"Concept '{cid}' has no stored memory in slot '{slot}'. Available slots: {list(g0.node_vecs.keys())}"
                )

            vec = self.bridge.embed([clean_claim])[0]
            score = self.agent.score_claim(cid, slot, clean_claim, embedding=vec)
            pred_err = self.agent.prediction_error(cid, slot, clean_claim, embedding=vec)
            has_tactile_planes = bool(g0.tactile_planes.get(slot))

            # Evaluate tactile plane signed margin directly if learned (directional physics/math!)
            plane_margin = None
            if has_tactile_planes:
                signed_vals = []
                for lm in self.agent.lms:
                    _, bv, _ = lm._encode(vec, slot)
                    for mid, normal in lm.ltm[cid].tactile_planes.get(slot, []):
                        signed_vals.append(float(np.dot(bv - mid, normal)))
                plane_margin = round(float(np.mean(signed_vals)), 4) if signed_vals else None

        # Compare claim against stored fact baseline & tactile plane sign
        stored_fact = (self.concept_cards.get(cid, {}).get("facts") or {}).get(slot, "")
        if plane_margin is not None:
            verdict = "CONFIRMED" if plane_margin > 0.0 else "TACTILE_WALL_REJECTED"
            explanation = (
                f"Signed tactile plane projection = {plane_margin:+.4f} "
                f"({'on verified side' if plane_margin > 0 else 'crossed into rejected misconception wall'})."
            )
        else:
            # General concept slot: check similarity & surprise
            if pred_err <= 0.38 and score >= 2.2:
                verdict = "CONFIRMED"
                explanation = f"Low prediction error ({pred_err:.3f}) and strong LTM alignment (score={score:+.2f})."
            elif pred_err >= 0.55 or score < 1.2:
                verdict = "TACTILE_WALL_REJECTED"
                explanation = f"High surprise / prediction error ({pred_err:.3f}) against stored '{slot}' prototype (score={score:+.2f})."
            else:
                verdict = "UNCERTAIN"
                explanation = (
                    f"Ambiguous alignment (prediction error={pred_err:.3f}, score={score:+.2f}). "
                    "Use 'Teach Correction Wall' below to lock in a sharp directional boundary!"
                )

        return {
            "concept_id": cid,
            "role": slot,
            "claim": clean_claim,
            "score": round(float(score), 3),
            "prediction_error": round(float(pred_err), 4),
            "has_tactile_planes": has_tactile_planes,
            "tactile_plane_margin": plane_margin,
            "verdict": verdict,
            "explanation": explanation,
            "stored_fact": stored_fact,
        }

    def teach_correction_wall(
        self,
        *,
        concept_id: str,
        role: str,
        true_claim: str,
        false_claim: str,
    ) -> dict[str, Any]:
        cid = concept_id.strip()
        if cid not in self.agent.known_concepts:
            raise ValueError(f"Concept '{cid}' is not in LTM.")
        slot = role.strip() or "define"
        err = self.agent.refine_from_feedback(
            cid,
            slot,
            true_claim.strip(),
            accepted=False,
            rejected_text=false_claim.strip(),
        )
        card = self.concept_cards.setdefault(cid, {"family": "custom", "is_novel": True, "facts": {}})
        card.setdefault("facts", {})[slot] = true_claim.strip()
        return {
            "concept_id": cid,
            "role": slot,
            "pre_update_error": round(float(err), 4),
            "message": f"Recorded tactile surface normal separating true vs. rejected claim on '{cid}.{slot}'.",
        }

    def run_nrem_sleep(self) -> dict[str, Any]:
        t0 = time.perf_counter()
        if isinstance(self.agent, SparseSDRMontyAgent):
            n_centered, n_planes, _ = self.agent.run_sparse_nrem(
                top_k_siblings=1, neighbor_pool=96, min_collision_sim=0.35
            )
        else:
            consolidator = SleepConsolidator()
            n_centered, n_planes = consolidator.run_nrem(
                self.agent, top_k_siblings=2, min_collision_sim=0.30
            )
            fam_map = {cid: m["family"] for cid, m in self.concept_cards.items()}
            self.dream_links = [
                asdict(d) for d in _discover_cross_domain_links(self.agent, fam_map, top_k=24)
            ]
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        self.reset_episode()
        return {
            "roles_centered": n_centered,
            "sibling_planes_built": n_planes,
            "dream_links_found": len(self.dream_links),
            "elapsed_ms": elapsed_ms,
            "state": self.get_state(),
        }

    def save_fork(self, fork_name: str) -> dict[str, Any]:
        slug = _slugify(fork_name)
        if not slug:
            raise ValueError("Fork name cannot be empty.")
        out_path = self.runs_root / "brains" / f"{slug}.pkl"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if self.store is not None:
            # The live brain is already durable; a fork is an independent copy of it.
            copy = self.store.snapshot_to(out_path.with_suffix(""))
            return {"saved_path": str(copy), "state": self.get_state()}

        motor_payload = None
        if self.motor_agent is not None:
            motor_payload = {
                "ltms": [lm.ltm for lm in self.motor_agent.agent.lms],
                "role_mean_biases": [lm.role_mean_bias for lm in self.motor_agent.agent.lms],
                "sibling_planes": [lm.sibling_planes for lm in self.motor_agent.agent.lms],
                "subspace_dim": self.motor_agent.subspace_dim,
                "num_lms": len(self.motor_agent.agent.lms),
                "seed": self.motor_agent.seed,
            }

        if isinstance(self.agent, SparseSDRMontyAgent):
            lm_blobs = []
            for lm in self.agent.lms:
                roles_blob = {
                    r: {
                        "row_to_cid": st.row_to_cid,
                        "vectors": st.vectors,
                        "sdr_idx": st.sdr_idx,
                        "sib_midpoints": st.sib_midpoints,
                        "sib_normals": st.sib_normals,
                        "sib_counts": st.sib_counts,
                    }
                    for r, st in lm._roles.items()
                }
                lm_blobs.append(
                    {
                        "id_to_name": lm.id_to_name,
                        "roles": roles_blob,
                        "role_mean_bias": lm.role_mean_bias,
                        "edges": lm._edges,
                        "tactile_planes": lm.tactile_planes,
                        "boundary_vecs": lm.boundary_vecs,
                    }
                )
            payload: dict[str, Any] = {
                "format": "sparse_sdr_v1",
                "meta": {
                    "embedding_dim": self.bridge.config.embedding_dim,
                    "subspace_dim": self.agent.subspace_dim,
                    "num_lms": len(self.agent.lms),
                    "sdr_size": self.agent.sdr_size,
                    "sdr_k": self.agent.sdr_k,
                    "candidate_k": self.agent.candidate_k,
                    "seed": self.agent.seed,
                    "embedding_model": self.bridge.config.embedding_model,
                    "backend": self.bridge.config.backend,
                },
                "lms": lm_blobs,
                "concept_cards": self.concept_cards,
                "dream_links": self.dream_links,
                "motor_solver": motor_payload,
            }
        else:
            payload = {
                "ltms": [lm.ltm for lm in self.agent.lms],
                "role_mean_biases": [lm.role_mean_bias for lm in self.agent.lms],
                "sibling_planes": [lm.sibling_planes for lm in self.agent.lms],
                "meta": {
                    "embedding_dim": self.bridge.config.embedding_dim,
                    "subspace_dim": self.agent.lms[0].subspace_dim,
                    "num_lms": len(self.agent.lms),
                    "seed": 42,
                    "embedding_model": self.bridge.config.embedding_model,
                    "backend": self.bridge.config.backend,
                },
                "concept_cards": self.concept_cards,
                "dream_links": self.dream_links,
                "motor_solver": motor_payload,
            }
        with out_path.open("wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        self.brain_path = str(out_path)
        return {"saved_path": str(out_path), "state": self.get_state()}

    def search_concepts(
        self, *, query: str = "", family: str = "", novel_only: bool = False, limit: int = 80
    ) -> dict[str, Any]:
        q = query.strip().lower()
        fam = family.strip().lower()
        if self.store is not None:
            return self._search_store(q, "" if fam == "all" else fam, novel_only, limit)
        results = []
        is_sparse = isinstance(self.agent, SparseSDRMontyAgent)
        lm0 = self.agent.lms[0]
        for cid in sorted(self.agent.known_concepts):
            card = self.concept_cards.get(cid, {})
            c_fam = str(card.get("family", "unknown"))
            is_nov = bool(card.get("is_novel", False))
            if novel_only and not is_nov:
                continue
            if fam and fam != "all" and c_fam.lower() != fam:
                continue
            facts = card.get("facts") or {}
            blob = f"{cid} {c_fam} " + " ".join(facts.values())
            if q and q not in blob.lower():
                continue
            if is_sparse:
                assert isinstance(lm0, SparseSDRRelationalLM)
                roles = lm0.concept_roles(cid)
                c_int = lm0.name_to_id.get(cid, -1)
                t_cnt = sum(len(v) for v in lm0.tactile_planes.get(c_int, {}).values())
            else:
                g = lm0.ltm.get(cid)
                roles = list(g.node_vecs.keys()) if g else []
                t_cnt = sum(len(v) for v in g.tactile_planes.values()) if g else 0
            results.append(
                {
                    "concept_id": cid,
                    "family": c_fam,
                    "is_novel": is_nov,
                    "define": facts.get("define", ""),
                    "roles": roles,
                    "tactile_planes": t_cnt,
                }
            )
            if len(results) >= limit:
                break
        return {"total_matching": len(results), "concepts": results}

    def _search_store(
        self, query: str, family: str, novel_only: bool, limit: int
    ) -> dict[str, Any]:
        assert self.store is not None
        names = self.store.db.search_text(
            query, family=family, novel_only=novel_only, limit=limit
        )
        records = self.store.db.concepts(names)
        vectors = self.store.vectors_of(names)
        planes = Counter(
            cid for cid, lm, _, kind, _ in self.store.db.tactile_of(names)
            if lm == 0 and kind == "plane"
        )
        results = [
            {
                "concept_id": cid,
                "family": records[cid].family,
                "is_novel": records[cid].is_novel,
                "define": records[cid].description,
                "roles": list(vectors.get(cid, {})),
                "tactile_planes": planes[cid],
            }
            for cid in names
            if cid in records
        ]
        return {"total_matching": len(results), "concepts": results}

    def inspect_concept(self, concept_id: str) -> dict[str, Any]:
        cid = concept_id.strip()
        if cid not in self.agent.known_concepts:
            raise KeyError(f"Unknown concept '{cid}'")
        card = self.concept_cards.get(cid, {})
        neighbors = []

        if isinstance(self.agent, SparseSDRMontyAgent):
            if isinstance(self.agent, ScalableMontyAgent):
                self.agent.page_in([cid])
            lm0 = self.agent.lms[0]
            roles = lm0.concept_roles(cid)
            c_int = lm0.name_to_id[cid]
            t_planes = {
                r: len(v) for r, v in lm0.tactile_planes.get(c_int, {}).items() if v
            }
            b_walls = {
                r: len(v) for r, v in lm0.boundary_vecs.get(c_int, {}).items() if v
            }
            # Vectorized top-5 nearest neighbors in < 2 ms even at N=10,000+!
            store = lm0._roles.get("define")
            if self.store is not None:
                v_raw = self.store.vectors_of([cid])[cid].get("define")
                hits = self.store.search(v_raw, top_k=6) if v_raw is not None else []
                neighbors = [
                    {
                        "concept_id": h.concept_id,
                        "family": self.concept_cards.get(h.concept_id, {}).get("family", "unknown"),
                        "similarity": round(h.score, 3),
                    }
                    for h in hits
                    if h.concept_id != cid
                ][:5]
            elif store is not None and c_int in store.cid_to_row:
                row_self = store.cid_to_row[c_int]
                v_self = store.vectors[row_self]
                sims = store.vectors @ v_self
                sims[row_self] = -2.0
                top5 = np.argsort(sims)[::-1][:5]
                for r_idx in top5:
                    oid = lm0.id_to_name[store.row_to_cid[int(r_idx)]]
                    neighbors.append(
                        {
                            "concept_id": oid,
                            "family": self.concept_cards.get(oid, {}).get("family", "unknown"),
                            "similarity": round(float(sims[int(r_idx)]), 3),
                        }
                    )
        else:
            lm0 = self.agent.lms[0]
            g = lm0.ltm[cid]
            roles = list(g.node_vecs.keys())
            t_planes = {r: len(v) for r, v in g.tactile_planes.items() if v}
            b_walls = {r: len(v) for r, v in g.boundary_vecs.items() if v}
            v_self = g.node_vecs.get("define")
            if v_self is not None:
                sims_l = []
                for other_id, og in lm0.ltm.items():
                    if other_id == cid:
                        continue
                    ov = og.node_vecs.get("define")
                    if ov is not None:
                        sims_l.append((float(np.dot(v_self, ov)), other_id))
                sims_l.sort(reverse=True)
                for sim, oid in sims_l[:5]:
                    neighbors.append(
                        {
                            "concept_id": oid,
                            "family": self.concept_cards.get(oid, {}).get("family", "unknown"),
                            "similarity": round(sim, 3),
                        }
                    )

        return {
            "concept_id": cid,
            "family": card.get("family", "unknown"),
            "is_novel": bool(card.get("is_novel", False)),
            "equation": card.get("equation"),
            "facts": card.get("facts") or {},
            "roles": roles,
            "tactile_planes": t_planes,
            "boundary_walls": b_walls,
            "nearest_neighbors": neighbors,
        }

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
    def _ensure_kg_brain(self) -> ConnectedMontyBrain:
        if self.kg_brain is None:
            kg = self._load_vespera_brain()
            if self.auto_load_understanding:
                self._merge_understanding_brain(kg)
            self.kg_brain = kg
        return self.kg_brain

    def _merge_understanding_brain(self, kg: ConnectedMontyBrain) -> None:
        """Merge the swarm-fused understanding brain into ``kg`` without any network calls."""
        # Offline backends must share the session bridge: queries are embedded by it, so stored
        # vectors from any other encoder would be incomparable.
        is_offline = self.bridge.config.is_offline
        offline = (
            self.bridge
            if is_offline
            else LLMBridge(
                LLMBridgeConfig(backend="mock", embedding_dim=self.bridge.config.embedding_dim)
            )
        )
        understanding, summary = build_swarm_fused_understanding_brain(offline)
        # Entity names are already canonical, so exact IDs suffice. On a live backend the merge is
        # symbolic; the cortical columns are imprinted at the next explicit sleep.
        kg.merge_from(understanding, semantic_fusion=False, imprint_cortex=is_offline)
        if is_offline:
            kg.run_nrem_sleep()
        self.understanding_summary = summary

    def _load_vespera_brain(self) -> ConnectedMontyBrain:
        kg = ConnectedMontyBrain(
            self.bridge,
            num_lms=3,
            subspace_dim=min(192, self.bridge.config.embedding_dim),
            seed=42,
        )
        # Load pre-built Vespera connected brain if already saved on disk
        default_kg = self.runs_root / "vertex_multihop_eval" / "vespera_connected_brain.pkl"
        if default_kg.exists() and not self.bridge.config.is_local:
            try:
                kg.load(default_kg)
                return kg
            except (OSError, pickle.UnpicklingError, KeyError, ValueError) as exc:
                logger.warning("Could not load cached connected brain: %s", exc)
        # Otherwise seed cleanly with Vespera's 13 raw docs (gold causal triples, 0 LLM chat calls)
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
            kg.read_paragraph(doc.text, doc_id=doc.doc_id, hint_triples=hint, trust_hints=True)
        kg.run_nrem_sleep()
        return kg

    def get_kg_state(self) -> dict[str, Any]:
        kg = self._ensure_kg_brain()
        summary = kg.graph_summary()
        summary["sample_rumor"] = VESPERA_CONTRADICTION_RUMORS[0].text
        return summary

    def kg_read_paragraph(self, *, text: str, doc_id: str = "user_doc") -> dict[str, Any]:
        clean = text.strip()
        if not clean:
            raise ValueError("Paragraph text cannot be empty.")
        kg = self._ensure_kg_brain()
        out = kg.read_paragraph(clean, doc_id=doc_id.strip() or "user_doc")
        return {
            "outcome": asdict(out),
            "graph": kg.graph_summary(),
        }

    def kg_reason(
        self,
        *,
        start_clue: str,
        target_clue: str = "",
        use_broca: bool = False,
    ) -> dict[str, Any]:
        kg = self._ensure_kg_brain()
        if not target_clue.strip():
            # Open-ended forward spreading activation from start_clue!
            spread = kg.predict_downstream(start_clue.strip(), max_hops=5)
            return {"mode": "spreading_activation", "llm_chat_calls": 0, **spread}

        proof = kg.reason_multihop(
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
    def _explore_for_chat(self, *, topic: str, max_turns: int = 10) -> dict[str, Any]:
        """Run CuriosityExplorer directly into the live brain without resetting chat history."""
        kg = self._ensure_kg_brain()
        explorer = CuriosityExplorer(
            self.bridge,
            kg_brain=kg,
            main_agent=self.agent,
            concept_cards=self.concept_cards,
            seed=42,
        )
        rep = explorer.explore(topic, max_turns=max_turns)
        return rep.to_dict()

    def _ensure_unified_chat(self) -> UnifiedMontyChat:
        if self.unified_chat is not None:
            return self.unified_chat
        kg = self._ensure_kg_brain()
        self.unified_chat = UnifiedMontyChat(
            bridge=self.bridge,
            agent=self.agent,
            concept_cards=self.concept_cards,
            kg_brain=kg,
            solve_fn=self.solve_equation,
            poke_fn=self.poke_claim,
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
        self._require_teacher_llm()
        kg = self._ensure_kg_brain()
        explorer = CuriosityExplorer(
            self.bridge,
            kg_brain=kg,
            main_agent=self.agent,
            concept_cards=self.concept_cards,
            seed=42,
        )
        rep = explorer.explore(topic, max_turns=max_turns)
        # Keep unified chat bound to updated concepts/edges
        self.unified_chat = None
        return {
            "report": rep.to_dict(),
            "state": self.get_state(),
        }

    def run_hive_mind_merge(
        self,
        *,
        forks: list[dict[str, Any]],
        max_turns: int = 8,
        dynamic_stop: bool = True,
    ) -> dict[str, Any]:
        """Fork the live Sparse SDR brain against multiple LLMs in parallel and merge losslessly."""
        self._require_in_memory_brain("Hive-Mind merge")
        if not isinstance(self.agent, SparseSDRMontyAgent):
            raise TypeError(
                "Hive-Mind Sparse Merge requires a Sparse SDR brain (load monty_10k_real_brain.pkl)."
            )
        kg = self._ensure_kg_brain()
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
            base_agent=self.agent,
            base_kg=kg,
            concept_cards=self.concept_cards,
            assignments=assignments,
            max_workers=min(4, len(assignments)),
            run_post_merge_nrem=True,
        )
        self.unified_chat = None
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
        self._require_teacher_llm()
        self._require_in_memory_brain("The curiosity forager")
        kg = self._ensure_kg_brain()
        if self.forager is None or not self.forager.status.running:
            self.forager = ContinuousCuriosityForager(
                bridge=self.bridge,
                kg_brain=kg,
                main_agent=self.agent,
                concept_cards=self.concept_cards,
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
            tutor_models=tutor_models or [self.bridge.config.chat_model],
            autosave_kg_path=str(self.runs_root / "brains" / "monty_forager_kg_autosave.pkl"),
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
        if isinstance(self.agent, SparseSDRMontyAgent):
            return {
                "is_sparse_sdr": True,
                "xray": self.agent.get_cortical_xray(),
                "telemetry": self._snapshot_telemetry(),
            }
        return {
            "is_sparse_sdr": False,
            "xray": {
                "ablations": {
                    "lateral_voting": True,
                    "displacement_edges": True,
                    "nrem_planes": True,
                    "active_lm_mask": [True] * len(self.agent.lms),
                },
                "columns": [
                    {
                        "lm_id": lm.lm_id,
                        "active": True,
                        "total_concepts": len(lm.ltm),
                        "candidates_checked": len(lm.ltm),
                        "pruned_pct": 0.0,
                        "anatomy": [],
                    }
                    for lm in self.agent.lms
                ],
            },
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
        if isinstance(self.agent, SparseSDRMontyAgent):
            self.agent.set_tbp_ablations(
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
                    if parsed.path == "/api/xray":
                        self._send_json(session.get_cortical_xray())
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

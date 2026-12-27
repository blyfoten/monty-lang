"""2-Level Hierarchical Compositional Monty Stack.

Implements genuine cortical hierarchy (Thousand Brains Theory):
  - **Level 1 (Clause / Atomic Event Columns — ``RelationalMontyAgent``):**
    Recognizes atomic events/clauses from natural language text (with role
    binding, SDRs, and multi-column lateral voting).
  - **Level 2 (Story / Multi-Hop Causal Columns — ``RelationalMontyAgent``):**
    Receives **Level 1's inferred atomic event IDs** (encoded into a clean
    orthogonal symbol-space embedding weighted by Level-1 confidence) at causal
    discourse slots (``step_0``, ``step_1``, ``step_2``, ``step_3``) rather than
    raw text!
  - **Top-Down Prediction:** Given a partial story (steps ``0..k``), Level 2
    identifies the active multi-hop causal narrative and **predicts the next
    expected Level-1 event** (genuine causal anticipation, just like cortical
    top-down feedback in HTM/TBT!).
"""

from __future__ import annotations

import hashlib
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from monty_lang.learning.language_agent import HypothesisSnapshot
from monty_lang.learning.relational_lm import RelationalMontyAgent
from monty_lang.llm_bridge.client import LLMBridge


def _symbol_vector(symbol: str, dim: int, seed: int) -> npt.NDArray[np.float64]:
    """Deterministic unit vector representing a Level-1 discrete event/object ID."""
    digest = hashlib.blake2b(f"{seed}:l1_sym:{symbol}".encode(), digest_size=16).digest()
    sym_seed = int.from_bytes(digest[:8], "little")
    rng = np.random.default_rng(sym_seed)
    v = rng.standard_normal(dim).astype(np.float64)
    n = float(np.linalg.norm(v))
    return (v / n) if n > 1e-8 else v


@dataclass
class HierarchicalStepTrace:
    """Trace of one clause flowing upward Level 1 -> Level 2 + top-down prediction."""

    slot: str
    raw_text: str
    l1_predicted_event: str | None
    l1_margin: float
    l2_top_story: str | None
    l2_margin: float
    l2_predicted_next_event: str | None
    l2_evidences: dict[str, float] = field(default_factory=dict)


class HierarchicalMontyStack:
    """Two-level cortical hierarchy: Level-1 atomic events -> Level-2 causal narratives."""

    def __init__(
        self,
        bridge: LLMBridge,
        *,
        l1_num_lms: int = 3,
        l2_num_lms: int = 3,
        l2_symbol_dim: int = 64,
        seed: int = 42,
    ) -> None:
        self.bridge = bridge
        self.l2_symbol_dim = l2_symbol_dim
        self.seed = seed

        # Level 1: grounded linguistic event recognizer (consumes text embeddings)
        self.level1 = RelationalMontyAgent(
            bridge,
            num_lms=l1_num_lms,
            subspace_dim=min(48, bridge.config.embedding_dim),
            seed=seed,
        )

        # Level 2: compositional narrative/argument columns (consumes Level-1 CMP outputs!)
        self.level2 = RelationalMontyAgent(
            bridge,
            num_lms=l2_num_lms,
            subspace_dim=min(48, l2_symbol_dim),
            seed=seed + 701,
        )

        # Top-down generative lookup learned online during Level-2 training:
        # story_id -> {slot_name -> expected Level-1 event_id}
        self._story_event_slots: dict[str, dict[str, str]] = {}
        self._slot_order: dict[str, list[str]] = {}
        self._symbol_cache: dict[str, npt.NDArray[np.float64]] = {}

    def _encode_l1_output(
        self,
        l1_snap: HypothesisSnapshot,
        *,
        override_symbol: str | None = None,
    ) -> npt.NDArray[np.float64]:
        """Convert Level-1 belief state into a CMP-like vector for Level 2.

        During training with supervised atomic event labels, uses the ground-truth
        symbol; during inference, blends the top-2 Level-1 hypotheses weighted by
        softmax confidence (preserving uncertainty upward through the hierarchy!).
        """
        if override_symbol is not None:
            return self._get_symbol_vec(override_symbol)

        if not l1_snap.all_evidences:
            return np.zeros(self.l2_symbol_dim, dtype=np.float64)

        ranked = sorted(l1_snap.all_evidences.items(), key=lambda kv: kv[1], reverse=True)
        top_k = ranked[:2]
        scores = np.array([s for _, s in top_k], dtype=np.float64)
        # Sharpen softmax so clear Level-1 winners pass crisp symbols to Level 2
        scores = (scores - np.max(scores)) * 1.5
        weights = np.exp(scores)
        weights /= np.sum(weights)

        vec = np.zeros(self.l2_symbol_dim, dtype=np.float64)
        for (ev_id, _), w in zip(top_k, weights, strict=True):
            vec += float(w) * self._get_symbol_vec(ev_id)
        n = float(np.linalg.norm(vec))
        return (vec / n) if n > 1e-8 else vec

    def _get_symbol_vec(self, sym: str) -> npt.NDArray[np.float64]:
        vec = self._symbol_cache.get(sym)
        if vec is None:
            vec = _symbol_vector(sym, self.l2_symbol_dim, self.seed)
            self._symbol_cache[sym] = vec
        return vec

    # --- Level 1: Train & infer atomic events ---
    def train_atomic_event(
        self,
        event_id: str,
        role_texts: dict[str, str],
    ) -> None:
        """Teach Level 1 an atomic event/clause in 1 shot."""
        self.level1.start_episode(mode="train", target_name=event_id)
        for role, text in role_texts.items():
            self.level1.step_text(role, text)
        self.level1.end_episode()

    def infer_atomic_event(self, role_texts: dict[str, str]) -> HypothesisSnapshot:
        """Run Level 1 inference on an observed clause (returns winning event + margin)."""
        self.level1.start_episode(mode="eval")
        snap: HypothesisSnapshot | None = None
        for role, text in role_texts.items():
            snap = self.level1.step_text(role, text)
        assert snap is not None
        return snap

    # --- Level 2: Train & infer multi-hop compositional stories ---
    def train_story(
        self,
        story_id: str,
        ordered_events: list[tuple[str, str]],
    ) -> None:
        """Teach Level 2 a multi-hop compositional story over Level-1 event IDs.

        Args:
            story_id: Name of the composite narrative / causal chain.
            ordered_events: Sequence of ``(slot_name, l1_event_id)`` pairs,
                e.g. ``[("premise", "rate_hike"), ("mechanism", "collateral_call"), ...]``.
        """
        self.level2.start_episode(mode="train", target_name=story_id)
        slot_map: dict[str, str] = {}
        slots: list[str] = []
        for slot, ev_id in ordered_events:
            sym_vec = self._get_symbol_vec(ev_id)
            self.level2.step_text(slot, ev_id, embedding=sym_vec)
            slot_map[slot] = ev_id
            slots.append(slot)
        self.level2.end_episode()
        self._story_event_slots[story_id] = slot_map
        self._slot_order[story_id] = slots

    def predict_next_event(
        self,
        l2_snap: HypothesisSnapshot,
        current_slot: str,
    ) -> str | None:
        """Top-down prediction: given Level 2's leading story, anticipate the next Level-1 event."""
        if l2_snap.top_concept is None:
            return None
        slots = self._slot_order.get(l2_snap.top_concept, [])
        if current_slot not in slots:
            return None
        idx = slots.index(current_slot)
        if idx + 1 >= len(slots):
            return None
        next_slot = slots[idx + 1]
        return self._story_event_slots.get(l2_snap.top_concept, {}).get(next_slot)

    def infer_story_from_clauses(
        self,
        ordered_clauses: list[tuple[str, dict[str, str]]],
    ) -> tuple[HypothesisSnapshot, list[HierarchicalStepTrace]]:
        """Bottom-up + top-down inference across a multi-clause natural language story.

        For each clause:
          1. Level 1 parses the clause text -> infers atomic event hypothesis.
          2. Level 1 passes its soft symbol vector upward into Level 2 at ``slot``.
          3. Level 2 updates its compositional story belief & emits a top-down
             prediction for the *next* atomic event!
        """
        self.level2.start_episode(mode="eval")
        traces: list[HierarchicalStepTrace] = []
        l2_snap: HypothesisSnapshot | None = None

        for slot, role_texts in ordered_clauses:
            l1_snap = self.infer_atomic_event(role_texts)
            l1_cmp_vec = self._encode_l1_output(l1_snap)
            l2_snap = self.level2.step_text(
                slot,
                l1_snap.top_concept or "unknown",
                embedding=l1_cmp_vec,
            )
            pred_next = self.predict_next_event(l2_snap, slot)
            traces.append(
                HierarchicalStepTrace(
                    slot=slot,
                    raw_text=" | ".join(role_texts.values()),
                    l1_predicted_event=l1_snap.top_concept,
                    l1_margin=round(l1_snap.margin, 3),
                    l2_top_story=l2_snap.top_concept,
                    l2_margin=round(l2_snap.margin, 3),
                    l2_predicted_next_event=pred_next,
                    l2_evidences={k: round(v, 3) for k, v in l2_snap.all_evidences.items()},
                )
            )

        assert l2_snap is not None
        return l2_snap, traces

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        l1_path = out.with_suffix(".l1.pkl")
        l2_path = out.with_suffix(".l2.pkl")
        self.level1.save(l1_path)
        self.level2.save(l2_path)
        meta: dict[str, Any] = {
            "l1": l1_path.name,
            "l2": l2_path.name,
            "story_event_slots": self._story_event_slots,
            "slot_order": self._slot_order,
        }
        with out.open("wb") as f:
            pickle.dump(meta, f)
        return out

    def load(self, path: str | Path) -> None:
        p = Path(path)
        with p.open("rb") as f:
            meta = pickle.load(f)
        self.level1.load(p.parent / meta["l1"])
        self.level2.load(p.parent / meta["l2"])
        self._story_event_slots = meta.get("story_event_slots", {})
        self._slot_order = meta.get("slot_order", {})

"""Phase 1: Stage 5 Active-Inference Dialogue Policy, Homeostatic Drives & ActionModel Learning.

Replaces fixed ``if/else`` chat routing with an Active-Inference decision layer built
directly on Stage 5 :class:`ActionModelStore` and :class:`HypothesisBeam`:

1. **Belief State over Dialogue Frames** (``HypothesisBeam``, 16 bytes/record):
   Maintains a calibrated posterior over cognitive states (``CLEAR_MEMORY``,
   ``AMBIGUOUS_HYPOTHESES``, ``CONTRADICTION_DETECTED``, ``MULTIHOP_CHAIN_NEEDED``,
   ``UNKNOWN_OR_MISSING``, ``CONSOLIDATION_NEEDED``) with Shannon entropy ``H(H)``.
2. **Expected Information Gain / Cost Policy** (Stage 5 ``ActionModelStore``):
   Selects among dialogue actions (``ANSWER``, ``ASK_CLARIFICATION``,
   ``CHALLENGE_CONTRADICTION``, ``REASON_MULTI_HOP``, ``FORAGE``,
   ``SLEEP_CONSOLIDATE``, ``ABSTAIN``) by combining exact EIG, pragmatic expected
   value/risk, and homeostatic drive relief per unit action cost.
3. **Persistent Homeostatic Drives ("Old Brain"):**
   ``epistemic_pressure``, ``consolidation_pressure``, and ``coherence_tension``,
   persisted in ``CorticalStore`` metadata across sessions.
4. **Online Feedback Adaptation:**
   Updates empirical ``(frame, action) -> outcome`` counts and action reliabilities
   from user feedback (corrections, clarifications collapsing entropy, topic shifts)
   and recompiles/persists ``ActionModelStore`` natively in binary mmap tables.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import numpy as np

from monty_lang.learning.active_inference import _bits
from monty_lang.storage.action_models import (
    ACTION_FLAG_INTERACTIVE,
    ACTION_FLAG_INTERNAL,
    ACTION_FLAG_SENSORY,
    ActionModelStore,
    HypothesisBeam,
)

# Canonical dialogue belief frames (persisted in ActionModelStore.frame_names)
DIALOGUE_FRAMES: tuple[str, ...] = (
    "CLEAR_MEMORY",
    "AMBIGUOUS_HYPOTHESES",
    "CONTRADICTION_DETECTED",
    "MULTIHOP_CHAIN_NEEDED",
    "UNKNOWN_OR_MISSING",
    "CONSOLIDATION_NEEDED",
)
FRAME_TO_ID = {name: idx for idx, name in enumerate(DIALOGUE_FRAMES)}

# Canonical autonomous dialogue actions (persisted in ActionModelStore.action_names)
DialogueActionName = Literal[
    "ANSWER",
    "ASK_CLARIFICATION",
    "CHALLENGE_CONTRADICTION",
    "REASON_MULTI_HOP",
    "FORAGE",
    "SLEEP_CONSOLIDATE",
    "ABSTAIN",
]
DIALOGUE_ACTIONS: tuple[DialogueActionName, ...] = (
    "ANSWER",
    "ASK_CLARIFICATION",
    "CHALLENGE_CONTRADICTION",
    "REASON_MULTI_HOP",
    "FORAGE",
    "SLEEP_CONSOLIDATE",
    "ABSTAIN",
)
ACTION_TO_ID = {name: idx for idx, name in enumerate(DIALOGUE_ACTIONS)}

# Observable conversational outcomes (persisted in ActionModelStore.outcome_names)
DIALOGUE_OUTCOMES: tuple[str, ...] = (
    "RESOLVED",
    "ENTROPY_DROPPED",
    "USER_CORRECTED",
    "NO_PROGRESS",
    "EQUILIBRIUM_RESTORED",
)
OUTCOME_TO_ID = {name: idx for idx, name in enumerate(DIALOGUE_OUTCOMES)}

_DEFAULT_ACTION_COSTS: dict[int, float] = {
    ACTION_TO_ID["ANSWER"]: 1.00,
    ACTION_TO_ID["ASK_CLARIFICATION"]: 1.20,
    ACTION_TO_ID["CHALLENGE_CONTRADICTION"]: 1.10,
    ACTION_TO_ID["REASON_MULTI_HOP"]: 1.15,
    ACTION_TO_ID["FORAGE"]: 2.10,
    ACTION_TO_ID["SLEEP_CONSOLIDATE"]: 1.90,
    ACTION_TO_ID["ABSTAIN"]: 1.05,
}
_DEFAULT_ACTION_FLAGS: dict[int, int] = {
    ACTION_TO_ID["ANSWER"]: ACTION_FLAG_INTERACTIVE,
    ACTION_TO_ID["ASK_CLARIFICATION"]: ACTION_FLAG_INTERACTIVE,
    ACTION_TO_ID["CHALLENGE_CONTRADICTION"]: ACTION_FLAG_INTERACTIVE,
    ACTION_TO_ID["REASON_MULTI_HOP"]: ACTION_FLAG_INTERNAL,
    ACTION_TO_ID["FORAGE"]: ACTION_FLAG_SENSORY,
    ACTION_TO_ID["SLEEP_CONSOLIDATE"]: ACTION_FLAG_INTERNAL,
    ACTION_TO_ID["ABSTAIN"]: ACTION_FLAG_INTERACTIVE,
}

# Prior pseudo-counts encoding baseline physics of dialogue moves before online adaptation.
# Small counts (total ~10 per cell) so 3-10 real user feedback turns measurably shift policy!
def _default_prior_counts() -> dict[tuple[int, int], dict[int, int]]:
    R = OUTCOME_TO_ID["RESOLVED"]
    E = OUTCOME_TO_ID["ENTROPY_DROPPED"]
    C = OUTCOME_TO_ID["USER_CORRECTED"]
    N = OUTCOME_TO_ID["NO_PROGRESS"]
    Q = OUTCOME_TO_ID["EQUILIBRIUM_RESTORED"]

    F = FRAME_TO_ID
    A = ACTION_TO_ID
    return {
        # CLEAR_MEMORY: answering resolves cleanly; abstaining/asking wastes a turn
        (F["CLEAR_MEMORY"], A["ANSWER"]): {R: 9, C: 1},
        (F["CLEAR_MEMORY"], A["ASK_CLARIFICATION"]): {N: 7, E: 3},
        (F["CLEAR_MEMORY"], A["CHALLENGE_CONTRADICTION"]): {C: 6, N: 4},
        (F["CLEAR_MEMORY"], A["REASON_MULTI_HOP"]): {R: 4, N: 6},
        (F["CLEAR_MEMORY"], A["FORAGE"]): {N: 8, E: 2},
        (F["CLEAR_MEMORY"], A["SLEEP_CONSOLIDATE"]): {N: 8, Q: 2},
        (F["CLEAR_MEMORY"], A["ABSTAIN"]): {N: 8, R: 2},
        # AMBIGUOUS_HYPOTHESES: clarifying drops entropy; guessing risks user correction
        (F["AMBIGUOUS_HYPOTHESES"], A["ANSWER"]): {C: 6, R: 3, N: 1},
        (F["AMBIGUOUS_HYPOTHESES"], A["ASK_CLARIFICATION"]): {E: 8, R: 1, N: 1},
        (F["AMBIGUOUS_HYPOTHESES"], A["CHALLENGE_CONTRADICTION"]): {C: 5, N: 5},
        (F["AMBIGUOUS_HYPOTHESES"], A["REASON_MULTI_HOP"]): {E: 5, N: 5},
        (F["AMBIGUOUS_HYPOTHESES"], A["FORAGE"]): {E: 3, N: 7},
        (F["AMBIGUOUS_HYPOTHESES"], A["SLEEP_CONSOLIDATE"]): {N: 8, Q: 2},
        (F["AMBIGUOUS_HYPOTHESES"], A["ABSTAIN"]): {N: 6, R: 4},
        # CONTRADICTION_DETECTED: challenging restores coherence; naive answering fails
        (F["CONTRADICTION_DETECTED"], A["ANSWER"]): {C: 7, N: 2, R: 1},
        (F["CONTRADICTION_DETECTED"], A["ASK_CLARIFICATION"]): {E: 5, N: 5},
        (F["CONTRADICTION_DETECTED"], A["CHALLENGE_CONTRADICTION"]): {Q: 8, R: 1, C: 1},
        (F["CONTRADICTION_DETECTED"], A["REASON_MULTI_HOP"]): {E: 4, N: 6},
        (F["CONTRADICTION_DETECTED"], A["FORAGE"]): {N: 8, E: 2},
        (F["CONTRADICTION_DETECTED"], A["SLEEP_CONSOLIDATE"]): {Q: 3, N: 7},
        (F["CONTRADICTION_DETECTED"], A["ABSTAIN"]): {N: 7, Q: 3},
        # MULTIHOP_CHAIN_NEEDED: multi-hop reasoning resolves; 1-hop answering misses
        (F["MULTIHOP_CHAIN_NEEDED"], A["ANSWER"]): {C: 5, N: 4, R: 1},
        (F["MULTIHOP_CHAIN_NEEDED"], A["ASK_CLARIFICATION"]): {E: 4, N: 6},
        (F["MULTIHOP_CHAIN_NEEDED"], A["CHALLENGE_CONTRADICTION"]): {C: 5, N: 5},
        (F["MULTIHOP_CHAIN_NEEDED"], A["REASON_MULTI_HOP"]): {R: 8, E: 1, C: 1},
        (F["MULTIHOP_CHAIN_NEEDED"], A["FORAGE"]): {E: 3, N: 7},
        (F["MULTIHOP_CHAIN_NEEDED"], A["SLEEP_CONSOLIDATE"]): {N: 9, Q: 1},
        (F["MULTIHOP_CHAIN_NEEDED"], A["ABSTAIN"]): {N: 8, R: 2},
        # UNKNOWN_OR_MISSING: abstaining or foraging avoids hallucination; answering gets corrected
        (F["UNKNOWN_OR_MISSING"], A["ANSWER"]): {C: 8, N: 2},
        (F["UNKNOWN_OR_MISSING"], A["ASK_CLARIFICATION"]): {E: 3, N: 7},
        (F["UNKNOWN_OR_MISSING"], A["CHALLENGE_CONTRADICTION"]): {C: 6, N: 4},
        (F["UNKNOWN_OR_MISSING"], A["REASON_MULTI_HOP"]): {N: 9, E: 1},
        (F["UNKNOWN_OR_MISSING"], A["FORAGE"]): {E: 7, R: 2, N: 1},
        (F["UNKNOWN_OR_MISSING"], A["SLEEP_CONSOLIDATE"]): {N: 9, Q: 1},
        (F["UNKNOWN_OR_MISSING"], A["ABSTAIN"]): {R: 8, N: 2},
        # CONSOLIDATION_NEEDED: sleep restores equilibrium
        (F["CONSOLIDATION_NEEDED"], A["ANSWER"]): {N: 6, R: 3, C: 1},
        (F["CONSOLIDATION_NEEDED"], A["ASK_CLARIFICATION"]): {N: 8, E: 2},
        (F["CONSOLIDATION_NEEDED"], A["CHALLENGE_CONTRADICTION"]): {N: 9, C: 1},
        (F["CONSOLIDATION_NEEDED"], A["REASON_MULTI_HOP"]): {N: 8, R: 2},
        (F["CONSOLIDATION_NEEDED"], A["FORAGE"]): {N: 9, E: 1},
        (F["CONSOLIDATION_NEEDED"], A["SLEEP_CONSOLIDATE"]): {Q: 9, R: 1},
        (F["CONSOLIDATION_NEEDED"], A["ABSTAIN"]): {N: 8, Q: 2},
    }


@dataclass
class HomeostaticDrives:
    """Persistent 'old-brain' internal pressures in ``[0.0, 1.0]``."""

    epistemic_pressure: float = 0.0
    consolidation_pressure: float = 0.0
    coherence_tension: float = 0.0

    def clamp(self) -> None:
        self.epistemic_pressure = min(1.0, max(0.0, float(self.epistemic_pressure)))
        self.consolidation_pressure = min(1.0, max(0.0, float(self.consolidation_pressure)))
        self.coherence_tension = min(1.0, max(0.0, float(self.coherence_tension)))

    def on_surprise(self, amount: float = 0.22) -> None:
        self.epistemic_pressure += amount
        self.clamp()

    def on_novel_memory(self, amount: float = 0.22) -> None:
        self.consolidation_pressure += amount
        self.epistemic_pressure -= 0.12
        self.clamp()

    def on_contradiction(self, amount: float = 0.45) -> None:
        self.coherence_tension += amount
        self.clamp()

    def on_action_executed(self, action: DialogueActionName) -> None:
        if action == "SLEEP_CONSOLIDATE":
            self.consolidation_pressure = 0.0
            self.coherence_tension *= 0.5
        elif action == "CHALLENGE_CONTRADICTION":
            self.coherence_tension = max(0.0, self.coherence_tension - 0.45)
        elif action == "FORAGE":
            self.epistemic_pressure = max(0.0, self.epistemic_pressure - 0.40)
            self.consolidation_pressure += 0.12
        elif action == "ASK_CLARIFICATION":
            self.epistemic_pressure = max(0.0, self.epistemic_pressure - 0.15)
        elif action == "ANSWER":
            self.epistemic_pressure = max(0.0, self.epistemic_pressure - 0.05)
        self.clamp()

    def to_dict(self) -> dict[str, float]:
        return {
            "epistemic_pressure": round(self.epistemic_pressure, 4),
            "consolidation_pressure": round(self.consolidation_pressure, 4),
            "coherence_tension": round(self.coherence_tension, 4),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> HomeostaticDrives:
        if not data:
            return cls()
        d = cls(
            epistemic_pressure=float(data.get("epistemic_pressure", 0.0)),
            consolidation_pressure=float(data.get("consolidation_pressure", 0.0)),
            coherence_tension=float(data.get("coherence_tension", 0.0)),
        )
        d.clamp()
        return d


@dataclass
class TurnEvidenceSignals:
    """Structured belief signals gathered from Monty's memory organs before choosing a move."""

    clear_memory_score: float = 0.0  # strength of direct grounded answer (EventFrame / Typed / LTM / Set)
    ambiguity_score: float = 0.0  # strength of competing hypotheses / low margin
    contradiction_score: float = 0.0  # strength of conflict with stored polarity / tactile plane
    multihop_score: float = 0.0  # strength of multi-hop causal/relational reasoning need
    unknown_score: float = 0.0  # strength of missing concept / missing attribute / out-of-memory
    consolidation_score: float = 0.0  # explicit sleep signal or high consolidation urgency
    can_forage: bool = False  # True when an active curiosity/forage channel is available
    can_sleep: bool = True
    candidate_hypotheses: list[tuple[str, float]] = field(default_factory=list)


@dataclass
class PolicyDecision:
    """Full glass-box trace of one Active-Inference dialogue policy decision."""

    action: DialogueActionName
    top_frame: str
    entropy_bits: float
    posterior_by_frame: dict[str, float]
    eig_by_action: dict[str, float]
    utility_by_action: dict[str, float]
    reliability_by_action: dict[str, float]
    drives_before: dict[str, float]
    drives_after: dict[str, float]
    autonomous_drive_trigger: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ActiveDialoguePolicy:
    """Stage 5 Active-Inference dialogue controller backed by native mmap ActionModelStore."""

    _META_DRIVES_KEY = "dialogue_drives_v1"

    def __init__(
        self,
        *,
        action_models: ActionModelStore | None = None,
        drives: HomeostaticDrives | None = None,
        drives_enabled: bool = True,
        eig_weight: float = 1.25,
    ) -> None:
        self.drives = drives if drives is not None else HomeostaticDrives()
        self.drives_enabled = bool(drives_enabled)
        self.eig_weight = float(eig_weight)
        self.beam = HypothesisBeam(capacity=16, max_per_frame=4)

        self._counts: dict[tuple[int, int], dict[int, int]] = _default_prior_counts()
        self._costs: dict[int, float] = dict(_DEFAULT_ACTION_COSTS)
        self._reliabilities: dict[int, float] = {aid: 0.90 for aid in range(len(DIALOGUE_ACTIONS))}

        if action_models is not None and self._is_dialogue_store(action_models):
            self._hydrate_from_store(action_models)
        self.store: ActionModelStore = self._compile_store()

        # Last turn's chosen (frame_id, action_id, entropy) for online feedback learning
        self.last_frame_id: int | None = None
        self.last_action_id: int | None = None
        self.last_entropy_bits: float | None = None

    @staticmethod
    def _is_dialogue_store(am: ActionModelStore) -> bool:
        return (
            tuple(am.frame_names) == DIALOGUE_FRAMES
            and tuple(am.action_names) == DIALOGUE_ACTIONS
        )

    def _hydrate_from_store(self, am: ActionModelStore) -> None:
        """Restore empirical counts, costs, and reliabilities from persisted mmap ActionModelStore."""
        for fid in range(len(DIALOGUE_FRAMES)):
            for aid in range(len(DIALOGUE_ACTIONS)):
                rec = am.get_model(fid, aid)
                if rec is None:
                    continue
                self._costs[aid] = float(rec.cost)
                self._reliabilities[aid] = float(rec.reliability)
                cell: dict[int, int] = {}
                for out in rec.outcomes:
                    if out.outcome_name in OUTCOME_TO_ID and out.count > 0:
                        cell[OUTCOME_TO_ID[out.outcome_name]] = int(out.count)
                if cell:
                    self._counts[(fid, aid)] = cell

    def _compile_store(self) -> ActionModelStore:
        return ActionModelStore.compile_from_counts(
            frame_names=DIALOGUE_FRAMES,
            action_names=DIALOGUE_ACTIONS,
            outcome_names=DIALOGUE_OUTCOMES,
            counts=self._counts,
            action_costs=self._costs,
            action_reliabilities=self._reliabilities,
            action_flags=_DEFAULT_ACTION_FLAGS,
            smoothing=0.05,
        )

    def persist_to_cortical_store(self, cortical_store: Any) -> None:
        """Persist learned ActionModelStore & HomeostaticDrives natively into CorticalStore."""
        if getattr(cortical_store, "read_only", False):
            return
        cortical_store.set_action_models(self.store)
        cortical_store.set_meta(self._META_DRIVES_KEY, json.dumps(self.drives.to_dict()))

    @classmethod
    def from_cortical_store(
        cls,
        cortical_store: Any,
        *,
        drives_enabled: bool = True,
    ) -> ActiveDialoguePolicy:
        am = getattr(cortical_store, "action_models", None)
        raw_drives = cortical_store.get_meta(cls._META_DRIVES_KEY)
        drives = None
        if raw_drives:
            try:
                drives = HomeostaticDrives.from_dict(json.loads(raw_drives))
            except (ValueError, TypeError):
                drives = None
        return cls(
            action_models=am if isinstance(am, ActionModelStore) else None,
            drives=drives,
            drives_enabled=drives_enabled,
        )

    def _build_posterior(self, signals: TurnEvidenceSignals) -> tuple[np.ndarray, float]:
        """Load log-evidence into Stage 5 HypothesisBeam and return exact frame posterior + H(H)."""
        raw = np.array(
            [
                signals.clear_memory_score,
                signals.ambiguity_score,
                signals.contradiction_score,
                signals.multihop_score,
                signals.unknown_score,
                signals.consolidation_score,
            ],
            dtype=np.float64,
        )
        # Drive-modulated prior boost on homeostatic states (when drives_enabled=True)
        if self.drives_enabled:
            if self.drives.consolidation_pressure >= 0.72 and signals.can_sleep:
                raw[FRAME_TO_ID["CONSOLIDATION_NEEDED"]] += 3.2 * self.drives.consolidation_pressure
            if self.drives.coherence_tension >= 0.45 and signals.contradiction_score > 0.2:
                raw[FRAME_TO_ID["CONTRADICTION_DETECTED"]] += 1.2 * self.drives.coherence_tension

        # Temperature-calibrated log-weights loaded into Stage 5 HypothesisBeam:
        # beta=5.5 gives crisp low entropy (~0.25 bits) on single-signal turns while
        # preserving high entropy (>1.0 bits) whenever two competing frames are active.
        log_w = 5.5 * raw
        frames = np.arange(len(DIALOGUE_FRAMES), dtype=np.uint32)
        poses = np.zeros(len(DIALOGUE_FRAMES), dtype=np.uint32)
        self.beam.load(frames, poses, log_w.astype(np.float32))
        posterior = self.beam.frame_posterior(len(DIALOGUE_FRAMES))
        entropy = float(self.beam.frame_entropy(len(DIALOGUE_FRAMES)))
        return posterior, entropy

    def _drive_relief(self, action: DialogueActionName, signals: TurnEvidenceSignals) -> tuple[float, str]:
        """Compute expected homeostatic drive relief for ``action``."""
        if not self.drives_enabled:
            return 0.0, ""
        d = self.drives
        if action == "SLEEP_CONSOLIDATE" and signals.can_sleep and d.consolidation_pressure >= 0.65:
            return 2.4 * d.consolidation_pressure, "consolidation_pressure"
        if action == "CHALLENGE_CONTRADICTION" and signals.contradiction_score > 0.2 and d.coherence_tension >= 0.30:
            return 1.8 * d.coherence_tension, "coherence_tension"
        if action == "FORAGE" and signals.can_forage and signals.unknown_score > 0.3 and d.epistemic_pressure >= 0.45:
            return 1.9 * d.epistemic_pressure, "epistemic_pressure"
        if action == "ASK_CLARIFICATION" and signals.ambiguity_score > 0.2 and d.epistemic_pressure >= 0.25:
            return 0.6 * d.epistemic_pressure, "epistemic_pressure"
        return 0.0, ""

    def select_action(
        self,
        signals: TurnEvidenceSignals,
        *,
        allowed_actions: Sequence[DialogueActionName] | None = None,
        policy: Literal["eig", "random", "fixed"] = "eig",
        rng: np.random.Generator | None = None,
        apply_drives: bool = True,
    ) -> PolicyDecision:
        """Select the optimal dialogue action via Stage 5 EIG + Pragmatic Utility + Drives."""
        drives_before = self.drives.to_dict()
        posterior, entropy = self._build_posterior(signals)
        top_fid = int(np.argmax(posterior))
        top_frame = DIALOGUE_FRAMES[top_fid]

        # Vectorized Expected Information Gain from compiled ActionModelStore tensors:
        #   EIG(a) = H(sum_f p_f P(O | f, a)) - sum_f p_f H(P(O | f, a))
        prob_m = self.store.prob_matrix.astype(np.float64)  # (F, A, O)
        cond_h = self.store.cond_entropy_bits.astype(np.float64)  # (F, A)
        p_o_given_a = np.tensordot(posterior, prob_m, axes=(0, 0))  # (A, O)
        h_marginal = _bits(p_o_given_a)  # (A,)
        exp_cond_h = posterior @ cond_h  # (A,)
        eig = np.maximum(0.0, h_marginal - exp_cond_h)

        # Expected pragmatic value & risk from ActionModelStore outcome probabilities
        idx_r = OUTCOME_TO_ID["RESOLVED"]
        idx_e = OUTCOME_TO_ID["ENTROPY_DROPPED"]
        idx_c = OUTCOME_TO_ID["USER_CORRECTED"]
        idx_q = OUTCOME_TO_ID["EQUILIBRIUM_RESTORED"]

        feas = set(allowed_actions) if allowed_actions is not None else set(DIALOGUE_ACTIONS)
        if not signals.can_forage:
            feas.discard("FORAGE")
        if not signals.can_sleep:
            feas.discard("SLEEP_CONSOLIDATE")
        if signals.clear_memory_score <= 0.05 and signals.ambiguity_score <= 0.05 and signals.unknown_score >= 0.75:
            # Never pretend to answer if no memory hypothesis exists at all
            feas.discard("ANSWER")

        eig_map: dict[str, float] = {}
        util_map: dict[str, float] = {}
        rel_map: dict[str, float] = {}
        trigger_by_action: dict[str, str] = {}

        for aid, aname in enumerate(DIALOGUE_ACTIONS):
            eig_val = float(eig[aid])
            eig_map[aname] = round(eig_val, 4)
            rel = float(self.store.action_reliabilities[aid])
            rel_map[aname] = round(rel, 4)
            cost = max(0.1, float(self.store.action_costs[aid]))

            p_res = float(p_o_given_a[aid, idx_r])
            p_ent = float(p_o_given_a[aid, idx_e])
            p_cor = float(p_o_given_a[aid, idx_c])
            p_eq = float(p_o_given_a[aid, idx_q])

            pragmatic = rel * (1.50 * p_res + 1.05 * p_ent + 1.30 * p_eq) - (2.30 * p_cor)
            drive_bonus, trig = self._drive_relief(aname, signals)
            trigger_by_action[aname] = trig

            # Penalize premature ANSWER when hypothesis entropy is high
            entropy_risk = 0.65 * entropy if aname == "ANSWER" and entropy > 0.75 else 0.0
            util = (pragmatic + self.eig_weight * eig_val + drive_bonus) / cost - entropy_risk
            util_map[aname] = round(float(util), 4)

        feasible_list = [a for a in DIALOGUE_ACTIONS if a in feas] or ["ABSTAIN"]
        if policy == "random":
            gen = rng if rng is not None else np.random.default_rng(0)
            chosen = feasible_list[int(gen.integers(0, len(feasible_list)))]
        elif policy == "fixed":
            # Naive greedy baseline: always answers if any memory score > 0, else abstains
            chosen = "ANSWER" if ("ANSWER" in feasible_list and signals.clear_memory_score > 0.1) else "ABSTAIN"
        else:
            chosen = max(feasible_list, key=lambda a: util_map[a])

        if apply_drives:
            if top_frame == "UNKNOWN_OR_MISSING":
                self.drives.on_surprise(0.18)
            elif top_frame == "CONTRADICTION_DETECTED":
                self.drives.on_contradiction(0.35)
            self.drives.on_action_executed(chosen)

        self.last_frame_id = top_fid
        self.last_action_id = ACTION_TO_ID[chosen]
        self.last_entropy_bits = entropy

        return PolicyDecision(
            action=chosen,
            top_frame=top_frame,
            entropy_bits=round(entropy, 4),
            posterior_by_frame={DIALOGUE_FRAMES[i]: round(float(posterior[i]), 4) for i in range(len(DIALOGUE_FRAMES))},
            eig_by_action=eig_map,
            utility_by_action=util_map,
            reliability_by_action=rel_map,
            drives_before=drives_before,
            drives_after=self.drives.to_dict(),
            autonomous_drive_trigger=trigger_by_action.get(chosen, ""),
        )

    def record_feedback(
        self,
        outcome: Literal["RESOLVED", "ENTROPY_DROPPED", "USER_CORRECTED", "NO_PROGRESS", "EQUILIBRIUM_RESTORED"],
        *,
        frame_name: str | None = None,
        action_name: DialogueActionName | None = None,
        weight: int = 3,
    ) -> dict[str, Any]:
        """Update empirical ``ActionModelStore`` counts & reliability from live conversational feedback."""
        fid = FRAME_TO_ID.get(frame_name, self.last_frame_id)
        aid = ACTION_TO_ID.get(action_name, self.last_action_id)
        if fid is None or aid is None:
            return {"updated": False}
        oid = OUTCOME_TO_ID[outcome]

        cell = self._counts.setdefault((fid, aid), {})
        cell[oid] = cell.get(oid, 0) + max(1, int(weight))

        # Update action reliability via exponential moving average of empirical success
        cur_rel = self._reliabilities.get(aid, 0.90)
        if outcome == "USER_CORRECTED":
            self._reliabilities[aid] = max(0.20, cur_rel * 0.82)
            self.drives.on_contradiction(0.30)
        elif outcome == "NO_PROGRESS":
            self._reliabilities[aid] = max(0.35, cur_rel * 0.93)
        else:
            self._reliabilities[aid] = min(0.99, cur_rel + 0.06 * (1.0 - cur_rel))

        self.store = self._compile_store()
        return {
            "updated": True,
            "frame": DIALOGUE_FRAMES[fid],
            "action": DIALOGUE_ACTIONS[aid],
            "outcome": outcome,
            "new_reliability": round(self._reliabilities[aid], 4),
        }

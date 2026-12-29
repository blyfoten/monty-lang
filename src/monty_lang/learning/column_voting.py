"""Stage 5 Component C: 3-Column Calibrated Probabilistic Voting.

Implements Astra Section 7 (Multi-Column Voting):
  Three genuinely distinct cortical columns operating on different projections
  of the observation stream:
    1. LexicalSemanticColumn    (Word-SDR / sparse lexical overlap)
    2. ConstructionEventColumn  (Stage 3 role bindings & event-frame compatibility)
    3. EntityReferenceFrameColumn (Stage 4 entity-type & pose-conditioned compatibility)

  Calibrated logarithmic pooling (Astra 7.3):
    L(h) = b(h) + sum_c w_c * [log p_c(h) - log p_c^prior(h)]
  with:
    - Non-negative column weights w_c >= 0 fit on held-out episodes via log-loss
      minimization (0 LLMs).
    - Explicit separation of "column has evidence against H" vs "column did not
      evaluate H" (neutral vote = 0 contribution).
    - Extrinsic lateral messages (Astra 7.5) that tell each column what its peers
      jointly believe, excluding its own evidence.

Invariant: every column's evidence enters the pooled posterior exactly once, with
weight w_c, whatever the number of rounds. The columns are independent sources about
one shared hypothesis, so belief propagation between them has converged after one
exchange: a message contains only evidence that is already in the pool. Pooling a
column again after it has listened to its peers would count them twice, which merely
sharpens P to a power of P.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt


@dataclass(frozen=True, slots=True)
class MultiModalObservation:
    """Three distinct projections of one linguistic/perceptual input."""

    lexical_tokens: tuple[str, ...] = ()
    construction_roles: tuple[tuple[str, str], ...] = ()  # e.g. (("verb", "deposit"), ("obj", "money"), ("prep", "at"))
    entity_poses: tuple[tuple[str, str], ...] = ()  # e.g. (("agent_type", "person"), ("location_cue", "institution"))
    lexical_sdr: npt.NDArray[np.float32] | None = None


@dataclass(frozen=True, slots=True)
class ColumnVote:
    """Evidence reported by one cortical column over evaluated hypotheses."""

    column_name: str
    log_posteriors: dict[str, float]
    log_priors: dict[str, float]
    evaluated: frozenset[str]


@dataclass(frozen=True, slots=True)
class VotingEpisode:
    """One labeled episode for fitting or evaluating column weights (0 LLMs)."""

    observation: MultiModalObservation
    candidates: tuple[str, ...]
    gold_hypothesis: str


@dataclass(slots=True)
class VotingResult:
    predicted_hypothesis: str
    confidence: float
    posteriors: dict[str, float]
    log_scores: dict[str, float]
    column_votes: dict[str, ColumnVote] = field(default_factory=dict)
    rounds: int = 1
    # Column name -> what the other columns and the base prior say (log scores, own part excluded).
    lateral_messages: dict[str, dict[str, float]] = field(default_factory=dict)


class _BaseCountColumn:
    """Shared Laplace-smoothed log-likelihood & prior machinery (0 LLMs)."""

    name: str = "base"

    def __init__(self, *, smoothing: float = 0.25, min_coverage_to_evaluate: int = 1) -> None:
        self.smoothing = float(smoothing)
        self.min_coverage_to_evaluate = int(min_coverage_to_evaluate)
        self._hyp_counts: dict[str, int] = {}
        self._feat_counts: dict[str, dict[str, int]] = {}
        self._vocab: set[str] = set()
        self._total_episodes = 0

    def _extract_features(self, obs: MultiModalObservation) -> tuple[str, ...]:
        raise NotImplementedError

    def fit(self, episodes: Sequence[VotingEpisode]) -> None:
        self._hyp_counts.clear()
        self._feat_counts.clear()
        self._vocab.clear()
        self._total_episodes = 0
        for ep in episodes:
            h = ep.gold_hypothesis
            feats = self._extract_features(ep.observation)
            self._hyp_counts[h] = self._hyp_counts.get(h, 0) + 1
            self._total_episodes += 1
            bucket = self._feat_counts.setdefault(h, {})
            for f in feats:
                bucket[f] = bucket.get(f, 0) + 1
                self._vocab.add(f)

    def vote(
        self,
        obs: MultiModalObservation,
        candidates: Sequence[str],
    ) -> ColumnVote:
        feats = self._extract_features(obs)
        matched_feats = [f for f in feats if f in self._vocab]
        # If this column has no relevant sensory projection for the input, mark all unevaluated (neutral)
        if len(matched_feats) < self.min_coverage_to_evaluate:
            return ColumnVote(
                column_name=self.name,
                log_posteriors={},
                log_priors={},
                evaluated=frozenset(),
            )

        vocab_size = max(1, len(self._vocab))
        alpha = self.smoothing
        log_priors: dict[str, float] = {}
        log_post: dict[str, float] = {}
        evaluated: set[str] = set()

        total_cand = sum(self._hyp_counts.get(h, 0) for h in candidates) + alpha * len(candidates)
        for h in candidates:
            if h not in self._hyp_counts:
                # Column never observed hypothesis H -> did not evaluate H (neutral)
                continue
            evaluated.add(h)
            prior_p = (self._hyp_counts[h] + alpha) / max(total_cand, 1e-9)
            lp = math.log(max(prior_p, 1e-12))
            log_priors[h] = lp

            bucket = self._feat_counts.get(h, {})
            denom = sum(bucket.values()) + alpha * vocab_size
            ll = 0.0
            for f in matched_feats:
                ll += math.log((bucket.get(f, 0) + alpha) / denom)
            # Normalize by feature count^0.5 to prevent long inputs from saturating single-column logits
            scale = 1.0 / math.sqrt(max(1, len(matched_feats)))
            log_post[h] = lp + ll * scale

        if log_post:
            m = max(log_post.values())
            z = math.log(sum(math.exp(v - m) for v in log_post.values())) + m
            log_post = {h: v - z for h, v in log_post.items()}

        return ColumnVote(
            column_name=self.name,
            log_posteriors=log_post,
            log_priors=log_priors,
            evaluated=frozenset(evaluated),
        )


class LexicalSemanticColumn(_BaseCountColumn):
    """Column 1: Lexical-semantic projection (Word-SDR / sparse lexical features)."""

    name = "lexical_semantic"

    def _extract_features(self, obs: MultiModalObservation) -> tuple[str, ...]:
        return tuple(f"lex:{tok.lower()}" for tok in obs.lexical_tokens if tok)


class ConstructionEventColumn(_BaseCountColumn):
    """Column 2: Construction/event projection (Stage 3 role bindings & slot pairs)."""

    name = "construction_event"

    def _extract_features(self, obs: MultiModalObservation) -> tuple[str, ...]:
        return tuple(f"role:{r.lower()}={v.lower()}" for r, v in obs.construction_roles if r and v)


class EntityReferenceFrameColumn(_BaseCountColumn):
    """Column 3: Entity/reference-frame projection (Stage 4 entity-type & pose cues)."""

    name = "entity_frame"

    def _extract_features(self, obs: MultiModalObservation) -> tuple[str, ...]:
        return tuple(f"pose:{p.lower()}={v.lower()}" for p, v in obs.entity_poses if p and v)


class CalibratedColumnVoter:
    """Calibrated logarithmic pooling across 3 distinct cortical columns (Astra Section 7)."""

    def __init__(
        self,
        columns: Sequence[_BaseCountColumn] | None = None,
        *,
        weights: Sequence[float] | None = None,
        max_lateral_rounds: int = 2,
    ) -> None:
        self.columns: list[_BaseCountColumn] = list(
            columns
            if columns is not None
            else [
                LexicalSemanticColumn(),
                ConstructionEventColumn(),
                EntityReferenceFrameColumn(),
            ]
        )
        if weights is not None:
            self.weights = np.maximum(0.0, np.asarray(weights, dtype=np.float64))
        else:
            self.weights = np.ones(len(self.columns), dtype=np.float64)
        self.max_lateral_rounds = max(1, min(3, int(max_lateral_rounds)))
        self.base_log_prior: dict[str, float] = {}

    def fit_columns(self, train_episodes: Sequence[VotingEpisode]) -> None:
        """Fit each column independently on training episodes (0 LLMs)."""
        counts: dict[str, int] = {}
        for ep in train_episodes:
            counts[ep.gold_hypothesis] = counts.get(ep.gold_hypothesis, 0) + 1
        total = max(1, sum(counts.values()))
        self.base_log_prior = {h: math.log(c / total) for h, c in counts.items()}
        for col in self.columns:
            col.fit(train_episodes)

    def _column_delta(self, vote: ColumnVote, h: str) -> float:
        """Return [log p_c(h) - log p_c^prior(h)] if evaluated, else 0.0 (neutral)."""
        if h not in vote.evaluated:
            return 0.0
        return vote.log_posteriors[h] - vote.log_priors[h]

    def fit_weights(
        self,
        val_episodes: Sequence[VotingEpisode],
        *,
        l2_reg: float = 0.02,
        lr: float = 0.15,
        steps: int = 250,
    ) -> npt.NDArray[np.float64]:
        """Learn non-negative column weights w_c >= 0 on held-out episodes via log-loss minimization."""
        nc = len(self.columns)
        if not val_episodes or nc == 0:
            return self.weights.copy()

        # Precompute per-episode delta matrices D[i] of shape (num_candidates, nc)
        cached: list[tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], int]] = []
        for ep in val_episodes:
            cands = list(ep.candidates)
            if ep.gold_hypothesis not in cands:
                continue
            gold_idx = cands.index(ep.gold_hypothesis)
            votes = [col.vote(ep.observation, cands) for col in self.columns]
            base = np.array([self.base_log_prior.get(h, -math.log(len(cands))) for h in cands], dtype=np.float64)
            deltas = np.zeros((len(cands), nc), dtype=np.float64)
            for ci, v in enumerate(votes):
                for hi, h in enumerate(cands):
                    deltas[hi, ci] = self._column_delta(v, h)
            cached.append((base, deltas, gold_idx))

        if not cached:
            return self.weights.copy()

        w = np.ones(nc, dtype=np.float64)
        inv_n = 1.0 / len(cached)
        for _ in range(steps):
            grad = l2_reg * (w - 1.0)
            for base, deltas, gold_idx in cached:
                logits = base + deltas @ w
                logits -= float(np.max(logits))
                ex = np.exp(logits)
                probs = ex / float(np.sum(ex))
                # d/dw [-log p(gold)] = sum_h p(h) * delta(h) - delta(gold)
                grad += inv_n * (probs @ deltas - deltas[gold_idx])
            w = np.maximum(0.0, w - lr * grad)

        self.weights = w
        return self.weights.copy()

    def compute_extrinsic_message(
        self,
        votes: Sequence[ColumnVote],
        target_col_idx: int,
        candidates: Sequence[str],
    ) -> dict[str, float]:
        """Astra 7.5 extrinsic message excluding target column's own contribution."""
        msg: dict[str, float] = {}
        for h in candidates:
            score = self.base_log_prior.get(h, -math.log(max(1, len(candidates))))
            for ci, v in enumerate(votes):
                if ci == target_col_idx:
                    continue
                score += float(self.weights[ci]) * self._column_delta(v, h)
            msg[h] = score
        return msg

    def vote(
        self,
        obs: MultiModalObservation,
        candidates: Sequence[str],
        *,
        rounds: int | None = None,
    ) -> VotingResult:
        """Run calibrated log-pooling, with lateral messages from the second round on.

        Further rounds inform the columns, not the pool: the posterior is that of one round.
        """
        cands = list(candidates)
        if not cands:
            raise ValueError("candidates must be non-empty")

        n_rounds = min(self.max_lateral_rounds, max(1, rounds if rounds is not None else 1))
        votes = [col.vote(obs, cands) for col in self.columns]

        messages = {
            col.name: self.compute_extrinsic_message(votes, ci, cands)
            for ci, col in enumerate(self.columns)
        } if n_rounds > 1 else {}

        log_scores: dict[str, float] = {}
        for h in cands:
            score = self.base_log_prior.get(h, -math.log(len(cands)))
            for ci, v in enumerate(votes):
                score += float(self.weights[ci]) * self._column_delta(v, h)
            log_scores[h] = score

        m = max(log_scores.values())
        ex = {h: math.exp(v - m) for h, v in log_scores.items()}
        z = sum(ex.values())
        posteriors = {h: val / z for h, val in ex.items()}
        best_h = max(cands, key=lambda h: posteriors[h])
        return VotingResult(
            predicted_hypothesis=best_h,
            confidence=posteriors[best_h],
            posteriors=posteriors,
            log_scores=log_scores,
            column_votes={v.column_name: v for v in votes},
            rounds=n_rounds,
            lateral_messages=messages,
        )

    def vote_uncalibrated(
        self,
        obs: MultiModalObservation,
        candidates: Sequence[str],
    ) -> VotingResult:
        """Naive uncalibrated product baseline (does NOT subtract column priors, uniform weights)."""
        cands = list(candidates)
        votes = [col.vote(obs, cands) for col in self.columns]
        log_scores: dict[str, float] = {}
        for h in cands:
            score = 0.0
            for v in votes:
                if h in v.evaluated:
                    score += v.log_posteriors[h]
                else:
                    # Naive baseline treats missing column as negative penalty
                    score -= 2.0
            log_scores[h] = score

        m = max(log_scores.values())
        ex = {h: math.exp(v - m) for h, v in log_scores.items()}
        z = sum(ex.values())
        posteriors = {h: val / z for h, val in ex.items()}
        best_h = max(cands, key=lambda h: posteriors[h])
        return VotingResult(
            predicted_hypothesis=best_h,
            confidence=posteriors[best_h],
            posteriors=posteriors,
            log_scores=log_scores,
            column_votes={v.column_name: v for v in votes},
            rounds=1,
        )

    def vote_single_column(
        self,
        col_idx: int,
        obs: MultiModalObservation,
        candidates: Sequence[str],
    ) -> VotingResult:
        """Evaluate a single column in isolation (for ablation comparison)."""
        cands = list(candidates)
        v = self.columns[col_idx].vote(obs, cands)
        log_scores = {
            h: v.log_posteriors[h] if h in v.evaluated else -math.log(len(cands))
            for h in cands
        }
        m = max(log_scores.values())
        ex = {h: math.exp(val - m) for h, val in log_scores.items()}
        z = sum(ex.values())
        posteriors = {h: val / z for h, val in ex.items()}
        best_h = max(cands, key=lambda h: posteriors[h])
        return VotingResult(
            predicted_hypothesis=best_h,
            confidence=posteriors[best_h],
            posteriors=posteriors,
            log_scores=log_scores,
            column_votes={v.column_name: v},
            rounds=1,
        )

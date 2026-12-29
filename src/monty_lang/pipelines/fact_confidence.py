"""How far to trust a mined fact, estimated only from the corpus it was mined from.

Nothing here knows any relation, field, or category by name. Three signals are combined:

  A. Endpoint type consistency. Each relation's endpoints define a profile of the type features
     (categories, template types) they share more often than chance. A fact whose subject or object
     does not fit the profile is suspect.
  B. Structural reliability. How often mentions in some structural position (in parentheses, in a
     nested template, ...) misfit decides how much such a mention counts.
  C. Independent support. Sources that do not depend on each other are combined by noisy-OR.

What a wrong fact looks like is learned as well, without labels: facts whose subject or object is
swapped for a random one from the corpus are scored like real ones. Comparing real facts with these
turns a type score into a likelihood ratio, and a share of misfits into a share of errors.

The only free numbers are uninformative priors: one pseudo-observation of the background for type
profiles, and Beta(1, 1) for error rates. Without evidence these estimates are 0.5.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

from monty_lang.storage.evidence import (
    CATEGORY,
    CHANNELS,
    CONSTRUCTION,
    FLAG_INDUCED,
    FLAG_LOW_CONFIDENCE,
    FLAG_MULTI_CHANNEL,
    INFOBOX,
    QUAL_REVERSED_BRIDGE,
    QUALIFIER_NAMES,
    WIKILINK,
)

Ints = npt.NDArray[np.int64]
Floats = npt.NDArray[np.float64]
Mask = npt.NDArray[np.bool_]

_EPS = 1e-6
_NULL_FACTS = 50_000  # sample size; it only has to pin down three numbers


def logit(p: npt.ArrayLike) -> Floats:
    clipped = np.clip(np.asarray(p, dtype=np.float64), _EPS, 1.0 - _EPS)
    return np.log(clipped / (1.0 - clipped))


def sigmoid(x: npt.ArrayLike) -> Floats:
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float64)))


@dataclass(frozen=True)
class TypeFeatures:
    """Sparse binary matrix (concept x type feature) and how common each feature is."""

    offsets: Ints
    ids: Ints
    background: Floats

    @classmethod
    def build(cls, concepts: Ints, features: Ints, num_concepts: int) -> TypeFeatures:
        num_features = int(features.max()) + 1 if features.size else 0
        cells = np.unique(concepts * max(1, num_features) + features)
        concepts, features = np.divmod(cells, max(1, num_features))
        counts = np.bincount(concepts, minlength=num_concepts)
        typed = np.count_nonzero(counts)
        seen = np.bincount(features, minlength=num_features)
        return cls(
            np.concatenate([[0], np.cumsum(counts)]), features, (seen + 1.0) / (typed + 2.0)
        )

    def typed(self, concepts: Ints) -> Mask:
        """Which concepts have any type feature at all."""
        return self.offsets[concepts + 1] > self.offsets[concepts]

    def rows(self, concepts: Ints) -> tuple[Ints, Ints]:
        """``(position in concepts, feature)`` of every feature of ``concepts``."""
        starts = self.offsets[concepts]
        counts = self.offsets[concepts + 1] - starts
        owners = np.repeat(np.arange(concepts.size), counts)
        slots = np.repeat(starts - (np.cumsum(counts) - counts), counts) + np.arange(owners.size)
        return owners, self.ids[slots]


def _profile_fit(types: TypeFeatures, concepts: Ints, weights: Floats) -> Floats:
    """Probability that each concept is of a type that its fellow endpoints have.

    It may have the type most of them share. A feature then counts by ``p**2 * log(p / q)``: the
    chance that two endpoints share it, times its lift over the background ``q``. The mean
    log-likelihood ratio of having or lacking the features under these weights is 0 when the
    endpoints have nothing in common.

    Or it may belong to a smaller group that is still over-represented, such as the rivers in a
    relation that is mostly about towns. That is the mean lift of the features it does have; being
    no more common than chance says nothing here, so only the certainty beyond 0.5 is added.

    Every concept is judged by the others only (leave one out).
    """
    owners, features = types.rows(concepts)
    found, column = np.unique(features, return_inverse=True)
    q = types.background[found]
    mass, total = weights[owners], float(weights.sum())
    count = np.bincount(column, mass, minlength=found.size)

    def informative(p: Floats, chance: Floats) -> tuple[Floats, Floats]:
        lift = np.log(p / chance)
        return np.where(lift > 0.0, p * p * lift, 0.0), lift

    p = (count + q) / (total + 1.0)
    weight, _ = informative(p, q)
    lacking = weight * np.log((1.0 - p) / (1.0 - q))
    others = (np.maximum(count[column] - mass, 0.0) + q[column]) / (total - mass + 1.0)
    having_weight, lift = informative(others, q[column])

    def swap(everyone: Floats, instead: Floats) -> Floats:
        """Total over the profile, with ``instead`` for the features a concept does have."""
        return everyone.sum() + np.bincount(
            owners, instead - everyone[column], minlength=concepts.size
        )

    evidence, scale = swap(lacking, having_weight * lift), swap(weight, having_weight)
    common = sigmoid(np.divide(evidence, scale, out=np.zeros(concepts.size), where=scale > _EPS))

    seen, expected = others * (total - mass + 1.0) - q[column], (total - mass) * q[column]
    kin = np.bincount(owners, np.log((seen + 1.0) / (expected + 1.0)), minlength=concepts.size)
    group = sigmoid(kin / np.bincount(owners, minlength=concepts.size))
    return common + (1.0 - common) * np.maximum(0.0, 2.0 * group - 1.0)


def endpoint_fit(
    types: TypeFeatures, relation: Ints, concept: Ints, plain: Mask, real: Mask
) -> Floats:
    """Type fit in (0, 1) of the endpoint of every fact on one side; NaN for untyped concepts.

    ``plain`` marks facts with an unqualified mention. Only those teach what the relation is about,
    so that a remark that is always made in parentheses does not define its own type as normal.
    Facts that are not ``real`` are only judged.
    """
    span = int(concept.max()) + 1 if concept.size else 1
    pairs, member = np.unique(relation * span + concept, return_inverse=True)
    relations, concepts = np.divmod(pairs, span)
    trust = np.bincount(member, plain & real) / np.maximum(1, np.bincount(member, real))
    fit = np.full(pairs.size, np.nan)
    known = np.flatnonzero(types.typed(concepts))
    bounds = np.flatnonzero(np.diff(relations[known], prepend=-1, append=-1))
    for lo, hi in itertools.pairwise(bounds):
        rows = known[lo:hi]
        fit[rows] = _profile_fit(types, concepts[rows], trust[rows])
    return fit[member]


@dataclass
class Observations:
    """Columns of mentions, and the fact each one supports."""

    fact: Ints
    page: npt.NDArray[np.uint64]
    page_concept: Ints  # concept the page is about; -1 if unknown
    channel: Ints
    rank: Ints
    qualifiers: Ints


@dataclass
class FactScores:
    """One row per fact, plus the reliability of each mention and what was learned on the way."""

    confidence: Floats
    type_consistency: Floats
    independent_pages: Ints
    channel_mask: Ints
    flags: Ints
    mention_confidence: Floats
    reliability: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class _Null:
    """How the type consistency of real facts differs from that of randomly swapped ones."""

    misfit: float  # share of swapped facts that fit worse than an unknown type would
    slope: float
    offset: float

    @classmethod
    def learn(cls, real: Floats, swapped: Floats) -> _Null:
        """Logistic regression of real against swapped, both classes weighing the same."""
        if real.size == 0 or swapped.size == 0:
            return cls(0.0, 0.0, 0.0)
        x = logit(np.concatenate([real, swapped]))
        design = np.stack([x, np.ones(x.size)], axis=1)
        # Platt's targets: with few facts the classes must not look perfectly separable.
        sizes = np.repeat([real.size, swapped.size], [real.size, swapped.size])
        target = np.where(np.arange(x.size) < real.size, sizes + 1.0, 1.0) / (sizes + 2.0)
        weight = 1.0 / sizes
        beta = np.zeros(2)
        for _ in range(25):
            p = sigmoid(design @ beta)
            curvature = (design * (weight * p * (1.0 - p))[:, None]).T @ design
            step = np.linalg.solve(curvature + _EPS * np.eye(2), design.T @ (weight * (target - p)))
            beta += np.clip(step, -1.0, 1.0)
            if np.abs(step).max() < _EPS:
                break
        if beta[0] <= 0.0:  # types tell nothing apart here
            beta[:] = 0.0
        return cls(float(np.mean(swapped < 0.5)), float(beta[0]), float(beta[1]))

    def log_ratio(self, consistency: Floats) -> Floats:
        """Log-likelihood ratio of a real over a swapped fact."""
        return self.slope * logit(consistency) + self.offset

    def correct(self, misfits: npt.ArrayLike, trials: npt.ArrayLike) -> Floats:
        """Estimated share of correct facts among ``trials`` of which ``misfits`` fit badly.

        If all were wrong, ``trials * misfit`` of them would be expected to fit badly.
        """
        wrong = (np.asarray(misfits) + 1.0) / (np.asarray(trials) * self.misfit + 2.0)
        return 1.0 - np.minimum(wrong, 1.0 - _EPS)


def _structural_reliability(
    obs: Observations, known: Mask, misfit: Mask, null: _Null
) -> tuple[Floats, dict[str, float]]:
    """Reliability of each mention, from how often mentions in the same position misfit.

    A qualified position is never trusted more than an unqualified first mention of the same
    channel. A mention with several qualifiers is as reliable as the worst of them.
    """
    def rate(where: Mask) -> float:
        return float(null.correct(np.count_nonzero(misfit & where), np.count_nonzero(known & where)))

    out = np.full(obs.fact.size, 0.5)
    learned: dict[str, float] = {}
    for channel in np.unique(obs.channel).tolist():
        here = obs.channel == channel
        conditions = {
            name: here & (obs.qualifiers & bit > 0)
            for bit, name in QUALIFIER_NAMES.items() if bit != QUAL_REVERSED_BRIDGE
        }
        conditions["later_position"] = here & (obs.rank > 0)
        plain = here & ~np.logical_or.reduce(list(conditions.values()))
        base = learned[f"{CHANNELS[channel]}:primary"] = rate(plain)
        out[here] = base
        for name, where in conditions.items():
            if where.any():
                learned[f"{CHANNELS[channel]}:{name}"] = min(base, rate(where))
                out[where] = np.minimum(out[where], learned[f"{CHANNELS[channel]}:{name}"])
    return out, learned


def _consistency(
    types: TypeFeatures, src: Ints, rel: Ints, dst: Ints, plain: Mask
) -> tuple[Floats, Floats]:
    """Type consistency of every fact, and of a sample of facts with one end swapped at random.

    Both endpoints have to fit, so the worse one decides. NaN where neither has a known type.
    """
    n = src.size
    rng = np.random.default_rng(0)
    copied = rng.permutation(n)[:_NULL_FACTS]
    other = rng.choice(np.concatenate([src, dst]), copied.size)
    swap_source = rng.random(copied.size) < 0.5
    real = np.arange(n + copied.size) < n
    relation = np.concatenate([rel, rel[copied]])
    sources = np.concatenate([src, np.where(swap_source, other, src[copied])])
    targets = np.concatenate([dst, np.where(swap_source, dst[copied], other)])
    plain = np.concatenate([plain, plain[copied]])
    fit = np.fmin(
        endpoint_fit(types, relation, sources, plain, real),
        endpoint_fit(types, relation, targets, plain, real),
    )
    swapped = fit[n:]
    return fit[:n], swapped[~np.isnan(swapped)]


def score_facts(
    facts: npt.NDArray[Any],
    obs: Observations,
    types: TypeFeatures,
    links: dict[int, npt.NDArray[np.uint64]],
    induced: Mask,
    *,
    earlier_consistency: Floats | None = None,
) -> FactScores:
    """Score facts (rows with ``src_id``, ``rel_id``, ``dst_id``) from the mentions behind them.

    ``links`` maps a channel bit (``WIKILINK`` or ``CATEGORY``) to the sorted ``source << 32 |
    target`` keys of the untyped graph. ``induced`` marks facts of induced relations.
    ``earlier_consistency`` is used where no endpoint has a type now; NaN where there is none.
    """
    n = facts.size
    src, rel, dst = (facts[c].astype(np.int64) for c in ("src_id", "rel_id", "dst_id"))

    # A: types, for real facts and for swapped ones.
    unqualified = obs.qualifiers & ~QUAL_REVERSED_BRIDGE == 0
    plain = np.bincount(obs.fact, unqualified, minlength=n) > 0
    consistency, swapped = _consistency(types, src, rel, dst, plain)
    if earlier_consistency is not None:
        consistency = np.where(np.isnan(consistency), earlier_consistency, consistency)
    known = ~np.isnan(consistency)
    consistency = np.where(known, consistency, 0.5)
    null = _Null.learn(consistency[known], swapped)

    # Which channels agree, and which of them do so independently. An infobox link is itself a
    # wikilink of that page, so an untyped link only corroborates if it is on another page.
    mask = np.bitwise_or.reduceat(1 << obs.channel, _starts(obs.fact, n)) if n else src
    both = mask & (INFOBOX | CONSTRUCTION) == INFOBOX | CONSTRUCTION
    mask = mask.copy()
    linked = np.zeros(n, dtype=np.bool_)
    for a, b in ((src, dst), (dst, src)):
        on_own_page = np.bincount(
            obs.fact, (obs.page_concept == a[obs.fact]) | (obs.page_concept < 0), minlength=n
        ) > 0
        for bit in (WIKILINK, CATEGORY):
            present = _contains(links[bit], a.astype(np.uint64) << np.uint64(32) | b.astype(np.uint64))
            mask[present] |= bit
            linked |= present & ~on_own_page

    # B: how often mentions misfit, by position. Typed channels that agree vouch for each other.
    misfit = known & ~both & (consistency < 0.5)
    mention_confidence, learned = _structural_reliability(
        obs, known[obs.fact], misfit[obs.fact], null
    )

    # C: a page repeating itself in one channel is one source; its best mention counts.
    order = np.lexsort((-mention_confidence, obs.channel, obs.page, obs.fact))
    f, page, channel = obs.fact[order], obs.page[order], obs.channel[order]
    new_page = np.ones(f.size, dtype=np.bool_)
    new_page[1:] = (f[1:] != f[:-1]) | (page[1:] != page[:-1])
    source = new_page.copy()
    source[1:] |= channel[1:] != channel[:-1]
    pages = np.bincount(f[new_page], minlength=n)
    doubt = np.bincount(f, np.where(source, np.log1p(-mention_confidence[order]), 0.0), minlength=n)
    # An independent untyped link removes as many doubts as there are fewer misfits with one.
    if linked.any() and not linked.all():
        with_link, without = (
            (np.count_nonzero(misfit & where) + 1.0) / (np.count_nonzero(known & where) + 2.0)
            for where in (linked, ~linked)
        )
        learned["untyped_link"] = max(0.0, float(1.0 - with_link / without))
        doubt[linked] += min(0.0, float(np.log(with_link / without)))
    support = -np.expm1(doubt)

    # An induced relation is itself a hypothesis, believed as far as its endpoints share a type.
    if induced.any():
        coherence = null.correct(np.bincount(rel, misfit), np.bincount(rel, known))
        support = np.where(induced, support * coherence[rel], support)

    log_ratio = np.where(known, null.log_ratio(consistency), 0.0)
    confidence = np.round(sigmoid(logit(support) + log_ratio), 6)
    flags = (
        FLAG_LOW_CONFIDENCE * (confidence < 0.5)
        | FLAG_MULTI_CHANNEL * (both | linked)
        | FLAG_INDUCED * induced
    )
    return FactScores(
        confidence, consistency, pages, mask, flags.astype(np.int64), mention_confidence, learned
    )


def _starts(fact: Ints, n: int) -> Ints:
    """First row of every fact; rows must be sorted by fact and no fact may be empty."""
    starts = np.searchsorted(fact, np.arange(n))
    if np.any(np.diff(fact) < 0) or np.any(np.bincount(fact, minlength=n) == 0):
        raise ValueError("Mentions must be sorted by fact, with at least one each.")
    return starts


def _contains(keys: npt.NDArray[np.uint64], wanted: npt.NDArray[np.uint64]) -> Mask:
    if keys.size == 0:
        return np.zeros(wanted.size, dtype=np.bool_)
    at = np.minimum(np.searchsorted(keys, wanted), keys.size - 1)
    return keys[at] == wanted


__all__ = ["FactScores", "Observations", "TypeFeatures", "endpoint_fit", "score_facts"]

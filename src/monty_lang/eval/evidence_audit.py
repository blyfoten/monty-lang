"""Audit of the evidence layer: what people verified, kept apart from what is only computed.

Two kinds of numbers come out of here, and they never share a table or a JSON object:

  - ``[HUMAN-LABELED]``: precision measured on a stratified random sample that people labeled.
  - ``[PROXY]``: structural statistics of the whole store, such as agreement between channels.
    They need no labels, and they do not say how many facts are true.

Strata come from the store's own counts and scores. No relation, field, or entity is named.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from monty_lang.storage import CorticalStore
from monty_lang.storage.evidence import (
    CHANNELS,
    CONSTRUCTION,
    FLAG_INDUCED,
    FLAG_LOW_CONFIDENCE,
    FLAG_MULTI_CHANNEL,
    INFOBOX,
    EvidenceMention,
)

PROXY_NOTICE = (
    "[PROXY] Automatic structural/statistical proxy signals, NOT human-verified factual precision."
)
MONOTONICITY_NOTICE = (
    f"{PROXY_NOTICE} Confidence is itself computed from these signals, so positive correlations "
    "are expected by construction and are no independent validation."
)
HUMAN_NOTICE = "[HUMAN-LABELED] Computed only from facts that a person labeled."
NO_LABELS_NOTICE = (
    "[HUMAN-LABELED] No human labels were given, so factual precision has not been measured."
)

LABELS = ("correct", "incorrect", "ambiguous")
ERROR_CATEGORIES = {
    "subject_grounding": "The subject is not the thing that the text is about.",
    "object_grounding": "The object is not the thing that the text refers to.",
    "incidental_wikilink": "The object is merely linked nearby; the text does not relate the two.",
    "wrong_predicate": "The two are related, but not by this relation.",
    "wrong_direction": "The relation holds with subject and object swapped.",
    "qualifier_leak": "The object belongs to a remark or qualifier (a date, place, or role).",
    "other": "Anything else; please explain in `notes`.",
}

HIGH_CONFIDENCE, MEDIUM_CONFIDENCE = 0.70, 0.35
CONFIDENCE_BANDS = ("high", "medium", "low")
FREQUENCY_BANDS = ("head", "mid", "tail", "induced")
CHANNEL_STRATA = (*(f"{name}_only" for name in CHANNELS), "multi_channel", "no_channel")
_MULTI, _NONE = len(CHANNELS), len(CHANNELS) + 1
_FLAG_NAMES = {
    FLAG_LOW_CONFIDENCE: "low_confidence",
    FLAG_MULTI_CHANNEL: "multi_channel",
    FLAG_INDUCED: "induced",
}

Floats = npt.NDArray[np.float64]
Mask = npt.NDArray[np.bool_]


@dataclass(frozen=True, slots=True)
class AuditRow:
    """One sampled fact, its best mention, and three columns for a person to fill in."""

    sample_id: str
    stratum: str
    stratum_population: int
    stratum_sample_size: int
    subject: str
    relation: str
    object: str
    confidence: float
    type_consistency: float
    independent_pages: int
    mention_count: int
    channels: str
    flags: str
    is_induced: bool
    primary_channel: str
    relation_freq_band: str
    confidence_band: str
    page_id: int = 0
    revision_id: int = 0
    template_type: str = ""
    field_or_pattern: str = ""
    position_rank: int = 0
    qualifier_flags: str = ""
    span_start: int = 0
    span_end: int = 0
    snippet: str = ""
    human_label: str = ""
    error_category: str = ""
    notes: str = ""


HUMAN_COLUMNS = ("human_label", "error_category", "notes")


# -- strata ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Strata:
    """Stratum codes of every fact, one array per dimension."""

    channel: npt.NDArray[np.int64]
    frequency: npt.NDArray[np.int64]
    band: npt.NDArray[np.int64]
    confidence: Floats

    def members(self) -> dict[str, npt.NDArray[np.int64]]:
        """Fact rows of every non-empty stratum."""
        shape = (len(CHANNEL_STRATA), len(FREQUENCY_BANDS), len(CONFIDENCE_BANDS))
        codes = np.ravel_multi_index((self.channel, self.frequency, self.band), shape)
        found, sizes = np.unique(codes, return_counts=True)
        rows = np.split(np.argsort(codes, kind="stable"), np.cumsum(sizes)[:-1])
        return {
            "/".join((CHANNEL_STRATA[c], FREQUENCY_BANDS[f], CONFIDENCE_BANDS[b])): members
            for c, f, b, members in zip(*np.unravel_index(found, shape), rows, strict=False)
        }


def _facts(store: CorticalStore) -> npt.NDArray[Any]:
    evidence = store.evidence_store
    if evidence.num_facts == 0:
        raise ValueError(f"'{store.path}' has no evidence to audit.")
    return np.asarray(evidence.facts)


def _confidences(facts: npt.NDArray[Any]) -> Floats:
    # Stored as float32: rounding undoes 0.7 becoming 0.699999988 and missing its band.
    return np.round(facts["confidence"].astype(np.float64), 6)


def _stratify(store: CorticalStore) -> _Strata:
    """Classify all facts.

    Relations are ranked by their number of facts: the top tenth is the head, the bottom half the
    tail. Induced relations are hypotheses of the miner and form a band of their own.
    """
    facts = _facts(store)
    mask = facts["channel_mask"].astype(np.int64)
    bits = np.bitwise_count(mask)
    channel = np.where(bits == 1, np.bitwise_count(mask - 1), np.where(bits > 1, _MULTI, _NONE))

    relation = facts["rel_id"].astype(np.int64)
    counts = np.bincount(relation)
    by_miner = np.zeros(counts.size, dtype=np.bool_)
    for rid, info in store.typed_relations().items():
        if rid < counts.size:
            by_miner[rid] = info.get("source") == "induced"
    induced = (facts["flags"] & FLAG_INDUCED > 0) | by_miner[relation]
    counts = np.bincount(relation[~induced], minlength=counts.size)
    ranked = np.lexsort((np.arange(counts.size), -counts))[: np.count_nonzero(counts)]
    frequency_of = np.full(counts.size, FREQUENCY_BANDS.index("mid"))
    frequency_of[ranked[(ranked.size + 1) // 2 :]] = FREQUENCY_BANDS.index("tail")
    frequency_of[ranked[: (ranked.size + 9) // 10]] = FREQUENCY_BANDS.index("head")
    frequency = np.where(induced, FREQUENCY_BANDS.index("induced"), frequency_of[relation])

    confidence = _confidences(facts)
    band = np.where(confidence >= HIGH_CONFIDENCE, 0, np.where(confidence >= MEDIUM_CONFIDENCE, 1, 2))
    return _Strata(channel.astype(np.int64), frequency, band, confidence)


def stratum_populations(store: CorticalStore) -> dict[str, int]:
    """Number of facts in every non-empty stratum."""
    return {name: int(rows.size) for name, rows in _stratify(store).members().items()}


# -- sampling ----------------------------------------------------------------------------------


def _allocate(populations: npt.NDArray[np.int64], budget: int) -> npt.NDArray[np.int64]:
    """Half of the budget evenly over the strata, the rest in proportion to what is left of them."""
    budget = min(budget, int(populations.sum()))
    if budget < populations.size:  # not even one each: the largest strata come first
        out = np.zeros_like(populations)
        out[np.argsort(-populations, kind="stable")[:budget]] = 1
        return out
    out = np.minimum(populations, max(1, budget // (2 * populations.size)))
    left, room = budget - int(out.sum()), populations - out
    if left:
        # Integer arithmetic, so that a share never exceeds the room in its stratum.
        share, rest = np.divmod(room * left, room.sum())
        share[np.argsort(-rest, kind="stable")[: left - int(share.sum())]] += 1
        out += share
    return out


def sample_evidence_audit(
    store: CorticalStore, sample_size: int = 1500, seed: int = 42
) -> list[AuditRow]:
    """Draw a stratified random sample of facts for people to label.

    The rows come in random order, so labeling only the first few hundred still gives a random
    sample of every stratum reached.
    """
    if sample_size < 1:
        raise ValueError("sample_size must be at least 1.")
    facts, strata = _facts(store), _stratify(store)
    evidence, members = store.evidence_store, strata.members()
    rng = np.random.default_rng(seed)
    sizes = _allocate(np.array([m.size for m in members.values()]), sample_size)
    drawn = [
        (name, rows.size, int(take), int(at))
        for (name, rows), take in zip(members.items(), sizes, strict=True)
        for at in rng.choice(rows, take, replace=False)
    ]
    out = []
    for number, pick in enumerate(rng.permutation(len(drawn)).tolist(), 1):
        stratum, population, taken, at = drawn[pick]
        fact = facts[at]
        src, rel, dst = (int(fact[c]) for c in ("src_id", "rel_id", "dst_id"))
        frequency = FREQUENCY_BANDS[strata.frequency[at]]
        out.append(AuditRow(
            sample_id=f"aud_{number:04d}",
            stratum=stratum,
            stratum_population=population,
            stratum_sample_size=taken,
            subject=store.label_of(src) or f"#{src}",
            relation=store.typed_relation_label(rel) or f"#{rel}",
            object=store.label_of(dst) or f"#{dst}",
            confidence=float(strata.confidence[at]),
            type_consistency=round(float(fact["type_consistency"]), 6),
            independent_pages=int(fact["independent_pages"]),
            mention_count=int(fact["mention_count"]),
            channels=_names(int(fact["channel_mask"]), {1 << c: n for c, n in enumerate(CHANNELS)}),
            flags=_names(int(fact["flags"]), _FLAG_NAMES),
            is_induced=frequency == "induced",
            primary_channel=CHANNEL_STRATA[strata.channel[at]],
            relation_freq_band=frequency,
            confidence_band=CONFIDENCE_BANDS[strata.band[at]],
            **next(map(_provenance, evidence.mentions_of(src, rel, dst, limit=1)), {}),
        ))
    return out


def _names(bits: int, names: Mapping[int, str]) -> str:
    return "|".join(name for bit, name in names.items() if bits & bit)


def _provenance(mention: EvidenceMention) -> dict[str, Any]:
    return {
        "page_id": mention.page_id,
        "revision_id": mention.revision_id,
        "template_type": mention.template_type,
        "field_or_pattern": mention.field_or_pattern,
        "position_rank": mention.position_rank,
        "qualifier_flags": "|".join(mention.qualifiers),
        "span_start": mention.span_start,
        "span_end": mention.span_end,
        "snippet": mention.snippet,
    }


# -- files -------------------------------------------------------------------------------------

_COLUMNS = tuple(f.name for f in fields(AuditRow))
_PARSERS: dict[str, Callable[[Any], Any]] = {
    "str": lambda v: "" if v is None else str(v),
    "int": int,
    # Spreadsheets of many locales write decimal commas.
    "float": lambda v: float(str(v).replace(",", ".")),
    "bool": lambda v: str(v).strip().lower() in ("true", "1"),
}


def write_audit_csv(rows: Iterable[AuditRow], path: str | Path) -> None:
    with Path(path).open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, _COLUMNS)
        writer.writeheader()
        writer.writerows(map(asdict, rows))


def write_audit_jsonl(rows: Iterable[AuditRow], path: str | Path) -> None:
    with Path(path).open("w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(asdict(row), ensure_ascii=False) + "\n" for row in rows)


def _records(path: Path) -> list[dict[str, Any]]:
    """Raw records of a CSV or JSONL file; CSV may have been saved again by a spreadsheet."""
    with path.open(encoding="utf-8-sig", newline="") as fh:
        if path.suffix.lower() in (".jsonl", ".ndjson"):
            return [json.loads(line) for line in fh if line.strip()]
        header = fh.readline()
        fh.seek(0)
        return list(csv.DictReader(fh, delimiter=max(",;\t", key=header.count)))


def has_human_input(path: str | Path) -> bool:
    """Whether anybody has written anything into the review columns of a sample file."""
    return any(str(r.get(c) or "").strip() for r in _records(Path(path)) for c in HUMAN_COLUMNS)


def read_audit_rows(path: str | Path) -> list[AuditRow]:
    """All rows of a sample file, labeled or not."""
    rows = []
    for number, record in enumerate(_records(Path(path)), 1):
        try:
            rows.append(AuditRow(**{
                f.name: _PARSERS[str(f.type)](record[f.name]) for f in fields(AuditRow)
            }))
        except KeyError as exc:
            raise ValueError(f"'{path}' has no column {exc}.") from exc
        except (TypeError, ValueError) as exc:
            raise ValueError(f"'{path}', record {number}: {exc}") from exc
    return rows


def read_audit_labels(path: str | Path) -> list[AuditRow]:
    """The labeled rows of a CSV or JSONL file, validated and normalized."""
    return _labeled(read_audit_rows(path))


def _labeled(rows: Iterable[AuditRow]) -> list[AuditRow]:
    out: dict[str, AuditRow] = {}
    for row in rows:
        label, category = row.human_label.strip().lower(), row.error_category.strip().lower()
        if not label:
            continue
        if label not in LABELS:
            raise ValueError(
                f"{row.sample_id}: invalid human_label {row.human_label!r}; use one of {LABELS}."
            )
        if category and category not in ERROR_CATEGORIES:
            raise ValueError(
                f"{row.sample_id}: invalid error_category {row.error_category!r}; "
                f"use one of {tuple(ERROR_CATEGORIES)}."
            )
        if category and label == "correct":
            raise ValueError(f"{row.sample_id}: a correct fact cannot have an error_category.")
        if row.sample_id in out:
            raise ValueError(f"{row.sample_id}: labeled more than once.")
        out[row.sample_id] = replace(row, human_label=label, error_category=category)
    return list(out.values())


def write_labeling_guide(path: str | Path) -> None:
    categories = "\n".join(f"- `{name}`: {text}" for name, text in ERROR_CATEGORIES.items())
    Path(path).write_text(f"""# Labeling guide

Each row of `audit_sample.csv` claims that `subject` has the relation `relation` to `object`.
Judge whether the source says so.

1. Read `snippet`, the text that the fact was taken from. `field_or_pattern` is the infobox field
   or the words between the two links; `template_type` is the kind of infobox.
2. If that is not enough, open the page on the source wiki with `?curid=<page_id>`, or the exact
   version that was read with `?oldid=<revision_id>`.
3. Fill in `human_label`, and `error_category` if the fact is not correct. `notes` is free text.

Judge the claim, not the scores: try not to look at `confidence`, `type_consistency`, or `flags`
before deciding. The labels are there to test those numbers.

Rows are in random order. **Label from the top without skipping.** Any number of rows is useful,
and rows without a label are ignored. Picking only easy rows would bias the result.

## `human_label`

- `correct`: the source supports the claim, in this direction.
- `incorrect`: it does not.
- `ambiguous`: even the full page does not settle it, or the relation has no clear meaning.

An `induced:` relation is named after the words it was found with. Read it as those words.

## `error_category` (optional, only for `incorrect` and `ambiguous`)

{categories}

## Evaluating

Save the file as CSV (UTF-8) under a new name and run

    uv run --no-sync python scripts/audit_wikipedia_evidence.py --store <brain> \\
        --out-dir <this directory> --labels <labeled file> --evaluate-only
""", encoding="utf-8")


# -- statistics --------------------------------------------------------------------------------


def wilson_interval(share: float, n: float, z: float = 1.959963984540054) -> tuple[float, float]:
    """95% Wilson score interval of a share observed in ``n`` trials."""
    if n <= 0:
        raise ValueError("A Wilson interval needs at least one trial.")
    scale = 1.0 + z * z / n
    center = (share + z * z / (2.0 * n)) / scale
    half = z * np.sqrt(share * (1.0 - share) / n + z * z / (4.0 * n * n)) / scale
    return max(0.0, float(center - half)), min(1.0, float(center + half))


def _ranks(values: npt.ArrayLike) -> Floats:
    """Ranks from 1; ties share their mean rank."""
    _, member, counts = np.unique(np.asarray(values), return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts - 1) / 2.0)[member]


def spearman(a: npt.ArrayLike, b: npt.ArrayLike) -> float | None:
    """Rank correlation; ``None`` if either side is constant."""
    x, y = (r - r.mean() if r.size else r for r in (_ranks(a), _ranks(b)))
    scale = float(np.sqrt((x @ x) * (y @ y)))
    return float(x @ y) / scale if scale > 0.0 else None


def roc_auc(scores: npt.ArrayLike, positive: npt.ArrayLike) -> float | None:
    """Chance that a positive outranks a negative; ``None`` unless there are both."""
    truth = np.asarray(positive, dtype=np.bool_)
    n, m = int(np.count_nonzero(truth)), int(np.count_nonzero(~truth))
    if n == 0 or m == 0:
        return None
    return float((_ranks(scores)[truth].sum() - n * (n + 1) / 2.0) / (n * m))


# -- human labels ------------------------------------------------------------------------------


def _precision(label: npt.NDArray[np.str_], weight: Floats) -> dict[str, Any]:
    """Precision with ambiguous facts counted as not correct, and without them."""
    out: dict[str, Any] = {}
    for name, use in (
        ("strict", np.ones(label.size, dtype=np.bool_)),
        ("excluding_ambiguous", label != "ambiguous"),
    ):
        w = weight[use]
        if w.size == 0:
            out[name] = {"precision": None, "ci95": None, "labels": 0}
            continue
        share = float(w[label[use] == "correct"].sum() / w.sum())
        # Kish's effective sample size; equals the number of labels if all weigh the same.
        out[name] = {
            "precision": share,
            "ci95": list(wilson_interval(share, float(w.sum() ** 2 / (w @ w)))),
            "labels": int(w.size),
        }
    return out


def evaluate_human_labels(
    rows: Iterable[AuditRow], *, strata: Mapping[str, int] | None = None
) -> dict[str, Any] | None:
    """Precision and calibration from human labels; ``None`` if no row has one.

    ``strata`` gives the population of all strata, to report how much of it the labels cover. By
    default that is taken from ``rows``, so pass the unlabeled ones too.

    Every label stands for ``stratum_population / labels in that stratum`` facts, which undoes the
    uneven sampling (post-stratification). Strata without labels are not extrapolated to.
    """
    rows = list(rows)
    labeled = _labeled(rows)
    if not labeled:
        return None
    populations: dict[str, int] = {}
    for row in rows:
        if populations.setdefault(row.stratum, row.stratum_population) != row.stratum_population:
            raise ValueError(f"Stratum '{row.stratum}' has conflicting populations.")
    everything = {**populations, **(strata or {})}
    per_stratum = Counter(row.stratum for row in labeled)
    label = np.array([row.human_label for row in labeled])
    weight = np.array([populations[r.stratum] / per_stratum[r.stratum] for r in labeled])
    even = np.ones(label.size)

    def breakdown(value: Callable[[AuditRow], str], order: Sequence[str]) -> dict[str, Any]:
        found = np.array([value(row) for row in labeled])
        return {
            name: {
                "human_labels": int(np.count_nonzero(found == name)),
                "human_sample_precision": _precision(label[found == name], even[found == name]),
                "human_population_precision": _precision(label[found == name], weight[found == name]),
            }
            for name in order if np.any(found == name)
        }

    confidence = np.array([row.confidence for row in labeled])
    correct = label == "correct"
    band = np.array([row.confidence_band for row in labeled])
    calibration = {
        name: {
            "human_labels": int(here.sum()),
            "mean_confidence": float(confidence[here].mean()),
            "human_share_correct": float(correct[here].mean()),
        }
        for name in CONFIDENCE_BANDS if (here := band == name).any()
    }
    errors = Counter(row.error_category or "unspecified" for row in labeled if row.human_label != "correct")
    covered = sum(populations[name] for name in per_stratum)
    return {
        "notice": HUMAN_NOTICE,
        "human_label_counts": {name: int(np.count_nonzero(label == name)) for name in LABELS},
        "human_sample_precision": _precision(label, even),
        "human_population_precision": {
            **_precision(label, weight),
            "ci95_method": "Wilson interval at Kish's effective sample size (approximate)",
            "strata_labeled": len(per_stratum),
            "strata_total": len(everything),
            "fraction_of_strata_labeled": len(per_stratum) / len(everything),
            "population_covered": covered,
            "population_total": sum(everything.values()),
            "fraction_of_population_covered": covered / sum(everything.values()),
        },
        "human_breakdowns": {
            "primary_channel": breakdown(lambda r: r.primary_channel, CHANNEL_STRATA),
            "relation_freq_band": breakdown(lambda r: r.relation_freq_band, FREQUENCY_BANDS),
            "confidence_band": breakdown(lambda r: r.confidence_band, CONFIDENCE_BANDS),
            # A link in an infobox is also a wikilink of that page, so most facts have two channels
            # in their mask. The flag tells which of them are backed by independent ones.
            "independent_agreement": breakdown(
                lambda r: "yes" if "multi_channel" in r.flags.split("|") else "no", ("yes", "no")
            ),
        },
        "human_calibration": {
            "target": "human_label == 'correct', over the labeled rows without weights",
            "brier_score": float(np.mean((confidence - correct) ** 2)),
            "expected_calibration_error": sum(
                b["human_labels"] / label.size * abs(b["mean_confidence"] - b["human_share_correct"])
                for b in calibration.values()
            ),
            "roc_auc": roc_auc(confidence, correct),
            "spearman": spearman(confidence, correct),
            "confidence_bands": calibration,
        },
        "human_error_categories": {
            name: {"count": n, "percent": 100.0 * n / errors.total()}
            for name, n in errors.most_common()
        },
    }


# -- automatic proxies -------------------------------------------------------------------------


def _share(hit: Mask, among: Mask) -> dict[str, Any]:
    n, k = int(np.count_nonzero(among)), int(np.count_nonzero(hit & among))
    return {"facts": n, "matching": k, "fraction": k / n if n else None}


def compute_proxy_metrics(store: CorticalStore) -> dict[str, Any]:
    """Structural statistics over all facts. None of them is a measurement of precision."""
    facts, strata = _facts(store), _stratify(store)
    confidence, flags, mask = strata.confidence, facts["flags"], facts["channel_mask"]
    pages = facts["independent_pages"].astype(np.float64)
    fit = facts["type_consistency"].astype(np.float64)
    corroborated, agreeing = pages >= 2, flags & FLAG_MULTI_CHANNEL > 0
    infobox, construction = mask & INFOBOX > 0, mask & CONSTRUCTION > 0
    induced = strata.frequency == FREQUENCY_BANDS.index("induced")
    relations = np.unique(facts["rel_id"]).size
    induced_relations = np.unique(facts["rel_id"][induced]).size

    def grouped(metric: Callable[[Mask], dict[str, Any]]) -> dict[str, Any]:
        def by(codes: npt.NDArray[np.int64], names: Sequence[str]) -> dict[str, Any]:
            return {names[c]: metric(codes == c) for c in np.unique(codes).tolist()}

        return {
            "notice": PROXY_NOTICE,
            "overall": metric(np.ones(facts.size, dtype=np.bool_)),
            "by_confidence_band": by(strata.band, CONFIDENCE_BANDS),
            "by_primary_channel": by(strata.channel, CHANNEL_STRATA),
        }

    percentiles = (5, 10, 25, 50, 75, 90, 95)
    tenth = np.minimum((confidence * 10.0 + 1e-9).astype(np.int64), 9)
    return {
        "notice": PROXY_NOTICE,
        "proxy_overall": {
            "notice": PROXY_NOTICE,
            "facts": int(facts.size),
            "mentions": store.evidence_store.num_mentions,
            "relations": {
                "total": relations,
                "seed": relations - induced_relations,
                "induced": induced_relations,
            },
            "confidence_percentiles": {
                f"p{q}": float(v)
                for q, v in zip(percentiles, np.percentile(confidence, percentiles), strict=True)
            },
            "mean_confidence": float(confidence.mean()),
            "fraction_low_confidence": float(np.mean(flags & FLAG_LOW_CONFIDENCE > 0)),
            "confidence_histogram": np.bincount(tenth, minlength=10).tolist(),
        },
        "proxy_cross_channel_agreement": grouped(lambda g: {
            # The flag also counts a link or category on another page as independent.
            "infobox_backed_by_independent_channel": _share(agreeing, g & infobox),
            "construction_backed_by_infobox": _share(infobox, g & construction),
        }),
        "proxy_independent_pages": grouped(lambda g: {
            **_share(corroborated, g),
            "mean_independent_pages": float(pages[g].mean()),
        }),
        "proxy_type_consistency": grouped(lambda g: {
            **_share(fit >= 0.5, g),
            "mean": float(fit[g].mean()),
            "median": float(np.median(fit[g])),
        }),
        "proxy_confidence_monotonicity": {
            "notice": MONOTONICITY_NOTICE,
            "spearman_confidence_vs_independent_pages_ge_2": spearman(confidence, corroborated),
            "spearman_confidence_vs_multi_channel": spearman(confidence, agreeing),
            "spearman_confidence_vs_type_consistency": spearman(confidence, fit),
        },
    }


def probe_fact(
    store: CorticalStore, subject: str, relation: str, obj: str, *, mentions: int = 3
) -> dict[str, Any]:
    """What the store holds about one fact."""
    asked = {"notice": PROXY_NOTICE, "subject": subject, "relation": relation, "object": obj}
    found = store.evidence_of(subject, relation, obj, limit=mentions)
    if found is None:
        return {**asked, "found": False}
    summary, best = found
    return {
        **asked,
        "found": True,
        "confidence": round(summary.confidence, 6),
        "type_consistency": round(summary.type_consistency, 6),
        "independent_pages": summary.independent_pages,
        "mention_count": summary.mention_count,
        "channels": "|".join(summary.channels),
        "flags": _names(summary.flags, _FLAG_NAMES),
        "top_mentions": [{"channel": m.channel, **_provenance(m)} for m in best],
    }


# -- report ------------------------------------------------------------------------------------


def build_report(
    store: CorticalStore,
    *,
    labels: Iterable[AuditRow] | None = None,
    probes: Iterable[tuple[str, str, str]] = (),
) -> dict[str, Any]:
    """Everything known about the evidence; ``human_metrics`` is ``None`` without labels.

    ``labels`` are the rows of a sample file. They may come from another build of the brain, which
    ``human_labels_match_store`` then says; they still describe the brain they were sampled from.
    """
    rows = list(labels or ())
    strata = stratum_populations(store)
    matches = all(strata.get(row.stratum) == row.stratum_population for row in rows)
    human = evaluate_human_labels(rows, strata=strata if matches else None)
    return {
        "store": str(store.path),
        "proxy_metrics": compute_proxy_metrics(store),
        "human_metrics": human,
        "human_metrics_notice": HUMAN_NOTICE if human else NO_LABELS_NOTICE,
        "human_labels_match_store": matches if human else None,
        "stratum_populations": strata,
        "proxy_probes": [probe_fact(store, *probe) for probe in probes],
    }


def _show(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    if isinstance(value, int) and not isinstance(value, bool):
        return f"{value:,}"
    return str(value).replace("|", "\\|").replace("\n", " ")


def _table(header: Sequence[str], rows: Iterable[Sequence[Any]]) -> list[str]:
    return [
        "| " + " | ".join(header) + " |", "|" + " --- |" * len(header),
        *("| " + " | ".join(map(_show, row)) + " |" for row in rows), "",
    ]


def _flat(value: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """Nested dictionaries as one level with dotted keys."""
    out: dict[str, Any] = {}
    for key, item in value.items():
        if isinstance(item, Mapping):
            out |= _flat(item, f"{prefix}{key}.")
        elif key != "notice":
            out[prefix + key] = item
    return out


def _estimate(precision: Mapping[str, Any]) -> str:
    if precision["precision"] is None:
        return "n/a"
    low, high = precision["ci95"]
    return f"{precision['precision']:.3f} [{low:.3f}, {high:.3f}]"


def render_markdown(report: Mapping[str, Any]) -> str:
    """The report for people. Every section says which kind of number it holds."""
    out = ["# Evidence audit", "", f"Store: `{report['store']}`", ""]

    def section(title: str, notice: str) -> None:
        out.extend([f"## {title}", "", f"> {notice}", ""])

    human = report["human_metrics"]
    section("[HUMAN-LABELED] Precision", report["human_metrics_notice"])
    if human:
        if not report["human_labels_match_store"]:
            out.extend(["**These labels were sampled from another build of this brain.**", ""])
        coverage = human["human_population_precision"]
        out.extend(_table(
            ("[HUMAN-LABELED] precision, 95% CI", "ambiguous = not correct", "without ambiguous"),
            [
                (name, *(_estimate(human[key][k]) for k in ("strict", "excluding_ambiguous")))
                for name, key in (
                    ("labeled sample", "human_sample_precision"),
                    ("population estimate", "human_population_precision"),
                )
            ],
        ))
        out.append(
            f"The labels cover {coverage['strata_labeled']} of {coverage['strata_total']} strata, "
            f"which hold {coverage['fraction_of_population_covered']:.1%} of all facts. "
            "The population estimate is about those only.\n"
        )
        for name, groups in human["human_breakdowns"].items():
            out.extend(_table(
                (f"[HUMAN-LABELED] {name}", "labels", "sample precision", "population estimate"),
                [
                    (group, v["human_labels"], *(_estimate(v[k]["strict"]) for k in (
                        "human_sample_precision", "human_population_precision",
                    )))
                    for group, v in groups.items()
                ],
            ))
        out.extend(_table(
            ("[HUMAN-LABELED] calibration", "value"), _flat(human["human_calibration"]).items()
        ))
        out.extend(_table(
            ("[HUMAN-LABELED] error category", "count", "percent"),
            [(k, v["count"], v["percent"]) for k, v in human["human_error_categories"].items()],
        ))

    for key, title in (
        ("proxy_overall", "Overall"),
        ("proxy_cross_channel_agreement", "Independent cross-channel agreement"),
        ("proxy_independent_pages", "Independent-page corroboration"),
        ("proxy_type_consistency", "Endpoint type consistency"),
        ("proxy_confidence_monotonicity", "Confidence monotonicity"),
    ):
        part = report["proxy_metrics"][key]
        section(f"[PROXY] {title}", part["notice"])
        if "overall" not in part:
            out.extend(_table(("[PROXY] signal", "value"), _flat(part).items()))
            continue
        groups = {"overall": part["overall"], **part["by_confidence_band"], **part["by_primary_channel"]}
        columns = list(_flat(part["overall"]))
        out.extend(_table(
            ("[PROXY] group", *columns),
            [(name, *(_flat(group)[c] for c in columns)) for name, group in groups.items()],
        ))

    if report["proxy_probes"]:
        section("[PROXY] Probed facts", PROXY_NOTICE)
    for probe in report["proxy_probes"]:
        out.append(f"### `{probe['subject']}` : `{probe['relation']}` : `{probe['object']}`")
        out.append("")
        if not probe["found"]:
            out.extend(["Not in the store.", ""])
            continue
        shown = {k: v for k, v in _flat(probe).items() if k not in ("found", "top_mentions")}
        out.extend(_table(("[PROXY] signal", "value"), shown.items()))
        columns = ["channel", "page_id", "revision_id", "field_or_pattern", "qualifier_flags", "snippet"]
        out.extend(_table(
            columns, [[str(m[c]) for c in columns] for m in probe["top_mentions"]]
        ))

    section("Strata", "Number of facts per stratum (channel/relation frequency/confidence).")
    out.extend(_table(("stratum", "facts"), report["stratum_populations"].items()))
    return "\n".join(out).rstrip() + "\n"


__all__ = [
    "ERROR_CATEGORIES",
    "HUMAN_NOTICE",
    "LABELS",
    "NO_LABELS_NOTICE",
    "PROXY_NOTICE",
    "AuditRow",
    "build_report",
    "compute_proxy_metrics",
    "evaluate_human_labels",
    "has_human_input",
    "probe_fact",
    "read_audit_labels",
    "read_audit_rows",
    "render_markdown",
    "roc_auc",
    "sample_evidence_audit",
    "spearman",
    "stratum_populations",
    "wilson_interval",
    "write_audit_csv",
    "write_audit_jsonl",
    "write_labeling_guide",
]

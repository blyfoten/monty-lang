"""Audit sample, human-label precision, automatic proxies, and the two command-line scripts."""

from __future__ import annotations

import csv
import importlib.util
import json
import socket
from collections import Counter
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from monty_lang.eval.evidence_audit import (
    ERROR_CATEGORIES,
    NO_LABELS_NOTICE,
    PROXY_NOTICE,
    AuditRow,
    build_report,
    compute_proxy_metrics,
    evaluate_human_labels,
    read_audit_labels,
    read_audit_rows,
    render_markdown,
    roc_auc,
    sample_evidence_audit,
    spearman,
    stratum_populations,
    wilson_interval,
    write_audit_csv,
    write_audit_jsonl,
    write_labeling_guide,
)
from monty_lang.llm_bridge.config import LLMBridgeConfig
from monty_lang.pipelines.encoder_fit import fit_encoder
from monty_lang.storage import CorticalStore, EncoderMetadata, EvidenceStore
from monty_lang.storage.evidence import (
    CONSTRUCTION,
    FACT_DTYPE,
    FLAG_INDUCED,
    FLAG_LOW_CONFIDENCE,
    FLAG_MULTI_CHANNEL,
    INFOBOX,
    MENTION_DTYPE,
    QUAL_NESTED_TEMPLATE,
    QUAL_PARENTHETICAL,
    WIKILINK,
)

ENC = EncoderMetadata.from_bridge_config(LLMBridgeConfig(backend="local", embedding_dim=64))
WRITERS = {"csv": write_audit_csv, "jsonl": write_audit_jsonl}


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: Any, **_: Any) -> None:
        raise AssertionError(f"network access attempted: {args}")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)


def _script(name: str) -> ModuleType:
    path = Path(__file__).parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fill(store: CorticalStore, facts: list[tuple[str, float, float, int, int, int]]) -> None:
    """One fact per ``(relation, confidence, type consistency, pages, channel mask, flags)``."""
    table = np.zeros(len(facts), FACT_DTYPE)
    mentions = np.zeros(2 * len(facts), MENTION_DTYPE)
    owner = np.tile(np.arange(len(facts)), 2)
    for i, (relation, confidence, fit, pages, mask, flags) in enumerate(facts):
        rid = store.typed_relation_id(relation)
        if rid is None:
            source = "induced" if relation.startswith("induced:") else "infobox"
            rid = store.register_typed_relation(relation, source=source)
        store.upsert(f"s{i}")
        store.upsert(f"o{i}")
        table[i] = (
            store.id_of(f"s{i}"), rid, store.id_of(f"o{i}"), confidence, fit, pages, 0, mask, flags, 0, 0
        )
    mentions["page_id"], mentions["revision_id"] = 100 + np.arange(owner.size), 2**40
    mentions["extraction_confidence"] = np.repeat([0.9, 0.4], len(facts))
    mentions["qualifier_flags"] = QUAL_PARENTHETICAL | QUAL_NESTED_TEMPLATE
    mentions["span_start"], mentions["span_end"] = 3, 9
    mentions["snippet_id"] = owner
    snippets = [f'é "quoted", | [[o{i}]]\nnext' for i in range(len(facts))]
    store.set_evidence_store(EvidenceStore.build(table, mentions, owner, (["kind"], ["field"], snippets)))


@pytest.fixture
def path(tmp_path: Path) -> Path:
    return tmp_path / "brain"


@pytest.fixture
def store(path: Path) -> Iterator[CorticalStore]:
    with CorticalStore.create(path, ENC, durability="none") as opened:
        yield opened


@pytest.fixture
def mixed(store: CorticalStore) -> CorticalStore:
    """400 facts of 20 relations, a few big and many small, and one induced relation."""
    rng = np.random.default_rng(1)
    names = [f"rel_{chr(97 + min(int(r), 19))}" for r in rng.geometric(0.25, 380) - 1]
    names += ["induced:near_to"] * 20
    masks = [INFOBOX, CONSTRUCTION, INFOBOX | WIKILINK, INFOBOX | CONSTRUCTION]
    _fill(store, [
        (name, float(c), 0.5, 1, masks[m], FLAG_INDUCED if name.startswith("induced:") else 0)
        for name, c, m in zip(names, rng.random(400), rng.integers(0, 4, 400), strict=True)
    ])
    return store


# -- sampling ----------------------------------------------------------------------------------


def test_sample_is_seeded_and_covers_every_stratum(mixed: CorticalStore) -> None:
    rows = sample_evidence_audit(mixed, 150, seed=42)
    assert rows == sample_evidence_audit(mixed, 150, seed=42)
    assert [r.subject for r in rows] != [r.subject for r in sample_evidence_audit(mixed, 150, seed=43)]
    assert len(rows) == 150 == len({r.subject for r in rows})
    assert [r.sample_id for r in rows[:2]] == ["aud_0001", "aud_0002"]
    populations = stratum_populations(mixed)
    assert sum(populations.values()) == 400
    assert Counter(r.stratum for r in rows) == {r.stratum: r.stratum_sample_size for r in rows}
    assert {r.stratum: r.stratum_population for r in rows} == populations
    assert all(r.stratum_sample_size <= r.stratum_population for r in rows)
    assert all(r.stratum == f"{r.primary_channel}/{r.relation_freq_band}/{r.confidence_band}" for r in rows)
    assert {r.relation_freq_band for r in rows} == {"head", "mid", "tail", "induced"}
    # Rows are shuffled, so that a prefix is not a single stratum.
    assert len({r.stratum for r in rows[:20]}) > 5


@pytest.mark.parametrize("size", [1, 5, 399, 400, 5000])
def test_sample_size_is_exact_up_to_the_population(mixed: CorticalStore, size: int) -> None:
    rows = sample_evidence_audit(mixed, size)
    assert len(rows) == len({r.subject for r in rows}) == min(size, 400)


def test_strata_and_provenance(store: CorticalStore) -> None:
    plan = [("rel_a", 6), ("rel_b", 3), ("rel_c", 2), ("rel_d", 1), ("induced:near_to", 30)]
    facts = [(name, 0.7, 0.5, 1, INFOBOX, 0) for name, n in plan for _ in range(n)]
    facts[0] = ("rel_a", 0.35, 0.25, 2, INFOBOX | CONSTRUCTION, FLAG_MULTI_CHANNEL | FLAG_LOW_CONFIDENCE)
    facts[1] = ("rel_a", 0.349, 0.5, 1, CONSTRUCTION, 0)
    _fill(store, facts)
    rows = {r.subject: r for r in sample_evidence_audit(store, 1000)}
    assert {r.relation: r.relation_freq_band for r in rows.values()} == {
        "rel_a": "head", "rel_b": "mid", "rel_c": "tail", "rel_d": "tail", "induced:near_to": "induced",
    }
    assert {r.relation for r in rows.values() if r.is_induced} == {"induced:near_to"}
    assert rows["s0"].stratum == "multi_channel/head/medium"
    assert rows["s1"].stratum == "construction_only/head/low"
    assert (rows["s2"].stratum, rows["s2"].confidence) == ("infobox_only/head/high", 0.7)
    row = rows["s0"]
    assert (row.object, row.channels, row.flags) == ("o0", "infobox|construction", "low_confidence|multi_channel")
    assert (row.independent_pages, row.mention_count, row.type_consistency) == (2, 2, 0.25)
    assert (row.page_id, row.revision_id, row.span_start, row.span_end) == (100, 2**40, 3, 9)
    assert (row.template_type, row.field_or_pattern) == ("kind", "field")
    assert row.qualifier_flags == "parenthetical|nested_template"
    assert row.snippet == 'é "quoted", | [[o0]]\nnext'
    assert (row.human_label, row.error_category, row.notes) == ("", "", "")


def test_a_brain_without_evidence_is_refused(store: CorticalStore) -> None:
    for call in (sample_evidence_audit, compute_proxy_metrics):
        with pytest.raises(ValueError, match="no evidence"):
            call(store)


# -- files -------------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["csv", "jsonl"])
@pytest.mark.parametrize("every", [1, 2])
def test_labels_round_trip(mixed: CorticalStore, tmp_path: Path, kind: str, every: int) -> None:
    file = tmp_path / f"labels.{kind}"
    rows = sample_evidence_audit(mixed, 40)
    WRITERS[kind](rows, file)
    assert read_audit_rows(file) == rows and read_audit_labels(file) == []
    marked = [
        replace(r, human_label=" Incorrect ", error_category="Other", notes="no, wrong") if i % every == 0 else r
        for i, r in enumerate(rows)
    ]
    WRITERS[kind](marked, file)
    labeled = read_audit_labels(file)
    assert [r.sample_id for r in labeled] == [r.sample_id for r in rows[::every]]
    assert {(r.human_label, r.error_category, r.notes) for r in labeled} == {("incorrect", "other", "no, wrong")}
    assert replace(labeled[0], human_label="", error_category="", notes="") == rows[0]


def test_files_saved_by_a_spreadsheet_are_read(mixed: CorticalStore, tmp_path: Path) -> None:
    """Many locales save with a byte order mark, semicolons, and decimal commas."""
    rows = [replace(r, human_label="correct") for r in sample_evidence_audit(mixed, 10)]
    write_audit_csv(rows, tmp_path / "a.csv")
    with (tmp_path / "a.csv").open(encoding="utf-8", newline="") as fh:
        records = list(csv.DictReader(fh))
    with (tmp_path / "b.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, list(records[0]), delimiter=";")
        writer.writeheader()
        for r in records:
            writer.writerow(r | {"confidence": r["confidence"].replace(".", ","),
                                 "is_induced": r["is_induced"].upper()})
    assert read_audit_labels(tmp_path / "b.csv") == rows


@pytest.mark.parametrize(("changes", "message"), [
    ({"human_label": "maybe"}, "invalid human_label"),
    ({"human_label": "incorrect", "error_category": "typo"}, "invalid error_category"),
    ({"human_label": "correct", "error_category": "other"}, "correct fact"),
])
@pytest.mark.parametrize("kind", ["csv", "jsonl"])
def test_invalid_labels_are_named(
    mixed: CorticalStore, tmp_path: Path, kind: str, changes: dict[str, str], message: str
) -> None:
    rows = sample_evidence_audit(mixed, 3)
    WRITERS[kind]([rows[0], replace(rows[1], **changes)], tmp_path / f"x.{kind}")
    with pytest.raises(ValueError, match=f"aud_0002: .*{message}"):
        read_audit_labels(tmp_path / f"x.{kind}")


def test_damaged_files_are_refused(mixed: CorticalStore, tmp_path: Path) -> None:
    (row,) = sample_evidence_audit(mixed, 1)
    done = replace(row, human_label="correct")
    write_audit_csv([done, done], tmp_path / "twice.csv")
    with pytest.raises(ValueError, match="more than once"):
        read_audit_labels(tmp_path / "twice.csv")
    (tmp_path / "short.csv").write_text("sample_id,human_label\naud_0001,correct\n")
    with pytest.raises(ValueError, match="no column"):
        read_audit_labels(tmp_path / "short.csv")


def test_guide_names_every_choice(tmp_path: Path) -> None:
    write_labeling_guide(tmp_path / "g.md")
    text = (tmp_path / "g.md").read_text(encoding="utf-8")
    assert all(f"`{name}`" in text for name in (*ERROR_CATEGORIES, "correct", "incorrect", "ambiguous"))


# -- human labels ------------------------------------------------------------------------------


def _row(number: int, label: str, confidence: float, *, big: bool, category: str = "") -> AuditRow:
    band = "high" if confidence >= 0.7 else "medium" if confidence >= 0.35 else "low"
    channel, frequency = ("infobox_only", "head") if big else ("construction_only", "tail")
    return AuditRow(
        sample_id=f"aud_{number:04d}", stratum="big" if big else "small",
        stratum_population=900 if big else 100, stratum_sample_size=4, subject="s", relation="r",
        object="o", confidence=confidence, type_consistency=0.5, independent_pages=1, mention_count=1,
        channels="infobox", flags="multi_channel" if big else "", is_induced=False,
        primary_channel=channel, relation_freq_band=frequency, confidence_band=band,
        human_label=label, error_category=category,
    )


LABELED = [
    _row(1, "correct", 0.9, big=True),
    _row(2, "correct", 0.8, big=True),
    _row(3, "correct", 0.6, big=True),
    _row(4, "incorrect", 0.7, big=True, category="wrong_direction"),
    _row(5, "correct", 0.4, big=False),
    _row(6, "incorrect", 0.2, big=False, category="wrong_direction"),
    _row(7, "incorrect", 0.1, big=False, category="object_grounding"),
    _row(8, "ambiguous", 0.3, big=False),
]


def test_wilson_interval() -> None:
    assert wilson_interval(0.5, 10) == pytest.approx((0.2366, 0.7634), abs=1e-4)
    assert wilson_interval(1.0, 10) == pytest.approx((0.7225, 1.0), abs=1e-4)
    assert wilson_interval(0.0, 10) == pytest.approx((0.0, 0.2775), abs=1e-4)


def test_precision_from_labels() -> None:
    human = evaluate_human_labels(LABELED)
    assert human is not None
    assert human["human_label_counts"] == {"correct": 4, "incorrect": 3, "ambiguous": 1}
    sample = human["human_sample_precision"]
    assert sample["strict"]["precision"] == 0.5 and sample["strict"]["labels"] == 8
    assert sample["strict"]["ci95"] == pytest.approx(wilson_interval(0.5, 8))
    assert sample["excluding_ambiguous"]["precision"] == pytest.approx(4 / 7)
    assert sample["excluding_ambiguous"]["ci95"] == pytest.approx(wilson_interval(4 / 7, 7))

    # 900 facts at 3/4 and 100 facts at 1/4; without ambiguous ones, 100 * 3/4 facts remain.
    population = human["human_population_precision"]
    assert population["strict"]["precision"] == pytest.approx(0.9 * 0.75 + 0.1 * 0.25)
    assert population["excluding_ambiguous"]["precision"] == pytest.approx((675 + 25) / (900 + 75))
    effective = 1 / (0.9**2 / 4 + 0.1**2 / 4)
    assert population["strict"]["ci95"] == pytest.approx(wilson_interval(0.7, effective))
    assert population["fraction_of_population_covered"] == 1.0

    groups = human["human_breakdowns"]
    assert set(groups["primary_channel"]) == {"infobox_only", "construction_only"}
    assert groups["relation_freq_band"]["head"]["human_sample_precision"]["strict"]["precision"] == 0.75
    assert groups["independent_agreement"]["no"]["human_sample_precision"]["strict"]["precision"] == 0.25
    medium = groups["confidence_band"]["medium"]
    assert medium["human_labels"] == 2 and medium["human_sample_precision"]["strict"]["precision"] == 1.0
    assert human["human_error_categories"] == {
        "wrong_direction": {"count": 2, "percent": 50.0},
        "object_grounding": {"count": 1, "percent": 25.0},
        "unspecified": {"count": 1, "percent": 25.0},
    }


def test_calibration_from_labels() -> None:
    human = evaluate_human_labels(LABELED)
    assert human is not None
    found = human["human_calibration"]
    squares = [0.1**2, 0.2**2, 0.4**2, 0.7**2, 0.6**2, 0.2**2, 0.1**2, 0.3**2]
    assert found["brier_score"] == pytest.approx(sum(squares) / 8)
    # Bands: high 0.8 vs 2/3 (3 rows), medium 0.5 vs 1 (2 rows), low 0.2 vs 0 (3 rows).
    expected = 3 / 8 * (0.8 - 2 / 3) + 2 / 8 * 0.5 + 3 / 8 * 0.2
    assert found["expected_calibration_error"] == pytest.approx(expected)
    assert found["roc_auc"] == pytest.approx(14 / 16)  # 0.7 beats two of the correct ones
    assert found["spearman"] == pytest.approx(spearman([0.9, 0.8, 0.6, 0.7, 0.4, 0.2, 0.1, 0.3],
                                                       [1, 1, 1, 0, 1, 0, 0, 0]))


def test_rank_statistics() -> None:
    assert roc_auc([0.1, 0.5, 0.5, 0.9], [False, True, False, True]) == pytest.approx(0.875)
    assert roc_auc([0.1, 0.2], [True, True]) is None
    assert spearman([1, 2, 3], [10, 20, 90]) == pytest.approx(1.0)
    assert spearman([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)
    assert spearman([1, 2, 2, 3], [1, 2, 3, 4]) == pytest.approx(3 / np.sqrt(10))
    assert spearman([1, 2, 3], [5, 5, 5]) is None


def test_partial_labels_report_what_they_cover() -> None:
    rows = [r if r.stratum == "small" else replace(r, human_label="") for r in LABELED]
    human = evaluate_human_labels(rows)
    assert human is not None
    population = human["human_population_precision"]
    assert population["strict"]["precision"] == 0.25
    assert (population["strata_labeled"], population["strata_total"]) == (1, 2)
    assert population["fraction_of_population_covered"] == pytest.approx(0.1)
    only_labeled = [r for r in rows if r.human_label]
    assert evaluate_human_labels(only_labeled, strata={"big": 900, "small": 100}) == human
    assert evaluate_human_labels([replace(r, human_label="") for r in LABELED]) is None


def test_population_estimate_recovers_the_truth(mixed: CorticalStore) -> None:
    """Truth depends on the stratum, and so does the sampling rate; weighting undoes that."""
    rows = [replace(r, human_label="correct" if r.confidence_band == "high" else "incorrect")
            for r in sample_evidence_audit(mixed, 100)]
    human = evaluate_human_labels(rows)
    assert human is not None
    truth = np.mean(np.round(mixed.evidence_store.facts["confidence"].astype(float), 6) >= 0.7)
    assert human["human_population_precision"]["strict"]["precision"] == pytest.approx(truth)
    assert human["human_sample_precision"]["strict"]["precision"] != pytest.approx(truth, abs=1e-3)


# -- proxies -----------------------------------------------------------------------------------


def test_proxy_metrics(store: CorticalStore) -> None:
    agree = FLAG_MULTI_CHANNEL
    _fill(store, [
        ("rel_a", 0.9, 0.9, 3, INFOBOX | CONSTRUCTION, agree),
        ("rel_a", 0.8, 0.8, 2, INFOBOX | WIKILINK, agree),
        ("rel_a", 0.7, 0.7, 1, INFOBOX | WIKILINK, 0),  # linked on its own page only
        ("rel_b", 0.4, 0.6, 1, INFOBOX, FLAG_LOW_CONFIDENCE),
        ("induced:near_to", 0.1, 0.2, 1, CONSTRUCTION, FLAG_LOW_CONFIDENCE | FLAG_INDUCED),
    ])
    proxy = compute_proxy_metrics(store)
    overall = proxy["proxy_overall"]
    assert (overall["facts"], overall["mentions"]) == (5, 10)
    assert overall["relations"] == {"total": 3, "seed": 2, "induced": 1}
    assert overall["confidence_histogram"] == [0, 1, 0, 0, 1, 0, 0, 1, 1, 1]
    assert overall["confidence_percentiles"]["p50"] == 0.7
    assert overall["mean_confidence"] == pytest.approx(0.58)
    assert overall["fraction_low_confidence"] == 0.4

    channels = proxy["proxy_cross_channel_agreement"]
    assert channels["overall"] == {
        "infobox_backed_by_independent_channel": {"facts": 4, "matching": 2, "fraction": 0.5},
        "construction_backed_by_infobox": {"facts": 2, "matching": 1, "fraction": 0.5},
    }
    high = channels["by_confidence_band"]["high"]
    assert high["infobox_backed_by_independent_channel"]["fraction"] == pytest.approx(2 / 3)
    only = channels["by_primary_channel"]["construction_only"]
    assert only["infobox_backed_by_independent_channel"]["fraction"] is None

    pages = proxy["proxy_independent_pages"]
    assert pages["overall"] == {
        "facts": 5, "matching": 2, "fraction": 0.4, "mean_independent_pages": pytest.approx(1.6),
    }
    assert pages["by_confidence_band"]["low"]["fraction"] == 0.0

    types = proxy["proxy_type_consistency"]
    assert types["overall"]["fraction"] == 0.8
    assert types["overall"]["mean"] == pytest.approx(0.64)
    assert types["overall"]["median"] == pytest.approx(0.7)
    assert set(types["by_primary_channel"]) == {"infobox_only", "construction_only", "multi_channel"}

    order = proxy["proxy_confidence_monotonicity"]
    assert order["spearman_confidence_vs_type_consistency"] == pytest.approx(1.0)
    expected = spearman([5, 4, 3, 2, 1], [1, 1, 0, 0, 0])
    assert order["spearman_confidence_vs_independent_pages_ge_2"] == pytest.approx(expected)
    assert order["spearman_confidence_vs_multi_channel"] == pytest.approx(expected)
    for part in (proxy, *(v for v in proxy.values() if isinstance(v, dict))):
        assert "NOT human-verified" in part["notice"]


def test_report_keeps_proxies_and_labels_apart(mixed: CorticalStore) -> None:
    report = build_report(mixed)
    assert report["human_metrics"] is None and report["human_metrics_notice"] == NO_LABELS_NOTICE
    text = render_markdown(report)
    assert NO_LABELS_NOTICE in text and "Wilson" not in text
    rows = [replace(r, human_label="correct") for r in sample_evidence_audit(mixed, 30)]
    report = build_report(mixed, labels=rows)
    assert report["human_labels_match_store"] is True
    text = render_markdown(report)
    json.dumps(report)
    # Every section and every table of numbers says which kind it is.
    for section in text.split("\n## ")[1:]:
        title, _, body = section.partition("\n")
        if title == "Strata":
            continue
        kind, other = ("[PROXY]", "[HUMAN-LABELED]") if title.startswith("[PROXY]") else ("[HUMAN-LABELED]", "[PROXY]")
        assert title.startswith(kind) and other not in body
        assert kind == "[HUMAN-LABELED]" or PROXY_NOTICE in body
        lines = body.splitlines()
        headers = [lines[i - 1] for i, line in enumerate(lines) if line.startswith("| ---")]
        assert headers and all(h.startswith(f"| {kind}") for h in headers)


def test_labels_of_another_build_are_flagged(mixed: CorticalStore) -> None:
    report = build_report(mixed, labels=LABELED)
    assert report["human_labels_match_store"] is False
    assert report["human_metrics"]["human_population_precision"]["population_total"] == 1000
    assert "another build" in render_markdown(report)


# -- scripts -----------------------------------------------------------------------------------


def test_audit_script(mixed: CorticalStore, path: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    mixed.close()
    main, out = _script("audit_wikipedia_evidence").main, tmp_path / "audit"
    common = ["--store", str(path), "--out-dir", str(out)]
    assert main([*common, "--sample-size", "60", "--probe", "s399:induced:near_to:o399", "--probe", "s0:x:o1"]) == 0
    printed = capsys.readouterr().out
    assert PROXY_NOTICE in printed and "Not in the store" in printed and "[[o399]]" in printed
    assert {p.name for p in out.iterdir()} == {
        "audit_sample.csv", "audit_sample.jsonl", "audit_report.json", "audit_report.md", "LABELING_GUIDE.md",
    }
    report = json.loads((out / "audit_report.json").read_text(encoding="utf-8"))
    assert report["human_metrics"] is None
    assert [p["found"] for p in report["proxy_probes"]] == [True, False]
    rows = read_audit_rows(out / "audit_sample.csv")
    assert len(rows) == 60 and rows == read_audit_rows(out / "audit_sample.jsonl")

    # Labels typed straight into the sample are evaluated, and never overwritten.
    write_audit_csv([replace(r, human_label="correct") for r in rows[:30]] + rows[30:], out / "audit_sample.csv")
    before = (out / "audit_sample.csv").read_bytes()
    labels = ["--labels", str(out / "audit_sample.csv")]
    assert main([*common, *labels]) == main(common) == 2
    assert "will not be overwritten" in capsys.readouterr().err
    assert main([*common, *labels, "--evaluate-only"]) == 0
    assert (out / "audit_sample.csv").read_bytes() == before
    human = json.loads((out / "audit_report.json").read_text(encoding="utf-8"))["human_metrics"]
    assert human["human_sample_precision"]["strict"]["labels"] == 30


@pytest.mark.parametrize("bad", ["a:b", "a::b", ":r:b", "a:r:"])
def test_audit_script_rejects_malformed_probes(bad: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        _script("audit_wikipedia_evidence").main(["--store", "x", "--out-dir", "y", "--probe", bad])
    assert "<src>:<rel>:<dst>" in capsys.readouterr().err


def test_build_script(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pages = "".join(
        f"<page><title>Actor {i}</title><ns>0</ns><id>{i + 1}</id><revision><id>{i + 100}</id><text>"
        f"{{{{Infobox actor\n| rel_a = [[Actor {(i + 1) % 12}]]\n}}}}\n'''Actor {i}''' is a person who acts."
        "</text></revision></page>" for i in range(12)
    )
    dump, encoder, out = tmp_path / "wiki.xml", tmp_path / "enc.npz", tmp_path / "out"
    dump.write_text(f"<mediawiki>{pages}</mediawiki>", encoding="utf-8")
    (tmp_path / "text.txt").write_text("an actor is a person who acts in a film\n" * 30, encoding="utf-8")
    fit_encoder(tmp_path / "text.txt", encoder)
    main = _script("build_wikipedia_evidence").main
    args = ["--dump", str(dump), "--encoder", str(encoder), "--out", str(out)]
    assert main(args) == 0
    printed = capsys.readouterr().out
    summary, _ = json.JSONDecoder().raw_decode(printed)
    assert (summary["concepts"], summary["evidence_facts"], summary["remote_calls"]) == (12, 12, 0)
    assert 0 < summary["evidence_disk_bytes"] < summary["disk_bytes"]
    assert "evidence facts" in printed

    # An existing brain is only replaced on request, and only by a finished one.
    manifest = (out / "manifest.json").read_bytes()
    with pytest.raises(SystemExit):
        main(args)
    assert "--overwrite" in capsys.readouterr().err
    dump.write_text(f"<mediawiki>{pages[:900]}", encoding="utf-8")
    with pytest.raises(ValueError, match="damaged"):
        main([*args, "--overwrite"])
    assert (out / "manifest.json").read_bytes() == manifest
    dump.write_text(f"<mediawiki>{pages}</mediawiki>", encoding="utf-8")
    assert main([*args, "--overwrite", "--limit", "7"]) == 0
    with CorticalStore.open(out, read_only=True) as built:
        assert len(built) == 7
    assert not list(tmp_path.glob(".out*"))

    # A directory that is no brain is never replaced.
    with pytest.raises(SystemExit):
        main([*args[:-1], str(tmp_path), "--overwrite"])
    assert dump.exists()

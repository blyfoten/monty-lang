"""Evidence layer: provenance, storage safety, and confidence learned without naming a relation."""

from __future__ import annotations

import html
import socket
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from monty_lang.learning.cortical_brain import CorticalBrain
from monty_lang.llm_bridge import LLMBridge
from monty_lang.llm_bridge.config import LLMBridgeConfig
from monty_lang.pipelines.bulk_ingest import ingest_corpus
from monty_lang.pipelines.typed_relation_miner import (
    TypedConsolidationReport,
    TypedObservation,
    consolidate_typed_relations,
    extract_construction_observations,
    extract_infobox_observations,
    extract_surface_constructions,
    type_spool_line,
)
from monty_lang.storage import (
    CorticalStore,
    EncoderMetadata,
    EvidenceStore,
    StorageCorruptionError,
)
from monty_lang.storage.evidence import (
    CATEGORY,
    CONSTRUCTION,
    FACT_DTYPE,
    FLAG_INDUCED,
    FLAG_LOW_CONFIDENCE,
    FLAG_MULTI_CHANNEL,
    INFOBOX,
    MENTION_DTYPE,
    QUAL_AFTER_DELIMITER,
    QUAL_CLAUSE_BREAK,
    QUAL_EMBEDDED,
    QUAL_NESTED_TEMPLATE,
    QUAL_PARENTHETICAL,
    QUAL_REVERSED_BRIDGE,
    QUAL_SECONDARY_INFOBOX,
    WIKILINK,
)

CONFIG = LLMBridgeConfig(backend="local", embedding_dim=64)
ENC = EncoderMetadata.from_bridge_config(CONFIG)


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: Any, **_: Any) -> None:
        raise AssertionError(f"network access attempted: {args}")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)


@pytest.fixture
def path(tmp_path: Path) -> Path:
    return tmp_path / "brain"


@pytest.fixture
def store(path: Path) -> Any:
    with CorticalStore.create(path, ENC, durability="none") as opened:
        yield opened


# -- storage -----------------------------------------------------------------------------------


def _evidence(confidence: float = 0.75, facts: Iterable[tuple[int, int, int]] = ((7, 1, 3), (2, 9, 5), (2, 1, 8))) -> EvidenceStore:
    """Two mentions per fact, given in an unsorted order."""
    keys = list(facts)
    table = np.zeros(len(keys), dtype=FACT_DTYPE)
    for row, (src, rel, dst) in enumerate(keys):
        table[row]["src_id"], table[row]["rel_id"], table[row]["dst_id"] = src, rel, dst
    table["confidence"] = confidence
    table["channel_mask"] = INFOBOX | WIKILINK
    mentions = np.zeros(2 * len(keys), dtype=MENTION_DTYPE)
    owner = np.tile(np.arange(len(keys)), 2)
    mentions["page_id"] = 2**40 + owner
    mentions["revision_id"] = 2**41
    mentions["span_start"], mentions["span_end"] = np.arange(owner.size), 99
    mentions["extraction_confidence"] = np.repeat([0.25, 0.5], len(keys))
    mentions["qualifier_flags"] = QUAL_PARENTHETICAL | QUAL_CLAUSE_BREAK
    mentions["snippet_id"] = owner
    return EvidenceStore.build(
        table, mentions, owner, (["kind"], ["field"], [f"é {k}" for k in keys])
    )


def test_round_trip_and_lookup(tmp_path: Path) -> None:
    built = _evidence()
    built.save(tmp_path / "e")
    opened = EvidenceStore.open(tmp_path / "e", verify_crc=True)
    assert EvidenceStore.exists(tmp_path / "e") and not EvidenceStore.exists(tmp_path)
    assert (opened.num_facts, opened.num_mentions) == (3, 6)
    assert [(f.src_id, f.rel_id, f.dst_id) for f in opened.iter_facts()] == [
        (2, 1, 8), (2, 9, 5), (7, 1, 3),
    ]
    summary = opened.fact_summary(2, 9, 5)
    assert summary is not None and summary.channels == ("infobox", "wikilink")
    assert (summary.confidence, summary.mention_count, summary.evidence_count) == (0.75, 2, 2)
    best, other = opened.mentions_of(2, 9, 5)
    assert (best.extraction_confidence, other.extraction_confidence) == (0.5, 0.25)
    assert (best.page_id, best.revision_id, best.channel) == (2**40 + 1, 2**41, "infobox")
    assert (best.template_type, best.field_or_pattern) == ("kind", "field")
    assert best.snippet == "é (2, 9, 5)"
    assert best.qualifiers == ("parenthetical", "clause_break")
    assert opened.mentions_of(2, 9, 5, limit=1) == [best]
    assert opened.mentions_of(2, 9, 5, limit=0) == opened.mentions_of(2, 9, 6) == []
    assert opened.fact_summary(9, 9, 9) is None and opened.confidence_of(0, 0, 0) is None
    assert opened.confidence_histogram(4) == [0, 0, 0, 3]
    assert opened.stats()["facts"] == 3
    with pytest.raises(ValueError, match="read-only"):
        opened.facts["confidence"][0] = 1.0
    opened.close()
    with pytest.raises(ValueError, match="closed"):
        opened.confidence_of(2, 9, 5)


def test_empty_store_round_trips(tmp_path: Path) -> None:
    EvidenceStore.empty().save(tmp_path)
    opened = EvidenceStore.open(tmp_path, verify_crc=True)
    assert opened.num_facts == opened.num_mentions == 0
    assert list(opened.iter_facts()) == [] and opened.fact_summary(1, 1, 1) is None
    assert np.isnan(opened.confidences(1, 1, [1, 2])).all()


def test_batch_lookup_matches_single_lookup() -> None:
    rng = np.random.default_rng(0)
    keys = list({tuple(row) for row in rng.integers(0, 12, (400, 3)).tolist()})
    es = _evidence(facts=keys)
    es.facts["confidence"] = rng.random(len(keys))
    asked = rng.integers(0, 13, (600, 3))
    batch = es.confidences(*asked.T)
    single = [es.confidence_of(*row) for row in asked.tolist()]
    assert any(c is None for c in single) and any(c is not None for c in single)
    assert [None if np.isnan(c) else float(c) for c in batch] == single


@pytest.mark.parametrize("name", ["facts.mmap", "mentions.mmap", "snippets_bytes.u8.mmap"])
def test_damage_is_detected(tmp_path: Path, name: str) -> None:
    _evidence().save(tmp_path)
    data = (tmp_path / name).read_bytes()
    (tmp_path / name).write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    with pytest.raises(StorageCorruptionError):
        EvidenceStore.open(tmp_path, verify_crc=True)
    (tmp_path / name).write_bytes(data[:-1])
    with pytest.raises(StorageCorruptionError):
        EvidenceStore.open(tmp_path)


def test_inconsistent_tables_are_refused() -> None:
    with pytest.raises(ValueError, match="Duplicate"):
        _evidence(facts=[(1, 1, 1), (1, 1, 1)])
    facts, mentions = np.zeros(1, FACT_DTYPE), np.zeros(1, MENTION_DTYPE)
    with pytest.raises(ValueError, match="does not exist"):
        EvidenceStore.build(facts, mentions, np.array([1]), ([""], [""], [""]))
    with pytest.raises(ValueError, match="string pool"):
        EvidenceStore.build(facts, mentions, np.array([0]), ([""], [""], []))


@pytest.mark.parametrize("step", ["sidecar_staged", "sidecar_renamed", "sidecar_published"])
def test_crash_during_save_leaves_one_whole_generation(store: CorticalStore, path: Path, step: str) -> None:
    store.set_evidence_store(_evidence(0.25))

    def fail(at: str) -> None:
        if at == step:
            raise OSError("power cut")

    store._fault_hook = fail
    with pytest.raises(OSError, match="power cut"):
        store.set_evidence_store(_evidence(0.75))
    expected = 0.75 if step == "sidecar_published" else 0.25
    assert store.evidence_store.confidence_of(2, 9, 5) == expected
    store.close()
    with CorticalStore.open(path) as again:
        assert again.evidence_store.confidence_of(2, 9, 5) == expected
        assert len(list((path / "evidence").iterdir())) == 1  # leftovers were removed


def test_readers_are_pinned_and_forks_are_isolated(store: CorticalStore, path: Path, tmp_path: Path) -> None:
    store.set_evidence_store(_evidence(0.25))
    with CorticalStore.open(path, read_only=True) as reader:  # has not opened the sidecar yet
        fork = store.fork(tmp_path / "fork")
        store.set_evidence_store(_evidence(0.75))
        assert reader.evidence_store.confidence_of(2, 9, 5) == 0.25
        with pytest.raises(PermissionError):
            reader.set_evidence_store(_evidence())
        reader.refresh()
        assert reader.evidence_store.confidence_of(2, 9, 5) == 0.75
    with CorticalStore.open(fork, durability="none") as forked:
        assert forked.evidence_store.confidence_of(2, 9, 5) == 0.25
        forked.set_evidence_store(_evidence(0.5))
    assert store.evidence_store.confidence_of(2, 9, 5) == 0.75


def test_brain_without_evidence_works_unchanged(store: CorticalStore, path: Path) -> None:
    for name in "abc":
        store.upsert(name)
    store.add_typed_synapses([("a", "rel_a", "b", 0.9, 2), ("a", "rel_a", "c", 0.3, 1)])
    store.compact()
    store.close()
    assert not (path / "evidence").exists()
    before = {p: p.stat().st_mtime_ns for p in path.rglob("*")}
    with CorticalStore.open(path, read_only=True) as old:
        assert old.evidence_store.num_facts == 0
        assert old.evidence_of("a", "rel_a", "b") is None
        assert old.fact_confidence("a", "rel_a", "b") is None
        assert old.fact_confidence("a", "nothing", "b") is None
        assert [n for n, _, _ in old.step_typed("a", "rel_a")] == ["b", "c"]
        # Without evidence the synapse weight stands in for the confidence.
        assert [n for n, _, _ in old.step_typed("a", "rel_a", min_confidence=0.5)] == ["b"]
        assert old.score_typed_candidates("a", "rel_a", ["c", "b"])[0][0] == "b"
        assert old.beam_traverse_typed("a", ["rel_a"])[0][0] == "b"
    assert {p: p.stat().st_mtime_ns for p in path.rglob("*")} == before


# -- extraction --------------------------------------------------------------------------------


def _infobox(value: str, *, before: str = "") -> dict[str, TypedObservation]:
    text = f"{before}{{{{Infobox Some_Kind\n| rel_a1 = {value}\n}}}}"
    found = extract_infobox_observations(text, "Page")
    for o in found:
        assert text[o.span_start : o.span_end].startswith("[[" + html.escape(o.target))
        assert len(o.snippet) <= 180
    return {o.target: o for o in found}


@pytest.mark.parametrize(("value", "expected"), [
    ("[[A]], [[B]]", {"A": (0, 0), "B": (1, 0)}),
    ("[[A]] ([[B]]), [[C]]", {"A": (0, 0), "B": (1, QUAL_PARENTHETICAL), "C": (2, 0)}),
    ("[[A (x)]] [[B]]", {"A (x)": (0, 0), "B": (1, 0)}),
    ("\n* [[A]] ([[B]]\n* [[C]]", {"A": (0, 0), "B": (1, QUAL_PARENTHETICAL), "C": (0, 0)}),
    ("[[A]]<br />[[B]]<br>[[C]]", {"A": (0, 0), "B": (0, 0), "C": (0, 0)}),
    ("{{ubl|[[A]]|[[B]]}}", {"A": (0, 0), "B": (0, 0)}),
    ("{{any_list|1=\n* [[A]]\n* [[B]]\n}}", {"A": (0, 0), "B": (0, 0)}),
    ("{{wrap|[[A]]}}, [[B]]", {"A": (0, 0), "B": (1, 0)}),
    ("[[A]] {{small|([[B]])}}", {"A": (0, 0), "B": (1, QUAL_PARENTHETICAL)}),
    ("{{icon|word}} [[A]]", {"A": (0, 0)}),
    ("[[A]]{{box|child=yes|data=[[B]]}} [[C]]",
     {"A": (0, 0), "B": (0, QUAL_NESTED_TEMPLATE), "C": (2, 0)}),
    ("$5&nbsp;million [[A]]", {"A": (0, QUAL_EMBEDDED)}),
    ("[[A]] &ndash; [[B]]", {"A": (0, 0), "B": (1, QUAL_AFTER_DELIMITER)}),
    ("[[A]]: [[B]]", {"A": (0, 0), "B": (1, QUAL_AFTER_DELIMITER)}),
    ("[[A]]<ref>[[X]]</ref><!-- [[Y]] --> [[File:Z.png|[[Z]]]] [[B]]", {"A": (0, 0), "B": (1, 0)}),
])
def test_structural_position_of_infobox_links(value: str, expected: dict[str, tuple[int, int]]) -> None:
    found = _infobox(value)
    assert {t: (o.position_rank, o.qualifiers) for t, o in found.items()} == expected
    assert {(o.relation, o.field_name, o.template_type) for o in found.values()} == {
        ("rel_a", "rel_a1", "some kind")
    }


def test_secondary_infobox_is_marked() -> None:
    found = _infobox("[[B]]", before="{{Infobox first|rel_a=[[A]]}}\n")
    assert (found["A"].qualifiers, found["A"].template_type) == (0, "first")
    assert found["B"].qualifiers == QUAL_SECONDARY_INFOBOX


@pytest.mark.parametrize("mark", ["'s", "\u2019s", "&#39;s", "'''s", "s", "s'", " 's", " s"])
def test_possessives_and_plurals_make_no_bridge(mark: str) -> None:
    assert extract_surface_constructions(f"Here is [[Alice]]{mark} [[Bob]] today.", "Page") == []
    (found,) = extract_surface_constructions(f"Here is [[Alice]]{mark} old friend [[Bob]].", "Page")
    assert "s" not in found[1].split()
    assert found[1].removeprefix("'s ") == "old friend"


def test_numbers_and_quotes_are_tokenized_whole() -> None:
    text = "[[A]] in the 1980s joined [[B]]. [[C]] 'badly' beat [[D]]. [[E]] 1990s [[F]]."
    assert [p for _, p, _ in extract_surface_constructions(text, "Page")] == [
        "in the joined", "badly beat",
    ]


def test_bridges_respect_clauses_and_keep_provenance() -> None:
    text = (
        "{{Infobox x|a=b}}<ref>[[No]]</ref>'''Page''' lives near [[A]] and works for [[B]]. "
        "[[C]] (born near [[D]]) knows [[E]]; hates [[F]]: likes [[G]]. [[H]] fled from [[I]]."
    )
    found = {(o.source, o.target): o for o in extract_construction_observations(text, "Page")}
    assert {k: o.relation for k, o in found.items()} == {
        ("Page", "A"): "lives near", ("A", "B"): "and works for", ("H", "I"): "fled from",
    }
    assert found["Page", "A"].qualifiers == 0
    assert found["A", "B"].qualifiers == QUAL_CLAUSE_BREAK
    assert (found["Page", "A"].position_rank, found["A", "B"].position_rank) == (0, 1)
    flee = found["H", "I"]
    assert text[flee.span_start : flee.span_end] == "[[H]] fled from [[I]]"
    assert flee.snippet == "[[H]] fled from [[I]]."


# -- learned confidence ------------------------------------------------------------------------


class _World:
    """Writes synthetic spools. Page IDs are given per mention, types per concept."""

    def __init__(self, store: CorticalStore, spool: Path) -> None:
        self.store, self.spool, self.lines = store, spool, []

    def concept(self, name: str, category: str = "", *, in_graph: bool = False) -> str:
        self.store.upsert(name)
        if category and in_graph:
            self.store.upsert(category)
            self.store.add_synapses([(name, category, 0.5, "category")])
        elif category:
            self.lines.append(type_spool_line(name, "category", category))
        return name

    def mention(self, src: str, rel: str, dst: str, page: int, *, channel: str = "infobox",
                qualifiers: int = 0, rank: int = 0, about: str | None = None) -> None:
        self.lines.append(
            TypedObservation(channel, src, rel, dst, page, page + 5, rank, qualifiers, "kind", rel, "text")
            .spool_line(src, dst, page_id=page, revision_id=page + 1000, page_concept=about or src)
        )

    def consolidate(self, **kwargs: Any) -> TypedConsolidationReport:
        self.spool.write_text("".join(self.lines), encoding="utf-8")
        self.lines = []
        return consolidate_typed_relations(self.store, self.spool, **kwargs)


@pytest.fixture
def world(store: CorticalStore, tmp_path: Path) -> _World:
    return _World(store, tmp_path / "spool.tsv")


@pytest.mark.parametrize("in_graph", [False, True])
@pytest.mark.parametrize("side", ["subject", "object"])
def test_outlier_types_are_doubted(world: _World, in_graph: bool, side: str) -> None:
    for i in range(20):
        x = world.concept(f"x{i}", "cat_x", in_graph=in_graph)
        y = world.concept(f"y{i}", "cat_y", in_graph=in_graph)
        world.mention(x, "rel_a", y, i + 1)
    ends = [world.concept("odd", "cat_z", in_graph=in_graph), "y0"]
    if side == "object":
        ends = ["x0", "odd"]
    world.mention(ends[0], "rel_a", ends[1], 99)
    report = world.consolidate()
    facts = {f.dst_id if side == "object" else f.src_id: f for f in world.store.evidence_store.iter_facts()}
    odd = facts.pop(world.store.id_of("odd"))  # type: ignore[arg-type]
    assert odd.type_consistency < 0.3 and min(f.type_consistency for f in facts.values()) > 0.6
    assert odd.confidence < 0.5 and min(f.confidence for f in facts.values()) - odd.confidence > 0.2
    assert odd.flags & FLAG_LOW_CONFIDENCE and not any(f.low_confidence for f in facts.values())
    # Doubted, not deleted: the edge is still in the graph, with its honest weight.
    assert report.low_confidence_facts == 1 and report.typed_synapses_written == 21
    (hit,) = [h for h in world.store.step_typed(ends[0], "rel_a") if h[0] == ends[1]]
    assert hit[1] == pytest.approx(odd.confidence, abs=1e-4)


def test_smaller_groups_are_not_doubted(world: _World) -> None:
    """A tenth of the subjects are of another type, but there are enough to show that it belongs."""
    for i in range(100):
        x = world.concept(f"x{i}", "cat_x" if i % 10 else "cat_w")
        world.mention(x, "rel_a", world.concept(f"y{i}", "cat_y"), i + 1)
    for i in range(300):
        world.concept(f"other{i}", f"cat_{i % 5}")
    world.mention(world.concept("odd", "cat_3"), "rel_a", "y0", 999)
    world.consolidate()
    minority, majority, odd = (
        world.store.fact_confidence(*fact) for fact in
        (("x10", "rel_a", "y10"), ("x11", "rel_a", "y11"), ("odd", "rel_a", "y0"))
    )
    assert odd is not None and minority is not None and majority is not None
    assert odd < 0.5 < minority <= majority


def test_remarks_do_not_define_their_own_type(world: _World) -> None:
    """Every page adds a remark of one kind, but always in parentheses."""
    for i in range(40):
        x = world.concept(f"x{i}", "cat_x")
        world.mention(x, "rel_a", world.concept(f"y{i}", "cat_y"), i + 1)
        world.mention(x, "rel_a", world.concept(f"r{i}", "cat_r"), i + 1, qualifiers=QUAL_PARENTHETICAL)
    world.consolidate()
    remark, value = (world.store.fact_confidence("x3", "rel_a", d) for d in ("r3", "y3"))
    assert remark is not None and value is not None and remark < 0.5 < value


def test_confidence_tracks_the_share_of_correct_facts(world: _World) -> None:
    """A tenth of the facts are wrong. Confidence separates them and is right about how often."""
    rng = np.random.default_rng(3)
    for i in range(400):
        for kind in "wxyz":
            world.concept(f"{kind}{i}", f"cat_{kind}")
    wrong = set(rng.choice(400, 40, replace=False).tolist())
    for i in range(400):
        world.mention(f"x{i}", "rel_a", f"z{i}" if i in wrong else f"y{i}", i + 1)
        world.mention(f"y{i}", "rel_b", f"w{i}", 1000 + i)
    world.consolidate()
    rid = world.store.typed_relation_id("rel_a")
    facts = [f for f in world.store.evidence_store.iter_facts() if f.rel_id == rid]
    odd = {world.store.id_of(f"x{i}") for i in wrong}
    bad = [f.confidence for f in facts if f.src_id in odd]
    good = [f.confidence for f in facts if f.src_id not in odd]
    assert max(bad) < min(good)
    assert np.mean(bad + good) == pytest.approx(0.9, abs=0.1)


def test_unknown_types_are_neutral(world: _World) -> None:
    for i in range(20):
        world.mention(world.concept(f"x{i}", "cat_x"), "rel_a", world.concept(f"y{i}"), i + 1)
        world.mention(world.concept(f"u{i}"), "rel_b", f"y{i}", i + 50)
        world.concept(f"z{i}", "cat_z")  # with a single type in the corpus, it would say nothing
    world.consolidate()
    found = {world.store.typed_relation_label(f.rel_id): f for f in world.store.evidence_store.iter_facts()}
    assert found["rel_a"].type_consistency > 0.6
    assert (found["rel_b"].type_consistency, found["rel_b"].low_confidence) == (0.5, False)


@pytest.mark.parametrize("qualifier", [
    QUAL_PARENTHETICAL, QUAL_NESTED_TEMPLATE, QUAL_AFTER_DELIMITER, QUAL_EMBEDDED,
])
@pytest.mark.parametrize("noisy", [True, False])
def test_structural_reliability_is_learned(world: _World, qualifier: int, noisy: bool) -> None:
    """The same position is distrusted only where the corpus shows that it misleads."""
    for i in range(30):
        x = world.concept(f"x{i}", "cat_x")
        world.mention(x, "rel_a", world.concept(f"y{i}", "cat_y"), i + 1)
        world.mention(x, "rel_a", world.concept(f"l{i}", "cat_y"), i + 1)  # another list item
        extra = world.concept(f"q{i}", f"cat_{i}" if noisy else "cat_y")
        world.mention(x, "rel_a", extra, i + 1, qualifiers=qualifier)
    learned = world.consolidate().structural_reliability
    (name,) = [k for k in learned if k != "infobox:primary"]
    if noisy:
        assert learned[name] < learned["infobox:primary"] - 0.2
    else:
        assert learned[name] == pytest.approx(learned["infobox:primary"], abs=0.05)
    es, rid = world.store.evidence_store, world.store.typed_relation_id("rel_a")
    for i in range(30):
        (item,) = es.mentions_of(*map(world.store.id_of, [f"x{i}"]), rid, world.store.id_of(f"l{i}"))  # type: ignore[arg-type]
        assert item.extraction_confidence == pytest.approx(learned["infobox:primary"])


def test_independent_sources_raise_confidence(world: _World) -> None:
    for i in range(30):
        x, y = world.concept(f"x{i}", "cat_x"), world.concept(f"y{i}", "cat_y")
        world.mention(x, "rel_a", y, i + 1)
        if i < 10:  # the same page repeats itself
            world.mention(x, "rel_a", y, i + 1)
        elif i < 20:  # prose on other pages agrees
            for page in (100 + i, 200 + i):
                world.mention(x, "near to", y, page, channel="constr", about="x29")
    world.consolidate()
    evidence = [world.store.evidence_of(f"x{i}", "rel_a", f"y{i}") for i in (0, 25, 15)]
    repeated, single, agreed = (e[0] for e in evidence if e is not None)
    assert (repeated.mention_count, repeated.independent_pages) == (2, 1)
    assert (agreed.mention_count, agreed.independent_pages) == (3, 3)
    assert repeated.confidence == single.confidence < agreed.confidence
    assert single.channel_mask == INFOBOX and agreed.channel_mask == INFOBOX | CONSTRUCTION
    assert agreed.flags & FLAG_MULTI_CHANNEL and not repeated.flags & FLAG_MULTI_CHANNEL
    assert world.store.step_typed("x15", "rel_a")[0][2] == 3  # support counts pages


def test_untyped_links_corroborate_only_from_another_page(world: _World) -> None:
    for i in range(12):
        x, y = world.concept(f"x{i}", "cat_x"), world.concept(f"y{i}", "cat_y")
        world.mention(x, "rel_a", y, i + 1)
    world.store.add_synapses([("x0", "y0", 1.0, "wikilink"), ("y1", "x1", 1.0, "wikilink"),
                              ("y2", "x2", 0.5, "category")])
    world.consolidate()
    own, back, category, none = (
        e[0] for i in range(4) if (e := world.store.evidence_of(f"x{i}", "rel_a", f"y{i}"))
    )
    assert own.channel_mask == back.channel_mask == INFOBOX | WIKILINK
    assert category.channel_mask == INFOBOX | CATEGORY and none.channel_mask == INFOBOX
    assert not (own.flags | none.flags) & FLAG_MULTI_CHANNEL
    assert back.flags & category.flags & FLAG_MULTI_CHANNEL


def test_reversed_and_induced_constructions_keep_their_mentions(world: _World) -> None:
    for i in range(20):
        x, y = world.concept(f"x{i}", "cat_x"), world.concept(f"y{i}", "cat_y")
        world.mention(x, "rel_a", y, i + 1)
        world.mention(y, "made by", x, 100 + i, channel="constr")
        world.mention(x, "drifts past", world.concept(f"z{i}", "cat_z"), 200 + i, channel="constr")
    world.consolidate()
    found = world.store.evidence_of("x3", "rel_a", "y3")
    assert found is not None
    (reverse,) = [m for m in found[1] if m.channel == "construction"]
    assert reverse.qualifier_flags == QUAL_REVERSED_BRIDGE
    assert (reverse.page_id, reverse.revision_id, reverse.field_or_pattern) == (103, 1103, "made by")
    induced = world.store.evidence_of("x3", "induced:drifts_past", "z3")
    assert induced is not None and induced[0].flags & FLAG_INDUCED
    assert induced[0].confidence < found[0].confidence


def test_later_ingest_keeps_earlier_mentions(world: _World) -> None:
    def tell(pages: range) -> None:
        for i in range(8):
            x, y = world.concept(f"x{i}", "cat_x"), world.concept(f"y{i}", "cat_y")
            for page in pages:
                world.mention(x, "rel_a", y, 100 * i + page)

    tell(range(1, 2))
    world.consolidate()
    first = world.store.evidence_of("x1", "rel_a", "y1")
    tell(range(1, 3))  # page 1 again, and a new one
    world.consolidate()
    second = world.store.evidence_of("x1", "rel_a", "y1")
    assert first is not None and second is not None
    assert (first[0].mention_count, second[0].mention_count) == (1, 2)
    assert {m.page_id for m in second[1]} == {101, 102}
    assert second[0].confidence > first[0].confidence
    # An unrelated ingest without any type information does not make the old facts forgotten.
    for i in range(6):
        world.mention(world.concept(f"p{i}"), "rel_b", world.concept(f"q{i}"), 9000 + i)
    world.consolidate()
    third = world.store.evidence_of("x1", "rel_a", "y1")
    assert third is not None and third[1][0].page_id in (101, 102)
    assert third[0].type_consistency == pytest.approx(second[0].type_consistency)


def test_reading_the_same_corpus_again_changes_nothing(world: _World) -> None:
    for i in range(30):
        world.mention(world.concept(f"x{i}", "cat_x"), "rel_a", world.concept(f"y{i}", "cat_y"), i + 1)
        world.mention(world.concept(f"u{i}"), "rel_b", world.concept(f"v{i}"), i + 1)  # no types
        world.mention(f"x{i}", "rel_a", world.concept(f"z{i}", "cat_z"), i + 1,
                      qualifiers=QUAL_PARENTHETICAL)
    lines = list(world.lines)
    world.consolidate()
    before = world.store.evidence_store
    world.lines = lines
    world.consolidate()
    after = world.store.evidence_store
    assert after is not before
    assert np.array_equal(before.facts, after.facts)
    assert np.array_equal(before.mentions["page_id"], after.mentions["page_id"])


def test_spool_survives_until_evidence_is_published(world: _World) -> None:
    for i in range(6):
        world.mention(world.concept(f"x{i}"), "rel_a", world.concept(f"y{i}"), i + 1)
    lines = list(world.lines)

    def fail(step: str) -> None:
        raise OSError(step)

    world.store._fault_hook = fail
    with pytest.raises(OSError, match="sidecar_staged"):
        world.consolidate()
    assert world.spool.read_text() == "".join(lines)
    world.store._fault_hook = lambda step: None
    world.lines = lines
    world.consolidate()
    assert not world.spool.exists() and world.store.evidence_store.num_facts == 6


# -- whole pipeline ----------------------------------------------------------------------------


def _page(title: str, page_id: int, text: str) -> str:
    return (
        f"<page><title>{title}</title><ns>0</ns><id>{page_id}</id><revision><id>{page_id + 7000}</id>"
        f"<parentid>5</parentid><contributor><username>u</username><id>3</id></contributor>"
        f"<text>{html.escape(text)}</text></revision></page>"
    )


def test_ingested_facts_trace_back_to_page_and_revision(tmp_path: Path, store: CorticalStore) -> None:
    pages = []
    for i in range(12):
        value = f"[[Town {i}]]" + (" ([[Guild 0]])" if i == 0 else "")
        pages.append(_page(f"Actor {i}", 10 + i, (
            f"{{{{Infobox actor\n| rel_a = {value}\n}}}}\n'''Actor {i}''' grew up in [[Town {i}]].\n"
            f"[[Category:Actors of land {i % 3}]]"
        )))
        pages.append(_page(f"Town {i}", 50 + i, (
            f"{{{{Infobox town}}}}'''Town {i}''' is a place.\n[[Category:Towns of land {i % 3}]]"
        )))
    pages.append(_page("Guild 0", 90, "{{Infobox guild}}'''Guild 0''' is a club.\n[[Category:Clubs]]"))
    dump = tmp_path / "wiki.xml"
    dump.write_text(f"<mediawiki>{''.join(pages)}</mediawiki>", encoding="utf-8")
    bridge = LLMBridge(CONFIG)
    report = ingest_corpus(store, bridge, dump)
    assert report.remote_calls == 0
    assert report.typed_evidence_mentions == 25 and report.typed_low_confidence >= 1
    assert not (store.path / "wiki_typed_relations.tsv").exists()

    brain = CorticalBrain(bridge=bridge, store=store)
    found = brain.evidence_of("actor_0", "rel_a", "town_0")
    assert found is not None
    summary, mentions = found
    assert summary.independent_pages == 1 and summary.flags & FLAG_MULTI_CHANNEL
    assert {m.channel for m in mentions} == {"infobox", "construction"}
    (box,) = [m for m in mentions if m.channel == "infobox"]
    assert (box.page_id, box.revision_id, box.template_type) == (10, 7010, "actor")
    assert (box.field_or_pattern, box.snippet) == ("rel_a", "[[Town 0]] ([[Guild 0]])")

    town, guild = (brain.fact_confidence("actor_0", "rel_a", d) for d in ("town_0", "guild_0"))
    assert town is not None and guild is not None and guild < 0.5 < town
    assert [n for n, _, _ in brain.step_typed("actor_0", "rel_a")] == ["town_0", "guild_0"]
    assert [n for n, _, _ in brain.step_typed("actor_0", "rel_a", min_confidence=0.5)] == ["town_0"]
    assert brain.step_typed_inv("guild_0", "rel_a", min_confidence=0.5) == []
    assert [n for n, _, _ in brain.step_typed_inv("guild_0", "rel_a")] == ["actor_0"]
    scored = dict(brain.score_typed_candidates("actor_0", "rel_a", ["guild_0", "town_0"]))
    strict = dict(brain.score_typed_candidates(
        "actor_0", "rel_a", ["guild_0", "town_0"], min_confidence=0.5
    ))
    assert strict["town_0"] == scored["town_0"] > scored["guild_0"] > strict["guild_0"]
    assert brain.traverse_typed("actor_0", ["rel_a"], min_confidence=0.5)[0][0] == "town_0"
    assert len(brain.traverse_typed("actor_0", ["rel_a"], min_confidence=0.5)) == 1


@pytest.mark.parametrize("compacted", [False, True])
def test_evidence_outranks_the_stored_weight(store: CorticalStore, compacted: bool) -> None:
    for name in ("a", "b", "c"):
        store.upsert(name)
    store.add_typed_synapses([("a", "rel_a", "b", 0.9, 1), ("a", "rel_a", "c", 0.6, 1)])
    if compacted:
        store.compact()
    a, b, _ = (store.id_of(n) for n in "abc")
    rid = store.typed_relation_id("rel_a")
    store.set_evidence_store(_evidence(0.2, facts=[(a, rid, b)]))  # type: ignore[list-item]
    assert [(n, round(w, 3)) for n, w, _ in store.step_typed("a", "rel_a")] == [("c", 0.6), ("b", 0.2)]
    assert [n for n, _, _ in store.step_typed("a", "rel_a", top_k=1)] == ["c"]
    assert [n for n, _, _ in store.step_typed("b", "rel_a", direction="in", min_confidence=0.3)] == []
    assert store.score_typed_candidates("a", "rel_a", ["b", "c"])[0][0] == "c"
    assert store.beam_traverse_typed("a", ["rel_a"], beam_width=1)[0][0] == "c"


def test_chat_and_playground_query_native_typed_facts_and_evidence(tmp_path: Path) -> None:
    from monty_lang.learning.cortical_brain import CorticalBrain
    from monty_lang.llm_bridge.client import LLMBridge
    from monty_lang.llm_bridge.config import LLMBridgeConfig
    from monty_lang.pipelines.unified_chat import UnifiedMontyChat
    from monty_lang.web.server import PlaygroundSession

    cfg = LLMBridgeConfig(backend="mock", embedding_dim=128)
    bridge = LLMBridge(cfg)
    brain = CorticalBrain(bridge, path=tmp_path / "typed_chat_brain")
    for name in ("sweden", "stockholm", "ulf_kristersson"):
        brain.store.upsert(name, family="wikipedia")
    brain.store.add_typed_synapses(
        [
            ("sweden", "capital", "stockholm", 0.99, 5),
            ("sweden", "leader_name", "ulf_kristersson", 0.98, 4),
        ]
    )
    sw_id = brain.store.id_of("sweden")
    st_id = brain.store.id_of("stockholm")
    cap_id = brain.store.typed_relation_id("capital")
    assert sw_id is not None and st_id is not None and cap_id is not None
    brain.store.set_evidence_store(_evidence(0.99, facts=[(sw_id, cap_id, st_id)]))

    chat = UnifiedMontyChat(brain, solve_fn=lambda e, t: {}, sleep_fn=dict)
    t1 = chat.handle_message("What is the capital of Sweden?", raw_mode=True)
    assert t1.llm_chat_calls_this_turn == 0
    assert t1.organ == "typed_fact_lookup"
    assert "stockholm" in t1.reply.lower()
    assert t1.brain_trace["typed_facts"][0]["relation"] == "capital"
    assert t1.brain_trace["typed_facts"][0]["targets"][0]["confidence"] == pytest.approx(0.99, abs=0.01)

    t2 = chat.handle_message("What is Sweden?", raw_mode=True)
    assert t2.llm_chat_calls_this_turn == 0
    assert t2.organ == "ltm_lookup"
    assert "stockholm" in t2.reply.lower()
    assert len(t2.brain_trace["typed_facts"]) == 2
    brain.close()

    session = PlaygroundSession(
        cfg, initial_brain=tmp_path / "typed_chat_brain", runs_root=tmp_path, auto_load_understanding=False
    )
    insp = session.inspect_concept("sweden")
    assert any(tf["relation"] == "capital" for tf in insp["typed_facts"])
    ev = session.get_fact_evidence(src="sweden", rel="capital", dst="stockholm")
    assert ev["found"] is True
    assert ev["confidence"] == pytest.approx(0.99, abs=0.01)

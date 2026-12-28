"""Streaming bulk ingest: formats, resume, bounded memory, offline operation, and the CLI."""

from __future__ import annotations

import bz2
import gzip
import io
import itertools
import json
import socket
import tracemalloc
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from monty_lang.cli import app
from monty_lang.llm_bridge import LLMBridge, LLMBridgeConfig
from monty_lang.pipelines.bulk_ingest import (
    READERS,
    CorpusItem,
    IngestReport,
    detect_format,
    ingest_corpus,
    ingest_items,
    synthetic_items,
    wikitext_lead,
)
from monty_lang.storage import (
    CorticalStore,
    EncoderMetadata,
    IncompatibleVectorSpaceError,
)

CONFIG = LLMBridgeConfig(backend="local", embedding_dim=64)


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: Any, **_: Any) -> None:
        raise AssertionError(f"network access attempted: {args}")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)


@pytest.fixture
def bridge() -> LLMBridge:
    return LLMBridge(CONFIG)


@pytest.fixture
def store(tmp_path: Path) -> Iterator[CorticalStore]:
    with CorticalStore.create(tmp_path / "brain", EncoderMetadata.from_bridge_config(CONFIG)) as s:
        yield s


def _wiki(*pages: str) -> str:
    return (
        '<mediawiki xmlns="http://www.mediawiki.org/xml/export-0.11/" xml:lang="simple">\n'
        "<siteinfo><sitename>Wikipedia</sitename></siteinfo>\n" + "\n".join(pages) + "\n</mediawiki>\n"
    )


def _page(title: str, text: str, *, ns: int = 0, redirect: str = "") -> str:
    tag = f'<redirect title="{redirect}" />' if redirect else ""
    return (
        f"<page><title>{title}</title><ns>{ns}</ns><id>1</id>{tag}<revision><id>2</id>"
        f"<contributor><username>u</username><id>3</id></contributor>"
        f'<text xml:space="preserve">{text}</text></revision></page>'
    )


WIKI = _wiki(
    _page(
        "Volcano",
        "{{Infobox|name={{nested}}}}[[File:V.jpg|thumb|A [[caption]]]]\n"
        "A '''volcano''' is a [[mountain|high mountain]] with lava.&lt;ref&gt;Src&lt;/ref&gt; It erupts."
        "\n== History ==\nNot in the lead.",
    ),
    _page("Volcanoes", "#REDIRECT [[Volcano]]", redirect="Volcano"),
    _page("Talk:Volcano", "chatter", ns=1),
    _page("Mercury", "'''Mercury''' may mean: {{disambiguation}}"),
    _page("São Paulo", "'''São Paulo''' is a city in [[Brazil]]."),
)


def _entity(qid: str, label: str, description: str, claims: Any = ()) -> str:
    return json.dumps(
        {
            "type": "item", "id": qid,
            "labels": {"en": {"language": "en", "value": label}} if label else [],
            "descriptions": {"en": {"language": "en", "value": description}},
            "aliases": {"en": [{"language": "en", "value": f"{label} alias"}]} if label else [],
            "claims": {
                prop: [{"rank": "normal", "mainsnak": {"datavalue": {"value": {"id": target}}}}]
                for prop, target in claims
            } or [],
        }
    )


WIKIDATA = "[\n" + ",\n".join(
    [
        _entity("Q1", "smoking", "inhaling tobacco smoke", [("P1542", "Q2")]),
        _entity("Q2", "lung cancer", "malignant tumor", [("P828", "Q3"), ("P31", "Q9")]),
        _entity("Q3", "radon", "radioactive gas"),
        _entity("Q4", "", "no English label"),
        '{"id": "Q5", broken',
        _entity("Q6", "orphan", "points nowhere", [("P1542", "Q999")]),
    ]
) + "\n]\n"


# -- formats -----------------------------------------------------------------------------------


@pytest.mark.parametrize("suffix", ["", ".gz", ".bz2"])
def test_wikipedia_dump(
    tmp_path: Path, store: CorticalStore, bridge: LLMBridge, suffix: str
) -> None:
    path = tmp_path / f"simplewiki-pages-articles.xml{suffix}"
    pack = {"": lambda b: b, ".gz": gzip.compress, ".bz2": bz2.compress}[suffix]
    path.write_bytes(pack(WIKI.encode()))
    assert detect_format(path) == "wikipedia"
    report = ingest_corpus(store, bridge, path, keep_text=True)
    assert (report.concepts_written, report.redirects, report.skipped) == (2, 1, 2)
    volcano = store.get("volcano")
    assert volcano is not None
    assert volcano.description == "A volcano is a high mountain with lava. It erupts."
    assert store.resolve_alias("volcanoes") == "volcano"
    assert store.get("sao_paulo").name == "São Paulo"  # type: ignore[union-attr]
    assert store.search(bridge.embed(["a mountain with lava"])[0])[0].concept_id == "volcano"


@pytest.mark.parametrize("suffix", ["", ".gz", ".bz2"])
def test_wikidata_dump(
    tmp_path: Path, store: CorticalStore, bridge: LLMBridge, suffix: str
) -> None:
    path = tmp_path / f"latest-all.json{suffix}"
    pack = {"": lambda b: b, ".gz": gzip.compress, ".bz2": bz2.compress}[suffix]
    path.write_bytes(pack(WIKIDATA.encode()))
    assert detect_format(path) == "wikidata"
    report = ingest_corpus(store, bridge, path, keep_text=True)
    assert (report.concepts_written, report.skipped, report.malformed) == (4, 1, 1)
    assert (report.edges_added, report.edges_unresolved) == (2, 1)
    # "has effect" runs forward; "has cause" (P828) is stored from the cause to the effect.
    assert {(e.source, e.target) for e in store.iter_edges()} == {
        ("smoking", "lung_cancer"), ("radon", "lung_cancer"),
    }
    assert store.resolve_alias("smoking_alias") == "smoking"
    assert store.get("lung_cancer").extra["instance_of"] == ["Q9"]  # type: ignore[union-attr]


def test_jsonl_with_edges_facts_and_bad_lines(
    tmp_path: Path, store: CorticalStore, bridge: LLMBridge
) -> None:
    rows = [
        json.dumps({
            "name": "Rain", "description": "Falling water", "aliases": ["Rainfall"],
            "facts": {"context": "weather"},
            "edges": [{"target": "Flood", "relation": "causes", "polarity": 1}],
        }),
        "not json", "[1, 2]", "", json.dumps({"description": "nameless"}),
        json.dumps({"title": "Flood", "text": "Too much water"}),
    ]
    path = tmp_path / "facts.jsonl"
    path.write_text("\n".join(rows), encoding="utf-8")
    report = ingest_corpus(store, bridge, path, keep_text=True)
    assert (report.concepts_written, report.malformed, report.skipped) == (2, 2, 1)
    assert store.get("rain").facts["context"] == "weather"  # type: ignore[union-attr]
    assert store.get_edge("rain", "flood").relation == "causes"  # type: ignore[union-attr]
    assert store.resolve_alias("rainfall") == "rain"


@pytest.mark.parametrize("header", ["", "Label\tDefinition\tdomain\taliases\n"])
def test_tsv(tmp_path: Path, store: CorticalStore, bridge: LLMBridge, header: str) -> None:
    path = tmp_path / "facts.tsv"
    path.write_text(
        header + 'Heat pump\tMoves "heat\tenergy\tWarmer|Heater\nlonely\nFern\tA plant\n',
        encoding="utf-8",
    )
    assert detect_format(path) == "tsv"
    report = ingest_corpus(store, bridge, path, keep_text=True)
    assert (report.concepts_written, report.malformed) == (2, 1)
    record = store.get("heat_pump")
    assert record is not None and (record.description, record.family) == ('Moves "heat', "energy")
    assert store.resolve_alias("heater") == "heat_pump"


def test_unknown_and_truncated_inputs(
    tmp_path: Path, store: CorticalStore, bridge: LLMBridge
) -> None:
    unknown = tmp_path / "notes.txt"
    unknown.write_text("just prose", encoding="utf-8")
    with pytest.raises(ValueError, match="--format"):
        ingest_corpus(store, bridge, unknown)
    cut = tmp_path / "cut.xml"
    cut.write_text(WIKI[: WIKI.index("<page><title>São")], encoding="utf-8")
    with pytest.raises(ValueError, match="truncated"):
        ingest_corpus(store, bridge, cut, batch_size=1)
    assert "volcano" in store  # finished batches are kept
    squeezed = tmp_path / "cut.xml.gz"
    squeezed.write_bytes(gzip.compress(WIKI.encode())[:-40])
    with pytest.raises(ValueError, match="truncated"):
        ingest_corpus(store, bridge, squeezed, fmt="wikipedia")


def test_wikitext_is_linear_on_hostile_markup() -> None:
    assert wikitext_lead("{{" * 20_000) == ""
    assert wikitext_lead("[[" * 20_000 + "x") == "x"
    assert wikitext_lead("{{a}} plain {{unclosed") == "plain"
    assert wikitext_lead("<ref>" * 10_000).strip() == ""


# -- pipeline ----------------------------------------------------------------------------------


def test_resume_after_interruption(tmp_path: Path, store: CorticalStore, bridge: LLMBridge) -> None:
    path = tmp_path / "c.jsonl"
    path.write_text(
        "\n".join(json.dumps({"name": f"thing {i}", "description": f"d{i}"}) for i in range(50)),
        encoding="utf-8",
    )

    def stop(report: IngestReport) -> None:
        if report.items_read >= 30:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        ingest_corpus(store, bridge, path, batch_size=10, on_batch=stop)
    assert len(store) == 30
    report = ingest_corpus(store, bridge, path, batch_size=10, resume=True)
    assert (report.resumed_after, report.items_read, len(store)) == (30, 20, 50)
    # Without --resume the file is read again, updating concepts instead of duplicating them.
    again = ingest_corpus(store, bridge, path)
    assert (again.concepts_written, len(store)) == (50, 50)
    store.verify()


def test_same_name_different_things_are_both_kept(store: CorticalStore, bridge: LLMBridge) -> None:
    items = [
        CorpusItem("Java", "an island", source_key="Q1"),
        CorpusItem("Java", "a language", source_key="Q2"),
    ]
    ingest_items(store, bridge, items, keep_text=True)
    assert len(store) == 2
    ingest_items(store, bridge, reversed(items), keep_text=True)  # IDs stay stable whatever the order
    assert len(store) == 2
    assert store.get("java").description == "an island"  # type: ignore[union-attr]


def test_worker_processes_give_identical_results(tmp_path: Path, bridge: LLMBridge) -> None:
    encoder = EncoderMetadata.from_bridge_config(CONFIG)
    probe = bridge.embed(["quartz turbine that cools brine"])[0]
    results = []
    for workers in (1, 2):
        with CorticalStore.create(tmp_path / f"w{workers}", encoder) as store:
            report = ingest_items(
                store, bridge, synthetic_items(300), batch_size=50, workers=workers
            )
            assert report.remote_calls == 0
            results.append([(h.concept_id, round(h.score, 5)) for h in store.search(probe)])
    assert results[0] == results[1]


@pytest.mark.parametrize("fmt", ["wikipedia", "wikidata", "jsonl", "tsv"])
def test_readers_use_bounded_memory(fmt: str) -> None:
    """Reading ten times more data must not need noticeably more memory."""

    class Endless(io.RawIOBase):
        def __init__(self, chunks: Iterator[bytes]) -> None:
            self._chunks, self._rest = chunks, b""

        def readable(self) -> bool:
            return True

        def readinto(self, buffer: Any) -> int:
            self._rest = self._rest or next(self._chunks, b"")
            n = min(len(buffer), len(self._rest))
            buffer[:n], self._rest = self._rest[:n], self._rest[n:]
            return n

    body = "word " * 200

    def source(count: int) -> Iterator[bytes]:
        if fmt == "wikipedia":
            yield b"<mediawiki>"
            for i in range(count):
                yield _page(f"T{i}", f"'''T{i}''' {body}").encode()
            yield b"</mediawiki>"
        elif fmt == "wikidata":
            yield b"[\n"
            for i in range(count):
                yield (_entity(f"Q{i}", f"t{i}", body) + ",\n").encode()
            yield b"]\n"
        elif fmt == "jsonl":
            for i in range(count):
                yield (json.dumps({"name": f"t{i}", "description": body}) + "\n").encode()
        else:
            for i in range(count):
                yield f"t{i}\t{body}\n".encode()

    def peak(count: int) -> int:
        stream = io.BufferedReader(Endless(source(count)))
        tracemalloc.start()
        try:
            seen = sum(1 for _ in READERS[fmt](stream, IngestReport(), language="en"))
            assert seen == count
            return tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

    peak(10)  # warm up caches
    assert peak(3000) < peak(300) + 300_000  # the larger input is over 3 MB


def test_synthetic_corpus_is_deterministic_and_distinct() -> None:
    first = list(synthetic_items(2000))
    assert first[:500] == list(itertools.islice(synthetic_items(2000), 500))
    assert len({i.name for i in first}) == len({i.description for i in first}) == 2000


def test_other_encoders_are_refused(store: CorticalStore) -> None:
    mock = LLMBridge(LLMBridgeConfig(backend="mock", embedding_dim=64))
    with pytest.raises(IncompatibleVectorSpaceError):
        ingest_items(store, mock, synthetic_items(5))
    assert len(store) == 0


# -- command line ------------------------------------------------------------------------------


def test_cli_ingest_info_and_query(tmp_path: Path) -> None:
    runner = CliRunner()
    corpus, brain = tmp_path / "w.xml.bz2", str(tmp_path / "brain")
    corpus.write_bytes(bz2.compress(WIKI.encode()))

    result = runner.invoke(app, ["ingest", brain, str(corpus), "--embedding-dim", "64"])
    assert result.exit_code == 0, result.output
    result = runner.invoke(app, ["ingest", brain, "--synthetic", "50"])  # reuses the store's dim
    assert result.exit_code == 0, result.output

    result = runner.invoke(app, ["brain-info", brain, "--verify", "--compact"])
    assert result.exit_code == 0, result.output
    info = json.loads(result.output)
    assert (info["concepts"], info["verified"], info["delta_rows"]) == (52, True, 0)

    result = runner.invoke(app, ["brain-query", brain, "high mountain with lava", "--top-k", "1"])
    assert result.exit_code == 0 and "volcano" in result.output


def test_cli_reports_errors_plainly(tmp_path: Path) -> None:
    runner, brain = CliRunner(), str(tmp_path / "brain")
    for args in (
        ["ingest", brain],
        ["ingest", brain, str(tmp_path / "missing.jsonl")],
        ["brain-info", str(tmp_path / "nothing")],
        ["brain-query", str(tmp_path / "nothing"), "x"],
        ["migrate-brain", str(tmp_path / "missing.pkl"), brain],
    ):
        result = runner.invoke(app, args)
        assert result.exit_code != 0, args
        assert result.exception is None or isinstance(result.exception, SystemExit), args

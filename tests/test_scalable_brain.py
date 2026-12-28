"""Store-backed brains in the agent, graph, chat, Playground, and CLI, and checkpoint migration."""

from __future__ import annotations

import copy
import json
import pickle
import threading
import urllib.request
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

from monty_lang.cli import app
from monty_lang.learning.knowledge_graph_lm import CausalEdge, ConnectedMontyBrain
from monty_lang.learning.relational_lm import RelationalMontyAgent
from monty_lang.learning.scalable_brain import (
    ScalableMontyAgent,
    ScalableMontyBrain,
    StoreCards,
)
from monty_lang.learning.sparse_sdr_lm import SparseSDRMontyAgent
from monty_lang.llm_bridge import LLMBridge, LLMBridgeConfig
from monty_lang.pipelines.brain_migration import migrate_checkpoint
from monty_lang.pipelines.bulk_ingest import ingest_items, synthetic_items
from monty_lang.storage import (
    ConceptRecord,
    CorticalStore,
    EncoderMetadata,
    IncompatibleVectorSpaceError,
)
from monty_lang.storage.concept_db import ConceptDB
from monty_lang.web.server import (
    IncompatibleBrainError,
    PlaygroundSession,
    start_playground_server,
)

CONFIG = LLMBridgeConfig(backend="local", embedding_dim=256)
N = 300


@pytest.fixture(scope="module")
def corpus(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A small ingested store, copied by each test that needs one."""
    path = tmp_path_factory.mktemp("corpus") / "brain"
    with CorticalStore.create(path, EncoderMetadata.from_bridge_config(CONFIG)) as store:
        ingest_items(store, LLMBridge(CONFIG), synthetic_items(N))
    return path


@pytest.fixture
def brain_dir(corpus: Path, tmp_path: Path) -> Path:
    with CorticalStore.open(corpus, read_only=True) as store:
        return store.snapshot_to(tmp_path / "brain")


@pytest.fixture
def store(brain_dir: Path) -> Iterator[CorticalStore]:
    with CorticalStore.open(brain_dir) as opened:
        yield opened


@pytest.fixture
def session(brain_dir: Path, tmp_path: Path) -> Iterator[PlaygroundSession]:
    opened = PlaygroundSession(CONFIG, initial_brain=brain_dir, runs_root=tmp_path / "runs")
    yield opened
    opened.close()


def _in_memory_twin(path: Path, runs_root: Path) -> PlaygroundSession:
    """The same knowledge as ``path`` in the previous in-memory representation."""
    twin = PlaygroundSession(CONFIG, runs_root=runs_root, auto_load_understanding=False)
    with CorticalStore.open(path, read_only=True) as store:
        records = list(store.db.iter_concepts())
        edges = list(store.db.iter_edges())
    names = [r.concept_id for r in records]
    vectors = twin.bridge.embed([f"{r.name}: {r.description}" for r in records])
    agent = SparseSDRMontyAgent(twin.bridge, num_lms=3, subspace_dim=128, seed=42)
    agent.ingest_batch(names, {"define": vectors.astype(np.float32)})
    graph = ConnectedMontyBrain(twin.bridge)
    graph.concept_descs = {r.concept_id: r.description for r in records}
    graph.edges = {(e.source, e.target): CausalEdge(**asdict(e)) for e in edges}
    for name, vec in zip(names, vectors, strict=True):
        graph.agent.start_episode(mode="train", target_name=name)
        graph.agent.step_text("define", name, embedding=vec)
        graph.agent.end_episode()
    twin.agent, twin.kg_brain = agent, graph
    twin.concept_cards = {r.concept_id: r.to_card() for r in records}
    twin.unified_chat = None
    twin.reset_episode()
    return twin


# -- chat and graph ----------------------------------------------------------------------------


def test_chat_answers_like_the_in_memory_brain(
    session: PlaygroundSession, brain_dir: Path, tmp_path: Path
) -> None:
    items = list(synthetic_items(20))
    (tmp_path / "empty").mkdir()
    twin = _in_memory_twin(brain_dir, tmp_path / "empty")
    exact = [
        f"What is {items[0].name}?",
        f"What happens if {items[0].name} increases?",
        f"Does {items[0].name} increase {items[2].name}?",
        f"Is it true that {items[11].name} decreases {items[12].name}?",
        "What does it cause?",
        f"Why did {items[2].name} drop?",
        "Why?",
        f"Tell me about {items[9].name}",
        "Who won the 1998 world cup?",
    ]
    for question in exact:
        ours, theirs = (s.chat_turn(question)["turn"] for s in (session, twin))
        assert (ours["organ"], ours["reply"]) == (theirs["organ"], theirs["reply"]), question
        assert ours["llm_chat_calls_this_turn"] == 0
    # Margins depend on how many concepts compete, but the recognized concept must not.
    for item in items[1:15:3]:
        ours, theirs = (s.chat_turn(item.description)["turn"] for s in (session, twin))
        assert ours["organ"] == theirs["organ"] == "ltm_lookup"
        assert item.name.replace(" ", "_") in ours["reply"]


def test_chat_finds_concepts_by_alias(session: PlaygroundSession) -> None:
    assert session.store is not None
    session.store.upsert("lung_cancer", description="A malignant tumor.", aliases=["pulmonary_carcinoma"])
    turn = session.chat_turn("What is pulmonary carcinoma?")["turn"]
    assert turn["organ"] == "ltm_lookup" and "malignant tumor" in turn["reply"]


def test_graph_reads_persists_and_quarantines(brain_dir: Path) -> None:
    bridge = LLMBridge(CONFIG)
    hints = [{"source": "heavy rain", "target": "soil erosion", "relation": "increases",
              "polarity": 1, "source_desc": "Lots of rain", "target_desc": "Loss of soil"}]
    with CorticalStore.open(brain_dir) as store:
        brain = ScalableMontyBrain(store, bridge)
        brain.read_paragraph(
            "Heavy rain increases soil erosion.", doc_id="d1", hint_triples=hints, trust_hints=True
        )
        brain.read_paragraph(
            "Heavy rain increases soil erosion.", doc_id="d2", hint_triples=hints, trust_hints=True
        )
        brain.read_paragraph(
            "Heavy rain decreases soil erosion.", doc_id="d3",
            hint_triples=[{**hints[0], "polarity": -1, "relation": "decreases"}], trust_hints=True,
        )
    with CorticalStore.open(brain_dir) as store:
        brain = ScalableMontyBrain(store, bridge)
        edge = brain.edges["heavy_rain", "soil_erosion"]
        assert (edge.polarity, edge.support_count) == (1, 2)
        assert len(brain.quarantined_contradictions) == 1
        proof = brain.reason_multihop(start_clue="heavy rain", target_clue="soil erosion")
        assert proof.found and proof.net_polarity == 1
        assert brain.imprint_missing_concepts() == 0


def test_live_cards_write_through_and_their_copies_do_not(store: CorticalStore) -> None:
    cards = StoreCards(store)
    cards["fern"] = {"family": "plants", "facts": {"define": "green"}}
    card = cards["fern"]
    card["facts"]["context"] = "forests"
    card["is_novel"] = True
    assert cards["fern"] == {
        "family": "plants", "is_novel": True, "facts": {"define": "green", "context": "forests"},
    }

    @dataclass
    class Holder:
        card: dict[str, Any] = field(default_factory=dict)

    for detached in (
        asdict(Holder(card))["card"], copy.deepcopy(card), pickle.loads(pickle.dumps(card)),
    ):
        assert detached == card
        detached["facts"]["define"] = "changed"
        detached["family"] = "changed"
    assert cards["fern"]["facts"]["define"] == "green"
    assert cards["fern"]["family"] == "plants"
    del cards["fern"]
    with pytest.raises(KeyError):
        _ = cards["fern"]


def test_agent_learns_corrections_durably(brain_dir: Path) -> None:
    bridge = LLMBridge(CONFIG)
    cid = next(iter(synthetic_items(1))).name.replace(" ", "_")
    truth, lie = "A quiet pump for warm water", "A loud engine for cold smoke"
    with CorticalStore.open(brain_dir) as store:
        agent = ScalableMontyAgent(store, bridge)
        agent.refine_from_feedback(cid, "define", truth, accepted=False, rejected_text=lie)
        scores = [agent.score_claim(cid, "define", t) for t in (truth, lie)]
        assert scores[0] > scores[1]
    with CorticalStore.open(brain_dir) as store:
        agent = ScalableMontyAgent(store, bridge)
        assert [agent.score_claim(cid, "define", t) for t in (truth, lie)] == pytest.approx(
            scores, rel=0.02  # evidence is scaled up, so int8 rounding is visible in it
        )


def test_opening_and_chatting_never_walks_the_whole_brain(
    brain_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(self: ConceptDB) -> Any:
        raise AssertionError("walked every row of the brain")

    for name in ("iter_cids", "iter_concepts", "iter_edges"):
        monkeypatch.setattr(ConceptDB, name, refuse)
    session = PlaygroundSession(CONFIG, initial_brain=brain_dir, runs_root=tmp_path)
    items = list(synthetic_items(12))
    try:
        for text in (
            f"What is {items[0].name}?", items[4].description, "Why did it drop?",
            f"What happens if {items[0].name} increases?", "hello", "What is a flux capacitor?",
        ):
            json.dumps(session.chat_turn(text))
        json.dumps(session.inspect_concept(items[0].name.replace(" ", "_")))
        json.dumps(session.search_concepts(query="basalt"))
        json.dumps(session.kg_reason(start_clue=items[0].name, target_clue=items[2].name))
        assert session.agent.lms[0].num_concepts < 200  # only a working set is in the columns
    finally:
        session.close()


# -- Playground --------------------------------------------------------------------------------


def test_playground_teach_poke_correct_sleep_fork_and_reload(
    session: PlaygroundSession, brain_dir: Path, tmp_path: Path
) -> None:
    before = session.get_state()
    assert before["concepts_count"] == N
    session.teach_concept(
        name="Glimmer Fern", family="plants",
        facts={"define": "A bioluminescent fern that glows violet.", "structure": "luminous fronds"},
    )
    clue = "a violet fern that is bioluminescent"
    assert "glimmer_fern" in session.chat_turn(clue)["turn"]["reply"]
    found = session.search_concepts(query="violet", family="plants")["concepts"]
    assert [c["concept_id"] for c in found] == ["glimmer_fern"]
    poke = session.poke_claim(concept_id="glimmer_fern", role="define", claim="a steel bridge")
    assert poke["verdict"] == "TACTILE_WALL_REJECTED"
    session.teach_correction_wall(
        concept_id="glimmer_fern", role="define",
        true_claim="A fern that glows violet.", false_claim="A fern that glows red.",
    )
    json.dumps(session.kg_read_paragraph(text="Heavy rain increases soil erosion."))
    json.dumps(session.run_nrem_sleep())
    fork = Path(session.save_fork("my copy")["saved_path"])
    with pytest.raises(TypeError, match="in-memory"):
        session._require_in_memory_brain("Hive-Mind merge")

    # Without any explicit save, a new session on the same directory remembers everything.
    session.close()
    for path in (brain_dir, fork):
        again = PlaygroundSession(CONFIG, initial_brain=path, runs_root=tmp_path / "other")
        try:
            assert "glimmer_fern" in again.chat_turn(clue)["turn"]["reply"]
            assert again.inspect_concept("glimmer_fern")["tactile_planes"]
        finally:
            again.close()


def test_playground_switches_between_store_and_pickle(
    session: PlaygroundSession, brain_dir: Path, tmp_path: Path
) -> None:
    (tmp_path / "empty").mkdir()
    other = PlaygroundSession(CONFIG, runs_root=tmp_path / "empty", auto_load_understanding=False)
    other.teach_concept(name="tiny", family="x", facts={"define": "a tiny thing"})
    pkl = other.save_fork("tiny")["saved_path"]
    assert session.load_brain(pkl)["concepts_count"] == 1
    assert session.store is None
    with CorticalStore.open(brain_dir):  # the lock was released
        with pytest.raises(Exception, match="already open"):
            session.load_brain(brain_dir)
        assert session.get_state()["concepts_count"] == 1  # the failed load changed nothing
    assert session.load_brain(brain_dir)["concepts_count"] == N
    assert session.load_brain(brain_dir)["concepts_count"] == N  # reloading the open brain works


def test_playground_over_http(session: PlaygroundSession) -> None:
    server = start_playground_server(session, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}"
        with urllib.request.urlopen(f"{base}/api/state") as response:
            assert json.load(response)["concepts_count"] == N
        request = urllib.request.Request(
            f"{base}/api/chat",
            data=json.dumps({"message": f"What is {next(iter(synthetic_items(1))).name}?"}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request) as response:
            assert json.load(response)["turn"]["organ"] == "ltm_lookup"
    finally:
        server.shutdown()
        server.server_close()


def test_other_encoders_are_refused(brain_dir: Path, tmp_path: Path, store: CorticalStore) -> None:
    mock = LLMBridgeConfig(backend="mock", embedding_dim=256)
    with pytest.raises(IncompatibleVectorSpaceError):
        ScalableMontyAgent(store, LLMBridge(mock))
    store.close()
    with pytest.raises(IncompatibleBrainError):
        PlaygroundSession(mock, initial_brain=brain_dir, runs_root=tmp_path)


def test_cli_chat_on_a_store(brain_dir: Path) -> None:
    question = f"What is {next(iter(synthetic_items(1))).name}?"
    result = CliRunner().invoke(
        app, ["chat", "--backend", "local", "--memory-file", str(brain_dir)],
        input=f"{question}\nquit\n",
    )
    assert result.exit_code == 0, result.output
    assert "stores airflow" in result.output
    CorticalStore.open(brain_dir).close()  # the lock was released


# -- migration ---------------------------------------------------------------------------------


def _roles(bridge: LLMBridge, n: int) -> tuple[list[str], dict[str, Any]]:
    items = list(synthetic_items(n))
    return [i.name.replace(" ", "_") for i in items], {
        "define": bridge.embed([i.description for i in items]).astype(np.float32),
        "parts": bridge.embed([f"parts of {i.name}" for i in items]).astype(np.float32),
    }


def test_migrated_sparse_brain_recognizes_the_same_concepts(tmp_path: Path) -> None:
    bridge = LLMBridge(CONFIG)
    names, roles = _roles(bridge, 120)
    agent = SparseSDRMontyAgent(bridge, num_lms=3, subspace_dim=128, seed=42)
    agent.ingest_batch(names, roles)
    agent.run_sparse_nrem()  # downscaling must be undone and reapplied
    agent.save(tmp_path / "old.pkl")
    encoder = EncoderMetadata.from_bridge_config(CONFIG)
    report = migrate_checkpoint(tmp_path / "old.pkl", tmp_path / "new", encoder=encoder)
    assert (report.concepts, report.vectors) == (120, 240)
    assert report.min_column_fidelity > 0.995
    with CorticalStore.open(tmp_path / "new", encoder=encoder) as store:
        store.verify()
        stored = store.vectors_of(names)
        unit = roles["define"] / np.linalg.norm(roles["define"], axis=1, keepdims=True)
        assert min(float(stored[n]["define"] @ u) for n, u in zip(names, unit, strict=True)) > 0.99
        migrated = ScalableMontyAgent(store, bridge)
        for name, vec in zip(names[::10], roles["define"][::10], strict=True):
            for a in (agent, migrated):
                a.start_episode()
                assert a.step_text("define", "", embedding=vec).top_concept == name


def test_migrated_knowledge_graph_keeps_cards_edges_and_answers(tmp_path: Path) -> None:
    bridge = LLMBridge(CONFIG)
    brain = ConnectedMontyBrain(bridge)
    for i, (a, b, pol) in enumerate((("rain", "flood", 1), ("flood", "harvest", -1))):
        brain.read_paragraph(
            f"{a} affects {b}.", doc_id=f"d{i}", trust_hints=True,
            hint_triples=[{"source": a, "target": b, "relation": "affects", "polarity": pol,
                           "source_desc": f"about {a}", "target_desc": f"about {b}"}],
        )
    brain.save(tmp_path / "kg.pkl")
    # The checkpoint records its encoder, so none has to be named.
    report = migrate_checkpoint(tmp_path / "kg.pkl", tmp_path / "kg", quantization="float16")
    assert (report.concepts, report.edges) == (3, 2)
    with CorticalStore.open(tmp_path / "kg") as store:
        migrated = ScalableMontyBrain(store, bridge)
        assert dict(migrated.edges.items()) == brain.edges
        assert dict(migrated.concept_descs.items()) == brain.concept_descs
        for b in (brain, migrated):
            proof = b.reason_multihop(start_clue="rain", target_clue="harvest")
            assert proof.found and proof.net_polarity == -1


def test_migrated_dense_agent(tmp_path: Path) -> None:
    bridge = LLMBridge(CONFIG)
    names, roles = _roles(bridge, 30)
    agent = RelationalMontyAgent(bridge, num_lms=3, subspace_dim=96, seed=42)
    for i, name in enumerate(names):
        agent.start_episode(mode="train", target_name=name)
        agent.step_text("define", name, embedding=roles["define"][i].astype(np.float64))
        agent.end_episode()
    agent.save(tmp_path / "dense.pkl")
    encoder = EncoderMetadata.from_bridge_config(CONFIG)
    report = migrate_checkpoint(tmp_path / "dense.pkl", tmp_path / "new", encoder=encoder)
    assert report.vectors == 30 and report.min_column_fidelity > 0.99


def test_migration_refuses_unknown_or_wrong_encoders(tmp_path: Path) -> None:
    bridge = LLMBridge(CONFIG)
    agent = SparseSDRMontyAgent(bridge, num_lms=3, subspace_dim=128, seed=42)
    agent.ingest_batch(["a"], {"define": bridge.embed(["a"]).astype(np.float32)})
    agent.save(tmp_path / "old.pkl")
    with (tmp_path / "old.pkl").open("rb") as f:
        payload = pickle.load(f)
    for key in ("backend", "embedding_model"):
        payload["meta"].pop(key, None)
    with (tmp_path / "bare.pkl").open("wb") as f:
        pickle.dump(payload, f)
    with pytest.raises(ValueError, match="does not record which encoder"):
        migrate_checkpoint(tmp_path / "bare.pkl", tmp_path / "new")
    payload["meta"].update(backend="vertex", embedding_model="gemini-embedding-2")
    with (tmp_path / "cloud.pkl").open("wb") as f:
        pickle.dump(payload, f)
    with pytest.raises(ValueError, match="built with"):
        migrate_checkpoint(
            tmp_path / "cloud.pkl", tmp_path / "new", encoder=EncoderMetadata.from_bridge_config(CONFIG)
        )
    assert not (tmp_path / "new").exists() and not (tmp_path / "new.partial").exists()


def test_ingest_batch_through_the_agent_is_one_commit(store: CorticalStore) -> None:
    agent = ScalableMontyAgent(store, LLMBridge(CONFIG))
    vectors = LLMBridge(CONFIG).embed(["one", "two"]).astype(np.float32)
    agent.ingest_batch(["one", "two"], {"identity": vectors})
    assert set(store.vectors_of(["one"])["one"]) == {"define"}
    bad = vectors.copy()
    bad[1] = np.nan
    with pytest.raises(ValueError):
        agent.ingest_batch(["three", "four"], {"define": bad})
    assert "three" not in store


def test_stale_records_are_not_shared(store: CorticalStore) -> None:
    store.stage_batch([ConceptRecord("solo", "x")], np.ones((1, 256)))
    first, second = store.get("solo"), store.get("solo")
    assert first is not None and second is not None
    first.facts["define"] = "mutated"
    assert second.facts.get("define") != "mutated"

"""One mapped brain behind recognition, the graph, chat, Playground, and CLI; and migration."""

from __future__ import annotations

import itertools
import json
import pickle
import threading
import urllib.request
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

from monty_lang.cli import app
from monty_lang.learning.cortical_brain import RESIDENT_CONCEPTS, CorticalBrain
from monty_lang.learning.cortical_views import CausalEdge, ContradictionEvent
from monty_lang.learning.relational_lm import RelationalMontyAgent
from monty_lang.learning.sparse_sdr_lm import ColumnStack
from monty_lang.llm_bridge import LLMBridge, LLMBridgeConfig
from monty_lang.pipelines.brain_migration import migrate_checkpoint
from monty_lang.pipelines.bulk_ingest import ingest_items, synthetic_items
from monty_lang.storage import (
    ConceptRecord,
    CorticalStore,
    EncoderMetadata,
    IncompatibleVectorSpaceError,
)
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
        ingest_items(store, LLMBridge(CONFIG), synthetic_items(N), keep_text=True)
    return path


@pytest.fixture
def brain_dir(corpus: Path, tmp_path: Path) -> Path:
    with CorticalStore.open(corpus, read_only=True) as store:
        return store.fork(tmp_path / "brain")


@pytest.fixture
def store(brain_dir: Path) -> Iterator[CorticalStore]:
    with CorticalStore.open(brain_dir) as opened:
        yield opened


@pytest.fixture
def session(brain_dir: Path, tmp_path: Path) -> Iterator[PlaygroundSession]:
    opened = PlaygroundSession(CONFIG, initial_brain=brain_dir, runs_root=tmp_path / "runs")
    yield opened
    opened.close()


# -- chat and graph ----------------------------------------------------------------------------


def _agree(ours: dict[str, Any], theirs: dict[str, Any], question: str) -> None:
    assert (ours["organ"], ours["reply"]) == (theirs["organ"], theirs["reply"]), question


def test_a_paged_brain_answers_like_a_resident_one(
    session: PlaygroundSession, tmp_path: Path
) -> None:
    """The same knowledge inside a brain too large to be held in the columns."""
    large = tmp_path / "large"
    with CorticalStore.create(large, EncoderMetadata.from_bridge_config(CONFIG)) as store:
        ingest_items(store, LLMBridge(CONFIG), synthetic_items(N), keep_text=True)
        extra = [ConceptRecord(f"filler_{i}", f"filler text {i}") for i in range(2 * RESIDENT_CONCEPTS)]
        store.stage_batch(extra, np.random.default_rng(0).normal(size=(len(extra), 256)))
        store.compact()
    items = list(synthetic_items(20))
    exact = [
        f"What is {items[0].name}?", f"What happens if {items[0].name} increases?",
        f"Does {items[0].name} increase {items[2].name}?",
        f"Is it true that {items[11].name} decreases {items[12].name}?", "What does it cause?",
        f"Why did {items[2].name} drop?", "Why?", f"Tell me about {items[9].name}",
        "Who won the 1998 world cup?",
    ]
    paged = PlaygroundSession(CONFIG, initial_brain=large, runs_root=tmp_path / "other")
    try:
        for question in exact:
            ours, theirs = (s.chat_turn(question)["turn"] for s in (session, paged))
            _agree(ours, theirs, question)
            assert ours["llm_chat_calls_this_turn"] == 0
        # Margins depend on how many concepts compete, but the recognized concept must not.
        for item in items[1:15:3]:
            for s in (session, paged):
                turn = s.chat_turn(item.description)["turn"]
                assert turn["organ"] == "ltm_lookup"
                assert item.name.replace(" ", "_") in turn["reply"]
        assert paged.brain.lms[0].num_concepts < RESIDENT_CONCEPTS
    finally:
        paged.close()


def test_chat_finds_concepts_by_alias(session: PlaygroundSession) -> None:
    session.brain.store.upsert("lung_cancer", description="A malignant tumor.", aliases=["pulmonary_carcinoma"])
    turn = session.chat_turn("What is pulmonary carcinoma?")["turn"]
    assert turn["organ"] == "ltm_lookup" and "malignant tumor" in turn["reply"]


def test_graph_reads_persists_and_quarantines(brain_dir: Path) -> None:
    bridge = LLMBridge(CONFIG)
    hints = [{"source": "heavy rain", "target": "soil erosion", "relation": "increases",
              "polarity": 1, "source_desc": "Lots of rain", "target_desc": "Loss of soil"}]
    with CorticalStore.open(brain_dir) as store:
        brain = CorticalBrain(bridge, store=store)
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
        brain = CorticalBrain(bridge, store=store)
        edge = brain.edges["heavy_rain", "soil_erosion"]
        assert (edge.polarity, edge.support_count) == (1, 2)
        assert len(brain.quarantined_contradictions) == 1
        proof = brain.reason_multihop(start_clue="heavy rain", target_clue="soil erosion")
        assert proof.found and proof.net_polarity == 1
        assert brain.imprint_missing_concepts() == 0


def test_memory_views_write_through(store: CorticalStore) -> None:
    brain = CorticalBrain(LLMBridge(CONFIG), store=store)
    brain.concept_descs["fern"] = "green"
    assert store.get("fern").description == "green"  # type: ignore[union-attr]
    edge = CausalEdge("fern", "shade", "casts", 1, "", "d1")
    brain.edges["fern", "shade"] = edge
    assert store.get_edge("fern", "shade").polarity == 1  # type: ignore[union-attr]
    edge.polarity = -1  # a decoded copy, not the synapse itself
    assert brain.edges["fern", "shade"].polarity == 1
    del brain.edges["fern", "shade"]
    assert ("fern", "shade") not in brain.edges


def test_agent_learns_corrections_durably(brain_dir: Path) -> None:
    bridge = LLMBridge(CONFIG)
    cid = next(iter(synthetic_items(1))).name.replace(" ", "_")
    truth, lie = "A quiet pump for warm water", "A loud engine for cold smoke"
    with CorticalStore.open(brain_dir) as store:
        agent = CorticalBrain(bridge, store=store)
        agent.refine_from_feedback(cid, "define", truth, accepted=False, rejected_text=lie)
        scores = [agent.score_claim(cid, "define", t) for t in (truth, lie)]
        assert scores[0] > scores[1]
    with CorticalStore.open(brain_dir) as store:
        agent = CorticalBrain(bridge, store=store)
        assert [agent.score_claim(cid, "define", t) for t in (truth, lie)] == pytest.approx(
            scores, rel=0.02  # evidence is scaled up, so int8 rounding is visible in it
        )


def test_opening_and_chatting_never_walks_the_whole_brain(
    brain_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(self: CorticalStore, **_: Any) -> Any:
        raise AssertionError("walked every row of the brain")

    monkeypatch.setattr("monty_lang.learning.cortical_brain.RESIDENT_CONCEPTS", 10)
    for name in ("iter_labels", "iter_concepts", "iter_edges"):
        monkeypatch.setattr(CorticalStore, name, refuse)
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
        assert session.brain.lms[0].num_concepts < 200  # only a working set is in the columns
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

    # Without any explicit save, a new session on the same directory remembers everything.
    session.close()
    for path in (brain_dir, fork):
        again = PlaygroundSession(CONFIG, initial_brain=path, runs_root=tmp_path / "other")
        try:
            assert "glimmer_fern" in again.chat_turn(clue)["turn"]["reply"]
            assert again.inspect_concept("glimmer_fern")["tactile_planes"]
        finally:
            again.close()


def test_playground_switches_between_brains(
    session: PlaygroundSession, brain_dir: Path, tmp_path: Path
) -> None:
    (tmp_path / "empty").mkdir()
    other = PlaygroundSession(CONFIG, runs_root=tmp_path / "empty", auto_load_understanding=False)
    other.teach_concept(name="tiny", family="x", facts={"define": "a tiny thing"})
    tiny = other.save_fork("tiny")["saved_path"]
    assert session.load_brain(tiny)["concepts_count"] == 1
    with CorticalStore.open(brain_dir):  # the lock was released
        with pytest.raises(Exception, match="already open"):
            session.load_brain(brain_dir)
        assert session.get_state()["concepts_count"] == 1  # the failed load changed nothing
    assert session.load_brain(brain_dir)["concepts_count"] == N
    assert session.load_brain(brain_dir)["concepts_count"] == N  # reloading the open brain works
    legacy = tmp_path / "old.pkl"
    legacy.write_bytes(b"")
    with pytest.raises(ValueError, match="migrate-brain"):
        session.load_brain(legacy)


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
        CorticalBrain(LLMBridge(mock), store=store)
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


def test_cli_chat_starts_a_new_brain_and_keeps_it(tmp_path: Path) -> None:
    path = tmp_path / "fresh"
    chat = ["chat", "--backend", "local", "--memory-file", str(path)]
    lines = "Remember that ember_valve is a graphite flue damper.\nquit\n"
    first = CliRunner().invoke(app, chat, input=lines)
    assert first.exit_code == 0, first.output
    again = CliRunner().invoke(app, chat, input="What is ember_valve?\nquit\n")
    assert "graphite" in again.output


# -- forks and Level-2 columns -----------------------------------------------------------------


def test_forks_share_files_but_not_changes(brain_dir: Path) -> None:
    bridge = LLMBridge(CONFIG)
    brain = CorticalBrain(bridge, path=brain_dir)
    fork = brain.clone_fork()
    try:
        ours, theirs = (
            {f.name: f.stat().st_ino for f in b.store.path.rglob("*.mmap")} for b in (brain, fork)
        )
        assert set(ours.values()) == set(theirs.values())  # hard links, not copies
        fork.concept_descs["only_in_fork"] = "new"
        fork.edges["only_in_fork", "effect"] = CausalEdge("only_in_fork", "effect", "makes", 1, "", "f")
        fork.run_nrem_sleep()
        assert "only_in_fork" not in brain.store and len(brain.store) == N
        stats = brain.merge_from(fork, concepts=["only_in_fork", "effect"])
        assert stats["new_concepts"] == 2 and ("only_in_fork", "effect") in brain.edges
    finally:
        fork.close()
        brain.close()


def test_level2_columns_live_in_the_store(tmp_path: Path) -> None:
    bridge = LLMBridge(CONFIG)
    brain = CorticalBrain(bridge, path=tmp_path / "brain")
    for episode in ("red", "blue"):
        chain = [f"{episode}_pump", f"{episode}_flow", f"{episode}_noise"]
        for (a, b), sign in zip(itertools.pairwise(chain), (1, -1), strict=True):
            for cid in (a, b):
                brain.concept_descs[cid] = cid.replace("_", " ")
                brain.register_concept_type(cid, cid.split("_")[1])
            brain.edges[a, b] = CausalEdge(a, b, "changes", sign, "", episode, episodes=[episode])
    mined = brain.run_rem_schema_mining()
    assert mined and mined[0]["edge_polarities"] == [1, -1]
    known = set(brain.known_concepts)
    schemas = {k: v.to_summary_dict() for k, v in brain.schemas.items()}
    brain.close()
    with CorticalStore.open(tmp_path / "brain") as store:
        store.verify()
        assert store.count("hierarchy") > 0 and list(store.iter_labels(level2=True))
        again = CorticalBrain(bridge, store=store)
        assert {k: v.to_summary_dict() for k, v in again.schemas.items()} == schemas
        assert set(again.known_concepts) == known  # Level-2 columns are not mistaken for concepts


# -- migration ---------------------------------------------------------------------------------


def _roles(bridge: LLMBridge, n: int) -> tuple[list[str], dict[str, Any]]:
    items = list(synthetic_items(n))
    return [i.name.replace(" ", "_") for i in items], {
        "define": bridge.embed([i.description for i in items]).astype(np.float32),
        "parts": bridge.embed([f"parts of {i.name}" for i in items]).astype(np.float32),
    }


def _legacy_columns(agent: ColumnStack, meta: dict[str, Any], **extra: Any) -> dict[str, Any]:
    """What the previous in-memory SDR brain pickled."""
    return {
        "format": "sparse_sdr_v1",
        "meta": {"num_lms": 3, "subspace_dim": 128, "sdr_size": 2048, "sdr_k": 24, "seed": 42, **meta},
        "lms": [
            {
                "id_to_name": lm.id_to_name, "role_mean_bias": lm.role_mean_bias, "edges": lm._edges,
                "tactile_planes": lm.tactile_planes, "boundary_vecs": lm.boundary_vecs,
                "roles": {
                    role: {
                        "row_to_cid": st.row_to_cid, "vectors": st.vectors, "sdr_idx": st.sdr_idx,
                        "sib_midpoints": None, "sib_normals": None, "sib_counts": None,
                    }
                    for role, st in lm._roles.items()
                },
            }
            for lm in agent.lms
        ],
        **extra,
    }


def _dump(path: Path, payload: dict[str, Any]) -> Path:
    with path.open("wb") as f:
        pickle.dump(payload, f)
    return path


def test_migrated_sparse_brain_recognizes_the_same_concepts(tmp_path: Path) -> None:
    bridge = LLMBridge(CONFIG)
    names, roles = _roles(bridge, 120)
    agent = ColumnStack(bridge, num_lms=3, subspace_dim=128, seed=42)
    for lm in agent.lms:  # NREM downscaling must be undone and reapplied
        for role in roles:
            bias = np.random.default_rng(1).normal(size=128).astype(np.float32)
            lm.role_mean_bias[role] = bias / np.linalg.norm(bias)
    agent.ingest_batch(names, roles)
    agent.refine_from_feedback(names[0], "define", "a quiet pump", accepted=False, rejected_text="a loud bell")
    cards = {n: {"family": "f", "is_novel": i == 0, "facts": {"define": f"about {n}", "parts": "p"}}
             for i, n in enumerate(names)}
    payload = _legacy_columns(agent, {}, brain_cards=cards, dream_links=[{"concept_a": "x"}])
    encoder = EncoderMetadata.from_bridge_config(CONFIG)
    report = migrate_checkpoint(_dump(tmp_path / "old.pkl", payload), tmp_path / "new", encoder=encoder)
    assert (report.concepts, report.vectors) == (120, 240)
    assert report.min_column_fidelity > 0.995
    with CorticalStore.open(tmp_path / "new", encoder=encoder) as store:
        store.verify()
        record = store.get(names[0])
        assert record is not None and record.is_novel and record.description == f"about {names[0]}"
        assert store.get_meta("dream_links") == [{"concept_a": "x"}]
        stored = store.vectors_of(names)
        unit = roles["define"] / np.linalg.norm(roles["define"], axis=1, keepdims=True)
        cosines = [float(stored[n]["define"] @ u) for n, u in zip(names[1:], unit[1:], strict=True)]
        assert min(cosines) > 0.99
        migrated = CorticalBrain(bridge, store=store)
        for name, vec in zip(names[10::10], roles["define"][10::10], strict=True):
            for a in (agent, migrated):
                a.start_episode()
                assert a.step_text("define", "", embedding=vec).top_concept == name
        verdicts = [migrated.check_claim(names[0], "define", c)["verdict"] for c in ("a quiet pump", "a loud bell")]
        assert verdicts == ["CONFIRMED", "TACTILE_WALL_REJECTED"]


def test_migrated_knowledge_graph_keeps_edges_and_answers(tmp_path: Path) -> None:
    bridge = LLMBridge(CONFIG)
    agent = RelationalMontyAgent(bridge, num_lms=3, subspace_dim=96, seed=42)
    descs = {n: f"about {n}" for n in ("rain", "flood", "harvest")}
    for name, text in descs.items():
        agent.start_episode(mode="train", target_name=name)
        agent.step_text("define", text)
        agent.end_episode()
    edges = {
        (a, b): CausalEdge(a, b, "affects", sign, f"{a} affects {b}.", "d", 2, ["e1"], ["m1"])
        for a, b, sign in (("rain", "flood", 1), ("flood", "harvest", -1))
    }
    refused = ContradictionEvent("d9", "rain", "flood", "affects", 1, "stops", -1, "Rain stops floods.")
    payload = {
        "ltms": [lm.ltm for lm in agent.lms],
        "role_mean_biases": [lm.role_mean_bias for lm in agent.lms],
        "sibling_planes": [lm.sibling_planes for lm in agent.lms],
        "meta": {"embedding_dim": 256, "subspace_dim": 96, "num_lms": 3, "seed": 42,
                 "backend": "local", "embedding_model": bridge.config.embedding_model},
        "concept_descs": descs, "concept_types": {"rain": "weather"}, "edges": edges,
        "quarantined_contradictions": [refused],
    }
    # The checkpoint records its encoder, so none has to be named.
    source = _dump(tmp_path / "kg.pkl", payload)
    report = migrate_checkpoint(source, tmp_path / "kg", quantization="float16")
    assert (report.concepts, report.edges) == (3, 2)
    with CorticalStore.open(tmp_path / "kg") as store:
        migrated = CorticalBrain(bridge, store=store)
        assert {k: asdict(e) for k, e in migrated.edges.items()} == {k: asdict(e) for k, e in edges.items()}
        assert dict(migrated.concept_descs.items()) == descs
        assert migrated.concept_types["rain"] == "weather"
        assert list(migrated.quarantined_contradictions) == [refused]
        proof = migrated.reason_multihop(start_clue="rain", target_clue="harvest")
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
    agent = ColumnStack(bridge, num_lms=3, subspace_dim=128, seed=42)
    agent.ingest_batch(["a"], {"define": bridge.embed(["a"]).astype(np.float32)})
    payload = _legacy_columns(agent, {"embedding_dim": 256})
    _dump(tmp_path / "bare.pkl", payload)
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
    agent = CorticalBrain(LLMBridge(CONFIG), store=store)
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

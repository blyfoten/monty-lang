"""End-to-end proof that Monty runs on ``backend="local"`` with the network unplugged."""

from __future__ import annotations

import json
import logging
import pickle
import socket
import sys
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

from monty_lang.cli import app
from monty_lang.eval.understanding_proof import run_understanding_proof
from monty_lang.learning.knowledge_graph_lm import ConnectedMontyBrain
from monty_lang.llm_bridge import (
    LLMBridge,
    LLMBridgeConfig,
    LocalEncoderUnavailableError,
    LocalGenerationUnavailableError,
    WordSDRSemanticFoldingEncoder,
)
from monty_lang.pipelines.curiosity_explorer import CuriosityExplorer
from monty_lang.pipelines.hive_mind_merge import ForkAssignment
from monty_lang.web.server import (
    IncompatibleBrainError,
    PlaygroundSession,
    start_playground_server,
)

ALLOWED_PORTS: set[int] = set()


@pytest.fixture(scope="module", autouse=True)
def network_attempts() -> Iterator[list[Any]]:
    """Make every connection or DNS lookup raise, and record it even if a caller swallows it."""
    attempts: list[Any] = []
    real_connect = socket.socket.connect
    real_create = socket.create_connection

    def _refuse(target: Any) -> None:
        attempts.append(target)
        raise AssertionError(f"network access attempted: {target}")

    def _is_own_server(address: Any) -> bool:
        return isinstance(address, tuple) and address[1] in ALLOWED_PORTS

    def _connect(self: socket.socket, address: Any) -> None:
        if not _is_own_server(address):
            _refuse(address)
        real_connect(self, address)

    def _create(address: Any, *args: Any, **kwargs: Any) -> socket.socket:
        if not _is_own_server(address):
            _refuse(address)
        # Loopback only: resolve without getaddrinfo so DNS stays blocked.
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        real_connect(sock, address)
        return sock

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(socket.socket, "connect", _connect)
        mp.setattr(socket.socket, "connect_ex", lambda _self, address: _refuse(address))
        mp.setattr(socket, "create_connection", _create)
        mp.setattr(socket, "getaddrinfo", lambda host, *_a, **_k: _refuse(host))
        yield attempts
    assert socket.create_connection is real_create


@pytest.fixture(autouse=True)
def _no_network_attempts(network_attempts: list[Any]) -> Iterator[None]:
    network_attempts.clear()
    yield
    assert network_attempts == []


def _bridge(**kwargs: Any) -> LLMBridge:
    return LLMBridge(LLMBridgeConfig(backend="local", **kwargs))


@pytest.fixture(scope="module")
def shared_session(tmp_path_factory: pytest.TempPathFactory) -> PlaygroundSession:
    return PlaygroundSession(
        LLMBridgeConfig(backend="local"), runs_root=tmp_path_factory.mktemp("runs")
    )


@pytest.fixture
def session(shared_session: PlaygroundSession) -> PlaygroundSession:
    """One auto-loaded brain for the module, with a fresh conversation per test."""
    shared_session.reset_chat()
    return shared_session


def _ask(session: PlaygroundSession, message: str) -> dict[str, Any]:
    # auto_learn is on, as in the UI: a local brain must still never look for a teacher LLM.
    turn = session.chat_turn(message, auto_learn_unknowns=True)["turn"]
    assert turn["llm_chat_calls_this_turn"] == 0
    assert session.bridge.stats.chat_calls == 0
    assert session.bridge.stats.remote_calls == 0
    return turn


def test_the_network_block_really_blocks(network_attempts: list[Any]) -> None:
    with pytest.raises(AssertionError, match="network access attempted"):
        socket.create_connection(("example.com", 443))
    with pytest.raises(AssertionError, match="network access attempted"):
        socket.socket().connect(("192.0.2.1", 443))
    with pytest.raises(AssertionError, match="network access attempted"):
        socket.getaddrinfo("example.com", 443)
    assert len(network_attempts) == 3
    network_attempts.clear()


# =============================================================================
# Bridge
# =============================================================================


@pytest.mark.parametrize("backend", ["local", "local_sdr"])
def test_local_bridge_embeds_in_process(backend: Any) -> None:
    bridge = LLMBridge(LLMBridgeConfig(backend=backend, embedding_dim=128))
    assert bridge.config.backend == "local"
    assert bridge.config.embedding_model == "word_sdr_semantic_folding"
    assert bridge.is_offline
    texts = ["auger speed", "", "ice friction", "auger speed"]
    vecs = bridge.embed(texts)
    assert vecs.shape == (4, 128)
    assert vecs.dtype == np.float64
    assert np.allclose(np.linalg.norm(vecs, axis=1), [1.0, 0.0, 1.0, 1.0])
    calls = bridge.stats.embed_calls
    assert np.array_equal(bridge.embed(texts), vecs)
    assert bridge.stats.embed_calls == calls  # second call came from the cache
    assert bridge.embed([]).shape == (0, 128)
    assert bridge.stats.remote_calls == 0


def test_local_dim_defaults_to_256_but_respects_an_explicit_value() -> None:
    assert LLMBridgeConfig(backend="local").embedding_dim == 256
    assert LLMBridgeConfig(backend="local", embedding_dim=64).embedding_dim == 64
    assert LLMBridgeConfig(backend="mock").embedding_dim == 64


def test_first_seen_queries_encode_under_5ms() -> None:
    bridge = _bridge()
    words = ["glacier", "turbine", "meltwater", "hydraulic", "orchard", "lantern", "copper", "sediment", "violet", "harbor"]
    times: list[float] = []
    for i in range(30):
        before = bridge.stats.total_embed_seconds
        bridge.embed([f"Why did {words[i % 10]}{i} drop when {words[(i * 3 + 1) % 10]}s{i} rose?"])
        times.append((bridge.stats.total_embed_seconds - before) * 1000.0)
    assert float(np.median(times)) < 5.0


def test_generation_is_refused_with_a_clear_error() -> None:
    bridge = _bridge()
    with pytest.raises(LocalGenerationUnavailableError, match="embedding-only.*RAW MONTY"):
        bridge.generate_text("hello")
    with pytest.raises(LocalGenerationUnavailableError):
        bridge.generate_json("hello", LLMBridgeConfig)
    assert bridge.stats.chat_calls == 0


def test_curiosity_never_learns_scripted_mock_answers() -> None:
    explorer = CuriosityExplorer(_bridge())
    with pytest.raises(LocalGenerationUnavailableError, match="teacher LLM"):
        explorer.explore("electric motor", max_turns=2)
    assert explorer.kg_brain.concept_descs == {}


# =============================================================================
# local_onnx
# =============================================================================


def test_onnx_without_runtime_fails_at_construction(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    cfg = LLMBridgeConfig(backend="local_onnx", local_onnx_model="/nope/model.onnx")
    with pytest.raises(LocalEncoderUnavailableError, match="onnxruntime"):
        LLMBridge(cfg)
    result = CliRunner().invoke(app, ["check-bridge", "--backend", "local_onnx"])
    assert result.exit_code == 1
    assert "Local encoder unavailable" in result.output


def test_onnx_fallback_is_opt_in_logged_and_renames_the_space(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    monkeypatch.setenv("MONTY_LOCAL_ONNX_FALLBACK", "1")
    with caplog.at_level(logging.WARNING):
        bridge = LLMBridge(LLMBridgeConfig(backend="local_onnx", embedding_dim=128))
    assert "falling back" in caplog.text
    assert isinstance(bridge.local_encoder, WordSDRSemanticFoldingEncoder)
    assert bridge.config.backend == "local"
    assert bridge.config.embedding_dim == 128


# =============================================================================
# Live chat
# =============================================================================


def test_pronouns_and_all_four_reasoning_routes(session: PlaygroundSession) -> None:
    diagnosis = _ask(session, "Why did auger speed drop?")
    assert diagnosis["organ"] == "root_cause_diagnosis"
    assert diagnosis["brain_trace"]["root_levers"][0]["cause_concept"] == "vortel_ring"
    fix = _ask(session, "And how do I fix it?")
    assert fix["brain_trace"]["resolved_text"] == "And how do I fix auger_speed?"
    assert "INCREASE 'vortel_ring'" in fix["reply"]

    competing = _ask(session, "Compare solar heater and cryo chiller")
    assert competing["organ"] == "competing_causes"
    assert competing["brain_trace"]["verdict"] == "AMBIGUOUS_COMPETING_CAUSES"
    both = _ask(session, "What if they both go down?")
    assert both["organ"] == "competing_causes"

    analogy = _ask(session, "vortel ring is to ice friction as zorblax coil is to ?")
    assert analogy["organ"] == "structural_analogy"
    assert analogy["brain_trace"]["answer"] == "silt_drag"


@pytest.mark.parametrize(
    ("message", "verdict"),
    [
        ("Does brine jacket really increase ice friction?", "CONTRADICTED_SIGN_FLIP"),
        ("Does faster auger speed heat up the vortel ring?", "CONTRADICTED_ROLE_REVERSAL"),
        ("Does cryo chiller cause tank temperature to drop?", "SUPPORTED"),
    ],
)
def test_claim_verification(session: PlaygroundSession, message: str, verdict: str) -> None:
    turn = _ask(session, message)
    assert turn["organ"] == "claim_verification"
    assert turn["brain_trace"]["verdict"] == verdict


def test_teach_recall_paraphrase_and_honest_unknown(tmp_path: Path) -> None:
    session = PlaygroundSession(
        LLMBridgeConfig(backend="local"), runs_root=tmp_path, auto_load_understanding=False
    )
    _ask(session, "Remember that ember_valve is a self-closing graphite flue damper.")
    _ask(session, "Remember that moss_battery is a living cell that stores electricity in damp moss.")
    assert "graphite" in _ask(session, "Tell me about ember_valve")["reply"]
    session.reset_chat()
    match = _ask(session, "Something keeping electricity inside wet moss")
    assert match["brain_trace"]["concept_id"] == "moss_battery"
    assert match["embedded_texts"] >= 1
    assert match["embed_ms_per_text"] > 0.0
    for question in ("Who won the 1998 World Cup?", "best recipe for chocolate cake"):
        assert _ask(session, question)["organ"] == "honest_unknown"


def test_broca_toggle_cannot_reach_an_llm(session: PlaygroundSession) -> None:
    state = session.set_raw_mode(False)
    assert state["raw_mode"] is True
    assert state["voice_available"] is False
    session.raw_mode = False  # even a stale flag must stay LLM-free
    try:
        assert _ask(session, "Why did ash fallout spike?")["organ"] == "root_cause_diagnosis"
        proof = session.kg_reason(
            start_clue="vortel_ring", target_clue="auger_speed", use_broca=True
        )
        assert proof["llm_chat_calls"] == 0
        assert session.step_clue("a graphite damper")["entry"]["reply"]
    finally:
        session.raw_mode = True
    assert session.llm_chat_calls == 0


# =============================================================================
# Understanding brain + Playground
# =============================================================================


def test_understanding_brain_shares_the_query_embedding_space(session: PlaygroundSession) -> None:
    session._ensure_kg_brain()
    assert session.understanding_summary is not None
    assert len(session.understanding_summary.fused_entities) == 4
    kg = session.kg_brain
    assert kg is not None
    assert kg.bridge is session.bridge
    assert "vortel_ring" in kg.agent.known_concepts  # imprinted, not just merged symbolically
    concept, _ = kg.ground_concept(kg.concept_descs["turbine_rpm"])
    assert concept == "turbine_rpm"


def test_http_chat_with_the_network_blocked(session: PlaygroundSession) -> None:
    server = start_playground_server(session, port=0)
    port = server.server_address[1]
    ALLOWED_PORTS.add(port)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _post(path: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}{path}", data=json.dumps(payload).encode(), method="POST"
        )
        try:
            with opener.open(req, timeout=60) as resp:
                return resp.status, json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read())

    try:
        status, body = _post("/api/chat", {"message": "Why did auger speed drop?"})
        assert status == 200
        assert body["turn"]["organ"] == "root_cause_diagnosis"
        assert body["state"]["understanding_brain"]["loaded"] is True
        info = body["state"]["local_encoder"]
        assert info["name"] == "word_sdr_semantic_folding"
        assert info["remote_calls"] == 0
        assert 0.0 < info["mean_encode_ms"] < 5.0
        for path in ("/api/explore", "/api/forager/start"):
            status, body = _post(path, {"topic": "electric motor"})
            assert status == 400
            assert "teacher LLM" in body["error"]
    finally:
        server.shutdown()
        server.server_close()
        ALLOWED_PORTS.discard(port)


def test_hive_fork_without_a_teacher_is_refused() -> None:
    from monty_lang.learning.sparse_sdr_lm import SparseSDRMontyAgent
    from monty_lang.pipelines.hive_mind_merge import run_sparse_hive_mind_merge

    bridge = _bridge()
    with pytest.raises(LocalGenerationUnavailableError, match="teacher LLM"):
        run_sparse_hive_mind_merge(
            embed_bridge=bridge,
            base_agent=SparseSDRMontyAgent(bridge, num_lms=1, subspace_dim=48),
            base_kg=ConnectedMontyBrain(bridge, num_lms=1, subspace_dim=48),
            concept_cards={},
            assignments=[ForkAssignment(fork_id="a", topic="motors")],
        )


def test_brains_from_other_embedding_spaces_are_refused(tmp_path: Path) -> None:
    mock = PlaygroundSession(LLMBridgeConfig(backend="mock"), runs_root=tmp_path)
    mock.teach_concept(name="ember_valve", family="x", facts={"define": "a graphite damper"})
    mock_brain = mock.save_fork("mock_brain")["saved_path"]

    # Auto-discovery skips the foreign brain; asking for it by name is an error.
    local = PlaygroundSession(LLMBridgeConfig(backend="local"), runs_root=tmp_path)
    assert local.brain_path is None
    with pytest.raises(IncompatibleBrainError, match="not comparable"):
        local.load_brain(mock_brain)

    local.teach_concept(name="krell_prism", family="x", facts={"define": "a quartz prism"})
    saved = local.save_fork("local_brain")["saved_path"]
    with open(saved, "rb") as f:
        assert pickle.load(f)["meta"]["backend"] == "local"
    again = PlaygroundSession(LLMBridgeConfig(backend="local"), runs_root=tmp_path)
    assert again.brain_path == saved
    assert again.agent.known_concepts == ["krell_prism"]
    with pytest.raises(IncompatibleBrainError):
        mock.load_brain(saved)


# =============================================================================
# Understanding Proof + CLI
# =============================================================================


def test_understanding_proof_matches_or_beats_mock() -> None:
    local = run_understanding_proof(_bridge())
    mock = run_understanding_proof(LLMBridge(LLMBridgeConfig(backend="mock", embedding_dim=256)))
    assert local.llm_chat_calls_at_test_time == 0
    assert local.remote_calls == 0
    assert 0.0 < local.embed_ms_per_text < 5.0
    assert local.overall_full_monty_acc >= mock.overall_full_monty_acc
    assert local.overall_full_monty_acc > local.overall_flat_vector_acc + 0.4
    for score in local.tests[1:4]:
        assert score.full_monty_acc == 1.0


def test_cli_check_bridge_and_proof(tmp_path: Path) -> None:
    runner = CliRunner()
    check = runner.invoke(app, ["check-bridge", "--backend", "local"])
    assert check.exit_code == 0, check.output
    assert "word_sdr_semantic_folding" in check.output
    assert "Cloud calls: 0" in check.output
    proof = runner.invoke(
        app, ["understanding-proof", "--backend", "local_sdr", "--output-dir", str(tmp_path)]
    )
    assert proof.exit_code == 0, proof.output
    report = json.loads((tmp_path / "understanding_proof.json").read_text())
    assert report["backend"] == "local"
    assert report["remote_calls"] == 0
    assert report["embed_ms_per_text"] > 0.0


# =============================================================================
# Other backends are unchanged
# =============================================================================


def test_mock_backend_is_unchanged() -> None:
    bridge = LLMBridge(LLMBridgeConfig(backend="mock"))
    assert bridge.config.embedding_model == LLMBridgeConfig(backend="vertex").embedding_model
    assert bridge.local_encoder is None
    assert bridge.generate_text("hi") == "Observed linguistic state for: hi"
    assert bridge.stats.chat_calls == 1
    assert bridge.stats.remote_calls == 0
    assert bridge.embed(["auger speed"]).shape == (1, 64)
    assert not LLMBridgeConfig(backend="vertex").is_offline
    assert not LLMBridgeConfig(backend="openai_compat").is_offline

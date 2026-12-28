"""Offline tests: discourse working memory + 0-LLM reasoning skills in live chat, and the
Playground's auto-loaded swarm-fused understanding brain."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from monty_lang.envs.sympy_verifier import MECHANICAL_MATH_LAWS, PERTURBATION_UP_ROLE
from monty_lang.learning.cognitive_router import route_cognitive_intent
from monty_lang.learning.discourse_memory import DiscourseWorkingMemory
from monty_lang.learning.knowledge_graph_lm import ConnectedMontyBrain
from monty_lang.llm_bridge.client import LLMBridge
from monty_lang.llm_bridge.config import LLMBridgeConfig
from monty_lang.pipelines.swarm_understanding import (
    UNDERSTANDING_SWARM_FORKS,
    build_swarm_fused_understanding_brain,
)
from monty_lang.web.server import PlaygroundSession


def _mock_cfg() -> LLMBridgeConfig:
    return LLMBridgeConfig(backend="mock", embedding_dim=64)


@pytest.fixture
def session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> PlaygroundSession:
    """Raw-mode session whose bridge fails the test on any chat-model call."""

    def _no_llm(*_: Any, **__: Any) -> str:
        raise AssertionError("raw mode must not call the chat model")

    monkeypatch.setattr(LLMBridge, "generate_text", _no_llm)
    return PlaygroundSession(_mock_cfg(), runs_root=tmp_path)


def _ask(session: PlaygroundSession, message: str) -> dict[str, Any]:
    turn = session.chat_turn(message, auto_learn_unknowns=False)["turn"]
    assert turn["raw_mode"] is True
    assert turn["llm_chat_calls_this_turn"] == 0
    return turn


def _teach_law(session: PlaygroundSession, law_id: str) -> None:
    law = MECHANICAL_MATH_LAWS[law_id]
    session.agent.start_episode(mode="train", target_name=law_id)
    session.agent.step_text("define", law.initial_define)
    session.agent.step_text(PERTURBATION_UP_ROLE, law.true_perturbation)
    session.agent.end_episode()
    session._hydrate_missing_cards()


# =============================================================================
# The 4 reasoning skills through PlaygroundSession.chat_turn
# =============================================================================


@pytest.mark.parametrize(
    ("message", "root"),
    [
        ("Why did auger speed drop and how do I fix it?", "vortel_ring"),
        ("Why did ash fallout spike?", "cinder_spring"),
    ],
)
def test_root_cause_diagnosis(session: PlaygroundSession, message: str, root: str) -> None:
    turn = _ask(session, message)
    assert turn["organ"] == "root_cause_diagnosis"
    lever = turn["brain_trace"]["root_levers"][0]
    assert lever["cause_concept"] == root
    assert lever["remediation_direction"] == "increase"
    assert f"INCREASE '{root}'" in turn["reply"]
    assert turn["active_concept"] == root


def test_competing_causes(session: PlaygroundSession) -> None:
    turn = _ask(session, "Compare solar heater and cryo chiller")
    assert turn["organ"] == "competing_causes"
    assert turn["brain_trace"]["verdict"] == "AMBIGUOUS_COMPETING_CAUSES"
    assert turn["brain_trace"]["target_concept"] == "tank_temperature"


def test_structural_analogy(session: PlaygroundSession) -> None:
    turn = _ask(session, "vortel ring is to ice friction as zorblax coil is to ?")
    assert turn["organ"] == "structural_analogy"
    assert turn["brain_trace"]["answer"] == "silt_drag"


@pytest.mark.parametrize(
    ("message", "verdict"),
    [
        ("Does brine jacket really increase ice friction?", "CONTRADICTED_SIGN_FLIP"),
        ("Does faster auger speed heat up the vortel ring?", "CONTRADICTED_ROLE_REVERSAL"),
        ("Does cryo chiller cause tank temperature to drop?", "SUPPORTED"),
        ("Does cryo chiller cause tank temperature to rise?", "CONTRADICTED_SIGN_FLIP"),
    ],
)
def test_claim_verification(session: PlaygroundSession, message: str, verdict: str) -> None:
    turn = _ask(session, message)
    assert turn["organ"] == "claim_verification"
    assert turn["brain_trace"]["verdict"] == verdict


def test_trace_is_json_and_holds_route_result_and_memory(session: PlaygroundSession) -> None:
    _ask(session, "Why did auger speed drop?")
    trace = _ask(session, "And how do I fix it?")["brain_trace"]
    json.dumps(trace)
    assert trace["route"]["intent"] == "root_cause_diagnosis"
    assert trace["root_levers"]
    assert trace["resolved_text"] == "And how do I fix auger_speed?"
    assert trace["reference_resolutions"][0]["reference"] == "it"
    assert trace["reference_resolutions"][0]["resolved_to"] == "auger_speed"
    assert trace["working_memory"]["last_skill"] == "root_cause_diagnosis"


def test_broca_mode_verbalizes_the_deterministic_finding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = PlaygroundSession(_mock_cfg(), runs_root=tmp_path)
    chat = session._ensure_unified_chat()
    prompts: list[str] = []

    def _broca(prompt: str, **_: Any) -> str:
        prompts.append(prompt)
        return "Turn up the vortel ring."

    monkeypatch.setattr(chat.bridge, "generate_text", _broca)
    # Everything on this route grounds lexically, so only the patched verbalizer goes live.
    chat.bridge.config = chat.bridge.config.model_copy(update={"backend": "openai_compat"})
    turn = chat.handle_message("Why did auger speed drop?", raw_mode=False)
    assert turn.organ == "root_cause_diagnosis"
    assert turn.reply == "Turn up the vortel ring."
    assert turn.llm_chat_calls_this_turn == len(prompts) == 1
    assert "vortel_ring" in prompts[0]


# =============================================================================
# Cross-turn references
# =============================================================================


@pytest.mark.parametrize(
    ("dialogue", "organ", "resolved"),
    [
        (
            ["Why did auger speed drop?", "And how do I fix it?"],
            "root_cause_diagnosis",
            "And how do I fix auger_speed?",
        ),
        (
            ["Why did auger speed drop?", "What about the opposite?"],
            "root_cause_diagnosis",
            "Why did auger_speed increase?",
        ),
        (
            ["Tell me about tank temperature", "Does solar heater increase it?"],
            "claim_verification",
            "Does solar heater increase tank_temperature?",
        ),
        (
            [
                "Tell me about tank temperature",
                "Does solar heater increase it?",
                "What causes that to drop?",
            ],
            "root_cause_diagnosis",
            "What causes tank_temperature to drop?",
        ),
        (
            ["Compare solar heater and cryo chiller", "What if they both go down?"],
            "competing_causes",
            "What if solar_heater and cryo_chiller both go down?",
        ),
        (
            ["Does brine jacket increase ice friction?", "What about the reverse?"],
            "claim_verification",
            "Does ice_friction increase brine_jacket?",
        ),
        (
            ["Why did auger speed drop?", "Tell me about that lever"],
            "ltm_lookup",
            "Tell me about vortel_ring",
        ),
        (
            [
                "What happens to marrow_lens if kestrel_vane increases?",
                "What about the opposite?",
            ],
            "multihop_reason",
            "What happens to marrow_lens if kestrel_vane decreases?",
        ),
    ],
)
def test_followups_resolve_against_earlier_turns(
    session: PlaygroundSession, dialogue: list[str], organ: str, resolved: str
) -> None:
    turns = [_ask(session, message) for message in dialogue]
    assert turns[-1]["organ"] == organ
    assert turns[-1]["brain_trace"]["resolved_text"] == resolved
    assert turns[-1]["user_text"] == dialogue[-1]


def test_opposite_flips_the_fix_and_flips_back(session: PlaygroundSession) -> None:
    fixes = []
    for message in ("Why did auger speed drop?", "What about the opposite?", "What about the opposite?"):
        lever = _ask(session, message)["brain_trace"]["root_levers"][0]
        fixes.append(lever["remediation_direction"])
    assert fixes == ["increase", "decrease", "increase"]


def test_opposite_of_a_multihop_question_flips_the_cause(session: PlaygroundSession) -> None:
    up = _ask(session, "What happens to marrow_lens if kestrel_vane increases?")
    down = _ask(session, "What about the opposite?")
    assert up["brain_trace"]["net_direction"] == "decreases"
    assert down["brain_trace"]["net_direction"] == "increases"


def test_what_if_it_decreases_spreads_a_downward_push(session: PlaygroundSession) -> None:
    _ask(session, "Tell me about solar heater")
    turn = _ask(session, "What if it decreases?")
    assert turn["organ"] == "multihop_reason"
    effect = turn["brain_trace"]["effects"][0]
    assert (effect["concept"], effect["net_direction"]) == ("tank_temperature", "decreases")


@pytest.mark.parametrize("suffix", ["", " on tank temperature"])
def test_the_other_one_after_a_comparison(session: PlaygroundSession, suffix: str) -> None:
    """No side is in focus after a comparison: start from the second, then alternate."""
    _ask(session, f"Compare solar heater and cryo chiller{suffix}")
    assert _ask(session, "What about the other one?")["active_concept"] == "cryo_chiller"
    assert _ask(session, "What about the other one?")["active_concept"] == "solar_heater"


def test_topic_survives_unrelated_organs(session: PlaygroundSession) -> None:
    _ask(session, "Why did auger speed drop?")
    assert _ask(session, "Please run sleep consolidation now.")["organ"] == "sleep_consolidate"
    turn = _ask(session, "What about the opposite?")
    assert turn["brain_trace"]["resolved_text"] == "Why did auger_speed increase?"


def test_reset_clears_working_memory(session: PlaygroundSession) -> None:
    _ask(session, "Why did auger speed drop?")
    assert session.unified_chat is not None
    assert session.unified_chat.working_memory.entities
    session.reset_chat()
    assert session.unified_chat.working_memory.entities == []
    turn = _ask(session, "And how do I fix it?")
    assert turn["brain_trace"]["reference_resolutions"] == []
    assert turn["organ"] != "root_cause_diagnosis"


@pytest.mark.parametrize(
    "message",
    [
        "What is the effect of caffeine on sleep?",
        "Which machine has a wheel that is round?",
        "What is the opposite of hot?",
        "What did you do the other day?",
        "Is it true that brine jacket lowers ice friction?",
    ],
)
def test_ordinary_phrases_are_not_treated_as_references(message: str) -> None:
    memory = DiscourseWorkingMemory()
    memory.prepare_turn("Tell me about tank_temperature")
    known = {"brine_jacket", "ice_friction"}
    assert memory.resolve_references(message, known_concepts=known).resolved_text == message


def test_direction_words_never_become_entities() -> None:
    """A WordNet-scale LTM stores words like "drop"; they must not capture "it"."""
    memory = DiscourseWorkingMemory()
    res = memory.prepare_turn(
        "Why did auger speed drop and how do I fix it?",
        known_concepts={"drop", "slow_down", "auger_speed"},
    )
    assert res.resolved_text == "Why did auger speed drop and how do I fix auger_speed?"
    assert memory.recent_concepts == ["auger_speed"]


# =============================================================================
# Existing routes keep their behavior
# =============================================================================


def test_existing_routes_are_preserved(session: PlaygroundSession) -> None:
    _teach_law(session, "lever_torque_balance")
    _ask(session, "Why did auger speed drop?")  # working memory is populated

    taught = _ask(session, "Remember that ember_valve is a self-closing graphite flue damper.")
    assert taught["organ"] == "one_shot_teach"
    assert taught["brain_trace"]["concept_id"] == "ember_valve"
    recalled = _ask(session, "Tell me about it")
    assert recalled["organ"] == "ltm_lookup"
    assert "graphite" in recalled["reply"]

    blocked = _ask(session, "Remember that silt_pulse raises kelp_salinity in the tanks.")
    assert blocked["organ"] == "contradiction_blocked"
    assert _ask(session, "Can you solve E = m*v^2/2 for v?")["organ"] == "sympy_solver"
    physics = _ask(session, "Wait, wouldn't tripling a lever handle require more force?")
    assert physics["organ"] == "tactile_check"
    hops = _ask(session, "What happens to marrow_lens if kestrel_vane increases?")
    assert hops["organ"] == "multihop_reason"
    assert hops["brain_trace"]["hops"] == 4


def test_teaching_text_is_never_rewritten(session: PlaygroundSession) -> None:
    _ask(session, "Tell me about tank temperature")
    turn = _ask(session, "Remember that ember_valve is a damper and it cools quickly.")
    assert turn["brain_trace"]["resolved_text"] == turn["user_text"]
    assert turn["brain_trace"]["stored_fact"] == "a damper and it cools quickly."


def test_unknowns_stay_honest(session: PlaygroundSession) -> None:
    outside = _ask(session, "Why did the stock market drop?")
    assert outside["organ"] == "honest_unknown"
    partial = _ask(session, "Does purple unicorn increase tank temperature?")
    assert partial["organ"] == "honest_unknown"
    assert partial["brain_trace"]["ungrounded"] == ["purple unicorn"]


def test_fix_direction_is_not_borrowed_from_another_symptom(session: PlaygroundSession) -> None:
    _ask(session, "Why did ash fallout spike?")
    memory = session._ensure_unified_chat().working_memory
    route = route_cognitive_intent(
        "How do I fix auger speed?", kg_brain=session.kg_brain, working_memory=memory
    )
    assert route is not None
    assert route["observed_direction"] == -1


# =============================================================================
# Swarm-fused understanding brain
# =============================================================================


def test_builder_fuses_aliases_and_mines_schemas() -> None:
    brain, summary = build_swarm_fused_understanding_brain(LLMBridge(_mock_cfg()))
    aliases = {a: c for spec in UNDERSTANDING_SWARM_FORKS for c, a in spec.aliases.items()}
    assert aliases
    assert {f["incoming"]: f["canonical"] for f in summary.fused_entities} == aliases
    assert not set(aliases) & set(brain.concept_descs)
    assert len(summary.forks) == len(UNDERSTANDING_SWARM_FORKS)
    assert (summary.nodes, summary.edges) == (len(brain.concept_descs), len(brain.edges))
    assert set(brain.edges[("vortel_ring", "brine_jacket")].source_models) == {
        "glacier_and_kiln",
        "independent_field_notes",
    }
    assert summary.consensus_edges == 5
    assert summary.conflicts == 0
    assert summary.nrem_sibling_planes > 0
    assert any(len(s["edge_polarities"]) >= 2 for s in summary.schemas_mined)
    assert len(brain.schemas) == len(summary.schemas_mined) >= 2
    assert summary.llm_chat_calls == 0


def test_builder_is_deterministic() -> None:
    runs = [build_swarm_fused_understanding_brain(LLMBridge(_mock_cfg()))[1] for _ in range(2)]
    assert runs[0].to_dict() == runs[1].to_dict()


def test_playground_auto_loads_understanding_next_to_vespera(session: PlaygroundSession) -> None:
    before = session.get_state()["understanding_brain"]
    assert before == {"enabled": True, "loaded": False, "summary": None}

    state = session.chat_turn("Why did auger speed drop?")["state"]
    json.dumps(state)
    assert state["understanding_brain"]["loaded"] is True
    assert state["understanding_brain"]["summary"]["fused_entities"]
    assert state["schemas_count"] >= 2

    assert session.kg_brain is not None
    edges = session.kg_brain.edges
    assert edges[("kestrel_vane", "silt_pulse")].polarity == 1  # Vespera only
    assert edges[("silt_pulse", "kelp_salinity")].polarity == -1
    assert edges[("solar_heater", "tank_temperature")].polarity == 1  # understanding only
    assert ("motor_cortex", "spinal_cord") in edges


def test_auto_load_can_be_disabled(tmp_path: Path) -> None:
    session = PlaygroundSession(_mock_cfg(), runs_root=tmp_path, auto_load_understanding=False)
    kg = session._ensure_kg_brain()
    assert ("kestrel_vane", "silt_pulse") in kg.edges
    assert "solar_heater" not in kg.concept_descs
    assert session.get_state()["understanding_brain"]["enabled"] is False


def test_live_backend_auto_load_makes_no_network_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With Vespera cached on disk, loading and reasoning never touch the live backend."""
    source = PlaygroundSession(_mock_cfg(), runs_root=tmp_path, auto_load_understanding=False)
    source._ensure_kg_brain().save(
        tmp_path / "vertex_multihop_eval" / "vespera_connected_brain.pkl"
    )

    def _no_network(*_: Any, **__: Any) -> Any:
        raise AssertionError("unexpected live backend call")

    monkeypatch.setattr(LLMBridge, "_openai_generate", _no_network)
    monkeypatch.setattr(LLMBridge, "_openai_embed", _no_network)
    cfg = LLMBridgeConfig(backend="openai_compat", embedding_dim=64, api_key="unused")
    session = PlaygroundSession(cfg, runs_root=tmp_path)

    assert _ask(session, "Why did auger speed drop?")["organ"] == "root_cause_diagnosis"
    analogy = _ask(session, "vortel ring is to ice friction as zorblax coil is to ?")
    assert analogy["brain_trace"]["answer"] == "silt_drag"
    assert session.get_state()["schemas_count"] >= 2


def test_vespera_seed_uses_no_chat_calls_on_a_live_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(LLMBridge, "_openai_embed", LLMBridge._mock_embed)
    cfg = LLMBridgeConfig(backend="openai_compat", embedding_dim=64, api_key="unused")
    session = PlaygroundSession(cfg, runs_root=tmp_path)
    kg = session._ensure_kg_brain()
    assert session.bridge.stats.chat_calls == 0
    assert ("amber_moss", "marrow_lens") in kg.edges


def test_symbolic_merge_defers_cortical_imprint() -> None:
    bridge = LLMBridge(_mock_cfg())
    understanding, _ = build_swarm_fused_understanding_brain(bridge)
    base = ConnectedMontyBrain(bridge, num_lms=2, subspace_dim=48, seed=42)
    base.merge_from(understanding, semantic_fusion=False, imprint_cortex=False)
    assert base.agent.known_concepts == []
    assert set(base.schemas) == set(understanding.schemas)
    assert base.imprint_missing_concepts() == len(understanding.concept_descs)
    assert set(base.agent.known_concepts) == set(understanding.concept_descs)

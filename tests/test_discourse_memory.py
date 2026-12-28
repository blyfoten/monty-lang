"""Offline unit tests for DiscourseWorkingMemory and Cognitive Intent Router (0 LLM)."""

from __future__ import annotations

import pytest

from monty_lang.eval.understanding_proof import _seed_understanding_kg
from monty_lang.learning.cognitive_router import (
    execute_cognitive_route,
    ground_phrase_to_kg,
    infer_common_downstream_target,
    route_cognitive_intent,
)
from monty_lang.learning.discourse_memory import DiscourseWorkingMemory
from monty_lang.learning.knowledge_graph_lm import ConnectedMontyBrain
from monty_lang.llm_bridge.client import LLMBridge
from monty_lang.llm_bridge.config import LLMBridgeConfig


def _build_seed_brain() -> ConnectedMontyBrain:
    bridge = LLMBridge(LLMBridgeConfig(backend="mock", embedding_dim=128))
    kg = ConnectedMontyBrain(bridge, num_lms=2, subspace_dim=96, seed=42)
    _seed_understanding_kg(kg)
    return kg


# =============================================================================
# 1. Discourse Working Memory Tests
# =============================================================================


def test_working_memory_bounded_salience_recency_and_reset() -> None:
    wm = DiscourseWorkingMemory(max_entities=3)
    known = {"vortel_ring", "brine_jacket", "ice_friction", "auger_speed"}

    wm.observe_user_turn("Tell me about vortel_ring", known_concepts=known)
    wm.observe_user_turn("Tell me about brine_jacket", known_concepts=known)
    wm.observe_user_turn("Tell me about ice_friction", known_concepts=known)
    wm.observe_user_turn("Tell me about auger_speed", known_concepts=known)

    assert wm.turn_index == 4
    assert len(wm.entities) == 3
    assert wm.active_concept == "auger_speed"
    assert wm.entities[0].entity_id == "auger_speed"
    # Oldest entity was evicted once bounded capacity was exceeded.
    assert "vortel_ring" not in wm.recent_concepts

    snap = wm.snapshot()
    assert snap["active_concept"] == "auger_speed"
    assert len(snap["entities"]) == 3

    wm.reset()
    assert wm.turn_index == 0
    assert wm.active_concept is None
    assert wm.entities == []


def test_working_memory_pronoun_guards_and_cross_turn_resolution() -> None:
    kg = _build_seed_brain()
    wm = DiscourseWorkingMemory()
    known = set(kg.concept_descs.keys())

    # Turn 1: establish tank_temperature
    wm.prepare_turn("What is tank temperature?", known_concepts=known, kg_brain=kg)
    wm.update_from_answer(skill="ltm_lookup", active_concept="tank_temperature", kg_brain=kg)

    # Single-clause pronoun must NOT self-reference solar_heater; must bind to prior tank_temperature!
    res = wm.resolve_references(
        "Does solar heater really increase it?", known_concepts=known, kg_brain=kg
    )
    assert res.had_resolutions
    assert "tank_temperature" in res.resolved_text
    assert res.resolved_text == "Does solar heater really increase tank_temperature?"
    assert res.resolutions[0].kind == "pronoun"
    assert res.resolutions[0].resolved_to == "tank_temperature"

    # Expletive "it" and complementizer "that" must NOT be rewritten!
    res_exp = wm.resolve_references(
        "Is it true that faster plume sieve spin increases ash fallout?",
        known_concepts=known,
        kg_brain=kg,
    )
    assert not res_exp.had_resolutions
    assert res_exp.resolved_text == "Is it true that faster plume sieve spin increases ash fallout?"

    res_rem = wm.resolve_references(
        "Remember that brine jacket lowers ice friction.",
        known_concepts=known,
        kg_brain=kg,
    )
    assert not res_rem.had_resolutions
    assert res_rem.resolved_text == "Remember that brine jacket lowers ice friction."


def test_working_memory_same_turn_clause_anaphora_and_ellipsis() -> None:
    kg = _build_seed_brain()
    wm = DiscourseWorkingMemory()
    known = set(kg.concept_descs.keys())

    # Two-clause same-turn anaphora: "it" binds to "auger_speed" from clause 1.
    res1 = wm.prepare_turn(
        "Why did auger speed drop and how do I fix it?",
        known_concepts=known,
        kg_brain=kg,
    )
    assert "auger_speed" in res1.resolved_text
    assert res1.had_resolutions
    assert res1.resolutions[0].resolved_to == "auger_speed"

    # Now test cross-turn ellipsis: Turn 1 symptom -> Turn 2 "Why did it drop?" -> Turn 3 "And how do I fix it?"
    wm.reset()
    wm.prepare_turn("Ash fallout spiked.", known_concepts=known, kg_brain=kg)
    assert wm.get_entity("ash_fallout") is not None
    assert wm.get_entity("ash_fallout").polarity == 1

    res2 = wm.prepare_turn("Why did it spike?", known_concepts=known, kg_brain=kg)
    assert res2.resolved_text == "Why did ash_fallout spike?"
    route2 = route_cognitive_intent(res2.resolved_text, kg_brain=kg, working_memory=wm)
    assert route2 is not None and route2["intent"] == "root_cause_diagnosis"
    _, organ2, trace2 = execute_cognitive_route(route2, kg, wm)
    assert organ2 == "root_cause_diagnosis"
    assert trace2["root_levers"][0]["cause_concept"] == "cinder_spring"

    # Turn 3: Ellipsis "And how do I fix it?" -> must bind to symptom ash_fallout (NOT root_lever cinder_spring!)
    res3 = wm.prepare_turn("And how do I fix it?", known_concepts=known, kg_brain=kg)
    assert "ash_fallout" in res3.resolved_text
    assert res3.inherited_polarity == 1
    route3 = route_cognitive_intent(res3.resolved_text, kg_brain=kg, working_memory=wm)
    assert route3 is not None
    assert route3["intent"] == "root_cause_diagnosis"
    assert route3["observed_direction"] == 1
    reply3, organ3, _ = execute_cognitive_route(route3, kg, wm)
    assert organ3 == "root_cause_diagnosis"
    assert "cinder_spring" in reply3
    assert "INCREASE" in reply3


def test_working_memory_demonstratives_plural_and_the_opposite() -> None:
    kg = _build_seed_brain()
    wm = DiscourseWorkingMemory()
    known = set(kg.concept_descs.keys())

    # 1) Competing causes -> "they", "the other one", "the opposite" (entity & polarity)
    res1 = wm.prepare_turn("Compare solar heater and cryo chiller", known_concepts=known, kg_brain=kg)
    route1 = route_cognitive_intent(res1.resolved_text, kg_brain=kg, working_memory=wm)
    assert route1 is not None and route1["intent"] == "competing_causes"
    assert route1["target"] == "tank_temperature"
    assert route1["target_inferred"] is True
    reply1, organ1, trace1 = execute_cognitive_route(route1, kg, wm)
    assert organ1 == "competing_causes"
    assert trace1["verdict"] == "AMBIGUOUS_COMPETING_CAUSES"
    assert "AMBIGUOUS_COMPETING_CAUSES" in reply1

    # Plural pronoun "they" -> "solar_heater and cryo_chiller"
    res2 = wm.prepare_turn("What if they both go down?", known_concepts=known, kg_brain=kg)
    assert "solar_heater" in res2.resolved_text and "cryo_chiller" in res2.resolved_text
    route2 = route_cognitive_intent(res2.resolved_text, kg_brain=kg, working_memory=wm)
    assert route2 is not None and route2["intent"] == "competing_causes"
    assert route2["causes"] == [("solar_heater", -1), ("cryo_chiller", -1)]

    # "the other one" with solar_heater mentioned -> resolves to cryo_chiller!
    res3 = wm.prepare_turn(
        "What if solar heater increases and the other one decreases?",
        known_concepts=known,
        kg_brain=kg,
    )
    assert "cryo_chiller" in res3.resolved_text
    assert any(r.kind == "competing_entity" and r.resolved_to == "cryo_chiller" for r in res3.resolutions)
    route3 = route_cognitive_intent(res3.resolved_text, kg_brain=kg, working_memory=wm)
    assert route3 is not None and route3["intent"] == "competing_causes"
    reply3, _, trace3 = execute_cognitive_route(route3, kg, wm)
    assert trace3["verdict"] == "INCREASES"
    assert "INCREASES" in reply3

    # Inline polarity flip: "What if solar heater does the opposite?"
    res4 = wm.resolve_references(
        "What if solar heater does the opposite?", known_concepts=known, kg_brain=kg
    )
    assert "decreases" in res4.resolved_text
    assert res4.resolutions[0].kind == "polarity_flip"
    assert res4.resolutions[0].polarity == -1

    # Entity-level "What about the opposite?" when focused on solar_heater -> cryo_chiller
    wm.update_from_answer(skill="ltm_lookup", active_concept="solar_heater", kg_brain=kg)
    res5 = wm.resolve_references("What about the opposite?", known_concepts=known, kg_brain=kg)
    assert "cryo_chiller" in res5.resolved_text
    assert res5.resolutions[0].kind == "competing_entity"

    # Demonstratives: "that symptom" vs "that lever" after diagnosis
    wm.reset()
    r_diag = route_cognitive_intent("Why did auger speed drop?", kg_brain=kg, working_memory=wm)
    assert r_diag is not None
    execute_cognitive_route(r_diag, kg, wm)

    res_sym = wm.resolve_references("How do I fix that symptom?", known_concepts=known, kg_brain=kg)
    assert "auger_speed" in res_sym.resolved_text
    assert res_sym.resolutions[0].kind == "demonstrative"

    res_lev = wm.resolve_references("Tell me about that lever", known_concepts=known, kg_brain=kg)
    assert "vortel_ring" in res_lev.resolved_text
    assert res_lev.resolutions[0].kind == "demonstrative"

    # Polarity flip after diagnosis: "What about the opposite?" -> auger_speed increase!
    res_opp_diag = wm.resolve_references("What about the opposite?", known_concepts=known, kg_brain=kg)
    assert "auger_speed" in res_opp_diag.resolved_text
    assert "increase" in res_opp_diag.resolved_text
    assert res_opp_diag.resolutions[0].kind == "polarity_flip"
    assert res_opp_diag.inherited_polarity == 1


def test_working_memory_opposite_and_reverse_after_claim_verification() -> None:
    kg = _build_seed_brain()
    wm = DiscourseWorkingMemory()
    known = set(kg.concept_descs.keys())

    # Turn 1: Sign-flip lie
    r1 = route_cognitive_intent("Does brine jacket really increase ice friction?", kg_brain=kg, working_memory=wm)
    assert r1 is not None and r1["intent"] == "claim_verification"
    _, _, t1 = execute_cognitive_route(r1, kg, wm)
    assert t1["verdict"] == "CONTRADICTED_SIGN_FLIP"

    # Turn 2a: "What about the opposite?" -> flips polarity -> SUPPORTED!
    res_opp = wm.resolve_references("What about the opposite?", known_concepts=known, kg_brain=kg)
    assert res_opp.resolved_text == "Does brine_jacket decrease ice_friction?"
    assert res_opp.resolutions[0].kind == "polarity_flip"
    r_opp = route_cognitive_intent(res_opp.resolved_text, kg_brain=kg, working_memory=wm)
    assert r_opp is not None
    _, _, t_opp = execute_cognitive_route(r_opp, kg)
    assert t_opp["verdict"] == "SUPPORTED"

    # Turn 2b: "What about the reverse?" -> swaps cause & effect -> CONTRADICTED_ROLE_REVERSAL!
    res_rev = wm.resolve_references("What about the reverse?", known_concepts=known, kg_brain=kg)
    assert res_rev.resolved_text == "Does ice_friction increase brine_jacket?"
    assert res_rev.resolutions[0].kind == "role_reversal"
    r_rev = route_cognitive_intent(res_rev.resolved_text, kg_brain=kg, working_memory=wm)
    assert r_rev is not None
    _, _, t_rev = execute_cognitive_route(r_rev, kg)
    assert t_rev["verdict"] == "CONTRADICTED_ROLE_REVERSAL"


# =============================================================================
# 2. Cognitive Router & Execution Helper Tests (All 4 Skills + Non-Stealing)
# =============================================================================


@pytest.mark.parametrize(
    "prompt,expected_target,expected_dir,expected_root,expected_fix",
    [
        ("Why did auger speed drop and how do I fix it?", "auger_speed", -1, "vortel_ring", 1),
        ("Why did ash fallout spike?", "ash_fallout", 1, "cinder_spring", 1),
        ("What caused tank temperature to fall?", "tank_temperature", -1, "solar_heater", 1),
        ("auger speed dropped, how can I fix it?", "auger_speed", -1, "vortel_ring", 1),
        ("How do I reduce ash fallout?", "ash_fallout", 1, "cinder_spring", 1),
        ("Diagnose why turbine rpm fell", "turbine_rpm", -1, "zorblax_coil", 1),
    ],
)
def test_route_and_execute_root_cause_diagnosis(
    prompt: str,
    expected_target: str,
    expected_dir: int,
    expected_root: str,
    expected_fix: int,
) -> None:
    kg = _build_seed_brain()
    wm = DiscourseWorkingMemory()
    route = route_cognitive_intent(prompt, kg_brain=kg, working_memory=wm)
    assert route is not None
    assert route["intent"] == "root_cause_diagnosis"
    assert route["observed_direction"] == expected_dir

    reply, organ, trace = execute_cognitive_route(route, kg, wm)
    assert organ == "root_cause_diagnosis"
    assert trace["target_concept"] == expected_target
    assert trace["llm_chat_calls"] == 0
    roots = trace["root_levers"]
    assert any(
        r["cause_concept"] == expected_root and r["remediation_polarity"] == expected_fix
        for r in roots
    )
    assert expected_root in reply


@pytest.mark.parametrize(
    "prompt,expected_verdict,expected_target",
    [
        ("Compare solar heater and cryo chiller", "AMBIGUOUS_COMPETING_CAUSES", "tank_temperature"),
        ("Compare solar heater and cryo chiller on tank temperature", "AMBIGUOUS_COMPETING_CAUSES", "tank_temperature"),
        ("If both solar heater and cryo chiller increase, what happens to tank temperature?", "AMBIGUOUS_COMPETING_CAUSES", "tank_temperature"),
        ("What happens to tank temperature if solar heater and cryo chiller both go up?", "AMBIGUOUS_COMPETING_CAUSES", "tank_temperature"),
        ("If solar heater increases while cryo chiller decreases, what happens to tank temperature?", "INCREASES", "tank_temperature"),
        ("If solar heater decreases and cryo chiller increases, what happens to tank temperature?", "DECREASES", "tank_temperature"),
    ],
)
def test_route_and_execute_competing_causes(
    prompt: str,
    expected_verdict: str,
    expected_target: str,
) -> None:
    kg = _build_seed_brain()
    wm = DiscourseWorkingMemory()
    route = route_cognitive_intent(prompt, kg_brain=kg, working_memory=wm)
    assert route is not None
    assert route["intent"] == "competing_causes"
    assert len(route["causes"]) == 2

    reply, organ, trace = execute_cognitive_route(route, kg, wm)
    assert organ == "competing_causes"
    assert trace["target_concept"] == expected_target
    assert trace["verdict"] == expected_verdict
    assert trace["llm_chat_calls"] == 0
    assert expected_verdict in reply


@pytest.mark.parametrize(
    "prompt,expected_answer",
    [
        ("vortel ring is to ice friction as zorblax coil is to ?", "silt_drag"),
        ("vortel_ring : ice_friction :: zorblax_coil : ?", "silt_drag"),
        ("What is to zorblax coil as ice friction is to vortel ring?", "silt_drag"),
        ("cinder spring is to ash fallout as kestrel dial is to what?", "glare_leak"),
        ("In zorblax coil, what corresponds to auger speed in vortel ring?", "turbine_rpm"),
    ],
)
def test_route_and_execute_structural_analogy(prompt: str, expected_answer: str) -> None:
    kg = _build_seed_brain()
    wm = DiscourseWorkingMemory()
    route = route_cognitive_intent(prompt, kg_brain=kg, working_memory=wm)
    assert route is not None
    assert route["intent"] == "structural_analogy"

    reply, organ, trace = execute_cognitive_route(route, kg, wm)
    assert organ == "structural_analogy"
    assert trace["found"] is True
    assert trace["answer"] == expected_answer
    assert trace["llm_chat_calls"] == 0
    assert expected_answer in reply
    assert wm.active_concept == expected_answer


@pytest.mark.parametrize(
    "prompt,expected_verdict",
    [
        ("Does brine jacket really increase ice friction?", "CONTRADICTED_SIGN_FLIP"),
        ("Is it true that faster plume sieve spin increases ash fallout?", "CONTRADICTED_SIGN_FLIP"),
        ("Does faster auger speed heat up the vortel ring?", "CONTRADICTED_ROLE_REVERSAL"),
        ("True or false: heating the brine jacket lowers ice friction on the drill stem.", "SUPPORTED"),
        ("True or false: heating the vortel ring increases auger speed downstream.", "SUPPORTED"),
        ("Does hand muscle contraction activate the motor cortex?", "CONTRADICTED_ROLE_REVERSAL"),
        ("Does slower plume sieve spin increase ash fallout?", "SUPPORTED"),
    ],
)
def test_route_and_execute_claim_verification(prompt: str, expected_verdict: str) -> None:
    kg = _build_seed_brain()
    wm = DiscourseWorkingMemory()
    route = route_cognitive_intent(prompt, kg_brain=kg, working_memory=wm)
    assert route is not None
    assert route["intent"] == "claim_verification"

    reply, organ, trace = execute_cognitive_route(route, kg, wm)
    assert organ == "claim_verification"
    assert trace["verdict"] == expected_verdict
    assert trace["llm_chat_calls"] == 0
    assert expected_verdict in reply


@pytest.mark.parametrize(
    "existing_prompt",
    [
        "What is a vortel_ring?",
        "Tell me about ember_valve",
        "Remember that ember_valve is a self-closing graphite stove flue damper.",
        "Remember that silt_pulse raises kelp_salinity in the tanks.",
        "What happens to marrow_lens if kestrel_vane increases?",
        "If vortel_ring increases, what happens to auger_speed?",
        "Can you solve E = m*v^2/2 for v?",
        "d/dx(3*x^4)",
        "Wait, wouldn't tripling a lever handle require more force?",
        "Is it true that doubling resistance halves current?",
        "Please run sleep consolidation now.",
        "How does an electric motor work?",
        "What is an electric motor?",
        "Does a bicycle have two wheels?",
    ],
)
def test_router_never_steals_existing_unified_chat_routes(existing_prompt: str) -> None:
    kg = _build_seed_brain()
    wm = DiscourseWorkingMemory()
    known_laws = {
        "lever_torque_balance",
        "gear_ratio_kinematics",
        "hooke_spring_energy",
        "ohm_power_law",
        "power_rule_derivative",
        "bernoulli_venturi",
    }
    route = route_cognitive_intent(
        existing_prompt, kg_brain=kg, working_memory=wm, known_laws=known_laws
    )
    assert route is None, f"Should not have stolen existing route for: {existing_prompt!r} -> {route}"


def test_honest_not_in_memory_for_ungrounded_entities() -> None:
    kg = _build_seed_brain()
    wm = DiscourseWorkingMemory()

    # Unknown entity across all 4 skills -> must return honest_unknown rather than guessing!
    for prompt in (
        "Why did quantum banana drop?",
        "Compare purple unicorn and cosmic waffle",
        "quantum banana is to purple unicorn as cosmic waffle is to ?",
        "Does purple unicorn really increase quantum banana?",
    ):
        route = route_cognitive_intent(prompt, kg_brain=kg, working_memory=wm)
        assert route is not None
        reply, organ, trace = execute_cognitive_route(route, kg, wm)
        assert organ == "honest_unknown"
        assert trace["status"] == "not_in_memory"
        assert "memory" in reply.lower()
        assert trace["llm_chat_calls"] == 0


def test_grounding_and_common_downstream_helpers() -> None:
    kg = _build_seed_brain()
    cid, conf, method = ground_phrase_to_kg("faster plume sieve spin", kg)
    assert cid == "plume_sieve"
    assert conf > 90.0
    assert method == "substring_concept"

    cid_none, _, _ = ground_phrase_to_kg("intergalactic toaster", kg)
    assert cid_none is None

    common = infer_common_downstream_target(["solar heater", "cryo chiller"], kg)
    assert common == "tank_temperature"


def test_multiturn_analogy_then_pronoun_verification() -> None:
    kg = _build_seed_brain()
    wm = DiscourseWorkingMemory()
    known = set(kg.concept_descs.keys())

    # Turn 1: Analogy
    res1 = wm.prepare_turn(
        "vortel ring is to ice friction as zorblax coil is to ?",
        known_concepts=known,
        kg_brain=kg,
    )
    r1 = route_cognitive_intent(res1.resolved_text, kg_brain=kg, working_memory=wm)
    assert r1 is not None
    _, _, t1 = execute_cognitive_route(r1, kg, wm)
    assert t1["answer"] == "silt_drag"

    # Turn 2: Follow-up using pronoun "it" referring to the analogy answer "silt_drag"
    res2 = wm.prepare_turn(
        "Does it really slow down turbine rpm?",
        known_concepts=known,
        kg_brain=kg,
    )
    assert res2.resolved_text == "Does silt_drag really slow down turbine rpm?"
    r2 = route_cognitive_intent(res2.resolved_text, kg_brain=kg, working_memory=wm)
    assert r2 is not None and r2["intent"] == "claim_verification"
    _, organ2, t2 = execute_cognitive_route(r2, kg, wm)
    assert organ2 == "claim_verification"
    assert t2["verdict"] == "SUPPORTED"


def test_multiturn_diagnosis_to_compare_them_and_bare_both_and_spring_guard() -> None:
    kg = _build_seed_brain()
    wm = DiscourseWorkingMemory()
    known = set(kg.concept_descs.keys())
    known_laws = {"hooke_spring_energy", "lever_torque_balance"}

    # Turn 1: Diagnosing tank_temperature finds 2 opposite-polarity root levers -> links them!
    r1 = route_cognitive_intent("What caused tank temperature to fall?", kg_brain=kg, working_memory=wm)
    assert r1 is not None
    _, _, t1 = execute_cognitive_route(r1, kg, wm)
    assert len(t1["root_levers"]) == 2

    # Turn 2: "Compare them" resolves "them" -> "solar_heater and cryo_chiller"!
    res2 = wm.prepare_turn("Compare them", known_concepts=known, kg_brain=kg)
    assert "solar_heater" in res2.resolved_text and "cryo_chiller" in res2.resolved_text
    r2 = route_cognitive_intent(res2.resolved_text, kg_brain=kg, working_memory=wm)
    assert r2 is not None and r2["intent"] == "competing_causes"
    _, _, t2 = execute_cognitive_route(r2, kg, wm)
    assert t2["verdict"] == "AMBIGUOUS_COMPETING_CAUSES"

    # Turn 3: Bare "What if both increase?" expands "both" via active competing pair!
    res3 = wm.resolve_references("What if both increase?", known_concepts=known, kg_brain=kg)
    assert "solar_heater" in res3.resolved_text and "cryo_chiller" in res3.resolved_text
    r3 = route_cognitive_intent(res3.resolved_text, kg_brain=kg, working_memory=wm)
    assert r3 is not None and r3["intent"] == "competing_causes"

    # KG node containing "spring" (cinder_spring) is NOT stolen by hooke_spring_energy law guard!
    r_spring = route_cognitive_intent(
        "Is it true that cinder spring opens flue aperture?",
        kg_brain=kg,
        working_memory=wm,
        known_laws=known_laws,
    )
    assert r_spring is not None and r_spring["intent"] == "claim_verification"
    _, _, t_spring = execute_cognitive_route(r_spring, kg, wm)
    assert t_spring["verdict"] == "SUPPORTED"

    # "What if the opposite happens to auger speed?" rewrites cleanly!
    wm.reset()
    r_auger = route_cognitive_intent("Why did auger speed drop?", kg_brain=kg, working_memory=wm)
    assert r_auger is not None
    execute_cognitive_route(r_auger, kg, wm)
    res_opp = wm.resolve_references(
        "What if the opposite happens to auger speed?", known_concepts=known, kg_brain=kg
    )
    assert res_opp.resolved_text == "Why did auger_speed increase?"
    assert res_opp.inherited_polarity == 1


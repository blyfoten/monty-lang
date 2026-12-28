"""Cortical Intent Column, decaying working memory, and the 0-LLM reasoning skills they drive."""

from __future__ import annotations

import inspect
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from monty_lang.eval.understanding_proof import _seed_understanding_kg
from monty_lang.learning import cortical_intent
from monty_lang.learning.cortical_brain import CorticalBrain
from monty_lang.learning.cortical_intent import WorkingMemory, intent_column, tokenize
from monty_lang.llm_bridge.client import LLMBridge
from monty_lang.llm_bridge.config import LLMBridgeConfig
from monty_lang.pipelines.causal_skills import reason
from monty_lang.pipelines.unified_chat import UnifiedMontyChat

sys.path.insert(0, str(Path(__file__).parent))
from intent_holdout import HELDOUT, score


@pytest.fixture(scope="module")
def brain() -> Iterator[CorticalBrain]:
    bridge = LLMBridge(LLMBridgeConfig(backend="mock", embedding_dim=128))
    built = CorticalBrain(bridge, num_lms=2, subspace_dim=96, seed=42)
    _seed_understanding_kg(built)
    yield built
    built.close()


def _refuse(*_: Any, **__: Any) -> Any:
    raise AssertionError("not expected in these dialogues")


@pytest.fixture
def chat(brain: CorticalBrain) -> UnifiedMontyChat:
    return UnifiedMontyChat(brain, solve_fn=_refuse, sleep_fn=_refuse)


def _say(chat: UnifiedMontyChat, *messages: str) -> tuple[str, dict[str, Any], str]:
    """``(organ, trace, reply)`` of the last message."""
    turn = None
    for message in messages:
        turn = chat.handle_message(message, raw_mode=True, auto_learn_unknowns=False)
        assert turn.llm_chat_calls_this_turn == 0
    assert turn is not None
    return turn.organ, turn.brain_trace, turn.reply


# -- the column itself -------------------------------------------------------------------------


def test_intent_and_memory_stay_small_and_free_of_regexes() -> None:
    source = inspect.getsource(cortical_intent)
    assert len(source.splitlines()) < 300
    assert "import re\n" not in source and "re.compile" not in source


def test_tokens_keep_their_offsets() -> None:
    text = "Why didn't  Auger_speed (rise)?!"
    tokens = tokenize(text)
    assert [t.text for t in tokens] == ["why", "didn't", "auger_speed", "(", "rise", ")?!"]
    assert all(text[t.start : t.end].lower() == t.text for t in tokens)


def test_heldout_paraphrases_are_not_training_sentences_and_mostly_understood(
    brain: CorticalBrain,
) -> None:
    training = {
        " ".join(w for w in words if w != "the")
        for _, words, _ in cortical_intent._load_examples()
    }
    memorized = 0
    for line in HELDOUT.read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            _, words, _, _ = intent_column()._parse(line.split("|")[1].strip(), brain.mentions)
            memorized += " ".join(w for w in words if w != "the") in training
    totals, _ = score(brain)
    right, complete, count = (sum(t[i] for t in totals.values()) for i in range(3))
    assert count - memorized >= 40  # most of the set really is unseen, even as a pattern
    assert right / count >= 0.75
    assert complete / count >= 0.70


def test_an_empty_or_strange_message_is_harmless(chat: UnifiedMontyChat) -> None:
    for text in ("?", "...", "🙂", "a", "zzz qqq xxx", "((((", "-1"):
        # The mock encoder has no semantics, so it may also ask back; it must never act.
        assert _say(chat, text)[0] in ("honest_unknown", "socratic_clarify")


# -- working memory ----------------------------------------------------------------------------


def test_activation_decays_and_capacity_is_bounded() -> None:
    stm = WorkingMemory()
    for i in range(30):
        stm.decay()
        stm.excite(f"c{i}", cause=1.0)
    active = list(stm.activation())
    assert active[0] == "c29"
    assert "c0" not in active and len(active) <= 9
    for _ in range(20):
        stm.decay()
    assert stm.activation() == {}


def test_reset_forgets_everything(chat: UnifiedMontyChat) -> None:
    _say(chat, "Why did auger speed drop?")
    assert chat.working_memory.activation()
    chat.working_memory.reset()
    assert chat.working_memory.activation() == {} and chat.working_memory.focus is None
    organ, trace, _ = _say(chat, "And how do I fix it?")
    assert organ == "honest_unknown" and trace["recalled"] == []


def test_it_is_the_symptom_not_the_lever(chat: UnifiedMontyChat) -> None:
    organ, trace, reply = _say(chat, "Ash fallout spiked.", "Why did it spike?", "And how do I fix it?")
    assert organ == "root_cause_diagnosis"
    assert trace["recalled"] == [{"word": "it", "role": "effect", "concept": "ash_fallout"}]
    assert trace["target_concept"] == "ash_fallout"
    assert "cinder_spring" in reply and "INCREASE" in reply


@pytest.mark.parametrize(
    ("dialogue", "organ", "expected"),
    [
        (["What is tank temperature?", "Does solar heater really increase it?"],
         "claim_verification", {"target": "tank_temperature", "verdict": "SUPPORTED"}),
        (["Compare solar heater and cryo chiller", "What if they both go down?"],
         "competing_causes", {"target_concept": "tank_temperature"}),
        (["Compare solar heater and cryo chiller",
          "What if solar heater increases and the other one decreases?"],
         "competing_causes", {"verdict": "INCREASES"}),
        (["What caused tank temperature to fall?", "Compare them"],
         "competing_causes", {"verdict": "AMBIGUOUS_COMPETING_CAUSES"}),
        (["What caused tank temperature to fall?", "Compare them", "What if both increase?"],
         "competing_causes", {"verdict": "AMBIGUOUS_COMPETING_CAUSES"}),
        (["Does brine jacket really increase ice friction?", "What about the opposite?"],
         "claim_verification", {"verdict": "SUPPORTED"}),
        (["Does brine jacket really increase ice friction?", "What about the reverse?"],
         "claim_verification", {"verdict": "CONTRADICTED_ROLE_REVERSAL"}),
        (["vortel ring is to ice friction as zorblax coil is to ?", "Does it really slow down turbine rpm?"],
         "claim_verification", {"verdict": "SUPPORTED"}),
        (["Why did auger speed drop?", "How do I fix that symptom?"],
         "root_cause_diagnosis", {"target_concept": "auger_speed"}),
        (["Why did auger speed drop?", "Tell me about that lever"], "ltm_lookup", {}),
    ],
)
def test_followups_read_their_referent_from_activation(
    chat: UnifiedMontyChat, dialogue: list[str], organ: str, expected: dict[str, Any]
) -> None:
    got, trace, _ = _say(chat, *dialogue)
    assert got == organ
    assert {k: trace.get(k) for k in expected} == expected


@pytest.mark.parametrize(
    "message",
    [
        "What is the effect of caffeine on sleep?", "Which machine has a wheel that is round?",
        "What is the opposite of hot?", "What did you do the other day?",
        "Is it true that brine jacket lowers ice friction?",
        "Is it true that faster plume sieve spin increases ash fallout?",
    ],
)
def test_ordinary_phrases_do_not_point_back(chat: UnifiedMontyChat, message: str) -> None:
    assert _say(chat, "Tell me about tank_temperature", message)[1]["recalled"] == []


# -- the four skills ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("prompt", "target", "direction", "root"),
    [
        ("Why did auger speed drop and how do I fix it?", "auger_speed", -1, "vortel_ring"),
        ("Why did ash fallout spike?", "ash_fallout", 1, "cinder_spring"),
        ("What caused tank temperature to fall?", "tank_temperature", -1, "solar_heater"),
        ("auger speed dropped, how can I fix it?", "auger_speed", -1, "vortel_ring"),
        ("How do I reduce ash fallout?", "ash_fallout", 1, "cinder_spring"),
        ("Diagnose why turbine rpm fell", "turbine_rpm", -1, "zorblax_coil"),
    ],
)
def test_root_cause_diagnosis(
    chat: UnifiedMontyChat, prompt: str, target: str, direction: int, root: str
) -> None:
    organ, trace, reply = _say(chat, prompt)
    assert organ == "root_cause_diagnosis"
    observed = "increased" if direction > 0 else "decreased"
    assert (trace["target_concept"], trace["observed_direction"]) == (target, observed)
    assert any(r["cause_concept"] == root and r["remediation_polarity"] == 1 for r in trace["root_levers"])
    assert root in reply


@pytest.mark.parametrize(
    ("prompt", "verdict"),
    [
        ("Compare solar heater and cryo chiller", "AMBIGUOUS_COMPETING_CAUSES"),
        ("Compare solar heater and cryo chiller on tank temperature", "AMBIGUOUS_COMPETING_CAUSES"),
        ("If both solar heater and cryo chiller increase, what happens to tank temperature?",
         "AMBIGUOUS_COMPETING_CAUSES"),
        ("What happens to tank temperature if solar heater and cryo chiller both go up?",
         "AMBIGUOUS_COMPETING_CAUSES"),
        ("If solar heater increases while cryo chiller decreases, what happens to tank temperature?",
         "INCREASES"),
        ("If solar heater decreases and cryo chiller increases, what happens to tank temperature?",
         "DECREASES"),
    ],
)
def test_competing_causes(chat: UnifiedMontyChat, prompt: str, verdict: str) -> None:
    organ, trace, reply = _say(chat, prompt)
    assert (organ, trace["target_concept"], trace["verdict"]) == (
        "competing_causes", "tank_temperature", verdict,
    )
    assert verdict in reply


@pytest.mark.parametrize(
    ("prompt", "answer"),
    [
        ("vortel ring is to ice friction as zorblax coil is to ?", "silt_drag"),
        ("vortel_ring : ice_friction :: zorblax_coil : ?", "silt_drag"),
        ("What is to zorblax coil as ice friction is to vortel ring?", "silt_drag"),
        ("cinder spring is to ash fallout as kestrel dial is to what?", "glare_leak"),
        ("In zorblax coil, what corresponds to auger speed in vortel ring?", "turbine_rpm"),
    ],
)
def test_structural_analogy(chat: UnifiedMontyChat, prompt: str, answer: str) -> None:
    organ, trace, reply = _say(chat, prompt)
    assert (organ, trace["found"], trace["answer"]) == ("structural_analogy", True, answer)
    assert answer in reply and chat.working_memory.focus == answer


@pytest.mark.parametrize(
    ("prompt", "verdict"),
    [
        ("Does brine jacket really increase ice friction?", "CONTRADICTED_SIGN_FLIP"),
        ("Is it true that faster plume sieve spin increases ash fallout?", "CONTRADICTED_SIGN_FLIP"),
        ("Does faster auger speed heat up the vortel ring?", "CONTRADICTED_ROLE_REVERSAL"),
        ("True or false: heating the brine jacket lowers ice friction on the drill stem.", "SUPPORTED"),
        ("True or false: heating the vortel ring increases auger speed downstream.", "SUPPORTED"),
        ("Does hand muscle contraction activate the motor cortex?", "CONTRADICTED_ROLE_REVERSAL"),
        ("Does slower plume sieve spin increase ash fallout?", "SUPPORTED"),
        ("Is it true that cinder spring opens flue aperture?", "SUPPORTED"),
    ],
)
def test_claim_verification(chat: UnifiedMontyChat, prompt: str, verdict: str) -> None:
    organ, trace, reply = _say(chat, prompt)
    assert (organ, trace["verdict"]) == ("claim_verification", verdict)
    assert verdict in reply


@pytest.mark.parametrize(
    "prompt",
    [
        "What is a vortel_ring?", "Tell me about ember_valve",
        "Remember that ember_valve is a self-closing graphite stove flue damper.",
        "Remember that silt_pulse raises kelp_salinity in the tanks.",
        "Can you solve E = m*v^2/2 for v?", "d/dx(3*x^4)", "Please run sleep consolidation now.",
        "How does an electric motor work?", "What is an electric motor?",
    ],
)
def test_other_requests_do_not_reach_the_causal_skills(brain: CorticalBrain, prompt: str) -> None:
    stm = WorkingMemory()
    answer = reason(brain, intent_column().read(prompt, brain.mentions, stm), stm)
    assert answer is None or answer.organ == "honest_unknown"


@pytest.mark.parametrize(
    "prompt",
    [
        "Why did quantum banana drop?", "Compare purple unicorn and cosmic waffle",
        "quantum banana is to purple unicorn as cosmic waffle is to ?",
        "Does purple unicorn really increase quantum banana?",
    ],
)
def test_unknown_things_are_admitted(chat: UnifiedMontyChat, prompt: str) -> None:
    organ, _, reply = _say(chat, prompt)
    assert organ == "honest_unknown" and "memory" in reply.lower()


def test_grounding_and_shared_effects(brain: CorticalBrain) -> None:
    assert brain.named_concept("faster plume sieve spin") == "plume_sieve"
    assert brain.named_concept("intergalactic toaster") is None
    assert brain.common_effect(["solar_heater", "cryo_chiller"]) == "tank_temperature"

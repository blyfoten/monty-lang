"""Tests for All 3 Deeper Abstraction Unlocks (Nested EventFrames, Level-N Hierarchy, Predictive Sleep)."""

from __future__ import annotations

from pathlib import Path

from monty_lang.eval.abstraction_unlocks_proof import run_abstraction_unlocks_proof
from monty_lang.learning.cortical_brain import CorticalBrain
from monty_lang.learning.entity_schemas import mine_entity_schemas
from monty_lang.learning.nested_frames import NestedPropositionStore
from monty_lang.llm_bridge.client import LLMBridge
from monty_lang.llm_bridge.config import LLMBridgeConfig
from monty_lang.pipelines.unified_chat import UnifiedMontyChat


def _seed_predictive_multi_schema_brain(tmp_path: Path) -> CorticalBrain:
    """Create a synthetic brain with 4 entity subtypes & cross-relation dependencies for all 3 unlocks."""
    cfg = LLMBridgeConfig(backend="mock", embedding_dim=64)
    bridge = LLMBridge(cfg)
    brain = CorticalBrain(bridge, path=tmp_path / "unlocks_brain")
    store = brain.store
    with store.transaction():
        edges: list[tuple[str, str, str, float, int]] = []
        # 4 distinct geographic regions -> strongly determine country & language!
        geo_specs = [
            ("bavaria", "germany", "german"),
            ("catalonia", "spain", "spanish"),
            ("normandy", "france", "french"),
            ("tuscany", "italy", "italian"),
        ]
        for reg, ctry, lang in geo_specs:
            store.upsert(reg, description=f"{reg.title()} is a region.", family="wiki")
            store.upsert(ctry, description=f"{ctry.title()} is a country.", family="wiki")
            store.upsert(lang, description=f"{lang.title()} is a language.", family="wiki")
            for i in range(12):
                city = f"{reg}_city_{i}"
                store.upsert(city, description=f"{city} is a city in {reg}.", family="wiki")
                edges.extend(
                    [
                        (city, "region", reg, 0.99, 1),
                        (city, "country", ctry, 0.99, 1),
                        (city, "languages", lang, 0.99, 1),
                        (city, "settlement_type", "city", 0.99, 1),
                    ]
                )
        # 2 distinct artistic disciplines -> strongly determine occupation & genre!
        art_specs = [
            ("rock_band", "musician", "rock"),
            ("jazz_club", "musician", "jazz"),
            ("sci_fi_press", "author", "scifi"),
            ("poetry_house", "author", "poetry"),
        ]
        for org, occ, genre in art_specs:
            store.upsert(org, description=f"{org} organization.", family="wiki")
            store.upsert(occ, description=f"{occ} occupation.", family="wiki")
            store.upsert(genre, description=f"{genre} genre.", family="wiki")
            for i in range(10):
                person = f"{org}_person_{i}"
                store.upsert(person, description=f"{person} is a {occ}.", family="wiki")
                edges.extend(
                    [
                        (person, "affiliation", org, 0.99, 1),
                        (person, "occupation", occ, 0.99, 1),
                        (person, "genre", genre, 0.99, 1),
                    ]
                )
        store.add_typed_synapses(edges)
    idx = mine_entity_schemas(store, num_schemas=4, min_cluster_size=4)
    idx.save_to_store(store)
    return brain


def test_all_three_abstraction_unlocks_proof(tmp_path: Path) -> None:
    """All 3 unlocks (Nested EventFrames, Level-N Hierarchy + Depth-3 Power, Predictive Sleep) PASS."""
    brain = _seed_predictive_multi_schema_brain(tmp_path)
    try:
        rep = run_abstraction_unlocks_proof(brain.store, use_default_grammar=False, persist_to_store=True)
        assert rep.llm_calls == 0
        assert rep.unlock1_nested_frames["passed"] is True
        assert rep.unlock1_nested_frames["min_65k_sdr_unbinding_containment"] >= 0.95
        assert rep.unlock2_recursive_hierarchy["passed"] is True
        assert rep.unlock2_recursive_hierarchy["level3_super_schemas"] >= 2
        assert rep.unlock2_recursive_hierarchy["grid_depth3_operator"]["recursion_depth"] == 3
        assert rep.unlock3_predictive_sleep["passed"] is True
        assert rep.unlock3_predictive_sleep["top1_gain_pts"] >= 20.0
        assert rep.passed is True
    finally:
        brain.close()


def test_nested_propositions_in_live_chat_and_persistence(tmp_path: Path) -> None:
    """Teach & query Stage 4 Nested EventFrames directly in 0-LLM Chat and reload from CorticalStore."""
    cfg = LLMBridgeConfig(backend="mock", embedding_dim=64)
    bridge = LLMBridge(cfg)
    brain_dir = tmp_path / "nested_chat_brain"
    brain = CorticalBrain(bridge, path=brain_dir)
    try:
        chat = UnifiedMontyChat(brain, solve_fn=None, sleep_fn=dict, use_default_grammar=False)

        r1 = chat.handle_message(
            "Remember that if supply decreases, then prices rise. "
            "If prices rise, then demand falls. "
            "If temperature increases, then pressure rises unless the valve opens. "
            "Recursion happens when a function calls itself until a base case stops it. "
            "Galileo proved that Earth orbits the Sun.",
            raw_mode=True,
        )
        assert r1.organ == "nested_proposition"
        assert r1.llm_chat_calls_this_turn == 0

        q_chain = chat.handle_message("What happens if supply decreases?", raw_mode=True)
        assert q_chain.organ == "nested_proposition"
        assert "2-Hop" in q_chain.reply
        assert "demand" in q_chain.reply.lower()

        q_guard = chat.handle_message(
            "What happens if temperature increases and the valve opens?", raw_mode=True
        )
        assert q_guard.organ == "nested_proposition"
        assert "suppressed" in q_guard.reply.lower()

        q_ep = chat.handle_message("What did Galileo prove?", raw_mode=True)
        assert q_ep.organ == "nested_proposition"
        assert "earth" in q_ep.reply.lower() and "sun" in q_ep.reply.lower()

        q_stop = chat.handle_message("What stops recursion?", raw_mode=True)
        assert q_stop.organ == "nested_proposition"
        assert "base case" in q_stop.reply.lower()
    finally:
        brain.close()

    # Verify persistence across reload
    brain2 = CorticalBrain(bridge, path=brain_dir)
    try:
        reloaded = NestedPropositionStore.from_store(brain2.store)
        assert len(reloaded.propositions) == 5
    finally:
        brain2.close()

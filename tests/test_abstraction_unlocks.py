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


def test_cross_domain_compare_multilayer_and_structural_analogy(tmp_path: Path) -> None:
    """0-LLM 4-layer intersection: Galileo vs Copernicus, homeostasis vs recursion, causal chain & grid."""
    cfg = LLMBridgeConfig(backend="mock", embedding_dim=64)
    bridge = LLMBridge(cfg)
    brain = CorticalBrain(bridge, path=tmp_path / "compare_brain")
    try:
        store = brain.store
        with store.transaction():
            for cid, desc in (
                ("galileo_galilei", "Galileo Galilei was an Italian astronomer."),
                ("nicolaus_copernicus", "Nicolaus Copernicus was a Renaissance astronomer."),
                ("heliocentrism", "Heliocentrism is the astronomical model."),
                ("astronomer", "An astronomer studies celestial objects."),
                ("university_of_padua", "University of Padua is a university in Italy."),
                ("pisa", "Pisa is a city in Italy."),
                ("torun", "Torun is a city in Poland."),
                ("homeostasis", "Homeostasis is biological equilibrium."),
                ("recursion", "Recursion is self-referential computation."),
            ):
                store.upsert(cid, description=desc, family="wiki")
            store.add_typed_synapses(
                [
                    ("galileo_galilei", "known_for", "heliocentrism", 0.96, 1),
                    ("galileo_galilei", "is_a", "astronomer", 0.96, 1),
                    ("galileo_galilei", "work_institutions", "university_of_padua", 0.99, 1),
                    ("galileo_galilei", "birth_place", "pisa", 0.98, 1),
                    ("nicolaus_copernicus", "known_for", "heliocentrism", 0.98, 1),
                    ("nicolaus_copernicus", "is_a", "astronomer", 0.96, 1),
                    ("nicolaus_copernicus", "alma_mater", "university_of_padua", 0.99, 1),
                    ("nicolaus_copernicus", "birth_place", "torun", 0.97, 1),
                ]
            )

        chat = UnifiedMontyChat(brain, solve_fn=None, sleep_fn=dict, use_default_grammar=False)

        # Teach epistemic propositions (including newly expanded 'proposed that')
        t1 = chat.handle_message("Remember that Galileo proved that Earth orbits the Sun.", raw_mode=True)
        t2 = chat.handle_message("Remember that Copernicus proposed that Earth orbits the Sun.", raw_mode=True)
        assert t1.organ == "nested_proposition"
        assert t2.organ == "nested_proposition"

        q_prop = chat.handle_message("What did Copernicus propose?", raw_mode=True)
        assert q_prop.organ == "nested_proposition"
        assert "earth" in q_prop.reply.lower() and "sun" in q_prop.reply.lower()

        # 1. Multi-angle same-object comparison (Layer 1 shared + cross-rel bridge + Layer 3 shared inner prop)
        c_astro = chat.handle_message("Compare Galileo Galilei and Nicolaus Copernicus.", raw_mode=True)
        assert c_astro.organ == "cross_domain_compare"
        assert c_astro.llm_chat_calls_this_turn == 0
        cmp_d = c_astro.brain_trace["comparison"]
        assert "L1:TypedSynapses" in cmp_d["active_layers"]
        assert "L3:NestedEventFrames" in cmp_d["active_layers"]
        assert any(f["target"] == "heliocentrism" for f in cmp_d["shared_facts"])
        assert any(b["target"] == "university_of_padua" for b in cmp_d["cross_relation_bridges"])
        assert any(d["relation"] == "birth_place" for d in cmp_d["contrasting_facts"])
        assert len(cmp_d["shared_inner_content"]) == 1
        assert cmp_d["shared_inner_content"][0]["sdr_containment"] >= 0.95

        # 2. Cross-domain structural analogy (biology vs CS: WHEN + UNTIL skeleton)
        chat.handle_message(
            "Remember that homeostasis happens when body temperature rises until sweat cools skin.",
            raw_mode=True,
        )
        chat.handle_message(
            "Remember that recursion happens when a function calls itself until a base case stops it.",
            raw_mode=True,
        )
        c_ana = chat.handle_message("Compare homeostasis and recursion.", raw_mode=True)
        assert c_ana.organ == "cross_domain_compare"
        assert c_ana.llm_chat_calls_this_turn == 0
        ana_list = c_ana.brain_trace["comparison"]["structural_analogies"]
        assert len(ana_list) == 1
        assert ana_list[0]["skeleton"] == "WHEN+UNTIL"
        roles = {al["role"] for al in ana_list[0]["role_alignments"]}
        assert roles == {"trigger (WHEN)", "terminator (UNTIL)"}

        # 3. Directed multi-hop conditional connection across domains
        chat.handle_message(
            "Remember that if chronic stress increases, then cortisol rises. "
            "If cortisol rises, then sleep quality drops. "
            "If sleep quality drops, then mood worsens.",
            raw_mode=True,
        )
        c_chain = chat.handle_message("How are chronic stress and mood connected?", raw_mode=True)
        assert c_chain.organ == "cross_domain_compare"
        assert c_chain.llm_chat_calls_this_turn == 0
        assert c_chain.brain_trace["comparison"]["causal_chain"]["hops"] == 3

        # 4. Shared Grid-Cell Reference Frame displacement
        chat.handle_message(
            "Remember that Tuesday comes after Monday. Wednesday comes after Tuesday. "
            "Thursday comes after Wednesday. Friday comes after Thursday. "
            "Saturday comes after Friday. Sunday comes after Saturday. Monday comes after Sunday.",
            raw_mode=True,
        )
        c_grid = chat.handle_message("Compare Friday and Monday.", raw_mode=True)
        assert c_grid.organ == "cross_domain_compare"
        assert c_grid.llm_chat_calls_this_turn == 0
        gf = c_grid.brain_trace["comparison"]["shared_grid_frame"]
        assert gf is not None
        assert gf["forward_steps"] == 3
        assert gf["backward_steps"] == 4
    finally:
        brain.close()

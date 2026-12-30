"""Tests for Phase 0 (Zero-Prose Clean Brain), Phase 1 (Active-Inference Agency), and Phase 2 (0-LLM Cortical Broca)."""

from __future__ import annotations

from pathlib import Path

from monty_lang.eval.agency_proof import run_agency_proof
from monty_lang.eval.broca_proof import run_broca_proof
from monty_lang.learning.cortical_brain import CorticalBrain
from monty_lang.learning.cortical_broca import BrocaFrame, CorticalBrocaModel
from monty_lang.learning.cortical_reader import CorticalGrammarModel, load_conllu
from monty_lang.learning.dialogue_agency import (
    ACTION_TO_ID,
    ActiveDialoguePolicy,
    TurnEvidenceSignals,
)
from monty_lang.llm_bridge.client import LLMBridge
from monty_lang.llm_bridge.config import LLMBridgeConfig
from monty_lang.pipelines.prose_ingest import (
    build_prose_event_frame_store,
    strip_raw_prose_from_event_frames,
)
from monty_lang.pipelines.unified_chat import UnifiedMontyChat
from monty_lang.storage.cortical_store import CorticalStore, EncoderMetadata

_MINI_CONLLU = """\
# text = Marie Curie discovered radium in 1898.
1\tMarie\tMarie\tPROPN\tNNP\tNumber=Sing\t3\tnsubj\t_\t_
2\tCurie\tCurie\tPROPN\tNNP\tNumber=Sing\t1\tflat\t_\t_
3\tdiscovered\tdiscover\tVERB\tVBD\tMood=Ind|Tense=Past|VerbForm=Fin\t0\troot\t_\t_
4\tradium\tradium\tNOUN\tNN\tNumber=Sing\t3\tobj\t_\t_
5\tin\tin\tADP\tIN\t_\t6\tcase\t_\t_
6\t1898\t1898\tNUM\tCD\tNumType=Card\t3\tobl\t_\t_
7\t.\t.\tPUNCT\t.\t_\t3\tpunct\t_\t_

# text = Antonio Meucci did not invent the radio.
1\tAntonio\tAntonio\tPROPN\tNNP\tNumber=Sing\t5\tnsubj\t_\t_
2\tMeucci\tMeucci\tPROPN\tNNP\tNumber=Sing\t1\tflat\t_\t_
3\tdid\tdo\tAUX\tVBD\tMood=Ind|Tense=Past|VerbForm=Fin\t5\taux\t_\t_
4\tnot\tnot\tPART\tRB\t_\t5\tadvmod\t_\t_
5\tinvent\tinvent\tVERB\tVB\tVerbForm=Inf\t0\troot\t_\t_
6\tthe\tthe\tDET\tDT\tDefinite=Def|PronType=Art\t7\tdet\t_\t_
7\tradio\tradio\tNOUN\tNN\tNumber=Sing\t5\tobj\t_\t_
8\t.\t.\tPUNCT\t.\t_\t5\tpunct\t_\t_

# text = The telephone was invented by Antonio Meucci.
1\tThe\tthe\tDET\tDT\tDefinite=Def|PronType=Art\t2\tdet\t_\t_
2\ttelephone\ttelephone\tNOUN\tNN\tNumber=Sing\t4\tnsubj:pass\t_\t_
3\twas\tbe\tAUX\tVBD\tMood=Ind|Number=Sing|Person=3|Tense=Past|VerbForm=Fin\t4\taux:pass\t_\t_
4\tinvented\tinvent\tVERB\tVBN\tTense=Past|VerbForm=Part\t0\troot\t_\t_
5\tby\tby\tADP\tIN\t_\t6\tcase\t_\t_
6\tAntonio\tAntonio\tPROPN\tNNP\tNumber=Sing\t4\tobl:agent\t_\t_
7\tMeucci\tMeucci\tPROPN\tNNP\tNumber=Sing\t6\tflat\t_\t_
8\t.\t.\tPUNCT\t.\t_\t4\tpunct\t_\t_

# text = The engineer never calibrated the valve.
1\tThe\tthe\tDET\tDT\tDefinite=Def|PronType=Art\t2\tdet\t_\t_
2\tengineer\tengineer\tNOUN\tNN\tNumber=Sing\t4\tnsubj\t_\t_
3\tnever\tnever\tADV\tRB\t_\t4\tadvmod\t_\t_
4\tcalibrated\tcalibrate\tVERB\tVBD\tMood=Ind|Tense=Past|VerbForm=Fin\t0\troot\t_\t_
5\tthe\tthe\tDET\tDT\tDefinite=Def|PronType=Art\t6\tdet\t_\t_
6\tvalve\tvalve\tNOUN\tNN\tNumber=Sing\t4\tobj\t_\t_
7\t.\t.\tPUNCT\t.\t_\t4\tpunct\t_\t_
"""


# ---------------------------------------------------------------------------
# Phase 0: Clean-Brain Zero-Prose & Fail-Visibly Tests
# ---------------------------------------------------------------------------


def test_phase0_strip_raw_prose_and_zero_evidence_dependence(tmp_path: Path) -> None:
    """Stripping raw prose leaves only opaque provenance IDs and chat fails visibly on bad bindings."""
    brain_dir = tmp_path / "clean_brain"
    cfg = LLMBridgeConfig(backend="mock", embedding_dim=64)
    enc = EncoderMetadata.from_bridge_config(cfg)
    bridge = LLMBridge(cfg)
    store = CorticalStore.create(brain_dir, encoder=enc)
    brain = CorticalBrain(bridge, store=store, subspace_dim=64, seed=42)
    try:
        brain.store.upsert("telephone", description="A communication device.", family="device")
        brain.store.upsert("october", description="The tenth month of the year.", family="time")
        ef = build_prose_event_frame_store(
            [
                (
                    "telephone",
                    "invent",
                    "invented",
                    "October",
                    "telephone",
                    "",
                    "",
                    1,
                    "Antonio Meucci invented the telephone in 1856.",
                )
            ]
        )
        # First verify build_prose_event_frame_store ALREADY refuses raw prose (stores only wiki:...)
        assert all(ev.startswith("wiki:") for ev in ef._evidence.list if ev)
        # Simulate a legacy pre-Phase-0 brain with raw prose injected, then strip it on disk
        ef._evidence.list[:] = ["Antonio Meucci invented the telephone in 1856."]
        brain.store.set_event_frames(ef)
    finally:
        brain.close()

    stats = strip_raw_prose_from_event_frames(brain_dir, encoder=enc)
    assert stats["replaced"] == 1

    # Reopen and verify zero raw prose strings survive in EventFrameStore
    with CorticalStore.open(brain_dir, encoder=enc, read_only=True) as reopened:
        assert all(ev.startswith("wiki:") for ev in reopened.event_frames._evidence.list if ev)
        inst = reopened.event_frames.get_instance(0)
        assert inst is not None
        assert "Antonio Meucci" not in inst.evidence

    # Chat must score and answer strictly from structured roles (visibly saying October, never Meucci!)
    store2 = CorticalStore.open(brain_dir, encoder=enc, read_only=False)
    brain2 = CorticalBrain(bridge, store=store2, subspace_dim=64, seed=42)
    try:
        chat = UnifiedMontyChat(brain2, solve_fn=lambda **_: {}, sleep_fn=dict)
        res = chat.handle_message("Who invented the telephone?", raw_mode=True)
        assert "october" in res.reply.lower()
        assert "antonio meucci" not in res.reply.lower()
        assert res.brain_trace["agency"]["action"]
    finally:
        brain2.close()


# ---------------------------------------------------------------------------
# Phase 1: Active-Inference Dialogue Policy & Homeostatic Drives Tests
# ---------------------------------------------------------------------------


def test_phase1_agency_proof_passes() -> None:
    """Full falsifiable Phase 1 agency proof must pass all 3 parts."""
    report = run_agency_proof()
    assert report.passed is True
    assert report.policy_ablation["eig"]["accuracy"] >= 0.90
    assert (
        report.policy_ablation["eig"]["trap_hallucination_rate"]
        < report.policy_ablation["fixed"]["trap_hallucination_rate"]
    )
    assert report.drive_autonomy["passed"] is True
    assert report.online_adaptation["passed"] is True


def test_phase1_drives_and_feedback_persist_across_reload(tmp_path: Path) -> None:
    """Homeostatic drives and ActionModelStore updates persist across CorticalStore close/reopen."""
    brain_dir = tmp_path / "persist_brain"
    enc = EncoderMetadata.from_bridge_config(LLMBridgeConfig(backend="mock", embedding_dim=64))
    with CorticalStore.create(brain_dir, encoder=enc) as store:
        store.upsert("mars", description="The fourth planet from the Sun.", family="planet")
        policy = ActiveDialoguePolicy.from_cortical_store(store)
        sig = TurnEvidenceSignals(
            clear_memory_score=0.15,
            unknown_score=0.90,
            can_forage=False,
        )
        dec = policy.select_action(sig)
        assert dec.action in {"ASK_CLARIFICATION", "ABSTAIN", "FORAGE"}
        rel_before = float(policy.store.action_reliabilities[ACTION_TO_ID["ANSWER"]])
        fb = policy.record_feedback("USER_CORRECTED", frame_name="CLEAR_MEMORY", action_name="ANSWER")
        assert fb["updated"] is True
        rel_after = float(fb["new_reliability"])
        assert rel_after < rel_before
        policy.persist_to_cortical_store(store)

    with CorticalStore.open(brain_dir, encoder=enc, read_only=True) as store2:
        policy2 = ActiveDialoguePolicy.from_cortical_store(store2)
        assert policy2.drives.coherence_tension > 0.0
        reloaded_rel = float(policy2.store.action_reliabilities[ACTION_TO_ID["ANSWER"]])
        assert abs(reloaded_rel - rel_after) < 1e-4


# ---------------------------------------------------------------------------
# Phase 2: 0-LLM Learned Cortical Broca & Closed Sensory-Motor Loop Tests
# ---------------------------------------------------------------------------


def test_phase2_broca_mini_train_save_load_and_fail_visibly(tmp_path: Path) -> None:
    """Mini CoNLL-U train -> save -> load parity + zero-template fail-visibly realization."""
    conllu = tmp_path / "mini.conllu"
    conllu.write_text(_MINI_CONLLU, encoding="utf-8")
    sents = load_conllu(conllu)

    broca = CorticalBrocaModel()
    meta = broca.train_from_conllu(sents * 8, epochs=6)
    assert meta["num_plans"] >= 3
    assert broca.neg_word == "not"
    assert broca.neg_bare_word == "never"
    assert broca.passive_prep == "by"

    model_path = tmp_path / "mini_broca.npz"
    broca.save(model_path)
    loaded = CorticalBrocaModel.load(model_path)

    # Corrupted frame must be spoken visibly with October (zero caching)
    corrupted = BrocaFrame(action="invent", agent="October", patient="telephone", polarity=1)
    out = loaded.generate(corrupted, wernicke=None, closed_loop=False)
    assert "october" in out.text.lower()
    assert "invent" in out.text.lower()
    assert "telephone" in out.text.lower()

    # Denial must preserve polarity using UD-learned auxiliary + negation
    denied = BrocaFrame(
        action="invent",
        agent="Antonio Meucci",
        patient="radio",
        polarity=-1,
        dialogue_act="DENY",
    )
    out_neg = loaded.generate(denied, wernicke=None, closed_loop=False)
    assert "not" in out_neg.text.lower() or "never" in out_neg.text.lower()
    assert "antonio meucci" in out_neg.text.lower()


def test_phase2_full_broca_proof_when_models_present() -> None:
    """If trained UD Broca + Wernicke models exist locally, run full closed-loop proof."""
    broca_path = CorticalBrocaModel.discover_default()
    wernicke_path = CorticalGrammarModel.discover_default()
    if broca_path is None or wernicke_path is None:
        return
    broca = CorticalBrocaModel.load(broca_path)
    wernicke = CorticalGrammarModel.load(wernicke_path)
    report = run_broca_proof(
        broca,
        wernicke,
        broca_model_path=str(broca_path),
        wernicke_model_path=str(wernicke_path),
    )
    assert report.passed is True
    assert report.closed_loop_metrics["verified_rate"] >= 0.90
    assert report.closed_loop_metrics["repair_gain"] >= 0.0
    assert report.fail_visibly_proof["passed"] is True


def test_wikilinks_never_hijack_factual_queries_and_typo_rescues_honestly(tmp_path: Path) -> None:
    """Regression test: wikilinks are not causal physics, typed relations ground via LTM, typos rescue cleanly."""
    from monty_lang.storage import EdgeRecord

    brain_dir = tmp_path / "wiki_routing_brain"
    cfg = LLMBridgeConfig(backend="mock", embedding_dim=64)
    enc = EncoderMetadata.from_bridge_config(cfg)
    bridge = LLMBridge(cfg)
    store = CorticalStore.create(brain_dir, encoder=enc)
    brain = CorticalBrain(bridge, store=store, subspace_dim=64, seed=42)
    try:
        store.upsert("eiffel_tower", description="The Eiffel Tower is a wrought-iron landmark in Paris.", family="wikipedia")
        store.upsert("paris", description="Paris is the capital city of France and the largest city in France.", family="wikipedia")
        store.upsert("france", description="France is a country in Western Europe.", family="wikipedia")
        store.upsert("location", description="In geography, location is the place used to identify a point on Earth.", family="wikipedia")
        store.upsert("city", description="A city is a place where many people live close together.", family="wikipedia")
        store.upsert("spain", description="Spain is a country in Europe.", family="wikipedia")
        store.upsert("spanish_language", description="Spanish is a Romance language.", family="wikipedia")
        store.upsert("language", description="Language is how humans communicate.", family="wikipedia")
        store.upsert("computer_science", description="Study of computation.", family="wikipedia")
        store.upsert("nicolas_sarkozy", description="Former president of France.", family="wikipedia")

        # Add untyped Wikipedia hyperlinks (must NEVER fire root_cause_diagnosis or multihop_reason!)
        store.put_edge(EdgeRecord("nicolas_sarkozy", "paris", relation="wikilink", polarity=1))
        store.put_edge(EdgeRecord("paris", "eiffel_tower", relation="wikilink", polarity=1))
        store.put_edge(EdgeRecord("language", "computer_science", relation="wikilink", polarity=1))

        # Add typed factual synapses
        store.add_typed_synapses(
            [
                ("eiffel_tower", "location", "france", 0.99, 1),
                ("eiffel_tower", "location", "paris", 0.98, 1),
                ("spain", "languages", "spanish_language", 0.99, 1),
            ]
        )
        # Add an 'install' EventFrame on eiffel_tower to prove 'tall' never substring-matches 'install'
        ef = build_prose_event_frame_store(
            [
                ("eiffel_tower", "install", "installed", "1887", "temporary installation", "", "for World Fair", 1, ""),
            ]
        )
        store.set_event_frames(ef)

        chat = UnifiedMontyChat(brain, solve_fn=lambda **_: {}, sleep_fn=dict)

        r1 = chat.handle_message("Where can I find the Eiffel tower?", raw_mode=True)
        assert r1.organ == "typed_fact_lookup"
        assert "paris" in r1.reply.lower()

        r2 = chat.handle_message("In what city can I find the eiffel tower?", raw_mode=True)
        assert r2.organ == "typed_fact_lookup"
        assert r2.brain_trace["typed_facts"][0]["targets"][0]["concept"] == "paris"

        r3 = chat.handle_message("What language do they speak in Spain?", raw_mode=True)
        assert r3.organ == "typed_fact_lookup"
        assert "spanish language" in r3.reply.lower()

        r4 = chat.handle_message("How tall is the eiffel ptower?", raw_mode=True)
        assert r4.organ == "honest_unknown"
        assert r4.active_concept == "eiffel_tower"
        assert r4.brain_trace["agency"]["action"] == "ABSTAIN"
    finally:
        brain.close()


def test_reading_tutor_alignment_and_col5_lemmatizer(tmp_path: Path) -> None:
    """Span alignment, Column 5 UD-learned lemmatizer, and save/load parity work 0-LLM."""
    from monty_lang.learning.reading_tutor import (
        TutorFact,
        TutorParagraphExample,
        align_tutor_examples_to_supervision,
    )

    conllu = tmp_path / "mini.conllu"
    conllu.write_text(_MINI_CONLLU, encoding="utf-8")
    sents = load_conllu(conllu)

    tutor_ex = TutorParagraphExample(
        title="Eiffel Tower",
        split="train",
        difficulty_score=4.2,
        sentences=["The Eiffel Tower, built in 1889, is 330 metres tall."],
        facts=[
            TutorFact(
                sent_idx=0,
                frame_type="ATTRIBUTE",
                subject="Eiffel Tower",
                action_lemma="tall",
                object="330 metres",
                subject_span="Eiffel Tower",
                predicate_span="tall",
                object_span="330 metres",
            )
        ],
    )
    aligned = align_tutor_examples_to_supervision([tutor_ex])
    assert len(aligned) == 1
    assert aligned[0]["predicates"][0]["action_lemma"] == "tall"

    model = CorticalGrammarModel(sdr_bits=4096, bits_per_feat=2)
    stats = model.train_from_conllu(sents * 6, tutor_aligned=aligned, epochs=6, batch_size=64)
    assert stats["tutor_sentences"] == 1
    assert model.lemmatize("discovered", "VERB") == "discover"
    assert model.lemmatize("invented", "VERB") == "invent"

    saved = model.save(tmp_path / "upgraded_reader.npz")
    reloaded = CorticalGrammarModel.load(saved)
    assert reloaded.lemmatize("discovered", "VERB") == "discover"
    assert reloaded.lemma_column is not None


def test_round2_relative_pronouns_numbers_and_broca_tutor_enrichment(tmp_path: Path) -> None:
    """Verify thousands-separated numbers, relative-pronoun resolution, and Broca tutor enrichment."""
    from monty_lang.learning.cortical_reader import (
        CorticalReadingSession,
        tokenize_sentence,
    )
    from monty_lang.learning.reading_tutor import TutorFact

    assert "1,750,000" in tokenize_sentence("It has a population of around 1,750,000 people.")

    # Broca tutor enrichment learns irregular encyclopedia verbs cleanly
    conllu = tmp_path / "mini_b.conllu"
    conllu.write_text(_MINI_CONLLU, encoding="utf-8")
    sents = load_conllu(conllu)
    tf = TutorFact(
        sent_idx=0,
        frame_type="EVENT",
        subject="J. K. Rowling",
        action_lemma="write",
        object="Harry Potter",
        predicate_span="wrote",
        simple_english="J. K. Rowling wrote Harry Potter.",
    )
    broca = CorticalBrocaModel()
    broca.train_from_conllu(sents * 6, tutor_facts=[tf], epochs=6)
    assert broca.inflect_verb("write", "PastFin") == "wrote"

    # If trained Round-2 Wernicke model is present locally, verify relative pronoun & clause inheritance 0-LLM
    w_path = CorticalGrammarModel.discover_default()
    if w_path is not None:
        w = CorticalGrammarModel.load(w_path)
        sess = CorticalReadingSession(w)
        evs = sess.read_passage(
            "Tony Blair is a British politician who served as Prime Minister of the United Kingdom."
        )
        assert any(ev.action_stem == "serve" and "blair" in ev.agent.lower() for ev in evs)


def _seed_two_archetype_brain(tmp_path: Path, backend: str = "mock") -> tuple[CorticalBrain, Path]:
    """Create a synthetic brain with distinct Country and Author entity archetypes."""
    from monty_lang.learning.entity_schemas import mine_entity_schemas

    cfg = LLMBridgeConfig(backend=backend, embedding_dim=64)  # type: ignore[arg-type]
    bridge = LLMBridge(cfg)
    brain_dir = tmp_path / f"schema_brain_{backend}"
    brain = CorticalBrain(bridge, path=brain_dir)
    store = brain.store
    with store.transaction():
        store.upsert("country", description="A country is a sovereign state.", family="wikipedia")
        store.upsert("writer", description="A writer is a person who writes books.", family="wikipedia")
        for i, name in enumerate(("spain", "france", "italy", "japan", "brazil")):
            cap = f"capital_{i}"
            lang = f"lang_{i}"
            cur = f"currency_{i}"
            store.upsert(name, description=f"{name.title()} is a country in the world.", family="wikipedia")
            store.upsert(cap, description=f"{cap} is a capital city.", family="wikipedia")
            store.upsert(lang, description=f"{lang} is a language.", family="wikipedia")
            store.upsert(cur, description=f"{cur} is a currency.", family="wikipedia")
            store.add_typed_synapses(
                [
                    (name, "is_a", "country", 0.99, 1),
                    (name, "capital", cap, 0.99, 1),
                    (name, "languages", lang, 0.99, 1),
                    (name, "currency", cur, 0.99, 1),
                ]
            )
        for i, name in enumerate(("jane_austen", "mark_twain", "leo_tolstoy", "george_orwell", "virginia_woolf")):
            bp = f"town_{i}"
            aw = f"prize_{i}"
            wk = f"novel_{i}"
            store.upsert(name, description=f"{name.replace('_', ' ').title()} was an author and writer.", family="wikipedia")
            store.upsert(bp, description=f"{bp} is a birthplace town.", family="wikipedia")
            store.upsert(aw, description=f"{aw} is a literary award.", family="wikipedia")
            store.upsert(wk, description=f"{wk} is a famous book.", family="wikipedia")
            store.add_typed_synapses(
                [
                    (name, "is_a", "writer", 0.99, 1),
                    (name, "birth_place", bp, 0.99, 1),
                    (name, "awards", aw, 0.99, 1),
                    (name, "notable_works", wk, 0.99, 1),
                ]
            )
        # Seed a novel country with zero typed slots yet
        store.upsert("zorblaxia", description="Zorblaxia is a country in Northern Europe.", family="custom", is_novel=True)

    idx = mine_entity_schemas(store, num_schemas=2, min_cluster_size=3)
    assert len(idx.schemas) == 2
    idx.save_to_store(store)
    return brain, brain_dir


def test_entity_schema_mining_zero_shot_and_chat_mismatch(tmp_path: Path) -> None:
    """Unsupervised REM Entity Schemas predict missing slots zero-shot and detect category mismatches."""
    from monty_lang.learning.entity_schemas import EntitySchemaIndex

    brain, _ = _seed_two_archetype_brain(tmp_path, backend="mock")
    try:
        idx = EntitySchemaIndex.from_store(brain.store)
        assert len(idx.schemas) == 2

        # Zero-shot novel entity prediction (0 LLM)
        sc, missing = idx.missing_expected_slots(brain.store, "zorblaxia", top_k=4)
        assert sc is not None
        missing_rels = [r for r, _ in missing]
        assert "capital" in missing_rels

        # Category mismatch sanity check
        ok_chk = idx.check_slot_compatibility(brain.store, "spain", "capital")
        assert ok_chk["status"] == "COMPATIBLE"
        bad_chk = idx.check_slot_compatibility(brain.store, "spain", "awards")
        assert bad_chk["status"] == "SCHEMA_MISMATCH"

        # Chat integration: teach reports Level-2 schema & missing slots
        chat = UnifiedMontyChat(brain, solve_fn=lambda **_: {}, sleep_fn=dict, use_default_grammar=False)
        t_res = chat.handle_message("Remember that Valoria is a country in Europe.", raw_mode=True)
        assert t_res.organ == "one_shot_teach"
        assert "entity_schema" in t_res.brain_trace
        assert "capital" in t_res.brain_trace["entity_schema"]["missing_expected_slots"]
    finally:
        brain.close()


def test_curiosity_explorer_entity_schema_slots_and_decoupled_teacher(tmp_path: Path) -> None:
    """Tab 7 Curious Explorer works with a decoupled teacher while Chat stays strictly 0-LLM."""
    from monty_lang.web.server import PlaygroundSession

    brain, brain_dir = _seed_two_archetype_brain(tmp_path, backend="local")
    brain.close()

    session = PlaygroundSession(
        LLMBridgeConfig(backend="local", embedding_dim=64),
        teacher_cfg=LLMBridgeConfig(backend="mock", embedding_dim=64),
        initial_brain=brain_dir,
        runs_root=tmp_path,
        auto_load_understanding=False,
    )
    try:
        st = session.get_state()
        assert st["voice_available"] is False  # Chat stays strictly 0-LLM
        assert st["teacher_available"] is True
        assert st["teacher_model"].startswith("mock:")
        assert st["entity_schemas_count"] == 2
        assert st["llm_chat_calls"] == 0

        res = session.run_curiosity_explore(topic="zorblaxia", max_turns=3)
        rep = res["report"]
        assert rep["entity_schema_matched"]
        assert len(rep["entity_schema_slots_filled"]) >= 1
        assert rep["stop_reason"] in ("entity_schema_slots_filled", "budget_reached")
        assert session.llm_chat_calls == 0

        # Filled slot should now be stored as a typed synapse in CorticalStore (when Wernicke is present)
        if rep["wernicke_clauses_parsed"] > 0:
            filled_slot = rep["entity_schema_slots_filled"][0]
            hits = session.brain.store.step_typed("zorblaxia", filled_slot, top_k=3)
            assert hits, f"Expected typed synapse for zorblaxia.{filled_slot}"
    finally:
        session.close()


def test_causal_wave_filters_wikilinks_and_curiosity_broca_wernicke_gate(tmp_path: Path) -> None:
    """predict_downstream skips wikilinks; CuriosityExplorer uses 0-LLM Broca & strict causal gate."""
    from monty_lang.pipelines.curiosity_explorer import CuriosityExplorer
    from monty_lang.storage import EdgeRecord

    cfg = LLMBridgeConfig(backend="mock", embedding_dim=64)
    bridge = LLMBridge(cfg)
    brain = CorticalBrain(bridge, path=tmp_path / "causal_gate_brain")
    try:
        with brain.store.transaction():
            for cid in ("syntax", "sentence", "barbados", "ast_depth", "cpu_cost"):
                brain.store.upsert(cid, description=f"{cid} concept", family="test")
            # Wikilink chain MUST NOT appear in predict_downstream!
            brain.store.put_edge(EdgeRecord("syntax", "sentence", relation="wikilink", polarity=1))
            brain.store.put_edge(EdgeRecord("sentence", "barbados", relation="wikilink", polarity=1))
            # Genuine causal chain MUST appear!
            brain.store.put_edge(EdgeRecord("ast_depth", "cpu_cost", relation="increases", polarity=1))

        spread_wiki = brain.predict_downstream("syntax", max_hops=4)
        assert spread_wiki["effects"] == []
        spread_causal = brain.predict_downstream("ast_depth", max_hops=4)
        assert any(e["concept"] == "cpu_cost" for e in spread_causal["effects"])

        exp = CuriosityExplorer(bridge, brain=brain, seed=42)
        # If local Wernicke & Broca models are available, verify structural vs causal separation & Broca Qs
        if exp.grammar is not None:
            typed_s, causal_s, _, n_cl = exp._digest_with_wernicke(
                "Programming consists of syntax and semantics. Compilers translate source code into binary.",
                focus_concept="programming",
            )
            assert n_cl >= 1
            assert len(typed_s) >= 1
            assert causal_s == [], f"Structural prose must not produce scalar causal edges: {causal_s}"

            _, causal_q, _, _ = exp._digest_with_wernicke(
                "Higher syntax complexity increases AST depth.",
                focus_concept="syntax_complexity",
            )
            assert any(e["polarity"] == 1 for e in causal_q)

        if exp.broca is not None:
            rep = exp.explore("electric_motor", max_turns=3)
            assert rep.broca_questions_count == rep.turns_executed
            assert all(t.question_source == "broca_0llm" for t in rep.turns)
    finally:
        brain.close()

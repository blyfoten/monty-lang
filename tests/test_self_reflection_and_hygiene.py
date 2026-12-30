"""Tests for Autonomous 4-Organ Self-Reflection, Broca Question Grammar, Admission Gate & Hygiene."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from monty_lang.learning.cortical_brain import CorticalBrain
from monty_lang.learning.cortical_broca import BrocaFrame, CorticalBrocaModel
from monty_lang.learning.cortical_views import CausalEdge, ContradictionEvent
from monty_lang.learning.entity_schemas import mine_entity_schemas
from monty_lang.learning.lexicon import (
    is_valid_concept_span,
    parse_counterfactual_verdict,
    resolve_reflexive_span,
)
from monty_lang.learning.nested_frames import (
    NestedPropositionStore,
    extract_nested_propositions,
)
from monty_lang.learning.predictive_sleep import run_predictive_sleep
from monty_lang.learning.self_reflection import SelfReflectionEngine
from monty_lang.llm_bridge.client import LLMBridge
from monty_lang.llm_bridge.config import LLMBridgeConfig


def test_runtime_import_guard_zero_sympy_zero_sqlite() -> None:
    """Importing CorticalBrain, UnifiedMontyChat & SelfReflectionEngine must never import sympy or sqlite3."""
    code = (
        "import sys; "
        "from monty_lang.learning.cortical_brain import CorticalBrain; "
        "from monty_lang.pipelines.unified_chat import UnifiedMontyChat; "
        "from monty_lang.learning.self_reflection import SelfReflectionEngine; "
        "assert 'sympy' not in sys.modules, 'sympy leaked!'; "
        "assert 'sqlite3' not in sys.modules, 'sqlite3 leaked!'; "
        "print('OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.stdout.strip() == "OK"


def test_zero_stale_model_literals_in_source() -> None:
    """Stale legacy model literals must never creep back into src/monty_lang/."""
    src_root = Path(__file__).resolve().parents[1] / "src" / "monty_lang"
    stale_tokens = ("gemini-helium", "gemini-3-flash-preview")
    offenders: list[str] = []
    for path in src_root.rglob("*"):
        if path.suffix not in {".py", ".html", ".js"} or "__pycache__" in path.parts:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for tok in stale_tokens:
            if tok in text:
                offenders.append(f"{path.relative_to(src_root)}:{tok}")
    assert offenders == []


def test_lexicon_admission_gate_and_reflexive_resolution() -> None:
    """Pronouns, bare verbs, and discourse shells are rejected; real concepts are admitted."""
    for bad in ("itself", "themselves", "they", "this", "uses", "use", "is", "are", "process", "of the", "42", "a"):
        assert is_valid_concept_span(bad) is False, f"Should reject {bad!r}"
    for good in ("neuroplasticity", "synaptic pruning", "galileo_galilei", "cortisol", "homeostasis"):
        assert is_valid_concept_span(good) is True, f"Should admit {good!r}"

    assert resolve_reflexive_span("itself", "neuroplasticity") == "neuroplasticity"
    assert resolve_reflexive_span("themselves", "neurons") == "neurons"
    assert resolve_reflexive_span("dendrites", "neurons") == "dendrites"


def test_structured_counterfactual_verdict_parser() -> None:
    """Full-reply verdict parser handles mid-reply CONFIRMED, CONTRADICTED, CONDITIONAL & UNKNOWN."""
    # Regression from live neuroplasticity Turn 6 where CONFIRMED appeared after char 100
    mid_confirmed = (
        "Synaptic connections weaken when activity decreases. Neurons prune unused pathways to save energy. "
        "CONFIRMED. Synaptic pruning removes weak connections to optimize neural efficiency."
    )
    v1, _ = parse_counterfactual_verdict(mid_confirmed)
    assert v1 == "CONFIRMED"

    v2, _ = parse_counterfactual_verdict("CONTRADICTED: lowering X actually raises Y.")
    assert v2 == "CONTRADICTED"

    v3, _ = parse_counterfactual_verdict("It depends on age and only when temperature exceeds 40C.")
    assert v3 == "CONDITIONAL"

    v4, _ = parse_counterfactual_verdict("I am uncertain and cannot determine a direct link.")
    assert v4 == "UNKNOWN"

    v5, _ = parse_counterfactual_verdict("NOT CONFIRMED by experimental evidence.")
    assert v5 == "CONTRADICTED"


def test_broca_question_grammar_do_support_and_copula_inversion() -> None:
    """0-LLM Broca produces grammatical WH/polar questions with copula inversion & do-support."""
    broca_path = CorticalBrocaModel.discover_default()
    if broca_path is None:
        return
    broca = CorticalBrocaModel.load(str(broca_path))

    q_be = broca.generate(BrocaFrame(dialogue_act="ASK_PATIENT", action="be", agent="neuroplasticity", tense="Pres")).text
    q_use = broca.generate(BrocaFrame(dialogue_act="ASK_PATIENT", action="use", agent="strengthening", tense="Pres")).text
    q_op = broca.generate(BrocaFrame(dialogue_act="ASK_OBLIQUE", action="operate", agent="neuroplasticity", tense="Pres")).text
    q_ver = broca.generate(
        BrocaFrame(
            dialogue_act="ASK_VERIFY",
            action="decrease",
            agent="synaptic strength",
            oblique="if activity decreases",
            tense="Pres",
        )
    ).text
    q_dif = broca.generate(
        BrocaFrame(
            dialogue_act="ASK_OBLIQUE",
            action="differ",
            agent="homeostasis",
            oblique="from recursion",
            tense="Pres",
        )
    ).text

    assert q_be == "What is neuroplasticity?"
    assert q_use == "What does strengthening use?"
    assert q_op == "Where does neuroplasticity operate?"
    assert q_ver.startswith("Does ") and "decrease" in q_ver
    assert q_dif == "How does homeostasis differ from recursion?"

    q_pl_be = broca.generate(BrocaFrame(dialogue_act="ASK_PATIENT", action="be", agent="water molecules", tense="Pres")).text
    q_pl_do = broca.generate(BrocaFrame(dialogue_act="ASK_PATIENT", action="contain", agent="water molecules", tense="Pres")).text
    assert q_pl_be == "What are water molecules?"
    assert q_pl_do == "What do water molecules contain?"


def test_four_organ_self_reflection_and_canary_guard(tmp_path: Path) -> None:
    """All 4 organs propose CorticalGaps with 0 LLM, self-answer when known, and verify Canary integrity."""
    cfg = LLMBridgeConfig(backend="mock", embedding_dim=64)
    bridge = LLMBridge(cfg)
    brain = CorticalBrain(bridge, path=tmp_path / "reflect_brain")
    try:
        store = brain.store
        with store.transaction():
            edges: list[tuple[str, str, str, float, int]] = []
            for reg, ctry, lang in (
                ("bavaria", "germany", "german"),
                ("catalonia", "spain", "spanish"),
                ("tuscany", "italy", "italian"),
            ):
                store.upsert(reg, description=f"{reg} region", family="wiki")
                store.upsert(ctry, description=f"{ctry} country", family="wiki")
                store.upsert(lang, description=f"{lang} language", family="wiki")
                for i in range(8):
                    city = f"{reg}_town_{i}"
                    store.upsert(city, description=f"{city} is a city in {reg}.", family="wiki")
                    edges.extend(
                        [
                            (city, "region", reg, 0.99, 1),
                            (city, "country", ctry, 0.99, 1),
                            (city, "languages", lang, 0.99, 1),
                        ]
                    )
            # Entity missing an expected L2 schema slot ('languages')
            store.upsert("missing_lang_town", description="missing_lang_town is a city in bavaria.", family="wiki")
            edges.extend(
                [
                    ("missing_lang_town", "region", "bavaria", 0.99, 1),
                    ("missing_lang_town", "country", "germany", 0.99, 1),
                ]
            )
            # Add a dangling causal endpoint & quarantined contradiction
            store.upsert("cortisol_surge", description="hormone spike", family="bio")
            store.upsert("sleep_fragmentation", description="broken sleep", family="bio")
            store.add_typed_synapses(edges)

        brain.edges[("cortisol_surge", "sleep_fragmentation")] = CausalEdge(
            source="cortisol_surge",
            target="sleep_fragmentation",
            relation="increases",
            polarity=1,
            evidence_text="cortisol surge increases sleep fragmentation",
            doc_id="test_doc",
        )
        brain.quarantined_contradictions.append(
            ContradictionEvent(
                doc_id="test_doc",
                source="melatonin",
                target="cortisol_surge",
                existing_relation="reduces",
                existing_polarity=-1,
                incoming_relation="increases",
                incoming_polarity=1,
                incoming_text="melatonin increases cortisol surge",
            )
        )

        # Mine Level-2 Entity Schemas + train Predictive Sleep
        idx = mine_entity_schemas(store, num_schemas=2, min_cluster_size=4)
        idx.save_to_store(store)
        run_predictive_sleep(store, epochs=2, save_to_store=True)

        # Add a Stage 4 Nested Proposition with an ungrounded concept ('dopamine_loop')
        ns = NestedPropositionStore()
        ns.add(
            extract_nested_propositions(
                "Remember that dopamine_loop happens when reward spikes until habituation stops it."
            )
        )
        ns.save_to_store(store)

        engine = SelfReflectionEngine(brain, max_attempts_per_gap=2)

        # 1. Pure 0-LLM Self-Reflection across all organs
        rep0 = engine.run_cycle(focus_topic="missing_lang_town", tutor_bridge=None, max_gaps_to_address=3)
        assert rep0.tutor_calls_used == 0
        assert rep0.gaps_proposed_by_organ["EntitySchemaIndex"] >= 1
        assert rep0.gaps_proposed_by_organ["CorticalStore"] >= 1
        assert rep0.gaps_proposed_by_organ["NestedPropositionStore"] >= 1
        assert rep0.canary_checked > 0
        assert rep0.canary_ok is True
        assert rep0.canary_passed == rep0.canary_checked

        # 2. Budgeted Tutor Reflection Cycle (with mock tutor) + attempt persistence
        rep1 = engine.run_cycle(
            focus_topic="missing_lang_town",
            tutor_bridge=bridge,
            max_gaps_to_address=1,
            max_turns_per_gap=2,
            allow_sleep=True,
        )
        assert rep1.canary_ok is True
        assert rep1.self_answered_count + rep1.tutor_asked_count >= 1
        log_meta = store.get_meta(SelfReflectionEngine.LOG_META_KEY)
        assert isinstance(log_meta, list) and len(log_meta) == 2
    finally:
        brain.close()


def test_autonomous_life_loop_virtual_experiment_and_canary_guard(tmp_path: Path) -> None:
    """AutonomousLifeLoop chooses 0-LLM Virtual-Touch experiments, tracks efficiency & enforces Canary guard."""
    from monty_lang.envs.virtual_physics_world import build_virtual_physics_suite
    from monty_lang.learning.continuous_grid import ContinuousManifoldMemory
    from monty_lang.learning.self_reflection import AutonomousLifeLoop, LifeLoopConfig

    cfg = LLMBridgeConfig(backend="mock", embedding_dim=64)
    bridge = LLMBridge(cfg)
    brain = CorticalBrain(bridge, path=tmp_path / "life_loop_brain")
    try:
        # Run 2 synchronous autonomous cycles with virtual-touch systems attached and 0 LLM budget
        loop = AutonomousLifeLoop(
            brain,
            tutor_bridge=None,
            virtual_systems=build_virtual_physics_suite()[:3],
        )
        st = loop.run_sync(
            LifeLoopConfig(
                max_cycles=2,
                max_total_tutor_calls=0,
                max_gaps_per_cycle=1,
                interval_seconds=0.0,
                allow_tutor=False,
                allow_virtual_experiments=True,
                allow_sleep=True,
                refresh_predictive_sleep=False,
            )
        )
        assert st.cycles_completed == 2
        assert st.total_tutor_calls == 0
        assert st.total_virtual_experiments == 2
        assert st.total_facts_gained >= 2
        assert st.canary_pass_rate == 1.0
        cmem = ContinuousManifoldMemory.from_store(brain.store)
        assert len(cmem.manifolds) == 2
    finally:
        brain.close()

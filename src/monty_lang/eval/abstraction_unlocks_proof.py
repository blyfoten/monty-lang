"""Falsifiable Proof Suite for All 3 Deeper Abstraction Unlocks (0 LLM, 0 SymPy).

Verifies:
1. **Unlock 1 — Nested EventFrames (Stage 4 Frame-to-Frame 65k-bit SDR Binding):**
   - Exact algebraic SDR unbinding containment (>= 0.95) for primary, secondary, and guard clauses.
   - 2-hop conditional forward-chaining (``supply decreases -> prices rise -> demand falls``).
   - ``UNLESS`` inhibitor suppression (``valve opens`` blocks ``pressure rises``).
   - ``CONTENT_THAT`` epistemic unbinding (``Galileo proved`` -> ``Earth orbit Sun``).
   - 3-clause ``WHEN/UNTIL`` mechanism unbinding (``recursion``).
2. **Unlock 2 — Recursive Level-N Abstraction:**
   - Level-3 Super-Schemas mined recursively over Level-2 Entity Schemas (0 hardcoded class names).
   - Blind Depth-3 Grid-Cell Operator Composition (``add`` -> ``multiply`` -> ``power``) generalizing
     zero-shot to unseen exponents (``2^5=32, 3^4=81, 4^3=64, 5^2=25, 7^0=1``) + multi-frame coupled
     rate (``60km / 3h -> 20``, zero Python ``/`` or SymPy).
3. **Unlock 3 — Self-Supervised Predictive Sleep ("Tactile Walls" for Knowledge):**
   - Masks typed facts on a real ``CorticalStore``, trains error-driven contrastive predictive
     synapses on 80% of entities, and proves strictly held-out Top-1 & MRR improvement on the
     unseen 20% entity split with 0 LLM calls.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any

from monty_lang.learning.cortical_grid import CorticalGridMemory
from monty_lang.learning.cortical_reader import CorticalGrammarModel
from monty_lang.learning.entity_schemas import EntitySchemaIndex, mine_entity_schemas
from monty_lang.learning.nested_frames import (
    NestedPropositionStore,
    extract_nested_propositions,
)
from monty_lang.learning.predictive_sleep import run_predictive_sleep


@dataclass
class AbstractionUnlocksReport:
    store_dir: str = ""
    unlock1_nested_frames: dict[str, Any] = field(default_factory=dict)
    unlock2_recursive_hierarchy: dict[str, Any] = field(default_factory=dict)
    unlock3_predictive_sleep: dict[str, Any] = field(default_factory=dict)
    elapsed_seconds: float = 0.0
    llm_calls: int = 0
    passed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_abstraction_unlocks_proof(
    store: Any,
    *,
    grammar: CorticalGrammarModel | None = None,
    use_default_grammar: bool = True,
    persist_to_store: bool = True,
) -> AbstractionUnlocksReport:
    """Run all 3 falsifiable abstraction unlock proofs on ``store`` (0 LLM, 0 SymPy)."""
    t0 = time.perf_counter()
    rep = AbstractionUnlocksReport(store_dir=str(getattr(store, "path", "")))

    w_model = grammar
    if w_model is None and use_default_grammar:
        cand = CorticalGrammarModel.discover_default()
        if cand is not None:
            w_model = CorticalGrammarModel.load(cand)

    # -----------------------------------------------------------------------
    # UNLOCK 1: Nested EventFrames (Frame-to-Frame 65k-bit SDR Binding)
    # -----------------------------------------------------------------------
    nst = NestedPropositionStore()
    seed_sentences = [
        "If supply decreases, then prices rise.",
        "If prices rise, then demand falls.",
        "If temperature increases, then pressure rises unless the valve opens.",
        "Recursion happens when a function calls itself until a base case stops it.",
        "Galileo proved that Earth orbits the Sun.",
    ]
    containments: list[float] = []
    for sent in seed_sentences:
        props = extract_nested_propositions(sent, grammar=w_model)
        nst.add(props)
        for p in props:
            ub = p.verify_sdr_unbinding(nst.role_table)
            containments.extend(ub.values())

    chain_res = nst.forward_chain_if("supply decreases", grammar=w_model)
    unless_open = nst.forward_chain_if(
        "temperature increases", active_context_text="the valve opens", grammar=w_model
    )
    unless_closed = nst.forward_chain_if("temperature increases", grammar=w_model)
    epistemic = nst.query_epistemic_content("Galileo proved", action_hint="prove")
    mech = nst.query_when_until("When does recursion happen?")

    min_cont = min(containments) if containments else 0.0
    u1_ok = (
        len(nst.propositions) == 5
        and min_cont >= 0.95
        and chain_res["hops"] == 2
        and "demand" in (chain_res["final_effect"] or "").lower()
        and unless_open["suppressed"] is True
        and unless_closed["suppressed"] is False
        and epistemic is not None
        and "earth" in epistemic["content"].lower()
        and "sun" in epistemic["content"].lower()
        and mech is not None
        and "function" in mech["inner"].lower()
        and mech["guard_kind"] == "UNTIL"
        and "base case" in (mech["guard"] or "").lower()
    )
    rep.unlock1_nested_frames = {
        "propositions_bound": len(nst.propositions),
        "min_65k_sdr_unbinding_containment": round(min_cont, 4),
        "two_hop_chain_effect": chain_res["final_effect"],
        "two_hop_count": chain_res["hops"],
        "unless_guard_suppressed": unless_open["suppressed"],
        "unless_guard_unblocked": not unless_closed["suppressed"],
        "epistemic_content": epistemic["content"] if epistemic else None,
        "recursion_when": mech["inner"] if mech else None,
        "recursion_until": mech["guard"] if mech else None,
        "passed": u1_ok,
    }

    # -----------------------------------------------------------------------
    # UNLOCK 2: Recursive Level-N Schemas + Depth-3 Grid Composition + Coupled Rate
    # -----------------------------------------------------------------------
    idx = EntitySchemaIndex.from_store(store)
    if idx is None:
        idx = mine_entity_schemas(store, num_schemas=16, min_cluster_size=3)
    supers = idx.mine_schema_hierarchy(num_super_schemas=min(8, max(2, len(idx.schemas) // 4)))
    if persist_to_store:
        idx.save_to_store(store)

    sample_hier: list[dict[str, Any]] = []
    for probe in ("spain", "paris", "marie_curie", "eiffel_tower"):
        if probe in store:
            sample_hier.append(idx.concept_hierarchy(store, probe))

    # Part 2B: Arbitrary-depth Grid Composition (Depth 1 add -> Depth 2 multiply -> Depth 3 power!)
    gmem = CorticalGridMemory()
    gfr = gmem.get_or_create_frame("num_depth3")
    gfr.observe_chain([str(i) for i in range(101)])
    op1 = gfr.induce_operator("add", [("1", "1", "2"), ("2", "2", "4"), ("3", "2", "5")])
    op2 = gfr.induce_operator("multiply", [("2", "2", "4"), ("2", "3", "6"), ("3", "2", "6")])
    op3 = gfr.induce_operator("power", [("2", "2", "4"), ("2", "3", "8"), ("3", "2", "9")])
    pow_cases = [("2", "5", "32"), ("3", "4", "81"), ("4", "3", "64"), ("5", "2", "25"), ("7", "0", "1")]
    pow_hits = sum(1 for a, b, w in pow_cases if gfr.execute("power", a, b).output == w)

    # Multi-frame coupled ratio: distance (60km) / time (3h) = 20 (zero Python /!)
    fd = gmem.get_or_create_frame("distance")
    fd.observe_chain([f"{i}km" for i in range(61)])
    ft = gmem.get_or_create_frame("time")
    ft.observe_chain([f"{i}h" for i in range(11)])
    rate = gmem.compute_coupled_rate("distance", "0km", "60km", "time", "0h", "3h")

    u2_ok = (
        len(supers) >= 2
        and op1 is not None
        and op1.recursion_depth == 1
        and op2 is not None
        and op2.recursion_depth == 2
        and op3 is not None
        and op3.recursion_depth == 3
        and pow_hits == len(pow_cases)
        and rate.get("found") is True
        and rate.get("quotient_steps") == 20
        and rate.get("remainder_steps") == 0
    )
    rep.unlock2_recursive_hierarchy = {
        "level2_schemas": len(idx.schemas),
        "level3_super_schemas": len(supers),
        "top_super_schemas": [
            {
                "name": s.name,
                "children": len(s.child_schema_ids),
                "members": s.total_members,
                "coherence": s.coherence,
            }
            for s in supers[:8]
        ],
        "sample_concept_hierarchies": sample_hier,
        "grid_depth3_operator": op3.to_dict() if op3 else None,
        "power_unseen_passed": f"{pow_hits}/{len(pow_cases)}",
        "coupled_velocity_rate": rate,
        "passed": u2_ok,
    }

    # -----------------------------------------------------------------------
    # UNLOCK 3: Self-Supervised Predictive Sleep ("Tactile Walls" for Knowledge)
    # -----------------------------------------------------------------------
    _, ps_rep = run_predictive_sleep(store, save_to_store=persist_to_store)
    rep.unlock3_predictive_sleep = ps_rep.to_dict()

    rep.elapsed_seconds = round(time.perf_counter() - t0, 3)
    rep.passed = bool(u1_ok and u2_ok and ps_rep.passed)
    return rep

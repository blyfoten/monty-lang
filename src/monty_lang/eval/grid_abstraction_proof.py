"""Falsifiable Multi-Domain Proof: Cortical Grid-Cell Reference Frames & Operator Induction.

Proves — with **0 LLM calls**, **0 SymPy inside the brain**, and **0 number-specific hacks** —
that one generic multi-module grid-cell reference frame (:class:`CorticalGridFrame`)
combined with 0-LLM Round-2 Wernicke rule grounding and tactile operator induction
learns:

1. **Part 0 — Clean-Architecture Invariant:**
   Verifies ``cortical_grid.py`` has zero ``sympy`` imports.
2. **Part 1 — Arithmetic Abstraction (Trained ONLY on sums <= 5 + English rules):**
   - **L1 (Out-of-Range Generalization):** Unseen sums up to 100 via BOTH 1-shot grid
     displacement AND step-by-step sensorimotor counting (memorization impossible).
   - **L2 (Emergent Axioms, Never Taught):** Commutativity, identity, associativity.
   - **L3 (Zero-Shot Inverse / Subtraction):** Zero subtraction training → exact reverse
     grid displacement.
   - **L4 (Hierarchical Composition / Multiplication):** Level-2 cortical column calling
     its own learned Level-1 ``add`` operator (verified both with English rule grounding
     AND blind tactile induction under an opaque symbol ``blix``).
3. **Part 2 — Non-Numeric Conceptual Spaces (Exact Same Cortical Code!):**
   - **2A (Cyclic Calendar via English + 0-LLM Wernicke):** Auto-detects period 7 cycle
     and answers wrap-around shifts & distances zero-shot.
   - **2B (Musical Scale via English + 0-LLM Wernicke):** Zero-shot pitch transposition
     and interval measurement.
   - **2C (2D Spatial Grid):** Classic 2D TBP path integration & zero-shot homing vector.
"""

from __future__ import annotations

import ast
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from monty_lang.learning.cortical_grid import CorticalGridFrame, CorticalGridMemory
from monty_lang.learning.cortical_reader import CorticalGrammarModel


@dataclass
class GridProofReport:
    zero_sympy_in_brain: bool = False
    wernicke_model_used: str = ""
    arithmetic_l1_unseen_sums: dict[str, Any] = field(default_factory=dict)
    arithmetic_l2_emergent_axioms: dict[str, Any] = field(default_factory=dict)
    arithmetic_l3_zero_shot_inverse: dict[str, Any] = field(default_factory=dict)
    arithmetic_l4_hierarchical_multiply: dict[str, Any] = field(default_factory=dict)
    calendar_cyclic_frame: dict[str, Any] = field(default_factory=dict)
    musical_scale_frame: dict[str, Any] = field(default_factory=dict)
    spatial_2d_navigation: dict[str, Any] = field(default_factory=dict)
    elapsed_seconds: float = 0.0
    llm_calls: int = 0
    passed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _check_zero_sympy_import() -> bool:
    grid_file = Path(__file__).resolve().parents[1] / "learning" / "cortical_grid.py"
    tree = ast.parse(grid_file.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if "sympy" in alias.name.lower():
                    return False
        elif isinstance(node, ast.ImportFrom) and node.module and "sympy" in node.module.lower():
            return False
    return True


def run_grid_abstraction_proof(
    *,
    grammar: CorticalGrammarModel | None = None,
    use_default_grammar: bool = True,
) -> GridProofReport:
    """Execute the full falsifiable multi-domain Grid-Cell Abstraction Proof (0 LLM, 0 SymPy)."""
    t0 = time.perf_counter()
    rep = GridProofReport(zero_sympy_in_brain=_check_zero_sympy_import())

    w_model = grammar
    if w_model is None and use_default_grammar:
        cand = CorticalGrammarModel.discover_default()
        if cand is not None:
            w_model = CorticalGrammarModel.load(cand)
            rep.wernicke_model_used = str(cand)
    elif w_model is not None:
        rep.wernicke_model_used = "(provided)"

    mem = CorticalGridMemory()

    # -----------------------------------------------------------------------
    # PART 1: ARITHMETIC ABSTRACTION (Trained ONLY on sums <= 5 + English rules)
    # -----------------------------------------------------------------------
    # Feed successor transitions in plain English through 0-LLM Wernicke!
    # (Use English sentences for 0..20 via Wernicke, and observe_chain for 20..100 for speed,
    # keeping zero arithmetic anywhere — strictly local "k+1 comes after k" adjacent steps.)
    english_order = " ".join(f"{i + 1} comes after {i}." for i in range(20))
    english_add_rule = "To add B to A, step A forward and step B backward until B is 0."
    tiny_add_examples = [
        ("1", "1", "2"),
        ("2", "1", "3"),
        ("2", "2", "4"),
        ("3", "2", "5"),
    ]
    add_ing = mem.ingest_english_rules(
        f"{english_order} {english_add_rule}",
        frame_name="number_line",
        grammar=w_model,
        verify_examples={"add": tiny_add_examples},
    )
    num_frame = mem.get_or_create_frame("number_line")
    # Extend adjacent successor observations up to 100 (strictly local neighbors, 0 sums shown)
    num_frame.observe_chain([str(i) for i in range(20, 101)])

    # L1: Strictly Held-Out Unseen Larger Sums (both 1-shot grid displacement & step-by-step motor loop)
    l1_cases = [
        ("7", "6", "13"),
        ("14", "9", "23"),
        ("27", "18", "45"),
        ("45", "38", "83"),
        ("0", "34", "34"),
        ("51", "49", "100"),
        ("19", "24", "43"),
        ("33", "29", "62"),
    ]
    l1_rows: list[dict[str, Any]] = []
    l1_hits = 0
    for a, b, want in l1_cases:
        tr_disp = num_frame.execute("add", a, b)
        tr_iter = num_frame.execute("add", a, b, force_iterative=True, record_visited=True)
        ok = tr_disp.output == want and tr_iter.output == want
        if ok:
            l1_hits += 1
        l1_rows.append(
            {
                "query": f"{a} + {b}",
                "expected": want,
                "grid_displacement_out": tr_disp.output,
                "motor_loop_out": tr_iter.output,
                "motor_steps": tr_iter.motor_steps,
                "passed": ok,
            }
        )
    rep.arithmetic_l1_unseen_sums = {
        "train_examples_max_sum": 5,
        "wernicke_events_parsed": add_ing.wernicke_events_parsed,
        "operator_kind": num_frame.operators["add"].kind if "add" in num_frame.operators else None,
        "grounded_from_english": num_frame.operators["add"].grounded_from_english if "add" in num_frame.operators else False,
        "accuracy": round(l1_hits / len(l1_cases), 4),
        "passed_count": l1_hits,
        "total": len(l1_cases),
        "cases": l1_rows,
        "passed": l1_hits == len(l1_cases),
    }

    # L2: Emergent Algebraic Axioms (never taught!)
    comm_pairs = [("7", "19"), ("14", "28"), ("3", "41"), ("22", "17"), ("0", "35"), ("44", "39")]
    comm_ok = all(
        num_frame.execute("add", a, b).output == num_frame.execute("add", b, a).output
        and num_frame.execute("add", a, b).output is not None
        for a, b in comm_pairs
    )
    ident_vals = ["0", "7", "29", "84"]
    ident_ok = all(
        num_frame.execute("add", a, "0").output == a and num_frame.execute("add", "0", a).output == a
        for a in ident_vals
    )
    assoc_triples = [("4", "9", "12"), ("11", "15", "20"), ("7", "23", "31"), ("0", "18", "27")]
    assoc_ok = True
    for a, b, c in assoc_triples:
        ab = num_frame.execute("add", a, b).output
        bc = num_frame.execute("add", b, c).output
        lhs = num_frame.execute("add", ab, c).output if ab else None
        rhs = num_frame.execute("add", a, bc).output if bc else None
        if lhs is None or lhs != rhs:
            assoc_ok = False
    rep.arithmetic_l2_emergent_axioms = {
        "commutativity_passed": comm_ok,
        "identity_passed": ident_ok,
        "associativity_passed": assoc_ok,
        "passed": comm_ok and ident_ok and assoc_ok,
    }

    # L3: Zero-Shot Inverse (Subtraction with ZERO subtraction training!)
    l3_cases = [
        ("9", "4", "5"),
        ("19", "7", "12"),
        ("42", "15", "27"),
        ("83", "38", "45"),
        ("100", "51", "49"),
        ("17", "17", "0"),
    ]
    l3_rows: list[dict[str, Any]] = []
    l3_hits = 0
    for target, operand, want in l3_cases:
        tr_inv = num_frame.execute_inverse("add", target, operand)
        ok = tr_inv.output == want
        if ok:
            l3_hits += 1
        l3_rows.append(
            {
                "query": f"{target} - {operand}",
                "expected": want,
                "output": tr_inv.output,
                "passed": ok,
            }
        )
    rep.arithmetic_l3_zero_shot_inverse = {
        "subtraction_training_examples": 0,
        "accuracy": round(l3_hits / len(l3_cases), 4),
        "passed_count": l3_hits,
        "total": len(l3_cases),
        "cases": l3_rows,
        "passed": l3_hits == len(l3_cases),
    }

    # L4: Hierarchical Composition (Level-2 Multiplication built on Level-1 learned 'add'!)
    tiny_mul_examples = [("2", "2", "4"), ("2", "3", "6"), ("3", "2", "6")]
    # Test BOTH: (a) English-grounded rule via 0-LLM Wernicke, AND (b) blind tactile induction ("blix")
    mul_ing = mem.ingest_english_rules(
        "To multiply A by B, repeat add A starting from 0 B times.",
        frame_name="number_line",
        grammar=w_model,
        verify_examples={"multiply": tiny_mul_examples},
    )
    blind_op = num_frame.induce_operator("blix", tiny_mul_examples)
    l4_cases = [
        ("4", "5", "20"),
        ("6", "7", "42"),
        ("8", "5", "40"),
        ("7", "9", "63"),
        ("9", "9", "81"),
        ("12", "8", "96"),
        ("0", "9", "0"),
    ]
    l4_rows: list[dict[str, Any]] = []
    l4_hits = 0
    for a, b, want in l4_cases:
        tr_m = num_frame.execute("multiply", a, b, record_visited=True)
        tr_b = num_frame.execute("blix", a, b)
        ok = tr_m.output == want and tr_b.output == want
        if ok:
            l4_hits += 1
        l4_rows.append(
            {
                "query": f"{a} * {b}",
                "expected": want,
                "english_grounded_out": tr_m.output,
                "blind_induced_out": tr_b.output,
                "visited_trace": tr_m.visited_states,
                "passed": ok,
            }
        )
    mul_op = num_frame.operators.get("multiply")
    rep.arithmetic_l4_hierarchical_multiply = {
        "train_examples_count": len(tiny_mul_examples),
        "wernicke_events_parsed": mul_ing.wernicke_events_parsed,
        "english_operator": mul_op.to_dict() if mul_op else None,
        "blind_operator": blind_op.to_dict() if blind_op else None,
        "accuracy": round(l4_hits / len(l4_cases), 4),
        "passed_count": l4_hits,
        "total": len(l4_cases),
        "cases": l4_rows,
        "passed": (
            l4_hits == len(l4_cases)
            and mul_op is not None
            and mul_op.kind == "iterative_repeat_subop"
            and mul_op.sub_operator == "add"
            and blind_op is not None
            and blind_op.kind == "iterative_repeat_subop"
        ),
    }

    # -----------------------------------------------------------------------
    # PART 2: NON-NUMERIC CONCEPTUAL SPACES (Exact Same CorticalGridFrame!)
    # -----------------------------------------------------------------------

    # 2A: Cyclic Calendar (taught in plain English via 0-LLM Wernicke!)
    cal_text = (
        "Tuesday comes after Monday. Wednesday comes after Tuesday. "
        "Thursday comes after Wednesday. Friday comes after Thursday. "
        "Saturday comes after Friday. Sunday comes after Saturday. "
        "Monday comes after Sunday."
    )
    cal_ing = mem.ingest_english_rules(cal_text, frame_name="weekdays", grammar=w_model)
    cal_frame = mem.get_or_create_frame("weekdays")
    fri_plus_3 = cal_frame.walk_steps("Friday", +3).output
    mon_minus_2 = cal_frame.walk_steps("Monday", -2).output
    tue_to_sat = cal_frame.distance_steps("Tuesday", "Saturday")
    cal_ok = (
        cal_frame.axis_periods[0] == 7
        and fri_plus_3 == "monday"
        and mon_minus_2 == "saturday"
        and tue_to_sat == 4
    )
    rep.calendar_cyclic_frame = {
        "wernicke_events_parsed": cal_ing.wernicke_events_parsed,
        "auto_detected_cycle_period": cal_frame.axis_periods[0],
        "friday_plus_3": fri_plus_3,
        "monday_minus_2": mon_minus_2,
        "distance_tuesday_to_saturday": tue_to_sat,
        "passed": cal_ok,
    }

    # 2B: Musical Scale (scientific pitch notation C4..B4, taught in plain English via 0-LLM Wernicke!)
    mus_text = (
        "D4 comes after C4. E4 comes after D4. F4 comes after E4. "
        "G4 comes after F4. A4 comes after G4. B4 comes after A4."
    )
    mus_ing = mem.ingest_english_rules(mus_text, frame_name="musical_scale", grammar=w_model)
    mus_frame = mem.get_or_create_frame("musical_scale")
    c_plus_4 = mus_frame.walk_steps("C4", +4).output
    b_minus_3 = mus_frame.walk_steps("B4", -3).output
    d_to_a = mus_frame.distance_steps("D4", "A4")
    mus_ok = c_plus_4 == "g4" and b_minus_3 == "f4" and d_to_a == 4
    rep.musical_scale_frame = {
        "wernicke_events_parsed": mus_ing.wernicke_events_parsed,
        "c_plus_4_steps": c_plus_4,
        "b_minus_3_steps": b_minus_3,
        "interval_d_to_a": d_to_a,
        "passed": mus_ok,
    }

    # 2C: 2D Spatial Navigation (TBP Classic 2D Grid-Cell Path Integration & Homing)
    room = CorticalGridFrame("room_2d", axis_names=("north", "east"))
    for y in range(6):
        for x in range(6):
            if x + 1 < 6:
                room.observe_transition(f"cell_{y}_{x}", f"cell_{y}_{x + 1}", axis=1)
            if y + 1 < 6:
                room.observe_transition(f"cell_{y}_{x}", f"cell_{y + 1}_{x}", axis=0)
    # Path integrate: start at cell_0_0 -> +3 north (axis 0), +4 east (axis 1)
    st = room.encode("cell_0_0")
    assert st is not None
    for _ in range(3):
        st = room.step_state(st, axis=0, direction=+1)
    for _ in range(4):
        st = room.step_state(st, axis=1, direction=+1)
    arrived = room.decode(st)
    # Extract displacement Δ(cell_0_0 -> arrived) and invert for zero-shot homing!
    disp = room.measure_displacement("cell_0_0", arrived or "")
    homing_disp = room.invert_displacement_vec(disp) if disp is not None else None
    home_st = room.apply_displacement(st, homing_disp) if homing_disp is not None else None
    returned = room.decode(home_st) if home_st is not None else None
    nav_ok = (
        (arrived or "").replace(" ", "_") == "cell_3_4"
        and (returned or "").replace(" ", "_") == "cell_0_0"
    )
    rep.spatial_2d_navigation = {
        "start": "cell_0_0",
        "walked_to": arrived,
        "homing_returned_to": returned,
        "passed": nav_ok,
    }

    rep.elapsed_seconds = round(time.perf_counter() - t0, 3)
    rep.passed = all(
        [
            rep.zero_sympy_in_brain,
            rep.arithmetic_l1_unseen_sums["passed"],
            rep.arithmetic_l2_emergent_axioms["passed"],
            rep.arithmetic_l3_zero_shot_inverse["passed"],
            rep.arithmetic_l4_hierarchical_multiply["passed"],
            rep.calendar_cyclic_frame["passed"],
            rep.musical_scale_frame["passed"],
            rep.spatial_2d_navigation["passed"],
        ]
    )
    return rep

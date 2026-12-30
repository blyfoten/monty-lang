"""Domain-Agnostic Cortical Grid-Cell Reference Frames & Operator Induction (0 LLM, 0 SymPy).

Implements a Thousand Brains Theory (TBP) multi-module grid-cell reference frame
that organizes *any* structured conceptual space — physical 2D/3D space, numbers,
cyclic calendars, musical scales, or arbitrary ordered concepts — using the exact
same neural phase-cell mechanism with **zero domain-specific arithmetic hacks**,
**zero SymPy**, and **zero LLM calls**.

Architecture
------------
1. **Multi-Module Coprime Ring-Attractor Grid Cells (:class:`CorticalGridFrame`):**
   Each axis is represented by a bank of circular phase modules with coprime
   wavelengths (default ``(5, 7, 11, 13, 17)`` → 85,085 unique addressable states
   using only 53 phase neurons per axis!). When observed transitions wrap back to
   an already-anchored origin (e.g. ``Sunday -> Monday``), the axis automatically
   collapses to a cyclic ring attractor of the discovered period (e.g. ``(7,)``).

   - **Locations** are sparse binary grid-cell SDRs (one active phase cell per module).
   - **Motor steps** (``step_fwd`` / ``step_bwd``) are pure circular rolls across modules.
   - **Displacements** ``Δ(A -> B)`` are extracted via circular cross-correlation of
     module activations (no integer decoding or Python ``+`` / ``-`` / ``*``!).
   - **Path integration** (``A ⊕ Δ``) and **Exact inversion** (``A ⊖ Δ``) are pure
     circular phase shifts across modules, decoded back to concept labels strictly
     by sparse SDR dot-product overlap.

2. **Generic Cortical Operator Induction (:class:`CorticalOperator`):**
   Learns reusable abstract operators (e.g. ``add``, ``subtract``, ``multiply``,
   ``advance``, ``transpose``) either via:
   - **Tactile Trial-and-Error Induction (Option A):** Tests generic reference-frame
     motor programs (``compose_displacement``, ``invert_displacement``,
     ``iterative_dual_step``, and hierarchical ``iterative_repeat_subop``) against
     a handful of tiny examples (e.g. sums ≤ 5), rejecting misfires via tactile walls.
   - **Plain-English Rule Grounding (Option B):** Parses English transition chains
     and procedural rules through Monty's 0-LLM Round-2 Wernicke reader
     (:class:`CorticalReadingSession`) to build reference frames and propose
     grounded motor programs automatically.

3. **Native Persistence (:class:`CorticalGridMemory`):**
   Persisted cleanly inside ``CorticalStore`` metadata (``grid_frames_v1``) —
   zero SQLite, zero hardcoded domain tables.
"""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from monty_lang.learning.cortical_reader import (
    CorticalGrammarModel,
    CorticalReadingSession,
)

# Coprime module wavelengths: 5 * 7 * 11 * 13 * 17 = 85,085 unique states with 53 cells!
DEFAULT_GRID_SCALES: tuple[int, ...] = (5, 7, 11, 13, 17)

OperatorKind = Literal[
    "compose_displacement",
    "invert_displacement",
    "iterative_dual_step",
    "iterative_repeat_subop",
]


# ---------------------------------------------------------------------------
# 1. Pure Neural Grid-Cell Phase Operations (Zero Python Integer Arithmetic!)
# ---------------------------------------------------------------------------


def make_origin_modules(scales: tuple[int, ...]) -> list[np.ndarray]:
    """Create the origin grid-cell SDR (phase 0 active in every module)."""
    mods: list[np.ndarray] = []
    for m in scales:
        v = np.zeros(m, dtype=np.float32)
        v[0] = 1.0
        mods.append(v)
    return mods


def roll_modules(modules: list[np.ndarray], shifts: list[int] | tuple[int, ...]) -> list[np.ndarray]:
    """Apply a neural phase shift (circular roll) to every grid module."""
    return [np.roll(mod, int(sh)) for mod, sh in zip(modules, shifts, strict=True)]


def step_modules(modules: list[np.ndarray], direction: int) -> list[np.ndarray]:
    """Single primitive motor step (+1 forward or -1 backward) across all grid modules."""
    step = 1 if direction >= 0 else -1
    return [np.roll(mod, step) for mod in modules]


def measure_phase_displacement(
    src_modules: list[np.ndarray],
    dst_modules: list[np.ndarray],
) -> list[int]:
    """Measure displacement Δ(src -> dst) purely by circular cross-correlation per module.

    For each module ``k`` of wavelength ``m_k``, finds the circular shift ``δ_k``
    maximizing ``dot(roll(src_k, δ_k), dst_k)``. Never reads or subtracts decoded
    concept integers.
    """
    shifts: list[int] = []
    for s_mod, d_mod in zip(src_modules, dst_modules, strict=True):
        m = len(s_mod)
        # Circular cross-correlation via rolled dot products
        best_sh = 0
        best_ov = -1.0
        for sh in range(m):
            ov = float(np.dot(np.roll(s_mod, sh), d_mod))
            if ov > best_ov:
                best_ov = ov
                best_sh = sh
        shifts.append(best_sh)
    return shifts


def invert_phase_displacement(
    shifts: list[int],
    scales: tuple[int, ...],
) -> list[int]:
    """Negate a module phase displacement vector on the ring attractor."""
    return [(-int(sh)) % int(m) for sh, m in zip(shifts, scales, strict=True)]


def flatten_grid_sdr(axis_modules: list[list[np.ndarray]]) -> np.ndarray:
    """Flatten multi-axis module activations into one sparse binary grid-cell SDR."""
    parts = [mod for ax in axis_modules for mod in ax]
    return np.concatenate(parts).astype(np.float32)


def is_same_grid_state(a: list[list[np.ndarray]], b: list[list[np.ndarray]]) -> bool:
    """Exact grid-cell SDR match across all axes and modules."""
    sa = flatten_grid_sdr(a)
    sb = flatten_grid_sdr(b)
    if sa.shape != sb.shape:
        return False
    return float(np.dot(sa, sb)) >= float(sa.sum()) - 1e-4


def _norm_label(label: str) -> str:
    return re.sub(r"\s+", " ", label.strip().lower())


# ---------------------------------------------------------------------------
# 2. Cortical Operator (Induced or Rule-Grounded Motor Program)
# ---------------------------------------------------------------------------


@dataclass
class CorticalOperator:
    """A learned abstract operator grounded on a :class:`CorticalGridFrame`."""

    name: str
    kind: OperatorKind
    axis: int = 0
    sub_operator: str = ""  # Used when kind == "iterative_repeat_subop"
    verified_examples: int = 0
    tactile_walls_during_induction: int = 0
    grounded_from_english: bool = False
    rule_text: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "axis": self.axis,
            "sub_operator": self.sub_operator,
            "verified_examples": self.verified_examples,
            "tactile_walls_during_induction": self.tactile_walls_during_induction,
            "grounded_from_english": self.grounded_from_english,
            "rule_text": self.rule_text,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> CorticalOperator:
        return cls(
            name=str(d["name"]),
            kind=d["kind"],
            axis=int(d.get("axis", 0)),
            sub_operator=str(d.get("sub_operator", "")),
            verified_examples=int(d.get("verified_examples", 0)),
            tactile_walls_during_induction=int(d.get("tactile_walls_during_induction", 0)),
            grounded_from_english=bool(d.get("grounded_from_english", False)),
            rule_text=str(d.get("rule_text", "")),
        )


@dataclass
class ExecutionTrace:
    """Glass-box trace of one 0-LLM cortical grid-cell operation."""

    frame_name: str
    operator: str
    inputs: tuple[str, ...]
    output: str | None
    operator_kind: str
    motor_steps: int
    displacement_modules: list[list[int]] = field(default_factory=list)
    visited_states: list[str] = field(default_factory=list)
    llm_calls: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_name": self.frame_name,
            "operator": self.operator,
            "inputs": list(self.inputs),
            "output": self.output,
            "operator_kind": self.operator_kind,
            "motor_steps": self.motor_steps,
            "displacement_modules": self.displacement_modules,
            "visited_states": self.visited_states[:24],
            "llm_calls": self.llm_calls,
        }


# ---------------------------------------------------------------------------
# 3. Domain-Agnostic Cortical Grid-Cell Reference Frame
# ---------------------------------------------------------------------------


class CorticalGridFrame:
    """Generic k-axis grid-cell reference frame for arbitrary conceptual spaces.

    Has zero knowledge of numbers, calendars, music, or physical coordinates.
    Learns topology purely from local adjacent transitions ``(src, axis, dir) -> dst``
    and supports automatic cycle detection, displacement extraction, path integration,
    exact inversion, and hierarchical operator induction.
    """

    def __init__(
        self,
        name: str,
        *,
        axis_names: tuple[str, ...] = ("axis_0",),
        scales: tuple[int, ...] = DEFAULT_GRID_SCALES,
    ) -> None:
        self.name = name
        self.axis_names: tuple[str, ...] = tuple(axis_names)
        self.num_axes: int = len(self.axis_names)
        self.axis_scales: list[tuple[int, ...]] = [tuple(scales) for _ in range(self.num_axes)]
        self.axis_periods: list[int | None] = [None for _ in range(self.num_axes)]

        # Anchored origin label (first concept observed on this reference frame)
        self.origin_label: str | None = None
        # Associative label <-> multi-axis grid-cell SDR memory
        self.label_to_state: dict[str, list[list[np.ndarray]]] = {}
        self._label_order: list[str] = []
        self._sdr_matrix: np.ndarray | None = None  # Cached (N, D) float32 for fast SDR decode
        self._raw_transitions: list[tuple[str, str, int]] = []  # (src, dst, axis) for cycle rebuild

        # Learned operators grounded on this reference frame
        self.operators: dict[str, CorticalOperator] = {}

    def _invalidate_cache(self) -> None:
        self._sdr_matrix = None

    def _ensure_sdr_matrix(self) -> np.ndarray | None:
        if not self._label_order:
            return None
        if self._sdr_matrix is None:
            rows = [flatten_grid_sdr(self.label_to_state[lbl]) for lbl in self._label_order]
            self._sdr_matrix = np.vstack(rows).astype(np.float32)
        return self._sdr_matrix

    def _origin_state(self) -> list[list[np.ndarray]]:
        return [make_origin_modules(sc) for sc in self.axis_scales]

    def anchor_origin(self, label: str) -> None:
        """Anchor the first concept at the reference frame origin (phase 0)."""
        lbl = _norm_label(label)
        if not lbl:
            return
        if self.origin_label is None:
            self.origin_label = lbl
        if lbl not in self.label_to_state:
            self.label_to_state[lbl] = self._origin_state()
            self._label_order.append(lbl)
            self._invalidate_cache()

    def _rebuild_with_period(self, axis: int, period: int) -> None:
        """Collapse an axis to a cyclic ring attractor once a loop closure is observed."""
        self.axis_periods[axis] = period
        self.axis_scales[axis] = (period,)
        saved_origin = self.origin_label
        saved_trans = list(self._raw_transitions)
        self.label_to_state.clear()
        self._label_order.clear()
        self._invalidate_cache()
        if saved_origin is not None:
            self.origin_label = saved_origin
            self.label_to_state[saved_origin] = self._origin_state()
            self._label_order.append(saved_origin)
        # Replay transitions without re-triggering cycle detection
        for s, d, ax in saved_trans:
            if s in self.label_to_state and d not in self.label_to_state:
                nxt = [
                    step_modules(mods, +1) if a == ax else [m.copy() for m in mods]
                    for a, mods in enumerate(self.label_to_state[s])
                ]
                self.label_to_state[d] = nxt
                self._label_order.append(d)
        self._invalidate_cache()

    def observe_transition(self, src: str, dst: str, *, axis: int = 0) -> bool:
        """Learn one adjacent forward transition ``src --[axis, +1]--> dst`` (0 arithmetic!).

        Automatically detects topological cycles (e.g. ``Sunday -> Monday``) and
        collapses that axis into a cyclic ring attractor of the discovered period.
        Returns ``True`` if a new concept or cycle period was learned.
        """
        s = _norm_label(src)
        d = _norm_label(dst)
        if not s or not d or s == d or not (0 <= axis < self.num_axes):
            return False

        self._raw_transitions.append((s, d, axis))

        if self.origin_label is None:
            self.anchor_origin(s)
        elif s not in self.label_to_state:
            if d in self.label_to_state:
                # Reverse anchor: step backward from known dst
                prev = [
                    step_modules(mods, -1) if a == axis else [m.copy() for m in mods]
                    for a, mods in enumerate(self.label_to_state[d])
                ]
                self.label_to_state[s] = prev
                self._label_order.append(s)
                self._invalidate_cache()
                return True
            self.anchor_origin(s)

        nxt = [
            step_modules(mods, +1) if a == axis else [m.copy() for m in mods]
            for a, mods in enumerate(self.label_to_state[s])
        ]

        if d in self.label_to_state:
            # Check for topological loop closure back to an earlier anchored concept!
            if (
                self.axis_periods[axis] is None
                and not is_same_grid_state(nxt, self.label_to_state[d])
            ):
                # Measure cycle length by stepping forward from d until hitting s (+1)
                cur = self.label_to_state[d]
                target = self.label_to_state[s]
                max_walk = max(len(self._label_order) + 2, 64)
                found_period: int | None = None
                for steps in range(max_walk):
                    if is_same_grid_state(cur, target):
                        found_period = steps + 1
                        break
                    cur = [
                        step_modules(mods, +1) if a == axis else [m.copy() for m in mods]
                        for a, mods in enumerate(cur)
                    ]
                if found_period is not None and found_period >= 2:
                    self._rebuild_with_period(axis, found_period)
                    return True
            return False

        self.label_to_state[d] = nxt
        self._label_order.append(d)
        self._invalidate_cache()
        return True

    def observe_chain(self, labels: list[str], *, axis: int = 0) -> int:
        """Observe an ordered sequence of adjacent concepts ``L[0] -> L[1] -> ...``."""
        added = 0
        for a, b in itertools.pairwise(labels):
            if self.observe_transition(a, b, axis=axis):
                added += 1
        return added

    def encode(self, label: str) -> list[list[np.ndarray]] | None:
        """Return the multi-axis grid-cell phase state for ``label``."""
        st = self.label_to_state.get(_norm_label(label))
        if st is None:
            return None
        return [[m.copy() for m in ax] for ax in st]

    def decode(self, state: list[list[np.ndarray]]) -> str | None:
        """Decode a grid-cell phase state back to its concept label strictly by SDR overlap."""
        mat = self._ensure_sdr_matrix()
        if mat is None:
            return None
        q = flatten_grid_sdr(state)
        target_bits = float(q.sum())
        overlaps = mat @ q
        best_i = int(np.argmax(overlaps))
        if float(overlaps[best_i]) >= target_bits - 1e-4:
            return self._label_order[best_i]
        return None

    def step_state(
        self,
        state: list[list[np.ndarray]],
        *,
        axis: int = 0,
        direction: int = +1,
    ) -> list[list[np.ndarray]]:
        """Execute one primitive motor step (+1 or -1) along ``axis``."""
        return [
            step_modules(mods, direction) if a == axis else [m.copy() for m in mods]
            for a, mods in enumerate(state)
        ]

    def measure_displacement(self, src_label: str, dst_label: str) -> list[list[int]] | None:
        """Extract multi-axis grid-cell displacement ``Δ(src -> dst)`` via phase correlation."""
        s = self.encode(src_label)
        d = self.encode(dst_label)
        if s is None or d is None:
            return None
        return [
            measure_phase_displacement(s_ax, d_ax)
            for s_ax, d_ax in zip(s, d, strict=True)
        ]

    def apply_displacement(
        self,
        state: list[list[np.ndarray]],
        disp: list[list[int]],
    ) -> list[list[np.ndarray]]:
        """Path-integrate ``state ⊕ disp`` via circular rolls across all axes & modules."""
        return [
            roll_modules(ax_mods, ax_sh)
            for ax_mods, ax_sh in zip(state, disp, strict=True)
        ]

    def invert_displacement_vec(self, disp: list[list[int]]) -> list[list[int]]:
        """Compute exact reverse displacement ``⊖ disp`` on the ring-attractor torus."""
        return [
            invert_phase_displacement(ax_sh, sc)
            for ax_sh, sc in zip(disp, self.axis_scales, strict=True)
        ]

    def walk_steps(
        self,
        start_label: str,
        steps: int,
        *,
        axis: int = 0,
    ) -> ExecutionTrace:
        """Execute ``|steps|`` primitive motor shifts from ``start_label`` along ``axis``."""
        st = self.encode(start_label)
        if st is None:
            return ExecutionTrace(
                frame_name=self.name,
                operator="motor_walk",
                inputs=(start_label, str(steps)),
                output=None,
                operator_kind="motor_walk",
                motor_steps=0,
            )
        direction = +1 if steps >= 0 else -1
        visited = [_norm_label(start_label)]
        for _ in range(abs(steps)):
            st = self.step_state(st, axis=axis, direction=direction)
            lbl = self.decode(st)
            if lbl is not None:
                visited.append(lbl)
        out = self.decode(st)
        return ExecutionTrace(
            frame_name=self.name,
            operator="motor_walk",
            inputs=(start_label, str(steps)),
            output=out,
            operator_kind="motor_walk",
            motor_steps=abs(steps),
            visited_states=visited,
        )

    def distance_steps(self, src_label: str, dst_label: str, *, axis: int = 0) -> int | None:
        """Measure shortest forward step count from ``src`` to ``dst`` by walking on the grid."""
        s = self.encode(src_label)
        d = self.encode(dst_label)
        if s is None or d is None:
            return None
        cur = s
        limit = max(len(self._label_order) + 2, 128)
        for k in range(limit):
            if is_same_grid_state(cur, d):
                return k
            cur = self.step_state(cur, axis=axis, direction=+1)
        return None

    # -----------------------------------------------------------------------
    # Generic Motor Program Execution & Tactile Operator Induction
    # -----------------------------------------------------------------------

    def _run_candidate_program(
        self,
        kind: OperatorKind,
        a_label: str,
        b_label: str,
        *,
        axis: int = 0,
        sub_operator: str = "",
        max_steps: int = 256,
        record_visited: bool = False,
    ) -> ExecutionTrace:
        """Execute one generic domain-agnostic cortical reference-frame program (0 LLM)."""
        if self.origin_label is None:
            return ExecutionTrace(self.name, kind, (a_label, b_label), None, kind, 0)
        origin_st = self.encode(self.origin_label)
        a_st = self.encode(a_label)
        b_st = self.encode(b_label)
        if origin_st is None or a_st is None or b_st is None:
            return ExecutionTrace(self.name, kind, (a_label, b_label), None, kind, 0)

        if kind == "compose_displacement":
            # 1-shot grid-cell vector composition: loc(A) ⊕ Δ(origin -> B)
            disp_b = [
                measure_phase_displacement(o_ax, b_ax)
                for o_ax, b_ax in zip(origin_st, b_st, strict=True)
            ]
            out_st = self.apply_displacement(a_st, disp_b)
            out_lbl = self.decode(out_st)
            return ExecutionTrace(
                frame_name=self.name,
                operator=kind,
                inputs=(a_label, b_label),
                output=out_lbl,
                operator_kind=kind,
                motor_steps=1,
                displacement_modules=disp_b,
                visited_states=[_norm_label(a_label), out_lbl] if out_lbl else [_norm_label(a_label)],
            )

        if kind == "invert_displacement":
            # 1-shot exact inverse grid displacement: loc(A) ⊖ Δ(origin -> B)
            disp_b = [
                measure_phase_displacement(o_ax, b_ax)
                for o_ax, b_ax in zip(origin_st, b_st, strict=True)
            ]
            inv_disp = self.invert_displacement_vec(disp_b)
            out_st = self.apply_displacement(a_st, inv_disp)
            out_lbl = self.decode(out_st)
            return ExecutionTrace(
                frame_name=self.name,
                operator=kind,
                inputs=(a_label, b_label),
                output=out_lbl,
                operator_kind=kind,
                motor_steps=1,
                displacement_modules=inv_disp,
                visited_states=[_norm_label(a_label), out_lbl] if out_lbl else [_norm_label(a_label)],
            )

        if kind == "iterative_dual_step":
            # Step-by-step sensorimotor loop: (A <- step_fwd, B <- step_bwd) until B == origin
            cur_a = a_st
            cur_b = b_st
            visited: list[str] = [_norm_label(a_label)] if record_visited else []
            steps = 0
            while not is_same_grid_state(cur_b, origin_st) and steps < max_steps:
                cur_a = self.step_state(cur_a, axis=axis, direction=+1)
                cur_b = self.step_state(cur_b, axis=axis, direction=-1)
                steps += 1
                if record_visited:
                    lbl = self.decode(cur_a)
                    if lbl is not None:
                        visited.append(lbl)
            out_lbl = self.decode(cur_a) if is_same_grid_state(cur_b, origin_st) else None
            return ExecutionTrace(
                frame_name=self.name,
                operator=kind,
                inputs=(a_label, b_label),
                output=out_lbl,
                operator_kind=kind,
                motor_steps=steps,
                visited_states=visited,
            )

        if kind == "iterative_repeat_subop":
            # Level-2 Hierarchical Composition: start acc = origin, apply learned sub_op(acc, A)
            # while stepping counter B backward until B == origin!
            sub_op = self.operators.get(sub_operator)
            if sub_op is None or sub_op.kind == "iterative_repeat_subop":
                return ExecutionTrace(self.name, kind, (a_label, b_label), None, kind, 0)
            acc_lbl: str | None = self.origin_label
            cur_b = b_st
            visited = [self.origin_label] if record_visited else []
            total_steps = 0
            outer_iters = 0
            while not is_same_grid_state(cur_b, origin_st) and outer_iters < max_steps:
                if acc_lbl is None:
                    break
                sub_tr = self._run_candidate_program(
                    sub_op.kind,
                    acc_lbl,
                    a_label,
                    axis=sub_op.axis,
                    max_steps=max_steps,
                    record_visited=False,
                )
                acc_lbl = sub_tr.output
                total_steps += max(1, sub_tr.motor_steps)
                cur_b = self.step_state(cur_b, axis=axis, direction=-1)
                outer_iters += 1
                if record_visited and acc_lbl is not None:
                    visited.append(acc_lbl)
            out_lbl = acc_lbl if is_same_grid_state(cur_b, origin_st) else None
            return ExecutionTrace(
                frame_name=self.name,
                operator=kind,
                inputs=(a_label, b_label),
                output=out_lbl,
                operator_kind=f"{kind}({sub_operator})",
                motor_steps=total_steps,
                visited_states=visited,
            )

        return ExecutionTrace(self.name, kind, (a_label, b_label), None, kind, 0)

    def induce_operator(
        self,
        op_name: str,
        examples: list[tuple[str, str, str]],
        *,
        axis: int = 0,
        preferred_candidates: list[tuple[OperatorKind, str]] | None = None,
        rule_text: str = "",
    ) -> CorticalOperator | None:
        """Induce a cortical operator purely by tactile trial-and-error over generic motor programs.

        Tests candidate reference-frame programs on ``examples`` (``(a, b, expected_out)``).
        Any mismatch hits a tactile wall and eliminates that hypothesis. Only a program
        with **0 tactile walls across all examples** is crystallized into the column.
        """
        if not examples:
            return None

        # Candidate order: English-grounded hypotheses first (if any), then generic TBP primitives
        candidates: list[tuple[OperatorKind, str]] = list(preferred_candidates or [])
        base_cands: list[tuple[OperatorKind, str]] = [
            ("compose_displacement", ""),
            ("invert_displacement", ""),
            ("iterative_dual_step", ""),
        ]
        # Hierarchical Level-2 composition over any already-learned Level-1 operators!
        for existing_name, existing_op in self.operators.items():
            if existing_name != op_name and existing_op.kind != "iterative_repeat_subop":
                base_cands.append(("iterative_repeat_subop", existing_name))

        for cand in base_cands:
            if cand not in candidates:
                candidates.append(cand)

        walls_hit = 0
        for kind, sub_op in candidates:
            ok_all = True
            for a, b, want in examples:
                tr = self._run_candidate_program(kind, a, b, axis=axis, sub_operator=sub_op)
                if tr.output != _norm_label(want):
                    ok_all = False
                    walls_hit += 1
                    break
            if ok_all:
                op = CorticalOperator(
                    name=_norm_label(op_name),
                    kind=kind,
                    axis=axis,
                    sub_operator=sub_op,
                    verified_examples=len(examples),
                    tactile_walls_during_induction=walls_hit,
                    grounded_from_english=bool(preferred_candidates and (kind, sub_op) in preferred_candidates),
                    rule_text=rule_text,
                )
                self.operators[op.name] = op
                return op
        return None

    def register_operator(self, op: CorticalOperator) -> None:
        """Directly bind an English-rule-grounded operator onto this reference frame."""
        self.operators[_norm_label(op.name)] = op

    def execute(
        self,
        op_name: str,
        a_label: str,
        b_label: str,
        *,
        record_visited: bool = False,
        force_iterative: bool = False,
    ) -> ExecutionTrace:
        """Execute a learned operator on ``(a_label, b_label)`` with 0 LLM calls."""
        key = _norm_label(op_name)
        op = self.operators.get(key)
        if op is None:
            return ExecutionTrace(self.name, key, (a_label, b_label), None, "unknown_operator", 0)
        kind: OperatorKind = (
            "iterative_dual_step"
            if (force_iterative and op.kind == "compose_displacement")
            else op.kind
        )
        tr = self._run_candidate_program(
            kind,
            a_label,
            b_label,
            axis=op.axis,
            sub_operator=op.sub_operator,
            record_visited=record_visited,
        )
        tr.operator = op.name
        return tr

    def execute_inverse(
        self,
        op_name: str,
        target_label: str,
        operand_label: str,
    ) -> ExecutionTrace:
        """Zero-shot inverse of a learned displacement operator (e.g. subtraction from addition!).

        Given ``target`` and ``operand`` with ZERO inverse training, computes the exact
        reverse displacement on the grid-cell torus: ``target ⊖ Δ(origin -> operand)``.
        """
        key = _norm_label(op_name)
        op = self.operators.get(key)
        if op is None:
            return ExecutionTrace(self.name, f"inverse({key})", (target_label, operand_label), None, "unknown", 0)
        if op.kind in ("compose_displacement", "iterative_dual_step"):
            tr = self._run_candidate_program(
                "invert_displacement",
                target_label,
                operand_label,
                axis=op.axis,
            )
            tr.operator = f"inverse({op.name})"
            return tr
        if op.kind == "invert_displacement":
            tr = self._run_candidate_program(
                "compose_displacement",
                target_label,
                operand_label,
                axis=op.axis,
            )
            tr.operator = f"inverse({op.name})"
            return tr
        return ExecutionTrace(self.name, f"inverse({op.name})", (target_label, operand_label), None, "unsupported", 0)

    # -----------------------------------------------------------------------
    # Serialization for CorticalStore meta
    # -----------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "axis_names": list(self.axis_names),
            "axis_scales": [list(sc) for sc in self.axis_scales],
            "axis_periods": list(self.axis_periods),
            "origin_label": self.origin_label,
            "raw_transitions": [list(t) for t in self._raw_transitions],
            "operators": {k: op.to_dict() for k, op in self.operators.items()},
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> CorticalGridFrame:
        scales = tuple(int(x) for x in (d.get("axis_scales") or [DEFAULT_GRID_SCALES])[0])
        # Use default coprime scales initially when rebuilding unless cyclic period was already set
        init_scales = DEFAULT_GRID_SCALES if len(scales) == 1 else scales
        frame = cls(
            name=str(d["name"]),
            axis_names=tuple(d.get("axis_names") or ("axis_0",)),
            scales=init_scales,
        )
        if d.get("origin_label"):
            frame.anchor_origin(str(d["origin_label"]))
        for s, dst, ax in d.get("raw_transitions") or []:
            frame.observe_transition(str(s), str(dst), axis=int(ax))
        for k, op_d in (d.get("operators") or {}).items():
            frame.operators[str(k)] = CorticalOperator.from_dict(op_d)
        return frame


# ---------------------------------------------------------------------------
# 4. Option B: Plain-English Rule Grounding via 0-LLM Round-2 Wernicke
# ---------------------------------------------------------------------------


@dataclass
class RuleIngestionOutcome:
    """Summary of plain-English rules digested into cortical grid-cell frames (0 LLM)."""

    frame_name: str
    transitions_added: int = 0
    cycle_period_detected: int | None = None
    operators_grounded: list[str] = field(default_factory=list)
    wernicke_events_parsed: int = 0
    llm_calls: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_name": self.frame_name,
            "transitions_added": self.transitions_added,
            "cycle_period_detected": self.cycle_period_detected,
            "operators_grounded": list(self.operators_grounded),
            "wernicke_events_parsed": self.wernicke_events_parsed,
            "llm_calls": self.llm_calls,
        }


def _clean_span(span: str) -> str:
    s = span.strip().strip(".,;:!?\"'")
    s = re.sub(r"^(?:the|a|an)\s+", "", s, flags=re.IGNORECASE)
    return _norm_label(s)


def _extract_order_transitions_from_events(
    events: list[Any],
) -> list[tuple[str, str]]:
    """Extract ordered pairs ``(prev, next)`` strictly from Wernicke Stage 3 EventFrames."""
    pairs: list[tuple[str, str]] = []
    for ev in events:
        act = _norm_label(getattr(ev, "action_stem", ""))
        ag = _clean_span(getattr(ev, "agent", ""))
        pat = _clean_span(getattr(ev, "patient", ""))
        obls = [(p.lower(), _clean_span(sp)) for p, sp in (getattr(ev, "obliques", None) or [])]

        # "B comes after A" / "B is after A" / "B follows A" -> (A, B)
        if act in {"follow", "succeed"} and ag and pat and ag != pat:
            pairs.append((pat, ag))
            continue
        if act in {"precede"} and ag and pat and ag != pat:
            pairs.append((ag, pat))
            continue
        if ag:
            for prep, sp in obls:
                if prep == "after" and sp and sp != ag:
                    pairs.append((sp, ag))
                elif prep == "before" and sp and sp != ag:
                    pairs.append((ag, sp))
    return pairs


def _ground_procedural_rule_from_events(
    sentence: str,
    events: list[Any],
    frame: CorticalGridFrame,
) -> tuple[str, list[tuple[OperatorKind, str]]] | None:
    """Map Wernicke-parsed procedural English rules onto generic reference-frame motor programs.

    Inspects the structured Stage 3 EventFrames (actions + direction obliques + references to
    already-learned operator names in ``frame.operators``) to propose ranked motor hypotheses
    without hardcoded math formulas.
    """
    low = sentence.lower()
    # Identify the operator being defined: prefer the lead Wernicke EventFrame action stem
    # (e.g. "To add B to A, ..." -> action_stem="add", "To multiply A by B, ..." -> "multiply")
    op_name = ""
    if events:
        lead_act = _norm_label(getattr(events[0], "action_stem", ""))
        if (
            lead_act
            and lead_act not in {"be", "have", "come", "follow", "precede", "do", "make"}
            and re.match(rf"^\s*(?:to\s+)?{re.escape(lead_act)}\b", low)
        ):
            op_name = lead_act
    if not op_name:
        m_def = re.match(r"^\s*(?:to\s+)?([a-z][a-z0-9_-]{1,20})\b", low)
        if not m_def:
            return None
        op_name = m_def.group(1)
    if op_name in {"the", "a", "an", "if", "when", "remember", "this", "that"}:
        return None

    # Collect parsed action stems and modifiers from Wernicke EventFrames
    action_stems = {_norm_label(getattr(ev, "action_stem", "")) for ev in events}
    all_words = set(re.findall(r"[a-z0-9_]+", low))
    has_forward = bool(all_words & {"forward", "forwards", "up", "next", "ahead", "right", "north", "east"})
    has_backward = bool(all_words & {"backward", "backwards", "back", "down", "previous", "left", "south", "west"})
    has_repeat = bool(
        (action_stems & {"repeat", "apply", "do"})
        or (all_words & {"repeat", "repeated", "repeatedly", "times", "apply"})
    )

    # Check if the rule references an ALREADY-LEARNED operator on this reference frame!
    referenced_subops = [
        existing for existing in frame.operators
        if existing != op_name and re.search(rf"\b{re.escape(existing)}\b", low)
    ]

    ranked: list[tuple[OperatorKind, str]] = []
    if has_repeat and referenced_subops:
        for sub in referenced_subops:
            ranked.append(("iterative_repeat_subop", sub))
    elif has_forward and has_backward:
        # "step A forward and step B backward until B reaches origin"
        ranked.append(("compose_displacement", ""))
        ranked.append(("iterative_dual_step", ""))
    elif has_forward and not has_backward:
        ranked.append(("compose_displacement", ""))
        ranked.append(("iterative_dual_step", ""))
    elif has_backward and not has_forward:
        ranked.append(("invert_displacement", ""))

    return (op_name, ranked) if ranked else None


# ---------------------------------------------------------------------------
# 5. CorticalGridMemory: Multi-Frame Registry Persisted in CorticalStore
# ---------------------------------------------------------------------------


class CorticalGridMemory:
    """Manages all learned :class:`CorticalGridFrame` spaces inside ``CorticalStore`` meta."""

    META_KEY = "grid_frames_v1"

    def __init__(self, frames: dict[str, CorticalGridFrame] | None = None) -> None:
        self.frames: dict[str, CorticalGridFrame] = dict(frames or {})

    def get_or_create_frame(
        self,
        name: str,
        *,
        axis_names: tuple[str, ...] = ("axis_0",),
        scales: tuple[int, ...] = DEFAULT_GRID_SCALES,
    ) -> CorticalGridFrame:
        key = _norm_label(name)
        if key not in self.frames:
            self.frames[key] = CorticalGridFrame(key, axis_names=axis_names, scales=scales)
        return self.frames[key]

    def find_frame_for_concepts(self, *labels: str) -> CorticalGridFrame | None:
        """Find a reference frame that already anchors all given concept labels."""
        norms = [_norm_label(x) for x in labels if x and x.strip()]
        if not norms:
            return None
        for fr in self.frames.values():
            if all(n in fr.label_to_state for n in norms):
                return fr
        return None

    def find_frame_with_operator(self, op_name: str, *labels: str) -> CorticalGridFrame | None:
        key = _norm_label(op_name)
        norms = [_norm_label(x) for x in labels if x and x.strip()]
        for fr in self.frames.values():
            if key in fr.operators and all(n in fr.label_to_state for n in norms):
                return fr
        return None

    def ingest_english_rules(
        self,
        text: str,
        *,
        frame_name: str,
        grammar: CorticalGrammarModel | None = None,
        verify_examples: dict[str, list[tuple[str, str, str]]] | None = None,
        axis: int = 0,
    ) -> RuleIngestionOutcome:
        """Digest plain-English ordering & procedural rules via 0-LLM Round-2 Wernicke."""
        frame = self.get_or_create_frame(frame_name)
        out = RuleIngestionOutcome(frame_name=frame.name)

        # Split into individual sentences cleanly
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text.strip()) if s.strip()]

        for sent in sentences:
            events: list[Any] = []
            if grammar is not None:
                rsess = CorticalReadingSession(grammar)
                events = rsess.read_passage(sent)
                out.wernicke_events_parsed += len(events)

            # 1. Extract ordered transition pairs from Wernicke Stage 3 EventFrames
            pairs = _extract_order_transitions_from_events(events)
            # Clean fallback if grammar is unavailable in lightweight unit tests
            if not pairs and grammar is None:
                m_after = re.match(
                    r"^(?:the\s+)?(.+?)\s+(?:comes?\s+after|follows?)\s+(?:the\s+)?(.+?)[.!?]?$",
                    sent,
                    flags=re.IGNORECASE,
                )
                if m_after:
                    pairs = [(_clean_span(m_after.group(2)), _clean_span(m_after.group(1)))]

            for prev_lbl, next_lbl in pairs:
                if frame.observe_transition(prev_lbl, next_lbl, axis=axis):
                    out.transitions_added += 1

            # 2. Check if this sentence defines a procedural operator rule!
            grounded = _ground_procedural_rule_from_events(sent, events, frame)
            if grounded is not None:
                op_name, ranked_hyps = grounded
                exs = (verify_examples or {}).get(op_name)
                if exs:
                    op = frame.induce_operator(
                        op_name,
                        exs,
                        axis=axis,
                        preferred_candidates=ranked_hyps,
                        rule_text=sent,
                    )
                    if op is not None:
                        out.operators_grounded.append(op.name)
                elif ranked_hyps:
                    top_kind, top_sub = ranked_hyps[0]
                    frame.register_operator(
                        CorticalOperator(
                            name=op_name,
                            kind=top_kind,
                            axis=axis,
                            sub_operator=top_sub,
                            grounded_from_english=True,
                            rule_text=sent,
                        )
                    )
                    out.operators_grounded.append(op_name)

        out.cycle_period_detected = frame.axis_periods[axis]
        return out

    def save_to_store(self, store: Any) -> None:
        payload = {k: fr.to_dict() for k, fr in self.frames.items()}
        store.set_meta(self.META_KEY, payload)

    @classmethod
    def from_store(cls, store: Any) -> CorticalGridMemory:
        raw = store.get_meta(cls.META_KEY, None)
        if not isinstance(raw, dict):
            return cls()
        frames: dict[str, CorticalGridFrame] = {}
        for k, fr_d in raw.items():
            if isinstance(fr_d, dict):
                frames[str(k)] = CorticalGridFrame.from_dict(fr_d)
        return cls(frames)

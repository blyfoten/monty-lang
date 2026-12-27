"""Goal-directed SymPy Symbolic & Mechanical Motor Environment ("Thinking by Acting").

Models algebraic manipulation and mechanical formula rearrangement as a real
sensorimotor control task with exact SymPy physics/math ground truth:

  - **State:** An exact SymPy equation ``Eq(lhs, rhs)`` plus a ``target_var`` to
    isolate (or a symbolic derivative to evaluate).
  - **Motor Actions (7 general symbolic operators):**
    ``swap_sides``, ``expand_lhs``, ``multiply_denom``, ``subtract_const``,
    ``divide_coeff``, ``take_sqrt``, ``apply_diff``.
  - **Tactile Feedback:** Every motor action is executed symbolically in SymPy.
    Valid simplification steps return ``contact="progress"`` (or ``"goal"`` when
    the exact symbolic solution is reached); inapplicable or cyclic moves return
    ``contact="wall"`` (hard tactile resistance).
  - **Target-Centered Sensory Observation:** Extracts variable-name-agnostic
    structural features of the current equation WITHOUT leaking action names,
    so Monty must discover sensorimotor affordances solely from SymPy contact.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import sympy as sp

MotorAction = Literal[
    "swap_sides",
    "expand_lhs",
    "multiply_denom",
    "subtract_const",
    "divide_coeff",
    "take_sqrt",
    "apply_diff",
]

ALL_MOTOR_ACTIONS: tuple[MotorAction, ...] = (
    "swap_sides",
    "expand_lhs",
    "multiply_denom",
    "subtract_const",
    "divide_coeff",
    "take_sqrt",
    "apply_diff",
)

ContactKind = Literal["progress", "wall", "goal"]


@dataclass(frozen=True)
class SymPyProblem:
    """One symbolic math or mechanical physics equation-solving problem."""

    problem_id: str
    domain: str
    description: str
    lhs: sp.Expr
    rhs: sp.Expr
    target: sp.Symbol
    expected_rhs: sp.Expr
    min_steps: int


@dataclass
class MotorStepResult:
    """Result of executing one symbolic motor action in SymPy."""

    action: MotorAction
    contact: ContactKind
    lhs: sp.Expr
    rhs: sp.Expr
    done: bool
    reason: str
    structure_text: str
    canonical_eq: str


def _has_unevaluated_derivative(expr: sp.Expr) -> bool:
    return bool(expr.atoms(sp.Derivative))


def _has_expandable_group(expr: sp.Expr) -> bool:
    """True when expr has parentheses/grouped sum inside a product (without fractions)."""
    _, denom = sp.fraction(sp.together(expr))
    if denom != 1:
        return False
    # Check if expanding strictly changes tree structure (e.g., 3*(x + 4) -> 3*x + 12)
    expanded = sp.expand(expr)
    if expanded == expr:
        return False
    # Avoid treating pure monomial powers like (2*x)**2 as unexpanded group if simple
    return any(
        isinstance(node, sp.Mul) and any(isinstance(arg, sp.Add) for arg in node.args)
        for node in sp.preorder_traversal(expr)
    )


def _extract_non_target_addends(expr: sp.Expr, target: sp.Symbol) -> sp.Expr:
    """Sum of additive terms in ``expr`` that do not contain ``target``."""
    if not isinstance(expr, sp.Add):
        return sp.Integer(0)
    consts = [t for t in expr.args if target not in t.free_symbols]
    if not consts:
        return sp.Integer(0)
    return sp.Add(*consts)


def _extract_non_target_factors(expr: sp.Expr, target: sp.Symbol) -> sp.Expr:
    """Product of multiplicative factors in ``expr`` that do not contain ``target``."""
    if not isinstance(expr, sp.Mul):
        return sp.Integer(1)
    factors = [f for f in expr.args if target not in f.free_symbols]
    if not factors:
        return sp.Integer(1)
    return sp.Mul(*factors)


def _canonicalize_equation(lhs: sp.Expr, rhs: sp.Expr, target: sp.Symbol) -> str:
    """Rename target -> u and auxiliary symbols -> a, b, c... for variable-name invariance."""
    other_syms = sorted(
        (lhs.free_symbols | rhs.free_symbols) - {target},
        key=lambda s: s.name,
    )
    subs_map: dict[sp.Symbol, sp.Symbol] = {target: sp.Symbol("u", positive=True)}
    canon_names = ["a", "b", "c", "d", "e", "f"]
    for idx, sym in enumerate(other_syms):
        name = canon_names[idx] if idx < len(canon_names) else f"p{idx}"
        subs_map[sym] = sp.Symbol(name, positive=True)
    c_lhs = lhs.xreplace(subs_map)
    c_rhs = rhs.xreplace(subs_map)
    return f"{c_lhs} = {c_rhs}"


def describe_equation_state(lhs: sp.Expr, rhs: sp.Expr, target: sp.Symbol) -> tuple[str, str]:
    """Extract target-centered, action-name-free algebraic perception of (lhs, rhs).

    Returns ``(structure_text, canonical_eq)``. Deliberately omits all motor
    action names so Monty must learn affordances strictly from SymPy contact.
    """
    canonical_eq = _canonicalize_equation(lhs, rhs, target)

    if _has_unevaluated_derivative(lhs) or _has_unevaluated_derivative(rhs):
        return (
            "Algebraic view: equation contains an unevaluated rate-of-change calculus operator waiting for slope evaluation.",
            canonical_eq,
        )

    lhs_has = target in lhs.free_symbols
    rhs_has = target in rhs.free_symbols

    if not lhs_has and rhs_has:
        return (
            "Algebraic view: target unknown sits exclusively on the right side while left side holds known quantities.",
            canonical_eq,
        )

    _, denom = sp.fraction(sp.together(lhs))
    has_denom = denom != 1
    has_group = _has_expandable_group(lhs)
    add_offset = _extract_non_target_addends(lhs, target)
    has_add_offset = add_offset != 0
    mul_factor = _extract_non_target_factors(lhs, target)
    has_mul_factor = (mul_factor != 1) and (not has_denom) and (not has_group)
    is_pure_square = bool(lhs == target**2)
    is_solved = bool(lhs == target and not rhs_has)

    if is_solved:
        return (
            "Algebraic view: target unknown is completely isolated alone on the left side.",
            canonical_eq,
        )

    clauses: list[str] = ["target unknown sits on the left side"]
    if has_denom:
        if target in denom.free_symbols:
            clauses.append("inside a rational fraction where target sits in the lower denominator")
        else:
            clauses.append("inside a rational fraction with a non-trivial lower denominator")
    if has_group:
        clauses.append("nested inside a grouped parenthesized sum within a product")
    if has_add_offset and not has_denom and not has_group:
        clauses.append("combined in a sum with a separate extra offset term")
    if has_mul_factor and not has_add_offset:
        if target**2 in lhs.atoms(sp.Pow):
            clauses.append("as a squared term scaled by a multiplicative factor")
        else:
            clauses.append("scaled by an attached multiplicative factor with no offset term")
    if is_pure_square:
        clauses.append("as a clean isolated second power with unity scale and no offset")

    return "Algebraic view: " + ", ".join(clauses) + ".", canonical_eq


class SymPyMotorEnvironment:
    """Interactive exact SymPy equation-manipulation environment for Monty."""

    def __init__(self, problem: SymPyProblem) -> None:
        self.problem = problem
        self.lhs: sp.Expr = problem.lhs
        self.rhs: sp.Expr = problem.rhs
        self.target: sp.Symbol = problem.target
        self.steps_taken: int = 0
        self.walls_hit: int = 0

    def reset(self) -> tuple[str, str]:
        self.lhs = self.problem.lhs
        self.rhs = self.problem.rhs
        self.steps_taken = 0
        self.walls_hit = 0
        return describe_equation_state(self.lhs, self.rhs, self.target)

    def is_goal(self) -> bool:
        """Exact SymPy verification that target is isolated and equals ground-truth RHS."""
        if _has_unevaluated_derivative(self.lhs) or _has_unevaluated_derivative(self.rhs):
            return False
        if self.lhs != self.target:
            return False
        if self.target in self.rhs.free_symbols:
            return False
        diff = sp.simplify(self.rhs - self.problem.expected_rhs)
        return bool(diff == 0)

    def step(self, action: MotorAction) -> MotorStepResult:
        """Apply one symbolic motor operator; return progress, goal, or tactile wall."""
        self.steps_taken += 1
        old_lhs, old_rhs = self.lhs, self.rhs
        new_lhs, new_rhs = old_lhs, old_rhs
        valid = False
        reason = "no_op"

        if action == "apply_diff":
            if _has_unevaluated_derivative(old_lhs) or _has_unevaluated_derivative(old_rhs):
                new_lhs = old_lhs.doit()
                new_rhs = old_rhs.doit()
                valid = (new_lhs != old_lhs) or (new_rhs != old_rhs)
                reason = "evaluated symbolic derivative"

        elif action == "swap_sides":
            # Progress only when target is on RHS and absent from LHS
            if (self.target not in old_lhs.free_symbols) and (
                self.target in old_rhs.free_symbols
            ):
                new_lhs, new_rhs = old_rhs, old_lhs
                valid = True
                reason = "moved target side to LHS"

        elif action == "expand_lhs":
            if (
                self.target in old_lhs.free_symbols
                and not _has_unevaluated_derivative(old_lhs)
                and _has_expandable_group(old_lhs)
            ):
                new_lhs = sp.expand(old_lhs)
                valid = new_lhs != old_lhs
                reason = "expanded grouped product on LHS"

        elif action == "multiply_denom":
            if self.target in old_lhs.free_symbols and not _has_unevaluated_derivative(old_lhs):
                num, denom = sp.fraction(sp.together(old_lhs))
                if denom != 1:
                    new_lhs = sp.simplify(num)
                    new_rhs = sp.simplify(old_rhs * denom)
                    valid = True
                    reason = f"cleared denominator ({denom})"

        elif action == "subtract_const":
            if (
                self.target in old_lhs.free_symbols
                and not _has_unevaluated_derivative(old_lhs)
                and not _has_expandable_group(old_lhs)
            ):
                _, denom = sp.fraction(sp.together(old_lhs))
                offset = _extract_non_target_addends(old_lhs, self.target)
                if denom == 1 and offset != 0:
                    new_lhs = sp.simplify(old_lhs - offset)
                    new_rhs = sp.simplify(old_rhs - offset)
                    valid = True
                    reason = f"removed additive offset ({offset})"

        elif action == "divide_coeff":
            if (
                self.target in old_lhs.free_symbols
                and not _has_unevaluated_derivative(old_lhs)
                and not _has_expandable_group(old_lhs)
            ):
                _, denom = sp.fraction(sp.together(old_lhs))
                offset = _extract_non_target_addends(old_lhs, self.target)
                factor = _extract_non_target_factors(old_lhs, self.target)
                if denom == 1 and offset == 0 and factor != 1:
                    new_lhs = sp.simplify(old_lhs / factor)
                    new_rhs = sp.simplify(old_rhs / factor)
                    valid = True
                    reason = f"divided multiplicative factor ({factor})"

        elif action == "take_sqrt" and old_lhs == self.target**2:
            new_lhs = self.target
            new_rhs = sp.simplify(sp.sqrt(old_rhs))
            valid = True
            reason = "took positive square root"

        if not valid:
            self.walls_hit += 1
            s_text, c_eq = describe_equation_state(self.lhs, self.rhs, self.target)
            return MotorStepResult(
                action=action,
                contact="wall",
                lhs=self.lhs,
                rhs=self.rhs,
                done=False,
                reason=f"tactile wall: {action} inapplicable to ({old_lhs} = {old_rhs})",
                structure_text=s_text,
                canonical_eq=c_eq,
            )

        self.lhs, self.rhs = new_lhs, new_rhs
        done = self.is_goal()
        s_text, c_eq = describe_equation_state(self.lhs, self.rhs, self.target)
        return MotorStepResult(
            action=action,
            contact="goal" if done else "progress",
            lhs=self.lhs,
            rhs=self.rhs,
            done=done,
            reason=reason,
            structure_text=s_text,
            canonical_eq=c_eq,
        )


def _sym(name: str) -> sp.Symbol:
    return sp.Symbol(name, positive=True)


def build_training_problems() -> list[SymPyProblem]:
    """12 training problems covering linear, parenthesized, physics, fractional, quadratic, and calculus."""
    x, f1, d1, f2, d2 = _sym("x"), _sym("F1"), _sym("d1"), _sym("F2"), _sym("d2")
    v, i_sym, r_sym = _sym("V"), _sym("I"), _sym("R")
    u_sym, k_sym = _sym("U"), _sym("k")
    w1, n1, w2, n2 = _sym("w1"), _sym("N1"), _sym("w2"), _sym("N2")
    p_sym, s_sym = _sym("P"), _sym("s")
    dy = _sym("dy")

    return [
        SymPyProblem(
            problem_id="train_linear_basic",
            domain="algebra",
            description="Solve 3*x + 5 = 20 for x",
            lhs=3 * x + 5,
            rhs=sp.Integer(20),
            target=x,
            expected_rhs=sp.Integer(5),
            min_steps=2,
        ),
        SymPyProblem(
            problem_id="train_linear_paren",
            domain="algebra",
            description="Solve 2*(x + 4) = 18 for x",
            lhs=sp.Mul(2, x + 4, evaluate=False),
            rhs=sp.Integer(18),
            target=x,
            expected_rhs=sp.Integer(5),
            min_steps=3,
        ),
        SymPyProblem(
            problem_id="train_fraction_linear",
            domain="algebra",
            description="Solve (2*x - 6)/3 = 4 for x",
            lhs=(2 * x - 6) / 3,
            rhs=sp.Integer(4),
            target=x,
            expected_rhs=sp.Integer(9),
            min_steps=3,
        ),
        SymPyProblem(
            problem_id="train_lever_torque",
            domain="mechanics",
            description="Solve F1*d1 = F2*d2 for d2",
            lhs=f1 * d1,
            rhs=f2 * d2,
            target=d2,
            expected_rhs=f1 * d1 / f2,
            min_steps=2,
        ),
        SymPyProblem(
            problem_id="train_ohm_current",
            domain="physics",
            description="Solve V = I*R for I",
            lhs=v,
            rhs=i_sym * r_sym,
            target=i_sym,
            expected_rhs=v / r_sym,
            min_steps=2,
        ),
        SymPyProblem(
            problem_id="train_ohm_denom",
            domain="physics",
            description="Solve I = V/R for R",
            lhs=i_sym,
            rhs=v / r_sym,
            target=r_sym,
            expected_rhs=v / i_sym,
            min_steps=4,
        ),
        SymPyProblem(
            problem_id="train_hooke_spring_x",
            domain="mechanics",
            description="Solve U = k*x^2/2 for x",
            lhs=u_sym,
            rhs=k_sym * x**2 / 2,
            target=x,
            expected_rhs=sp.sqrt(2 * u_sym / k_sym),
            min_steps=4,
        ),
        SymPyProblem(
            problem_id="train_gear_speed",
            domain="mechanics",
            description="Solve w1*N1 = w2*N2 for w2",
            lhs=w1 * n1,
            rhs=w2 * n2,
            target=w2,
            expected_rhs=w1 * n1 / n2,
            min_steps=2,
        ),
        SymPyProblem(
            problem_id="train_ohm_power_v",
            domain="physics",
            description="Solve P = V^2/R for V",
            lhs=p_sym,
            rhs=v**2 / r_sym,
            target=v,
            expected_rhs=sp.sqrt(p_sym * r_sym),
            min_steps=3,
        ),
        SymPyProblem(
            problem_id="train_pure_square",
            domain="algebra",
            description="Solve s^2 = 49 for s",
            lhs=s_sym**2,
            rhs=sp.Integer(49),
            target=s_sym,
            expected_rhs=sp.Integer(7),
            min_steps=1,
        ),
        SymPyProblem(
            problem_id="train_deriv_cubic",
            domain="calculus",
            description="Differentiate 4*x^3 with respect to x",
            lhs=dy,
            rhs=sp.Derivative(4 * x**3, x),
            target=dy,
            expected_rhs=12 * x**2,
            min_steps=1,
        ),
        SymPyProblem(
            problem_id="train_deriv_poly",
            domain="calculus",
            description="Differentiate 2*x^5 + 3*x with respect to x",
            lhs=dy,
            rhs=sp.Derivative(2 * x**5 + 3 * x, x),
            target=dy,
            expected_rhs=10 * x**4 + 3,
            min_steps=1,
        ),
    ]


def build_unseen_test_problems() -> list[SymPyProblem]:
    """12 completely unseen held-out math & physics equations (new formulas, symbols, & constants)."""
    y, t, a, z = _sym("y"), _sym("t"), _sym("a"), _sym("z")
    p, v_vol, n_mol, r_gas, temp = (
        _sym("P_gas"),
        _sym("Vol"),
        _sym("n_mol"),
        _sym("R_gas"),
        _sym("Temp"),
    )
    e_kin, m_mass, vel = _sym("E_kin"), _sym("m_mass"), _sym("vel")
    fc, rad = _sym("F_c"), _sym("rad")
    vf, v0, acc = _sym("v_f"), _sym("v_0"), _sym("acc")
    tau_net, f_app, arm, tau_drag = _sym("tau_net"), _sym("F_app"), _sym("arm"), _sym("tau_drag")
    q_heat, c_spec, dt = _sym("Q_heat"), _sym("c_spec"), _sym("dT")
    rho, v_flow, p_dyn = _sym("rho"), _sym("v_flow"), _sym("P_dyn")
    slope = _sym("slope")

    return [
        SymPyProblem(
            problem_id="test_unseen_linear",
            domain="algebra",
            description="Solve 5*t - 10 = 25 for t",
            lhs=5 * t - 10,
            rhs=sp.Integer(25),
            target=t,
            expected_rhs=sp.Integer(7),
            min_steps=2,
        ),
        SymPyProblem(
            problem_id="test_unseen_paren_offset",
            domain="algebra",
            description="Solve 4*(y - 3) + 8 = 20 for y",
            lhs=sp.Add(sp.Mul(4, y - 3, evaluate=False), 8, evaluate=False),
            rhs=sp.Integer(20),
            target=y,
            expected_rhs=sp.Integer(6),
            min_steps=3,
        ),
        SymPyProblem(
            problem_id="test_unseen_fractional",
            domain="algebra",
            description="Solve (3*a + 6)/2 = 9 for a",
            lhs=(3 * a + 6) / 2,
            rhs=sp.Integer(9),
            target=a,
            expected_rhs=sp.Integer(4),
            min_steps=3,
        ),
        SymPyProblem(
            problem_id="test_ideal_gas_temp",
            domain="physics",
            description="Solve P_gas*Vol = n_mol*R_gas*Temp for Temp",
            lhs=p * v_vol,
            rhs=n_mol * r_gas * temp,
            target=temp,
            expected_rhs=p * v_vol / (n_mol * r_gas),
            min_steps=2,
        ),
        SymPyProblem(
            problem_id="test_kinetic_energy_vel",
            domain="mechanics",
            description="Solve E_kin = m_mass*vel^2/2 for vel",
            lhs=e_kin,
            rhs=m_mass * vel**2 / 2,
            target=vel,
            expected_rhs=sp.sqrt(2 * e_kin / m_mass),
            min_steps=4,
        ),
        SymPyProblem(
            problem_id="test_centripetal_radius",
            domain="mechanics",
            description="Solve F_c = m_mass*vel^2/rad for rad",
            lhs=fc,
            rhs=m_mass * vel**2 / rad,
            target=rad,
            expected_rhs=m_mass * vel**2 / fc,
            min_steps=4,
        ),
        SymPyProblem(
            problem_id="test_kinematics_accel",
            domain="mechanics",
            description="Solve v_f = v_0 + acc*t for acc",
            lhs=vf,
            rhs=v0 + acc * t,
            target=acc,
            expected_rhs=(vf - v0) / t,
            min_steps=3,
        ),
        SymPyProblem(
            problem_id="test_net_torque_arm",
            domain="mechanics",
            description="Solve tau_net = F_app*arm - tau_drag for arm",
            lhs=tau_net,
            rhs=f_app * arm - tau_drag,
            target=arm,
            expected_rhs=(tau_net + tau_drag) / f_app,
            min_steps=3,
        ),
        SymPyProblem(
            problem_id="test_calorimetry_dt",
            domain="physics",
            description="Solve Q_heat = m_mass*c_spec*dT for dT",
            lhs=q_heat,
            rhs=m_mass * c_spec * dt,
            target=dt,
            expected_rhs=q_heat / (m_mass * c_spec),
            min_steps=2,
        ),
        SymPyProblem(
            problem_id="test_dynamic_pressure_v",
            domain="mechanics",
            description="Solve P_dyn = rho*v_flow^2/2 for v_flow",
            lhs=p_dyn,
            rhs=rho * v_flow**2 / 2,
            target=v_flow,
            expected_rhs=sp.sqrt(2 * p_dyn / rho),
            min_steps=4,
        ),
        SymPyProblem(
            problem_id="test_unseen_deriv_quartic",
            domain="calculus",
            description="Differentiate 7*z^4 with respect to z",
            lhs=slope,
            rhs=sp.Derivative(7 * z**4, z),
            target=slope,
            expected_rhs=28 * z**3,
            min_steps=1,
        ),
        SymPyProblem(
            problem_id="test_unseen_deriv_mixed",
            domain="calculus",
            description="Differentiate 5*z^3 - 6*z^2 with respect to z",
            lhs=slope,
            rhs=sp.Derivative(5 * z**3 - 6 * z**2, z),
            target=slope,
            expected_rhs=15 * z**2 - 12 * z,
            min_steps=1,
        ),
    ]

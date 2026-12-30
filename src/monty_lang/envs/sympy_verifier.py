"""Exact SymPy physics & mathematics grounding verifier for closed-loop Monty touch.

Provides zero-hallucination "physical resistance" when Monty probes mechanical
and mathematical laws:
  - Evaluates exact symbolic perturbations via ``sympy`` (ratios, derivatives,
    conservation constraints).
  - Supplies realistic initial misconceptions (so Monty starts wrong, pokes the
    LLM + SymPy environment, feels resistance, and corrects its LTM online).
  - Supplies held-out unseen counterfactuals for Pre-Touch vs. Post-Touch blind
    evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass

import sympy as sp

from monty_lang.learning.cognitive_roles import (  # noqa: F401
    PERTURBATION_DOWN_ROLE,
    PERTURBATION_UP_ROLE,
)


@dataclass(frozen=True)
class SymPyCheckResult:
    law_id: str
    passed: bool
    exact_expression: str
    exact_ratio: str
    truth_statement: str
    misconception_rebuttal: str


@dataclass(frozen=True)
class MechanicalMathLaw:
    law_id: str
    domain: str
    equation_str: str
    # Initial partial/flawed beliefs seeded into Monty BEFORE interactive touch
    initial_define: str
    initial_misconception: str
    # Probe parameters used when Monty pokes the law
    probe_question: str
    probe_direction_claimed: str  # what Monty naively claims before correction
    # Ground-truth invariant and boundary
    true_perturbation: str
    true_boundary: str
    # Held-out unseen counterfactual evaluation pairs (never shown during self-play!)
    held_out_true: str
    held_out_false: str
    # Optional unseen inverse-direction (scale_down) held-out pairs (tested after REM dreaming!)
    held_out_down_true: str | None = None
    held_out_down_false: str | None = None


# PERTURBATION_UP_ROLE / PERTURBATION_DOWN_ROLE are defined in learning.cognitive_roles
# and re-exported here so runtime brain/chat modules do not import sympy.


MECHANICAL_MATH_LAWS: dict[str, MechanicalMathLaw] = {
    "lever_torque_balance": MechanicalMathLaw(
        law_id="lever_torque_balance",
        domain="mechanics",
        equation_str="F1 * d1 = F2 * d2  =>  F2 = F1 * d1 / d2",
        initial_define="A rigid beam pivoting on a fulcrum balances load force against effort force.",
        initial_misconception="Doubling the effort lever arm distance doubles the effort force required to lift the load.",
        probe_question="If I double the effort arm length d2 while keeping load F1*d1 constant, does required effort F2 increase or decrease?",
        probe_direction_claimed="increase",
        true_perturbation="Doubling effort lever arm distance halves the required effort force because torque F*d stays constant.",
        true_boundary="Effort force never rises when extending the lever arm; longer distance strictly reduces required force.",
        held_out_true="Tripling the lever handle length cuts the lifting push needed to one-third for the same load.",
        held_out_false="Extending a wrench handle three times longer requires three times more hand force to turn a bolt.",
        held_out_down_true="Shortening a wrench grip to one-third length forces your hand to push three times harder to turn the bolt.",
        held_out_down_false="Shortening a wrench grip to one-third length lets your hand push with one-third as much force to turn the bolt.",
    ),
    "gear_ratio_kinematics": MechanicalMathLaw(
        law_id="gear_ratio_kinematics",
        domain="mechanics",
        equation_str="omega2 = omega1 * (N1 / N2),  tau2 = tau1 * (N2 / N1)",
        initial_define="Meshed toothed gears transfer rotational motion and torque between parallel shafts.",
        initial_misconception="Driving a larger output gear with more teeth increases both output rotational speed and output torque.",
        probe_question="When a small input pinion drives a larger output gear (2x teeth), does output rotational speed omega2 increase or decrease?",
        probe_direction_claimed="increase",
        true_perturbation="Driving a larger gear with double the teeth halves output angular speed while doubling output torque.",
        true_boundary="A gear pair cannot simultaneously raise both speed and torque because mechanical power tau*omega is conserved.",
        held_out_true="Meshing a tiny motor gear into a three-times-bigger wheel slows rotation to one-third while tripling torque.",
        held_out_false="Connecting a small drive gear to a huge driven gear makes the big wheel spin three times faster with triple torque.",
        held_out_down_true="Driving a tiny pinion with one-third as many teeth spins it three times faster while cutting torque to one-third.",
        held_out_down_false="Driving a tiny pinion with one-third as many teeth slows its spin to one-third while tripling output torque.",
    ),
    "hooke_spring_energy": MechanicalMathLaw(
        law_id="hooke_spring_energy",
        domain="mechanics",
        equation_str="F = k * x,  U = (1/2) * k * x^2",
        initial_define="An elastic coil spring resists stretching proportionally to displacement and stores potential energy.",
        initial_misconception="Doubling a spring's stretch displacement doubles its stored elastic potential energy linearly.",
        probe_question="If I double the stretch displacement x of an ideal spring, does stored elastic energy U scale by 2x or 4x?",
        probe_direction_claimed="2x",
        true_perturbation="Doubling spring stretch quadruples stored elastic potential energy because U grows quadratically with x squared.",
        true_boundary="Stored spring energy is quadratic (x^2), not linear; doubling extension never yields only 2x energy.",
        held_out_true="Compressing an elastic coil spring three times farther stores nine times as much elastic energy.",
        held_out_false="Pulling a spring three times farther stores exactly three times more elastic potential energy.",
        held_out_down_true="Releasing a stretched coil spring to one-third displacement leaves only one-ninth of its stored elastic energy.",
        held_out_down_false="Releasing a stretched coil spring to one-third displacement keeps exactly one-third of its stored elastic energy.",
    ),
    "ohm_power_law": MechanicalMathLaw(
        law_id="ohm_power_law",
        domain="physics",
        equation_str="I = V / R,  P = V^2 / R",
        initial_define="Electric current through a resistor depends on applied voltage and electrical resistance.",
        initial_misconception="At a fixed supply voltage, doubling circuit resistance doubles the electrical power dissipated as heat.",
        probe_question="Holding voltage V constant, if I double resistance R, does dissipated power P increase or decrease?",
        probe_direction_claimed="increase",
        true_perturbation="At constant voltage, doubling resistance halves both current and dissipated power because P equals V squared divided by R.",
        true_boundary="Raising resistance under constant voltage reduces current and heat power rather than increasing power.",
        held_out_true="With a steady 12-volt battery, tripling resistor ohms cuts both current flow and heating wattage to one-third.",
        held_out_false="Keeping battery voltage fixed while tripling resistance causes three times more electrical power heat.",
        held_out_down_true="With a steady 12-volt battery, dropping resistance to one-third triples current flow and triples heating wattage.",
        held_out_down_false="With a steady 12-volt battery, dropping resistance to one-third cuts current flow and heating wattage to one-third.",
    ),
    "power_rule_derivative": MechanicalMathLaw(
        law_id="power_rule_derivative",
        domain="math",
        equation_str="d/dx (a * x^n) = a * n * x^(n - 1)",
        initial_define="Differentiating a polynomial power term finds its instantaneous slope with respect to x.",
        initial_misconception="Taking the derivative of x^n keeps the exponent n unchanged and divides the coefficient by n.",
        probe_question="When differentiating a*x^n with respect to x, does the exponent stay n or drop to n-1 while multiplying by n?",
        probe_direction_claimed="stay",
        true_perturbation="Differentiating a*x^n multiplies the coefficient by n and lowers the exponent by one to n minus one.",
        true_boundary="Differentiation never raises or preserves positive exponents and never divides by n (that is integration).",
        held_out_true="The derivative of 5*x^4 brings down 4 to multiply 5 giving 20*x^3, reducing the power by one.",
        held_out_false="Differentiating 5*x^4 leaves the fourth power unchanged and divides 5 by 4 to get 1.25*x^4.",
    ),
    "bernoulli_venturi": MechanicalMathLaw(
        law_id="bernoulli_venturi",
        domain="mechanics",
        equation_str="P1 + (1/2)*rho*v1^2 = P2 + (1/2)*rho*v2^2",
        initial_define="Steady incompressible fluid flowing through a pipe trades kinetic speed against static pressure.",
        initial_misconception="Squeezing flowing fluid into a narrower pipe throat slows it down and raises its static wall pressure.",
        probe_question="When incompressible fluid enters a narrower Venturi throat (v2 > v1), does static pressure P2 increase or decrease?",
        probe_direction_claimed="increase",
        true_perturbation="Fluid accelerates inside a narrow pipe constriction, causing static wall pressure to drop sharply as kinetic energy rises.",
        true_boundary="Faster flow in a constriction lowers static pressure; pressure never rises where velocity increases.",
        held_out_true="Air rushing faster through a pinched carburetor throat drops in static pressure and creates suction.",
        held_out_false="Forcing water faster through a narrow pipe waist raises internal wall pressure higher than upstream.",
        held_out_down_true="Water decelerating inside a broad conical diffuser recovers higher static wall pressure as velocity falls.",
        held_out_down_false="Water decelerating inside a broad conical diffuser loses even more static wall pressure as velocity falls.",
    ),
}


def verify_law_with_sympy(
    law_id: str,
    claimed_direction: str,
) -> SymPyCheckResult:
    """Run exact symbolic SymPy algebra to verify or refute Monty's claim."""
    if law_id not in MECHANICAL_MATH_LAWS:
        raise KeyError(f"Unknown law_id '{law_id}'")
    law = MECHANICAL_MATH_LAWS[law_id]

    if law_id == "lever_torque_balance":
        f1, d1, d2 = sp.symbols("F1 d1 d2", positive=True)
        f2_orig = f1 * d1 / d2
        f2_new = f1 * d1 / (2 * d2)
        ratio = sp.simplify(f2_new / f2_orig)  # 1/2
        passed = claimed_direction.lower() in {"decrease", "halves", "1/2"}
        return SymPyCheckResult(
            law_id=law_id,
            passed=passed,
            exact_expression=f"F2_new / F2_orig = {ratio}",
            exact_ratio=str(ratio),
            truth_statement=law.true_perturbation,
            misconception_rebuttal=f"SymPy refutation: doubling d2 scales F2 by exact factor {ratio} (decreases, not increases).",
        )

    if law_id == "gear_ratio_kinematics":
        w1, n1, n2 = sp.symbols("omega1 N1 N2", positive=True)
        w2_ratio = sp.simplify((w1 * n1 / (2 * n2)) / (w1 * n1 / n2))  # 1/2
        tau_ratio = sp.simplify(((2 * n2) / n1) / (n2 / n1))  # 2
        passed = claimed_direction.lower() in {"decrease", "halves", "1/2"}
        return SymPyCheckResult(
            law_id=law_id,
            passed=passed,
            exact_expression=f"omega2_ratio={w2_ratio}, tau2_ratio={tau_ratio}",
            exact_ratio=str(w2_ratio),
            truth_statement=law.true_perturbation,
            misconception_rebuttal=f"SymPy refutation: 2x teeth scales omega2 by {w2_ratio} while torque scales by {tau_ratio}.",
        )

    if law_id == "hooke_spring_energy":
        k, x = sp.symbols("k x", positive=True)
        u_orig = sp.Rational(1, 2) * k * x**2
        u_new = sp.Rational(1, 2) * k * (2 * x) ** 2
        ratio = sp.simplify(u_new / u_orig)  # 4
        passed = claimed_direction.lower() in {"4x", "quadruples", "4"}
        return SymPyCheckResult(
            law_id=law_id,
            passed=passed,
            exact_expression=f"U(2x) / U(x) = {ratio}",
            exact_ratio=str(ratio),
            truth_statement=law.true_perturbation,
            misconception_rebuttal=f"SymPy refutation: U(2x)/U(x) = {ratio} (quadratic scaling, not 2x linear).",
        )

    if law_id == "ohm_power_law":
        v, r = sp.symbols("V R", positive=True)
        p_orig = v**2 / r
        p_new = v**2 / (2 * r)
        ratio = sp.simplify(p_new / p_orig)  # 1/2
        passed = claimed_direction.lower() in {"decrease", "halves", "1/2"}
        return SymPyCheckResult(
            law_id=law_id,
            passed=passed,
            exact_expression=f"P(2R) / P(R) = {ratio}",
            exact_ratio=str(ratio),
            truth_statement=law.true_perturbation,
            misconception_rebuttal=f"SymPy refutation: at fixed V, P(2R)/P(R) = {ratio} (power halves).",
        )

    if law_id == "power_rule_derivative":
        a, x, n = sp.symbols("a x n", positive=True)
        deriv = sp.diff(a * x**n, x)
        passed = claimed_direction.lower() in {"drop", "n-1", "decrease"}
        return SymPyCheckResult(
            law_id=law_id,
            passed=passed,
            exact_expression=f"d/dx(a*x^n) = {deriv}",
            exact_ratio="n-1",
            truth_statement=law.true_perturbation,
            misconception_rebuttal=f"SymPy refutation: exact derivative is {deriv} (exponent drops to n-1 and multiplies by n).",
        )

    # bernoulli_venturi
    rho, v1 = sp.symbols("rho v1", positive=True)
    v2 = 2 * v1
    delta_p = sp.simplify(sp.Rational(1, 2) * rho * (v1**2 - v2**2))  # -3/2 * rho * v1^2 < 0
    passed = claimed_direction.lower() in {"decrease", "drops", "negative"}
    return SymPyCheckResult(
        law_id=law_id,
        passed=passed,
        exact_expression=f"P2 - P1 = {delta_p} (< 0)",
        exact_ratio="negative",
        truth_statement=law.true_perturbation,
        misconception_rebuttal=f"SymPy refutation: doubling velocity gives P2 - P1 = {delta_p}, so static pressure drops.",
    )

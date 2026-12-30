"""External Virtual-Touch Physics Environment (Strictly Outside Monty's Brain!).

Provides opaque, ground-truth physical systems that Monty can poke via active interventions
(``observe(inputs)`` and ``step_oscillator(...)``). Monty NEVER sees these Python formulas —
it only receives raw numeric sensor readings and must discover the underlying scaling,
conservation, or dynamical manifolds from scratch using continuous/log-scale phase frames.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class MysteryPhysicalSystem:
    """One opaque external environment channel: poke ``input_vars``, observe ``output_var``."""

    name: str
    domain: str
    output_var: str
    input_vars: tuple[str, ...]
    baseline_inputs: dict[str, float]
    evaluator: Callable[[dict[str, float]], float]
    # Strictly held-out multi-variable test points & inverse probes
    heldout_inputs: tuple[dict[str, float], ...]
    expected_kind: str  # "log_power_law" | "linear_conservation"

    def observe(self, inputs: dict[str, float]) -> dict[str, float]:
        """Execute one active virtual-touch probe and return full sensor reading."""
        out_val = float(self.evaluator(inputs))
        return {self.output_var: out_val, **{k: float(inputs[k]) for k in self.input_vars}}

    def anonymized(self) -> MysteryPhysicalSystem:
        """Return an identical system with opaque channel IDs ``ch_0, ch_1, ...`` (proves 0 name cheating)."""
        mapping = {self.output_var: "ch_0"}
        for idx, v in enumerate(self.input_vars, start=1):
            mapping[v] = f"ch_{idx}"
        inv_map = {v: k for k, v in mapping.items()}

        def _anon_eval(anon_inp: dict[str, float]) -> float:
            real_inp = {inv_map[k]: float(val) for k, val in anon_inp.items()}
            return self.evaluator(real_inp)

        return MysteryPhysicalSystem(
            name=f"{self.name}_blind",
            domain="unknown_blind",
            output_var="ch_0",
            input_vars=tuple(mapping[v] for v in self.input_vars),
            baseline_inputs={mapping[k]: v for k, v in self.baseline_inputs.items()},
            evaluator=_anon_eval,
            heldout_inputs=tuple(
                {mapping[k]: v for k, v in pt.items()} for pt in self.heldout_inputs
            ),
            expected_kind=self.expected_kind,
        )


def build_virtual_physics_suite() -> list[MysteryPhysicalSystem]:
    """Build 7 diverse external physical systems (mechanics, gravity, electricity, thermo, conservation)."""
    return [
        MysteryPhysicalSystem(
            name="newton_second_law",
            domain="mechanics",
            output_var="force",
            input_vars=("mass", "acceleration"),
            baseline_inputs={"mass": 2.0, "acceleration": 3.0},
            evaluator=lambda d: d["mass"] * d["acceleration"],
            heldout_inputs=(
                {"mass": 7.5, "acceleration": 4.2},
                {"mass": 0.4, "acceleration": 15.0},
                {"mass": 12.0, "acceleration": 0.75},
            ),
            expected_kind="log_power_law",
        ),
        MysteryPhysicalSystem(
            name="kinetic_energy",
            domain="mechanics",
            output_var="kinetic_energy",
            input_vars=("mass", "velocity"),
            baseline_inputs={"mass": 2.0, "velocity": 3.0},
            evaluator=lambda d: 0.5 * d["mass"] * (d["velocity"] ** 2),
            heldout_inputs=(
                {"mass": 5.0, "velocity": 6.0},
                {"mass": 1.5, "velocity": 12.0},
                {"mass": 10.0, "velocity": 2.5},
            ),
            expected_kind="log_power_law",
        ),
        MysteryPhysicalSystem(
            name="spring_energy",
            domain="elasticity",
            output_var="spring_energy",
            input_vars=("stiffness", "extension"),
            baseline_inputs={"stiffness": 4.0, "extension": 1.5},
            evaluator=lambda d: 0.5 * d["stiffness"] * (d["extension"] ** 2),
            heldout_inputs=(
                {"stiffness": 9.0, "extension": 3.0},
                {"stiffness": 2.5, "extension": 0.8},
                {"stiffness": 16.0, "extension": 2.25},
            ),
            expected_kind="log_power_law",
        ),
        MysteryPhysicalSystem(
            name="ohms_law",
            domain="electromagnetism",
            output_var="voltage",
            input_vars=("current", "resistance"),
            baseline_inputs={"current": 2.0, "resistance": 5.0},
            evaluator=lambda d: d["current"] * d["resistance"],
            heldout_inputs=(
                {"current": 0.5, "resistance": 22.0},
                {"current": 4.5, "resistance": 8.0},
                {"current": 1.25, "resistance": 16.0},
            ),
            expected_kind="log_power_law",
        ),
        MysteryPhysicalSystem(
            name="universal_gravitation",
            domain="astrophysics",
            output_var="gravity",
            input_vars=("mass_a", "mass_b", "distance"),
            baseline_inputs={"mass_a": 4.0, "mass_b": 6.0, "distance": 2.0},
            evaluator=lambda d: 6.674 * d["mass_a"] * d["mass_b"] / (d["distance"] ** 2),
            heldout_inputs=(
                {"mass_a": 10.0, "mass_b": 3.0, "distance": 5.0},
                {"mass_a": 2.0, "mass_b": 8.0, "distance": 0.5},
                {"mass_a": 6.0, "mass_b": 9.0, "distance": 3.0},
            ),
            expected_kind="log_power_law",
        ),
        MysteryPhysicalSystem(
            name="ideal_gas_law",
            domain="thermodynamics",
            output_var="pressure",
            input_vars=("moles", "temperature", "volume"),
            baseline_inputs={"moles": 2.0, "temperature": 300.0, "volume": 10.0},
            evaluator=lambda d: 8.314 * d["moles"] * d["temperature"] / d["volume"],
            heldout_inputs=(
                {"moles": 5.0, "temperature": 450.0, "volume": 15.0},
                {"moles": 1.0, "temperature": 200.0, "volume": 4.0},
                {"moles": 3.5, "temperature": 350.0, "volume": 20.0},
            ),
            expected_kind="log_power_law",
        ),
        MysteryPhysicalSystem(
            name="energy_conservation",
            domain="mechanics",
            output_var="total_energy",
            input_vars=("kinetic_energy", "potential_energy"),
            baseline_inputs={"kinetic_energy": 10.0, "potential_energy": 15.0},
            evaluator=lambda d: d["kinetic_energy"] + d["potential_energy"],
            heldout_inputs=(
                {"kinetic_energy": 42.5, "potential_energy": 7.5},
                {"kinetic_energy": 0.0, "potential_energy": 60.0},
                {"kinetic_energy": 18.2, "potential_energy": 31.8},
            ),
            expected_kind="linear_conservation",
        ),
        MysteryPhysicalSystem(
            name="potential_energy",
            domain="mechanics",
            output_var="potential_energy",
            input_vars=("mass", "height"),
            baseline_inputs={"mass": 2.0, "height": 5.0},
            evaluator=lambda d: 9.81 * d["mass"] * d["height"],
            heldout_inputs=(
                {"mass": 4.0, "height": 10.0},
                {"mass": 0.5, "height": 12.0},
                {"mass": 7.5, "height": 3.2},
            ),
            expected_kind="log_power_law",
        ),
        MysteryPhysicalSystem(
            name="electrical_power",
            domain="electromagnetism",
            output_var="power",
            input_vars=("voltage", "current"),
            baseline_inputs={"voltage": 12.0, "current": 2.0},
            evaluator=lambda d: d["voltage"] * d["current"],
            heldout_inputs=(
                {"voltage": 24.0, "current": 3.5},
                {"voltage": 5.0, "current": 0.4},
                {"voltage": 120.0, "current": 1.25},
            ),
            expected_kind="log_power_law",
        ),
    ]


class ExternalHarmonicOscillator:
    """Opaque external continuous dynamical system (spring-mass ``ẍ = -(k/m)x - (c/m)ẋ``)."""

    def __init__(self, *, stiffness: float = 4.0, mass: float = 1.0, damping: float = 0.0) -> None:
        self._k = float(stiffness)
        self._m = float(mass)
        self._c = float(damping)

    def probe_acceleration(self, x: float, v: float) -> float:
        """Sense instantaneous acceleration at state ``(x, v)`` (virtual force sensor)."""
        return -(self._k / self._m) * x - (self._c / self._m) * v

    def true_trajectory(
        self,
        *,
        x0: float,
        v0: float,
        dt: float,
        steps: int,
    ) -> list[tuple[float, float]]:
        """Exact analytical trajectory for undamped harmonic oscillator (for blind ground-truth scoring)."""
        if abs(self._c) < 1e-12:
            omega = math.sqrt(self._k / self._m)
            out: list[tuple[float, float]] = []
            for s in range(steps + 1):
                t = s * dt
                x = x0 * math.cos(omega * t) + (v0 / omega) * math.sin(omega * t)
                v = -x0 * omega * math.sin(omega * t) + v0 * math.cos(omega * t)
                out.append((x, v))
            return out
        # High-resolution RK4 fallback for damped oscillator
        sub = 20
        h = dt / sub
        x, v = float(x0), float(v0)
        out = [(x, v)]
        for _ in range(steps):
            for _ in range(sub):
                a1 = self.probe_acceleration(x, v)
                a2 = self.probe_acceleration(x + 0.5 * h * v, v + 0.5 * h * a1)
                a3 = self.probe_acceleration(x + 0.5 * h * (v + 0.5 * h * a1), v + 0.5 * h * a2)
                a4 = self.probe_acceleration(x + h * (v + 0.5 * h * a2), v + h * a3)
                x_new = x + (h / 6.0) * (v + 2 * (v + 0.5 * h * a1) + 2 * (v + 0.5 * h * a2) + (v + h * a3))
                v_new = v + (h / 6.0) * (a1 + 2 * a2 + 2 * a3 + a4)
                x, v = x_new, v_new
            out.append((x, v))
        return out

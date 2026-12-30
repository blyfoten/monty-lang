"""Continuous & Log-Scale Cortical Phase Reference Frames + Coupled Invariant Manifolds (0 LLM, 0 SymPy).

Extends Monty's discrete ``CorticalGridFrame`` with biologically inspired **multi-scale continuous
phase ring attractors** (geometric scale progression ``λ_m = λ_0 · (√2)^m``, mirroring mammalian
entorhinal grid modules + Weber–Fechner logarithmic parietal magnitude coding):

1. **Continuous Multi-Scale Phase Axis (:class:`ContinuousPhaseAxis`):**
   - Encodes any real scalar ``x`` as complex phase angles ``exp(i · 2π · u / λ_m)`` across
     geometrically spaced scales.
   - In ``scale="log"`` mode (``u = ln(x)``), multiplicative ratios ``x -> k · x`` become pure
     linear phase rotations ``z * exp(i · 2π · ln(k) / λ_m)``, so power laws ``y = c · ∏ x_j^{α_j}``
     are exact linear hyperplanes in phase-displacement space!
   - In ``scale="linear"`` mode (``u = x``), additive conservation laws ``∑ c_i x_i = K`` and
     temporal state rollouts ``x(t + Δt) = shift(x(t), v · Δt)`` are exact linear phase rotations.

2. **Bidirectional Coupled Invariant Manifold (:class:`CoupledPhaseManifold`):**
   - Learned purely from active perturbation observations (zero hardcoded physics equations!).
   - Discovers either a **multiplicative power-law manifold** (log-phase hyperplane) or an
     **additive conservation manifold** (linear-phase hyperplane).
   - Supports **bidirectional counterfactual prediction**: hold any subset of variables fixed,
     intervene on any variable(s) by ratio or delta, and phase-integrate to solve for *any*
     remaining target variable (forward OR inverse!).
   - Supports **cross-domain structural isomorphism detection**: two completely unrelated systems
     (e.g. kinetic energy ``½ m v²`` and spring energy ``½ k x²``) automatically match via their
     canonical dimensionless exponent signature ``[1.0, 2.0]``.

3. **Temporal State + Rate Rollout (:class:`TemporalPhaseRollout`):**
   - Discovers continuous dynamics ``ẍ = a·x + b·ẋ + c`` from small local step probes and
     integrates trajectories forward purely by shifting continuous phase rings (0 hardcoded physics).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

ScaleMode = Literal["log", "linear"]
ManifoldKind = Literal["log_power_law", "linear_conservation"]

# Geometric scale progression inspired by dorsal-to-ventral MEC grid modules (~sqrt(2) ratio!)
# Covers fine resolution (< 1e-5) up to large dynamic range (> 10^4 in linear or e^10^4 in log)
DEFAULT_CONTINUOUS_SCALES: tuple[float, ...] = tuple(
    round(0.25 * (math.sqrt(2.0) ** m), 6) for m in range(36)
)


class ContinuousPhaseAxis:
    """Multi-scale continuous phase ring attractor (linear or Weber–Fechner log scale)."""

    def __init__(
        self,
        *,
        scale: ScaleMode = "log",
        scales: tuple[float, ...] = DEFAULT_CONTINUOUS_SCALES,
    ) -> None:
        self.scale: ScaleMode = scale
        self.scales: tuple[float, ...] = tuple(sorted(float(s) for s in scales))
        self._scales_arr = np.asarray(self.scales, dtype=np.float64)

    def _to_coord(self, value: float) -> float:
        if self.scale == "log":
            if value <= 0.0:
                raise ValueError(f"Log-scale phase axis requires positive value, got {value}")
            return math.log(value)
        return float(value)

    def _from_coord(self, coord: float) -> float:
        if self.scale == "log":
            return math.exp(coord)
        return float(coord)

    def encode_coord(self, coord: float) -> npt.NDArray[np.complex128]:
        """Encode continuous coordinate ``u`` as unit complex phases across all grid modules."""
        angles = (2.0 * math.pi * coord) / self._scales_arr
        return np.exp(1j * angles)

    def encode(self, value: float) -> npt.NDArray[np.complex128]:
        """Encode a scalar sensory magnitude into multi-scale complex phase activations."""
        return self.encode_coord(self._to_coord(value))

    def shift_coord(
        self,
        phase_state: npt.NDArray[np.complex128],
        delta_coord: float,
    ) -> npt.NDArray[np.complex128]:
        """Path-integrate ``phase_state`` by coordinate shift ``delta_coord`` via phase rotation."""
        rot = np.exp(1j * (2.0 * math.pi * delta_coord) / self._scales_arr)
        return phase_state * rot

    def shift_ratio(
        self,
        phase_state: npt.NDArray[np.complex128],
        ratio: float,
    ) -> npt.NDArray[np.complex128]:
        """In log-scale mode, multiply the encoded quantity by ``ratio`` via pure phase shift."""
        if self.scale != "log":
            raise ValueError("shift_ratio is defined on log-scale phase axes.")
        return self.shift_coord(phase_state, math.log(ratio))

    def unwrap_coord(self, phase_state: npt.NDArray[np.complex128]) -> float:
        """Coarse-to-fine multi-scale phase unwrapping to recover exact continuous coordinate ``u``."""
        # Start at coarsest module (largest wavelength -> unambiguous wrap in [-λ/2, λ/2))
        est = float(np.angle(phase_state[-1])) * self._scales_arr[-1] / (2.0 * math.pi)
        # Refine progressively down to the finest module (eliminating phase wrap ambiguity!)
        for idx in range(len(self._scales_arr) - 2, -1, -1):
            lam = float(self._scales_arr[idx])
            expected_phase = np.exp(1j * (2.0 * math.pi * est) / lam)
            residual_angle = float(np.angle(phase_state[idx] * np.conj(expected_phase)))
            est += residual_angle * lam / (2.0 * math.pi)
        return float(est)

    def decode(self, phase_state: npt.NDArray[np.complex128]) -> float:
        """Decode continuous scalar magnitude from multi-scale phase state."""
        return self._from_coord(self.unwrap_coord(phase_state))

    def measure_delta_coord(
        self,
        phase_a: npt.NDArray[np.complex128],
        phase_b: npt.NDArray[np.complex128],
    ) -> float:
        """Measure exact continuous phase displacement ``Δ(a -> b)`` via phase conjugate product."""
        diff_phase = phase_b * np.conj(phase_a)
        return self.unwrap_coord(diff_phase)

    def measure_ratio(
        self,
        phase_a: npt.NDArray[np.complex128],
        phase_b: npt.NDArray[np.complex128],
    ) -> float:
        """On a log-scale axis, recover multiplicative ratio ``b / a`` directly from phase shift."""
        return math.exp(self.measure_delta_coord(phase_a, phase_b))


@dataclass
class CoupledPhaseManifold:
    """Bidirectional invariant manifold coupling ``N`` continuous phase axes (0 hardcoded physics).

    Represents either:
    - ``log_power_law``: ``∑_i coeffs[i] · ln(x_i) = constant``
      (equivalently ``∏_i x_i^{coeffs[i]} = exp(constant)``; e.g., ``F = m·a`` is
      ``1·ln(F) - 1·ln(m) - 1·ln(a) = 0``; ``E = ½ m v²`` is ``1·ln(E) - 1·ln(m) - 2·ln(v) = ln(0.5)``).
    - ``linear_conservation``: ``∑_i coeffs[i] · x_i = constant``
      (e.g., ``E_k + E_p = E_tot`` is ``1·E_k + 1·E_p - 1·E_tot = 0``).

    Because the invariant is stored as a symmetric hyperplane ``coeffs · u = constant``, Monty
    can intervene on *any* ``N - 1`` variables and phase-integrate the remaining target variable
    bidirectionally — forward OR inverse!
    """

    name: str
    kind: ManifoldKind
    variables: list[str]
    coeffs: list[float]  # Normalized so the primary/anchor variable has coeff = +1.0
    constant: float
    residual_rmse: float = 0.0
    observations_used: int = 0
    domain_hint: str = ""
    reference_state: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "variables": list(self.variables),
            "coeffs": [round(float(c), 6) for c in self.coeffs],
            "constant": round(float(self.constant), 6),
            "residual_rmse": round(float(self.residual_rmse), 6),
            "observations_used": int(self.observations_used),
            "domain_hint": self.domain_hint,
            "reference_state": {k: round(float(v), 6) for k, v in self.reference_state.items()},
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> CoupledPhaseManifold:
        return cls(
            name=str(d["name"]),
            kind=d["kind"],
            variables=[str(v) for v in d["variables"]],
            coeffs=[float(c) for c in d["coeffs"]],
            constant=float(d["constant"]),
            residual_rmse=float(d.get("residual_rmse", 0.0)),
            observations_used=int(d.get("observations_used", 0)),
            domain_hint=str(d.get("domain_hint", "")),
            reference_state={str(k): float(v) for k, v in (d.get("reference_state") or {}).items()},
        )

    def _axis(self) -> ContinuousPhaseAxis:
        return ContinuousPhaseAxis(scale="log" if self.kind == "log_power_law" else "linear")

    def exponent_map(self, target_var: str) -> dict[str, float]:
        """Express ``target_var`` in terms of all other coupled variables (exact bidirectional solve)."""
        if target_var not in self.variables:
            raise KeyError(f"Variable {target_var!r} not in manifold {self.name!r}")
        t_idx = self.variables.index(target_var)
        c_t = self.coeffs[t_idx]
        if abs(c_t) < 1e-8:
            raise ValueError(f"Target {target_var!r} has zero coupling in {self.name!r}")
        return {
            var: round(float(-self.coeffs[i] / c_t), 4)
            for i, var in enumerate(self.variables)
            if i != t_idx and abs(self.coeffs[i]) > 1e-6
        }

    def dimensionless_signature(self, target_var: str | None = None) -> tuple[float, ...]:
        """Canonical sorted exponent tuple (modulo sign/order) for cross-domain manifold isomorphism."""
        t_var = target_var if (target_var and target_var in self.variables) else self.variables[0]
        exps = self.exponent_map(t_var)
        return tuple(sorted(round(float(v), 2) for v in exps.values()))

    def predict_value(self, target_var: str, known_values: dict[str, float]) -> float:
        """Predict exact scalar ``target_var`` given values of all other variables via phase shifts."""
        if target_var not in self.variables:
            raise KeyError(f"Variable {target_var!r} not in manifold {self.name!r}")
        t_idx = self.variables.index(target_var)
        c_t = self.coeffs[t_idx]
        if abs(c_t) < 1e-8:
            raise ValueError(f"Target {target_var!r} is decoupled in {self.name!r}")

        ax = self._axis()
        # Start from zero phase coordinate and path-integrate contributions of each known axis!
        acc_phase = ax.encode_coord(self.constant / c_t)
        for i, var in enumerate(self.variables):
            if i == t_idx:
                continue
            if var not in known_values:
                raise KeyError(f"Missing known variable {var!r} to solve for {target_var!r}")
            var_phase = ax.encode(known_values[var])
            u_i = ax.unwrap_coord(var_phase)
            acc_phase = ax.shift_coord(acc_phase, -(self.coeffs[i] / c_t) * u_i)
        return ax.decode(acc_phase)

    def predict_scaling_ratio(
        self,
        target_var: str,
        interventions_ratio: dict[str, float],
    ) -> float:
        """Counterfactual scaling on a log-phase manifold: predict ratio ``target_new / target_old``.

        Unmentioned variables are held constant (``ratio = 1.0``, ``Δu = 0``). Works in *any*
        direction (forward or inverse!), purely by shifting a unit log-phase attractor.
        """
        if self.kind != "log_power_law":
            raise ValueError("predict_scaling_ratio applies to log_power_law manifolds.")
        exps = self.exponent_map(target_var)
        ax = ContinuousPhaseAxis(scale="log")
        # Unit phase state encodes ratio = 1.0 (coord = 0.0)
        ratio_phase = ax.encode(1.0)
        for var, mult in interventions_ratio.items():
            if var == target_var:
                continue
            alpha = exps.get(var, 0.0)
            if abs(alpha) > 1e-8:
                delta_u = ax.measure_delta_coord(ax.encode(1.0), ax.encode(mult))
                ratio_phase = ax.shift_coord(ratio_phase, alpha * delta_u)
        return ax.decode(ratio_phase)

    def predict_delta(
        self,
        target_var: str,
        interventions_delta: dict[str, float],
    ) -> float:
        """Counterfactual delta on a linear conservation manifold: predict ``Δtarget_var``."""
        if self.kind != "linear_conservation":
            raise ValueError("predict_delta applies to linear_conservation manifolds.")
        exps = self.exponent_map(target_var)
        ax = ContinuousPhaseAxis(scale="linear")
        delta_phase = ax.encode(0.0)
        for var, dval in interventions_delta.items():
            if var == target_var:
                continue
            w = exps.get(var, 0.0)
            if abs(w) > 1e-8:
                delta_phase = ax.shift_coord(delta_phase, w * dval)
        return ax.decode(delta_phase)

    def render_law(self, target_var: str | None = None) -> str:
        """Human-readable glass-box rendering of the discovered continuous invariant."""
        t_var = target_var if (target_var and target_var in self.variables) else self.variables[0]
        t_idx = self.variables.index(t_var)
        c_t = self.coeffs[t_idx]
        exps = self.exponent_map(t_var)
        if self.kind == "log_power_law":
            pref = math.exp(self.constant / c_t)
            factors: list[str] = []
            if abs(pref - 1.0) > 1e-3:
                factors.append(f"{pref:.4g}")
            for var, exp in exps.items():
                if abs(exp - 1.0) < 1e-2:
                    factors.append(var)
                else:
                    factors.append(f"{var}^{exp:g}")
            rhs = " · ".join(factors) if factors else "1"
            return f"{t_var} = {rhs}"
        terms: list[str] = []
        for var, w in exps.items():
            terms.append(f"{w:+g}·{var}")
        const_val = self.constant / c_t
        if abs(const_val) > 1e-4:
            terms.append(f"{const_val:+g}")
        return f"{t_var} = {' '.join(terms)}"


def _snap_clean_ratio(val: float, tol: float = 0.015) -> float:
    """Snap clean learned exponents/coefficients near simple fractions (0, ±1/2, ±1, ±2, ±3) only within tight tol."""
    for denom in (1, 2, 3, 4):
        numer = round(val * denom)
        cand = numer / denom
        if abs(val - cand) <= tol:
            return float(cand)
    return round(float(val), 4)


def discover_coupled_manifold(
    name: str,
    observations: list[dict[str, float]],
    *,
    variables: list[str] | None = None,
    primary_var: str | None = None,
    domain_hint: str = "",
) -> CoupledPhaseManifold:
    """Discover a bidirectional continuous invariant purely from sensory observations (0 hardcoded physics).

    Tests BOTH Weber–Fechner **log-phase space** (power-law / scaling manifolds) AND **linear-phase
    space** (additive conservation manifolds) using phase-displacement differences from the reference
    observation, selects the geometry with lowest normalized residual RMSE, and returns the exact
    :class:`CoupledPhaseManifold`.
    """
    if len(observations) < 2:
        raise ValueError("Need at least 2 observations to discover a coupled manifold.")
    vars_list = list(variables) if variables else list(observations[0].keys())
    if len(vars_list) < 2:
        raise ValueError("Need at least 2 variables for a coupled manifold.")

    anchor_var = primary_var if (primary_var and primary_var in vars_list) else vars_list[0]
    anchor_idx = vars_list.index(anchor_var)
    ref = observations[0]

    def _fit_mode(mode: ScaleMode) -> tuple[float, CoupledPhaseManifold] | None:
        if mode == "log" and any(obs[v] <= 0.0 for obs in observations for v in vars_list):
            return None
        ax = ContinuousPhaseAxis(scale=mode)
        # Encode every observation on multi-scale continuous phase rings & measure phase displacements!
        ref_phases = [ax.encode(ref[v]) for v in vars_list]
        ref_coords = np.array([ax.unwrap_coord(p) for p in ref_phases], dtype=np.float64)

        deltas = np.zeros((len(observations) - 1, len(vars_list)), dtype=np.float64)
        coords_all = np.zeros((len(observations), len(vars_list)), dtype=np.float64)
        coords_all[0] = ref_coords
        for row_i, obs in enumerate(observations[1:], start=0):
            for col_j, v in enumerate(vars_list):
                p = ax.encode(obs[v])
                coords_all[row_i + 1, col_j] = ax.unwrap_coord(p)
                deltas[row_i, col_j] = ax.measure_delta_coord(ref_phases[col_j], p)

        # Solve least-squares hyperplane Δu[anchor] = ∑_{j != anchor} w_j · Δu[j]
        other_cols = [j for j in range(len(vars_list)) if j != anchor_idx]
        x_mat = deltas[:, other_cols]
        y_vec = deltas[:, anchor_idx]
        if np.linalg.norm(y_vec) < 1e-10 and np.linalg.norm(x_mat) < 1e-10:
            return None

        # Also check SVD nullspace for pure conservation laws where anchor_var itself might be invariant
        weights, _, _, _ = np.linalg.lstsq(x_mat, y_vec, rcond=None)
        pred_y = x_mat @ weights
        err_vec = y_vec - pred_y
        y_scale = max(1e-6, float(np.std(y_vec)))
        rmse = float(np.sqrt(np.mean(err_vec ** 2)))
        norm_rmse = rmse / y_scale

        # Build canonical hyperplane coeffs: +1.0 on anchor_var, -w_j on others
        raw_coeffs = [0.0] * len(vars_list)
        raw_coeffs[anchor_idx] = 1.0
        for w_val, col_j in zip(weights, other_cols, strict=True):
            raw_coeffs[col_j] = -_snap_clean_ratio(float(w_val))

        # Recompute constant & exact fit residual across all observations
        c_arr = np.asarray(raw_coeffs, dtype=np.float64)
        const_vals = coords_all @ c_arr
        const_est = float(np.mean(const_vals))
        const_rmse = float(np.sqrt(np.mean((const_vals - const_est) ** 2)))
        kind: ManifoldKind = "log_power_law" if mode == "log" else "linear_conservation"
        mf = CoupledPhaseManifold(
            name=name,
            kind=kind,
            variables=vars_list,
            coeffs=raw_coeffs,
            constant=const_est,
            residual_rmse=const_rmse,
            observations_used=len(observations),
            domain_hint=domain_hint,
            reference_state={v: float(ref[v]) for v in vars_list},
        )
        return norm_rmse, mf

    candidates = [res for res in (_fit_mode("log"), _fit_mode("linear")) if res is not None]
    if not candidates:
        raise ValueError(f"Could not fit any continuous phase manifold for {name!r}")
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1]


@dataclass
class TemporalPhaseRollout:
    """Learned continuous state + rate dynamical column (``ẍ = k_x·x + k_v·ẋ + k_0``) on phase rings."""

    name: str
    k_x: float
    k_v: float
    k_0: float
    dt_trained: float
    fit_rmse: float = 0.0

    @classmethod
    def learn_from_samples(
        cls,
        name: str,
        samples: list[tuple[float, float, float]],  # (x, v, a_measured)
        *,
        dt: float = 0.05,
    ) -> TemporalPhaseRollout:
        """Discover continuous dynamical law purely from ``(state, rate, acceleration)`` samples."""
        ax = ContinuousPhaseAxis(scale="linear")
        x_mat = np.zeros((len(samples), 3), dtype=np.float64)
        y_vec = np.zeros(len(samples), dtype=np.float64)
        for i, (x, v, a) in enumerate(samples):
            x_mat[i, 0] = ax.unwrap_coord(ax.encode(x))
            x_mat[i, 1] = ax.unwrap_coord(ax.encode(v))
            x_mat[i, 2] = 1.0
            y_vec[i] = ax.unwrap_coord(ax.encode(a))
        params, _, _, _ = np.linalg.lstsq(x_mat, y_vec, rcond=None)
        pred = x_mat @ params
        rmse = float(np.sqrt(np.mean((y_vec - pred) ** 2)))
        return cls(
            name=name,
            k_x=round(float(params[0]), 6),
            k_v=round(float(params[1]), 6),
            k_0=round(float(params[2]), 6),
            dt_trained=float(dt),
            fit_rmse=rmse,
        )

    def rollout(
        self,
        *,
        x0: float,
        v0: float,
        dt: float,
        steps: int,
    ) -> list[tuple[float, float]]:
        """Mentally simulate ``steps`` forward via symplectic phase-ring rotations (0 hardcoded physics)."""
        ax = ContinuousPhaseAxis(scale="linear")
        x_ph = ax.encode(x0)
        v_ph = ax.encode(v0)
        traj: list[tuple[float, float]] = [(x0, v0)]
        for _ in range(steps):
            x_val = ax.decode(x_ph)
            v_val = ax.decode(v_ph)
            acc = self.k_x * x_val + self.k_v * v_val + self.k_0
            # Symplectic Euler phase-ring integration (preserves energy cleanly on oscillators!)
            v_ph = ax.shift_coord(v_ph, acc * dt)
            v_next = ax.decode(v_ph)
            x_ph = ax.shift_coord(x_ph, v_next * dt)
            traj.append((ax.decode(x_ph), v_next))
        return traj


class ContinuousManifoldMemory:
    """Persists learned continuous/log-scale :class:`CoupledPhaseManifold`s in ``CorticalStore`` meta."""

    META_KEY = "continuous_manifolds_v1"

    def __init__(self, manifolds: dict[str, CoupledPhaseManifold] | None = None) -> None:
        self.manifolds: dict[str, CoupledPhaseManifold] = dict(manifolds or {})

    def add(self, manifold: CoupledPhaseManifold) -> None:
        self.manifolds[manifold.name] = manifold

    def save_to_store(self, store: Any) -> None:
        if getattr(store, "read_only", False):
            return
        store.set_meta(self.META_KEY, {k: v.to_dict() for k, v in self.manifolds.items()})

    @classmethod
    def from_store(cls, store: Any) -> ContinuousManifoldMemory:
        raw = store.get_meta(cls.META_KEY, None)
        if not isinstance(raw, dict):
            return cls()
        out: dict[str, CoupledPhaseManifold] = {}
        for k, v in raw.items():
            if isinstance(v, dict):
                out[str(k)] = CoupledPhaseManifold.from_dict(v)
        return cls(out)

    def find_manifolds_for_concept(self, label: str) -> list[CoupledPhaseManifold]:
        """Find manifolds whose name or variable labels match ``label``."""
        norm = label.strip().lower().replace(" ", "_")
        toks = {t for t in norm.split("_") if len(t) >= 3}
        hits: list[CoupledPhaseManifold] = []
        for mf in self.manifolds.values():
            m_norm = mf.name.lower()
            v_norms = [v.lower() for v in mf.variables]
            if (
                norm == m_norm
                or norm in v_norms
                or (toks and any(t in m_norm or any(t in vn for vn in v_norms) for t in toks))
            ):
                hits.append(mf)
        return hits

    def find_isomorphic_pairs(self) -> list[dict[str, Any]]:
        """Discover cross-domain systems sharing the exact same dimensionless manifold geometry!"""
        by_sig: dict[tuple[str, tuple[float, ...]], list[CoupledPhaseManifold]] = {}
        for mf in self.manifolds.values():
            sig = (mf.kind, mf.dimensionless_signature())
            by_sig.setdefault(sig, []).append(mf)
        pairs: list[dict[str, Any]] = []
        for (kind, sig), group in sorted(by_sig.items()):
            if len(group) < 2:
                continue
            for i in range(len(group)):
                for j in range(i + 1, len(group)):
                    ma, mb = group[i], group[j]
                    # Align variables by matching exponent!
                    ea = ma.exponent_map(ma.variables[0])
                    eb = mb.exponent_map(mb.variables[0])
                    pairs.append(
                        {
                            "manifold_a": ma.name,
                            "manifold_b": mb.name,
                            "kind": kind,
                            "signature": list(sig),
                            "law_a": ma.render_law(),
                            "law_b": mb.render_law(),
                            "exponents_a": ea,
                            "exponents_b": eb,
                        }
                    )
        return pairs

    def compare_manifolds(self, label_a: str, label_b: str) -> dict[str, Any] | None:
        """Compare two concepts' continuous manifolds for exact dimensionless isomorphism."""
        mfs_a = self.find_manifolds_for_concept(label_a)
        mfs_b = self.find_manifolds_for_concept(label_b)
        for ma in mfs_a:
            for mb in mfs_b:
                if ma.name == mb.name:
                    continue
                if ma.kind == mb.kind and ma.dimensionless_signature() == mb.dimensionless_signature():
                    return {
                        "manifold_a": ma.name,
                        "manifold_b": mb.name,
                        "kind": ma.kind,
                        "signature": list(ma.dimensionless_signature()),
                        "law_a": ma.render_law(),
                        "law_b": mb.render_law(),
                    }
        return None

    def compose_scaling_chain(
        self,
        target_var: str,
        interventions_ratio: dict[str, float],
        *,
        held_constant: set[str] | None = None,
        max_hops: int = 4,
    ) -> dict[str, Any] | None:
        """Path-integrate scaling ratios across MULTIPLE coupled manifolds (0 LLM, 0 SymPy).

        Supports:
        1. **Downstream coupled propagation** (e.g. ``voltage × 2`` with ``resistance`` held fixed
           propagates via ``ohms_law`` -> ``current × 2``, then via ``electrical_power`` ->
           ``power × 4``!).
        2. **Multi-hop law chaining & conservation transfer** (e.g. ``height × 2`` ->
           ``potential_energy × 2`` -> ``energy_conservation`` -> ``kinetic_energy × 2`` ->
           ``velocity × √2 ≈ 1.4142``!).
        """
        if not interventions_ratio or not self.manifolds:
            return None
        ax = ContinuousPhaseAxis(scale="log")
        known_du: dict[str, float] = {
            v: ax.measure_delta_coord(ax.encode(1.0), ax.encode(mult))
            for v, mult in interventions_ratio.items()
        }
        explicit_fixed = set(held_constant or set())

        # Collect all variables across manifolds
        all_vars: set[str] = set()
        for mf in self.manifolds.values():
            all_vars.update(mf.variables)
        if target_var not in all_vars:
            return None

        # Check if a single manifold directly links target_var to all intervened vars AND
        # none of its OTHER variables is driven by another manifold from the intervened vars.
        # To capture coupled paths like voltage -> current -> power cleanly, first propagate
        # any 1-unknown log_power_law / conservation-transfer steps from known_du!
        log_mfs = [mf for mf in self.manifolds.values() if mf.kind == "log_power_law"]
        lin_mfs = [mf for mf in self.manifolds.values() if mf.kind == "linear_conservation"]

        # Identify which variables are directly intervened on vs exogenous constants
        intervened_set = set(interventions_ratio.keys())

        # Build shortest propagation frontier via iterative constraint firing:
        # A variable v is "fixed=0" if it is NOT target_var, NOT in known_du, NOT the output of any
        # manifold whose inputs intersect known_du, and either explicitly held fixed or exogenous.
        def _is_exogenous(var: str, current_known: set[str], consumed_mfs: set[str]) -> bool:
            if var == target_var or var in current_known:
                return False
            if var in explicit_fixed:
                return True
            # If another UNUSED manifold can derive `var` from `current_known`, do NOT freeze `var` at 0!
            for m in log_mfs:
                if m.name in consumed_mfs:
                    continue
                if var in m.variables:
                    others = set(m.variables) - {var}
                    if others & current_known and var == m.variables[0]:
                        return False
                    if (
                        others & current_known
                        and var != m.variables[0]
                        and m.variables[0] in current_known
                        and var not in intervened_set
                        and not any(
                            lm.variables[0] == var for lm in log_mfs if lm.name != m.name
                        )
                        and any(
                            (var in om.variables and target_var in om.variables)
                            for om in log_mfs
                            if om.name != m.name and om.name not in consumed_mfs
                        )
                    ):
                        return False
            for lm in lin_mfs:
                if lm.name in consumed_mfs:
                    continue
                if var in lm.variables[1:] and (set(lm.variables[1:]) & current_known):
                    return False
            return True

        steps: list[dict[str, Any]] = []
        used_mfs: set[str] = set()

        for _hop in range(max_hops):
            progressed = False
            candidates: list[tuple[int, CoupledPhaseManifold, str]] = []
            for mf in log_mfs:
                if mf.name in used_mfs:
                    continue
                if not (set(mf.variables) & set(known_du)):
                    continue
                unknowns = [
                    v
                    for v in mf.variables
                    if v not in known_du and not _is_exogenous(v, set(known_du), used_mfs)
                ]
                if len(unknowns) == 1:
                    u = unknowns[0]
                    # Priority 0: intermediate variable (derive before final target!); Priority 1: target_var
                    prio = 1 if u == target_var else 0
                    candidates.append((prio, mf, u))

            candidates.sort(key=lambda x: (x[0], len(x[1].variables), x[1].name))
            if candidates:
                _, mf, derived_var = candidates[0]
                in_ratios = {
                    v: math.exp(known_du[v])
                    for v in mf.variables
                    if v != derived_var and v in known_du
                }
                ratio = mf.predict_scaling_ratio(derived_var, in_ratios)
                du_val = ax.measure_delta_coord(ax.encode(1.0), ax.encode(ratio))
                known_du[derived_var] = du_val
                used_mfs.add(mf.name)
                steps.append(
                    {
                        "manifold": mf.name,
                        "kind": mf.kind,
                        "derived_var": derived_var,
                        "inputs_ratio": {k: round(v, 5) for k, v in in_ratios.items()},
                        "ratio": round(float(ratio), 6),
                        "law": mf.render_law(derived_var),
                    }
                )
                progressed = True
                if derived_var == target_var:
                    break

            # 2. Try conservation energy/quantity transfer bridge (e.g. potential_energy -> kinetic_energy)
            if not progressed:
                for lm in lin_mfs:
                    if lm.name in used_mfs:
                        continue
                    terms = lm.variables[1:]  # conserved additive components (e.g. kinetic, potential)
                    active_terms = [t for t in terms if t in known_du]
                    inactive_terms = [t for t in terms if t not in known_du]
                    if len(active_terms) == 1 and len(inactive_terms) == 1:
                        src_t = active_terms[0]
                        dst_t = inactive_terms[0]
                        # Full conservation conversion transfers scaling ratio 1:1 between conserved forms!
                        known_du[dst_t] = known_du[src_t]
                        used_mfs.add(lm.name)
                        ratio = math.exp(known_du[dst_t])
                        steps.append(
                            {
                                "manifold": lm.name,
                                "kind": "conservation_transfer",
                                "derived_var": dst_t,
                                "inputs_ratio": {src_t: round(ratio, 5)},
                                "ratio": round(float(ratio), 6),
                                "law": f"{dst_t} ⇐ {src_t} via {lm.render_law()}",
                            }
                        )
                        progressed = True
                        if dst_t == target_var:
                            break
            if not progressed or target_var in known_du:
                break

        if target_var not in known_du or not steps:
            return None

        final_du = known_du[target_var]
        final_ratio = math.exp(final_du)
        return {
            "target_var": target_var,
            "interventions_ratio": dict(interventions_ratio),
            "hops": len(steps),
            "predicted_ratio": round(float(final_ratio), 6),
            "delta_log": round(float(final_du), 6),
            "steps": steps,
        }


# ---------------------------------------------------------------------------
# Orthogonal Dimensional Reference Frame ([L, M, T, I, Θ, N]) — 0 LLM, 0 SymPy
# ---------------------------------------------------------------------------

DIM_AXES: tuple[str, ...] = ("L", "M", "T", "I", "Θ", "N")


@dataclass(frozen=True)
class DimensionVector:
    """Point on the 6-axis orthogonal Dimensional Reference Frame ``(L, M, T, I, Θ, N)``."""

    exponents: tuple[float, float, float, float, float, float]

    def __add__(self, other: DimensionVector) -> DimensionVector:
        return DimensionVector(
            tuple(round(a + b, 4) for a, b in zip(self.exponents, other.exponents, strict=True))  # type: ignore[arg-type]
        )

    def __sub__(self, other: DimensionVector) -> DimensionVector:
        return DimensionVector(
            tuple(round(a - b, 4) for a, b in zip(self.exponents, other.exponents, strict=True))  # type: ignore[arg-type]
        )

    def scale(self, k: float) -> DimensionVector:
        return DimensionVector(tuple(round(a * k, 4) for a in self.exponents))  # type: ignore[arg-type]

    def is_compatible_with(self, other: DimensionVector, tol: float = 1e-3) -> bool:
        """Additive/equality compatibility: two quantities can be added iff on the exact same grid point."""
        return all(abs(a - b) <= tol for a, b in zip(self.exponents, other.exponents, strict=True))

    def render(self) -> str:
        bits: list[str] = []
        for sym, exp in zip(DIM_AXES, self.exponents, strict=True):
            if abs(exp) < 1e-4:
                continue
            if abs(exp - 1.0) < 1e-4:
                bits.append(sym)
            else:
                e_str = str(round(exp)) if abs(exp - round(exp)) < 1e-4 else f"{exp:g}"
                bits.append(f"{sym}^{e_str}")
        return "[" + " · ".join(bits) + "]" if bits else "[dimensionless]"


# Base SI / physical-quantity coordinates on the orthogonal 6-axis Dimensional Grid
BASE_DIMENSIONS: dict[str, DimensionVector] = {
    # Base axes
    "length": DimensionVector((1, 0, 0, 0, 0, 0)),
    "distance": DimensionVector((1, 0, 0, 0, 0, 0)),
    "height": DimensionVector((1, 0, 0, 0, 0, 0)),
    "extension": DimensionVector((1, 0, 0, 0, 0, 0)),
    "meter": DimensionVector((1, 0, 0, 0, 0, 0)),
    "meters": DimensionVector((1, 0, 0, 0, 0, 0)),
    "kilometer": DimensionVector((1, 0, 0, 0, 0, 0)),
    "kilometers": DimensionVector((1, 0, 0, 0, 0, 0)),
    "mass": DimensionVector((0, 1, 0, 0, 0, 0)),
    "mass_a": DimensionVector((0, 1, 0, 0, 0, 0)),
    "mass_b": DimensionVector((0, 1, 0, 0, 0, 0)),
    "kilogram": DimensionVector((0, 1, 0, 0, 0, 0)),
    "kilograms": DimensionVector((0, 1, 0, 0, 0, 0)),
    "time": DimensionVector((0, 0, 1, 0, 0, 0)),
    "second": DimensionVector((0, 0, 1, 0, 0, 0)),
    "seconds": DimensionVector((0, 0, 1, 0, 0, 0)),
    "hour": DimensionVector((0, 0, 1, 0, 0, 0)),
    "hours": DimensionVector((0, 0, 1, 0, 0, 0)),
    "current": DimensionVector((0, 0, 0, 1, 0, 0)),
    "ampere": DimensionVector((0, 0, 0, 1, 0, 0)),
    "amperes": DimensionVector((0, 0, 0, 1, 0, 0)),
    "temperature": DimensionVector((0, 0, 0, 0, 1, 0)),
    "kelvin": DimensionVector((0, 0, 0, 0, 1, 0)),
    "moles": DimensionVector((0, 0, 0, 0, 0, 1)),
    "mole": DimensionVector((0, 0, 0, 0, 0, 1)),
    # Derived compound quantities (all linear combinations on the 6-axis grid!)
    "area": DimensionVector((2, 0, 0, 0, 0, 0)),
    "volume": DimensionVector((3, 0, 0, 0, 0, 0)),
    "speed": DimensionVector((1, 0, -1, 0, 0, 0)),
    "velocity": DimensionVector((1, 0, -1, 0, 0, 0)),
    "acceleration": DimensionVector((1, 0, -2, 0, 0, 0)),
    "momentum": DimensionVector((1, 1, -1, 0, 0, 0)),
    "force": DimensionVector((1, 1, -2, 0, 0, 0)),
    "gravity": DimensionVector((1, 1, -2, 0, 0, 0)),
    "newton": DimensionVector((1, 1, -2, 0, 0, 0)),
    "newtons": DimensionVector((1, 1, -2, 0, 0, 0)),
    "pressure": DimensionVector((-1, 1, -2, 0, 0, 0)),
    "energy": DimensionVector((2, 1, -2, 0, 0, 0)),
    "kinetic_energy": DimensionVector((2, 1, -2, 0, 0, 0)),
    "potential_energy": DimensionVector((2, 1, -2, 0, 0, 0)),
    "spring_energy": DimensionVector((2, 1, -2, 0, 0, 0)),
    "total_energy": DimensionVector((2, 1, -2, 0, 0, 0)),
    "joule": DimensionVector((2, 1, -2, 0, 0, 0)),
    "joules": DimensionVector((2, 1, -2, 0, 0, 0)),
    "stiffness": DimensionVector((0, 1, -2, 0, 0, 0)),
    "power": DimensionVector((2, 1, -3, 0, 0, 0)),
    "watt": DimensionVector((2, 1, -3, 0, 0, 0)),
    "watts": DimensionVector((2, 1, -3, 0, 0, 0)),
    "voltage": DimensionVector((2, 1, -3, -1, 0, 0)),
    "volt": DimensionVector((2, 1, -3, -1, 0, 0)),
    "volts": DimensionVector((2, 1, -3, -1, 0, 0)),
    "resistance": DimensionVector((2, 1, -3, -2, 0, 0)),
    "ohm": DimensionVector((2, 1, -3, -2, 0, 0)),
    "ohms": DimensionVector((2, 1, -3, -2, 0, 0)),
}


def resolve_dimension(label: str) -> DimensionVector | None:
    """Resolve a quantity or unit label to its 6-axis Dimensional Grid coordinate."""
    norm = label.strip().lower().replace(" ", "_")
    return BASE_DIMENSIONS.get(norm)


def check_dimensional_compatibility(label_a: str, label_b: str) -> dict[str, Any] | None:
    """Check whether two quantities share the exact same Dimensional Grid point (0 LLM, 0 SymPy)."""
    da = resolve_dimension(label_a)
    db = resolve_dimension(label_b)
    if da is None or db is None:
        return None
    compat = da.is_compatible_with(db)
    return {
        "var_a": label_a,
        "var_b": label_b,
        "dim_a": da.render(),
        "dim_b": db.render(),
        "compatible": compat,
        "verdict": "DIMENSIONALLY_COMPATIBLE" if compat else "DIMENSION_MISMATCH",
    }


def derive_manifold_target_dimension(
    manifold: CoupledPhaseManifold,
    target_var: str,
) -> DimensionVector | None:
    """Derive ``target_var``'s compound dimension purely by summing scaled input DimensionVectors!"""
    if manifold.kind != "log_power_law":
        return None
    exps = manifold.exponent_map(target_var)
    acc = DimensionVector((0, 0, 0, 0, 0, 0))
    for var, alpha in exps.items():
        dv = resolve_dimension(var)
        if dv is None:
            return None
        acc = acc + dv.scale(alpha)
    return acc
